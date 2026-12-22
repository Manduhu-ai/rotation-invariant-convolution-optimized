#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cudnn.h>
#include <array>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <variant>
#include <vector>
#ifndef ROT_EMULATOR
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

#define CHECK_CUDNN(call)                                                                                  \
    do {                                                                                                   \
        const cudnnStatus_t status_ = (call);                                                              \
        TORCH_CHECK(status_ == CUDNN_STATUS_SUCCESS, "cuDNN error in " #call ": ", cudnnGetErrorString(status_)); \
    } while (0)

namespace {
using torch::Tensor;
using Filters = std::variant<Tensor, std::vector<Tensor>>;
using Steers = std::optional<std::vector<std::pair<double, double>>>;
constexpr int max_angles = 16;

#ifdef ROT_EMULATOR
struct DeviceGuard { explicit DeviceGuard(at::Device) {} };
cudaStream_t current_stream() { return nullptr; }
bool on_gpu(const Tensor&) { return true; }
template<class F> void for_each(const F& f, long long count) { for (long long i = 0; i < count; ++i) f(i); }
#else
using DeviceGuard = c10::cuda::CUDAGuard;
cudaStream_t current_stream() { return c10::cuda::getCurrentCUDAStream(); }
bool on_gpu(const Tensor& t) { return t.is_cuda(); }

template<class F> __global__ void for_each_kernel(const F f, long long count) {
    const long long i = static_cast<long long>(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < count) f(i);
}
template<class F> void for_each(const F& f, long long count) {
    for_each_kernel<F><<<unsigned((count + 255)/256), 256, 0, current_stream()>>>(f, count);
    const cudaError_t status = cudaGetLastError();
    TORCH_CHECK(status == cudaSuccess, "CUDA launch failed: ", cudaGetErrorString(status));
}
#endif

template<class T, cudnnStatus_t (*Create)(T*), cudnnStatus_t (*Destroy)(T)>
class Descriptor {
    T d_ = nullptr;
public:
    Descriptor() { CHECK_CUDNN(Create(&d_)); }
    ~Descriptor() { Destroy(d_); }
    Descriptor(const Descriptor&) = delete;
    Descriptor& operator=(const Descriptor&) = delete;
    operator T() const { return d_; }
};
using TensorDescriptor = Descriptor<cudnnTensorDescriptor_t, cudnnCreateTensorDescriptor, cudnnDestroyTensorDescriptor>;
using FilterDescriptor = Descriptor<cudnnFilterDescriptor_t, cudnnCreateFilterDescriptor, cudnnDestroyFilterDescriptor>;
using ConvDescriptor = Descriptor<cudnnConvolutionDescriptor_t, cudnnCreateConvolutionDescriptor, cudnnDestroyConvolutionDescriptor>;

cudnnHandle_t cudnn_handle(const at::Device& device) {
    static thread_local std::unordered_map<int, cudnnHandle_t> handles;
    cudnnHandle_t& handle = handles[device.index()];
    if (!handle) CHECK_CUDNN(cudnnCreate(&handle));
    CHECK_CUDNN(cudnnSetStream(handle, current_stream()));
    return handle;
}

struct Convolution {
    cudnnHandle_t handle;
    TensorDescriptor x, y;
    FilterDescriptor w;
    ConvDescriptor conv;
    std::vector<int64_t> key;
    std::array<int64_t, 4> out_size{};

    Convolution(const Tensor& input, const Tensor& weight, int stride, int padding, bool allow_fp16, bool half_sums = false)
        : handle(cudnn_handle(input.device())) {
        const bool half = input.scalar_type() == at::kHalf;
        const bool nhwc = input.suggest_memory_format() == at::MemoryFormat::ChannelsLast;
        const cudnnDataType_t type = half ? CUDNN_DATA_HALF : CUDNN_DATA_FLOAT;
        const cudnnTensorFormat_t format = nhwc ? CUDNN_TENSOR_NHWC : CUDNN_TENSOR_NCHW;
        const cudnnMathType_t math = half ? CUDNN_TENSOR_OP_MATH : allow_fp16 ? CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION
            : at::globalContext().allowTF32CuDNN() ? CUDNN_DEFAULT_MATH : CUDNN_FMA_MATH;
        const int N = input.size(0), C_in = input.size(1), H = input.size(2), W = input.size(3);
        const int filters = weight.size(0), kH = weight.size(2), kW = weight.size(3);
        CHECK_CUDNN(cudnnSetTensor4dDescriptor(x, format, type, N, C_in, H, W));
        CHECK_CUDNN(cudnnSetFilter4dDescriptor(w, type, format, filters, C_in, kH, kW));
        half_sums = half_sums && half;
        CHECK_CUDNN(cudnnSetConvolution2dDescriptor(conv, padding, padding, stride, stride, 1, 1,
                                                    CUDNN_CROSS_CORRELATION, half_sums ? CUDNN_DATA_HALF : CUDNN_DATA_FLOAT));
        CHECK_CUDNN(cudnnSetConvolutionMathType(conv, math));
        int n = 0, c = 0, h = 0, wd = 0;
        CHECK_CUDNN(cudnnGetConvolution2dForwardOutputDim(conv, x, w, &n, &c, &h, &wd));
        TORCH_CHECK(n > 0 && c > 0 && h > 0 && wd > 0, "the kernel does not fit into the padded input");
        out_size = {n, c, h, wd};
        CHECK_CUDNN(cudnnSetTensor4dDescriptor(y, format, type, n, c, h, wd));
        key = {input.device().index(), N, C_in, H, W, filters, kH, kW, stride, padding, half, nhwc, half_sums, int64_t(math)};
    }

    template<class Perf, class Search>
    Perf algorithm(Search search) {
        static std::mutex mutex;
        static std::map<std::vector<int64_t>, Perf> cache;
        const bool measure = at::globalContext().benchmarkCuDNN();
        std::vector<int64_t> id = key;
        id.push_back(measure);
        const std::lock_guard<std::mutex> lock(mutex);
        auto known = cache.find(id);
        if (known == cache.end()) {
            std::array<Perf, 32> candidates{};
            int found = 0;
            CHECK_CUDNN(search(measure, int(candidates.size()), &found, candidates.data()));
            for (int i = 0; i < found && known == cache.end(); ++i)
                if (candidates[i].status == CUDNN_STATUS_SUCCESS) known = cache.emplace(id, candidates[i]).first;
            TORCH_CHECK(known != cache.end(), "cuDNN has no algorithm for this convolution");
        }
        CHECK_CUDNN(cudnnSetConvolutionMathType(conv, known->second.mathType));
        return known->second;
    }
};

Tensor workspace(size_t bytes, const Tensor& like) {
    return at::empty({int64_t(std::max<size_t>(bytes, 1))}, at::TensorOptions(like.device()).dtype(at::kByte));
}

Tensor conv_forward(const Tensor& input, const Tensor& weight, int stride, int padding, bool allow_fp16, bool half_sums) {
    Convolution p(input, weight, stride, padding, allow_fp16, half_sums);
    const auto best = p.algorithm<cudnnConvolutionFwdAlgoPerf_t>([&](bool measure, int n, int* found, cudnnConvolutionFwdAlgoPerf_t* r) {
        return measure ? cudnnFindConvolutionForwardAlgorithm(p.handle, p.x, p.w, p.conv, p.y, n, found, r)
                       : cudnnGetConvolutionForwardAlgorithm_v7(p.handle, p.x, p.w, p.conv, p.y, n, found, r);
    });
    size_t bytes = 0;
    CHECK_CUDNN(cudnnGetConvolutionForwardWorkspaceSize(p.handle, p.x, p.w, p.conv, p.y, best.algo, &bytes));
    const Tensor output = at::empty(p.out_size, input.options().memory_format(input.suggest_memory_format()));
    const Tensor work = workspace(bytes, input);
    const float alpha = 1.0f, beta = 0.0f;
    CHECK_CUDNN(cudnnConvolutionForward(p.handle, &alpha, p.x, input.const_data_ptr(), p.w, weight.const_data_ptr(), p.conv,
                                        best.algo, work.mutable_data_ptr(), bytes, &beta, p.y, output.mutable_data_ptr()));
    return output;
}

Tensor conv_backward_input(const Tensor& input, const Tensor& weight, const Tensor& grad_output, int stride, int padding) {
    Convolution p(input, weight, stride, padding, false);
    const auto best = p.algorithm<cudnnConvolutionBwdDataAlgoPerf_t>([&](bool measure, int n, int* found, cudnnConvolutionBwdDataAlgoPerf_t* r) {
        return measure ? cudnnFindConvolutionBackwardDataAlgorithm(p.handle, p.w, p.y, p.conv, p.x, n, found, r)
                       : cudnnGetConvolutionBackwardDataAlgorithm_v7(p.handle, p.w, p.y, p.conv, p.x, n, found, r);
    });
    size_t bytes = 0;
    CHECK_CUDNN(cudnnGetConvolutionBackwardDataWorkspaceSize(p.handle, p.w, p.y, p.conv, p.x, best.algo, &bytes));
    const Tensor grad_input = at::empty_like(input);
    const Tensor work = workspace(bytes, input);
    const float alpha = 1.0f, beta = 0.0f;
    CHECK_CUDNN(cudnnConvolutionBackwardData(p.handle, &alpha, p.w, weight.const_data_ptr(), p.y, grad_output.const_data_ptr(), p.conv,
                                             best.algo, work.mutable_data_ptr(), bytes, &beta, p.x, grad_input.mutable_data_ptr()));
    return grad_input;
}

Tensor conv_backward_filter(const Tensor& input, const Tensor& weight, const Tensor& grad_output, int stride, int padding) {
    Convolution p(input, weight, stride, padding, false);
    const auto best = p.algorithm<cudnnConvolutionBwdFilterAlgoPerf_t>([&](bool measure, int n, int* found, cudnnConvolutionBwdFilterAlgoPerf_t* r) {
        return measure ? cudnnFindConvolutionBackwardFilterAlgorithm(p.handle, p.x, p.y, p.conv, p.w, n, found, r)
                       : cudnnGetConvolutionBackwardFilterAlgorithm_v7(p.handle, p.x, p.y, p.conv, p.w, n, found, r);
    });
    size_t bytes = 0;
    CHECK_CUDNN(cudnnGetConvolutionBackwardFilterWorkspaceSize(p.handle, p.x, p.y, p.conv, p.w, best.algo, &bytes));
    const Tensor grad_filter = at::empty_like(weight);
    const Tensor work = workspace(bytes, input);
    const float alpha = 1.0f, beta = 0.0f;
    CHECK_CUDNN(cudnnConvolutionBackwardFilter(p.handle, &alpha, p.x, input.const_data_ptr(), p.y, grad_output.const_data_ptr(), p.conv,
                                               best.algo, work.mutable_data_ptr(), bytes, &beta, p.w, grad_filter.mutable_data_ptr()));
    return grad_filter;
}

__host__ __device__ inline float load(const float* p) { return *p; }
__host__ __device__ inline float load(const __half* p) { return __half2float(*p); }
__host__ __device__ inline void save(float* p, float v) { *p = v; }
__host__ __device__ inline void save(__half* p, float v) { *p = __float2half_rn(v); }

struct Angles {
    int count;
    bool steered;
    float factor[max_angles][2];
};

template<class T> struct PoolRotations {
    const T* responses;
    T* output;
    uint8_t* winner;
    long long inner;
    Angles angles;
    bool maximum;
    __host__ __device__ void operator()(long long i) const {
        const T* first = responses + i/inner*(angles.steered ? 8 : 4*angles.count)*inner + i%inner;
        float sum = 0.0f, best = 0.0f;
        uint8_t from = 0;
        for (int n = 0; n < 4*angles.count; ++n) {
            const int k = n/4, r = n%4;
            const float v = angles.steered ? angles.factor[k][0]*load(first + r*inner) + angles.factor[k][1]*load(first + (4 + r)*inner)
                                           : load(first + n*inner);
            sum += v;
            if (n == 0 || v > best || v != v) {
                best = v;
                from = uint8_t(n);
            }
        }
        save(output + i, maximum ? best : sum/float(4*angles.count));
        if (winner) winner[i] = from;
    }
};

template<class T> struct SpreadGradient {
    const T* grad_output;
    const uint8_t* winner;
    T* responses;
    long long inner;
    float factor[max_angles];
    __host__ __device__ void operator()(long long i) const {
        T* first = responses + i/inner*4*inner + i%inner;
        const float g = load(grad_output + i)*factor[winner[i]/4];
        for (int r = 0; r < 4; ++r) save(first + r*inner, winner[i]%4 == r ? g : 0.0f);
    }
};

long long rotation_distance(const Tensor& responses, int rotations) {
    const long long filters = responses.size(1)/rotations;
    return responses.suggest_memory_format() == at::MemoryFormat::ChannelsLast ? filters : filters*responses.size(2)*responses.size(3);
}

template<class T> void pool_typed(const Tensor& responses, const Tensor& output, const Tensor& winner, const Angles& angles, bool maximum) {
    for_each(PoolRotations<T>{static_cast<const T*>(responses.const_data_ptr()), static_cast<T*>(output.mutable_data_ptr()),
                              winner.defined() ? winner.mutable_data_ptr<uint8_t>() : nullptr,
                              rotation_distance(responses, angles.steered ? 8 : 4*angles.count), angles, maximum},
             output.numel());
}
float factor_of(const Angles& angles, int angle, int bank) { return angles.steered ? angles.factor[angle][bank] : float(angle == bank); }

template<class T> void spread_typed(const Tensor& grad_output, const Tensor& winner, const Tensor& responses, const Angles& angles, int bank) {
    SpreadGradient<T> f{static_cast<const T*>(grad_output.const_data_ptr()), winner.const_data_ptr<uint8_t>(),
                        static_cast<T*>(responses.mutable_data_ptr()), rotation_distance(responses, 4), {}};
    for (int k = 0; k < angles.count; ++k) f.factor[k] = factor_of(angles, k, bank);
    for_each(f, grad_output.numel());
}

bool is_maximum(const std::string& pool) {
    TORCH_CHECK(pool == "avg" || pool == "max", "pool must be 'avg' or 'max', got '", pool, "'");
    return pool == "max";
}

bool fp16_or_fp32(const Tensor& t) { return t.scalar_type() == at::kFloat || t.scalar_type() == at::kHalf; }

std::vector<Tensor> list_of(const Filters& filters) {
    const std::vector<Tensor> list = filters.index() == 0 ? std::vector<Tensor>{std::get<0>(filters)} : std::get<1>(filters);
    TORCH_CHECK(!list.empty() && list.size() <= 4, "filters must be 1 to 4 tensors, one per angle in the first quadrant; got ", list.size());
    for (const Tensor& w : list) {
        TORCH_CHECK(w.dim() == 4 && w.numel() > 0, "every filter must be a non-empty [C_out, C_in, k, k] tensor");
        TORCH_CHECK(w.size(2) == w.size(3), "the filters must be square to be turned by 90 degrees");
        TORCH_CHECK(on_gpu(w) && fp16_or_fp32(w), "every filter must be a float32 or float16 tensor on the GPU");
        TORCH_CHECK(w.sizes() == list[0].sizes() && w.scalar_type() == list[0].scalar_type() && w.device() == list[0].device(),
                    "all filters must have the same shape, type and device");
    }
    return list;
}

Angles angles_of(const std::vector<Tensor>& filters, const Steers& steer) {
    Angles angles{int(filters.size()), false, {}};
    if (!steer) return angles;
    TORCH_CHECK(filters.size() == 2, "steer needs exactly 2 filters, got ", filters.size());
    TORCH_CHECK(!steer->empty() && steer->size() <= max_angles, "steer must have 1 to 16 pairs, got ", steer->size());
    angles = {int(steer->size()), true, {}};
    for (std::size_t k = 0; k < steer->size(); ++k) {
        angles.factor[k][0] = float((*steer)[k].first);
        angles.factor[k][1] = float((*steer)[k].second);
    }
    return angles;
}

void check_input(const Tensor& input, const Tensor& filter, int stride, int padding) {
    TORCH_CHECK(input.dim() == 4 && input.numel() > 0, "input must be a non-empty [N, C_in, H, W] tensor");
    TORCH_CHECK(fp16_or_fp32(input), "input must be a float32 or float16 tensor");
    TORCH_CHECK(on_gpu(input) && input.device() == filter.device(), "input and filters must be on the same CUDA device");
    TORCH_CHECK(input.size(1) == filter.size(1), "input has ", input.size(1), " channels, the filters expect ", filter.size(1));
    TORCH_CHECK(stride > 0, "stride must be positive");
    TORCH_CHECK(padding >= 0, "padding must not be negative");
}

Tensor turned(const Tensor& filter, int64_t r) { return at::rot90(filter, -r, {2, 3}); }

Tensor stack_rotations(const std::vector<Tensor>& filters) {
    std::vector<Tensor> banks;
    for (const Tensor& w : filters)
        for (int64_t r = 0; r < 4; ++r) banks.push_back(turned(w.detach(), r));
    return at::cat(banks, 0);
}

std::tuple<Tensor, Tensor> convolve(const Tensor& input, const Filters& filters, int stride, int padding, bool maximum, const Steers& steer,
                                    bool allow_fp16, const std::optional<Tensor>& rotated, bool half_sums, bool want_winner) {
    const std::vector<Tensor> list = list_of(filters);
    const Angles angles = angles_of(list, steer);
    check_input(input, list[0], stride, padding);
    const DeviceGuard guard(input.device());
    const auto format = input.suggest_memory_format();
    const Tensor x = input.contiguous(format);
    const Tensor banks = (rotated ? *rotated : stack_rotations(list)).to(x.scalar_type()).contiguous(format);
    const int64_t C_out = list[0].size(0);
    TORCH_CHECK(banks.size(0) == 4*int64_t(list.size())*C_out && banks.sizes().slice(1) == list[0].sizes().slice(1),
                "rotated must come from rotate(filters)");
    const Tensor responses = conv_forward(x, banks, stride, padding, allow_fp16, half_sums);
    const std::vector<int64_t> size{responses.size(0), C_out, responses.size(2), responses.size(3)};
    const Tensor output = at::empty(size, x.options().memory_format(format));
    Tensor winner;
    if (want_winner) winner = at::empty(size, x.options().dtype(at::kByte).memory_format(format));
    if (x.scalar_type() == at::kHalf) pool_typed<__half>(responses, output, winner, angles, maximum);
    else pool_typed<float>(responses, output, winner, angles, maximum);
    return {output, winner};
}

Tensor forward(const Tensor& input, const Filters& filters, int stride, int padding, const std::string& pool, const Steers& steer,
               bool allow_fp16, const std::optional<Tensor>& rotated, bool half_sums) {
    return std::get<0>(convolve(input, filters, stride, padding, is_maximum(pool), steer, allow_fp16, rotated, half_sums, false));
}

std::tuple<Tensor, Tensor> forward_max(const Tensor& input, const Filters& filters, int stride, int padding, const Steers& steer,
                                       bool allow_fp16, const std::optional<Tensor>& rotated, bool half_sums) {
    return convolve(input, filters, stride, padding, true, steer, allow_fp16, rotated, half_sums, true);
}

Tensor rotate(const Filters& filters) { return stack_rotations(list_of(filters)); }

Tensor conv2d(const Tensor& input, const Tensor& filter, int stride, int padding, bool allow_fp16, bool half_sums) {
    check_input(input, list_of(filter)[0], stride, padding);
    const DeviceGuard guard(input.device());
    const auto format = input.suggest_memory_format();
    return conv_forward(input.contiguous(format), filter.detach().to(input.scalar_type()).contiguous(format), stride, padding,
                        allow_fp16, half_sums);
}

std::tuple<Tensor, std::vector<Tensor>> backward(const Tensor& input, const Filters& filters, const Tensor& grad_output, int stride, int padding,
                                                 const std::string& pool, const std::optional<Tensor>& winner, const Steers& steer,
                                                 bool need_input, bool need_filters) {
    const std::vector<Tensor> list = list_of(filters);
    const Angles angles = angles_of(list, steer);
    check_input(input, list[0], stride, padding);
    const bool maximum = is_maximum(pool);
    const DeviceGuard guard(input.device());
    const auto format = input.suggest_memory_format();
    const Tensor x = input.contiguous(format), g = grad_output.to(x.scalar_type()).contiguous(format);
    const int banks = int(list.size());
    auto size = Convolution(x, list[0].to(x.scalar_type()).contiguous(format), stride, padding, false).out_size;
    TORCH_CHECK(g.sizes() == at::IntArrayRef(size), "grad_output must have the shape of the output");
    auto like = [](const Tensor& grad, const Tensor& w) { return grad.to(w.scalar_type()).contiguous(w.suggest_memory_format()); };
    Tensor grad_input;
    std::vector<Tensor> grad_filters;

    if (!maximum) {
        auto four_turns = [](const Tensor& t) { return t + turned(t, 1) + turned(t, 2) + turned(t, 3); };
        std::vector<double> share(list.size(), 0.0);
        for (int b = 0; b < banks; ++b)
            for (int k = 0; k < angles.count; ++k) share[std::size_t(b)] += factor_of(angles, k, b)/double(4*angles.count);
        Tensor average = list[0].detach()*share[0];
        for (int b = 1; b < banks; ++b) average = average + list[std::size_t(b)].detach()*share[std::size_t(b)];
        average = four_turns(average).to(x.scalar_type()).contiguous(format);
        if (need_input) grad_input = conv_backward_input(x, average, g, stride, padding);
        if (need_filters) {
            const Tensor grad = four_turns(conv_backward_filter(x, average, g, stride, padding));
            for (int b = 0; b < banks; ++b) grad_filters.push_back(like(grad*share[std::size_t(b)], list[std::size_t(b)]));
        }
        return {grad_input, grad_filters};
    }

    const Tensor won = (winner ? *winner : std::get<1>(convolve(input, filters, stride, padding, true, steer, false, std::nullopt, false, true))).contiguous(format);
    TORCH_CHECK(won.sizes() == g.sizes() && won.scalar_type() == at::kByte, "winner must be the one forward_max returned");
    const int64_t C_out = size[1];
    size[1] = 4*C_out;
    for (int b = 0; b < banks; ++b) {
        const Tensor& w = list[std::size_t(b)];
        const Tensor turns = stack_rotations({w}).to(x.scalar_type()).contiguous(format);
        const Tensor grad_responses = at::empty(size, x.options().memory_format(format));
        if (x.scalar_type() == at::kHalf) spread_typed<__half>(g, won, grad_responses, angles, b);
        else spread_typed<float>(g, won, grad_responses, angles, b);
        if (need_input) {
            const Tensor part = conv_backward_input(x, turns, grad_responses, stride, padding);
            grad_input = b == 0 ? part : grad_input.add_(part);
        }
        if (need_filters) {
            const Tensor grad_turns = conv_backward_filter(x, turns, grad_responses, stride, padding);
            Tensor grad = grad_turns.narrow(0, 0, C_out).clone();
            for (int64_t r = 1; r < 4; ++r) grad += turned(grad_turns.narrow(0, r*C_out, C_out), -r);
            grad_filters.push_back(like(grad, w));
        }
    }
    return {grad_input, grad_filters};
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    namespace py = pybind11;
    m.doc() = "Rotation-invariant 2D convolution over 4, 8, 12 or 16 rotations with cuDNN.\n"
              "`filters` is one [C_out, C_in, k, k] tensor or a list of up to 4, one per angle in the first quadrant.\n"
              "Each of them is also turned by 90, 180 and 270 degrees.\n"
              "`steer`: with two filters, a list of up to 16 pairs (a, b). The filters are then a*filters[0] + b*filters[1] for each\n"
              "pair, for the multiplications of the two.";
    m.def("forward", &forward, "Average or maximum over all rotations: [N, C_out, H_out, W_out].",
          py::arg("input"), py::arg("filters"), py::arg("stride") = 1, py::arg("padding") = 0, py::arg("pool") = "max",
          py::arg("steer") = py::none(), py::arg("allow_fp16") = false, py::arg("rotated") = py::none(), py::arg("half_sums") = false);
    m.def("forward_max", &forward_max, "Maximum over all rotations, and which one won (uint8): 4*filter + clockwise quarter turns.",
          py::arg("input"), py::arg("filters"), py::arg("stride") = 1, py::arg("padding") = 0, py::arg("steer") = py::none(),
          py::arg("allow_fp16") = false, py::arg("rotated") = py::none(), py::arg("half_sums") = false);
    m.def("backward", &backward, "(grad_input, [gradient of every filter]) of the pooled convolution. winner: from either version's forward_max.",
          py::arg("input"), py::arg("filters"), py::arg("grad_output"), py::arg("stride") = 1, py::arg("padding") = 0,
          py::arg("pool") = "max", py::arg("winner") = py::none(), py::arg("steer") = py::none(), py::arg("need_input") = true,
          py::arg("need_filters") = true);
    m.def("rotate", &rotate, "All turned filter banks, to reuse with forward(..., rotated=...).", py::arg("filters"));
    m.def("conv2d", &conv2d, "One plain cuDNN convolution, without rotations.",
          py::arg("input"), py::arg("filter"), py::arg("stride") = 1, py::arg("padding") = 0, py::arg("allow_fp16") = false,
          py::arg("half_sums") = false);
}
