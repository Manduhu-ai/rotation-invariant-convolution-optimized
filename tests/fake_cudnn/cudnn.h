#pragma once
#include <ATen/ATen.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct CUstream_st;
typedef enum { CUDNN_STATUS_SUCCESS = 0, CUDNN_STATUS_BAD_PARAM = 3, CUDNN_STATUS_NOT_SUPPORTED = 9 } cudnnStatus_t;
typedef enum { CUDNN_DATA_FLOAT = 0, CUDNN_DATA_DOUBLE = 1, CUDNN_DATA_HALF = 2 } cudnnDataType_t;
typedef enum { CUDNN_TENSOR_NCHW = 0, CUDNN_TENSOR_NHWC = 1 } cudnnTensorFormat_t;
typedef enum { CUDNN_DEFAULT_MATH, CUDNN_TENSOR_OP_MATH, CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION, CUDNN_FMA_MATH } cudnnMathType_t;
typedef enum { CUDNN_CONVOLUTION = 0, CUDNN_CROSS_CORRELATION = 1 } cudnnConvolutionMode_t;
typedef int cudnnConvolutionFwdAlgo_t;
typedef int cudnnConvolutionBwdDataAlgo_t;
typedef int cudnnConvolutionBwdFilterAlgo_t;

namespace fake_cudnn {
struct Tensor4 { bool set = false; cudnnTensorFormat_t format; cudnnDataType_t type; int64_t n, c, h, w; };
struct Conv { bool set = false; int64_t pad[2], stride[2], dilation[2]; cudnnConvolutionMode_t mode; cudnnMathType_t math = CUDNN_DEFAULT_MATH; cudnnDataType_t sums; };
struct Handle { bool stream_set = false; };
inline int& live() { static int n = 0; return n; }
template<int Direction> struct Perf { int algo; cudnnStatus_t status; float time; size_t memory; int determinism; cudnnMathType_t mathType; int reserved[3]; };

inline at::Tensor view(const Tensor4& d, const void* data) {
    const std::vector<int64_t> nchw{d.c*d.h*d.w, d.h*d.w, d.w, 1}, nhwc{d.h*d.w*d.c, 1, d.w*d.c, d.c};
    return at::from_blob(const_cast<void*>(data), {d.n, d.c, d.h, d.w}, d.format == CUDNN_TENSOR_NHWC ? nhwc : nchw,
                         d.type == CUDNN_DATA_HALF ? at::kHalf : at::kFloat);
}
inline bool valid(const Tensor4* x, const Tensor4* w, const Conv* c, const Tensor4* y) {
    if (!x->set || !w->set || !c->set || !y->set) return false;
    if (x->type != w->type || x->type != y->type || x->format != w->format || x->format != y->format) return false;
    if (x->type == CUDNN_DATA_HALF && c->math == CUDNN_FMA_MATH) return false;
    if (c->sums == CUDNN_DATA_HALF && (x->type != CUDNN_DATA_HALF || std::getenv("FAKE_CUDNN_REFUSES_HALF_SUMS"))) return false;
    return x->c == w->c && y->n == x->n && y->c == w->n
        && y->h == (x->h + 2*c->pad[0] - w->h)/c->stride[0] + 1 && y->w == (x->w + 2*c->pad[1] - w->w)/c->stride[1] + 1;
}
template<int D> cudnnStatus_t candidates(bool ok, const Conv* c, int n, int* found, Perf<D>* r) {
    if (!ok || n < 2) return CUDNN_STATUS_BAD_PARAM;
    r[0] = {7, CUDNN_STATUS_NOT_SUPPORTED, 0, 0, 0, CUDNN_DEFAULT_MATH, {}};
    r[1] = {1, CUDNN_STATUS_SUCCESS, 1, 4096, 0, c->math, {}};
    *found = 2;
    return CUDNN_STATUS_SUCCESS;
}
inline cudnnStatus_t workspace_size(bool ok, int algo, size_t* bytes) { *bytes = 4096; return ok && algo == 1 ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_NOT_SUPPORTED; }
inline at::Tensor kernel(const Tensor4* w, const Conv* c, const void* data) {
    const at::Tensor k = view(*w, data).to(at::kDouble);
    return c->mode == CUDNN_CONVOLUTION ? k.flip({2, 3}) : k;
}
inline std::tuple<at::Tensor, at::Tensor, at::Tensor> gradients(const at::Tensor& dy, const at::Tensor& x, const at::Tensor& w, const Conv* c, bool data) {
    return at::convolution_backward(dy, x, w, c10::nullopt, {c->stride[0], c->stride[1]}, {c->pad[0], c->pad[1]}, {1, 1}, false, {0, 0}, 1,
                                    std::array<bool, 3>{data, !data, false});
}
}

typedef fake_cudnn::Handle* cudnnHandle_t;
typedef fake_cudnn::Tensor4* cudnnTensorDescriptor_t;
struct cudnnFilterStruct : fake_cudnn::Tensor4 {};
typedef cudnnFilterStruct* cudnnFilterDescriptor_t;
typedef fake_cudnn::Conv* cudnnConvolutionDescriptor_t;
typedef fake_cudnn::Perf<0> cudnnConvolutionFwdAlgoPerf_t;
typedef fake_cudnn::Perf<1> cudnnConvolutionBwdDataAlgoPerf_t;
typedef fake_cudnn::Perf<2> cudnnConvolutionBwdFilterAlgoPerf_t;

inline const char* cudnnGetErrorString(cudnnStatus_t s) { return s == CUDNN_STATUS_SUCCESS ? "success" : s == CUDNN_STATUS_BAD_PARAM ? "bad parameter" : "not supported"; }
inline cudnnStatus_t cudnnCreate(cudnnHandle_t* h) { *h = new fake_cudnn::Handle; return CUDNN_STATUS_SUCCESS; }
inline cudnnStatus_t cudnnSetStream(cudnnHandle_t h, CUstream_st*) { h->stream_set = true; return CUDNN_STATUS_SUCCESS; }
inline cudnnStatus_t cudnnCreateTensorDescriptor(cudnnTensorDescriptor_t* d) { *d = new fake_cudnn::Tensor4; ++fake_cudnn::live(); return CUDNN_STATUS_SUCCESS; }
inline cudnnStatus_t cudnnDestroyTensorDescriptor(cudnnTensorDescriptor_t d) { delete d; --fake_cudnn::live(); return CUDNN_STATUS_SUCCESS; }
inline cudnnStatus_t cudnnCreateFilterDescriptor(cudnnFilterDescriptor_t* d) { *d = new cudnnFilterStruct; ++fake_cudnn::live(); return CUDNN_STATUS_SUCCESS; }
inline cudnnStatus_t cudnnDestroyFilterDescriptor(cudnnFilterDescriptor_t d) { delete d; --fake_cudnn::live(); return CUDNN_STATUS_SUCCESS; }
inline cudnnStatus_t cudnnCreateConvolutionDescriptor(cudnnConvolutionDescriptor_t* d) { *d = new fake_cudnn::Conv; ++fake_cudnn::live(); return CUDNN_STATUS_SUCCESS; }
inline cudnnStatus_t cudnnDestroyConvolutionDescriptor(cudnnConvolutionDescriptor_t d) { delete d; --fake_cudnn::live(); return CUDNN_STATUS_SUCCESS; }
inline cudnnStatus_t cudnnSetTensor4dDescriptor(cudnnTensorDescriptor_t d, cudnnTensorFormat_t f, cudnnDataType_t t, int n, int c, int h, int w) {
    static_cast<fake_cudnn::Tensor4&>(*d) = {true, f, t, n, c, h, w};
    return n > 0 && c > 0 && h > 0 && w > 0 ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_BAD_PARAM;
}
inline cudnnStatus_t cudnnSetFilter4dDescriptor(cudnnFilterDescriptor_t d, cudnnDataType_t t, cudnnTensorFormat_t f, int k, int c, int h, int w) {
    static_cast<fake_cudnn::Tensor4&>(*d) = {true, f, t, k, c, h, w};
    return CUDNN_STATUS_SUCCESS;
}
inline cudnnStatus_t cudnnSetConvolution2dDescriptor(cudnnConvolutionDescriptor_t d, int ph, int pw, int sh, int sw, int dh, int dw, cudnnConvolutionMode_t mode, cudnnDataType_t compute) {
    d->set = true; d->pad[0] = ph; d->pad[1] = pw; d->stride[0] = sh; d->stride[1] = sw; d->dilation[0] = dh; d->dilation[1] = dw; d->mode = mode; d->sums = compute;
    return CUDNN_STATUS_SUCCESS;
}
inline cudnnStatus_t cudnnSetConvolutionMathType(cudnnConvolutionDescriptor_t d, cudnnMathType_t m) { d->math = m; return CUDNN_STATUS_SUCCESS; }
inline cudnnStatus_t cudnnGetConvolution2dForwardOutputDim(cudnnConvolutionDescriptor_t c, cudnnTensorDescriptor_t x, cudnnFilterDescriptor_t w, int* n, int* ch, int* h, int* wd) {
    *n = int(x->n); *ch = int(w->n); *h = int((x->h + 2*c->pad[0] - w->h)/c->stride[0] + 1); *wd = int((x->w + 2*c->pad[1] - w->w)/c->stride[1] + 1);
    return CUDNN_STATUS_SUCCESS;
}
#define FAKE_SEARCH(name, D, A, B, Cc, G, X, Wt, Y)                                                                   \
    inline cudnnStatus_t name(cudnnHandle_t, A, B, cudnnConvolutionDescriptor_t c, G, int n, int* found, fake_cudnn::Perf<D>* r) { \
        return fake_cudnn::candidates<D>(fake_cudnn::valid(X, Wt, c, Y), c, n, found, r);                            \
    }
FAKE_SEARCH(cudnnFindConvolutionForwardAlgorithm, 0, cudnnTensorDescriptor_t x, cudnnFilterDescriptor_t w, , cudnnTensorDescriptor_t y, x, w, y)
FAKE_SEARCH(cudnnGetConvolutionForwardAlgorithm_v7, 0, cudnnTensorDescriptor_t x, cudnnFilterDescriptor_t w, , cudnnTensorDescriptor_t y, x, w, y)
FAKE_SEARCH(cudnnFindConvolutionBackwardDataAlgorithm, 1, cudnnFilterDescriptor_t w, cudnnTensorDescriptor_t y, , cudnnTensorDescriptor_t x, x, w, y)
FAKE_SEARCH(cudnnGetConvolutionBackwardDataAlgorithm_v7, 1, cudnnFilterDescriptor_t w, cudnnTensorDescriptor_t y, , cudnnTensorDescriptor_t x, x, w, y)
FAKE_SEARCH(cudnnFindConvolutionBackwardFilterAlgorithm, 2, cudnnTensorDescriptor_t x, cudnnTensorDescriptor_t y, , cudnnFilterDescriptor_t w, x, w, y)
FAKE_SEARCH(cudnnGetConvolutionBackwardFilterAlgorithm_v7, 2, cudnnTensorDescriptor_t x, cudnnTensorDescriptor_t y, , cudnnFilterDescriptor_t w, x, w, y)
#undef FAKE_SEARCH
inline cudnnStatus_t cudnnGetConvolutionForwardWorkspaceSize(cudnnHandle_t, cudnnTensorDescriptor_t x, cudnnFilterDescriptor_t w, cudnnConvolutionDescriptor_t c, cudnnTensorDescriptor_t y, int algo, size_t* b) { return fake_cudnn::workspace_size(fake_cudnn::valid(x, w, c, y), algo, b); }
inline cudnnStatus_t cudnnGetConvolutionBackwardDataWorkspaceSize(cudnnHandle_t, cudnnFilterDescriptor_t w, cudnnTensorDescriptor_t y, cudnnConvolutionDescriptor_t c, cudnnTensorDescriptor_t x, int algo, size_t* b) { return fake_cudnn::workspace_size(fake_cudnn::valid(x, w, c, y), algo, b); }
inline cudnnStatus_t cudnnGetConvolutionBackwardFilterWorkspaceSize(cudnnHandle_t, cudnnTensorDescriptor_t x, cudnnTensorDescriptor_t y, cudnnConvolutionDescriptor_t c, cudnnFilterDescriptor_t w, int algo, size_t* b) { return fake_cudnn::workspace_size(fake_cudnn::valid(x, w, c, y), algo, b); }

inline cudnnStatus_t cudnnConvolutionForward(cudnnHandle_t h, const void* alpha, cudnnTensorDescriptor_t x, const void* xp, cudnnFilterDescriptor_t w, const void* wp,
        cudnnConvolutionDescriptor_t c, int algo, void* ws, size_t bytes, const void* beta, cudnnTensorDescriptor_t y, void* yp) {
    using namespace fake_cudnn;
    if (!h->stream_set || !valid(x, w, c, y) || algo != 1 || !ws || bytes < 4096 || *static_cast<const float*>(beta) != 0) return CUDNN_STATUS_BAD_PARAM;
    view(*y, yp).copy_(at::conv2d(view(*x, xp).to(at::kDouble), kernel(w, c, wp), {}, {c->stride[0], c->stride[1]}, {c->pad[0], c->pad[1]}).mul_(*static_cast<const float*>(alpha)));
    return CUDNN_STATUS_SUCCESS;
}
inline cudnnStatus_t cudnnConvolutionBackwardData(cudnnHandle_t h, const void*, cudnnFilterDescriptor_t w, const void* wp, cudnnTensorDescriptor_t y, const void* dyp,
        cudnnConvolutionDescriptor_t c, int algo, void* ws, size_t bytes, const void*, cudnnTensorDescriptor_t x, void* dxp) {
    using namespace fake_cudnn;
    if (!h->stream_set || !valid(x, w, c, y) || algo != 1 || !ws || bytes < 4096) return CUDNN_STATUS_BAD_PARAM;
    const at::Tensor out = view(*x, dxp);
    out.copy_(std::get<0>(gradients(view(*y, dyp).to(at::kDouble), at::zeros(out.sizes(), at::kDouble), kernel(w, c, wp), c, true)));
    return CUDNN_STATUS_SUCCESS;
}
inline cudnnStatus_t cudnnConvolutionBackwardFilter(cudnnHandle_t h, const void*, cudnnTensorDescriptor_t x, const void* xp, cudnnTensorDescriptor_t y, const void* dyp,
        cudnnConvolutionDescriptor_t c, int algo, void* ws, size_t bytes, const void*, cudnnFilterDescriptor_t w, void* dwp) {
    using namespace fake_cudnn;
    if (!h->stream_set || !valid(x, w, c, y) || algo != 1 || !ws || bytes < 4096 || c->mode != CUDNN_CROSS_CORRELATION) return CUDNN_STATUS_BAD_PARAM;
    const at::Tensor out = view(*w, dwp);
    out.copy_(std::get<1>(gradients(view(*y, dyp).to(at::kDouble), view(*x, xp).to(at::kDouble), at::zeros(out.sizes(), at::kDouble), c, false)));
    return CUDNN_STATUS_SUCCESS;
}
extern "C" inline __attribute__((used, visibility("default"))) int fake_cudnn_live_descriptors() { return fake_cudnn::live(); }
