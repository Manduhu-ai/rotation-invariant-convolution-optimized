#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifdef ROT_EMULATOR
#include "tests/rot_emulator.h"
#define ROT_FN inline
#else
#define ROT_FN __device__ __forceinline__
#endif

namespace rot {

constexpr int chunk = 16;
constexpr int threads = 256, warps = 8;
constexpr int max_banks = 4, max_angles = 16;

struct Conv { int batch, height, width, channels, filters, banks; };

struct Steer { float a, b; uint32_t a2, b2; };

template<class T>
struct Args {
    const T* input;
    const __half* weights;
    T* output;
    uint8_t* winner;
    Conv s;
    int steps;
    unsigned items_per_image;
    int groups, tiles_x, sweep;
    bool keep_weights;
    bool pairs, wide;
    int angles;
    Steer steer[max_angles];
};

template<class T> constexpr bool is_half = std::is_same<T,__half>::value;
constexpr int larger_of(int a, int b) { return a > b ? a : b; }

struct Half2 { uint32_t v; };
template<class S> constexpr int units_of = std::is_same<S,Half2>::value ? 2 : 1;

struct Slot { int output, bank; };
__host__ __device__ constexpr Slot slot_of(int units, int banks, int slot) {
    return banks == 1 ? Slot{slot, 0}
         : units == 1 ? Slot{slot/banks, slot%banks}
         : banks == 2 ? Slot{slot%8, slot/8}
         :              Slot{slot%8/2, slot/8 + slot%2*2};
}
__host__ __device__ constexpr int passes_for(int banks) { return banks == 3 ? 3 : 1; }

constexpr int smem_share(int blocks) { return 100*1024/blocks - 1024; }

template<class T, class S, int Across, int Banks, int Passes>
struct ScatterLayout {
    static_assert(Across == 1 || Across == 2 || Across == 4, "1, 2 or 4 warps across");
    static constexpr int units = units_of<S>, outputs = 8*units/Banks;
    static constexpr int results = Banks == 1 ? 2 : 1;
    static constexpr int width = 16*Across, down = warps/Across, height = 2*down;
    static constexpr int columns = 9*units, w_bytes = columns*256, w_slots = w_bytes/16;
    static constexpr int row_bytes = 16*chunk*int(sizeof(T));
    static constexpr int pixel_bytes = 2*warps*row_bytes, stage_bytes = pixel_bytes + w_bytes;
    static constexpr int inner = warps - Across;
    static constexpr int sides_at = 2*inner*2048, epilogue_bytes = sides_at + (Across - 1)*down*1024;
    static constexpr int carry_at = larger_of(2*stage_bytes, epilogue_bytes), carry_bytes = 2*Across*2048;
    static constexpr int blocks_per_sm = 2;
    static constexpr bool sweeps = carry_at + Passes*carry_bytes <= smem_share(blocks_per_sm);
    static constexpr int smem_bytes = carry_at + (sweeps ? Passes*carry_bytes : 0);
    static constexpr bool fits = smem_bytes <= smem_share(blocks_per_sm) && (sweeps || Across < 4);
};

template<class T, class S, int N8>
struct FoldedLayout {
    static_assert(N8 == 4 || N8 == 8 || N8 == 16, "32, 64 or 128 filters");
    static constexpr int width = 16, height = warps, filters = 8*N8;
    static constexpr int in_width = width + 2, in_height = height + 2;
    static constexpr int pixel_bytes = 8*int(sizeof(T));
    static constexpr int row_bytes = 2*in_width*pixel_bytes;
    static constexpr int w_bytes = 3*N8*256, w_slots = w_bytes/16;
    static constexpr int stage_bytes = in_height*row_bytes + w_bytes, smem_bytes = 2*stage_bytes;
    static constexpr int blocks_per_sm = is_half<T> && N8 <= 8 ? 3 : 2;
    static_assert(smem_bytes <= smem_share(blocks_per_sm), "too much shared memory");
};

__host__ __device__ constexpr int tap_of(int r, int dy, int dx) {
    return r == 0 ? 3*(1 + dy) + 1 + dx : r == 1 ? 3*(1 - dx) + 1 + dy
         : r == 2 ? 3*(1 - dy) + 1 - dx :          3*(1 + dx) + 1 - dy;
}

#if defined(ROT_EMULATOR)
#define ROT_PTX(device, emulated) emulated
#elif defined(__CUDA_ARCH__)
#define ROT_PTX(device, emulated) device
#else
#define ROT_PTX(device, emulated)
#endif

ROT_FN void cp_async16(uint32_t dst, const void* src, uint32_t bytes) {
    ROT_PTX(asm volatile("{\n .reg .u64 src;\n cvta.to.global.u64 src, %1;\n"
                         " cp.async.cg.shared.global.L2::128B [%0], [src], 16, %2;\n}\n"
                         :: "r"(dst), "l"(src), "r"(bytes) : "memory");,
            emu::cp_async16(dst, src, bytes);)
}
ROT_FN void cp_async16_policy(uint32_t dst, const void* src, uint64_t policy) {
    ROT_PTX(asm volatile("{\n .reg .u64 src;\n cvta.to.global.u64 src, %1;\n"
                         " cp.async.cg.shared.global.L2::cache_hint [%0], [src], 16, %2;\n}\n"
                         :: "r"(dst), "l"(src), "l"(policy) : "memory");,
            (void)policy; emu::cp_async16(dst, src, 16);)
}
ROT_FN void cp_async_commit() {
    ROT_PTX(asm volatile("cp.async.commit_group;\n" ::: "memory");, emu::cp_async_commit();)
}
ROT_FN void cp_async_wait() {
    ROT_PTX(asm volatile("cp.async.wait_group 0;\n" ::: "memory");, emu::cp_async_wait(0);)
}
ROT_FN uint64_t l2_policy(bool keep) {
    uint64_t policy = 0;
    ROT_PTX(if (keep) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(policy));
            else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(policy));,
            (void)keep;)
    return policy;
}
ROT_FN void ldmatrix_x4(uint32_t (&r)[4], uint32_t address) {
    ROT_PTX(asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address) : "memory");,
            emu::ldmatrix(r, address, 4);)
}
ROT_FN void ldmatrix_x2(uint32_t (&r)[4], uint32_t address) {
    ROT_PTX(asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(r[0]), "=r"(r[1]) : "r"(address) : "memory");,
            emu::ldmatrix(r, address, 2);)
}
ROT_FN void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    ROT_PTX(asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                         "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                         : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));,
            emu::mma16816(d, a, b0, b1);)
}
ROT_FN void mma(Half2 (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    ROT_PTX(asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                         "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                         : "+r"(d[0].v), "+r"(d[1].v)
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));,
            emu::mma16816_half(d[0].v, d[1].v, a, b0, b1);)
}
ROT_FN uint32_t pack_half2(float lo, float hi) {
    uint32_t packed = 0;
    ROT_PTX(asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(packed) : "f"(hi), "f"(lo));,
            packed = emu::pack_half2(lo, hi);)
    return packed;
}
ROT_FN void unpack_half2(uint32_t packed, float& lo, float& hi) {
    ROT_PTX(half2 h; memcpy(&h, &packed, 4); lo = __low2float(h); hi = __high2float(h);, emu::unpack_half2(packed, lo, hi);)
}
ROT_FN void lds2(uint32_t address, float& x, float& y) {
    ROT_PTX(asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(x), "=f"(y) : "r"(address) : "memory");,
            emu::lds2(address, x, y);)
}
ROT_FN uint32_t lds1(uint32_t address) {
    uint32_t v = 0;
    ROT_PTX(asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(address) : "memory");, v = emu::lds1(address);)
    return v;
}
template<class S> ROT_FN void lds4(uint32_t address, S (&v)[4]) {
    static_assert(sizeof(S) == 4, "32-bit values");
    uint32_t w[4] = {};
    ROT_PTX(asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "r"(address) : "memory");,
            emu::lds4(address, w);)
    memcpy(v, w, 16);
}
template<class S> ROT_FN void sts4(uint32_t address, const S (&v)[4]) {
    static_assert(sizeof(S) == 4, "32-bit values");
    uint32_t w[4];
    memcpy(w, v, 16);
    ROT_PTX(asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n"
                         :: "r"(address), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]) : "memory");,
            emu::sts4(address, w);)
}
template<class S> ROT_FN void lds4_some(uint32_t address, S (&v)[4]) { ROT_PTX(lds4(address, v);, emu::lds4_some(address, v);) }
template<class S> ROT_FN void sts4_some(uint32_t address, const S (&v)[4]) { ROT_PTX(sts4(address, v);, emu::sts4_some(address, v);) }
template<class S> ROT_FN S shfl(S value, int lane) {
    uint32_t w = 0;
    memcpy(&w, &value, 4);
    ROT_PTX(w = __shfl_sync(0xffffffffu, w, lane);, w = emu::shfl(w, lane);)
    memcpy(&value, &w, 4);
    return value;
}
ROT_FN void block_sync() { ROT_PTX(__syncthreads();, emu::block_sync();) }
ROT_FN float larger(float a, float b) {
    float m = a;
    ROT_PTX(asm("max.NaN.f32 %0, %1, %2;\n" : "=f"(m) : "f"(a), "f"(b));, m = emu::larger(a, b);)
    return m;
}
ROT_FN Half2 larger(Half2 a, Half2 b) {
    Half2 m = a;
    ROT_PTX(asm("max.NaN.f16x2 %0, %1, %2;\n" : "=r"(m.v) : "r"(a.v), "r"(b.v));, m.v = emu::larger_half2(a.v, b.v);)
    return m;
}
ROT_FN float add(float a, float b) { return a + b; }
ROT_FN Half2 add(Half2 a, Half2 b) {
    Half2 sum = a;
    ROT_PTX(asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(sum.v) : "r"(a.v), "r"(b.v));, sum.v = emu::add_half2(a.v, b.v);)
    return sum;
}
ROT_FN Half2 quarter(Half2 a) {
    Half2 q = a;
    ROT_PTX(asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(q.v) : "r"(a.v), "r"(0x34003400u));, q.v = emu::quarter_half2(a.v);)
    return q;
}
ROT_FN float mix(const Steer& s, float x, float y) { return s.a*x + s.b*y; }
ROT_FN Half2 mix(const Steer& s, Half2 x, Half2 y) {
    Half2 sum = x;
    ROT_PTX(asm("{\n .reg .b32 t;\n mul.rn.f16x2 t, %3, %4;\n fma.rn.f16x2 %0, %1, %2, t;\n}\n"
                : "=r"(sum.v) : "r"(s.a2), "r"(x.v), "r"(s.b2), "r"(y.v));, sum.v = emu::mix_half2(s.a2, x.v, s.b2, y.v);)
    return sum;
}
#define ROT_STORE(name, type, suffix, cls)                                                              \
    ROT_FN void name(void* p, type x) {                                                                 \
        ROT_PTX(asm volatile("{\n .reg .u64 dst;\n cvta.to.global.u64 dst, %0;\n st.global.cs." suffix  \
                             " [dst], %1;\n}\n" :: "l"(p), cls(x) : "memory");,                         \
                emu::store(p, &x, sizeof(x));)                                                          \
    }
ROT_STORE(stg_b16, uint16_t, "b16", "h")
ROT_STORE(stg_b32, uint32_t, "b32", "r")
ROT_STORE(stg_f32, float, "f32", "f")
#undef ROT_STORE
ROT_FN void stg_b8(void* p, uint32_t x) {
    ROT_PTX(asm volatile("{\n .reg .u64 dst;\n cvta.to.global.u64 dst, %0;\n st.global.cs.b8 [dst], %1;\n}\n"
                         :: "l"(p), "r"(x) : "memory");,
            const uint8_t byte = uint8_t(x); emu::store(p, &byte, 1);)
}
ROT_FN void stg_f32x2(void* p, float x, float y) {
    ROT_PTX(asm volatile("{\n .reg .u64 dst;\n cvta.to.global.u64 dst, %0;\n st.global.cs.v2.f32 [dst], {%1, %2};\n}\n"
                         :: "l"(p), "f"(x), "f"(y) : "memory");,
            emu::store2(p, x, y);)
}
ROT_FN void stg_v4(void* p, const uint32_t (&v)[4]) {
    ROT_PTX(asm volatile("{\n .reg .u64 dst;\n cvta.to.global.u64 dst, %0;\n st.global.cs.v4.b32 [dst], {%1, %2, %3, %4};\n}\n"
                         :: "l"(p), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");,
            emu::store(p, v, 16);)
}

ROT_FN void store_pair(float* dst, float x, float y, bool pairs, bool second) {
    if (pairs) stg_f32x2(dst, x, y);
    else {
        stg_f32(dst, x);
        if (second) stg_f32(dst + 1, y);
    }
}
ROT_FN void store_pair(__half* dst, Half2 xy, bool pairs, bool second) {
    if (pairs) stg_b32(dst, xy.v);
    else {
        stg_b16(dst, uint16_t(xy.v & 0xffffu));
        if (second) stg_b16(dst + 1, uint16_t(xy.v >> 16));
    }
}
ROT_FN void store_pair(__half* dst, float x, float y, bool pairs, bool second) { store_pair(dst, Half2{pack_half2(x, y)}, pairs, second); }
ROT_FN void store_pair(float* dst, Half2 xy, bool pairs, bool second) {
    float x, y;
    unpack_half2(xy.v, x, y);
    store_pair(dst, x, y, pairs, second);
}
ROT_FN void store_pair(uint8_t* dst, uint32_t x, uint32_t y, bool pairs, bool second) {
    if (pairs) stg_b16(dst, uint16_t(x | (y << 8)));
    else {
        stg_b8(dst, x);
        if (second) stg_b8(dst + 1, y);
    }
}
ROT_FN void store_eight(__half* dst, const Half2 (&v)[4], bool wide, int count) {
    const uint32_t word[4] = {v[0].v, v[1].v, v[2].v, v[3].v};
    if (wide) stg_v4(dst, word);
    else
        #pragma unroll
        for (int k = 0; k < 8; ++k) if (k < count) stg_b16(dst + k, uint16_t(word[k >> 1] >> (k & 1)*16));
}
ROT_FN void store_eight(float* dst, const float (&v)[8], bool wide, int count) {
    if (wide)
        #pragma unroll
        for (int k = 0; k < 8; k += 4) {
            uint32_t word[4];
            memcpy(word, v + k, 16);
            stg_v4(dst + k, word);
        }
    else
        #pragma unroll
        for (int k = 0; k < 8; ++k) if (k < count) stg_f32(dst + k, v[k]);
}
ROT_FN void store_eight(__half* dst, const float (&v)[8], bool wide, int count) {
    const Half2 packed[4] = {{pack_half2(v[0], v[1])}, {pack_half2(v[2], v[3])}, {pack_half2(v[4], v[5])}, {pack_half2(v[6], v[7])}};
    store_eight(dst, packed, wide, count);
}
ROT_FN void store_eight(float* dst, const Half2 (&packed)[4], bool wide, int count) {
    float v[8];
    #pragma unroll
    for (int e = 0; e < 4; ++e) unpack_half2(packed[e].v, v[2*e], v[2*e + 1]);
    store_eight(dst, v, wide, count);
}

struct Item { int image, group, column, row; };
template<class T> ROT_FN Item locate(const Args<T>& p, unsigned block) {
    const unsigned image = block/p.items_per_image, in_image = block%p.items_per_image;
    const unsigned place = in_image/unsigned(p.groups);
    return {int(image), int(in_image%unsigned(p.groups)), int(place%unsigned(p.tiles_x)), int(place/unsigned(p.tiles_x))};
}

template<class S> struct Best { S sum; uint32_t from[units_of<S>]; };

template<bool Winner> ROT_FN Best<float> better(const Best<float>& a, const Best<float>& b) {
    const float m = larger(a.sum, b.sum);
    return {m, {!Winner || m == a.sum ? a.from[0] : b.from[0]}};
}
template<bool Winner> ROT_FN Best<Half2> better(const Best<Half2>& a, const Best<Half2>& b) {
    Best<Half2> best{larger(a.sum, b.sum), {a.from[0], a.from[1]}};
    if constexpr (Winner) {
        float of_a[2], m[2];
        unpack_half2(a.sum.v, of_a[0], of_a[1]);
        unpack_half2(best.sum.v, m[0], m[1]);
        #pragma unroll
        for (int j = 0; j < 2; ++j) if (!(m[j] == of_a[j])) best.from[j] = b.from[j];
    }
    return best;
}

template<bool Winner, class S> ROT_FN Best<S> best_turn(const S (&v)[4], const uint32_t (&first)[units_of<S>]) {
    Best<S> turn[4];
    #pragma unroll
    for (uint32_t r = 0; r < 4; ++r) {
        turn[r].sum = v[r];
        #pragma unroll
        for (int j = 0; j < units_of<S>; ++j) turn[r].from[j] = first[j] + r;
    }
    return better<Winner>(better<Winner>(turn[0], turn[1]), better<Winner>(turn[2], turn[3]));
}

struct Target { long long image_row; int x, filter; bool ok[2]; };

template<bool Winner, class L, int Banks, int Passes, class T, class S>
ROT_FN void finish_row(const Args<T>& p, const S (&s)[4][2][2], int pass, Best<S> (&kept)[L::results][2],
                       const Target& to, int y, int lane, bool complete) {
    constexpr bool lanes_share = L::units == 1 && Banks == 4;
    if (!lanes_share && !complete) return;
    Best<S> best[2][2];
    if (Banks == 2 && p.angles > 0) {
        #pragma unroll 1
        for (int k = 0; k < p.angles; ++k) {
            uint32_t first[L::units];
            #pragma unroll
            for (int j = 0; j < L::units; ++j) first[j] = 4u*uint32_t(k);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                S v[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) v[r] = mix(p.steer[k], s[r][h][0], s[r][h][1]);
                const Best<S> turn = best_turn<Winner>(v, first);
                best[0][h] = k == 0 ? turn : better<Winner>(best[0][h], turn);
            }
        }
    } else {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const S v[4] = {s[0][h][n], s[1][h][n], s[2][h][n], s[3][h][n]};
                uint32_t first[L::units];
                #pragma unroll
                for (int j = 0; j < L::units; ++j) {
                    const int slot = L::units == 1 ? 2*(lane & 3) + n : 8*n + 2*(lane & 3) + j;
                    first[j] = 4u*uint32_t(Passes > 1 ? pass : slot_of(L::units, Banks, slot).bank);
                }
                best[n][h] = best_turn<Winner>(v, first);
            }
            Best<S>& b = best[0][h];
            if constexpr (Banks > 1) b = better<Winner>(b, best[1][h]);
            if constexpr (Banks > 2 && L::units == 2)
                b = better<Winner>(b, Best<S>{{(b.sum.v >> 16) | (b.sum.v << 16)}, {b.from[1], b.from[0]}});
            if constexpr (lanes_share) {
                Best<S> beside{shfl(b.sum, lane ^ 1), {0u}};
                if constexpr (Winner) beside.from[0] = shfl(b.from[0], lane ^ 1);
                b = better<Winner>(b, beside);
            }
        }
    }
    if (!complete) return;
    if constexpr (Passes > 1) {
        #pragma unroll
        for (int n = 0; n < L::results; ++n)
            #pragma unroll
            for (int h = 0; h < 2; ++h) kept[n][h] = best[n][h] = pass > 0 ? better<Winner>(kept[n][h], best[n][h]) : best[n][h];
        if (pass + 1 < Passes) return;
    }
    const int K = p.s.filters;
    if (y >= p.s.height || (lanes_share && (lane & 1))) return;
    const long long at = ((to.image_row + y)*p.s.width + to.x)*K;
    constexpr bool neighbours = Banks <= L::units;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        if (!to.ok[h]) continue;
        #pragma unroll
        for (int n = 0; n < (L::units == 1 ? 1 : L::results); ++n) {
            const int f = to.filter + 8*n;
            if (f >= K) continue;
            const long long to_f = at + h*K + f;
            const bool pairs = neighbours && p.pairs, second = neighbours && f + 1 < K;
            const Best<S> &b = best[n][h], &beside = best[1][h];
            if constexpr (L::units == 1) store_pair(p.output + to_f, b.sum, beside.sum, pairs, second);
            else store_pair(p.output + to_f, b.sum, pairs, second);
            if constexpr (Winner) store_pair(p.winner + to_f, b.from[0], L::units == 1 ? beside.from[0] : b.from[L::units - 1], pairs, second);
        }
    }
}

ROT_FN int ring(int k) { return k + (k > 3); }

template<class S> ROT_FN void sts_rows(uint32_t address, const S (&v)[4][2][2]) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const S w[4] = {v[r][0][0], v[r][0][1], v[r][1][0], v[r][1][1]};
        sts4(address + uint32_t(r*512), w);
    }
}
template<class S> ROT_FN void add_rows(S (&v)[4][2][2], uint32_t address) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        S w[4];
        lds4(address + uint32_t(r*512), w);
        #pragma unroll
        for (int k = 0; k < 4; ++k) v[r][k >> 1][k & 1] = add(v[r][k >> 1][k & 1], w[k]);
    }
}

template<class T, class S, int Across, int Banks, int Passes>
ROT_FN void scatter_body(const Args<T>& p, unsigned block, uint32_t smem, int tid) {
    using L = ScatterLayout<T,S,Across,Banks,Passes>;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2;
    const int major = warp >> 2, minor = (warp + 2*major) & 3;
    const int across = Across == 4 ? minor : Across == 2 ? major : 0;
    const int down = Across == 4 ? major : Across == 2 ? minor : warp;
    const int spot = down*Across + across;
    const int H = p.s.height, W = p.s.width, C = p.s.channels;
    const Item item = locate(p, block);
    const int left = item.column*(L::width - 2);
    const int first_row = item.row*(p.sweep*L::height - 2);
    const int first_column = left + 16*across;

    constexpr int copies = is_half<T> ? 1 : 2;
    const int column = is_half<T> ? 2*(lane & 7) + ((lane >> 3) & 1) : 2*((lane >> 1) & 7) + (lane >> 4);
    const int channel = is_half<T> ? (lane >> 4)*8 : (lane & 1)*4;
    const bool column_ok = first_column + column < W;
    const long long row_stride = static_cast<long long>(W)*C, image_row = static_cast<long long>(item.image)*H;
    const T* source = p.input + (image_row + first_row + 2*down)*row_stride + static_cast<long long>(first_column + column)*C + channel;
    const __half* const weights = p.weights + static_cast<long long>(item.group)*Passes*p.steps*(L::w_bytes/2) + tid*8;
    const uint64_t policy = l2_policy(p.keep_weights);

    const int x = first_column + 2*g;
    const bool has_left = g > 0 || across > 0, has_right = g < 7 || across < Across - 1;
    const Target target{image_row, x, item.group*L::outputs + slot_of(L::units, Banks, 2*(lane & 3)).output,
                        {(has_left || left == 0) && x < W, (has_right || left + L::width >= W) && x + 1 < W}};

    for (int t = 0; t < p.sweep && first_row + t*L::height < H; ++t, source += L::height*row_stride) {
        const int tile_row = first_row + t*L::height, top = tile_row + 2*down;
        const bool more = t + 1 < p.sweep && tile_row + L::height < H;
        const bool active = top < H && first_column < W;
        Best<S> kept[Passes > 1 ? 3 : 1][L::results][2];

        #pragma unroll 1
        for (int pass = 0; pass < Passes; ++pass) {
            auto load = [&](int step) {
                const uint32_t base = smem + uint32_t((step & 1)*L::stage_bytes);
                const int k0 = step*chunk;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const bool pixel_ok = column_ok && top + i < H;
                    #pragma unroll
                    for (int q = 0; q < copies; ++q) {
                        const bool live = pixel_ok && k0 + channel + q*8 < C;
                        cp_async16(base + uint32_t((2*spot + i)*L::row_bytes + q*512 + lane*16),
                                   live ? source + i*row_stride + k0 + q*8 : p.input, live ? 16u : 0u);
                    }
                }
                const __half* const from = weights + static_cast<long long>(pass*p.steps + step)*(L::w_bytes/2);
                #pragma unroll
                for (int q = 0; q*threads < L::w_slots; ++q)
                    if (tid + q*threads < L::w_slots)
                        cp_async16_policy(base + uint32_t(L::pixel_bytes + (tid + q*threads)*16), from + q*threads*8, policy);
                cp_async_commit();
            };

            S acc[L::columns][2][4/L::units] = {};
            auto product = [&](int tap, int i, int h, int n) {
                if constexpr (L::units == 1) return acc[tap][i][2*h + n];
                else return acc[2*tap + n][i][h];
            };
            if (t > 0 || pass > 0) block_sync();
            load(0);
            for (int step = 0; step < p.steps; ++step) {
                cp_async_wait();
                block_sync();
                const uint32_t base = smem + uint32_t((step & 1)*L::stage_bytes), w_base = base + uint32_t(L::pixel_bytes);
                uint32_t a[2][4];
                auto multiply = [&](int c) {
                    const bool two = c + 1 < L::columns;
                    uint32_t b[4] = {};
                    if (two) ldmatrix_x4(b, w_base + uint32_t(c*256 + lane*16));
                    else ldmatrix_x2(b, w_base + uint32_t(c*256 + (lane & 15)*16));
                    #pragma unroll
                    for (int m = 0; m < 2*(two + 1); ++m) mma(acc[c + (m >> 1)][m & 1], a[m & 1], b[m & 2], b[(m & 2) + 1]);
                };
                if (active) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const uint32_t row = base + uint32_t((2*spot + i)*L::row_bytes);
                        if constexpr (is_half<T>) {
                            ldmatrix_x4(a[i], row + uint32_t(lane*16));
                        } else {
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                float lo = 0.0f, hi = 0.0f;
                                lds2(row + uint32_t(q*256 + lane*8), lo, hi);
                                a[i][q] = pack_half2(lo, hi);
                            }
                        }
                    }
                    multiply(0);
                }
                if (step + 1 < p.steps) load(step + 1);
                if (active)
                    #pragma unroll
                    for (int c = 2; c < L::columns; c += 2) multiply(c);
            }

            auto to_above = [&](int owner) { return smem + uint32_t((owner - Across)*2048 + lane*16); };
            auto to_below = [&](int owner) { return smem + uint32_t((L::inner + owner)*2048 + lane*16); };
            auto carry = [&](int part) {
                return smem + uint32_t(L::carry_at + pass*L::carry_bytes + (part*Across + across)*2048 + lane*16);
            };
            auto finish = [&](int row, const S (&s)[4][2][2], int y, bool complete) {
                Best<S> (&so_far)[L::results][2] = kept[Passes > 1 ? row : 0];
                if (p.winner) finish_row<true,L,Banks,Passes>(p, s, pass, so_far, target, y, lane, complete);
                else finish_row<false,L,Banks,Passes>(p, s, pass, so_far, target, y, lane, complete);
            };
            block_sync();
            auto side = [&](int seam, int right) {
                return smem + uint32_t(L::sides_at + ((down*(Across - 1) + seam)*2 + right)*512 + (lane & 3)*16);
            };
            if constexpr (Across > 1) {
                const bool give_left = g == 0 && across > 0, give_right = g == 7 && across < Across - 1;
                if (give_left || give_right) {
                    const uint32_t to = give_right ? side(across, 0) : side(across - 1, 1);
                    #pragma unroll
                    for (int i = 0; i < 2; ++i)
                        #pragma unroll
                        for (int n = 0; n < 2; ++n)
                            #pragma unroll
                            for (int m = 0; m < 2; ++m) {
                                S v[4];
                                #pragma unroll
                                for (int k = 0; k < 4; ++k) v[k] = give_right ? product(ring(4*m + k), i, 1, n) : product(ring(4*m + k), i, 0, n);
                                sts4_some(to + uint32_t((2*i + n)*128 + m*64), v);
                            }
                }
                block_sync();
            }
            S sum[2][4][2][2], other[4][2][2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    S left_of[2][4], right_of[2][4];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        left_of[k >> 2][k & 3] = shfl(product(ring(k), i, 1, n), (lane - 4) & 31);
                        right_of[k >> 2][k & 3] = shfl(product(ring(k), i, 0, n), (lane + 4) & 31);
                    }
                    if constexpr (Across > 1) {
                        if (g == 0 && across > 0) {
                            const uint32_t at = side(across - 1, 0) + uint32_t((2*i + n)*128);
                            lds4_some(at, left_of[0]);
                            lds4_some(at + 64, left_of[1]);
                        }
                        if (g == 7 && across < Across - 1) {
                            const uint32_t at = side(across, 1) + uint32_t((2*i + n)*128);
                            lds4_some(at, right_of[0]);
                            lds4_some(at + 64, right_of[1]);
                        }
                    }
                    #pragma unroll
                    for (int dy = -1; dy <= 1; ++dy)
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int a = tap_of(r, dy, -1), b = tap_of(r, dy, 0), c = tap_of(r, dy, 1);
                            const int a8 = a > 4 ? a - 1 : a, c8 = c > 4 ? c - 1 : c;
                            S part[2] = {add(product(b, i, 0, n), product(c, i, 1, n)), add(product(a, i, 0, n), product(b, i, 1, n))};
                            if (has_left) part[0] = add(part[0], left_of[a8 >> 2][a8 & 3]);
                            if (has_right) part[1] = add(part[1], right_of[c8 >> 2][c8 & 3]);
                            #pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                if (dy == (i == 0 ? 1 : -1)) other[r][h][n] = part[h];
                                else {
                                    S& to = sum[dy == 0 ? i : 1 - i][r][h][n];
                                    to = i == 0 ? part[h] : add(to, part[h]);
                                }
                            }
                        }
                }
                if (i == 0) {
                    const bool seam = down == 0 && t > 0;
                    if (down > 0) sts_rows(to_above(spot), other);
                    else if (seam) add_rows(other, carry(0));
                    finish(0, other, tile_row - 1, seam);
                    if (seam) add_rows(sum[0], carry(1));
                } else if (down < L::down - 1) {
                    sts_rows(to_below(spot), other);
                }
            }
            block_sync();
            if (down > 0) add_rows(sum[0], to_below(spot - Across));
            if (down < L::down - 1) add_rows(sum[1], to_above(spot + Across));
            finish(1, sum[0], top, down > 0 || t > 0 || tile_row == 0);
            finish(2, sum[1], top + 1, down < L::down - 1 || tile_row + L::height >= H);
            if (more && down == L::down - 1) {
                sts_rows(carry(0), sum[1]);
                sts_rows(carry(1), other);
            }
        }
    }
}

template<class T, class S, int N8>
ROT_FN void folded_body(const Args<T>& p, unsigned block, uint32_t smem, int tid) {
    using L = FoldedLayout<T,S,N8>;
    const int warp = tid >> 5, lane = tid & 31;
    const int H = p.s.height, W = p.s.width, C = p.s.channels, K = p.s.filters;
    const Item item = locate(p, block);
    const int left = item.column*L::width, top = item.row*L::height;
    const long long image_row = static_cast<long long>(item.image)*H;

    constexpr int run = is_half<T> ? 16 : 8;
    constexpr int pixels = L::in_width*L::in_height, copies = (pixels + warps*run - 1)/(warps*run);
    const int part = lane/run;
    const int channel = part*(16/int(sizeof(T)));
    const T* source[copies];
    uint32_t target[copies];
    bool wanted[copies], inside[copies];
    #pragma unroll
    for (int q = 0; q < copies; ++q) {
        const int n = (warp + q*warps)*run + lane%run, row = n/L::in_width, column = n%L::in_width;
        const int y = top - 1 + row, x = left - 1 + column;
        const int half = is_half<T> ? part : part >> 1, sub = is_half<T> ? 0 : part & 1;
        wanted[q] = n < pixels;
        inside[q] = y >= 0 && y < H && x >= 0 && x < W;
        source[q] = p.input + ((image_row + y)*W + x)*C + channel;
        target[q] = smem + uint32_t(row*L::row_bytes + ((half*2 + (column & 1))*(L::in_width/2) + (column >> 1))*L::pixel_bytes + sub*16);
    }
    constexpr int packed = 3*8*128, w_copies = (L::w_slots + threads - 1)/threads;
    const __half* const weights = p.weights + static_cast<long long>(item.group*N8/8)*p.steps*packed + (N8 == 4 ? (item.group & 1)*4*128 : 0);
    const __half* w_source[w_copies];
    #pragma unroll
    for (int q = 0; q < w_copies; ++q) {
        const int slot = tid + q*threads, tap = slot/(N8*16), e = slot%(N8*16)/16;
        w_source[q] = weights + static_cast<long long>(e/8)*p.steps*packed + tap*8*128 + e%8*128 + slot%16*8;
    }
    const uint64_t policy = l2_policy(p.keep_weights);
    auto load = [&](int step) {
        const uint32_t stage = uint32_t((step & 1)*L::stage_bytes);
        #pragma unroll
        for (int q = 0; q < copies; ++q) {
            if (!wanted[q]) continue;
            const bool live = inside[q] && step*chunk + channel < C;
            cp_async16(target[q] + stage, live ? source[q] + step*chunk : p.input, live ? 16u : 0u);
        }
        #pragma unroll
        for (int q = 0; q < w_copies; ++q)
            if (tid + q*threads < L::w_slots)
                cp_async16_policy(smem + stage + uint32_t(L::in_height*L::row_bytes + (tid + q*threads)*16), w_source[q] + step*packed, policy);
        cp_async_commit();
    };

    constexpr int per_column = 2/units_of<S>;
    S acc[N8][2*per_column] = {};
    load(0);
    for (int step = 0; step < p.steps; ++step) {
        cp_async_wait();
        block_sync();
        const uint32_t base = smem + uint32_t((step & 1)*L::stage_bytes), w_base = base + uint32_t(L::in_height*L::row_bytes);
        auto multiply = [&](int tap, const uint32_t (&a)[4]) {
            #pragma unroll
            for (int e = 0; e < N8; e += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, w_base + uint32_t((tap*N8 + e)*256 + lane*16));
                mma(acc[e], a, b[0], b[1]);
                mma(acc[e + 1], a, b[2], b[3]);
            }
        };
        constexpr bool add_halves = is_half<T> && std::is_same<S,Half2>::value;
        auto pixel = [&](int half, int row, int c) {
            return base + uint32_t((warp + row)*L::row_bytes + lane*(L::pixel_bytes/4))
                        + uint32_t(((half*2 + (c & 1))*(L::in_width/2) + (c >> 1))*L::pixel_bytes);
        };
        Half2 word[2][3][4];
        float v[2][3][4][2];
        uint32_t centre[4], edges[4], corners[4];
        auto fetch = [&](int half, int row, int c) {
            if constexpr (is_half<T>) {
                word[half][row][c].v = lds1(pixel(half, row, c));
                if (!add_halves) unpack_half2(word[half][row][c].v, v[half][row][c][0], v[half][row][c][1]);
            } else {
                lds2(pixel(half, row, c), v[half][row][c][0], v[half][row][c][1]);
            }
        };
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            fetch(m >> 1, 1, 1 + (m & 1));
            if constexpr (is_half<T>) centre[m] = word[m >> 1][1][1 + (m & 1)].v;
            else centre[m] = pack_half2(v[m >> 1][1][1 + (m & 1)][0], v[m >> 1][1][1 + (m & 1)][1]);
        }
        multiply(0, centre);
        if (step + 1 < p.steps) load(step + 1);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                fetch(half, 0, c);
                fetch(half, 2, c);
            }
            fetch(half, 1, 0);
            fetch(half, 1, 3);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = 2*half + h;
                if constexpr (add_halves) {
                    const Half2 (&w)[3][4] = word[half];
                    edges[m] = quarter(add(add(w[0][1 + h], w[2][1 + h]), add(w[1][h], w[1][2 + h]))).v;
                    corners[m] = quarter(add(add(w[0][h], w[2][2 + h]), add(w[0][2 + h], w[2][h]))).v;
                } else {
                    const float (&u)[3][4][2] = v[half];
                    float edge[2], corner[2];
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        edge[j] = 0.25f*((u[0][1 + h][j] + u[2][1 + h][j]) + (u[1][h][j] + u[1][2 + h][j]));
                        corner[j] = 0.25f*((u[0][h][j] + u[2][2 + h][j]) + (u[0][2 + h][j] + u[2][h][j]));
                    }
                    edges[m] = pack_half2(edge[0], edge[1]);
                    corners[m] = pack_half2(corner[0], corner[1]);
                }
            }
        }
        multiply(1, edges);
        multiply(2, corners);
    }

    const int y = top + warp, x = left + 2*(lane >> 2);
    const long long row_at = ((image_row + y)*W + x)*K;
    #pragma unroll
    for (int e = 0; e < N8; e += 4) {
        const int f = item.group*L::filters + 8*e + 8*(lane & 3);
        if (y >= H || f >= K) continue;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            S eight[4*per_column];
            #pragma unroll
            for (int k = 0; k < 4*per_column; ++k) eight[k] = acc[e + k/per_column][h*per_column + k%per_column];
            if (x + h < W) store_eight(p.output + row_at + h*K + f, eight, p.wide, K - f);
        }
    }
}

__host__ __device__ inline float to_float(float v) { return v; }
__host__ __device__ inline float to_float(__half v) { return __half2float(v); }

template<class T, bool Maximum>
struct PackWeights {
    const T* bank[max_banks];
    float share[max_banks], scale;
    __half* packed;
    Conv s;
    int units, steps;
    long long stride_filter, stride_channel, stride_row, stride_column;

    __host__ __device__ void operator()(long long piece) const {
        const unsigned taps = Maximum ? 9 : 3, n8 = Maximum ? unsigned(units) : 8u, passes = unsigned(passes_for(s.banks));
        unsigned rest = unsigned(piece);
        const int filter = int(rest%8), half = int(rest/8%2);
        rest /= 16;
        const int e = int(rest%n8);
        rest /= n8;
        const int tap = int(rest%taps);
        rest /= taps;
        const int first_channel = int(rest%unsigned(steps))*chunk + half*8;
        rest /= unsigned(steps);

        int f = int(rest)*64 + e/4*32 + filter/2*8 + e%4*2 + filter%2, k = 0;
        if (Maximum) {
            const int per_pass = s.banks/int(passes);
            const Slot slot = slot_of(units, per_pass, 8*e + filter);
            f = int(rest/passes)*(8*units/per_pass) + slot.output;
            k = passes > 1 ? int(rest%passes) : slot.bank;
        }
        __half v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float value = 0.0f;
            if (f < s.filters && first_channel + i < s.channels) {
                if (Maximum) value = tap_at(k, f, first_channel + i, tap/3, tap%3);
                else
                    #pragma unroll
                    for (int b = 0; b < max_banks; ++b) if (b < s.banks) value += share[b]*folded_tap(b, f, first_channel + i, tap);
            }
            v[i] = __float2half_rn(Maximum ? value : value*scale);
        }
        uint4 w;
        memcpy(&w, v, 16);
        reinterpret_cast<uint4*>(packed)[piece] = w;
    }
    __host__ __device__ float tap_at(int k, int f, int c, int row, int column) const {
        const T* const w = k < 2 ? (k == 0 ? bank[0] : bank[1]) : (k == 2 ? bank[2] : bank[3]);
        return to_float(w[f*stride_filter + c*stride_channel + row*stride_row + column*stride_column]);
    }
    __host__ __device__ float folded_tap(int k, int f, int c, int tap) const {
        return tap == 0 ? tap_at(k, f, c, 1, 1)
             : tap == 1 ? (tap_at(k, f, c, 0, 1) + tap_at(k, f, c, 2, 1)) + (tap_at(k, f, c, 1, 0) + tap_at(k, f, c, 1, 2))
             :            (tap_at(k, f, c, 0, 0) + tap_at(k, f, c, 2, 2)) + (tap_at(k, f, c, 0, 2) + tap_at(k, f, c, 2, 0));
    }
};

template<class T>
struct PadChannels {
    static constexpr int per = 16/int(sizeof(T));
    const T* input;
    T* padded;
    int channels, pieces;
    __host__ __device__ void operator()(long long at) const {
        const long long pixel = at/pieces;
        const int first = int(at%pieces)*per;
        T v[per];
        #pragma unroll
        for (int e = 0; e < per; ++e) v[e] = first + e < channels ? input[pixel*channels + first + e] : T{};
        uint4 w;
        memcpy(&w, v, 16);
        reinterpret_cast<uint4*>(padded)[at] = w;
    }
};

inline void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("scatter_conv_rot: ") + what + ": " + cudaGetErrorString(status));
}

template<class T, class S, int Across, int Banks, int Passes> struct Scatter {
    using Value = T;
    using Layout = ScatterLayout<T,S,Across,Banks,Passes>;
    ROT_FN static void body(const Args<T>& p, unsigned block, uint32_t smem, int tid) { scatter_body<T,S,Across,Banks,Passes>(p, block, smem, tid); }
};
template<class T, class S, int N8> struct Folded {
    using Value = T;
    using Layout = FoldedLayout<T,S,N8>;
    ROT_FN static void body(const Args<T>& p, unsigned block, uint32_t smem, int tid) { folded_body<T,S,N8>(p, block, smem, tid); }
};

#ifdef ROT_EMULATOR
template<class Kernel, class T>
void launch(const Args<T>& p, unsigned blocks, std::size_t weight_bytes, cudaStream_t) {
    auto range = [](const void* q, std::size_t bytes) { return emulator::Range{static_cast<const char*>(q), bytes}; };
    const std::size_t pixels = std::size_t(p.s.batch)*p.s.height*p.s.width, results = pixels*p.s.filters;
    std::vector<emulator::Range> writes{range(p.output, results*sizeof(T))};
    if (p.winner) writes.push_back(range(p.winner, results));
    emu::run_blocks(threads, Kernel::Layout::smem_bytes, int(blocks),
                    {range(p.input, pixels*p.s.channels*sizeof(T)), range(p.weights, weight_bytes)}, writes,
                    [&p](int block, int tid) { Kernel::body(p, unsigned(block), 0u, tid); });
}
template<class F> void for_each(const F& f, long long count, cudaStream_t) { for (long long i = 0; i < count; ++i) f(i); }
inline int current_device() { return 0; }
inline int device_attribute(cudaDeviceAttr which) { return which == cudaDevAttrL2CacheSize ? 4 << 20 : emu::processors(); }
template<class Run> std::size_t fastest(std::size_t count, const Run& run, cudaStream_t) {
    static std::size_t n = 0;
    for (std::size_t i = 0; i < count; ++i) run(i);
    return n++%count;
}
#else
inline int current_device() {
    int device = 0;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    return device;
}
inline int device_attribute(cudaDeviceAttr which) {
    int value = 0;
    check_cuda(cudaDeviceGetAttribute(&value, which, current_device()), "cudaDeviceGetAttribute");
    return value;
}

template<class Kernel>
__global__ void __launch_bounds__(threads, (Kernel::Layout::blocks_per_sm))
rot_kernel(const Args<typename Kernel::Value> p) {
    extern __shared__ __align__(128) unsigned char rot_smem[];
    Kernel::body(p, blockIdx.x, static_cast<uint32_t>(__cvta_generic_to_shared(rot_smem)), int(threadIdx.x));
}

template<class Kernel, class T>
void launch(const Args<T>& p, unsigned blocks, std::size_t, cudaStream_t stream) {
    constexpr int smem_bytes = Kernel::Layout::smem_bytes;
    static thread_local int configured = -1;
    const int device = current_device();
    if (configured != device) {
        check_cuda(cudaFuncSetAttribute(rot_kernel<Kernel>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        int(cudaSharedmemCarveoutMaxShared)), "set the shared-memory carveout");
        if (smem_bytes > 48*1024)
            check_cuda(cudaFuncSetAttribute(rot_kernel<Kernel>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes),
                       "allow more than 48 KB of shared memory per block");
        configured = device;
    }
    rot_kernel<Kernel><<<blocks, threads, smem_bytes, stream>>>(p);
    check_cuda(cudaGetLastError(), "launch");
}

struct Event {
    cudaEvent_t event = nullptr;
    Event() { check_cuda(cudaEventCreate(&event), "cudaEventCreate"); }
    ~Event() { cudaEventDestroy(event); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};
template<class Run> std::size_t fastest(std::size_t count, const Run& run, cudaStream_t stream) {
    const Event begin, end;
    std::vector<std::vector<float>> samples(count);
    float first_round = 0.0f;
    for (int round = 0, rounds = 8; round < rounds; ++round) {
        for (std::size_t i = 0; i < count; ++i) {
            check_cuda(cudaEventRecord(begin.event, stream), "cudaEventRecord");
            run(i);
            check_cuda(cudaEventRecord(end.event, stream), "cudaEventRecord");
            check_cuda(cudaEventSynchronize(end.event), "cudaEventSynchronize");
            float ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&ms, begin.event, end.event), "cudaEventElapsedTime");
            if (round == 0) first_round += ms;
            else samples[i].push_back(ms);
        }
        if (first_round > 100.0f) rounds = 4;
    }
    auto median = [](std::vector<float>& s) {
        std::nth_element(s.begin(), s.begin() + long(s.size()/2), s.end());
        return s[s.size()/2];
    };
    std::vector<float> times;
    for (auto& s : samples) times.push_back(median(s));
    return std::size_t(std::min_element(times.begin(), times.end()) - times.begin());
}

template<class F> __global__ void for_each_kernel(const F f, long long count) {
    const long long i = static_cast<long long>(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < count) f(i);
}
template<class F> void for_each(const F& f, long long count, cudaStream_t stream) {
    for_each_kernel<F><<<unsigned((count + 255)/256), 256, 0, stream>>>(f, count);
    check_cuda(cudaGetLastError(), "launch");
}
#endif

struct Mode {
    bool maximum;
    bool half_sums;
    std::vector<Steer> steer;
    bool measure = false;
};

inline int tiles_along(int length, int size) { return length <= size ? 1 : 1 + (length - 3)/(size - 2); }

struct Plan { int sweep = 1, sweeps = 1, tiles_x = 1; double time = 0.0; };
inline Plan plan_scatter(const Conv& s, int across, bool half_sums, bool can_sweep, int processors) {
    const int passes = passes_for(s.banks), outputs = (half_sums ? 16 : 8)/(s.banks/passes);
    const double steps = 1 + (s.channels - 1)/chunk, fixed = across > 1 ? 2.35 : 1.75;
    const int width = 16*across, down = 8/across, height = 2*down, longest = can_sweep ? 1 + (s.height - 1)/height : 1;
    const int tiles_x = tiles_along(s.width, width);
    const int last_columns = 1 + (s.width - (tiles_x - 1)*(width - 2) - 1)/16;
    const int groups = 1 + (s.filters - 1)/outputs;
    auto tile = [&](int columns, int rows) { return passes*(0.5*((columns*rows + 3)/4)*steps + fixed); };
    Plan best;
    for (int sweep = 1;; sweep = std::min(2*sweep, longest)) {
        const int sweeps = tiles_along(s.height, sweep*height), rest = s.height - (sweeps - 1)*(sweep*height - 2);
        const int last_tiles = 1 + (rest - 1)/height, last_rows = 1 + (rest - 1)%height/2;
        auto full_sweep = [&](int columns) { return sweep*tile(columns, down); };
        auto last_sweep = [&](int columns) { return (last_tiles - 1)*tile(columns, down) + tile(columns, last_rows); };
        const double work = (tiles_x - 1)*((sweeps - 1)*full_sweep(across) + last_sweep(across))
                          + (sweeps - 1)*full_sweep(last_columns) + last_sweep(last_columns);
        const int first_columns = tiles_x > 1 ? across : last_columns;
        const double longest_block = sweeps > 1 ? full_sweep(first_columns) : last_sweep(first_columns);
        const double blocks = double(tiles_x)*sweeps, per_sm = double(groups)*s.batch/processors;
        const double time = work > 0.999*blocks*longest_block ? std::ceil(blocks*per_sm)*longest_block : work*per_sm + 0.5*longest_block;
        if (best.time == 0.0 || time < best.time) best = {sweep, sweeps, tiles_x, time};
        if (sweep == longest) return best;
    }
}

struct Memory { bool fits, sweeps; };
template<class T, class S, int Across> Memory memory_with(int banks) {
    using One = ScatterLayout<T,S,Across,1,1>;
    using Three = ScatterLayout<T,S,Across,1,3>;
    return passes_for(banks) == 3 ? Memory{Three::fits, Three::sweeps} : Memory{One::fits, One::sweeps};
}
template<class T, class S> Memory memory_of(int banks, int across) {
    return across == 1 ? memory_with<T,S,1>(banks) : across == 2 ? memory_with<T,S,2>(banks) : memory_with<T,S,4>(banks);
}

template<class T, class S> std::vector<int> shapes_of(const Conv& s, const Mode& mode) {
    std::vector<int> list;
    if (mode.maximum) {
        for (int across : {1, 2, 4})
            if ((across == 1 || s.width > 8*across) && memory_of<T,S>(s.banks, across).fits) list.push_back(across);
    } else {
        for (int n8 : {4, 8, 16})
            if ((n8 == 4 || s.filters > 4*n8) && (n8 <= 8 || mode.half_sums)) list.push_back(n8);
    }
    return list;
}

template<class T, class S> double expected_time(const Conv& s, const Mode& mode, int shape, int processors) {
    if (mode.maximum) return plan_scatter(s, shape, mode.half_sums, memory_of<T,S>(s.banks, shape).sweeps, processors).time;
    const double blocks = double(1 + (s.width - 1)/16)*(1 + (s.height - 1)/8)*(1 + (s.filters - 1)/(8*shape))*s.batch;
    const double step = 8*shape*(mode.half_sums ? 12 : 24) + 300;
    return std::ceil(blocks/processors)*((1 + (s.channels - 1)/chunk)*step + 2000);
}

inline unsigned block_count(long long per_image, int images) {
    if (per_image*images > 0x7fffffffLL) throw std::overflow_error("Too many tiles for one launch");
    return unsigned(per_image*images);
}
template<class Kernel, class T>
void launch_scatter(Args<T> p, int across, bool half_sums, int processors, std::size_t weight_bytes, cudaStream_t stream) {
    using L = typename Kernel::Layout;
    const Plan plan = plan_scatter(p.s, across, half_sums, L::sweeps, processors);
    p.groups = 1 + (p.s.filters - 1)/L::outputs;
    p.tiles_x = plan.tiles_x;
    p.sweep = plan.sweep;
    const long long per_image = static_cast<long long>(p.groups)*p.tiles_x*plan.sweeps;
    p.items_per_image = unsigned(per_image);
    launch<Kernel>(p, block_count(per_image, p.s.batch), weight_bytes, stream);
}
template<class T, class S, int Banks, int Passes>
void launch_across(const Args<T>& p, int across, bool half_sums, int processors, std::size_t weight_bytes, cudaStream_t stream) {
    if (across == 1) launch_scatter<Scatter<T,S,1,Banks,Passes>>(p, 1, half_sums, processors, weight_bytes, stream);
    else if (across == 2) launch_scatter<Scatter<T,S,2,Banks,Passes>>(p, 2, half_sums, processors, weight_bytes, stream);
    else if constexpr (ScatterLayout<T,S,4,Banks,Passes>::fits)
        launch_scatter<Scatter<T,S,4,Banks,Passes>>(p, 4, half_sums, processors, weight_bytes, stream);
}
template<class T, class S, int N8>
void launch_folded(Args<T> p, std::size_t weight_bytes, cudaStream_t stream) {
    using L = FoldedLayout<T,S,N8>;
    p.groups = 1 + (p.s.filters - 1)/L::filters;
    p.tiles_x = 1 + (p.s.width - 1)/L::width;
    p.sweep = 1;
    const long long per_image = static_cast<long long>(p.groups)*p.tiles_x*(1 + (p.s.height - 1)/L::height);
    p.items_per_image = unsigned(per_image);
    launch<Folded<T,S,N8>>(p, block_count(per_image, p.s.batch), weight_bytes, stream);
}

inline int& forced_variant() { static int n = -1; return n; }

template<class T, class S> std::map<std::array<int,9>, std::size_t>& timed() { static std::map<std::array<int,9>, std::size_t> known; return known; }
inline std::array<int,9> key_of(const Conv& s, const Mode& mode) {
    return {current_device(), s.batch, s.height, s.width, s.channels, s.filters, s.banks, mode.maximum, int(mode.steer.size())};
}

template<class T, class S> std::size_t choose(const Conv& s, const Mode& mode, int processors) {
    const std::vector<int> shapes = shapes_of<T,S>(s, mode);
    if (forced_variant() >= 0) return std::size_t(forced_variant())%shapes.size();
    const auto found = timed<T,S>().find(key_of(s, mode));
    if (mode.measure && found != timed<T,S>().end()) return found->second;
    auto time = [&](int shape) { return expected_time<T,S>(s, mode, shape, processors); };
    return std::size_t(std::min_element(shapes.begin(), shapes.end(), [&](int a, int b) { return time(a) < time(b); }) - shapes.begin());
}

template<class T, class S>
void run_with(const Args<T>& p, const Mode& mode, std::size_t weight_bytes, cudaStream_t stream) {
    const int processors = device_attribute(cudaDevAttrMultiProcessorCount);
    const std::vector<int> shapes = shapes_of<T,S>(p.s, mode);
    auto execute = [&](std::size_t variant) {
        const int shape = shapes[variant];
        if (!mode.maximum) {
            if (shape == 4) launch_folded<T,S,4>(p, weight_bytes, stream);
            else if (shape == 8) launch_folded<T,S,8>(p, weight_bytes, stream);
            else if constexpr (std::is_same<S,Half2>::value) launch_folded<T,S,16>(p, weight_bytes, stream);
        } else if (p.s.banks == 1) launch_across<T,S,1,1>(p, shape, mode.half_sums, processors, weight_bytes, stream);
        else if (p.s.banks == 2) launch_across<T,S,2,1>(p, shape, mode.half_sums, processors, weight_bytes, stream);
        else if (p.s.banks == 3) launch_across<T,S,1,3>(p, shape, mode.half_sums, processors, weight_bytes, stream);
        else launch_across<T,S,4,1>(p, shape, mode.half_sums, processors, weight_bytes, stream);
    };
    static std::mutex mutex;
    const std::lock_guard<std::mutex> lock(mutex);
    if (mode.measure && forced_variant() < 0 && shapes.size() > 1 && !timed<T,S>().count(key_of(p.s, mode)))
        timed<T,S>()[key_of(p.s, mode)] = fastest(shapes.size(), execute, stream);
    execute(choose<T,S>(p.s, mode, processors));
}

inline std::vector<int64_t> packed_shape(const Conv& s, const Mode& mode) {
    const int steps = 1 + (s.channels - 1)/chunk, passes = passes_for(s.banks), units = mode.half_sums ? 2 : 1;
    if (!mode.maximum) {
        const int groups = 1 + (s.filters - 1)/64;
        return {mode.half_sums && groups > 1 ? (groups + 1)/2*2 : groups, 1, steps, 3, 8, 2, 8, 8};
    }
    return {1 + (s.filters - 1)/(8*units/(s.banks/passes)), passes, steps, 9, units, 2, 8, 8};
}

template<class T>
void run(const T* input, const __half* weights, T* output, uint8_t* winner, const Conv& s, const Mode& mode, cudaStream_t stream) {
    auto aligned = [](const void* q, std::uintptr_t bytes) { return reinterpret_cast<std::uintptr_t>(q)%bytes == 0; };
    if (s.banks < 1 || s.banks > max_banks) throw std::invalid_argument("1 to 4 filter banks are supported");
    if (!mode.steer.empty() && (s.banks != 2 || mode.steer.size() > max_angles)) throw std::invalid_argument("Up to 16 filters can be steered from 2 banks");
    if (s.channels%(16/int(sizeof(T))) != 0 || !aligned(input, 16)) throw std::invalid_argument("Pixels must be whole 16-byte pieces");
    Args<T> p{};
    p.input = input;
    p.weights = weights;
    p.output = output;
    p.winner = mode.maximum ? winner : nullptr;
    p.s = s;
    p.steps = 1 + (s.channels - 1)/chunk;
    p.angles = int(mode.steer.size());
    std::copy(mode.steer.begin(), mode.steer.end(), p.steer);
    std::size_t weight_bytes = sizeof(__half);
    for (int64_t size : packed_shape(s, mode)) weight_bytes *= std::size_t(size);
    p.keep_weights = 2*weight_bytes <= std::size_t(device_attribute(cudaDevAttrL2CacheSize));
    p.pairs = s.filters%2 == 0 && aligned(output, 2*sizeof(T)) && aligned(p.winner, 2);
    p.wide = s.filters%8 == 0 && aligned(output, 16);
    if (mode.half_sums) run_with<T,Half2>(p, mode, weight_bytes, stream);
    else run_with<T,float>(p, mode, weight_bytes, stream);
}
}

#ifdef ROT_KERNEL_ONLY
template void rot::run<float>(const float*, const __half*, float*, uint8_t*, const rot::Conv&, const rot::Mode&, cudaStream_t);
template void rot::run<__half>(const __half*, const __half*, __half*, uint8_t*, const rot::Conv&, const rot::Mode&, cudaStream_t);
#else

#include <torch/extension.h>
#include <variant>
#ifndef ROT_EMULATOR
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

namespace {
using torch::Tensor;
using Filters = std::variant<Tensor, std::vector<Tensor>>;
using Steers = std::optional<std::vector<std::pair<double, double>>>;

#ifdef ROT_EMULATOR
struct DeviceGuard { explicit DeviceGuard(at::Device) {} };
cudaStream_t current_stream() { return nullptr; }
bool on_gpu(const Tensor&) { return true; }
#else
using DeviceGuard = c10::cuda::CUDAGuard;
cudaStream_t current_stream() { return c10::cuda::getCurrentCUDAStream(); }
bool on_gpu(const Tensor& t) { return t.is_cuda(); }
#endif

bool fp16_or_fp32(const Tensor& t) { return t.scalar_type() == at::kFloat || t.scalar_type() == at::kHalf; }

uint32_t twice_half(float x) {
    const __half h = __float2half_rn(x);
    uint16_t bits;
    memcpy(&bits, &h, 2);
    return bits | (uint32_t(bits) << 16);
}
rot::Mode mode_of(const std::string& pool, bool half_sums, const Steers& steer) {
    TORCH_CHECK(pool == "avg" || pool == "max", "pool must be 'avg' or 'max', got '", pool, "'");
    rot::Mode mode{pool == "max", half_sums, {}, at::globalContext().benchmarkCuDNN()};
    if (!steer) return mode;
    TORCH_CHECK(!steer->empty() && steer->size() <= rot::max_angles, "steer must have 1 to 16 pairs, got ", steer->size());
    for (const auto& [a, b] : *steer) mode.steer.push_back({float(a), float(b), twice_half(float(a)), twice_half(float(b))});
    return mode;
}

std::vector<Tensor> list_of(const Filters& filters) {
    const std::vector<Tensor> list = filters.index() == 0 ? std::vector<Tensor>{std::get<0>(filters)} : std::get<1>(filters);
    TORCH_CHECK(!list.empty() && list.size() <= rot::max_banks, "filters must be 1 to 4 tensors, one per angle in the first quadrant; got ", list.size());
    for (const Tensor& w : list) {
        TORCH_CHECK(w.dim() == 4 && w.numel() > 0 && w.size(2) == 3 && w.size(3) == 3, "every filter must be a non-empty [C_out, C_in, 3, 3] tensor");
        TORCH_CHECK(on_gpu(w) && fp16_or_fp32(w), "every filter must be a float32 or float16 tensor on the GPU");
        TORCH_CHECK(w.sizes() == list[0].sizes() && w.scalar_type() == list[0].scalar_type() && w.device() == list[0].device(),
                    "all filters must have the same shape, type and device");
    }
    return list;
}

rot::Conv conv_of(const Tensor& input, const std::vector<Tensor>& filters, const rot::Mode& mode) {
    TORCH_CHECK(mode.steer.empty() || filters.size() == 2, "steer needs exactly 2 filters, got ", filters.size());
    TORCH_CHECK(input.dim() == 4 && input.numel() > 0, "input must be a non-empty [N, C_in, H, W] tensor");
    TORCH_CHECK(fp16_or_fp32(input), "input must be a float32 or float16 tensor");
    TORCH_CHECK(on_gpu(input) && input.device() == filters[0].device(), "input and filters must be on the same CUDA device");
    TORCH_CHECK(input.size(1) == filters[0].size(1), "input has ", input.size(1), " channels, the filters expect ", filters[0].size(1));
    for (int64_t size : input.sizes()) TORCH_CHECK(size <= INT_MAX/16, "input is too large");
    return {int(input.size(0)), int(input.size(2)), int(input.size(3)), int(input.size(1)), int(filters[0].size(0)), int(filters.size())};
}

template<class T, bool Maximum> void pack_typed(const std::vector<Tensor>& filters, const Tensor& packed, const rot::Conv& s, const rot::Mode& mode) {
    const Tensor& w = filters[0];
    const std::size_t angles = mode.steer.empty() ? filters.size() : mode.steer.size();
    rot::PackWeights<T,Maximum> f{{}, {}, float(1.0/double(angles)), static_cast<__half*>(packed.mutable_data_ptr()), s, mode.half_sums ? 2 : 1,
                                  1 + (s.channels - 1)/rot::chunk, w.stride(0), w.stride(1), w.stride(2), w.stride(3)};
    for (std::size_t k = 0; k < filters.size(); ++k) {
        f.bank[k] = static_cast<const T*>(filters[k].const_data_ptr());
        double sum = mode.steer.empty() ? 1.0 : 0.0;
        for (const rot::Steer& steer : mode.steer) sum += k == 0 ? steer.a : steer.b;
        f.share[k] = float(sum);
    }
    rot::for_each(f, packed.numel()/8, current_stream());
}
Tensor pack_filters(std::vector<Tensor> filters, const rot::Conv& s, const rot::Mode& mode) {
    for (const Tensor& w : filters)
        if (w.strides() != filters[0].strides()) {
            for (Tensor& any : filters) any = any.contiguous();
            break;
        }
    const Tensor packed = at::empty(rot::packed_shape(s, mode), at::TensorOptions(filters[0].device()).dtype(at::kHalf));
    const bool half = filters[0].scalar_type() == at::kHalf;
    if (mode.maximum) half ? pack_typed<__half,true>(filters, packed, s, mode) : pack_typed<float,true>(filters, packed, s, mode);
    else half ? pack_typed<__half,false>(filters, packed, s, mode) : pack_typed<float,false>(filters, packed, s, mode);
    return packed;
}

template<class T> Tensor whole_pieces(const Tensor& input) {
    const Tensor x = input.contiguous(at::MemoryFormat::ChannelsLast);
    const int64_t per = rot::PadChannels<T>::per, pieces = (x.size(1) + per - 1)/per;
    if (x.size(1)%per == 0 && reinterpret_cast<std::uintptr_t>(x.const_data_ptr())%16 == 0) return x;
    const Tensor padded = at::empty({x.size(0), pieces*per, x.size(2), x.size(3)}, x.options().memory_format(at::MemoryFormat::ChannelsLast));
    rot::for_each(rot::PadChannels<T>{static_cast<const T*>(x.const_data_ptr()), static_cast<T*>(padded.mutable_data_ptr()),
                                      int(x.size(1)), int(pieces)}, x.size(0)*x.size(2)*x.size(3)*pieces, current_stream());
    return padded;
}

template<class T>
void run_typed(const Tensor& input, const Tensor& packed, const Tensor& y, const Tensor& winner, rot::Conv s, const rot::Mode& mode) {
    const Tensor x = whole_pieces<T>(input);
    s.channels = int(x.size(1));
    rot::run(static_cast<const T*>(x.const_data_ptr()), static_cast<const __half*>(packed.const_data_ptr()),
             static_cast<T*>(y.mutable_data_ptr()), winner.defined() ? winner.mutable_data_ptr<uint8_t>() : nullptr, s, mode, current_stream());
}

std::tuple<Tensor, Tensor> convolve(const Tensor& input, const Filters& filters, const rot::Mode& mode,
                                    const std::optional<Tensor>& packed_filters, bool want_winner) {
    const std::vector<Tensor> list = list_of(filters);
    const rot::Conv s = conv_of(input, list, mode);
    const DeviceGuard guard(input.device());
    const Tensor packed = packed_filters ? *packed_filters : pack_filters(list, s, mode);
    TORCH_CHECK(packed.sizes() == at::IntArrayRef(rot::packed_shape(s, mode)) && packed.scalar_type() == at::kHalf && packed.is_contiguous()
                && packed.device() == input.device(), "packed must come from pack() with the same filters, pool, half_sums and steer");
    const std::vector<int64_t> size{s.batch, s.filters, s.height, s.width};
    const Tensor y = at::empty(size, input.options().memory_format(at::MemoryFormat::ChannelsLast));
    Tensor winner;
    if (want_winner) winner = at::empty(size, input.options().dtype(at::kByte).memory_format(at::MemoryFormat::ChannelsLast));
    if (input.scalar_type() == at::kHalf) run_typed<__half>(input, packed, y, winner, s, mode);
    else run_typed<float>(input, packed, y, winner, s, mode);
    return {y, winner};
}

Tensor forward(const Tensor& input, const Filters& filters, const std::string& pool, bool half_sums, const Steers& steer,
               const std::optional<Tensor>& packed) {
    return std::get<0>(convolve(input, filters, mode_of(pool, half_sums, steer), packed, false));
}

std::tuple<Tensor, Tensor> forward_max(const Tensor& input, const Filters& filters, bool half_sums, const Steers& steer,
                                       const std::optional<Tensor>& packed) {
    return convolve(input, filters, mode_of("max", half_sums, steer), packed, true);
}

Tensor pack(const Filters& filters, const std::string& pool, bool half_sums, const Steers& steer) {
    const std::vector<Tensor> list = list_of(filters);
    const rot::Mode mode = mode_of(pool, half_sums, steer);
    TORCH_CHECK(!steer || list.size() == 2, "steer needs exactly 2 filters, got ", list.size());
    const DeviceGuard guard(list[0].device());
    return pack_filters(list, {1, 1, 1, int(list[0].size(1)), int(list[0].size(0)), int(list.size())}, mode);
}

template<class F> auto with_types(const Tensor& input, const rot::Mode& mode, const F& f) {
    const bool half = input.scalar_type() == at::kHalf;
    return mode.half_sums ? half ? f(__half{}, rot::Half2{}) : f(float{}, rot::Half2{})
                          : half ? f(__half{}, float{}) : f(float{}, float{});
}

std::vector<std::string> variants(const Tensor& input, const Filters& filters, const std::string& pool, bool half_sums) {
    const rot::Mode mode = mode_of(pool, half_sums, std::nullopt);
    const rot::Conv s = conv_of(input, list_of(filters), mode);
    std::vector<std::string> names;
    for (int n : with_types(input, mode, [&](auto t, auto sum) { return rot::shapes_of<decltype(t),decltype(sum)>(s, mode); }))
        names.push_back(mode.maximum ? std::to_string(16*n) + "x" + std::to_string(16/n) : std::to_string(8*n) + " filters");
    return names;
}
int64_t chosen_variant(const Tensor& input, const Filters& filters, const std::string& pool, bool half_sums, const Steers& steer) {
    const rot::Mode mode = mode_of(pool, half_sums, steer);
    rot::Conv s = conv_of(input, list_of(filters), mode);
    const int per = input.scalar_type() == at::kHalf ? 8 : 4;
    s.channels = (s.channels + per - 1)/per*per;
    const DeviceGuard guard(input.device());
    const int processors = rot::device_attribute(cudaDevAttrMultiProcessorCount);
    return int64_t(with_types(input, mode, [&](auto t, auto sum) { return rot::choose<decltype(t),decltype(sum)>(s, mode, processors); }));
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    namespace py = pybind11;
    m.doc() = "Rotation-invariant 3x3 convolution over 4, 8, 12 or 16 rotations, fused Tensor Core kernels. Stride 1, padding 1.\n"
              "`filters` is one [C_out, C_in, 3, 3] tensor or a list of up to 4, one per angle in the first quadrant.\n"
              "Each of them is also turned by 90, 180 and 270 degrees.\n"
              "`steer`: with two filters, a list of up to 16 pairs (a, b). The filters are then a*filters[0] + b*filters[1] for each\n"
              "pair, for the multiplications of the two.";
    m.def("forward", &forward, "Average or maximum over all rotations: [N, C_out, H, W], channels_last, in the dtype of the input.",
          py::arg("input"), py::arg("filters"), py::arg("pool") = "max", py::arg("half_sums") = false, py::arg("steer") = py::none(),
          py::arg("packed") = py::none());
    m.def("forward_max", &forward_max, "Maximum over all rotations, and which one won (uint8): 4*filter + clockwise quarter turns.",
          py::arg("input"), py::arg("filters"), py::arg("half_sums") = false, py::arg("steer") = py::none(), py::arg("packed") = py::none());
    m.def("pack", &pack, "The filters in kernel order, to reuse with forward(..., packed=...) while they do not change.",
          py::arg("filters"), py::arg("pool") = "max", py::arg("half_sums") = false, py::arg("steer") = py::none());
    m.def("variants", &variants, "Names of the kernel variants that forward() chooses from for this convolution.",
          py::arg("input"), py::arg("filters"), py::arg("pool") = "max", py::arg("half_sums") = false);
    m.def("chosen_variant", &chosen_variant, "Which entry of variants() forward() uses.",
          py::arg("input"), py::arg("filters"), py::arg("pool") = "max", py::arg("half_sums") = false, py::arg("steer") = py::none());
    m.def("force_variant", [](int index) { rot::forced_variant() = index; },
          "For tests: always use this entry of variants(), modulo their number. -1: choose again.", py::arg("index"));
}
#endif
