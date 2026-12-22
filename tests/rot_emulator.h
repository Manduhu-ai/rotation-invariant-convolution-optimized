#pragma once
#include "emulator.h"
#include <atomic>
#include <cmath>
#include <limits>
#include <thread>

namespace rot { namespace emu {
using emulator::Block;

inline Block& block() { return *Block::current(); }
inline int first_lane() { return block().tid & ~31; }

inline void cp_async16(uint32_t dst, const void* src, uint32_t bytes) { block().copy_async(dst, src, bytes); }
inline void cp_async_commit() { block().commit(); }
inline void cp_async_wait(int pending) { block().wait(pending); }
inline void block_sync() { block().block_barrier(); }

inline void ldmatrix(uint32_t (&r)[4], uint32_t address, int tiles) {
    struct Out { uint32_t r[4]; };
    const char* name = tiles == 4 ? "ldmatrix.x4" : "ldmatrix.x2";
    const Out out = block().warp_collective<uint32_t, Out>(name, address, [&](const uint32_t (&a)[32], Out (&o)[32]) {
        Block& b = block();
        Block::account(name, a, 8*tiles, 16);
        for (int m = 0; m < tiles; ++m)
            for (int row = 0; row < 8; ++row) {
                uint16_t e[8];
                b.check_address(a[8*m + row], 16, 16, name);
                b.read(a[8*m + row], e, 16, first_lane() + 8*m + row, name);
                for (int t = 0; t < 4; ++t) o[4*row + t].r[m] = uint32_t(e[2*t]) | (uint32_t(e[2*t + 1]) << 16);
            }
        for (int m = tiles; m < 4; ++m) for (auto& lane : o) lane.r[m] = 0x7e007e00u;
    });
    for (int m = 0; m < tiles; ++m) r[m] = out.r[m];
}

inline float half_of(uint32_t word, int high) {
    const uint16_t bits = high ? uint16_t(word >> 16) : uint16_t(word & 0xffffu);
    __half h;
    std::memcpy(static_cast<void*>(&h), &bits, 2);
    return __half2float(h);
}
inline uint32_t pack_half2(float lo, float hi) {
    const __half h[2] = {__float2half_rn(lo), __float2half_rn(hi)};
    uint32_t packed;
    std::memcpy(&packed, static_cast<const void*>(h), 4);
    return packed;
}
inline uint32_t add_half2(uint32_t a, uint32_t b) { return pack_half2(half_of(a, 0) + half_of(b, 0), half_of(a, 1) + half_of(b, 1)); }
inline uint32_t quarter_half2(uint32_t a) { return pack_half2(0.25f*half_of(a, 0), 0.25f*half_of(a, 1)); }

inline uint32_t mix_half2(uint32_t a, uint32_t x, uint32_t b, uint32_t y) {
    const uint32_t t = pack_half2(half_of(b, 0)*half_of(y, 0), half_of(b, 1)*half_of(y, 1));
    return pack_half2(half_of(a, 0)*half_of(x, 0) + half_of(t, 0), half_of(a, 1)*half_of(x, 1) + half_of(t, 1));
}

template<class Add>
void mma(const char* name, float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const Add& add) {
    struct In { float d[4]; uint32_t a[4], b[2]; };
    struct Out { float d[4]; };
    const In in{{d[0], d[1], d[2], d[3]}, {a[0], a[1], a[2], a[3]}, {b0, b1}};
    const Out out = block().warp_collective<In, Out>(name, in, [&add](const In (&q)[32], Out (&o)[32]) {
        double A[16][16], B[8][16];
        for (int l = 0; l < 32; ++l) {
            const int g = l >> 2, t = l & 3;
            for (int s = 0; s < 2; ++s) {
                A[g][2*t + s] = half_of(q[l].a[0], s);
                A[g + 8][2*t + s] = half_of(q[l].a[1], s);
                A[g][2*t + 8 + s] = half_of(q[l].a[2], s);
                A[g + 8][2*t + 8 + s] = half_of(q[l].a[3], s);
                B[g][2*t + s] = half_of(q[l].b[0], s);
                B[g][2*t + 8 + s] = half_of(q[l].b[1], s);
            }
        }
        for (int l = 0; l < 32; ++l) for (int i = 0; i < 4; ++i) {
            const double (&x)[16] = A[(l >> 2) + 8*(i >> 1)], (&y)[16] = B[2*(l & 3) + (i & 1)];
            double product[16];
            for (int k = 0; k < 16; ++k) product[k] = x[k]*y[k];
            o[l].d[i] = add(q[l].d[i], product);
        }
    });
    std::memcpy(d, out.d, sizeof(d));
}
inline void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma("mma.sync.m16n8k16 f32", d, a, b0, b1, [](float sum, const double (&product)[16]) {
        double s = 0.0;
        for (double v : product) s += v;
        return float(double(sum) + s);
    });
}
inline void mma16816_half(uint32_t& d0, uint32_t& d1, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    float v[4] = {half_of(d0, 0), half_of(d0, 1), half_of(d1, 0), half_of(d1, 1)};
    mma("mma.sync.m16n8k16 f16", v, a, b0, b1, [](float sum, const double (&product)[16]) {
        for (int k = 0; k < 16; k += 4)
            sum = __half2float(__float2half_rn(float(double(sum) + (product[k] + product[k + 1] + product[k + 2] + product[k + 3]))));
        return sum;
    });
    d0 = pack_half2(v[0], v[1]);
    d1 = pack_half2(v[2], v[3]);
}

template<int Words> struct Vec { uint32_t w[Words]; };
template<int Words> Vec<Words> load_shared(uint32_t address, const char* name) {
    return block().warp_collective<uint32_t, Vec<Words>>(name, address, [&](const uint32_t (&a)[32], Vec<Words> (&o)[32]) {
        Block::account(name, a, 32, 4*Words);
        for (int l = 0; l < 32; ++l) {
            block().check_address(a[l], 4*Words, 4*Words, name);
            block().read(a[l], o[l].w, 4*Words, first_lane() + l, name);
        }
    });
}
template<int Words> void store_shared(uint32_t address, const void* value, const char* name) {
    struct In { uint32_t address; Vec<Words> v; };
    In in{address, {}};
    std::memcpy(in.v.w, value, 4*Words);
    block().warp_collective<In, char>(name, in, [&](const In (&q)[32], char (&)[32]) {
        uint32_t a[32];
        for (int l = 0; l < 32; ++l) a[l] = q[l].address;
        Block::account(name, a, 32, 4*Words);
        for (int l = 0; l < 32; ++l) {
            block().check_address(a[l], 4*Words, 4*Words, name);
            block().write(a[l], q[l].v.w, 4*Words, first_lane() + l, name);
        }
    });
}
inline void lds2(uint32_t address, float& x, float& y) {
    const auto v = load_shared<2>(address, "ld.shared.v2");
    std::memcpy(&x, &v.w[0], 4);
    std::memcpy(&y, &v.w[1], 4);
}
inline uint32_t lds1(uint32_t address) { return load_shared<1>(address, "ld.shared.b32").w[0]; }
template<class S> void lds4_some(uint32_t address, S (&v)[4]) {
    block().check_address(address, 16, 16, "ld.shared.v4");
    block().read(address, v, 16, block().tid, "ld.shared.v4");
}
template<class S> void sts4_some(uint32_t address, const S (&v)[4]) {
    block().check_address(address, 16, 16, "st.shared.v4");
    block().write(address, v, 16, block().tid, "st.shared.v4");
}
inline void unpack_half2(uint32_t packed, float& lo, float& hi) {
    lo = half_of(packed, 0);
    hi = half_of(packed, 1);
}
inline void lds4(uint32_t address, uint32_t (&v)[4]) {
    const auto r = load_shared<4>(address, "ld.shared.v4");
    std::memcpy(v, r.w, 16);
}
inline void sts4(uint32_t address, const uint32_t (&v)[4]) { store_shared<4>(address, v, "st.shared.v4"); }
inline float larger(float a, float b) { return a != a ? a : b != b ? b : a > b ? a : b; }
inline uint32_t larger_half2(uint32_t a, uint32_t b) {
    return pack_half2(larger(half_of(a, 0), half_of(b, 0)), larger(half_of(a, 1), half_of(b, 1)));
}
inline uint32_t shfl(uint32_t value, int source) {
    struct In { uint32_t v; int source; };
    return block().warp_collective<In, uint32_t>("shfl.sync", In{value, source}, [](const In (&q)[32], uint32_t (&o)[32]) {
        for (int l = 0; l < 32; ++l) o[l] = q[q[l].source & 31].v;
    });
}
inline void check_read(const void* p, std::size_t bytes) { Block::check_global_read(p, bytes); }

struct Written { const char* begin; std::vector<std::atomic<uint8_t>> count; Written(const void* p, std::size_t n) : begin(static_cast<const char*>(p)), count(n) {} };
inline std::vector<std::unique_ptr<Written>>& outputs() { static std::vector<std::unique_ptr<Written>> o; return o; }
inline void store(void* p, const void* value, std::size_t bytes) {
    Block::check_global_write(p, bytes);
    if (reinterpret_cast<std::uintptr_t>(p) % bytes) emulator::fail("misaligned global store");
    for (auto& o : outputs()) {
        const char* c = static_cast<const char*>(p);
        if (c < o->begin || c >= o->begin + o->count.size()) continue;
        for (std::size_t i = 0; i < bytes; ++i)
            if (o->count[std::size_t(c - o->begin) + i].fetch_add(1, std::memory_order_relaxed)) emulator::fail("an output is written twice");
    }
    std::memcpy(p, value, bytes);
}
inline void store2(void* p, float x, float y) {
    const float v[2] = {x, y};
    store(p, v, 8);
}

inline int processors() { static int call = 0; const int sizes[] = {1, 100000, 58, 4}; return sizes[call++ % 4]; }

template<class Body>
void run_blocks(int threads, std::size_t smem_bytes, int blocks, std::vector<emulator::Range> reads,
                std::vector<emulator::Range> writes, const Body& body) {
    emulator::globals().readable = reads;
    emulator::globals().writable = writes;
    outputs().clear();
    for (const auto& w : writes) outputs().push_back(std::make_unique<Written>(w.begin, w.bytes));
    std::atomic<int> next{0};
    auto work = [&](unsigned seed) {
        Block b(threads, smem_bytes, seed);
        for (int i; (i = next.fetch_add(1)) < blocks;) b.run([&, i](int tid) { body(i, tid); });
    };
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < std::max(1u, std::thread::hardware_concurrency()); ++t) pool.emplace_back(work, 100 + t);
    work(100);
    for (auto& t : pool) t.join();
    for (const auto& o : outputs())
        for (const auto& c : o->count) if (c.load() != 1) emulator::fail("an output was never written");
}
}}
