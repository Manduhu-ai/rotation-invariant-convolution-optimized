#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace emulator {

[[noreturn]] inline void fail(const std::string& what) {
    std::fprintf(stderr, "EMULATOR FAILURE: %s\n", what.c_str());
    std::fflush(stderr);
    std::_Exit(3);
}

extern "C" void rot_emu_switch(void** save_sp, void* load_sp);
#ifdef ROT_EMULATOR_IMPLEMENTATION
asm(R"(
.text
.globl rot_emu_switch
.type rot_emu_switch,@function
rot_emu_switch:
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rsp, (%rdi)
    movq %rsi, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
    ret
.size rot_emu_switch,.-rot_emu_switch
)");
#endif

struct Stats {
    std::map<std::string, std::array<long, 3>> access;
    long barriers = 0, blocks = 0, mma = 0;
};
inline Stats& stats() { static Stats s; return s; }
inline std::mutex& stats_mutex() { static std::mutex m; return m; }

struct Range { const char* begin; std::size_t bytes; };
struct Globals {
    std::vector<Range> readable, writable;
};
inline Globals& globals() { static Globals g; return g; }

class Block {
public:
    static constexpr std::size_t stack_bytes = 256*1024;
    struct Pending { uint32_t dst; const char* src; uint32_t bytes; };
    struct Fiber {
        void* sp = nullptr;
        std::unique_ptr<char[]> stack;
        bool done = false, waiting_block = false, waiting_warp = false;
        std::vector<Pending> open;
        std::deque<std::vector<Pending>> groups;
    };
    struct Warp {
        int arrived = 0;
        const char* op = nullptr;
        alignas(16) char in[32][64];
        alignas(16) char out[32][64];
    };
    struct Word { int writer = -1, write_epoch = -1, reader = -1, read_epoch = -1, pending = -1; bool many_readers = false, written = false; };

    Block(int threads, std::size_t smem_bytes, unsigned seed)
        : smem(smem_bytes), words(smem_bytes/4), fibers(std::size_t(threads)), warps(std::size_t((threads + 31)/32)),
          rng(seed) {
        for (auto& f : fibers) f.stack.reset(new char[stack_bytes]);
    }

    void run(const std::function<void(int)>& body) {
        std::fill(smem.begin(), smem.end(), char(0xFF));
        std::fill(words.begin(), words.end(), Word{});
        body_ = &body;
        epoch = 0;
        at_barrier = 0;
        live = int(fibers.size());
        for (auto& w : warps) { w.arrived = 0; w.op = nullptr; }
        std::vector<int> order(fibers.size());
        for (std::size_t i = 0; i < fibers.size(); ++i) {
            Fiber& f = fibers[i];
            f.done = f.waiting_block = f.waiting_warp = false;
            f.open.clear();
            f.groups.clear();
            auto top = reinterpret_cast<std::uintptr_t>(f.stack.get() + stack_bytes) & ~std::uintptr_t(15);
            void** sp = reinterpret_cast<void**>(top) - 2;
            *sp = reinterpret_cast<void*>(&entry);
            sp -= 6;
            std::fill(sp, sp + 6, nullptr);
            f.sp = sp;
            order[i] = int(i);
        }
        Block* previous = current();
        current() = this;
        while (live > 0) {
            std::shuffle(order.begin(), order.end(), rng);
            bool progress = false;
            for (int i : order) {
                Fiber& f = fibers[std::size_t(i)];
                if (f.done || f.waiting_block || f.waiting_warp) continue;
                tid = i;
                rot_emu_switch(&scheduler_sp, f.sp);
                progress = true;
            }
            if (!progress) deadlock();
        }
        current() = previous;
        std::lock_guard<std::mutex> lock(stats_mutex());
        ++stats().blocks;
        stats().barriers += epoch;
    }

    static Block*& current() { static thread_local Block* b = nullptr; return b; }

    void block_barrier() {
        Fiber& f = self();
        ++at_barrier;
        if (at_barrier == live) release_block();
        else { f.waiting_block = true; yield(); }
    }
    template<class In, class Out, class Op>
    Out warp_collective(const char* name, const In& in, Op op) {
        static_assert(sizeof(In) <= 64 && sizeof(Out) <= 64, "payload too large");
        Warp& w = warps[std::size_t(tid >> 5)];
        const int lane = tid & 31;
        if (w.arrived == 0) w.op = name;
        else if (std::strcmp(w.op, name)) fail(std::string("divergent warp: ") + w.op + " against " + name);
        std::memcpy(w.in[lane], &in, sizeof(In));
        if (++w.arrived == 32) {
            In all[32];
            Out result[32];
            for (int l = 0; l < 32; ++l) std::memcpy(static_cast<void*>(&all[l]), w.in[l], sizeof(In));
            op(all, result);
            for (int l = 0; l < 32; ++l) std::memcpy(w.out[l], static_cast<const void*>(&result[l]), sizeof(Out));
            w.arrived = 0;
            for (int l = 0; l < 32; ++l) fibers[std::size_t((tid & ~31) + l)].waiting_warp = false;
        } else {
            self().waiting_warp = true;
            yield();
        }
        Out mine;
        std::memcpy(static_cast<void*>(&mine), warps[std::size_t(tid >> 5)].out[tid & 31], sizeof(Out));
        return mine;
    }

    void check_address(uint32_t a, uint32_t bytes, uint32_t alignment, const char* op) const {
        if (a % alignment) fail(std::string(op) + ": misaligned shared address " + std::to_string(a));
        if (std::size_t(a) + bytes > smem.size()) fail(std::string(op) + ": shared address out of range " + std::to_string(a));
    }
    void read(uint32_t a, void* to, uint32_t bytes, int thread, const char* op) {
        for (uint32_t w = a/4; w < (a + bytes + 3)/4; ++w) {
            Word& s = words[w];
            if (s.pending >= 0) fail(std::string(op) + ": reads shared byte " + std::to_string(w*4) + " while its cp.async is in flight");
            if (!s.written) fail(std::string(op) + ": reads shared byte " + std::to_string(w*4) + " that nobody wrote");
            if (s.write_epoch == epoch && s.writer != thread) race(op, w, s.writer, thread);
            if (s.read_epoch == epoch && s.reader != thread) s.many_readers = true;
            else if (s.read_epoch != epoch) s.many_readers = false;
            s.read_epoch = epoch;
            s.reader = thread;
        }
        std::memcpy(to, &smem[a], bytes);
    }
    void write(uint32_t a, const void* from, uint32_t bytes, int thread, const char* op) {
        mark_write(a, bytes, thread, op);
        std::memcpy(&smem[a], from, bytes);
    }
    void copy_async(uint32_t dst, const void* src, uint32_t bytes) {
        check_address(dst, 16, 16, "cp.async");
        if (bytes != 0 && bytes != 16) fail("cp.async: src-size must be 0 or 16");
        if (bytes) {
            check_global_read(src, 16);
            if (reinterpret_cast<std::uintptr_t>(src) % 16) fail("cp.async: source not 16-byte aligned");
        }
        for (uint32_t w = dst/4; w < dst/4 + 4; ++w) {
            Word& s = words[w];
            if (s.pending >= 0) fail("cp.async: overwrites a slot whose previous copy is still in flight");
            if ((s.write_epoch == epoch && s.writer != tid) || (s.read_epoch == epoch && (s.many_readers || s.reader != tid)))
                race("cp.async", w, s.write_epoch == epoch ? s.writer : s.reader, tid);
            s.pending = tid;
        }
        self().open.push_back({dst, static_cast<const char*>(src), bytes});
    }
    void commit() { self().groups.push_back(std::move(self().open)); self().open.clear(); }
    void wait(int pending) {
        Fiber& f = self();
        while (int(f.groups.size()) > pending) {
            for (const Pending& c : f.groups.front()) {
                char data[16] = {};
                if (c.bytes) std::memcpy(data, c.src, 16);
                for (uint32_t w = c.dst/4; w < c.dst/4 + 4; ++w) {
                    words[w].pending = -1;
                    words[w].writer = tid;
                    words[w].write_epoch = epoch;
                    words[w].written = true;
                }
                std::memcpy(&smem[c.dst], data, 16);
            }
            f.groups.pop_front();
        }
    }
    static void account(const char* op, const uint32_t* address, int lanes, uint32_t bytes) {
        const int per_phase = 128/int(bytes);
        long phases = 0, ideal = 0;
        for (int first = 0; first < lanes; first += per_phase) {
            std::map<uint32_t, std::vector<uint32_t>> bank;
            for (int l = first; l < std::min(lanes, first + per_phase); ++l)
                for (uint32_t b = 0; b < bytes; b += 4) {
                    const uint32_t word = (address[l] + b)/4;
                    auto& rows = bank[word % 32];
                    if (std::find(rows.begin(), rows.end(), word) == rows.end()) rows.push_back(word);
                }
            std::size_t worst = 1;
            for (const auto& b : bank) worst = std::max(worst, b.second.size());
            phases += long(worst);
            ++ideal;
        }
        std::lock_guard<std::mutex> lock(stats_mutex());
        auto& a = stats().access[op];
        a[0] += 1; a[1] += phases; a[2] += ideal;
    }

    static bool inside(const std::vector<Range>& ranges, const void* p, std::size_t bytes) {
        const char* c = static_cast<const char*>(p);
        for (const Range& r : ranges) if (c >= r.begin && c + bytes <= r.begin + r.bytes) return true;
        return false;
    }
    static void check_global_read(const void* p, std::size_t bytes) {
        if (!inside(globals().readable, p, bytes)) fail("global read outside the operands");
    }
    static void check_global_write(const void* p, std::size_t bytes) {
        if (!inside(globals().writable, p, bytes)) fail("global write outside the outputs");
    }

    std::vector<char> smem;
    std::vector<Word> words;
    std::vector<Fiber> fibers;
    std::vector<Warp> warps;
    int tid = 0, epoch = 0, at_barrier = 0, live = 0;

private:
    Fiber& self() { return fibers[std::size_t(tid)]; }
    void yield() {
        const int me = tid;
        rot_emu_switch(&fibers[std::size_t(me)].sp, scheduler_sp);
        tid = me;
    }
    void release_block() {
        at_barrier = 0;
        ++epoch;
        for (auto& f : fibers) f.waiting_block = false;
    }
    void mark_write(uint32_t a, uint32_t bytes, int thread, const char* op) {
        for (uint32_t w = a/4; w < (a + bytes + 3)/4; ++w) {
            Word& s = words[w];
            if (s.pending >= 0) fail(std::string(op) + ": writes a slot whose cp.async is in flight");
            if (s.write_epoch == epoch && s.writer != thread) race(op, w, s.writer, thread);
            if (s.read_epoch == epoch && (s.many_readers || s.reader != thread)) race(op, w, s.reader, thread);
            s.writer = thread;
            s.write_epoch = epoch;
            s.written = true;
        }
    }
    [[noreturn]] void race(const char* op, uint32_t word, int a, int b) const {
        fail(std::string(op) + ": race on shared byte " + std::to_string(word*4) + " between threads " + std::to_string(a)
             + " and " + std::to_string(b) + " in barrier interval " + std::to_string(epoch));
    }
    [[noreturn]] void deadlock() const {
        std::string at = "deadlock:";
        for (std::size_t w = 0; w < warps.size(); ++w)
            if (warps[w].arrived) at += " warp " + std::to_string(w) + " has " + std::to_string(warps[w].arrived) + " lanes at " + warps[w].op + ";";
        fail(at + " " + std::to_string(at_barrier) + " threads at the block barrier");
    }
    static void entry() {
        Block* b = current();
        (*b->body_)(b->tid);
        b = current();
        Fiber& f = b->self();
        if (!f.open.empty() || !f.groups.empty()) {
            for (const auto& group : f.groups) if (!group.empty()) fail("a thread exits with a cp.async in flight");
            if (!f.open.empty()) fail("a thread exits with an uncommitted cp.async");
        }
        f.done = true;
        --b->live;
        if (b->live > 0 && b->at_barrier == b->live) b->release_block();
        b->yield();
        fail("a finished fiber was resumed");
    }
    void* scheduler_sp = nullptr;
    const std::function<void(int)>* body_ = nullptr;
    std::mt19937 rng;
};
}
