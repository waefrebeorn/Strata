// ink_q8f_pack.h - GGUF Q8_0 rows -> the fragment order of the CUDA int8 tensor-core GEMM (format 105, k_ink_gemm_q8f in cuda/ink_kernels.cuh).
// Host only, no CUDA types: the loader packs with it and the GPU test packs with it.
//
// Input: `rows` rows of a Q8_0 tensor, `cols` columns each (cols % 32 == 0), `rows` % 16 == 0; a row is cols/32 blocks of 34 bytes (fp16 d, 32 int8).
// Output (rows * cols int8 bytes, then rows * cols/32 fp16 scales):
//   qpack [rows/16][cols/32][32 lanes][16 B]: lane (g = lane >> 2, t = lane & 3) holds the four A registers of mma.m16n8k32 (s8)
//         a0 = row g, k t*4..+3   a1 = row g+8, k t*4..+3   a2 = row g, k 16+t*4..+3   a3 = row g+8, k 16+t*4..+3
//   scales [rows/16][cols/32][16] fp16: the block scale of each row of the tile.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace ink2 {

inline size_t ink_q8f_bytes(size_t rows, size_t cols) { return rows * cols + rows * (cols / 32) * 2; }

inline void ink_q8f_pack(const uint8_t* src, size_t rows, size_t cols, uint8_t* out) {
    const size_t nblk = cols / 32;
    const size_t rb = nblk * 34;
    uint8_t* q_out = out;
    uint8_t* sc_out = out + rows * cols;
    for (size_t rt = 0; rt < rows / 16; ++rt) {
        for (size_t kb = 0; kb < nblk; ++kb) {
            uint8_t* tile = q_out + (rt * nblk + kb) * 512;
            for (int lane = 0; lane < 32; ++lane) {
                const int g = lane >> 2, t = lane & 3;
                const uint8_t* s0 = src + (rt * 16 + g) * rb + kb * 34 + 2;
                const uint8_t* s1 = src + (rt * 16 + g + 8) * rb + kb * 34 + 2;
                uint8_t* o = tile + lane * 16;
                std::memcpy(o + 0, s0 + t * 4, 4);
                std::memcpy(o + 4, s1 + t * 4, 4);
                std::memcpy(o + 8, s0 + 16 + t * 4, 4);
                std::memcpy(o + 12, s1 + 16 + t * 4, 4);
            }
            for (int rr = 0; rr < 16; ++rr) {
                std::memcpy(sc_out + ((rt * nblk + kb) * 16 + rr) * 2, src + (rt * 16 + rr) * rb + kb * 34, 2);
            }
        }
    }
}

// Parallel pack over 16-row tiles (wakeup #49: sec1 assembly was
// single-threaded; tiles write disjoint ranges, output identical).
// Persistent row-range pool (wakeup #76): sec1 build dispatches per tensor
// (~600x); spawning up to 15 threads per call cost ~0.2s of churn. Workers
// pull chunks from an atomic cursor; the caller thread participates.
struct RowPool {
    std::vector<std::thread> ws;
    std::mutex m;
    std::condition_variable cv_go, cv_done;
    const std::function<void(int64_t, int64_t)>* fn = nullptr;
    int64_t rows = 0, chunk = 1;
    std::atomic<int64_t> next{0};
    int pending = 0;
    uint64_t gen = 0;
    bool stop = false;
    explicit RowPool(unsigned nworkers) {
        for (unsigned i = 0; i < nworkers; ++i) ws.emplace_back([this] { worker(); });
    }
    ~RowPool() {
        { std::lock_guard<std::mutex> lk(m); stop = true; ++gen; }
        cv_go.notify_all();
        for (auto& t : ws) t.join();
    }
    void grab() {
        for (;;) {
            int64_t r0 = next.fetch_add(chunk, std::memory_order_relaxed);
            if (r0 >= rows) return;
            (*fn)(r0, std::min(rows, r0 + chunk));
        }
    }
    void worker() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(m);
                cv_go.wait(lk, [&] { return stop || gen != seen; });
                if (stop) return;
                seen = gen;
            }
            grab();
            std::lock_guard<std::mutex> lk(m);
            if (--pending == 0) cv_done.notify_one();
        }
    }
    // fn(r0, r1) over [0, rows); caller thread participates.
    void run(int64_t nrows, int64_t nchunks_hint, const std::function<void(int64_t, int64_t)>& f) {
        {
            std::lock_guard<std::mutex> lk(m);
            fn = &f; rows = nrows;
            chunk = std::max<int64_t>(1, (nrows + nchunks_hint - 1) / std::max<int64_t>(1, nchunks_hint));
            next.store(0, std::memory_order_relaxed);
            pending = (int)ws.size();
            ++gen;
        }
        cv_go.notify_all();
        grab();
        std::unique_lock<std::mutex> lk(m);
        cv_done.wait(lk, [&] { return pending == 0; });
        fn = nullptr;
    }
};

inline void ink_q8f_pack_par(const uint8_t* src, size_t rows, size_t cols, uint8_t* out, unsigned nt, RowPool* pool = nullptr) {
    const size_t nrt = rows / 16;
    if (nt <= 1 || nrt < 2 || rows * cols < (1ull << 20)) { ink_q8f_pack(src, rows, cols, out); return; }
    const size_t nblk = cols / 32;
    const size_t rb = nblk * 34;
    uint8_t* q_out = out;
    uint8_t* sc_out = out + rows * cols;
    auto run = [&](size_t rt0, size_t rt1) {
        for (size_t rt = rt0; rt < rt1; ++rt) {
            for (size_t kb = 0; kb < nblk; ++kb) {
                uint8_t* tile = q_out + (rt * nblk + kb) * 512;
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2, t = lane & 3;
                    const uint8_t* s0 = src + (rt * 16 + g) * rb + kb * 34 + 2;
                    const uint8_t* s1 = src + (rt * 16 + g + 8) * rb + kb * 34 + 2;
                    uint8_t* o = tile + lane * 16;
                    std::memcpy(o + 0, s0 + t * 4, 4);
                    std::memcpy(o + 4, s1 + t * 4, 4);
                    std::memcpy(o + 8, s0 + 16 + t * 4, 4);
                    std::memcpy(o + 12, s1 + 16 + t * 4, 4);
                }
                for (int rr = 0; rr < 16; ++rr) {
                    std::memcpy(sc_out + ((rt * nblk + kb) * 16 + rr) * 2, src + (rt * 16 + rr) * rb + kb * 34, 2);
                }
            }
        }
    };
    if (pool && !std::getenv("STRATA_VK_NO_RANGE_POOL")) {
        std::function<void(int64_t, int64_t)> f = [&](int64_t r0, int64_t r1) { run((size_t)r0, (size_t)r1); };
        pool->run((int64_t)nrt, (int64_t)nt * 4, f);
        return;
    }
    if (nt > nrt) nt = (unsigned)nrt;
    const size_t chunk = (nrt + nt - 1) / nt;
    std::vector<std::thread> spawns;
    for (unsigned t = 1; t < nt; ++t) {
        const size_t r0 = (size_t)t * chunk, r1 = std::min(nrt, r0 + chunk);
        if (r0 >= r1) break;
        spawns.emplace_back([&run, r0, r1] { run(r0, r1); });
    }
    run(0, std::min(nrt, chunk));
    for (auto& th : spawns) th.join();
}


}  // namespace ink2
