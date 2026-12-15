// q4k_ilp_bench.cpp - how close is one Q4_K matvec to the memory roofline, and does more per-thread
// ILP help? The ledger has q4k_mv at 19.5% of roofline (4.47 ms/token). Fusing dispatches did not
// move it, so the remaining suspect is per-workgroup memory latency exposure: each thread runs a
// dependent FMA chain over 256-weight blocks with few independent loads in flight.
#include "../src/vk_rt.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>

int main(int argc, char** argv) {
    const char* kern = argc > 1 ? argv[1] : "q4k_mv";
    const uint32_t rows = argc > 2 ? (uint32_t)atoi(argv[2]) : 12288;
    const uint32_t n_in = argc > 3 ? (uint32_t)atoi(argv[3]) : 2048;
    const int iters = argc > 4 ? atoi(argv[4]) : 50;
    // nmats > 1 streams COLD matrices: the single-matrix bench re-reads 14 MB that fits in this
    // GPU's L2, so it reports L2 bandwidth, not the DRAM efficiency decode actually gets.
    const uint32_t nmats = argc > 5 ? (uint32_t)atoi(argv[5]) : 1;
    const uint32_t wbytes = rows * (n_in / 256u) * 144u;

    vk::Context ctx;
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({std::string(kern) + ".comp"});
    vk::Pipeline p = ctx.pipeline(lib, kern);

    vk::Buffer W = ctx.alloc((size_t)wbytes * nmats), X = ctx.alloc(n_in * 4), Y = ctx.alloc(rows * 4);
    std::memset(W.ptr, 1, (size_t)wbytes * nmats);
    std::memset(X.ptr, 0, n_in * 4);

    vk::Dispatch d; d.p = &p;
    d.args = {vk::Arg::B(W), vk::Arg::B(X), vk::Arg::B(Y), vk::Arg::V(n_in), vk::Arg::V(rows)};
    const uint32_t rpw = std::string(kern).find("t32") != std::string::npos ? 8u : 16u;
    d.grid[0] = (rows + rpw - 1) / rpw; d.tg[0] = 256;

    // parity: does the second kernel agree with the first within FP reordering?
    vk::Buffer Y2 = ctx.alloc(rows * 4);
    vk::Dispatch d2 = d; d2.args[2] = vk::Arg::B(Y2);
    ctx.run({d, d2});
    { const float* a = Y.as<float>(); const float* b = Y2.as<float>();
      double worst = 0; uint32_t bad = 0;
      for (uint32_t i = 0; i < rows; ++i) {
          const double e = std::fabs((double)a[i] - b[i]) / (std::fabs((double)a[i]) + 1e-6);
          if (e > worst) worst = e;
          if (e > 1e-4) ++bad;
      }
      if (std::string(kern) != "q4k_mv")
          std::fprintf(stderr, "parity vs q4k_mv: max rel %.3e, rows over 1e-4: %u/%u\n", worst, bad, rows);
    }

    ctx.run({d});                                    // warm
    std::vector<vk::Dispatch> v;
    v.reserve((size_t)iters);
    for (int i = 0; i < iters; ++i) {
        vk::Dispatch di = d;
        di.args[0] = vk::Arg::B(W, (size_t)(i % nmats) * wbytes);
        v.push_back(di);
    }
    const double ms = ctx.run(v) * 1e3 / iters;
    const double gb = (double)wbytes / 1e9;
    std::fprintf(stderr, "%s rows=%u n_in=%u nmats=%u (%.0f MB streamed)  %.3f ms/gemv  %.1f GB/s  (%.1f%% of 384 GB/s)\n",
                 kern, rows, n_in, nmats, (double)wbytes * nmats / 1e6, ms,
                 gb / (ms * 1e-3), 100.0 * gb / (ms * 1e-3) / 384.0);
    return 0;
}
