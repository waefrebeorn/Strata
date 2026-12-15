// q4k_mvk4_bench.cpp - the K-row contract on REAL distinct data: four separate x rows through one
// q4k_mvk4 dispatch (weight block decoded once) vs four q4k_mv_ilp dispatches (the M=1 path).
// Unlike the in-engine bench form (stride 0, row 0 stored) this uses four different x rows and four
// separate output rows, so it is parity-checkable per row and the arithmetic cannot be folded together.
#include "../src/vk_rt.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const uint32_t rows = argc > 1 ? (uint32_t)atoi(argv[1]) : 2048;   // attn_q-like output rows
    const uint32_t n_in = argc > 2 ? (uint32_t)atoi(argv[2]) : 8192;   // input width
    const int iters = argc > 3 ? atoi(argv[3]) : 50;
    const uint32_t K = argc > 4 ? (uint32_t)atoi(argv[4]) : 4;
    const char* kn = K == 8 ? "q4k_mvk8" : "q4k_mvk4";
    const std::string kc = std::string(kn) + ".comp";
    const uint32_t wbytes = rows * (n_in / 256u) * 144u;

    vk::Context ctx;
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"q4k_mv_ilp.comp", kc.c_str()});
    vk::Pipeline p1 = ctx.pipeline(lib, "q4k_mv_ilp");
    vk::Pipeline p4 = ctx.pipeline(lib, kn);

    vk::Buffer W = ctx.alloc(wbytes), X = ctx.alloc((size_t)n_in * 4 * K), Y1 = ctx.alloc((size_t)rows * 4 * K), Y4 = ctx.alloc((size_t)rows * 4 * K);
    std::memset(W.ptr, 0x11, wbytes);
    float* x = X.as<float>();
    for (size_t i = 0; i < (size_t)n_in * K; ++i) x[i] = (float)((int)(i % 37) - 18) * 0.01f;  // 4 distinct rows

    vk::Dispatch d1; d1.p = &p1;
    d1.args = {vk::Arg::B(W), vk::Arg::B(X), vk::Arg::B(Y1), vk::Arg::V(n_in), vk::Arg::V(rows)};
    d1.grid[0] = (rows + 15u) / 16u; d1.tg[0] = 256;

    vk::Dispatch d4; d4.p = &p4;
    d4.args = {vk::Arg::B(W), vk::Arg::B(X), vk::Arg::B(Y4), vk::Arg::V(n_in), vk::Arg::V(rows), vk::Arg::V(1.0f)};
    d4.grid[0] = (rows + 15u) / 16u; d4.tg[0] = 256;

    // parity: Y4[r*rows + i] must equal the single-row result for x row r at output i
    std::vector<vk::Dispatch> par;
    for (uint32_t r = 0; r < K; ++r) {
        vk::Dispatch dr = d1;
        dr.args[1] = vk::Arg::B(X, (size_t)r * n_in * 4);
        dr.args[2] = vk::Arg::B(Y1, (size_t)r * rows * 4);
        par.push_back(dr);
    }
    par.push_back(d4);
    ctx.run(par);
    { const float* a = Y1.as<float>(); const float* b = Y4.as<float>();
      double worst = 0; uint32_t bad = 0;
      for (uint32_t r = 0; r < K; ++r) for (uint32_t i = 0; i < rows; ++i) {
          const double e = std::fabs((double)a[(size_t)r * rows + i] - b[(size_t)r * rows + i])
                         / (std::fabs((double)a[(size_t)r * rows + i]) + 1e-6);
          if (e > worst) worst = e;
          if (e > 1e-4) ++bad;
      }
      std::fprintf(stderr, "parity K=%u vs %ux single (%u distinct rows): max rel %.3e, over-1e-4 %u/%u\n", K, K, K, worst, bad, K * rows); }

    // timing: a = one single-row dispatch, b = one K=4 dispatch (four rows)
    ctx.run({d1}); ctx.run({d4});
    std::vector<vk::Dispatch> v1, v4;
    for (int i = 0; i < iters; ++i) { v1.push_back(d1); v4.push_back(d4); }
    const double ms1 = ctx.run(v1) * 1e3 / iters;
    const double ms4 = ctx.run(v4) * 1e3 / iters;
    const double gb = (double)wbytes / 1e9;
    std::fprintf(stderr, "rows=%u n_in=%u K=%u  q4k_mv_ilp %.3f ms/row (%.1f GB/s)  %s %.3f ms/%u = %.3f ms/row (%.1f GB/s)  K rows cost %.3fx one (%.3fx per row)\n",
                 rows, n_in, K, ms1, gb / (ms1 * 1e-3), kn, ms4, K, ms4 / K, K * gb / (ms4 * 1e-3), ms4 / ms1, ms4 / (ms1 * K));
    return 0;
}
