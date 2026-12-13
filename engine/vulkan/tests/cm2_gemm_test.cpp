// leg176 probe: cm2 workgroup GEMM parity+timing at prefill shapes.
#include "../src/vk_rt.h"
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <vector>
static uint16_t f2h(float v) { uint32_t b; std::memcpy(&b, &v, 4); uint32_t s = (b >> 31) & 1u; int e = (int)((b >> 23) & 0xff) - 112; uint32_t m = (b & 0x7fffffu) >> 13; if (e <= 0) return (uint16_t)(s << 15); if (e > 30) return (uint16_t)((s << 15) | (31u << 10)); return (uint16_t)((s << 15) | ((uint32_t)e << 10) | m); }
static float h2f(uint16_t h) { uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff; uint32_t b = s | ((e + 112) << 23) | (m << 13); if (e == 31) b = s | (0xff << 23) | (m << 13); if (e == 0) b = s; float f; std::memcpy(&f, &b, 4); return f; }
static uint32_t rng_s = 0x9e3779b9u;
static float rng_f() { rng_s ^= rng_s << 13; rng_s ^= rng_s >> 17; rng_s ^= rng_s << 5; return (rng_s / 4294967296.0f) - 0.5f; }
static int fails = 0;
static void shape(vk::Context& ctx, int lib, uint32_t M, uint32_t N, uint32_t K, uint32_t TM, uint32_t TN, uint32_t TK) {
    vk::Constants cst;
    cst.u(0, M).u(1, N).u(2, K).u(3, TM).u(4, TN).u(5, TK);
    vk::Pipeline p = ctx.pipeline(lib, "cm2_gemm", cst);
    std::vector<uint16_t> a((size_t)M * K), b((size_t)K * N);
    std::vector<float> af((size_t)M * K), bf((size_t)K * N);
    for (size_t i = 0; i < a.size(); ++i) { a[i] = f2h(rng_f() * 0.02f); af[i] = h2f(a[i]); }
    for (size_t i = 0; i < b.size(); ++i) { b[i] = f2h(rng_f() * 0.02f); bf[i] = h2f(b[i]); }
    vk::Buffer ba = ctx.alloc(a.size() * 2), bb = ctx.alloc(b.size() * 2), bd = ctx.alloc((size_t)M * N * 4);
    std::memcpy(ba.ptr, a.data(), a.size() * 2);
    std::memcpy(bb.ptr, b.data(), b.size() * 2);
    vk::Dispatch d; d.p = &p;
    d.args = {vk::Arg::B(ba), vk::Arg::B(bb), vk::Arg::B(bd)};
    d.grid[0] = (N + TN - 1) / TN; d.grid[1] = (M + TM - 1) / TM; d.tg[0] = 256;
    ctx.run({d});
    double se = 0, sa = 0;
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t n = 0; n < N; ++n) {
            double s = 0;
            for (uint32_t k = 0; k < K; ++k) s += (double)af[(size_t)m * K + k] * bf[(size_t)k * N + n];
            double got = bd.as<float>()[(size_t)m * N + n];
            se += (s - got) * (s - got); sa += s * s;
        }
    double rel = std::sqrt(se / std::max(1e-30, sa));
    std::vector<vk::Dispatch> tape(20, d);
    ctx.run_graph(tape);
    double ms = ctx.run_graph(tape) * 1000.0 / 20.0;
    double tf = 2.0 * M * N * K / (ms / 1000.0) / 1e12;
    std::fprintf(stderr, "cm2 M=%u N=%u K=%u T=%ux%ux%u relRMS=%.3g %.3fms %.2f TFLOPS\n", M, N, K, TM, TN, TK, rel, ms, tf);
    if (rel > 1e-3) ++fails;
}
int main(int argc, char** argv) {
    vk::Context ctx; ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"cm2_gemm.comp"});
    uint32_t TM = 128, TN = 128, TK = 32;
    if (argc > 3) { TM = std::atoi(argv[1]); TN = std::atoi(argv[2]); TK = std::atoi(argv[3]); }
    shape(ctx, lib, 512, 2048, 2048, TM, TN, TK);
    shape(ctx, lib, 512, 12288, 2048, TM, TN, TK);
    shape(ctx, lib, 2048, 2048, 2048, TM, TN, TK);
    std::printf("%s cm2_gemm\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
