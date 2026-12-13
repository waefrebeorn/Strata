// leg176 probe: cm2_gemm2 (runner orientation, BF16 W) via act_f16.
#include "../src/vk_rt.h"
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
static uint16_t f2h(float v) { uint32_t b; std::memcpy(&b, &v, 4); uint32_t s = (b >> 31) & 1u; int e = (int)((b >> 23) & 0xff) - 112; uint32_t m = (b & 0x7fffffu) >> 13; if (e <= 0) return (uint16_t)(s << 15); if (e > 30) return (uint16_t)((s << 15) | (31u << 10)); return (uint16_t)((s << 15) | ((uint32_t)e << 10) | m); }
static float h2f(uint16_t h) { uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff; uint32_t b = s | ((e + 112) << 23) | (m << 13); if (e == 31) b = s | (0xff << 23) | (m << 13); if (e == 0) b = s; float f; std::memcpy(&f, &b, 4); return f; }
static uint16_t f2bf(float f) { uint32_t b; std::memcpy(&b, &f, 4); return (uint16_t)(b >> 16); }
static float bf2f(uint16_t u) { uint32_t b = (uint32_t)u << 16; float f; std::memcpy(&f, &b, 4); return f; }
static uint32_t rng_s = 0x9e3779b9u;
static float rng_f() { rng_s ^= rng_s << 13; rng_s ^= rng_s >> 17; rng_s ^= rng_s << 5; return (rng_s / 4294967296.0f) - 0.5f; }
static int fails = 0;
static void shape(vk::Context& ctx, int lgemm, int lact, uint32_t M, uint32_t N, uint32_t K, uint32_t TM, uint32_t TN, uint32_t TK) {
    vk::Constants cst;
    cst.u(0, M).u(1, N).u(2, K).u(3, TM).u(4, TN).u(5, TK).u(6, K).u(7, N);
    vk::Pipeline pg = ctx.pipeline(lgemm, "cm2_gemm2", cst);
    vk::Pipeline pa = ctx.pipeline(lact, "act_f16t");
    std::vector<float> xf((size_t)M * K);
    std::vector<uint16_t> wf((size_t)N * K);
    std::vector<float> xfr((size_t)M * K), wfr((size_t)N * K);
    for (size_t i = 0; i < xf.size(); ++i) { xf[i] = rng_f(); xfr[i] = h2f(f2h(xf[i])); }
    for (size_t i = 0; i < wf.size(); ++i) { wf[i] = f2bf(rng_f() * 0.02f); wfr[i] = bf2f(wf[i]); }
    std::vector<uint16_t> wf16(wf.size());
    for (size_t i = 0; i < wf.size(); ++i) { wf16[i] = f2h(bf2f(wf[i])); wfr[i] = h2f(wf16[i]); }  // leg176 v2: F16 weights (exact for bf16->f16 in-range)
    vk::Buffer bx = ctx.alloc(xf.size() * 4), bx16 = ctx.alloc(xf.size() * 2), bw = ctx.alloc(wf.size() * 2), bd = ctx.alloc((size_t)M * N * 4);
    std::memcpy(bx.ptr, xf.data(), xf.size() * 4);
    std::memcpy(bw.ptr, wf16.data(), wf.size() * 2);
    vk::Dispatch da; da.p = &pa;
    da.args = {vk::Arg::B(bx), vk::Arg::B(bx16), vk::Arg::V(M), vk::Arg::V(K), vk::Arg::V(K)};
    da.grid[0] = (M * K + 255) / 256; da.tg[0] = 256;
    vk::Dispatch d; d.p = &pg;
    d.args = {vk::Arg::B(bw), vk::Arg::B(bx16), vk::Arg::B(bd)};  // leg176: W, XT, D
    d.grid[0] = (N + TN - 1) / TN; d.grid[1] = (M + TM - 1) / TM; d.tg[0] = 256;
    ctx.run({da, d});
    double se = 0, sa = 0;
    for (uint32_t m = 0; m < M; m += 37)
        for (uint32_t n = 0; n < N; ++n) {
            double s = 0;
            for (uint32_t k = 0; k < K; ++k) s += (double)xfr[(size_t)m * K + k] * wfr[(size_t)n * K + k];
            double got = bd.as<float>()[(size_t)m * N + n];
            if (m == 0 && n < 4) std::fprintf(stderr, "d[%u]=%.6g want=%.6g\n", n, got, s);
            se += (s - got) * (s - got); sa += s * s;
        }
    double rel = std::sqrt(se / sa);
    std::vector<vk::Dispatch> tape;
    for (int i = 0; i < 20; ++i) { tape.push_back(da); tape.push_back(d); }
    ctx.run_graph(tape);
    double ms = ctx.run_graph(tape) * 1000.0 / 20.0;
    double tf = 2.0 * M * N * K / (ms / 1000.0) / 1e12;
    std::fprintf(stderr, "cm2pf M=%u N=%u K=%u T=%ux%ux%u relRMS=%.3g %.3fms %.2f TFLOPS (incl act_f16)\n", M, N, K, TM, TN, TK, rel, ms, tf);
    if (rel > 1e-3) ++fails;
}
int main() {
    vk::Context ctx; ctx.kernel_dir = "shaders/q4";
    int lg = ctx.compile({"cm2_gemm2.comp"}), la = ctx.compile({"act_f16t.comp"});
    shape(ctx, lg, la, 512, 8192, 2048, 128, 128, 64);
    shape(ctx, lg, la, 512, 2048, 2048, 128, 128, 64);
    shape(ctx, lg, la, 512, 12288, 2048, 128, 128, 64);
    std::printf("%s cm2_pf\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
