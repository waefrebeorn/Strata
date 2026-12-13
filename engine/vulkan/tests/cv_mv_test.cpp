// leg175 probe: VK_NV_cooperative_vector GEMV (fp16 weights/acts) vs CPU oracle.
#include "../src/vk_rt.h"
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
static uint16_t f2h(float v) { uint32_t b; std::memcpy(&b, &v, 4); uint32_t s = (b >> 31) & 1u; int e = (int)((b >> 23) & 0xff) - 112; uint32_t m = (b & 0x7fffffu) >> 13; if (e <= 0) return (uint16_t)(s << 15); if (e > 30) return (uint16_t)((s << 15) | (31u << 10)); return (uint16_t)((s << 15) | ((uint32_t)e << 10) | m); }
static float h2f(uint16_t h) { uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff; uint32_t b = s | ((e + 112) << 23) | (m << 13); if (e == 31) b = s | (0xff << 23) | (m << 13); if (e == 0) b = s; float f; std::memcpy(&f, &b, 4); return f; }
static uint32_t rng_s = 0x9e3779b9u;
static float rng_f() { rng_s ^= rng_s << 13; rng_s ^= rng_s >> 17; rng_s ^= rng_s << 5; return (rng_s / 4294967296.0f) - 0.5f; }
int main() {
    vk::Context ctx;
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"cv_mv.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "cv_mv");
    std::fprintf(stderr, "coopvec=%d\n", (int)ctx.has_cooperative_vector());
    const uint32_t ROWS = 8192, NIN = 256;
    std::vector<uint16_t> w((size_t)ROWS * NIN), xh(NIN);
    std::vector<float> wf((size_t)ROWS * NIN), xf(NIN);
    for (size_t i = 0; i < w.size(); ++i) { float f = rng_f() * 0.05f; w[i] = f2h(f); wf[i] = h2f(w[i]); }
    for (uint32_t i = 0; i < NIN; ++i) { xf[i] = rng_f(); xh[i] = f2h(xf[i]); xf[i] = h2f(xh[i]); }
    vk::Buffer bw = ctx.coopvec_convert(w.data(), ROWS, NIN, NIN * 2, 0, 0);  // leg175: InferencingOptimal
    if (!bw.ptr) { std::fprintf(stderr, "convert failed\n"); return 2; }
    vk::Buffer bx = ctx.alloc(xh.size() * 2), bo = ctx.alloc(ROWS * 4);
    std::memcpy(bx.ptr, xh.data(), xh.size() * 2);
    vk::Dispatch d; d.p = &p;
    d.args = {vk::Arg::B(bw), vk::Arg::B(bx), vk::Arg::B(bo), vk::Arg::V(ROWS), vk::Arg::V(NIN)};
    d.grid[0] = (ROWS + 255) / 256; d.tg[0] = 32;
    ctx.run({d});
    double se = 0, sa = 0; int bad = 0;
    for (uint32_t r = 0; r < ROWS; ++r) {
        double a = 0;
        for (uint32_t j = 0; j < NIN; ++j) a += (double)wf[(size_t)r * NIN + j] * (double)xf[j];
        double got = bo.as<float>()[r];
        se += (a - got) * (a - got); sa += a * a;
        if (std::fabs(a - got) > 2e-2 * std::max(1e-6, std::fabs(a))) ++bad;
    }
    double relrms = std::sqrt(se / std::max(1e-30, sa));
    std::fprintf(stderr, "parity: rows=%u n_in=%u relRMS=%.3g bad=%d\n", ROWS, NIN, relrms, bad);
    std::vector<vk::Dispatch> tape(100, d);
    ctx.run_graph(tape);
    double ms = ctx.run_graph(tape) * 1000.0 / 100.0;
    double gb = (double)ROWS * NIN * 2 / 1e9;
    std::fprintf(stderr, "timing: %ux%u %.3fms %.1f GB/s\n", ROWS, NIN, ms, gb / (ms / 1000.0));
    std::printf("%s cv_mv\n", relrms > 2e-2 ? "FAIL" : "PASS");
    return relrms > 2e-2;
}
