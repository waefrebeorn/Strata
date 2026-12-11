// f32_mv_test.cpp - parity gate for warp-per-row F32 matvec (canonical f32_mv).
// CPU double oracle; shapes: 37x2048 parity, 256x2048 router-shape timing.
#include "../src/vk_rt.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static float frand(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return (float)((s >> 8) & 0xFFFFFF) / (float)0x800000 - 1.0f;
}

static int run_case(vk::Context& pipe_ctx, vk::Pipeline& p, uint32_t rows, uint32_t nin, bool timing) {
    std::vector<float> W((size_t)rows * nin), X(nin), ref(rows, 0.0f);
    uint32_t s = 12345;
    for (auto& v : W) v = frand(s) * 0.05f;
    for (auto& v : X) v = frand(s);
    for (uint32_t r = 0; r < rows; ++r) {
        double a = 0;
        for (uint32_t j = 0; j < nin; ++j) a += (double)W[(size_t)r * nin + j] * X[j];
        ref[r] = (float)a;
    }
    vk::Buffer bW = pipe_ctx.alloc(W.size() * 4), bX = pipe_ctx.alloc(nin * 4), bY = pipe_ctx.alloc(rows * 4);
    std::memcpy(bW.ptr, W.data(), W.size() * 4);
    std::memcpy(bX.ptr, X.data(), nin * 4);
    vk::Dispatch d; d.p = &p;
    d.args = {vk::Arg::B(bW), vk::Arg::B(bX), vk::Arg::B(bY), vk::Arg::V(nin), vk::Arg::V(rows), vk::Arg::V(0u), vk::Arg::V(rows)};
    d.grid[0] = (rows + 7) / 8; d.tg[0] = 256;
    if (timing) {
        std::vector<vk::Dispatch> tape(100, d);
        double best = 1e30;
        for (int i = 0; i < 3; ++i) { double t = pipe_ctx.run_graph(tape) / 100.0; if (t < best) best = t; }
        std::printf("timing: %ux%u %.3f ms %.1f GB/s (report-only)\n", rows, nin, best * 1e3,
                    (double)W.size() * 4 / (best * 1e3 * 1e-3) / 1e9);
        return 0;
    }
    pipe_ctx.run({d});
    const float* got = bY.as<float>();
    double mx = 0, num = 0, den = 0; int bad = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        if (!std::isfinite(got[r])) bad++;
        num += (double)(got[r] - ref[r]) * (got[r] - ref[r]);
        den += (double)ref[r] * ref[r];
        mx = std::fmax(mx, std::fabs((double)got[r] - ref[r]) / (std::fabs((double)ref[r]) + 1e-6));
    }
    double relrms = std::sqrt(num / (den + 1e-30));
    std::printf("parity: rows=%u n_in=%u relRMS=%.3g max_rel=%.3g bad=%d\n", rows, nin, relrms, mx, bad);
    if (!(relrms <= 1e-4) || bad) { std::printf("FAIL f32_mv\n"); return 1; }
    return 0;
}

int main() {
    vk::Context ctx;
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"f32_mv.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "f32_mv");
    int rc = run_case(ctx, p, 37, 2048, false);
    rc |= run_case(ctx, p, 256, 2048, true);
    rc |= run_case(ctx, p, 8192, 2048, true);
    if (!rc) std::printf("PASS f32_mv\n");
    return rc;
}
