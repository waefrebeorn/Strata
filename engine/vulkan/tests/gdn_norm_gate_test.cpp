// gdn_norm_gate_test.cpp - gate for gdn_norm_gate.comp vs double oracle
// (per-head RMSNorm with shared gamma, then sigmoid(z); wubu_qwen4_layer.c
// order). Real shape 32 heads x 128. Exit 0 = PASS.
#include "../src/vk_rt.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint32_t rng_state = 0x77d1u;
static float rng_f() {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return (float)((rng_state >> 8) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f;
}

int main() {
    vk::Context ctx;
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"gdn_norm_gate.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "gdn_norm_gate");

    const uint32_t NVH = 32, DV = 128;
    const float eps = 1e-6f;
    std::vector<float> y((size_t)NVH * DV), z((size_t)NVH * DV), n(DV);
    for (auto& v : y) v = rng_f() * 3.0f;
    for (auto& v : z) v = rng_f() * 2.0f;
    for (auto& v : n) v = 1.0f + rng_f() * 0.5f;
    vk::Buffer by = ctx.alloc(y.size() * 4), bz = ctx.alloc(z.size() * 4), bn = ctx.alloc(n.size() * 4);
    std::memcpy(by.ptr, y.data(), y.size() * 4);
    std::memcpy(bz.ptr, z.data(), z.size() * 4);
    std::memcpy(bn.ptr, n.data(), n.size() * 4);
    vk::Dispatch d; d.p = &p;
    d.args = {vk::Arg::B(by), vk::Arg::B(bz), vk::Arg::B(bn),
              vk::Arg::V(NVH), vk::Arg::V(DV), vk::Arg::V(eps)};
    d.grid[0] = NVH; d.tg[0] = 128;
    ctx.run({d});
    const float* gy = by.as<float>();
    double worst = 0.0;
    int bad = 0;
    for (uint32_t h = 0; h < NVH; ++h) {
        double ss = 0.0;
        for (uint32_t i = 0; i < DV; ++i) ss += (double)y[h * DV + i] * y[h * DV + i];
        double inv = 1.0 / std::sqrt(ss / DV + eps);
        for (uint32_t i = 0; i < DV; ++i) {
            double want = y[h * DV + i] * inv * n[i] * (1.0 / (1.0 + std::exp(-(double)z[h * DV + i])));
            double rel = std::fabs(gy[h * DV + i] - want) / (std::fabs(want) + 1e-6);
            if (rel > worst) worst = rel;
            if (!std::isfinite(gy[h * DV + i])) ++bad;
        }
    }
    std::fprintf(stderr, "worst_rel=%.3g bad=%d\n", worst, bad);
    if (bad || worst > 1e-4) return 1;
    std::fprintf(stderr, "PASS gdn_norm_gate\n");
    return 0;
}
