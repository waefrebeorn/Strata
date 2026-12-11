// q4_rms_norm_test.cpp - parity gate for q4/q4_rms_norm.comp vs CPU oracle
// (mean-of-squares in double, eps=1e-6 from GGUF metadata). Shapes: D=2048
// (hidden) rows=13 odd, D=512, D=256. Exit 0 = PASS.
#include "../src/vk_rt.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static uint32_t rng_state = 0x51ab3fu;
static float rng_f() {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return (float)((rng_state >> 8) & 0xFFFFFF) / 16777216.0f * 4.0f - 2.0f;
}

int main() {
    vk::Context ctx;
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"q4_rms_norm.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "q4_rms_norm");
    const float eps = 1e-6f;
    int bad = 0;
    for (uint32_t D : {2048u, 512u, 256u}) {
        const uint32_t rows = 13;
        std::vector<float> x((size_t)rows * D), w(D), y((size_t)rows * D);
        for (auto& v : x) v = rng_f();
        for (auto& v : w) v = rng_f() * 0.5f;
        vk::Buffer bx = ctx.alloc(x.size() * 4);
        vk::Buffer bw = ctx.alloc(w.size() * 4);
        vk::Buffer by = ctx.alloc(y.size() * 4);
        std::memcpy(bx.ptr, x.data(), x.size() * 4);
        std::memcpy(bw.ptr, w.data(), w.size() * 4);
        vk::Dispatch d;
        d.p = &p;
        d.args.push_back(vk::Arg::B(bx));
        d.args.push_back(vk::Arg::B(bw));
        d.args.push_back(vk::Arg::B(by));
        d.args.push_back(vk::Arg::V(D));
        d.args.push_back(vk::Arg::V(eps));
        d.grid[0] = rows;
        d.tg[0] = 256;
        ctx.run({d});
        const float* gy = by.as<float>();
        double max_rel = 0.0;
        for (uint32_t r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (uint32_t i = 0; i < D; ++i) ss += (double)x[r * D + i] * x[r * D + i];
            double inv = 1.0 / std::sqrt(ss / D + eps);
            for (uint32_t i = 0; i < D; ++i) {
                double want = x[r * D + i] * inv * w[i];
                double rel = std::fabs(gy[r * D + i] - want) / (std::fabs(want) + 1e-6);
                if (rel > max_rel) max_rel = rel;
                if (!std::isfinite(gy[r * D + i])) ++bad;
            }
        }
        std::fprintf(stderr, "D=%u rows=%u max_rel=%.3g\n", D, rows, max_rel);
        if (max_rel > 1e-4) ++bad;
    }
    if (bad) { std::fprintf(stderr, "FAIL\n"); return 1; }
    std::fprintf(stderr, "PASS q4_rms_norm\n");
    return 0;
}
