// gdn_prep_test.cpp - parity gate for gdn_prep_conv/shift/l2 vs a double
// oracle mirroring wubu_gdn_prep.c (corrected 2026-12-11 conventions:
// weight c*d_conv+t, state time-major). Two sequential tokens exercise the
// conv-state carry. Shapes: real Qwen4 (2048/4096/4/16/128) + small.
// Exit 0 = PASS.
#include "../src/vk_rt.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint32_t rng_state = 0x9a41u;
static float rng_f() {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return (float)((rng_state >> 8) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f;
}

struct Case { uint32_t kd, vd, dc, nk, dk; const char* label; };

int main() {
    vk::Context ctx;
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"gdn_prep_conv.comp", "gdn_prep_shift.comp", "gdn_prep_l2.comp"});
    vk::Pipeline pcv = ctx.pipeline(lib, "gdn_prep_conv");
    vk::Pipeline psh = ctx.pipeline(lib, "gdn_prep_shift");
    vk::Pipeline pl2 = ctx.pipeline(lib, "gdn_prep_l2");

    const float eps = 1e-6f;
    int bad = 0;
    // NOTE: gdn_prep_l2 is specialized to d_k=128 (local_size_x=128), the
    // real Qwen4 geometry; both cases keep dk=128.
    for (Case cs : {Case{2048, 4096, 4, 16, 128, "Qwen4 real"}, Case{256, 512, 4, 2, 128, "small d128"}}) {
        const uint32_t conv_dim = 2 * cs.kd + cs.vd;
        const uint32_t ns = cs.dc - 1;
        std::vector<float> cw((size_t)cs.dc * conv_dim);
        for (auto& v : cw) v = rng_f() * 0.3f;
        std::vector<float> state((size_t)ns * conv_dim, 0.0f);
        std::vector<float> ref_state = state;
        vk::Buffer bcw = ctx.alloc(cw.size() * 4);
        vk::Buffer bst = ctx.alloc(state.size() * 4);
        vk::Buffer bqkv = ctx.alloc(conv_dim * 4);
        vk::Buffer bz = ctx.alloc(cs.vd * 4);
        std::memcpy(bcw.ptr, cw.data(), cw.size() * 4);

        double worst = 0.0;
        for (int step = 0; step < 2; ++step) {
            std::vector<float> qkvz(conv_dim + cs.vd);
            for (auto& v : qkvz) v = rng_f();
            // oracle (double, corrected semantics)
            std::vector<double> refqkv(conv_dim), refz(cs.vd);
            for (uint32_t c = 0; c < conv_dim; ++c) {
                double acc = 0.0;
                for (uint32_t t = 0; t < ns; ++t)
                    acc += (double)cw[(size_t)c * cs.dc + t] * ref_state[(size_t)t * conv_dim + c];
                acc += (double)cw[(size_t)c * cs.dc + ns] * qkvz[c];
                refqkv[c] = acc / (1.0 + std::exp(-acc));
            }
            for (uint32_t t = 0; t + 1 < ns; ++t)
                std::memcpy(&ref_state[(size_t)t * conv_dim], &ref_state[(size_t)(t + 1) * conv_dim], conv_dim * 4);
            if (ns) std::memcpy(&ref_state[(size_t)(ns - 1) * conv_dim], qkvz.data(), conv_dim * 4);
            for (uint32_t h = 0; h < cs.nk; ++h) {
                for (int which = 0; which < 2; ++which) {
                    double ss = 0.0;
                    uint32_t off = which * cs.kd + h * cs.dk;
                    for (uint32_t i = 0; i < cs.dk; ++i) ss += refqkv[off + i] * refqkv[off + i];
                    double inv = 1.0 / std::sqrt(ss + eps);
                    for (uint32_t i = 0; i < cs.dk; ++i) refqkv[off + i] *= inv;
                }
            }
            for (uint32_t c = 0; c < cs.vd; ++c) refz[c] = qkvz[conv_dim + c];

            vk::Buffer bqkvz = ctx.alloc(qkvz.size() * 4);
            std::memcpy(bqkvz.ptr, qkvz.data(), qkvz.size() * 4);
            vk::Dispatch d1; d1.p = &pcv;
            d1.args = {vk::Arg::B(bqkvz), vk::Arg::B(bcw), vk::Arg::B(bst), vk::Arg::B(bqkv), vk::Arg::B(bz),
                       vk::Arg::V(conv_dim), vk::Arg::V(cs.vd), vk::Arg::V(cs.dc)};
            d1.grid[0] = (conv_dim + cs.vd + 255) / 256; d1.tg[0] = 256;
            vk::Dispatch d2; d2.p = &psh;
            d2.args = {vk::Arg::B(bqkvz), vk::Arg::B(bst), vk::Arg::V(conv_dim), vk::Arg::V(cs.dc), vk::Arg::V(1u), vk::Arg::V(conv_dim + cs.vd)};
            d2.grid[0] = (conv_dim + 255) / 256; d2.tg[0] = 256;
            vk::Dispatch d3; d3.p = &pl2;
            d3.args = {vk::Arg::B(bqkv), vk::Arg::V(cs.kd), vk::Arg::V(cs.dk), vk::Arg::V(eps), vk::Arg::V(conv_dim)};
            d3.grid[0] = cs.nk; d3.grid[1] = 2; d3.tg[0] = cs.dk;
            ctx.run({d1, d2, d3});

            const float* gq = bqkv.as<float>();
            const float* gz = bz.as<float>();
            const float* gst = bst.as<float>();
            for (uint32_t c = 0; c < conv_dim; ++c) {
                double d = std::fabs(gq[c] - refqkv[c]) / (std::fabs(refqkv[c]) + 1e-9);
                if (d > worst) worst = d;
                if (!std::isfinite(gq[c])) ++bad;
                if (d > 1e-3 && bad < 3) {
                    std::fprintf(stderr, "  qkv mismatch step=%d c=%u got=%.6g want=%.6g\n", step, c, gq[c], refqkv[c]);
                    ++bad;
                }
            }
            for (uint32_t c = 0; c < cs.vd; ++c)
                if (std::fabs(gz[c] - refz[c]) > worst) worst = std::fabs(gz[c] - refz[c]);
            for (size_t i = 0; i < state.size(); ++i) {
                double d = std::fabs(gst[i] - ref_state[i]) / (std::fabs(ref_state[i]) + 1e-9);
                if (d > worst) worst = d;
            }
        }
        std::fprintf(stderr, "%s: worst_rel=%.3g\n", cs.label, worst);
        if (worst > 1e-4) ++bad;
    }
    if (bad) return 1;
    std::fprintf(stderr, "PASS gdn_prep (vk)\n");
    return 0;
}
