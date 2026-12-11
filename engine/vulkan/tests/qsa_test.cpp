// qsa_test.cpp - gates for qsa_rope_norm + qsa_attn vs double oracles
// (wubu_q4_attn.c semantics: per-head rms+gamma, NeoX-half RoPE, blocked
// GQA h/group, online softmax == exact softmax, sigmoid output gate).
// Shapes: heads=16, kv=2, hd=256; attn at pos=0 and pos=300 (2 blocks).
// Exit 0 = PASS.
#include "../src/vk_rt.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint32_t rng_state = 0x44c1u;
static float rng_f() {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return (float)((rng_state >> 8) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f;
}
static double worst_rel(const float* got, const double* want, size_t n) {
    double mx = 0.0;
    for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(want[i]));
    double w = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double r = std::fabs(got[i] - want[i]) / (std::fabs(want[i]) + 1e-3 * mx + 1e-9);
        if (r > w) w = r;
    }
    return w;
}

int main() {
    vk::Context ctx;
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"qsa_rope_norm.comp", "qsa_attn.comp"});
    vk::Pipeline prope = ctx.pipeline(lib, "qsa_rope_norm");
    vk::Pipeline pattn = ctx.pipeline(lib, "qsa_attn");

    const uint32_t NH = 16, NKV = 2, HD = 256, RD = 256;
    const float eps = 1e-6f;
    int bad = 0;

    // --- rope_norm ---
    {
        const uint32_t pos = 17;
        const float base = 10000000.0f;
        std::vector<float> v((size_t)NH * HD), g(HD);
        for (auto& t : v) t = rng_f() * 2.0f;
        for (auto& t : g) t = 1.0f + rng_f() * 0.4f;
        vk::Buffer bv = ctx.alloc(v.size() * 4), bg = ctx.alloc(g.size() * 4);
        std::memcpy(bv.ptr, v.data(), v.size() * 4);
        std::memcpy(bg.ptr, g.data(), g.size() * 4);
        vk::Dispatch d; d.p = &prope;
        d.args = {vk::Arg::B(bv), vk::Arg::B(bg), vk::Arg::V(NH), vk::Arg::V(HD),
                  vk::Arg::V(RD), vk::Arg::V(pos), vk::Arg::V(base), vk::Arg::V(eps)};
        d.grid[0] = NH; d.tg[0] = 256;
        ctx.run({d});
        std::vector<double> want(v.size());
        const uint32_t np = RD / 2;
        for (uint32_t h = 0; h < NH; ++h) {
            double ss = 0.0;
            for (uint32_t i = 0; i < HD; ++i) ss += (double)v[h * HD + i] * v[h * HD + i];
            double inv = 1.0 / std::sqrt(ss / HD + eps);
            std::vector<double> tmp(HD);
            for (uint32_t i = 0; i < HD; ++i) tmp[i] = v[h * HD + i] * inv * g[i];
            for (uint32_t i = 0; i < np; ++i) {
                double theta = std::pow((double)base, -(double)i / (double)np);
                double ang = (double)pos * theta;
                double c = std::cos(ang), s = std::sin(ang);
                double a = tmp[i], b = tmp[i + np];
                want[h * HD + i] = a * c - b * s;
                want[h * HD + i + np] = a * s + b * c;
            }
            for (uint32_t i = RD; i < HD; ++i) want[h * HD + i] = tmp[i];
        }
        double w = worst_rel(bv.as<float>(), want.data(), want.size());
        std::fprintf(stderr, "qsa_rope_norm worst=%.3g\n", w);
        if (w > 5e-4) ++bad;  // float pow/cos/sin vs double oracle (llama-class float RoPE)
    }

    // --- attn decode ---
    for (uint32_t pos : {0u, 300u}) {
        const uint32_t cap = pos + 1;
        std::vector<float> q((size_t)NH * HD), gt((size_t)NH * HD);
        std::vector<float> kc((size_t)cap * NKV * HD), vc((size_t)cap * NKV * HD);
        for (auto& t : q) t = rng_f() * 0.3f;
        for (auto& t : gt) t = rng_f() * 2.0f;
        for (auto& t : kc) t = rng_f() * 0.3f;
        for (auto& t : vc) t = rng_f();
        vk::Buffer bq = ctx.alloc(q.size() * 4), bgt = ctx.alloc(gt.size() * 4);
        vk::Buffer bk = ctx.alloc(kc.size() * 4), bv = ctx.alloc(vc.size() * 4);
        vk::Buffer bo = ctx.alloc(q.size() * 4);
        std::memcpy(bq.ptr, q.data(), q.size() * 4);
        std::memcpy(bgt.ptr, gt.data(), gt.size() * 4);
        std::memcpy(bk.ptr, kc.data(), kc.size() * 4);
        std::memcpy(bv.ptr, vc.data(), vc.size() * 4);
        const float scale = 1.0f / std::sqrt((float)HD);
        vk::Dispatch d; d.p = &pattn;
        d.args = {vk::Arg::B(bq), vk::Arg::B(bgt), vk::Arg::B(bk), vk::Arg::B(bv), vk::Arg::B(bo),
                  vk::Arg::V(NH), vk::Arg::V(NKV), vk::Arg::V(HD), vk::Arg::V(pos), vk::Arg::V(scale)};
        d.grid[0] = NH; d.tg[0] = 256;
        ctx.run({d});
        std::vector<double> want(q.size());
        const uint32_t group = NH / NKV;
        for (uint32_t h = 0; h < NH; ++h) {
            uint32_t kvi = h / group;
            std::vector<double> sc(cap);
            double mx = -1e300;
            for (uint32_t j = 0; j < cap; ++j) {
                double dd = 0.0;
                for (uint32_t i = 0; i < HD; ++i) dd += (double)q[h * HD + i] * kc[((size_t)j * NKV + kvi) * HD + i];
                sc[j] = dd * scale;
                if (sc[j] > mx) mx = sc[j];
            }
            double sum = 0.0;
            for (uint32_t j = 0; j < cap; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
            for (uint32_t i = 0; i < HD; ++i) {
                double acc = 0.0;
                for (uint32_t j = 0; j < cap; ++j) acc += (sc[j] / sum) * vc[((size_t)j * NKV + kvi) * HD + i];
                want[h * HD + i] = acc / (1.0 + std::exp(-(double)gt[h * HD + i]));
            }
        }
        double w = worst_rel(bo.as<float>(), want.data(), want.size());
        std::fprintf(stderr, "qsa_attn pos=%u worst=%.3g\n", pos, w);
        if (w > 1e-4) ++bad;
    }
    if (bad) return 1;
    std::fprintf(stderr, "PASS qsa\n");
    return 0;
}
