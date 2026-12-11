// hc_glue_test.cpp - gates for hc_norm_gamma / hc_silu_split /
// hc_mix_collapse / hc_combine vs double oracles (wubu_hc.c semantics)
// at real shapes (D=2048, hc=4, hc_lr=256). Exit 0 = PASS all.
#include "../src/vk_rt.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint32_t rng_state = 0x31f7u;
static float rng_f() {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return (float)((rng_state >> 8) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f;
}
static double worst_rel(const float* got, const double* want, size_t n, int* bad) {
    double mx = 0.0;
    for (size_t i = 0; i < n; ++i) if (std::fabs(want[i]) > mx) mx = std::fabs(want[i]);
    double w = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) ++*bad;
        double r = std::fabs(got[i] - want[i]) / (std::fabs(want[i]) + 1e-3 * mx + 1e-9);
        if (r > w) w = r;
    }
    return w;
}

int main() {
    vk::Context ctx;
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"hc_norm_gamma.comp", "hc_silu_split.comp", "hc_mix_collapse.comp", "hc_combine.comp"});
    vk::Pipeline pnorm = ctx.pipeline(lib, "hc_norm_gamma");
    vk::Pipeline psilu = ctx.pipeline(lib, "hc_silu_split");
    vk::Pipeline pcoll = ctx.pipeline(lib, "hc_mix_collapse");
    vk::Pipeline pcomb = ctx.pipeline(lib, "hc_combine");

    const uint32_t D = 2048, HC = 4, LR = 256;
    const float eps = 1e-6f;
    int bad = 0;

    // --- norm_gamma ---
    {
        std::vector<float> x((size_t)HC * D), g((size_t)HC * D);
        for (auto& v : x) v = rng_f() * 3.0f;
        for (auto& v : g) v = 1.0f + rng_f() * 0.5f;
        vk::Buffer bx = ctx.alloc(x.size() * 4), bg = ctx.alloc(g.size() * 4), bo = ctx.alloc(x.size() * 4);
        std::memcpy(bx.ptr, x.data(), x.size() * 4);
        std::memcpy(bg.ptr, g.data(), g.size() * 4);
        vk::Dispatch d; d.p = &pnorm;
        d.args = {vk::Arg::B(bx), vk::Arg::B(bg), vk::Arg::B(bo), vk::Arg::V(D), vk::Arg::V(eps), vk::Arg::V(HC * D)};
        d.grid[0] = HC; d.tg[0] = 256;
        ctx.run({d});
        std::vector<double> want(x.size());
        for (uint32_t s = 0; s < HC; ++s) {
            double ss = 0.0;
            for (uint32_t i = 0; i < D; ++i) ss += (double)x[s * D + i] * x[s * D + i];
            double inv = 1.0 / std::sqrt(ss / D + eps);
            for (uint32_t i = 0; i < D; ++i) want[s * D + i] = x[s * D + i] * inv * g[s * D + i];
        }
        double w = worst_rel(bo.as<float>(), want.data(), want.size(), &bad);
        std::fprintf(stderr, "hc_norm_gamma worst=%.3g\n", w);
        if (w > 1e-4) ++bad;
    }
    // --- silu_split ---
    {
        std::vector<float> lo(LR + HC);
        for (auto& v : lo) v = rng_f() * 3.0f;
        vk::Buffer blo = ctx.alloc(lo.size() * 4), binj = ctx.alloc(HC * 4);
        std::memcpy(blo.ptr, lo.data(), lo.size() * 4);
        vk::Dispatch d; d.p = &psilu;
        d.args = {vk::Arg::B(blo), vk::Arg::B(binj), vk::Arg::V(LR), vk::Arg::V(HC), vk::Arg::V(LR + HC)};
        d.grid[0] = (LR + HC + 255) / 256; d.tg[0] = 256;
        ctx.run({d});
        std::vector<double> want(LR + HC);
        for (uint32_t i = 0; i < LR; ++i) want[i] = lo[i] / (1.0 + std::exp(-(double)lo[i]));
        double w = worst_rel(blo.as<float>(), want.data(), LR, &bad);
        const float* gi = binj.as<float>();
        for (uint32_t s = 0; s < HC; ++s)
            if (std::fabs(gi[s] - lo[LR + s]) > 1e-6) { std::fprintf(stderr, "inject[%u] mismatch\n", s); ++bad; }
        std::fprintf(stderr, "hc_silu_split worst=%.3g\n", w);
        if (w > 1e-4) ++bad;
    }
    // --- collapse ---
    {
        std::vector<float> xn((size_t)HC * D), gate((size_t)HC * D);
        for (auto& v : xn) v = rng_f();
        for (auto& v : gate) v = rng_f() * 2.0f;
        vk::Buffer bx = ctx.alloc(xn.size() * 4), bg = ctx.alloc(gate.size() * 4), bm = ctx.alloc(D * 4);
        std::memcpy(bx.ptr, xn.data(), xn.size() * 4);
        std::memcpy(bg.ptr, gate.data(), gate.size() * 4);
        vk::Dispatch d; d.p = &pcoll;
        d.args = {vk::Arg::B(bx), vk::Arg::B(bg), vk::Arg::B(bm), vk::Arg::V(D), vk::Arg::V(HC), vk::Arg::V(HC * D)};
        d.grid[0] = (D + 255) / 256; d.tg[0] = 256;
        ctx.run({d});
        std::vector<double> want(D, 0.0);
        for (uint32_t s = 0; s < HC; ++s)
            for (uint32_t i = 0; i < D; ++i)
                want[i] += xn[s * D + i] / (1.0 + std::exp(-(double)gate[s * D + i]));
        for (auto& v : want) v /= HC;
        double w = worst_rel(bm.as<float>(), want.data(), D, &bad);
        std::fprintf(stderr, "hc_mix_collapse worst=%.3g\n", w);
        if (w > 1e-4) ++bad;
    }
    // --- combine (incl. zero-inject identity property) ---
    for (int mode = 0; mode < 2; ++mode) {
        std::vector<float> st((size_t)HC * D), blk(D), inj(HC);
        for (auto& v : st) v = rng_f() * 2.0f;
        for (auto& v : blk) v = rng_f();
        for (auto& v : inj) v = mode == 0 ? 0.0f : rng_f() * 2.0f;
        vk::Buffer bs = ctx.alloc(st.size() * 4), bb = ctx.alloc(blk.size() * 4), bi = ctx.alloc(inj.size() * 4);
        std::memcpy(bs.ptr, st.data(), st.size() * 4);
        std::memcpy(bb.ptr, blk.data(), blk.size() * 4);
        std::memcpy(bi.ptr, inj.data(), inj.size() * 4);
        vk::Dispatch d; d.p = &pcomb;
        d.args = {vk::Arg::B(bs), vk::Arg::B(bb), vk::Arg::B(bi), vk::Arg::V(D), vk::Arg::V(HC), vk::Arg::V(HC * D)};
        d.grid[0] = (HC * D + 255) / 256; d.tg[0] = 256;
        ctx.run({d});
        std::vector<double> want(st.size());
        for (uint32_t s = 0; s < HC; ++s) {
            double wgt = 2.0 / (1.0 + std::exp(-(double)inj[s]));
            for (uint32_t i = 0; i < D; ++i) want[s * D + i] = st[s * D + i] + blk[i] * wgt;
        }
        double w = worst_rel(bs.as<float>(), want.data(), want.size(), &bad);
        std::fprintf(stderr, "hc_combine mode=%d worst=%.3g\n", mode, w);
        if (w > 1e-4) ++bad;
    }
    // --- batched M=3 (leg43): grid.z = token, tstride push ---
    {
        const uint32_t M = 3;
        // norm_gamma
        {
            std::vector<float> x((size_t)M * HC * D), g((size_t)HC * D);
            for (auto& v : x) v = rng_f() * 3.0f;
            for (auto& v : g) v = 1.0f + rng_f() * 0.5f;
            vk::Buffer bx = ctx.alloc(x.size() * 4), bg = ctx.alloc(g.size() * 4), bo = ctx.alloc(x.size() * 4);
            std::memcpy(bx.ptr, x.data(), x.size() * 4);
            std::memcpy(bg.ptr, g.data(), g.size() * 4);
            vk::Dispatch d; d.p = &pnorm;
            d.args = {vk::Arg::B(bx), vk::Arg::B(bg), vk::Arg::B(bo), vk::Arg::V(D), vk::Arg::V(eps), vk::Arg::V(HC * D)};
            d.grid[0] = HC; d.grid[2] = M; d.tg[0] = 256;
            ctx.run({d});
            std::vector<double> want(x.size());
            for (uint32_t t = 0; t < M; ++t)
                for (uint32_t s = 0; s < HC; ++s) {
                    double ss = 0.0;
                    for (uint32_t i = 0; i < D; ++i) { double v = x[((size_t)t * HC + s) * D + i]; ss += v * v; }
                    double inv = 1.0 / std::sqrt(ss / D + eps);
                    for (uint32_t i = 0; i < D; ++i) want[((size_t)t * HC + s) * D + i] = x[((size_t)t * HC + s) * D + i] * inv * g[s * D + i];
                }
            double w = worst_rel(bo.as<float>(), want.data(), want.size(), &bad);
            std::fprintf(stderr, "hc_norm_gamma[M3] worst=%.3g\n", w);
            if (w > 1e-4) ++bad;
        }
        // silu_split
        {
            std::vector<float> lo((size_t)M * (LR + HC));
            for (auto& v : lo) v = rng_f() * 2.0f;
            vk::Buffer blo = ctx.alloc(lo.size() * 4), binj = ctx.alloc((size_t)M * HC * 4);
            std::memcpy(blo.ptr, lo.data(), lo.size() * 4);
            vk::Dispatch d; d.p = &psilu;
            d.args = {vk::Arg::B(blo), vk::Arg::B(binj), vk::Arg::V(LR), vk::Arg::V(HC), vk::Arg::V(LR + HC)};
            d.grid[0] = (LR + HC + 255) / 256; d.grid[2] = M; d.tg[0] = 256;
            ctx.run({d});
            const float* gi = binj.as<float>();
            double w = 0.0;
            for (uint32_t t = 0; t < M; ++t) {
                for (uint32_t i = 0; i < LR; ++i) {
                    double v = lo[((size_t)t * (LR + HC)) + i];
                    double wantv = v / (1.0 + std::exp(-v));
                    double r = std::fabs(blo.as<float>()[((size_t)t * (LR + HC)) + i] - wantv) / (std::fabs(wantv) + 1e-9);
                    if (r > w) w = r;
                }
                for (uint32_t s = 0; s < HC; ++s)
                    if (std::fabs(gi[(size_t)t * HC + s] - lo[((size_t)t * (LR + HC)) + LR + s]) > 1e-6) ++bad;
            }
            std::fprintf(stderr, "hc_silu_split[M3] worst=%.3g\n", w);
            if (w > 1e-4) ++bad;
        }
        // mix_collapse
        {
            std::vector<float> xn((size_t)M * HC * D), gate((size_t)M * HC * D);
            for (auto& v : xn) v = rng_f();
            for (auto& v : gate) v = rng_f() * 4.0f;
            vk::Buffer bx = ctx.alloc(xn.size() * 4), bg = ctx.alloc(gate.size() * 4), bm = ctx.alloc((size_t)M * D * 4);
            std::memcpy(bx.ptr, xn.data(), xn.size() * 4);
            std::memcpy(bg.ptr, gate.data(), gate.size() * 4);
            vk::Dispatch d; d.p = &pcoll;
            d.args = {vk::Arg::B(bx), vk::Arg::B(bg), vk::Arg::B(bm), vk::Arg::V(D), vk::Arg::V(HC), vk::Arg::V(HC * D)};
            d.grid[0] = (D + 255) / 256; d.grid[2] = M; d.tg[0] = 256;
            ctx.run({d});
            std::vector<double> want((size_t)M * D, 0.0);
            for (uint32_t t = 0; t < M; ++t)
                for (uint32_t s = 0; s < HC; ++s)
                    for (uint32_t i = 0; i < D; ++i) {
                        double gv = 1.0 / (1.0 + std::exp(-(double)gate[((size_t)t * HC + s) * D + i]));
                        want[(size_t)t * D + i] += xn[((size_t)t * HC + s) * D + i] * gv / HC;
                    }
            double w = worst_rel(bm.as<float>(), want.data(), want.size(), &bad);
            std::fprintf(stderr, "hc_mix_collapse[M3] worst=%.3g\n", w);
            if (w > 1e-4) ++bad;
        }
        // combine
        {
            std::vector<float> st((size_t)M * HC * D), blk((size_t)M * D), inj((size_t)M * HC);
            for (auto& v : st) v = rng_f();
            for (auto& v : blk) v = rng_f();
            for (auto& v : inj) v = rng_f() * 2.0f;
            vk::Buffer bs = ctx.alloc(st.size() * 4), bb = ctx.alloc(blk.size() * 4), bi = ctx.alloc(inj.size() * 4);
            std::memcpy(bs.ptr, st.data(), st.size() * 4);
            std::memcpy(bb.ptr, blk.data(), blk.size() * 4);
            std::memcpy(bi.ptr, inj.data(), inj.size() * 4);
            vk::Dispatch d; d.p = &pcomb;
            d.args = {vk::Arg::B(bs), vk::Arg::B(bb), vk::Arg::B(bi), vk::Arg::V(D), vk::Arg::V(HC), vk::Arg::V(HC * D)};
            d.grid[0] = (HC * D + 255) / 256; d.grid[2] = M; d.tg[0] = 256;
            ctx.run({d});
            std::vector<double> want(st.size());
            for (uint32_t t = 0; t < M; ++t)
                for (uint32_t s = 0; s < HC; ++s) {
                    double wgt = 2.0 / (1.0 + std::exp(-(double)inj[(size_t)t * HC + s]));
                    for (uint32_t i = 0; i < D; ++i)
                        want[((size_t)t * HC + s) * D + i] = st[((size_t)t * HC + s) * D + i] + blk[(size_t)t * D + i] * wgt;
                }
            double w = worst_rel(bs.as<float>(), want.data(), want.size(), &bad);
            std::fprintf(stderr, "hc_combine[M3] worst=%.3g\n", w);
            if (w > 1e-4) ++bad;
        }
    }
    if (bad) return 1;
    std::fprintf(stderr, "PASS hc_glue\n");
    return 0;
}
