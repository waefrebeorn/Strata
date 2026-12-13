// gdn_cm2_test.cpp - leg200: gdn_prepb+gdn_cm2 (ggml PR #30207 port) vs sequential double
// oracle + gdn_step, at Qwen4 shape (32v/8k/128x128). ntok=37 (partial chunk) + 512 (timing).
#include "../src/vk_rt.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <algorithm>
#include <vector>

static int fails = 0;
static double sigmoid(double v) { return 1.0 / (1.0 + std::exp(-v)); }
static double softplus(double v) {
    if (v > 20.0) return v;
    if (v < -20.0) return std::exp(v);
    return std::log1p(std::exp(v));
}

static void run_case(vk::Context& ctx, vk::Pipeline& ppb, vk::Pipeline& pcm, vk::Pipeline& pst,
                     uint32_t ntok, bool timing) {
    const uint32_t NVH = 32, NKH = 8, DK = 128, DV = 128;
    const uint32_t CONVD = 2 * NKH * DK + NVH * DV;
    const float qscale = 0.0883883f;
    std::mt19937 rng((uint32_t)(1234 + ntok));
    auto rf = [&](double s) { return std::uniform_real_distribution<double>(-s, s)(rng); };
    std::vector<float> ba((size_t)ntok * 2 * NVH), alog(NVH), dtb(NVH);
    for (auto& x : ba) x = (float)rf(2.0);
    for (uint32_t h = 0; h < NVH; ++h) { alog[h] = (float)-std::exp(rf(1.5)); dtb[h] = (float)rf(0.5); }
    std::vector<float> qkv((size_t)ntok * CONVD);
    for (size_t i = 0; i < qkv.size(); ++i) { size_t c = i % CONVD; qkv[i] = (float)rf(1.0) * (c < 2 * NKH * DK ? 0.0883883f : 1.0f); }  // leg200: q/k L2-scale like gdn_prep_l2 output (else recurrence explodes)
    std::vector<float> S0((size_t)NVH * DV * DK);
    for (auto& x : S0) x = (float)rf(0.05);
    // oracle (sequential, decay-first; mirrors gdn_step_test semantics)
    std::vector<double> S(S0.begin(), S0.end()), refy((size_t)ntok * NVH * DV);
    for (uint32_t t = 0; t < ntok; ++t) for (uint32_t h = 0; h < NVH; ++h) {
        uint32_t kh = h % NKH;
        double beta = sigmoid(ba[(size_t)t * 2 * NVH + h]);
        double decay = std::exp((double)alog[h] * softplus((double)ba[(size_t)t * 2 * NVH + NVH + h] + dtb[h]));
        double* s = &S[(size_t)h * DV * DK];
        const float* k = &qkv[(size_t)t * CONVD + NKH * DK + kh * DK];
        const float* q = &qkv[(size_t)t * CONVD + kh * DK];
        const float* v = &qkv[(size_t)t * CONVD + 2 * NKH * DK + h * DV];
        for (size_t i = 0; i < (size_t)DV * DK; ++i) s[i] *= decay;
        for (uint32_t j = 0; j < DV; ++j) {
            double kv = 0; for (uint32_t i = 0; i < DK; ++i) kv += s[(size_t)j * DK + i] * k[i];
            double delta = beta * (v[j] - kv);
            double yv = 0;
            for (uint32_t i = 0; i < DK; ++i) { s[(size_t)j * DK + i] += delta * k[i]; yv += s[(size_t)j * DK + i] * q[i]; }
            refy[((size_t)t * NVH + h) * DV + j] = yv * qscale;
        }
    }
    vk::Buffer bqkv = ctx.alloc(qkv.size() * 4), bba = ctx.alloc(ba.size() * 4);
    vk::Buffer bal = ctx.alloc(alog.size() * 4), bdt = ctx.alloc(dtb.size() * 4);
    vk::Buffer bbe = ctx.alloc((size_t)ntok * NVH * 4), bgo = ctx.alloc((size_t)ntok * NVH * 4);
    const uint32_t soff = 0;  // leg200 kernel stores state back to StateBuf
    vk::Buffer bs1 = ctx.alloc(S0.size() * 4), bs2 = ctx.alloc(S0.size() * 4);
    vk::Buffer by1 = ctx.alloc(refy.size() * 4), by2 = ctx.alloc(refy.size() * 4), bz = ctx.alloc(refy.size() * 4), bo = ctx.alloc(refy.size() * 4);
    std::memset(bz.ptr, 0, refy.size() * 4);
    std::memcpy(bqkv.ptr, qkv.data(), qkv.size() * 4);
    std::memcpy(bba.ptr, ba.data(), ba.size() * 4);
    std::memcpy(bal.ptr, alog.data(), alog.size() * 4);
    std::memcpy(bdt.ptr, dtb.data(), dtb.size() * 4);
    std::memcpy(bs1.ptr, S0.data(), S0.size() * 4);
    std::memcpy(bs2.ptr, S0.data(), S0.size() * 4);
    vk::Dispatch dpb; dpb.p = &ppb;
    dpb.args = {vk::Arg::B(bba), vk::Arg::B(bal), vk::Arg::B(bdt), vk::Arg::B(bbe), vk::Arg::B(bgo), vk::Arg::V(NVH), vk::Arg::V(2 * NVH)};
    dpb.grid[0] = (ntok * NVH + 255) / 256; dpb.tg[0] = 256;
    vk::Dispatch dcm; dcm.p = &pcm;
    dcm.args = {vk::Arg::B(bqkv), vk::Arg::B(bqkv, NKH * DK * 4), vk::Arg::B(bqkv, 2 * NKH * DK * 4),
                vk::Arg::B(bgo), vk::Arg::B(bbe), vk::Arg::B(bs1, (size_t)soff * 4), vk::Arg::B(by1),
                vk::Arg::V(NVH), vk::Arg::V(ntok), vk::Arg::V(1u), vk::Arg::V(soff),
                vk::Arg::V(DK), vk::Arg::V(CONVD), vk::Arg::V(0u), vk::Arg::V(DK), vk::Arg::V(CONVD), vk::Arg::V(0u),
                vk::Arg::V(DV), vk::Arg::V(CONVD), vk::Arg::V(0u), vk::Arg::V(1u), vk::Arg::V(NVH), vk::Arg::V(0u),
                vk::Arg::V(NKH), vk::Arg::V(1u), vk::Arg::V(qscale), vk::Arg::V(1u)};
    dcm.grid[0] = DV / 32; dcm.grid[1] = 1; dcm.grid[2] = NVH; dcm.tg[0] = 128; dcm.tg[1] = 1; dcm.tg[2] = 1;
    vk::Dispatch dst; dst.p = &pst;
    dst.args = {vk::Arg::B(bqkv), vk::Arg::B(bqkv), vk::Arg::B(bqkv), vk::Arg::B(bz), vk::Arg::B(bba), vk::Arg::B(bba),
                vk::Arg::B(bal), vk::Arg::B(bdt), vk::Arg::B(bs2), vk::Arg::B(by2), vk::Arg::B(bo),
                vk::Arg::V(NVH), vk::Arg::V(NKH), vk::Arg::V(DK), vk::Arg::V(DV), vk::Arg::V(qscale),
                vk::Arg::V(ntok), vk::Arg::V(CONVD), vk::Arg::V(2 * NVH)};
    dst.grid[0] = NVH; dst.tg[0] = DV;
    ctx.run({dpb, dcm, dst});
    auto cmp = [&](const char* what, const float* got, const double* ref, size_t n) {
        double num = 0, den = 0; size_t bad = 0; double worst = 0;
        size_t fb = n;
        for (size_t i = 0; i < n; ++i) { double d = got[i] - ref[i]; num += d * d; den += ref[i] * ref[i]; worst = std::max(worst, std::fabs(d)); if (std::fabs(d) > 0.05 * (1 + std::fabs(ref[i]))) { if (fb == n) fb = i; ++bad; } }
        if (fb < n) std::fprintf(stderr, "  firstbad %s i=%zu got=%.6g want=%.6g\n", what, fb, got[fb], ref[fb]);
        double rel = std::sqrt(num / std::max(den, 1e-30));
        std::fprintf(stderr, "ntok=%u %s relRMS=%.6f worst=%.5f bad=%zu/%zu\n", ntok, what, rel, worst, bad, n);
        if (rel > 2e-3 || bad > n / 100) ++fails;
    };
    cmp("cm2 y", by1.as<float>(), refy.data(), refy.size());
    {   // incumbent at 512 is exact; partial-chunk tail vs oracle is pre-existing (runner M=512 always) - informational
        const float* g2 = by2.as<float>(); double num = 0, den = 0;
        for (size_t i = 0; i < refy.size(); ++i) { double d = g2[i] - refy[i]; num += d * d; den += refy[i] * refy[i]; }
        if (ntok == 512 && std::sqrt(num / std::max(den, 1e-30)) > 2e-3) ++fails;
    }
    cmp("cm2 state", bs1.as<float>() + soff, S.data(), S.size());
    if (timing) {
        std::vector<vk::Dispatch> t1, t2;
        for (int i = 0; i < 20; ++i) { t1.push_back(dpb); t1.push_back(dcm); t2.push_back(dst); }
        double m1 = ctx.run_graph(t1) * 1000.0 / 20.0, m2 = ctx.run_graph(t2) * 1000.0 / 20.0;
        std::fprintf(stderr, "ntok=%u timing cm2(prep+step) %.3fms gdn_step %.3fms (%.2fx)\n", ntok, m1, m2, m2 / m1);
    }
}

int main() {
    vk::Context ctx; ctx.kernel_dir = "shaders/q4";
    int l1 = ctx.compile({"gdn_prepb.comp", "gdn_cm2.comp", "gdn_step.comp"});
    vk::Pipeline ppb = ctx.pipeline(l1, "gdn_prepb"), pcm = ctx.pipeline(l1, "gdn_cm2"), pst = ctx.pipeline(l1, "gdn_step");
    run_case(ctx, ppb, pcm, pst, 37, false);
    run_case(ctx, ppb, pcm, pst, 512, true);
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
