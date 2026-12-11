// gdn_step_test.cpp - parity gate for gdn_step.comp vs double oracle
// mirroring wubu_gdn.c fast semantics (kh = h % n_k_head, decay-first,
// sigmoid output gate). Real Qwen4 shape 32v/16k/128x128, 3 carry steps.
// Exit 0 = PASS.
#include "../src/vk_rt.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint32_t rng_state = 0x51deu;
static float rng_f() {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return (float)((rng_state >> 8) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f;
}
static double sigmoid(double v) { return 1.0 / (1.0 + std::exp(-v)); }
static double softplus(double v) {
    if (v > 20.0) return v;
    if (v < -20.0) return std::exp(v);
    return std::log1p(std::exp(v));
}

int main() {
    vk::Context ctx;
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"gdn_step.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "gdn_step");

    const uint32_t NVH = 32, NKH = 16, DK = 128, DV = 128;
    const float qscale = 0.0883883f;  // 1/sqrt(128)
    std::vector<float> beta(NVH), alpha(NVH), alog(NVH), dtb(NVH);
    for (uint32_t h = 0; h < NVH; ++h) {
        beta[h] = rng_f() * 2.0f;
        alpha[h] = rng_f() * 2.0f;
        alog[h] = -std::exp(rng_f() * 2.0f);  // <= 0 like -exp(A_log)
        dtb[h] = rng_f() * 0.5f;
    }
    std::vector<double> state((size_t)NVH * DV * DK, 0.0);
    std::vector<float> gstate(state.size(), 0.0f);
    vk::Buffer bb = ctx.alloc(2 * NVH * 4);  // beta[0..NVH) alpha[NVH..2NVH) combined (leg48 kernel)
    vk::Buffer ba = bb;
    vk::Buffer bl = ctx.alloc(alog.size() * 4), bd = ctx.alloc(dtb.size() * 4);
    vk::Buffer bs = ctx.alloc(gstate.size() * 4);
    vk::Buffer by = ctx.alloc((size_t)NVH * DV * 4), bo = ctx.alloc((size_t)NVH * DV * 4);
    std::memcpy(bb.ptr, beta.data(), beta.size() * 4);
    std::memcpy((char*)bb.ptr + NVH * 4, alpha.data(), alpha.size() * 4);
    std::memcpy(bl.ptr, alog.data(), alog.size() * 4);
    std::memcpy(bd.ptr, dtb.data(), dtb.size() * 4);

    int bad = 0;
    double worst = 0.0, worst_abs_state = 0.0, worst_yo = 0.0;
    for (int step = 0; step < 3; ++step) {
        std::vector<float> q((size_t)NKH * DK), k((size_t)NKH * DK), v((size_t)NVH * DV), z((size_t)NVH * DV);
        for (auto& t : q) t = rng_f();
        for (auto& t : k) t = rng_f() * 0.5f;
        for (auto& t : v) t = rng_f();
        for (auto& t : z) t = rng_f() * 2.0f;
        // oracle
        std::vector<double> refy((size_t)NVH * DV), refout((size_t)NVH * DV);
        for (uint32_t h = 0; h < NVH; ++h) {
            uint32_t kh = h % NKH;
            double beta_h = sigmoid(beta[h]);
            double decay = std::exp((double)alog[h] * softplus((double)alpha[h] + dtb[h]));
            double* S = &state[(size_t)h * DV * DK];
            for (size_t i = 0; i < (size_t)DV * DK; ++i) S[i] *= decay;
            for (uint32_t j = 0; j < DV; ++j) {
                double kv = 0.0;
                for (uint32_t i = 0; i < DK; ++i) kv += S[(size_t)j * DK + i] * k[kh * DK + i];
                double delta = beta_h * (v[h * DV + j] - kv);
                double yv = 0.0;
                for (uint32_t i = 0; i < DK; ++i) {
                    S[(size_t)j * DK + i] += delta * k[kh * DK + i];
                    yv += S[(size_t)j * DK + i] * q[kh * DK + i];
                }
                refy[h * DV + j] = yv * qscale;
                refout[h * DV + j] = refy[h * DV + j] * sigmoid(z[h * DV + j]);
            }
        }
        vk::Buffer bq = ctx.alloc((q.size() + k.size() + v.size()) * 4);  // combined q|k|v (leg48 kernel)
        vk::Buffer bk = bq, bv = bq;
        vk::Buffer bz = ctx.alloc(z.size() * 4);
        std::memcpy(bq.ptr, q.data(), q.size() * 4);
        std::memcpy((char*)bq.ptr + q.size() * 4, k.data(), k.size() * 4);
        std::memcpy((char*)bq.ptr + (q.size() + k.size()) * 4, v.data(), v.size() * 4);
        std::memcpy(bz.ptr, z.data(), z.size() * 4);
        std::memcpy(bs.ptr, gstate.data(), gstate.size() * 4);
        vk::Dispatch d; d.p = &p;
        d.args = {vk::Arg::B(bq), vk::Arg::B(bk), vk::Arg::B(bv), vk::Arg::B(bz), vk::Arg::B(bb),
                  vk::Arg::B(ba), vk::Arg::B(bl), vk::Arg::B(bd), vk::Arg::B(bs), vk::Arg::B(by),
                  vk::Arg::B(bo), vk::Arg::V(NVH), vk::Arg::V(NKH), vk::Arg::V(DK), vk::Arg::V(DV),
                  vk::Arg::V(qscale), vk::Arg::V(1u), vk::Arg::V(0u), vk::Arg::V(2 * NVH)};
        d.grid[0] = NVH; d.tg[0] = 128;
        ctx.run({d});
        const float* gy = by.as<float>();
        const float* go = bo.as<float>();
        std::memcpy(gstate.data(), bs.ptr, gstate.size() * 4);
        for (size_t i = 0; i < refy.size(); ++i) {
            double dy = std::fabs(gy[i] - refy[i]) / (std::fabs(refy[i]) + 1e-4);
            double dout = std::fabs(go[i] - refout[i]) / (std::fabs(refout[i]) + 1e-4);
            if (dy > worst_yo) worst_yo = dy;
            if (dout > worst_yo) worst_yo = dout;
            if (dout > 1e-3 && bad < 3) {
                std::fprintf(stderr, "  OUT step=%d i=%zu (h=%zu j=%zu) got=%.6g want=%.6g (y got=%.6g want=%.6g z=%.6g)\n",
                             step, i, i / DV, i % DV, go[i], refout[i], gy[i], refy[i], z[i]);
                ++bad;
            }
            if (!std::isfinite(gy[i]) || !std::isfinite(go[i])) ++bad;
            if (dy > 1e-3 && bad < 3) {
                std::fprintf(stderr, "  step=%d i=%zu (h=%zu j=%zu) y got=%.6g want=%.6g dys=%.3g\n",
                             step, i, i / DV, i % DV, gy[i], refy[i], dy);
                ++bad;
            }
        }
        for (size_t i = 0; i < state.size(); ++i) {
            double ds = std::fabs(gstate[i] - state[i]) / (std::fabs(state[i]) + 1e-6);
            double da = std::fabs(gstate[i] - state[i]);
            if (da > worst_abs_state) worst_abs_state = da;
            if (ds > worst) worst = ds;
        }
    }
    std::fprintf(stderr, "worst_rel(y/out)=%.3g worst_abs_state=%.3g worst_rel(state)=%.3g bad=%d\n",
                 worst_yo, worst_abs_state, worst, bad);
    // y/out are rel-gated; carried state uses abs (near-zero elements make
    // pure-rel meaningless there - same convention as tools/gdn_test.c).
    if (bad || worst_yo > 2e-3 || worst_abs_state > 1e-5) return 1;
    std::fprintf(stderr, "PASS gdn_step (vk)\n");
    return 0;
}
