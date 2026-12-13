// ple_test.cpp - gates for bf16_mv / ple_gate / ple_bcast / ple_conv vs
// double oracles (wubu_ple.c semantics), incl. a 2-token dilated-conv carry
// (host hist shift between tokens, cold-zero history at token 0).
// Exit 0 = PASS.
#include "../src/vk_rt.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint32_t rng_state = 0x71bbu;
static float rng_f() {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return (float)((rng_state >> 8) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f;
}
static double worst_rel(const float* got, const double* want, size_t n) {
    double mx = 0.0;
    for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(want[i]));
    double w = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) return 1e30;
        w = std::max(w, std::fabs(got[i] - want[i]) / (std::fabs(want[i]) + 1e-3 * mx + 1e-9));
    }
    return w;
}
static float bf16_of(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    uint16_t h = (uint16_t)(b >> 16);
    float out;
    uint32_t ob = (uint32_t)h << 16;
    std::memcpy(&out, &ob, 4);
    return out;
}

int main() {
    vk::Context ctx;
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"bf16_mv.comp", "ple_gate.comp", "ple_bcast.comp", "ple_conv.comp"});
    vk::Pipeline pmv = ctx.pipeline(lib, "bf16_mv");
    vk::Pipeline pgate = ctx.pipeline(lib, "ple_gate");
    vk::Pipeline pbcast = ctx.pipeline(lib, "ple_bcast");
    vk::Pipeline pconv = ctx.pipeline(lib, "ple_conv");
    int bad = 0;

    // --- bf16_mv ---
    {
        const uint32_t ROWS = 37, NIN = 2048;
        std::vector<uint16_t> w((size_t)ROWS * NIN);
        std::vector<float> wf((size_t)ROWS * NIN), x(NIN);
        for (size_t i = 0; i < w.size(); ++i) {
            float f = rng_f() * 0.1f;
            wf[i] = bf16_of(f);
            uint32_t b; std::memcpy(&b, &wf[i], 4);
            w[i] = (uint16_t)(b >> 16);
        }
        for (auto& v : x) v = rng_f();
        vk::Buffer bw = ctx.alloc(w.size() * 2), bx = ctx.alloc(x.size() * 4), bo = ctx.alloc(ROWS * 4);
        std::memcpy(bw.ptr, w.data(), w.size() * 2);
        std::memcpy(bx.ptr, x.data(), x.size() * 4);
        vk::Dispatch d; d.p = &pmv;
        d.args = {vk::Arg::B(bw), vk::Arg::B(bx), vk::Arg::B(bo), vk::Arg::V(NIN), vk::Arg::V(ROWS), vk::Arg::V(0u), vk::Arg::V(ROWS), vk::Arg::V(1.0f)};  // leg174: xstride/ystride/scale
        d.grid[0] = (ROWS + 15) / 16; d.tg[0] = 256;  // leg159: 16 rows/WG
        ctx.run({d});
        std::vector<double> want(ROWS);
        for (uint32_t r = 0; r < ROWS; ++r) {
            double a = 0.0;
            for (uint32_t j = 0; j < NIN; ++j) a += (double)wf[(size_t)r * NIN + j] * x[j];
            want[r] = a;
        }
        double wrel = worst_rel(bo.as<float>(), want.data(), ROWS);
        std::fprintf(stderr, "bf16_mv worst=%.3g\n", wrel);
        if (wrel > 1e-4) ++bad;
    }

    // --- ple_gate + bcast + conv (2-token carry) ---
    {
        const uint32_t NE = 2048, HC = 4, DIM = NE * HC, K = 4, DIL = 3;
        const uint32_t NTAPS = (K - 1) * DIL;  // 9
        std::vector<float> kn(DIM), qn(DIM), val(NE), wc((size_t)K * DIM);
        for (auto& v : kn) v = rng_f() * 0.5f;
        for (auto& v : qn) v = rng_f() * 0.5f;
        for (auto& v : val) v = rng_f();
        for (auto& v : wc) v = rng_f() * 0.3f;
        vk::Buffer bk = ctx.alloc(kn.size() * 4), bq = ctx.alloc(qn.size() * 4);
        vk::Buffer bv = ctx.alloc(val.size() * 4), bg = ctx.alloc(HC * 4);
        vk::Buffer bgd = ctx.alloc(DIM * 4), bw = ctx.alloc(wc.size() * 4);
        vk::Buffer bh = ctx.alloc((size_t)NTAPS * DIM * 4);
        std::memcpy(bk.ptr, kn.data(), kn.size() * 4);
        std::memcpy(bq.ptr, qn.data(), qn.size() * 4);
        std::memcpy(bv.ptr, val.data(), val.size() * 4);
        std::memcpy(bw.ptr, wc.data(), wc.size() * 4);
        std::memset(bh.ptr, 0, (size_t)NTAPS * DIM * 4);

        // oracle gate
        std::vector<double> ogate(HC);
        for (uint32_t s = 0; s < HC; ++s) {
            double dd = 0.0;
            for (uint32_t i = 0; i < NE; ++i) dd += (double)kn[(size_t)s * NE + i] * qn[(size_t)s * NE + i];
            double sc = dd / std::sqrt((double)NE);
            double a = std::max(std::fabs(sc), 1e-6);
            double sg = (sc > 0) ? 1.0 : ((sc < 0) ? -1.0 : 0.0);
            ogate[s] = 1.0 / (1.0 + std::exp(-sg * std::sqrt(a)));
        }
        {
            vk::Dispatch d; d.p = &pgate;
            d.args = {vk::Arg::B(bk), vk::Arg::B(bq), vk::Arg::B(bg), vk::Arg::V(NE), vk::Arg::V(HC)};
            d.grid[0] = HC; d.tg[0] = 256;
            ctx.run({d});
            double w = worst_rel(bg.as<float>(), ogate.data(), HC);
            std::fprintf(stderr, "ple_gate worst=%.3g\n", w);
            if (w > 1e-4) ++bad;
        }
        // bcast
        std::vector<double> ogated(DIM);
        for (uint32_t s = 0; s < HC; ++s)
            for (uint32_t i = 0; i < NE; ++i) ogated[(size_t)s * NE + i] = val[i] * ogate[s];
        {
            vk::Dispatch d; d.p = &pbcast;
            d.args = {vk::Arg::B(bv), vk::Arg::B(bg), vk::Arg::B(bgd), vk::Arg::V(NE), vk::Arg::V(HC)};
            d.grid[0] = (DIM + 255) / 256; d.tg[0] = 256;
            ctx.run({d});
            double w = worst_rel(bgd.as<float>(), ogated.data(), DIM);
            std::fprintf(stderr, "ple_bcast worst=%.3g\n", w);
            if (w > 1e-4) ++bad;
        }
        // conv, two tokens with host hist shift
        std::vector<float> hist((size_t)NTAPS * DIM, 0.0f);
        for (int tok = 0; tok < 2; ++tok) {
            std::vector<float> nrm(DIM), hid(DIM);
            std::vector<double> want(DIM);
            for (auto& v : nrm) v = rng_f() * 0.5f;
            for (auto& v : hid) v = rng_f();
            vk::Buffer bn = ctx.alloc(DIM * 4), bo2 = ctx.alloc(DIM * 4);
            std::memcpy(bn.ptr, nrm.data(), DIM * 4);
            std::memcpy(bo2.ptr, hid.data(), DIM * 4);
            vk::Dispatch d; d.p = &pconv;
            d.args = {vk::Arg::B(bn), vk::Arg::B(bh), vk::Arg::B(bw), vk::Arg::B(bgd), vk::Arg::B(bo2),
                      vk::Arg::V(DIM), vk::Arg::V(K), vk::Arg::V(DIL), vk::Arg::V(NTAPS)};
            d.grid[0] = (DIM + 255) / 256; d.tg[0] = 256;
            ctx.run({d});
            for (uint32_t c = 0; c < DIM; ++c) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    uint32_t back = (K - 1 - k) * DIL;
                    double xv = (back == 0) ? nrm[c] : hist[(size_t)(NTAPS - back) * DIM + c];
                    acc += (double)wc[(size_t)k + (size_t)K * c] * xv;
                }
                double co = acc / (1.0 + std::exp(-acc));
                want[c] = hid[c] + ogated[c] + co;
            }
            double w = worst_rel(bo2.as<float>(), want.data(), DIM);
            std::fprintf(stderr, "ple_conv tok=%d worst=%.3g\n", tok, w);
            if (w > 1e-4) ++bad;
            // host shift (runner does the same on the device buffer ptr)
            std::memmove(&hist[0], &hist[DIM], (size_t)(NTAPS - 1) * DIM * sizeof(float));
            std::memcpy(&hist[(size_t)(NTAPS - 1) * DIM], nrm.data(), DIM * sizeof(float));
            std::memcpy(bh.ptr, hist.data(), hist.size() * 4);
        }
    }
    if (bad) return 1;
    std::fprintf(stderr, "PASS ple\n");
    return 0;
}
