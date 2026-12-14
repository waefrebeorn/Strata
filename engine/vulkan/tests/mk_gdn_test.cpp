// mk_gdn_test.cpp - leg210 parity gate for the GDN tail megakernel.
//
// Runs the five stage kernels (gdn_prep_conv, gdn_prep_shift, gdn_prep_l2,
// gdn_step, gdn_norm_gate) one at a time on synthetic data, snapshotting after
// each stage, then runs mk_gdn with a growing stage mask (1 conv, 2 shift,
// 4 l2, 8 step, 16 gate) and compares every buffer the stage owns. A mismatch
// names the stage that is wrong instead of only the logits at the end.
#include "../src/vk_rt.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
const uint32_t NE = 2048, CONVD = 8192, VD = 4096, KEYD = 2048, DK = 128, DV = 128, NVH = 32, NKH = 16;
const float QSCALE = 0.08838834764831845f;
const float EPS = 1e-6f;

struct Lcg {
    uint32_t s = 12345u;
    float next() {
        s = s * 1664525u + 1013904223u;
        return ((float)((s >> 8) & 0xFFFFu) / 65535.0f) * 2.0f - 1.0f;
    }
};

int bad = 0;
void cmp(const char* what, const std::vector<float>& got, const std::vector<float>& want, size_t n) {
    double max_rel = 0.0;
    size_t worst = 0, nbad = 0;
    for (size_t i = 0; i < n; ++i) {
        const double a = got[i], b = want[i];
        const double den = std::fabs(b) > 1e-6 ? std::fabs(b) : 1e-6;
        const double rel = std::fabs(a - b) / den;
        if (rel > max_rel) { max_rel = rel; worst = i; }
        if (rel > 1e-4) ++nbad;
    }
    std::fprintf(stderr, "%-10s max_rel=%.3e bad=%zu/%zu  [%zu] got=%.7g want=%.7g %s\n",
                 what, max_rel, nbad, n, worst, got[worst], want[worst], nbad ? "FAIL" : "ok");
    if (nbad) ++bad;
}
}  // namespace

int main() {
    vk::Context ctx;
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"mk_gdn.comp", "gdn_prep_conv.comp", "gdn_prep_shift.comp",
                           "gdn_prep_l2.comp", "gdn_step.comp", "gdn_norm_gate.comp"});
    vk::Pipeline mk = ctx.pipeline(lib, "mk_gdn");
    vk::Pipeline pconv = ctx.pipeline(lib, "gdn_prep_conv");
    vk::Pipeline pshift = ctx.pipeline(lib, "gdn_prep_shift");
    vk::Pipeline pl2 = ctx.pipeline(lib, "gdn_prep_l2");
    vk::Pipeline pstep = ctx.pipeline(lib, "gdn_step");
    vk::Pipeline pgate = ctx.pipeline(lib, "gdn_norm_gate");

    const uint32_t nqkvz = CONVD + VD, nqkv = CONVD, nz = VD, nba = 2 * NVH;  // uint32: a size_t V arg is packed 8-byte aligned and shifts every later push constant
    vk::Buffer bqkvz = ctx.alloc(nqkvz * 4), bba = ctx.alloc(nba * 4), bconvw = ctx.alloc(CONVD * 4 * 4),
               bcstate = ctx.alloc((size_t)3 * CONVD * 4), bqkv = ctx.alloc(nqkv * 4), bz = ctx.alloc(nz * 4),
               balog = ctx.alloc(NVH * 4), bdtb = ctx.alloc(NVH * 4), bstate = ctx.alloc((size_t)NVH * DV * DK * 4),
               by = ctx.alloc(VD * 4), boout = ctx.alloc(VD * 4), bnrm = ctx.alloc(DK * 4), bbar = ctx.alloc(8 * 4);

    Lcg rng;
    auto fill = [&](vk::Buffer& b, size_t n) {
        float* p = b.as<float>();
        for (size_t i = 0; i < n; ++i) p[i] = rng.next();
    };
    fill(bqkvz, nqkvz);
    fill(bba, nba);
    fill(bconvw, CONVD * 4);
    fill(bcstate, 3 * CONVD);
    fill(balog, NVH);
    fill(bdtb, NVH);
    fill(bstate, (size_t)NVH * DV * DK);
    fill(bz, nz);
    fill(bnrm, DK);
    {   // conv weights should be a plausible filter, not random +-1
        float* p = bconvw.as<float>();
        for (size_t i = 0; i < CONVD * 4; ++i) p[i] = 0.25f * p[i];
    }
    std::memset(bqkv.ptr, 0, nqkv * 4);
    std::memset(by.ptr, 0, VD * 4);
    std::memset(boout.ptr, 0, VD * 4);
    std::memset(bbar.ptr, 0, 8 * 4);

    auto snap = [](vk::Buffer& b, size_t n) {
        std::vector<float> v(n);
        std::memcpy(v.data(), b.ptr, n * 4);
        return v;
    };
    auto restore = [](vk::Buffer& b, const std::vector<float>& v) { std::memcpy(b.ptr, v.data(), v.size() * 4); };

    const std::vector<float> qkvz0 = snap(bqkvz, nqkvz), ba0 = snap(bba, nba), cs0 = snap(bcstate, 3 * CONVD),
                             st0 = snap(bstate, (size_t)NVH * DV * DK), z0 = snap(bz, nz);

    // ---- reference: the five stage kernels in order, snapping after each ----
    auto run_conv = [&] {
        vk::Dispatch d; d.p = &pconv;
        d.args = {vk::Arg::B(bqkvz), vk::Arg::B(bconvw), vk::Arg::B(bcstate), vk::Arg::B(bqkv), vk::Arg::B(bz),
                  vk::Arg::V(CONVD), vk::Arg::V(VD), vk::Arg::V(4u)};
        d.grid[0] = (CONVD + VD + 255) / 256; d.tg[0] = 256; ctx.run({d});
    };
    auto run_shift = [&] {
        vk::Dispatch d; d.p = &pshift;
        d.args = {vk::Arg::B(bqkvz), vk::Arg::B(bcstate), vk::Arg::V(CONVD), vk::Arg::V(4u), vk::Arg::V(1u), vk::Arg::V(CONVD)};
        d.grid[0] = (CONVD + 255) / 256; d.tg[0] = 256; ctx.run({d});
    };
    auto run_l2 = [&] {
        vk::Dispatch d; d.p = &pl2;
        d.args = {vk::Arg::B(bqkv), vk::Arg::V(KEYD), vk::Arg::V(DK), vk::Arg::V(EPS), vk::Arg::V(CONVD)};
        d.grid[0] = NKH; d.grid[1] = 2; d.tg[0] = DK; ctx.run({d});
    };
    auto run_step = [&] {
        vk::Dispatch d; d.p = &pstep;
        d.args = {vk::Arg::B(bqkv), vk::Arg::B(bqkv), vk::Arg::B(bqkv), vk::Arg::B(bz), vk::Arg::B(bba), vk::Arg::B(bba),
                  vk::Arg::B(balog), vk::Arg::B(bdtb), vk::Arg::B(bstate), vk::Arg::B(by), vk::Arg::B(boout),
                  vk::Arg::V(NVH), vk::Arg::V(NKH), vk::Arg::V(DK), vk::Arg::V(DV), vk::Arg::V(QSCALE),
                  vk::Arg::V(1u), vk::Arg::V(CONVD), vk::Arg::V(nba)};
        d.grid[0] = NVH; d.tg[0] = DV; ctx.run({d});
    };
    auto run_gate = [&] {
        vk::Dispatch d; d.p = &pgate;
        d.args = {vk::Arg::B(by), vk::Arg::B(bz), vk::Arg::B(bnrm), vk::Arg::V(NVH), vk::Arg::V(DV), vk::Arg::V(EPS)};
        d.grid[0] = NVH; d.tg[0] = DV; ctx.run({d});
    };

    // One snapshot per stage - r_qkv after conv is NOT r_qkv after l2 (L2
    // normalisation rescales q and k, so sharing one variable compares the
    // conv-only run against post-l2 data and hides the real result).
    std::vector<float> rq_conv, r_cstate, rq_l2, y_step, y_gate, r_oout, r_state;
    run_conv();
    rq_conv = snap(bqkv, nqkv);
    run_shift();
    r_cstate = snap(bcstate, 3 * CONVD);
    run_l2();
    rq_l2 = snap(bqkv, nqkv);
    run_step();
    y_step = snap(by, VD);
    r_oout = snap(boout, VD);
    r_state = snap(bstate, (size_t)NVH * DV * DK);
    run_gate();
    y_gate = snap(by, VD);

    // ---- megakernel, one stage mask at a time, from the same starting state ----
    auto reset = [&] {
        restore(bqkvz, qkvz0); restore(bba, ba0); restore(bcstate, cs0); restore(bstate, st0); restore(bz, z0);
        std::memset(bqkv.ptr, 0, nqkv * 4);
        std::memset(by.ptr, 0, VD * 4);
        std::memset(boout.ptr, 0, VD * 4);
        std::memset(bbar.ptr, 0, 8 * 4);
    };
    auto run_mk = [&](uint32_t stages) {
        vk::Dispatch d; d.p = &mk;
        d.args = {vk::Arg::B(bqkvz), vk::Arg::B(bba), vk::Arg::B(bconvw),
                  vk::Arg::B(bcstate), vk::Arg::B(bqkv), vk::Arg::B(bz),
                  vk::Arg::B(balog), vk::Arg::B(bdtb), vk::Arg::B(bstate),
                  vk::Arg::B(by), vk::Arg::B(boout), vk::Arg::B(bnrm),
                  vk::Arg::B(bbar),
                  vk::Arg::V((uint32_t)CONVD), vk::Arg::V((uint32_t)VD), vk::Arg::V(4u), vk::Arg::V((uint32_t)KEYD),
                  vk::Arg::V((uint32_t)DK), vk::Arg::V((uint32_t)DV), vk::Arg::V((uint32_t)NVH), vk::Arg::V((uint32_t)NKH),
                  vk::Arg::V((uint32_t)NE), vk::Arg::V(240u), vk::Arg::V(nqkvz), vk::Arg::V(nba),
                  vk::Arg::V((uint32_t)NE), vk::Arg::V((uint32_t)VD),
                  vk::Arg::V(QSCALE), vk::Arg::V(EPS), vk::Arg::V((uint32_t)CONVD), vk::Arg::V(stages)};
        d.grid[0] = 240; d.grid[1] = 1; d.grid[2] = 1; d.tg[0] = 128;
        ctx.run({d});
    };

    reset();
    run_mk(1u | 128u);
    if (getenv("MKD2")) {
        const float* yy = bqkv.as<float>();
        std::fprintf(stderr, "  push echo:");
        for (int i = 0; i < 18; ++i) std::fprintf(stderr, " %g", yy[i]);
        std::fprintf(stderr, "\n");
    }
    reset();
    if (getenv("MKD2")) {
        std::fprintf(stderr, "  after reset: by[0]=%g by[1]=%g oout[0]=%g qkv[0]=%g\n",
                     by.as<float>()[0], by.as<float>()[1], boout.as<float>()[0], bqkv.as<float>()[0]);
        float* p = by.as<float>(); p[0] = 42.0f;
        std::fprintf(stderr, "  host write by[0]=%g (ptr=%p)\n", by.as<float>()[0], by.ptr);
    }
    run_mk(1u | 32u);
    if (getenv("MKD2")) {
        const float* yy = by.as<float>();
        const float* cw = bconvw.as<float>();
        for (size_t i : {0u, 100u, 2047u, 2048u, 3000u, 4095u}) {
            const float want = cs0[i] + 100.0f * qkvz0[i] + 10000.0f * cw[i * 4];
            std::fprintf(stderr, "  probe[%zu] mk=%.7g want=%.7g (cs=%.6g q=%.6g cw=%.6g)\n", i, yy[i], want, cs0[i], qkvz0[i], cw[i * 4]);
        }
    }
    reset();
    run_mk(1u | 64u);
    if (getenv("MKD2")) {
        const float* yy = by.as<float>();
        const float* cw = bconvw.as<float>();
        for (size_t i : {0u, 1u, 100u, 2047u, 2048u, 3535u, 4095u, 4096u, 5000u}) {
            float a = 0.0f;
            for (uint k = 0; k < 3; ++k) a += cw[i * 4 + k] * cs0[k * CONVD + i];
            a += cw[i * 4 + 3] * qkvz0[i];
            std::fprintf(stderr, "  acc[%zu] mk=%.7g host=%.7g (cw0=%.5g cw1=%.5g cw2=%.5g cw3=%.5g cs0=%.5g cs1=%.5g cs2=%.5g q=%.5g)\n",
                         i, yy[i], a, cw[i*4], cw[i*4+1], cw[i*4+2], cw[i*4+3], cs0[i], cs0[CONVD+i], cs0[2*CONVD+i], qkvz0[i]);
        }
    }
    reset();
    run_mk(1u);
    cmp("conv qkv", snap(bqkv, nqkv), rq_conv, nqkv);
    if (getenv("MKD")) {
        const std::vector<float> g = snap(bqkv, nqkv);
        size_t r[3] = {0, 0, 0};
        for (size_t i = 0; i < nqkv; ++i) {
            const double den = std::fabs(rq_conv[i]) > 1e-6 ? std::fabs(rq_conv[i]) : 1e-6;
            if (std::fabs(g[i] - rq_conv[i]) / den > 1e-4) r[i < 2048 ? 0 : i < 4096 ? 1 : 2]++;
        }
        std::fprintf(stderr, "  conv bad by region: q=%zu k=%zu v=%zu\n", r[0], r[1], r[2]);
    }
    if (getenv("MKD")) {   // host model of the conv stage at the first mismatches
        const std::vector<float> got = snap(bqkv, nqkv);
        const float* cw = bconvw.as<float>();
        for (size_t i : {3535u, 3536u, 5000u, 8191u, 0u, 100u}) {
            const float* cs = cs0.data();
            float acc = cw[i * 4 + 0] * cs[0 * CONVD + i] + cw[i * 4 + 1] * cs[1 * CONVD + i] +
                        cw[i * 4 + 2] * cs[2 * CONVD + i] + cw[i * 4 + 3] * qkvz0[i];
            const float mdl = acc / (1.0f + expf(-acc));
            std::fprintf(stderr, "  i=%zu got=%.7g ref=%.7g host=%.7g  qkvz=%.7g cs0=%.7g cs1=%.7g cs2=%.7g\n",
                         i, got[i], rq_conv[i], mdl, qkvz0[i], cs[i], cs[CONVD + i], cs[2 * CONVD + i]);
        }
    }
    reset();
    run_mk(3u);
    cmp("shift cst", snap(bcstate, 3 * CONVD), r_cstate, 3 * CONVD);
    if (getenv("MKD")) {
        const uint32_t* bb = bbar.as<uint32_t>();
        std::fprintf(stderr, "  bar after mask3: arr=%u rel=%u gen=%u done=%u timeout=%u\n", bb[0], bb[1], bb[2], bb[3], bb[5]);
        reset();
        run_mk(2u);
        const float* cs2 = bcstate.as<float>();
        std::fprintf(stderr, "  mask2 cstate: %.7g %.7g %.7g (in %.7g %.7g %.7g)\n", cs2[0], cs2[CONVD], cs2[2 * CONVD], cs0[0], cs0[CONVD], cs0[2 * CONVD]);
        reset();
        run_mk(3u);
        const float* cs = bcstate.as<float>();
        std::fprintf(stderr, "  cstate mk: %.7g %.7g %.7g | ref: %.7g %.7g %.7g | in0: %.7g %.7g %.7g\n",
                     cs[0], cs[CONVD], cs[2 * CONVD], r_cstate[0], r_cstate[CONVD], r_cstate[2 * CONVD],
                     cs0[0], cs0[CONVD], cs0[2 * CONVD]);
    }
    reset();
    run_mk(7u);
    cmp("l2 qkv", snap(bqkv, nqkv), rq_l2, nqkv);
    if (getenv("MKD")) {
        const float* g = bqkv.as<float>();
        std::fprintf(stderr, "  l2 probe qkv[0] mk=%.7g postl2=%.7g precon=%.7g | qkv[2048] mk=%.7g post=%.7g pre=%.7g\n",
                     g[0], rq_l2[0], rq_conv[0], g[2048], rq_l2[2048], rq_conv[2048]);
    }
    reset();
    run_mk(15u);
    cmp("step y", snap(by, VD), y_step, VD);
    cmp("step oout", snap(boout, VD), r_oout, VD);
    cmp("step state", snap(bstate, (size_t)NVH * DV * DK), r_state, (size_t)NVH * DV * DK);
    reset();
    run_mk(31u);
    cmp("gate y", snap(by, VD), y_gate, VD);

    if (bad) { std::fprintf(stderr, "FAIL mk_gdn_test (%d buffers)\n", bad); return 1; }
    std::fprintf(stderr, "PASS mk_gdn_test\n");
    return 0;
}
