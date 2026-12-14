// q8_q_test.cpp - is the queued Q8_0 branch of q4k_mv_q the same arithmetic as q8_0_mv?
// The mapping differs (16 threads/row here, one warp/row there), so the sum order differs and this
// is a TOLERANCE test, not a bit test - unlike the Q4_K branch, which is bit-identical.
#include "../src/vk_rt.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint32_t rng = 999u;
static uint32_t rnd() { rng = rng * 1664525u + 1013904223u; return rng; }

int main() {
    const uint32_t n_in = 512, nb = n_in / 32u, M = 2;
    const uint32_t rows[M] = {32, 48};
    unsigned woff[M], yoff[M], wtot = 0, ytot = 0;
    for (uint32_t m = 0; m < M; ++m) {
        woff[m] = wtot; wtot += rows[m] * nb * 34u; wtot = (wtot + 255u) / 256u * 256u;
        yoff[m] = ytot; ytot += rows[m];
    }

    vk::Context ctx;
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"q8_0_mv.comp", "q4k_mv_q.comp"});
    vk::Pipeline pr = ctx.pipeline(lib, "q8_0_mv");
    vk::Pipeline pq = ctx.pipeline(lib, "q4k_mv_q");

    vk::Buffer W = ctx.alloc(wtot), X = ctx.alloc(n_in * 4);
    vk::Buffer Ya = ctx.alloc(ytot * 4), Yb = ctx.alloc(ytot * 4);
    vk::Buffer UN = ctx.alloc(4096), DE = ctx.alloc(1024), CT = ctx.alloc(64), CTL = ctx.alloc(16);
    auto* w = W.as<uint32_t>();
    for (unsigned i = 0; i < wtot / 4; ++i) w[i] = rnd();
    auto* x = X.as<float>();
    for (uint32_t i = 0; i < n_in; ++i) x[i] = (float)((int)(rnd() % 2000) - 1000) / 500.0f;

    std::vector<uint32_t> un;
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t r = 0; r < rows[m]; r += 16) { un.push_back(m); un.push_back(r); }
    const uint32_t n_units = (uint32_t)un.size() / 2;
    std::memcpy(UN.as<uint32_t>(), un.data(), un.size() * 4);
    uint32_t* de = DE.as<uint32_t>();   // stride 7: {w_buf, w_off, y_buf, y_off, rows, nb, code}
    for (uint32_t m = 0; m < M; ++m) {
        de[7 * m + 0] = 0u; de[7 * m + 1] = woff[m]; de[7 * m + 2] = 0u; de[7 * m + 3] = yoff[m];
        de[7 * m + 4] = rows[m]; de[7 * m + 5] = nb; de[7 * m + 6] = 8u;   // code 8 = Q8_0
    }
    std::memset(CT.as<uint32_t>(), 0, 64);
    std::memset(CTL.as<uint32_t>(), 0, 16);

    std::vector<vk::Dispatch> ref;
    for (uint32_t m = 0; m < M; ++m) {
        vk::Dispatch d; d.p = &pr;
        d.args = {vk::Arg::B(W, woff[m]), vk::Arg::B(X), vk::Arg::B(Ya, yoff[m] * 4),
                  vk::Arg::V(n_in), vk::Arg::V(rows[m]), vk::Arg::V(1.0f)};
        d.grid[0] = (rows[m] + 7u) / 8u; d.tg[0] = 256;
        ref.push_back(d);
    }
    const double t_ref = ctx.run(ref) * 1e3;

    vk::Buffer ybs[1] = {Yb}, wbs[1] = {W};
    auto Bb = [](vk::Buffer& b, int bind) { vk::Arg a = vk::Arg::B(b); a.bind = bind; return a; };
    vk::Dispatch q; q.p = &pq;
    q.args = {Bb(W, 0), Bb(X, 1), Bb(Yb, 2), Bb(UN, 3), Bb(DE, 4), Bb(CT, 5),
              vk::Arg::BArr(ybs, 1, 6), Bb(CTL, 7), vk::Arg::BArr(wbs, 1, 8),
              vk::Arg::V(n_units), vk::Arg::V(80u), vk::Arg::V(0u), vk::Arg::V(0u)};
    q.grid[0] = 80; q.tg[0] = 256;
    const double t_q = ctx.run({q}) * 1e3;

    const float* a = Ya.as<float>();
    const float* b = Yb.as<float>();
    double worst = 0; uint32_t bad = 0;
    for (uint32_t i = 0; i < ytot; ++i) {
        const double d = std::fabs((double)a[i] - b[i]) / (std::fabs((double)a[i]) + 1e-6);
        if (d > worst) worst = d;
        if (d > 1e-4) ++bad;
    }
    std::fprintf(stderr, "Q8_0 queued branch: %u matrices, %u units, %u rows  ref %.3f ms (%zu disp)  queued %.3f ms (1 disp)\n",
                 M, n_units, ytot, t_ref, ref.size(), t_q);
    std::fprintf(stderr, "max rel err %.3e, rows over 1e-4: %u/%u  %s\n", worst, bad, ytot,
                 (bad == 0 && t_q > 0) ? "PASS" : "FAIL");
    return (bad == 0) ? 0 : 1;
}
