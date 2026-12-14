// q4k_q_test.cpp - is the queued multi-matrix q4k GEMV EXACTLY the arithmetic of the grid version?
// Same bytes in, same bytes out, with 4 matrices of different shapes in one dispatch vs 4 dispatches.
#include "../src/vk_rt.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint32_t rng = 12345u;
static uint32_t rnd() { rng = rng * 1664525u + 1013904223u; return rng; }

int main() {
    const uint32_t n_in = 512;                    // 2 blocks of 256
    const uint32_t nb = n_in / 256u;
    const uint32_t rows[4] = {64, 32, 48, 16};
    const uint32_t M = 4;
    const uint32_t wbytes_row = nb * 144u;        // 144 bytes per Q4_K block
    const uint32_t align = 256u;

    unsigned woff[4], yoff[4];
    unsigned wtot = 0, ytot = 0;
    for (uint32_t m = 0; m < M; ++m) {
        woff[m] = wtot; wtot += rows[m] * wbytes_row; wtot = (wtot + align - 1) / align * align;
        yoff[m] = ytot; ytot += rows[m];
    }

    vk::Context ctx;
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"q4k_mv.comp", "q4k_mv_q.comp"});
    vk::Pipeline pr = ctx.pipeline(lib, "q4k_mv");
    vk::Pipeline pq = ctx.pipeline(lib, "q4k_mv_q");

    vk::Buffer W = ctx.alloc(wtot);
    vk::Buffer Wa = ctx.alloc(wtot), Wb = ctx.alloc(wtot);   // split across two WEIGHT buffers too
    vk::Buffer X = ctx.alloc(n_in * 4);
    // Two output buffers, so the queued path exercises a Y DESCRIPTOR ARRAY (the thing that blocks
    // wiring it into the dense trunk, where matrices write qkvz/ba/block separately).
    vk::Buffer Y1a = ctx.alloc(ytot * 4), Y1b = ctx.alloc(ytot * 4);   // reference
    vk::Buffer Y2a = ctx.alloc(ytot * 4), Y2b = ctx.alloc(ytot * 4);   // queued
    vk::Buffer UN = ctx.alloc(4096);
    vk::Buffer DE = ctx.alloc(1024);
    vk::Buffer CT = ctx.alloc(64);

    auto* w = W.as<uint32_t>();
    for (unsigned i = 0; i < wtot / 4; ++i) w[i] = rnd();
    std::memcpy(Wa.as<uint32_t>(), w, wtot);   // both weight buffers hold the same bytes, so a matrix
    std::memcpy(Wb.as<uint32_t>(), w, wtot);   // reads the same values whichever buffer it indexes
    auto* x = X.as<float>();
    for (uint32_t i = 0; i < n_in; ++i) x[i] = (float)((int)(rnd() % 2000) - 1000) / 500.0f;

    // units: one per 16-row chunk
    std::vector<uint32_t> un;
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t r = 0; r < rows[m]; r += 16) { un.push_back(m); un.push_back(r); }
    const uint32_t n_units = (uint32_t)un.size() / 2;
    std::memcpy(UN.as<uint32_t>(), un.data(), un.size() * 4);
    uint32_t* de = DE.as<uint32_t>();   // stride 6: {w_buf, w_off, y_buf, y_off, rows, nb}
    for (uint32_t m = 0; m < M; ++m) {
        de[6 * m + 0] = m & 1u; de[6 * m + 1] = woff[m];
        de[6 * m + 2] = m & 1u; de[6 * m + 3] = yoff[m];
        de[6 * m + 4] = rows[m]; de[6 * m + 5] = nb;
    }
    std::memset(CT.as<uint32_t>(), 0, 64);

    std::vector<vk::Dispatch> ref;
    for (uint32_t m = 0; m < M; ++m) {
        vk::Dispatch d; d.p = &pr;
        vk::Buffer& yb = (m & 1u) ? Y1b : Y1a;
        d.args = {vk::Arg::B(W, woff[m]), vk::Arg::B(X), vk::Arg::B(yb, yoff[m] * 4), vk::Arg::V(n_in), vk::Arg::V(rows[m])};
        d.grid[0] = (rows[m] + 15) / 16; d.tg[0] = 256;
        ref.push_back(d);
    }
    const double t_ref = ctx.run(ref) * 1e3;

    const uint32_t nblocks = 80;
    vk::Buffer ctl = ctx.alloc(16);
    std::memset(ctl.as<uint32_t>(), 0, 16);
    vk::Buffer ybs[2] = {Y2a, Y2b};
    vk::Buffer wbs[2] = {Wa, Wb};
    vk::Dispatch q; q.p = &pq;
    auto B = [](vk::Buffer& b, int bind) { vk::Arg a = vk::Arg::B(b); a.bind = bind; return a; };
    q.args = {B(W, 0), B(X, 1), B(Y2a, 2), B(UN, 3), B(DE, 4), B(CT, 5),
              vk::Arg::BArr(ybs, 2, 6), B(ctl, 7), vk::Arg::BArr(wbs, 2, 8),
              vk::Arg::V(n_units), vk::Arg::V(nblocks), vk::Arg::V(0u), vk::Arg::V(0u)};
    q.grid[0] = nblocks; q.tg[0] = 256;
    const double t_q = ctx.run({q}) * 1e3;

    const float* ra[2] = {Y1a.as<float>(), Y1b.as<float>()};
    const float* qu[2] = {Y2a.as<float>(), Y2b.as<float>()};
    uint32_t bad = 0, checked = 0;
    for (uint32_t m = 0; m < M; ++m) {           // only the rows each matrix owns in its own buffer
        const uint32_t yb2 = m & 1u;
        for (uint32_t r = 0; r < rows[m]; ++r) {
            const uint32_t i = yoff[m] + r;
            ++checked;
            if (std::memcmp(&ra[yb2][i], &qu[yb2][i], 4) != 0) {
                if (!bad) std::fprintf(stderr, "first diff buf%u y[%u] (m%u row%u): %a vs %a\n", yb2, i, m, r, ra[yb2][i], qu[yb2][i]);
                ++bad;
            }
        }
    }
    std::fprintf(stderr, "matrices=%u units=%u rows=%u  ref %.3f ms (4 disp)  queued %.3f ms (1 disp)  speedup %.2fx\n",
                 M, n_units, ytot, t_ref, t_q, t_ref / (t_q > 0 ? t_q : 1e-9));
    std::fprintf(stderr, "bit-identical: %s (%u/%u differ, 2 output + 2 weight buffers via descriptor arrays)\n", bad ? "NO" : "YES", bad, checked);
    std::fprintf(stderr, "queue after: ctr[0]=%u ctr[1]=%u\n", CT.as<uint32_t>()[0], CT.as<uint32_t>()[1]);
    return bad ? 1 : 0;
}
