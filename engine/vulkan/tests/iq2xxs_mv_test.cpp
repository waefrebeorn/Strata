// iq2xxs_mv_test.cpp - parity gate for q4/iq2xxs_mv.comp vs CPU oracle
// mirroring dequant_iq2_xxs.c semantics (tables generated from gguf_reader.c)
// (get_scale_min_k4 crossed indexing included). Synthetic Q4_K matrix with
// deterministic bytes; odd row count exercises the grid tail. Then a
// 8192x2048 timing shape (the GDN trunk projection size) printed for the
// ledger - timing is report-only, parity is the gate.
// Exit 0 = PASS.
#include "../src/vk_rt.h"
#include "../src/cpu_iq2.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>





static uint32_t rng_state = 0x9e3779b9u;
static uint8_t rng_byte() {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return (uint8_t)(rng_state >> 24);
}

int main() {
    vk::Context ctx;
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"iq2xxs_mv.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "iq2xxs_mv");

    const uint32_t n_in = 2048;
    const uint32_t rows = 37;  // odd: grid tail
    const uint32_t nb = n_in / 256;
    std::vector<uint8_t> W((size_t)rows * nb * 66);
    for (auto& b : W) b = rng_byte();
    for (size_t blk2 = 0; blk2 < (size_t)rows * nb; ++blk2) {
        uint8_t* b = &W[blk2 * 66];
        uint16_t dv = (uint16_t)(0x3800u + (rng_byte() & 0x3F) * 16u);
        std::memcpy(b, &dv, 2);
    }
    std::vector<float> x(n_in);
    for (uint32_t i = 0; i < n_in; ++i) x[i] = std::sin((float)i * 0.013f) * 0.7f + (float)(i % 7) * 0.01f;

    vk::Buffer bw = ctx.alloc(W.size());
    vk::Buffer bx = ctx.alloc(x.size() * 4);
    vk::Buffer by = ctx.alloc(rows * 4);
    std::memcpy(bw.ptr, W.data(), W.size());
    std::memcpy(bx.ptr, x.data(), x.size() * 4);

    auto run = [&](uint32_t r) {
        vk::Dispatch d;
        d.p = &p;
        d.args.push_back(vk::Arg::B(bw));
        d.args.push_back(vk::Arg::B(bx));
        d.args.push_back(vk::Arg::B(by));
        d.args.push_back(vk::Arg::B(bx));  // IDX dummy (use_idx=0)
        d.args.push_back(vk::Arg::V(n_in));
        d.args.push_back(vk::Arg::V(r));
        d.args.push_back(vk::Arg::V(r * nb * 66));
        d.args.push_back(vk::Arg::V(0u));
        d.args.push_back(vk::Arg::V(r));
        d.args.push_back(vk::Arg::V(0u));  // use_idx
        d.args.push_back(vk::Arg::B(bx));  // YOFF dummy (leg87)
        d.args.push_back(vk::Arg::V(0u));  // use_yoff
        d.grid[0] = (r + 15) / 16;
        d.tg[0] = 256;
        return ctx.run({d});
    };
    double ms = run(rows);

    const float* y = by.as<float>();
    int bad = 0;
    double max_rel = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        double want = 0.0;
        for (uint32_t b = 0; b < nb; ++b)
            want += cpu_iq2xxs_block(&W[((size_t)r * nb + b) * 66], &x[b * 256]);
        double got = y[r];
        if (!std::isfinite(got) || !std::isfinite(want)) { std::fprintf(stderr, "nonfinite row %u\n", r); ++bad; }
        double rel = std::fabs(got - want) / (std::fabs(want) + 1e-3);
        if (rel > max_rel) max_rel = rel;
        if (rel > 1e-3 && ++bad < 5)
            std::fprintf(stderr, "row %u: got %g want %g rel %g\n", r, got, want, rel);
    }
    std::fprintf(stderr, "parity: rows=%u n_in=%u max_rel=%.3g gpu=%.3fms bad=%d\n",
                 rows, n_in, max_rel, ms * 1e3, bad);
    if (bad) return 1;

    // Timing shape: BATCHED 8 experts x 512 rows (real gu/up dispatch), report-only.
    // Batched-indexing parity is gated by q4_runner_test ladder (full model).
    const uint32_t trows = 512, nexp = 8, ttrows = trows * nexp;
    vk::Buffer tw = ctx.alloc_device((size_t)ttrows * nb * 66);
    if (tw.ptr) std::memset(tw.ptr, 0x5a, (size_t)ttrows * nb * 66);
    else ctx.transfer({vk::Context::write(tw, 0, W.data(), W.size())});
    vk::Buffer ty = ctx.alloc(ttrows * 4);
    vk::Dispatch d;
    d.p = &p;
    d.args.push_back(vk::Arg::B(tw));
    d.args.push_back(vk::Arg::B(bx));
    d.args.push_back(vk::Arg::B(ty));
        d.args.push_back(vk::Arg::B(bx));  // IDX dummy (use_idx=0)
    d.args.push_back(vk::Arg::V(n_in));
    d.args.push_back(vk::Arg::V(ttrows));
    d.args.push_back(vk::Arg::V(trows * nb * 66));
    d.args.push_back(vk::Arg::V(0u));
    d.args.push_back(vk::Arg::V(trows));
        d.args.push_back(vk::Arg::V(0u));  // use_idx
        d.args.push_back(vk::Arg::B(bx));  // YOFF dummy (leg87)
        d.args.push_back(vk::Arg::V(0u));  // use_yoff
    d.grid[0] = (ttrows + 15) / 16;
    d.tg[0] = 256;
    std::vector<vk::Dispatch> tape(100, d);
    double tms = ctx.run_graph(tape) / 100.0;
    double gib = (double)ttrows * nb * 66 / (1024.0 * 1024 * 1024);
    std::fprintf(stderr, "timing: %ux%u batched %.3fms  %.1f GB/s effective (report-only)\n",
                 ttrows, n_in, tms * 1e3, gib / tms);
    std::fprintf(stderr, "PASS iq2xxs_mv\n");
    return 0;
}
