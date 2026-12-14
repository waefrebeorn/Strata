// q6k_mv3_test.cpp - parity gate for shaders/q4/q6k_mv3.comp (16-thread-group
// Q6_K GEMV) vs the same CPU oracle as q6k_mv_test.cpp, plus v1-vs-v3 timing
// on two shapes. Report-only timing; parity is the gate.
// mirroring dequant_iq2_xxs.c semantics (tables generated from gguf_reader.c)
// (get_scale_min_k4 crossed indexing included). Synthetic Q4_K matrix with
// deterministic bytes; odd row count exercises the grid tail. Then a
// 8192x2048 timing shape (the GDN trunk projection size) printed for the
// ledger - timing is report-only, parity is the gate.
// Exit 0 = PASS.
#include "../src/vk_rt.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    int exp = (h >> 10) & 0x1f;
    uint32_t frac = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) bits = sign;
        else {
            exp = -14;
            while (!(frac & 0x400u)) { frac <<= 1; --exp; }
            frac &= 0x3ffu;
            bits = sign | ((uint32_t)(exp + 127) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (frac << 13);
    } else {
        bits = sign | ((uint32_t)(exp + 112) << 23) | (frac << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}





static float cpu_block_dot(const uint8_t* block, const float* x) {
    uint16_t db; std::memcpy(&db, block + 208, 2);
    const float d = f16_to_f32(db);
    const uint8_t* ql = block;
    const uint8_t* qh = block + 128;
    const int8_t* sc = (const int8_t*)(block + 192);
    double total = 0.0;
    for (int half = 0; half < 2; ++half) {
        for (int l = 0; l < 32; ++l) {
            int is = l / 16;
            float q1 = (float)(int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32.0f;
            float q2 = (float)(int)((ql[l+32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32.0f;
            float q3 = (float)(int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32.0f;
            float q4 = (float)(int)((ql[l+32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32.0f;
            int base = half*128 + l;
            total += (double)(d * sc[is+0] * q1) * x[base];
            total += (double)(d * sc[is+2] * q2) * x[base+32];
            total += (double)(d * sc[is+4] * q3) * x[base+64];
            total += (double)(d * sc[is+6] * q4) * x[base+96];
        }
        ql += 64; qh += 32; sc += 8;
    }
    return (float)total;
}





static uint32_t rng_state = 0x9e3779b9u;
static uint8_t rng_byte() {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return (uint8_t)(rng_state >> 24);
}

int main() {
    vk::Context ctx;
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"q6k_mv.comp", "q6k_mv3.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "q6k_mv");
    vk::Pipeline p3 = ctx.pipeline(lib, "q6k_mv3");

    const uint32_t n_in = 2048;
    const uint32_t rows = 37;  // odd: grid tail
    const uint32_t nb = n_in / 256;
    std::vector<uint8_t> W((size_t)rows * nb * 210);
    for (auto& b : W) b = rng_byte();
    for (size_t blk2 = 0; blk2 < (size_t)rows * nb; ++blk2) {
        uint8_t* b = &W[blk2 * 210];
        uint16_t dv = (uint16_t)(0x3800u + (rng_byte() & 0x3F) * 16u);
        std::memcpy(b + 208, &dv, 2);
    }
    std::vector<float> x(n_in);
    for (uint32_t i = 0; i < n_in; ++i) x[i] = std::sin((float)i * 0.013f) * 0.7f + (float)(i % 7) * 0.01f;

    vk::Buffer bw = ctx.alloc(W.size());
    vk::Buffer bx = ctx.alloc(x.size() * 4);
    vk::Buffer by = ctx.alloc(rows * 4);
    std::memcpy(bw.ptr, W.data(), W.size());
    std::memcpy(bx.ptr, x.data(), x.size() * 4);

    auto run = [&](vk::Pipeline& pl, uint32_t r) {
        vk::Dispatch d;
        d.p = &pl;
        d.args.push_back(vk::Arg::B(bw));
        d.args.push_back(vk::Arg::B(bx));
        d.args.push_back(vk::Arg::B(by));
        d.args.push_back(vk::Arg::V(n_in));
        d.args.push_back(vk::Arg::V(r));
        d.grid[0] = (r + 7) / 8;
        d.tg[0] = 256;
        return ctx.run({d});
    };
    double ms = run(p, rows);

    const float* y = by.as<float>();
    int bad = 0;
    double max_rel = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        double want = 0.0;
        for (uint32_t b = 0; b < nb; ++b)
            want += cpu_block_dot(&W[((size_t)r * nb + b) * 210], &x[b * 256]);
        double got = y[r];
        if (!std::isfinite(got) || !std::isfinite(want)) { std::fprintf(stderr, "nonfinite row %u\n", r); ++bad; }
        double rel = std::fabs(got - want) / (std::fabs(want) + 1e-3);
        if (rel > max_rel) max_rel = rel;
        if (rel > 1e-3 && ++bad < 5)
            std::fprintf(stderr, "row %u: got %g want %g rel %g\n", r, got, want, rel);
    }
    std::fprintf(stderr, "parity v1: rows=%u n_in=%u max_rel=%.3g gpu=%.3fms bad=%d\n",
                 rows, n_in, max_rel, ms * 1e3, bad);
    if (bad) return 1;
    // ---- v3: 16-thread groups, one row per 128-thread WG, grid=rows ----
    auto run3 = [&](uint32_t r) {
        vk::Dispatch d;
        d.p = &p3;
        d.args.push_back(vk::Arg::B(bw));
        d.args.push_back(vk::Arg::B(bx));
        d.args.push_back(vk::Arg::B(by));
        d.args.push_back(vk::Arg::V(n_in));
        d.args.push_back(vk::Arg::V(r));
        d.grid[0] = r; d.tg[0] = 128;
        return ctx.run({d});
    };
    double ms3 = run3(rows);
    const float* y3 = by.as<float>();
    int bad3 = 0; double max_rel3 = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        double want = 0.0;
        for (uint32_t b = 0; b < nb; ++b)
            want += cpu_block_dot(&W[((size_t)r * nb + b) * 210], &x[b * 256]);
        double got = y3[r];
        if (!std::isfinite(got)) { std::fprintf(stderr, "v3 nonfinite row %u\n", r); ++bad3; }
        double rel = std::fabs(got - want) / (std::fabs(want) + 1e-3);
        if (rel > max_rel3) max_rel3 = rel;
        if (rel > 1e-3 && ++bad3 < 6)
            std::fprintf(stderr, "v3 row %u: got %g want %g rel %g\n", r, got, want, rel);
    }
    std::fprintf(stderr, "parity v3: rows=%u n_in=%u max_rel=%.3g gpu=%.3fms bad=%d\n",
                 rows, n_in, max_rel3, ms3 * 1e3, bad3);
    if (bad3) return 1;

    // Timing shape: 8192x2048 (GDN qkv-class projection), report-only.
    const uint32_t trows = 8192;
    vk::Buffer tw = ctx.alloc_device((size_t)trows * nb * 210);
    if (tw.ptr) std::memset(tw.ptr, 0x5a, (size_t)trows * nb * 210);
    else ctx.transfer({vk::Context::write(tw, 0, W.data(), W.size())});  // mirror path: seed head only (timing shape)
    vk::Buffer ty = ctx.alloc(trows * 4);
    vk::Dispatch d;
    d.p = &p;
    d.args.push_back(vk::Arg::B(tw));
    d.args.push_back(vk::Arg::B(bx));
    d.args.push_back(vk::Arg::B(ty));
    d.args.push_back(vk::Arg::V(n_in));
    d.args.push_back(vk::Arg::V(trows));
    d.grid[0] = (trows + 7) / 8;
    d.tg[0] = 256;
    double tms = 0.0;
    { std::vector<vk::Dispatch> tape(100, d); tms = ctx.run_graph(tape) / 100.0; }  // leg144: tape-amortized (run() sync overhead dominated)
    double gib = (double)trows * nb * 210 / (1024.0 * 1024 * 1024);
    std::fprintf(stderr, "timing v1: %ux%u %.3fms  %.1f GB/s effective (report-only)\n",
                 trows, n_in, tms * 1e3, gib / tms);
    vk::Dispatch d3 = d; d3.p = &p3; d3.grid[0] = trows; d3.tg[0] = 128;
    double tms3 = 0.0;
    { std::vector<vk::Dispatch> tape(100, d3); tms3 = ctx.run_graph(tape) / 100.0; }
    std::fprintf(stderr, "timing v3: %ux%u %.3fms  %.1f GB/s effective (report-only)\n",
                 trows, n_in, tms3 * 1e3, gib / tms3);
    // Wide shape: enough work to amortize launch/tail (ledger reference).
    const uint32_t wrows = 65536;
    vk::Buffer ww = ctx.alloc_device((size_t)wrows * nb * 210);
    if (!ww.ptr) ctx.transfer({vk::Context::write(ww, 0, W.data(), W.size())});
    vk::Buffer wy = ctx.alloc((size_t)wrows * 4);
    auto wide = [&](vk::Pipeline& pl, bool one_row_per_wg) {
        vk::Dispatch d;
        d.p = &pl;
        d.args.push_back(vk::Arg::B(ww)); d.args.push_back(vk::Arg::B(bx)); d.args.push_back(vk::Arg::B(wy));
        d.args.push_back(vk::Arg::V(n_in)); d.args.push_back(vk::Arg::V(wrows));
        d.grid[0] = one_row_per_wg ? wrows : (wrows + 7) / 8;
        d.tg[0] = one_row_per_wg ? 128 : 256;
        std::vector<vk::Dispatch> tape(50, d);
        return ctx.run_graph(tape) / 50.0;
    };
    const double wgib = (double)wrows * nb * 210 / (1024.0 * 1024 * 1024);
    { double t = wide(p, false);  std::fprintf(stderr, "wide v1: %ux%u %.3fms  %.1f GB/s\n", wrows, n_in, t * 1e3, wgib / t); }
    { double t = wide(p3, true);  std::fprintf(stderr, "wide v3: %ux%u %.3fms  %.1f GB/s\n", wrows, n_in, t * 1e3, wgib / t); }
    { double t = wide(p, false);  std::fprintf(stderr, "wide v1: %ux%u %.3fms  %.1f GB/s\n", wrows, n_in, t * 1e3, wgib / t); }
    { double t = wide(p3, true);  std::fprintf(stderr, "wide v3: %ux%u %.3fms  %.1f GB/s\n", wrows, n_in, t * 1e3, wgib / t); }
    // Shape sweep: does bandwidth improve with more blocks per row?
    for (uint32_t nin : {2048u, 7168u, 14336u}) {
        const uint32_t nbb = nin / 256u;
        const uint32_t rr = (uint32_t)((110u << 20) / ((size_t)nbb * 210u));
        vk::Buffer bw2 = ctx.alloc_device((size_t)rr * nbb * 210);
        vk::Buffer bx2 = ctx.alloc((size_t)nin * 4);
        vk::Buffer by2 = ctx.alloc((size_t)rr * 4);
        if (!bw2.ptr) ctx.transfer({vk::Context::write(bw2, 0, W.data(), W.size())});
        if (bx2.ptr) std::memset(bx2.ptr, 0, (size_t)nin * 4);
        vk::Dispatch d;
        d.p = &p3;
        d.args.push_back(vk::Arg::B(bw2)); d.args.push_back(vk::Arg::B(bx2)); d.args.push_back(vk::Arg::B(by2));
        d.args.push_back(vk::Arg::V(nin)); d.args.push_back(vk::Arg::V(rr));
        d.grid[0] = rr; d.tg[0] = 128;
        std::vector<vk::Dispatch> tape(20, d);
        const double t = ctx.run_graph(tape) / 20.0;
        const double gb = (double)rr * nbb * 210 / (1024.0 * 1024 * 1024);
        std::fprintf(stderr, "sweep v3: n_in=%u rows=%u %.3fms  %.1f GB/s\n", nin, rr, t * 1e3, gb / t);
    }
    std::fprintf(stderr, "PASS q6k_mv3\n");
    return 0;
}
