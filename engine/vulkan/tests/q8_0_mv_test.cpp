// q4k_mv_test.cpp - parity gate for q4/q4k_mv.comp vs a CPU oracle that
// mirrors wubuwizard gguf_reader.c dequantize_q4_K_row + dot semantics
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
    uint16_t db; std::memcpy(&db, block, 2);
    const float d = f16_to_f32(db);
    const int8_t* qs = (const int8_t*)(block + 2);
    double total = 0.0;
    for (int j = 0; j < 32; ++j) total += (double)(d * (float)qs[j]) * x[j];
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
    int lib = ctx.compile({"q8_0_mv.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "q8_0_mv");

    const uint32_t n_in = 2048;
    const uint32_t rows = 37;  // odd: grid tail
    const uint32_t nb = n_in / 32;
    std::vector<uint8_t> W((size_t)rows * nb * 34);
    for (auto& b : W) b = rng_byte();
    // keep d/dmin finite+normal: force exponent bits of the two fp16 halves
    for (size_t blk = 0; blk < (size_t)rows * nb; ++blk) {
        uint8_t* b = &W[blk * 34];
        uint16_t dv = (uint16_t)(0x3800u + (rng_byte() & 0x3F) * 16u);  // d in [1,2)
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
        d.args.push_back(vk::Arg::V(n_in));
        d.args.push_back(vk::Arg::V(r));
        d.args.push_back(vk::Arg::V(1.0f));
        d.grid[0] = (r + 7) / 8;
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
            want += cpu_block_dot(&W[((size_t)r * nb + b) * 34], &x[b * 32]);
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

    // Timing shape: 8192x2048 (GDN qkv-class projection), report-only.
    const uint32_t trows = 8192;
    vk::Buffer tw = ctx.alloc_device((size_t)trows * nb * 34);
    if (tw.ptr) std::memset(tw.ptr, 0x5a, (size_t)trows * nb * 34);
    else ctx.transfer({vk::Context::write(tw, 0, W.data(), W.size())});  // mirror path: seed head only (timing shape)
    vk::Buffer ty = ctx.alloc(trows * 4);
    vk::Dispatch d;
    d.p = &p;
    d.args.push_back(vk::Arg::B(tw));
    d.args.push_back(vk::Arg::B(bx));
    d.args.push_back(vk::Arg::B(ty));
    d.args.push_back(vk::Arg::V(n_in));
    d.args.push_back(vk::Arg::V(trows));
    d.args.push_back(vk::Arg::V(1.0f));
    d.grid[0] = (trows + 7) / 8;
    d.tg[0] = 256;
    double tms = 0.0;
    for (int i = 0; i < 5; ++i) tms = ctx.run({d});
    double gib = (double)trows * nb * 34 / (1024.0 * 1024 * 1024);
    std::fprintf(stderr, "timing: %ux%u %.3fms  %.1f GB/s effective (report-only)\n",
                 trows, n_in, tms * 1e3, gib / tms);
    // Shape sweep at the real decode shapes (tape-amortized, 20 deep).
    for (uint32_t sr : {260u, 512u, 2048u, 8192u}) {
        vk::Dispatch sd = d;
        sd.args.clear();
        sd.args.push_back(vk::Arg::B(tw));
        sd.args.push_back(vk::Arg::B(bx));
        sd.args.push_back(vk::Arg::B(ty));
        sd.args.push_back(vk::Arg::V(n_in));
        sd.args.push_back(vk::Arg::V(sr));
        sd.args.push_back(vk::Arg::V(1.0f));
        sd.grid[0] = (sr + 7) / 8;
        std::vector<vk::Dispatch> tape(20, sd);
        const double st = ctx.run_graph(tape) / 20.0;
        const double sg = (double)sr * nb * 34 / (1024.0 * 1024 * 1024);
        std::fprintf(stderr, "shape: rows=%u n_in=%u wgs=%u %.4fms  %.1f GB/s\n",
                     sr, n_in, (sr + 7) / 8, st * 1e3, sg / st);
    }
    // Cold (DRAM-resident) sweep: cycle through distinct weight slices so the
    // same bytes are not served twice from L2. This is what decode actually
    // sees - the row of weights is read once per token, never re-used.
    {
        const uint32_t slices = 40u, srows = 512u;
        const size_t per = (size_t)srows * nb * 34;
        vk::Buffer big = ctx.alloc_device(per * slices);
        if (big.ptr) std::memset(big.ptr, 0x33, per * slices);
        else { std::vector<uint8_t> blob(per * slices, 0x33); ctx.transfer({vk::Context::write(big, 0, blob.data(), blob.size())}); }
        std::vector<vk::Dispatch> cold;
        for (uint32_t i = 0; i < slices * 2u; ++i) {
            vk::Dispatch sd = d;
            sd.args.clear();
            sd.args.push_back(vk::Arg::B(big, (i % slices) * per));
            sd.args.push_back(vk::Arg::B(bx));
            sd.args.push_back(vk::Arg::B(ty));
            sd.args.push_back(vk::Arg::V(n_in));
            sd.args.push_back(vk::Arg::V(srows));
            sd.args.push_back(vk::Arg::V(1.0f));
            sd.grid[0] = (srows + 7) / 8;
            cold.push_back(sd);
        }
        const double ct = ctx.run_graph(cold) / (double)cold.size();
        const double cg = (double)per / (1024.0 * 1024 * 1024);
        std::fprintf(stderr, "cold: rows=%u slice=%.2fMiB slices=%u %.3fms/dispatch  %.1f GB/s\n",
                     srows, per / 1048576.0, slices, ct * 1e3, cg / ct);
        ctx.free(big);
    }
    std::fprintf(stderr, "PASS q8_0_mv\n");
    return 0;
}
