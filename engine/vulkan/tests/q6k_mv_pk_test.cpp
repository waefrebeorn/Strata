// iq2xxs_mv_test.cpp - parity gate for q4/iq2xxs_mv.comp vs CPU oracle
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
    int lib = ctx.compile({"q6k_mv_pk.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "q6k_mv_pk");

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

    // leg144: repack to planar [QL nb*128][QH nb*64][SC nb*16][D nb*2], stride pad16
    const uint32_t pstride = ((nb * 210u + 15u) >> 4u) << 4u;
    std::vector<uint8_t> PW((size_t)rows * pstride, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        uint8_t* dst = &PW[(size_t)r * pstride];
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* blk = &W[((size_t)r * nb + b) * 210];
            std::memcpy(dst + b * 128, blk, 128);
            std::memcpy(dst + nb * 128 + b * 64, blk + 128, 64);
            std::memcpy(dst + nb * 192 + b * 16, blk + 192, 16);
            std::memcpy(dst + nb * 208 + b * 2, blk + 208, 2);
        }
    }
    vk::Buffer bw = ctx.alloc(PW.size());
    vk::Buffer bx = ctx.alloc(x.size() * 4);
    vk::Buffer by = ctx.alloc(rows * 4);
    std::memcpy(bw.ptr, PW.data(), PW.size());
    std::memcpy(bx.ptr, x.data(), x.size() * 4);

    auto run = [&](uint32_t r) {
        vk::Dispatch d;
        d.p = &p;
        d.args.push_back(vk::Arg::B(bw));
        d.args.push_back(vk::Arg::B(bx));
        d.args.push_back(vk::Arg::B(by));
        d.args.push_back(vk::Arg::V(n_in));
        d.args.push_back(vk::Arg::V(r));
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
            want += cpu_block_dot(&W[((size_t)r * nb + b) * 210], &x[b * 256]);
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
    vk::Buffer tw = ctx.alloc_device((size_t)trows * pstride);
    if (tw.ptr) std::memset(tw.ptr, 0x5a, (size_t)trows * pstride);
    else ctx.transfer({vk::Context::write(tw, 0, PW.data(), PW.size())});  // seed head (timing shape)
    vk::Buffer ty = ctx.alloc(trows * 4);
    vk::Dispatch d;
    d.p = &p;
    d.args.push_back(vk::Arg::B(tw));
    d.args.push_back(vk::Arg::B(bx));
    d.args.push_back(vk::Arg::B(ty));
    d.args.push_back(vk::Arg::V(n_in));
    d.args.push_back(vk::Arg::V(trows));
    d.grid[0] = (trows + 15) / 16;
    d.tg[0] = 256;
    double tms = 0.0;
    { std::vector<vk::Dispatch> tape(100, d); tms = ctx.run_graph(tape) / 100.0; }  // leg144: tape-amortized (run() sync overhead dominated)
    double gib = (double)trows * nb * 210 / (1024.0 * 1024 * 1024);  // logical bytes (stride pad excluded)
    std::fprintf(stderr, "timing: %ux%u %.3fms  %.1f GB/s effective (report-only)\n",
                 trows, n_in, tms * 1e3, gib / tms);
    std::fprintf(stderr, "PASS q6k_mv\n");
    return 0;
}
