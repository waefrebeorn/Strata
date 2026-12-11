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


static const uint32_t IQ3XXS_GRID[256] = {
0x04040404,0x04040414,0x04040424,0x04040c0c,
0x04040c1c,0x04040c3e,0x04041404,0x04041414,
0x04041c0c,0x04042414,0x04043e1c,0x04043e2c,
0x040c040c,0x040c041c,0x040c0c04,0x040c0c14,
0x040c140c,0x040c142c,0x040c1c04,0x040c1c14,
0x040c240c,0x040c2c24,0x040c3e04,0x04140404,
0x04140414,0x04140424,0x04140c0c,0x04141404,
0x04141414,0x04141c0c,0x04141c1c,0x04141c3e,
0x04142c0c,0x04142c3e,0x04143e2c,0x041c040c,
0x041c043e,0x041c0c04,0x041c0c14,0x041c142c,
0x041c3e04,0x04240c1c,0x04241c3e,0x04242424,
0x04242c3e,0x04243e1c,0x04243e2c,0x042c040c,
0x042c043e,0x042c1c14,0x042c2c14,0x04341c2c,
0x04343424,0x043e0c04,0x043e0c24,0x043e0c34,
0x043e241c,0x043e340c,0x0c04040c,0x0c04041c,
0x0c040c04,0x0c040c14,0x0c04140c,0x0c04141c,
0x0c041c04,0x0c041c14,0x0c041c24,0x0c04243e,
0x0c042c04,0x0c0c0404,0x0c0c0414,0x0c0c0c0c,
0x0c0c1404,0x0c0c1414,0x0c14040c,0x0c14041c,
0x0c140c04,0x0c140c14,0x0c14140c,0x0c141c04,
0x0c143e14,0x0c1c0404,0x0c1c0414,0x0c1c1404,
0x0c1c1c0c,0x0c1c2434,0x0c1c3434,0x0c24040c,
0x0c24042c,0x0c242c04,0x0c2c1404,0x0c2c1424,
0x0c2c2434,0x0c2c3e0c,0x0c34042c,0x0c3e1414,
0x0c3e2404,0x14040404,0x14040414,0x14040c0c,
0x14040c1c,0x14041404,0x14041414,0x14041434,
0x14041c0c,0x14042414,0x140c040c,0x140c041c,
0x140c042c,0x140c0c04,0x140c0c14,0x140c140c,
0x140c1c04,0x140c341c,0x140c343e,0x140c3e04,
0x14140404,0x14140414,0x14140c0c,0x14140c3e,
0x14141404,0x14141414,0x14141c3e,0x14142404,
0x14142c2c,0x141c040c,0x141c0c04,0x141c0c24,
0x141c3e04,0x141c3e24,0x14241c2c,0x14242c1c,
0x142c041c,0x142c143e,0x142c240c,0x142c3e24,
0x143e040c,0x143e041c,0x143e0c34,0x143e242c,
0x1c04040c,0x1c040c04,0x1c040c14,0x1c04140c,
0x1c04141c,0x1c042c04,0x1c04342c,0x1c043e14,
0x1c0c0404,0x1c0c0414,0x1c0c1404,0x1c0c1c0c,
0x1c0c2424,0x1c0c2434,0x1c14040c,0x1c14041c,
0x1c140c04,0x1c14142c,0x1c142c14,0x1c143e14,
0x1c1c0c0c,0x1c1c1c1c,0x1c241c04,0x1c24243e,
0x1c243e14,0x1c2c0404,0x1c2c0434,0x1c2c1414,
0x1c2c2c2c,0x1c340c24,0x1c341c34,0x1c34341c,
0x1c3e1c1c,0x1c3e3404,0x24040424,0x24040c3e,
0x24041c2c,0x24041c3e,0x24042c1c,0x24042c3e,
0x240c3e24,0x24141404,0x24141c3e,0x24142404,
0x24143404,0x24143434,0x241c043e,0x241c242c,
0x24240424,0x24242c0c,0x24243424,0x242c142c,
0x242c241c,0x242c3e04,0x243e042c,0x243e0c04,
0x243e0c14,0x243e1c04,0x2c040c14,0x2c04240c,
0x2c043e04,0x2c0c0404,0x2c0c0434,0x2c0c1434,
0x2c0c2c2c,0x2c140c24,0x2c141c14,0x2c143e14,
0x2c1c0414,0x2c1c2c1c,0x2c240c04,0x2c24141c,
0x2c24143e,0x2c243e14,0x2c2c0414,0x2c2c1c0c,
0x2c342c04,0x2c3e1424,0x2c3e2414,0x34041424,
0x34042424,0x34042434,0x34043424,0x340c140c,
0x340c340c,0x34140c3e,0x34143424,0x341c1c04,
0x341c1c34,0x34242424,0x342c042c,0x342c2c14,
0x34341c1c,0x343e041c,0x343e140c,0x3e04041c,
0x3e04042c,0x3e04043e,0x3e040c04,0x3e041c14,
0x3e042c14,0x3e0c1434,0x3e0c2404,0x3e140c14,
0x3e14242c,0x3e142c14,0x3e1c0404,0x3e1c0c2c,
0x3e1c1c1c,0x3e1c3404,0x3e24140c,0x3e24240c,
0x3e2c0404,0x3e2c0414,0x3e2c1424,0x3e341c04
};
static const uint8_t KSIGNS[128] = {
0,129,130,3,132,5,6,135,136,9,10,139,12,141,142,15,
144,17,18,147,20,149,150,23,24,153,154,27,156,29,30,159,
160,33,34,163,36,165,166,39,40,169,170,43,172,45,46,175,
48,177,178,51,180,53,54,183,184,57,58,187,60,189,190,63,
192,65,66,195,68,197,198,71,72,201,202,75,204,77,78,207,
80,209,210,83,212,85,86,215,216,89,90,219,92,221,222,95,
96,225,226,99,228,101,102,231,232,105,106,235,108,237,238,111,
240,113,114,243,116,245,246,119,120,249,250,123,252,125,126,255
};




static float cpu_block_dot(const uint8_t* block, const float* x) {
    uint16_t db; std::memcpy(&db, block, 2);
    const float d = f16_to_f32(db);
    const uint8_t* qs = block + 2;
    const uint8_t* sas = block + 66;
    double total = 0.0;
    for (int ib = 0; ib < 8; ++ib) {
        uint32_t aux; std::memcpy(&aux, sas + 4*ib, 4);
        const float dbv = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            uint8_t signs = KSIGNS[(aux >> (7*l)) & 127];
            const int8_t* g1 = (const int8_t*)&IQ3XXS_GRID[qs[8*ib + 2*l]];
            const int8_t* g2 = (const int8_t*)&IQ3XXS_GRID[qs[8*ib + 2*l + 1]];
            for (int j = 0; j < 4; ++j) {
                float v1 = dbv * (float)g1[j];
                if (signs & (1u << j)) v1 = -v1;
                float v2 = dbv * (float)g2[j];
                if (signs & (1u << (j+4))) v2 = -v2;
                total += (double)v1 * x[ib*32 + l*8 + j];
                total += (double)v2 * x[ib*32 + l*8 + 4 + j];
            }
        }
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
    int lib = ctx.compile({"iq3xxs_mv.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "iq3xxs_mv");

    const uint32_t n_in = 2048;
    const uint32_t rows = 37;  // odd: grid tail
    const uint32_t nb = n_in / 256;
    std::vector<uint8_t> W((size_t)rows * nb * 98);
    for (auto& b : W) b = rng_byte();
    for (size_t blk2 = 0; blk2 < (size_t)rows * nb; ++blk2) {
        uint8_t* b = &W[blk2 * 98];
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
        d.args.push_back(vk::Arg::V(r * nb * 98));
        d.args.push_back(vk::Arg::V(0u));
        d.args.push_back(vk::Arg::V(r));
        d.args.push_back(vk::Arg::V(0u));  // use_idx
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
            want += cpu_block_dot(&W[((size_t)r * nb + b) * 98], &x[b * 256]);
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
    vk::Buffer tw = ctx.alloc_device((size_t)trows * nb * 98);
    if (tw.ptr) std::memset(tw.ptr, 0x5a, (size_t)trows * nb * 98);
    else ctx.transfer({vk::Context::write(tw, 0, W.data(), W.size())});  // mirror path: seed head only (timing shape)
    vk::Buffer ty = ctx.alloc(trows * 4);
    vk::Dispatch d;
    d.p = &p;
    d.args.push_back(vk::Arg::B(tw));
    d.args.push_back(vk::Arg::B(bx));
    d.args.push_back(vk::Arg::B(ty));
        d.args.push_back(vk::Arg::B(bx));  // IDX dummy (use_idx=0)
    d.args.push_back(vk::Arg::V(n_in));
    d.args.push_back(vk::Arg::V(trows));
    d.args.push_back(vk::Arg::V(trows * nb * 98));
    d.args.push_back(vk::Arg::V(0u));
    d.args.push_back(vk::Arg::V(trows));
        d.args.push_back(vk::Arg::V(0u));  // use_idx
    d.grid[0] = (trows + 15) / 16;
    d.tg[0] = 256;
    double tms = 0.0;
    for (int i = 0; i < 5; ++i) tms = ctx.run({d});
    double gib = (double)trows * nb * 98 / (1024.0 * 1024 * 1024);
    std::fprintf(stderr, "timing: %ux%u %.3fms  %.1f GB/s effective (report-only)\n",
                 trows, n_in, tms * 1e3, gib / tms);
    std::fprintf(stderr, "PASS iq3xxs_mv\n");
    return 0;
}
