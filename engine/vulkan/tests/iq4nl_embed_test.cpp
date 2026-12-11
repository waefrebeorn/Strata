// iq4nl_embed_test.cpp - parity gate for q4/iq4nl_embed.comp vs CPU oracle
// (dequant_iq4nl semantics: d(fp16) per 32-elem block, KV nibble table).
// Synthetic embedding table (64 rows x 2048), 5 token ids incl. repeats.
// Exit 0 = PASS.
#include "../src/vk_rt.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static const int8_t KV[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    int exp = (h >> 10) & 0x1f;
    uint32_t frac = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) bits = sign | (frac << 13);
    else if (exp == 31) bits = sign | 0x7f800000u | (frac << 13);
    else bits = sign | ((uint32_t)(exp + 112) << 23) | (frac << 13);
    float f; std::memcpy(&f, &bits, 4); return f;
}

static uint32_t rng_state = 0x77c3u;
static uint8_t rng_byte() {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return (uint8_t)(rng_state >> 24);
}

int main() {
    vk::Context ctx;
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"iq4nl_embed.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "iq4nl_embed");

    const uint32_t D = 2048, nrows = 64, ntok = 5;
    const uint32_t row_bytes = (D / 32) * 18;
    std::vector<uint8_t> E((size_t)nrows * row_bytes);
    for (auto& b : E) b = rng_byte();
    for (size_t blk = 0; blk < (size_t)nrows * (D / 32); ++blk) {
        uint16_t dv = (uint16_t)(0x3800u + (rng_byte() & 0x3F) * 16u);
        std::memcpy(&E[blk * 18], &dv, 2);
    }
    std::vector<uint32_t> ids = {0, 63, 7, 7, 42};
    vk::Buffer be = ctx.alloc(E.size());
    vk::Buffer bi = ctx.alloc(ids.size() * 4);
    vk::Buffer by = ctx.alloc((size_t)ntok * D * 4);
    std::memcpy(be.ptr, E.data(), E.size());
    std::memcpy(bi.ptr, ids.data(), ids.size() * 4);

    vk::Dispatch d;
    d.p = &p;
    d.args.push_back(vk::Arg::B(be));
    d.args.push_back(vk::Arg::B(bi));
    d.args.push_back(vk::Arg::B(by));
    d.args.push_back(vk::Arg::V(D));
    d.args.push_back(vk::Arg::V(row_bytes));
    d.grid[0] = ntok;
    d.tg[0] = 256;
    ctx.run({d});
    const float* gy = by.as<float>();
    int bad = 0;
    double max_rel = 0.0;
    for (uint32_t t = 0; t < ntok; ++t) {
        const uint8_t* row = &E[(size_t)ids[t] * row_bytes];
        for (uint32_t e = 0; e < D; ++e) {
            uint16_t dh; std::memcpy(&dh, row + (e / 32) * 18, 2);
            float dv = f16_to_f32(dh);
            uint8_t qb = row[(e / 32) * 18 + 2 + ((e & 31) & 15)];
            uint code = (e & 31) < 16 ? (qb & 0xF) : (qb >> 4);
            double want = (double)dv * KV[code];
            double got = gy[t * D + e];
            if (!std::isfinite(gy[t * D + e])) ++bad;
            double rel = std::fabs(got - want) / (std::fabs(want) + 1e-6);
            if (rel > max_rel) max_rel = rel;
        }
    }
    std::fprintf(stderr, "max_rel=%.3g bad=%d\n", max_rel, bad);
    if (bad || max_rel > 1e-5) return 1;
    std::fprintf(stderr, "PASS iq4nl_embed\n");
    return 0;
}
