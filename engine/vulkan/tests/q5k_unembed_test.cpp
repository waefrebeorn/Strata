// q5k_unembed_test.cpp - gate for q5k_logits + argmax_reduce vs CPU oracle
// (Q5_K dequant dot mirrored from gguf_reader.c; first-max tie-break).
// Synthetic Q5_K unembed: rows=1000, D=2048. Exit 0 = argmax match.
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
    if (exp == 0) bits = sign | (frac << 13);
    else if (exp == 31) bits = sign | 0x7f800000u | (frac << 13);
    else bits = sign | ((uint32_t)(exp + 112) << 23) | (frac << 13);
    float f; std::memcpy(&f, &bits, 4); return f;
}

static void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static float cpu_row_dot(const uint8_t* row, const float* x, uint32_t D) {
    const uint32_t nb = D / 256;
    float acc = 0.0f;  // float order mirrors shader chunk accumulation
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row + b * 176;
        uint16_t db, mb; std::memcpy(&db, blk, 2); std::memcpy(&mb, blk + 2, 2);
        const float d = f16_to_f32(db), dmin = f16_to_f32(mb);
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        int is = 0;
        for (int c = 0; c < 4; ++c) {
            uint8_t sc, m;
            get_scale_min_k4(is, scales, &sc, &m); const float d1 = d * sc, m1 = dmin * m;
            get_scale_min_k4(is + 1, scales, &sc, &m); const float d2 = d * sc, m2 = dmin * m;
            float a0 = 0.0f, a1 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                uint8_t lo = qs[c * 32 + l];
                float qlo = (lo & 0xF) + (((qh[l] >> (2 * c)) & 1) ? 16 : 0);
                float qhi = (lo >> 4) + (((qh[l] >> (2 * c + 1)) & 1) ? 16 : 0);
                a0 += (d1 * qlo - m1) * x[b * 256 + c * 64 + l];
                a1 += (d2 * qhi - m2) * x[b * 256 + c * 64 + 32 + l];
            }
            acc += a0 + a1;
            is += 2;
        }
    }
    return acc;
}

static uint32_t rng_state = 0x2f9e1u;
static uint8_t rng_byte() {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return (uint8_t)(rng_state >> 24);
}

int main() {
    vk::Context ctx;
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"q5k_logits.comp", "argmax_reduce.comp"});
    vk::Pipeline pl = ctx.pipeline(lib, "q5k_logits");
    vk::Pipeline pr = ctx.pipeline(lib, "argmax_reduce");

    const uint32_t D = 2048, rows = 1000;
    const uint32_t row_bytes = (D / 256) * 176;
    const uint32_t tiles = (rows + 255) / 256;
    std::vector<uint8_t> W((size_t)rows * row_bytes);
    for (auto& b : W) b = rng_byte();
    for (size_t blk = 0; blk < (size_t)rows * (D / 256); ++blk) {
        uint16_t dv = (uint16_t)(0x3800u + (rng_byte() & 0x3F) * 16u);
        uint16_t mv = (uint16_t)(0x2C00u + (rng_byte() & 0x3F) * 16u);
        std::memcpy(&W[blk * 176], &dv, 2);
        std::memcpy(&W[blk * 176 + 2], &mv, 2);
    }
    std::vector<float> x(D);
    for (uint32_t i = 0; i < D; ++i) x[i] = std::sin((float)i * 0.01f);

    vk::Buffer bw = ctx.alloc(W.size());
    vk::Buffer bx = ctx.alloc(x.size() * 4);
    vk::Buffer bpv = ctx.alloc(tiles * 4);
    vk::Buffer bpi = ctx.alloc(tiles * 4);
    vk::Buffer boi = ctx.alloc(4);
    vk::Buffer bov = ctx.alloc(4);
    std::memcpy(bw.ptr, W.data(), W.size());
    std::memcpy(bx.ptr, x.data(), x.size() * 4);

    vk::Dispatch d1;
    d1.p = &pl;
    d1.args.push_back(vk::Arg::B(bw));
    d1.args.push_back(vk::Arg::B(bx));
    d1.args.push_back(vk::Arg::B(bpv));
    d1.args.push_back(vk::Arg::B(bpi));
    d1.args.push_back(vk::Arg::V(D));
    d1.args.push_back(vk::Arg::V(rows));
    d1.grid[0] = tiles;
    d1.tg[0] = 256;
    vk::Dispatch d2;
    d2.p = &pr;
    d2.args.push_back(vk::Arg::B(bpv));
    d2.args.push_back(vk::Arg::B(bpi));
    d2.args.push_back(vk::Arg::B(boi));
    d2.args.push_back(vk::Arg::B(bov));
    d2.args.push_back(vk::Arg::V(tiles));
    d2.grid[0] = 1;
    d2.tg[0] = 256;
    double ms = ctx.run({d1, d2}) * 1e3;

    uint32_t want_i = 0;
    float want_v = -1e30f, second = -1e30f;
    for (uint32_t r = 0; r < rows; ++r) {
        float v = cpu_row_dot(&W[(size_t)r * row_bytes], x.data(), D);
        if (v > want_v) { second = want_v; want_v = v; want_i = r; }
        else if (v > second) second = v;
    }
    uint32_t got_i; float got_v;
    std::memcpy(&got_i, boi.ptr, 4);
    std::memcpy(&got_v, bov.ptr, 4);
    std::fprintf(stderr, "argmax: got %u (%.6g) want %u (%.6g) margin %.3g gpu=%.3fms\n",
                 got_i, got_v, want_i, want_v, want_v - second, ms);
    if (got_i != want_i || !std::isfinite(got_v)) return 1;
    std::fprintf(stderr, "PASS q5k_unembed_argmax\n");
    return 0;
}
