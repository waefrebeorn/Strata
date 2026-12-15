// q4k_cpu_parity.cpp - CPU Q4_K block decode (the block format the GPU kernel reads) vs the GPU q4k_mv_ilp output.
// Correctness gate before any CPU expert share: the CPU path must reproduce the GPU's per-row results.
#include "../src/vk_rt.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>

static inline float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, f;
    if (exp == 0) {                 // subnormal / zero
        float v = (float)man * (1.0f / 16777216.0f);
        return (h & 0x8000u) ? -v : v;
    }
    if (exp == 31) f = sign | 0x7F800000u | (man << 13);
    else f = sign | ((exp - 15 + 127) << 23) | (man << 13);
    float r; std::memcpy(&r, &f, 4); return r;
}

static void scale_min_cpu(uint32_t j, const uint8_t* sc, uint32_t* d, uint32_t* m) {
    if (j < 4u) { *d = sc[j] & 63u; *m = sc[j + 4u] & 63u; }
    else if (j == 4u) { *d = (sc[8] & 0xFu) | ((sc[0] >> 6u) << 4u); *m = (sc[8] >> 4u) | ((sc[4] >> 6u) << 4u); }
    else if (j == 5u) { *d = (sc[9] & 0xFu) | ((sc[1] >> 6u) << 4u); *m = (sc[9] >> 4u) | ((sc[5] >> 6u) << 4u); }
    else if (j == 6u) { *d = (sc[10] & 0xFu) | ((sc[2] >> 6u) << 4u); *m = (sc[10] >> 4u) | ((sc[6] >> 6u) << 4u); }
    else { *d = (sc[11] & 0xFu) | ((sc[3] >> 6u) << 4u); *m = (sc[11] >> 4u) | ((sc[7] >> 6u) << 4u); }
}

// one Q4_K superblock (144 B, 256 weights) dotted with x[0..255]
static float cpu_block(const uint8_t* blk, const float* x) {
    const float d = h2f((uint16_t)(blk[0] | (blk[1] << 8)));
    const float dmin = h2f((uint16_t)(blk[2] | (blk[3] << 8)));
    const uint8_t* sc = blk + 4;
    const uint8_t* qs = blk + 16;
    float acc = 0.0f;
    for (uint32_t sb = 0; sb < 8; ++sb) {
        uint32_t u, v; scale_min_cpu(sb, sc, &u, &v);
        const float d1 = d * (float)u, m1v = dmin * (float)v;
        const uint32_t g = sb >> 1, h = sb & 1;
        for (uint32_t r = 0; r < 32; ++r) {
            const uint8_t byt = qs[g * 32u + r];
            const uint32_t q = h ? (byt >> 4u) : (byt & 0xFu);
            acc += d1 * (float)q * x[sb * 32u + r] - m1v * x[sb * 32u + r];
        }
    }
    return acc;
}

int main() {
    const uint32_t rows = 64, n_in = 512;      // small, exhaustive enough
    const uint32_t nb = n_in / 256u;
    const uint32_t wbytes = rows * nb * 144u;
    std::vector<uint8_t> Wv(wbytes);
    uint32_t s = 12345u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return (uint8_t)(s >> 24); };
    for (uint32_t r = 0; r < rows; ++r) for (uint32_t b = 0; b < nb; ++b) {
        uint8_t* blk = Wv.data() + (r * nb + b) * 144u;
        blk[0] = 0x00; blk[1] = 0x3C; blk[2] = 0x00; blk[3] = 0x34;   // d=1.0, dmin=0.25
        for (uint32_t i = 4; i < 144; ++i) blk[i] = rnd();
    }
    std::vector<float> xv(n_in);
    for (uint32_t i = 0; i < n_in; ++i) xv[i] = (float)((int)(i % 23) - 11) * 0.05f;

    vk::Context ctx; ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"q4k_mv_ilp.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "q4k_mv_ilp");
    vk::Buffer W = ctx.alloc(wbytes), X = ctx.alloc(n_in * 4), Y = ctx.alloc(rows * 4);
    std::memcpy(W.ptr, Wv.data(), wbytes);
    std::memcpy(X.ptr, xv.data(), n_in * 4);
    vk::Dispatch d; d.p = &p;
    d.args = {vk::Arg::B(W), vk::Arg::B(X), vk::Arg::B(Y), vk::Arg::V(n_in), vk::Arg::V(rows)};
    d.grid[0] = (rows + 15u) / 16u; d.tg[0] = 256;
    ctx.run({d});

    const float* yg = Y.as<float>();
    double worst = 0; uint32_t bad = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        float acc = 0;
        for (uint32_t b = 0; b < nb; ++b)
            acc += cpu_block(Wv.data() + (r * nb + b) * 144u, xv.data() + b * 256u);
        const double e = std::fabs((double)acc - yg[r]) / (std::fabs((double)yg[r]) + 1e-6);
        if (e > worst) worst = e;
        if (e > 1e-4) ++bad;
        if (r < 3) std::printf("row %u  gpu %.6f  cpu %.6f\n", r, yg[r], acc);
    }
    std::printf("%s  max rel %.3e  rows over 1e-4: %u/%u\n", bad ? "MISMATCH" : "MATCH", worst, bad, rows);
    return bad ? 1 : 0;
}
