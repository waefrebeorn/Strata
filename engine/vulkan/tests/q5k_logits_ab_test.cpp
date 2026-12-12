// leg151 debug: q5k_logits (incumbent) vs q5k_logits_pk (packed) on identical
// synthetic Q5_K weights. Repack done host-side exactly as runner does.
// Oracle: CPU row logits (original layout semantics) -> argmax.
#include "../src/vk_rt.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cstdlib>

static uint16_t f2h(float v) {
    uint32_t x; std::memcpy(&x, &v, 4);
    uint32_t s = (x >> 31) & 1u; int e = (int)((x >> 23) & 0xffu) - 112;
    uint32_t m = x & 0x7fffffu;
    if (e >= 31) return (uint16_t)((s << 15) | (31u << 10));
    if (e <= 0) return (uint16_t)(s << 15);
    return (uint16_t)((s << 15) | ((uint32_t)e << 10) | (m >> 13));
}
static float h2f(uint16_t h) {
    uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
    float v = e == 0 ? (m / 1024.0f) * 0x1p-14f : (1.0f + m / 1024.0f) * ldexpf(1.0f, (int)e - 15);
    return s ? -v : v;
}

int main() {
    vk::Context ctx;
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"q5k_logits.comp", "q5k_logits_pk.comp", "argmax_reduce.comp"});
    vk::Pipeline p_old = ctx.pipeline(lib, "q5k_logits");
    vk::Pipeline p_new = ctx.pipeline(lib, "q5k_logits_pk");
    vk::Pipeline p_red = ctx.pipeline(lib, "argmax_reduce");

    const uint32_t ROWS = 256, D = 2048, NB = D / 256;
    std::vector<uint8_t> W((size_t)ROWS * NB * 176);
    uint32_t rng = 0x1234567u;
    auto rnd = [&]() { rng = rng * 1664525u + 1013904223u; return (rng >> 24) & 0xFFu; };
    for (auto& b : W) b = (uint8_t)rnd();
    {  // sane d/dmin per block (random f16 bits would be inf/nan - association noise)
        uint16_t dd = f2h(0.01f), dm = f2h(0.003f);
        for (uint32_t i = 0; i < ROWS * NB; ++i) {
            uint8_t* blk = &W[(size_t)i * 176];
            blk[0] = dd & 0xFF; blk[1] = dd >> 8;
            blk[2] = dm & 0xFF; blk[3] = dm >> 8;
        }
    }
    std::vector<float> X(D);
    for (uint32_t i = 0; i < D; ++i) X[i] = std::sin(i * 0.01f) * 0.5f + (i % 5) * 0.03f;

    // packed repack (mirror of runner)
    std::vector<uint8_t> PK(W.size());
    for (uint32_t r = 0; r < ROWS; ++r) {
        for (uint32_t bb = 0; bb < NB; ++bb) {
            const uint8_t* blk = &W[((size_t)r * NB + bb) * 176];
            uint8_t* dst = &PK[((size_t)r * NB + bb) * 176];
            std::memcpy(dst, blk + 48, 128);
            std::memcpy(dst + 128, blk + 16, 32);
            std::memcpy(dst + 160, blk + 4, 12);
            std::memcpy(dst + 172, blk, 4);
        }
    }

    // CPU oracle (incumbent semantics)
    auto scmin = [](const uint8_t* sc, uint j, uint& s, uint& m) {
        if (j < 4u) { s = sc[j] & 63u; m = sc[j + 4u] & 63u; }
        else { s = (sc[j + 4u] & 0xFu) | ((sc[j - 4u] >> 6u) << 4u); m = (sc[j + 4u] >> 4u) | ((sc[j] >> 6u) << 4u); }
    };
    float best = -1e30f; int besti = -1;
    double row0 = 0;
    for (uint32_t r = 0; r < ROWS; ++r) {
        double acc = 0;
        for (uint32_t b = 0; b < NB; ++b) {
            const uint8_t* blk = &W[((size_t)r * NB + b) * 176];
            float d = h2f((uint16_t)(blk[0] | (blk[1] << 8)));
            float dmin = h2f((uint16_t)(blk[2] | (blk[3] << 8)));
            const uint8_t* qs = blk + 48; const uint8_t* qh = blk + 16; const uint8_t* sc = blk + 4;
            for (uint32_t c = 0; c < 4; ++c) {
                uint s1, m1, s2, m2;
                scmin(sc, 2 * c, s1, m1); scmin(sc, 2 * c + 1, s2, m2);
                float d1 = d * s1, m1v = dmin * m1, d2 = d * s2, m2v = dmin * m2;
                for (uint32_t lane = 0; lane < 32; ++lane) {
                    uint byte = qs[c * 32 + lane];
                    uint qhb = qh[lane];
                    float qlo = (byte & 0xF) + (((qhb >> (2 * c)) & 1) ? 16.f : 0.f);
                    float qhi = (byte >> 4) + (((qhb >> (2 * c + 1)) & 1) ? 16.f : 0.f);
                    acc += (d1 * qlo - m1v) * X[b * 256 + c * 64 + lane];
                    acc += (d2 * qhi - m2v) * X[b * 256 + c * 64 + 32 + lane];
                }
            }
        }
        if (r == 0) row0 = acc;
        if (acc > best) { best = (float)acc; besti = (int)r; }
    }
    std::printf("oracle: argmax=%d val=%.6f row0=%.6f\n", besti, best, row0);

    vk::Buffer bw = ctx.alloc(W.size()); std::memcpy(bw.ptr, W.data(), W.size());
    vk::Buffer bp = ctx.alloc(PK.size()); std::memcpy(bp.ptr, PK.data(), PK.size());
    vk::Buffer bx = ctx.alloc(D * 4); std::memcpy(bx.ptr, X.data(), D * 4);
    vk::Buffer pv = ctx.alloc(64 * 4), pi = ctx.alloc(64 * 4);
    vk::Buffer ov = ctx.alloc(4), oi = ctx.alloc(4);

    auto run = [&](vk::Pipeline& p, vk::Buffer& w, uint32_t tiles) {
        vk::Dispatch d; d.p = &p;
        d.args = {vk::Arg::B(w), vk::Arg::B(bx), vk::Arg::B(pv), vk::Arg::B(pi), vk::Arg::V(D), vk::Arg::V(ROWS)};
        d.grid[0] = tiles; d.tg[0] = 256;
        ctx.run({d});
        vk::Dispatch rd; rd.p = &p_red;
        rd.args = {vk::Arg::B(pv), vk::Arg::B(pi), vk::Arg::B(oi), vk::Arg::B(ov), vk::Arg::V(tiles)};
        rd.grid[0] = 1; rd.tg[0] = 256;
        ctx.run({rd});
    };
    run(p_old, bw, (ROWS + 7) / 8);
    uint32_t oi_old = oi.as<uint32_t>()[0]; float ov_old = ov.as<float>()[0];
    std::printf("incumbent: argmax=%u val=%.6f\n", oi_old, ov_old);
    run(p_new, bp, (ROWS + 15) / 16);
    uint32_t oi_new = oi.as<uint32_t>()[0]; float ov_new = ov.as<float>()[0];
    std::printf("packed:    argmax=%u val=%.6f\n", oi_new, ov_new);
    double rel = std::fabs(ov_new - ov_old) / (std::fabs(ov_old) + 1e-3);
    bool ok = (oi_new == oi_old) && rel < 1e-3;
    std::printf("%s q5k_logits_ab (oracle argmax=%d)\n", ok ? "PASS" : "FAIL", besti);
    return ok ? 0 : 1;
}
