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




static uint32_t rng_state = 0x9e3779b9u;
static uint8_t rng_byte() {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return (uint8_t)(rng_state >> 24);
}

int main() {
    vk::Context ctx;
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"iq2xxs_gu.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "iq2xxs_gu");  // leg170 fused gate+up probe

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

    std::vector<uint8_t> W2((size_t)rows * nb * 66);  // leg170 stream 2
    for (auto& b : W2) b = rng_byte();
    for (size_t blk2 = 0; blk2 < (size_t)rows * nb; ++blk2) {
        uint8_t* b = &W2[blk2 * 66];
        uint16_t dv = (uint16_t)(0x3800u + (rng_byte() & 0x3F) * 16u);
        std::memcpy(b, &dv, 2);
    }
    vk::Buffer bw = ctx.alloc(W.size());
    vk::Buffer bx = ctx.alloc(x.size() * 4);
    vk::Buffer by = ctx.alloc(rows * 4);
    vk::Buffer bw2 = ctx.alloc(W2.size());
    vk::Buffer by2 = ctx.alloc(rows * 4);
    std::memcpy(bw.ptr, W.data(), W.size());
    std::memcpy(bw2.ptr, W2.data(), W2.size());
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
        d.args.push_back(vk::Arg::B(bw2));  // leg170 W2 binding 5
        d.args.push_back(vk::Arg::B(by2));  // leg170 Y2 binding 6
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
    {  // leg170 stream-2 parity
        const float* y2v = by2.as<float>();
        int bad2 = 0; double mr2 = 0.0;
        for (uint32_t r = 0; r < rows; ++r) {
            double want = 0.0;
            for (uint32_t b = 0; b < nb; ++b)
                want += cpu_iq2xxs_block(&W2[((size_t)r * nb + b) * 66], &x[b * 256]);
            double rel = std::fabs(y2v[r] - want) / (std::fabs(want) + 1e-3);
            if (rel > mr2) mr2 = rel;
            if (rel > 1e-3 && ++bad2 < 4) std::fprintf(stderr, "GU row %u: got %g want %g rel %g\n", r, y2v[r], want, rel);
        }
        std::fprintf(stderr, "gu-parity2: max_rel=%.3g bad=%d\n", mr2, bad2);
        if (bad2) return 1;
    }

    // Timing shape: BATCHED 8 experts x 512 rows (real gu/up dispatch), report-only.
    // Batched-indexing parity is gated by q4_runner_test ladder (full model).
    const uint32_t trows = 512, nexp = 8, ttrows = trows * nexp;
    vk::Buffer tw = ctx.alloc_device((size_t)ttrows * nb * 66);
    if (tw.ptr) std::memset(tw.ptr, 0x5a, (size_t)ttrows * nb * 66);
    else ctx.transfer({vk::Context::write(tw, 0, W.data(), W.size())});
    vk::Buffer ty = ctx.alloc(ttrows * 4);
    vk::Buffer tw2 = ctx.alloc_device((size_t)ttrows * nb * 66);  // leg170
    if (tw2.ptr) std::memset(tw2.ptr, 0x5a, (size_t)ttrows * nb * 66);
    vk::Buffer ty2 = ctx.alloc(ttrows * 4);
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
        d.args.push_back(vk::Arg::B(tw2));  // leg170 W2
        d.args.push_back(vk::Arg::B(ty2));  // leg170 Y2
    d.grid[0] = (ttrows + 15) / 16;
    d.tg[0] = 256;
    std::vector<vk::Dispatch> tape(100, d);
    double tms = ctx.run_graph(tape) / 100.0;
    double gib = (double)ttrows * nb * 66 / (1024.0 * 1024 * 1024);
    std::fprintf(stderr, "timing-gu: %ux%u batched x2streams %.3fms (report-only)\n",
                 ttrows, n_in, tms * 1e3, gib / tms);

    {  // leg170 in-situ mimic: use_idx=1 + use_yoff=1 (runner batch_gu mode)
        const uint32_t RP = 512, NG = 8;
        const uint32_t slots8[NG] = {3, 0, 7, 1, 5, 2, 6, 4};
        const size_t ebytes = (size_t)RP * nb * 66;
        std::vector<uint8_t> WB(ebytes * NG), WB2(ebytes * NG);
        for (auto& b : WB) b = rng_byte();
        for (auto& b : WB2) b = rng_byte();
        for (size_t k = 0; k < (size_t)NG * RP * nb; ++k) {
            uint16_t dv = (uint16_t)(0x3800u + (rng_byte() & 0x3F) * 16u);
            std::memcpy(&WB[k * 66], &dv, 2);
            dv = (uint16_t)(0x3800u + (rng_byte() & 0x3F) * 16u);
            std::memcpy(&WB2[k * 66], &dv, 2);
        }
        vk::Buffer bw3 = ctx.alloc(WB.size()); std::memcpy(bw3.ptr, WB.data(), WB.size());
        vk::Buffer bw4 = ctx.alloc(WB2.size()); std::memcpy(bw4.ptr, WB2.data(), WB2.size());
        vk::Buffer bidx = ctx.alloc(NG * 4); vk::Buffer byoff = ctx.alloc(NG * 4);
        for (uint32_t g = 0; g < NG; ++g) { bidx.as<uint32_t>()[g] = slots8[g]; byoff.as<uint32_t>()[g] = g * RP; }
        vk::Buffer by3 = ctx.alloc((size_t)NG * RP * 4);
        vk::Buffer by4 = ctx.alloc((size_t)NG * RP * 4);
        vk::Dispatch d;
        d.p = &p;
        d.args.push_back(vk::Arg::B(bw3));
        d.args.push_back(vk::Arg::B(bx));
        d.args.push_back(vk::Arg::B(by3));
        d.args.push_back(vk::Arg::V(n_in));
        d.args.push_back(vk::Arg::V(RP * NG));
        d.args.push_back(vk::Arg::V((uint32_t)ebytes));
        d.args.push_back(vk::Arg::V(0u));
        d.args.push_back(vk::Arg::V(RP));
        d.args.push_back(vk::Arg::B(bidx));
        d.args.push_back(vk::Arg::V(1u));  // use_idx
        d.args.push_back(vk::Arg::B(byoff));
        d.args.push_back(vk::Arg::V(1u));  // use_yoff
        d.args.push_back(vk::Arg::B(bw4));
        d.args.push_back(vk::Arg::B(by4));
        d.grid[0] = (RP * NG + 15) / 16; d.tg[0] = 256;
        ctx.run({d});
        int bad3 = 0, bad4 = 0; double mr3 = 0, mr4 = 0;
        const float* y3 = by3.as<float>(); const float* y4 = by4.as<float>();
        for (uint32_t g = 0; g < NG; ++g) {
            const uint8_t* WG = &WB[(size_t)slots8[g] * ebytes];
            const uint8_t* WG2 = &WB2[(size_t)slots8[g] * ebytes];
            for (uint32_t r = 0; r < RP; ++r) {
                double w3 = 0, w4 = 0;
                for (uint32_t b = 0; b < nb; ++b) {
                    w3 += cpu_iq2xxs_block(&WG[((size_t)r * nb + b) * 66], &x[b * 256]);
                    w4 += cpu_iq2xxs_block(&WG2[((size_t)r * nb + b) * 66], &x[b * 256]);
                }
                double r3 = std::fabs(y3[g * RP + r] - w3) / (std::fabs(w3) + 1e-3);
                double r4 = std::fabs(y4[g * RP + r] - w4) / (std::fabs(w4) + 1e-3);
                if (r3 > mr3) mr3 = r3; if (r4 > mr4) mr4 = r4;
                if (r3 > 1e-3 && ++bad3 < 4) std::fprintf(stderr, "batched G g=%u r=%u got %g want %g\n", g, r, y3[g*RP+r], w3);
                if (r4 > 1e-3 && ++bad4 < 4) std::fprintf(stderr, "batched U g=%u r=%u got %g want %g\n", g, r, y4[g*RP+r], w4);
            }
        }
        std::fprintf(stderr, "gu-batched: gate max_rel=%.3g bad=%d | up max_rel=%.3g bad=%d\n", mr3, bad3, mr4, bad4);
        if (bad3 || bad4) return 1;
    }
    std::fprintf(stderr, "PASS iq2xxs_gu\n");
    return 0;
}
