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


static const uint64_t IQ2XXS_GRID[256] = {
0x0808080808080808,0x080808080808082b,0x0808080808081919,0x0808080808082b08,
0x0808080808082b2b,0x0808080808190819,0x0808080808191908,0x08080808082b0808,
0x08080808082b082b,0x08080808082b2b08,0x08080808082b2b2b,0x0808080819080819,
0x0808080819081908,0x0808080819190808,0x0808080819192b08,0x08080808192b0819,
0x08080808192b1908,0x080808082b080808,0x080808082b08082b,0x080808082b082b2b,
0x080808082b2b082b,0x0808081908080819,0x0808081908081908,0x0808081908190808,
0x0808081908191919,0x0808081919080808,0x080808192b081908,0x080808192b192b08,
0x0808082b08080808,0x0808082b0808082b,0x0808082b082b082b,0x0808082b2b08082b,
0x0808190808080819,0x0808190808081908,0x0808190808190808,0x08081908082b0819,
0x08081908082b1908,0x0808190819080808,0x080819081908082b,0x0808190819082b08,
0x08081908192b0808,0x080819082b080819,0x080819082b081908,0x080819082b190808,
0x080819082b2b1908,0x0808191908080808,0x080819190808082b,0x0808191908082b08,
0x08081919082b0808,0x080819191908192b,0x08081919192b2b19,0x080819192b080808,
0x080819192b190819,0x0808192b08082b19,0x0808192b08190808,0x0808192b19080808,
0x0808192b2b081908,0x0808192b2b2b1908,0x08082b0808080808,0x08082b0808081919,
0x08082b0808082b08,0x08082b0808191908,0x08082b08082b2b08,0x08082b0819080819,
0x08082b0819081908,0x08082b0819190808,0x08082b081919082b,0x08082b082b082b08,
0x08082b1908081908,0x08082b1919080808,0x08082b2b0808082b,0x08082b2b08191908,
0x0819080808080819,0x0819080808081908,0x0819080808190808,0x08190808082b0819,
0x0819080819080808,0x08190808192b0808,0x081908082b081908,0x081908082b190808,
0x081908082b191919,0x0819081908080808,0x0819081908082b08,0x08190819082b0808,
0x0819081919190808,0x0819081919192b2b,0x081908192b080808,0x0819082b082b1908,
0x0819082b19081919,0x0819190808080808,0x0819190808082b08,0x08191908082b0808,
0x08191908082b1919,0x0819190819082b19,0x081919082b080808,0x0819191908192b08,
0x08191919192b082b,0x0819192b08080808,0x0819192b0819192b,0x08192b0808080819,
0x08192b0808081908,0x08192b0808190808,0x08192b0819080808,0x08192b082b080819,
0x08192b1908080808,0x08192b1908081919,0x08192b192b2b0808,0x08192b2b19190819,
0x082b080808080808,0x082b08080808082b,0x082b080808082b2b,0x082b080819081908,
0x082b0808192b0819,0x082b08082b080808,0x082b08082b08082b,0x082b0819082b2b19,
0x082b081919082b08,0x082b082b08080808,0x082b082b0808082b,0x082b190808080819,
0x082b190808081908,0x082b190808190808,0x082b190819080808,0x082b19081919192b,
0x082b191908080808,0x082b191919080819,0x082b1919192b1908,0x082b192b2b190808,
0x082b2b0808082b08,0x082b2b08082b0808,0x082b2b082b191908,0x082b2b2b19081908,
0x1908080808080819,0x1908080808081908,0x1908080808190808,0x1908080808192b08,
0x19080808082b0819,0x19080808082b1908,0x1908080819080808,0x1908080819082b08,
0x190808081919192b,0x19080808192b0808,0x190808082b080819,0x190808082b081908,
0x190808082b190808,0x1908081908080808,0x19080819082b0808,0x19080819192b0819,
0x190808192b080808,0x190808192b081919,0x1908082b08080819,0x1908082b08190808,
0x1908082b19082b08,0x1908082b1919192b,0x1908082b192b2b08,0x1908190808080808,
0x1908190808082b08,0x19081908082b0808,0x190819082b080808,0x190819082b192b19,
0x190819190819082b,0x19081919082b1908,0x1908192b08080808,0x19082b0808080819,
0x19082b0808081908,0x19082b0808190808,0x19082b0819080808,0x19082b0819081919,
0x19082b1908080808,0x19082b1919192b08,0x19082b19192b0819,0x19082b192b08082b,
0x19082b2b19081919,0x19082b2b2b190808,0x1919080808080808,0x1919080808082b08,
0x1919080808190819,0x1919080808192b19,0x19190808082b0808,0x191908082b080808,
0x191908082b082b08,0x1919081908081908,0x191908191908082b,0x191908192b2b1908,
0x1919082b2b190819,0x191919082b190808,0x191919082b19082b,0x1919191908082b2b,
0x1919192b08080819,0x1919192b19191908,0x19192b0808080808,0x19192b0808190819,
0x19192b0808192b19,0x19192b08192b1908,0x19192b1919080808,0x19192b2b08082b08,
0x192b080808081908,0x192b080808190808,0x192b080819080808,0x192b0808192b2b08,
0x192b081908080808,0x192b081919191919,0x192b082b08192b08,0x192b082b192b0808,
0x192b190808080808,0x192b190808081919,0x192b191908190808,0x192b19190819082b,
0x192b19192b081908,0x192b2b081908082b,0x2b08080808080808,0x2b0808080808082b,
0x2b08080808082b2b,0x2b08080819080819,0x2b0808082b08082b,0x2b08081908081908,
0x2b08081908192b08,0x2b08081919080808,0x2b08082b08190819,0x2b08190808080819,
0x2b08190808081908,0x2b08190808190808,0x2b08190808191919,0x2b08190819080808,
0x2b081908192b0808,0x2b08191908080808,0x2b0819191908192b,0x2b0819192b191908,
0x2b08192b08082b19,0x2b08192b19080808,0x2b08192b192b0808,0x2b082b080808082b,
0x2b082b1908081908,0x2b082b2b08190819,0x2b19080808081908,0x2b19080808190808,
0x2b190808082b1908,0x2b19080819080808,0x2b1908082b2b0819,0x2b1908190819192b,
0x2b1908192b080808,0x2b19082b19081919,0x2b19190808080808,0x2b191908082b082b,
0x2b19190819081908,0x2b19191919190819,0x2b192b082b080819,0x2b192b19082b0808,
0x2b2b08080808082b,0x2b2b080819190808,0x2b2b08082b081919,0x2b2b081908082b19,
0x2b2b082b08080808,0x2b2b190808192b08,0x2b2b2b0819190808,0x2b2b2b1908081908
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
    const uint16_t* qs16 = (const uint16_t*)(block + 2);
    double total = 0.0;
    for (int ib = 0; ib < 8; ++ib) {
        uint32_t aux[2]; std::memcpy(aux, qs16 + 4*ib, 8);
        const uint8_t* aux8 = (const uint8_t*)aux;
        const float dbv = d * (0.5f + (float)(aux[1] >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            uint8_t signs = KSIGNS[(aux[1] >> (7*l)) & 127];
            const uint8_t* grid = (const uint8_t*)&IQ2XXS_GRID[aux8[l]];
            for (int j = 0; j < 8; ++j) {
                float v = dbv * (float)grid[j];
                if (signs & (1u << j)) v = -v;
                total += (double)v * x[ib*32 + l*8 + j];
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
            want += cpu_block_dot(&W[((size_t)r * nb + b) * 66], &x[b * 256]);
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
                want += cpu_block_dot(&W2[((size_t)r * nb + b) * 66], &x[b * 256]);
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
                    w3 += cpu_block_dot(&WG[((size_t)r * nb + b) * 66], &x[b * 256]);
                    w4 += cpu_block_dot(&WG2[((size_t)r * nb + b) * 66], &x[b * 256]);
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
