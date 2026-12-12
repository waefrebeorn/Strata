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

static void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static float cpu_block_dot(const uint8_t* block, const float* x) {
    uint16_t db, mb;
    std::memcpy(&db, block, 2);
    std::memcpy(&mb, block + 2, 2);
    const float d = f16_to_f32(db), dmin = f16_to_f32(mb);
    const uint8_t* scales = block + 4;
    const uint8_t* qs = block + 16;
    double total = 0.0;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, scales, &sc, &m);
        const float d1 = d * sc, m1 = dmin * m;
        get_scale_min_k4(is + 1, scales, &sc, &m);
        const float d2 = d * sc, m2 = dmin * m;
        const uint8_t* bq = qs + j / 2;
        for (int l = 0; l < 32; ++l) {
            total += (double)(d1 * (bq[l] & 0xF) - m1) * x[j + l];
            total += (double)(d2 * (bq[l] >> 4) - m2) * x[j + 32 + l];
        }
        is += 2;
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
    int lib = ctx.compile({"q4k_mv_idot.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "q4k_mv_idot");

    const uint32_t n_in = 2048;
    const uint32_t rows = 37;  // odd: grid tail
    const uint32_t nb = n_in / 256;
    std::vector<uint8_t> W((size_t)rows * nb * 144);
    for (auto& b : W) b = rng_byte();
    // keep d/dmin finite+normal: force exponent bits of the two fp16 halves
    for (size_t blk = 0; blk < (size_t)rows * nb; ++blk) {
        uint8_t* b = &W[blk * 144];
        uint16_t dv = (uint16_t)(0x3800u + (rng_byte() & 0x3F) * 16u);  // d in [1,2)
        uint16_t mv = (uint16_t)(0x2C00u + (rng_byte() & 0x3F) * 16u);  // dmin in [0.125,0.25)
        std::memcpy(b, &dv, 2); std::memcpy(b + 2, &mv, 2);
    }
    std::vector<float> x(n_in);
    for (uint32_t i = 0; i < n_in; ++i) x[i] = std::sin((float)i * 0.013f) * 0.7f + (float)(i % 7) * 0.01f;

    vk::Buffer bw = ctx.alloc(W.size());
    vk::Buffer bx = ctx.alloc(x.size() * 4);
    vk::Buffer by = ctx.alloc(rows * 4);
    std::memcpy(bw.ptr, W.data(), W.size());
    std::memcpy(bx.ptr, x.data(), x.size() * 4);
    // leg147: int8-quantize x per 32-group (host) for idot kernel
    vk::Buffer bxq = ctx.alloc(x.size());
    vk::Buffer bxs = ctx.alloc((x.size() / 32) * 4);
    {
        uint8_t* qp = (uint8_t*)bxq.ptr; float* sp = bxs.as<float>();
        for (size_t g2 = 0; g2 < x.size() / 32; ++g2) {
            float amax = 0; for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[g2*32+j]));
            float dsc = amax / 127.0f; sp[g2] = dsc;
            for (int j = 0; j < 32; ++j) {
                int v = dsc > 0 ? (int)std::nearbyint(x[g2*32+j] / dsc) : 0;
                v = std::max(-127, std::min(127, v));
                qp[g2*32+j] = (uint8_t)(v & 0xFF);
            }
        }
    }

    auto run = [&](uint32_t r) {
        vk::Dispatch d;
        d.p = &p;
        d.args.push_back(vk::Arg::B(bw));
        d.args.push_back(vk::Arg::B(bxq));
        d.args.push_back(vk::Arg::B(bxs));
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
            want += cpu_block_dot(&W[((size_t)r * nb + b) * 144], &x[b * 256]);
        double got = y[r];
        if (!std::isfinite(got) || !std::isfinite(want)) { std::fprintf(stderr, "nonfinite row %u\n", r); ++bad; }
        double rel = std::fabs(got - want) / (std::fabs(want) + 1e-3);
        if (rel > max_rel) max_rel = rel;
        if (rel > 5e-2 && ++bad < 5)  // leg147: int8-act quant noise tolerance
            std::fprintf(stderr, "row %u: got %g want %g rel %g\n", r, got, want, rel);
    }
    std::fprintf(stderr, "parity: rows=%u n_in=%u max_rel=%.3g gpu=%.3fms bad=%d\n",
                 rows, n_in, max_rel, ms * 1e3, bad);
    if (bad) return 1;

    // Timing shape: 8192x2048 (GDN qkv-class projection), report-only.
    const uint32_t trows = 12288;
    vk::Buffer tw = ctx.alloc_device((size_t)trows * nb * 144);
    if (tw.ptr) std::memset(tw.ptr, 0x5a, (size_t)trows * nb * 144);
    else ctx.transfer({vk::Context::write(tw, 0, W.data(), W.size())});  // mirror path: seed head only (timing shape)
    vk::Buffer ty = ctx.alloc(trows * 4);
    vk::Dispatch d;
    d.p = &p;
    d.args.push_back(vk::Arg::B(tw));
    d.args.push_back(vk::Arg::B(bxq));
        d.args.push_back(vk::Arg::B(bxs));
    d.args.push_back(vk::Arg::B(ty));
    d.args.push_back(vk::Arg::V(n_in));
    d.args.push_back(vk::Arg::V(trows));
    d.grid[0] = (trows + 15) / 16;
    d.tg[0] = 256;
    double tms = 0.0;
    { std::vector<vk::Dispatch> tape(100, d); tms = ctx.run_graph(tape) / 100.0; }
    double gib = (double)trows * nb * 144 / (1024.0 * 1024 * 1024);
    std::fprintf(stderr, "timing: %ux%u %.3fms  %.1f GB/s effective (report-only)\n",
                 trows, n_in, tms * 1e3, gib / tms);
    {   // leg145: cold-DRAM shape (70MB >> 32MB L2) - honest DRAM-bound rate
        const uint32_t crows = 65536;
        vk::Buffer cw = ctx.alloc_device((size_t)crows * nb * 144);
        if (cw.ptr) std::memset(cw.ptr, 0x5a, (size_t)crows * nb * 144);
        else ctx.transfer({vk::Context::write(cw, 0, W.data(), W.size())});
        vk::Buffer cy = ctx.alloc(crows * 4);
        vk::Dispatch cd; cd.p = &p;
        cd.args.push_back(vk::Arg::B(cw)); cd.args.push_back(vk::Arg::B(bxq));
        cd.args.push_back(vk::Arg::B(bxs)); cd.args.push_back(vk::Arg::B(cy));
        cd.args.push_back(vk::Arg::V(n_in)); cd.args.push_back(vk::Arg::V(crows));
        cd.grid[0] = (crows + 15) / 16; cd.tg[0] = 256;
        { std::vector<vk::Dispatch> warm(3, cd); ctx.run_graph(warm); }
        const int REP = 30;
        std::vector<vk::Dispatch> tape(REP, cd);
        double ct = ctx.run_graph(tape) / REP;
        double cg = (double)crows * nb * 144 / (1024.0 * 1024 * 1024);
        std::fprintf(stderr, "cold-timing: %ux%u %.3fms  %.1f GB/s effective (report-only)\n", crows, n_in, ct * 1e3, cg / ct);
        ctx.free(cw); ctx.free(cy);
    }
    std::fprintf(stderr, "PASS q4k_mv\n");
    return 0;
}
