// q6_gemm_test.cpp - parity gate for q4/q6_gemm.comp + q4/q8_act.comp.
// Y[M][N] = X[M][K] @ dequant(Q4_K W[N][K])^T vs double oracle. Odd shapes
// (M=37, N=4100) exercise tails; int8 activation quantization is lossy-class
// (gate relRMS < 2e-2). Timing shape M=512 tape-100 printed report-only.
#include "../src/vk_rt.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cstdlib>
#include <algorithm>

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    int exp = (h >> 10) & 0x1f;
    uint32_t frac = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) bits = sign;
        else { exp = -14; while (!(frac & 0x400u)) { frac <<= 1; --exp; } frac &= 0x3ffu;
               bits = sign | ((uint32_t)(exp + 127) << 23) | (frac << 13); }
    } else if (exp == 31) bits = sign | 0x7f800000u | (frac << 13);
    else bits = sign | ((uint32_t)(exp + 112) << 23) | (frac << 13);
    float f; std::memcpy(&f, &bits, 4); return f;
}
static void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
static double cpu_block_dot(const uint8_t* block, const float* x) {
    uint16_t db; std::memcpy(&db, block + 208, 2);
    const double d = f16_to_f32(db);
    const uint8_t* ql = block; const uint8_t* qh = block + 128; const int8_t* sc = (const int8_t*)(block + 192);
    double total = 0.0;
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            int is = l / 16;
            int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int q2 = (int)((ql[l+32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int q4 = (int)((ql[l+32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            total += d * sc[is] * q1 * x[n+l];
            total += d * sc[is+2] * q2 * x[n+l+32];
            total += d * sc[is+4] * q3 * x[n+l+64];
            total += d * sc[is+6] * q4 * x[n+l+96];
        }
        ql += 64; qh += 32; sc += 8;
    }
    return total;
}
static uint32_t rng_state = 0x9e3779b9u;
static uint8_t rng_byte() {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return (uint8_t)(rng_state >> 24);
}
static void fill_W(std::vector<uint8_t>& W, uint32_t nrows, uint32_t nb) {
    for (auto& b : W) b = rng_byte();
    for (size_t blk = 0; blk < (size_t)nrows * nb; ++blk) {
        uint8_t* b = &W[blk * 210];
        uint16_t dv = (uint16_t)(0x3800u + (rng_byte() & 0x3F) * 16u);
        std::memcpy(b + 208, &dv, 2);
    }
}

int main() {
    vk::Context ctx;
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"q8_act.comp", "q6_gemm.comp"});
    vk::Pipeline pq = ctx.pipeline(lib, "q8_act");
    vk::Pipeline pg = ctx.pipeline(lib, "q6_gemm");
    if (!ctx.has_cooperative_matrix()) { printf("SKIP: no cooperative matrix\n"); return 77; }

    const uint32_t K = std::getenv("CMK32") ? (uint32_t)std::atoi(std::getenv("CMK32")) : 2048, nb = K / 256, ng = K / 32;
    const uint32_t M = 37, N = 4100;
    const uint32_t Mp = 64;
    std::vector<uint8_t> W((size_t)N * nb * 210);
    fill_W(W, N, nb);
    std::vector<float> X((size_t)M * K);
    for (auto& v : X) v = (float)((int)(rng_byte() % 2001) - 1000) / 500.0f;

    vk::Buffer bw = ctx.alloc(W.size());
    vk::Buffer bx = ctx.alloc(X.size() * 4);
    vk::Buffer by = ctx.alloc((size_t)M * N * 4);
    vk::Buffer ba = ctx.alloc((size_t)Mp * K);
    vk::Buffer bsx = ctx.alloc((size_t)Mp * ng * 4);
    vk::Buffer bsum = ctx.alloc((size_t)Mp * ng * 4);
    const uint32_t gx = (N + 31) / 32, gy = (Mp + 63) / 64;
    vk::Buffer bscr = ctx.alloc((size_t)gx * gy * 2048);
    std::memcpy(bw.ptr, W.data(), W.size());
    std::memcpy(bx.ptr, X.data(), X.size() * 4);

    {   vk::Dispatch d; d.p = &pq;
        d.args.push_back(vk::Arg::B(bx)); d.args.push_back(vk::Arg::B(ba)); d.args.push_back(vk::Arg::B(bsx));
        d.args.push_back(vk::Arg::B(bsum));
        d.args.push_back(vk::Arg::V(K)); d.args.push_back(vk::Arg::V(K));  // q8_act {K, xstride=K}
        d.grid[0] = M; d.tg[0] = 64; ctx.run({d}); }
    vk::Dispatch dg;
    dg.p = &pg;
    dg.args.push_back(vk::Arg::B(bw)); dg.args.push_back(vk::Arg::B(ba));
    dg.args.push_back(vk::Arg::B(bsx)); dg.args.push_back(vk::Arg::B(by)); dg.args.push_back(vk::Arg::B(bscr));
    dg.args.push_back(vk::Arg::V(M)); dg.args.push_back(vk::Arg::V(Mp));
    dg.args.push_back(vk::Arg::V(N)); dg.args.push_back(vk::Arg::V(K)); dg.args.push_back(vk::Arg::V(gx)); dg.args.push_back(vk::Arg::V(N));
    dg.grid[0] = gx; dg.grid[1] = gy; dg.tg[0] = 256;
    ctx.run({dg});
    if (std::getenv("CMDBG")) {
        const int8_t* gb = (const int8_t*)bscr.ptr;
        // last chunk: e0 = K-16
        uint32_t e0 = K - 16, blk = e0 >> 8, ch128 = (e0 >> 7) & 1, quad = (e0 >> 5) & 3, l0 = e0 & 31;
        int badb = 0;
        for (uint32_t n = 0; n < 32; ++n) {
            const uint8_t* blkp = &W[((size_t)n * nb + blk) * 210];
            const uint8_t* ql = blkp + ch128 * 64 + (quad & 1) * 32;
            const uint8_t* qh = blkp + 128 + ch128 * 32;
            for (uint32_t j = 0; j < 16; ++j) {
                uint32_t l = l0 + j;
                uint32_t nib = quad < 2 ? (ql[l] & 0xF) : (ql[l] >> 4);
                uint32_t hb = (qh[l] >> (quad * 2)) & 3;
                int wantb = (int)(nib | (hb << 4)) - 32;
                int gotb = gb[j * 32 + n];
                if (gotb != wantb) { if (badb < 4) printf("CMDBG bscr n=%u j=%u got %d want %d (e0=%u blk=%u quad=%u l0=%u)\n", n, j, gotb, wantb, e0, blk, quad, l0); ++badb; }
            }
        }
        printf("CMDBG bscr mismatches=%d/512\n", badb);
    }
    if (std::getenv("CMDBG")) {
        const int8_t* ga = (const int8_t*)ba.ptr;
        const float* gsx = bsx.as<float>();
        const int* gsum = bsum.as<int>();
        for (uint32_t g0 = 0; g0 < 2; ++g0) {
            float mx = 0; for (uint32_t k = g0*32; k < g0*32+32; ++k) mx = std::max(mx, std::fabs(X[k]));
            float inv = mx > 0 ? 127.0f/mx : 0.0f;
            int tot = 0; int img[8]; for (int k = 0; k < 8; ++k) { int q=(int)std::round(X[g0*32+k]*inv); img[k]=q; tot+=q; }
            printf("CMDBG g=%u gpuA[0..7]=", g0);
            for (int k = 0; k < 8; ++k) printf("%d ", (int)ga[g0*32+k]);
            printf(" host=");
            for (int k = 0; k < 8; ++k) printf("%d ", img[k]);
            printf(" gpuSX=%.6g hostS=%.6g gpuSUM=%d hostSUMpartial=%d\n", gsx[g0], mx/127.0f, gsum[g0], tot);
        }
    }
    const float* y = by.as<float>();
    double num = 0, den = 0, mx = 0;
    int bad = 0;
    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t n = 0; n < N; ++n) {
            double want = 0;
            for (uint32_t b = 0; b < nb; ++b)
                want += cpu_block_dot(&W[((size_t)n * nb + b) * 210], &X[(size_t)i * K + b * 256]);
            double got = y[(size_t)i * N + n];
            if (std::getenv("CMDBG") && i == 0 && n < 4)
                printf("CMDBG y[0][%u] got=%.6g want=%.6g\n", n, got, want);
            double dd = got - want;
            num += dd * dd; den += want * want;
            if (!std::isfinite(got)) ++bad;
            if (std::fabs(dd) > mx) mx = std::fabs(dd);
        }
    }
    double relrms = std::sqrt(num / den);
    printf("parity: M=%u N=%u K=%u relRMS=%.3e max|d|=%.3e nonfinite=%d\n", M, N, K, relrms, mx, bad);
    if (!std::getenv("CMABLATE") && (!(relrms < 2e-2) || bad)) { printf("FAIL q6_gemm\n"); return 1; }

    // timing: M=512, N=8192 tape-100
    const uint32_t M2 = 512, N2 = 8192, Mp2 = 512;
    std::vector<uint8_t> W2((size_t)N2 * nb * 210);
    fill_W(W2, N2, nb);
    std::vector<float> X2((size_t)M2 * K);
    for (auto& v : X2) v = (float)((int)(rng_byte() % 2001) - 1000) / 500.0f;
    vk::Buffer bw2 = ctx.alloc(W2.size());
    vk::Buffer bx2 = ctx.alloc(X2.size() * 4);
    vk::Buffer by2 = ctx.alloc((size_t)M2 * N2 * 4);
    vk::Buffer ba2 = ctx.alloc((size_t)Mp2 * K);
    vk::Buffer bsx2 = ctx.alloc((size_t)Mp2 * ng * 4);
    vk::Buffer bsum2 = ctx.alloc((size_t)Mp2 * ng * 4);
    const uint32_t gx2 = (N2 + 31) / 32, gy2 = (Mp2 + 63) / 64;
    vk::Buffer bscr2 = ctx.alloc((size_t)gx2 * gy2 * 2048);
    std::memcpy(bw2.ptr, W2.data(), W2.size());
    std::memcpy(bx2.ptr, X2.data(), X2.size() * 4);
    {   vk::Dispatch d; d.p = &pq;
        d.args.push_back(vk::Arg::B(bx2)); d.args.push_back(vk::Arg::B(ba2)); d.args.push_back(vk::Arg::B(bsx2));
        d.args.push_back(vk::Arg::B(bsum2));
        d.args.push_back(vk::Arg::V(K)); d.args.push_back(vk::Arg::V(K));  // q8_act {K, xstride=K}
        d.grid[0] = M2; d.tg[0] = 64; ctx.run({d}); }
    vk::Dispatch d2;
    d2.p = &pg;
    d2.args.push_back(vk::Arg::B(bw2)); d2.args.push_back(vk::Arg::B(ba2));
    d2.args.push_back(vk::Arg::B(bsx2)); d2.args.push_back(vk::Arg::B(by2)); d2.args.push_back(vk::Arg::B(bscr2));
    d2.args.push_back(vk::Arg::V(M2)); d2.args.push_back(vk::Arg::V(Mp2));
    d2.args.push_back(vk::Arg::V(N2)); d2.args.push_back(vk::Arg::V(K)); d2.args.push_back(vk::Arg::V(gx2)); d2.args.push_back(vk::Arg::V(N2));
    d2.grid[0] = gx2; d2.grid[1] = gy2; d2.tg[0] = 256;
    std::vector<vk::Dispatch> tape(100, d2);
    double sec = ctx.run_graph(tape) / 100.0;
    double gflop = 2.0 * M2 * (double)N2 * K / 1e9;
    printf("timing: %ux%ux%u %.3fms %.1f GFLOPS (%.0f tok/s-equiv dense-only)\n",
           M2, N2, K, sec * 1e3, gflop / sec, M2 / sec);
    printf("PASS q6_gemm\n");
    return 0;
}
