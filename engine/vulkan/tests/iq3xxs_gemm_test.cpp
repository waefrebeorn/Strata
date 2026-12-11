// q8_gemm_test.cpp - parity gate for q4/q8_gemm.comp + q4/q8_act.comp.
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
static void fill_W(std::vector<uint8_t>& W, uint32_t nrows, uint32_t nb) {
    for (auto& b : W) b = rng_byte();
    for (size_t blk = 0; blk < (size_t)nrows * nb; ++blk) {
        uint8_t* b = &W[blk * 98];
        uint16_t dv = (uint16_t)(0x3800u + (rng_byte() & 0x3F) * 16u);
        std::memcpy(b, &dv, 2);
    }
}

int main() {
    vk::Context ctx;
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"q8_act.comp", "iq3xxs_gemm.comp"});
    vk::Pipeline pq = ctx.pipeline(lib, "q8_act");
    vk::Pipeline pg = ctx.pipeline(lib, "iq3xxs_gemm");
    if (!ctx.has_cooperative_matrix()) { printf("SKIP: no cooperative matrix\n"); return 77; }

    const uint32_t K = std::getenv("CMK32") ? 256 : 2048, nb = K / 256, ng = K / 32;
    const uint32_t M = 37, N = 4100;
    const uint32_t Mp = 64;
    std::vector<uint8_t> W((size_t)N * nb * 98);
    fill_W(W, N, nb);
    std::vector<float> X((size_t)M * K);
    for (auto& v : X) v = (float)((int)(rng_byte() % 2001) - 1000) / 500.0f;

    vk::Buffer bw = ctx.alloc(W.size());
    vk::Buffer bx = ctx.alloc(X.size() * 4);
    vk::Buffer by = ctx.alloc((size_t)Mp * N * 4);
    vk::Buffer ba = ctx.alloc((size_t)Mp * K);
    vk::Buffer bsx = ctx.alloc((size_t)Mp * ng * 4);
    vk::Buffer bsum = ctx.alloc((size_t)Mp * ng * 4);
    const uint32_t gx = (N + 127) / 128, gy = (Mp + 15) / 16;
    vk::Buffer bscr = ctx.alloc((size_t)gx * gy * 4096);
    vk::Buffer bgt = ctx.alloc(4 * 16);
    { uint32_t* g = bgt.as<uint32_t>(); for (uint32_t i2 = 0; i2 < 4; ++i2) { g[i2*4+0]=0; g[i2*4+1]=i2*16; g[i2*4+2]=16; g[i2*4+3]=0; } }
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
    dg.args.push_back(vk::Arg::B(bsx)); dg.args.push_back(vk::Arg::B(by)); dg.args.push_back(vk::Arg::B(bscr)); dg.args.push_back(vk::Arg::B(bgt));
    dg.args.push_back(vk::Arg::V(N)); dg.args.push_back(vk::Arg::V(K));
    dg.grid[0] = gx; dg.grid[1] = 1; dg.grid[2] = gy; dg.tg[0] = 256;
    ctx.run({dg});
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
                want += cpu_block_dot(&W[((size_t)n * nb + b) * 98], &X[(size_t)i * K + b * 256]);
            double got = y[(size_t)i * N + n];
            if (std::getenv("CMDBG") && i == 0 && n < 4)
                std::printf("y[0][%u] got=%.6g want=%.6g\n", n, got, want);
            double dd = got - want;
            num += dd * dd; den += want * want;
            if (!std::isfinite(got)) ++bad;
            if (std::fabs(dd) > mx) mx = std::fabs(dd);
        }
    }
    double relrms = std::sqrt(num / den);
    printf("parity: M=%u N=%u K=%u relRMS=%.3e max|d|=%.3e nonfinite=%d\n", M, N, K, relrms, mx, bad);
    if (!std::getenv("CMABLATE") && (!(relrms < 2e-2) || bad)) { printf("FAIL iq3xxs_gemm\n"); return 1; }

    // timing: M=512, N=8192 tape-100
    const uint32_t M2 = 512, N2 = 8192, Mp2 = 512;
    std::vector<uint8_t> W2((size_t)N2 * nb * 98);
    fill_W(W2, N2, nb);
    std::vector<float> X2((size_t)M2 * K);
    for (auto& v : X2) v = (float)((int)(rng_byte() % 2001) - 1000) / 500.0f;
    vk::Buffer bw2 = ctx.alloc(W2.size());
    vk::Buffer bx2 = ctx.alloc(X2.size() * 4);
    vk::Buffer by2 = ctx.alloc((size_t)M2 * N2 * 4);
    vk::Buffer ba2 = ctx.alloc((size_t)Mp2 * K);
    vk::Buffer bsx2 = ctx.alloc((size_t)Mp2 * ng * 4);
    vk::Buffer bsum2 = ctx.alloc((size_t)Mp2 * ng * 4);
    const uint32_t gx2 = (N2 + 127) / 128, gy2 = (Mp2 + 15) / 16;
    vk::Buffer bscr2 = ctx.alloc((size_t)gx2 * gy2 * 4096);
    vk::Buffer bgt2 = ctx.alloc(64 * 16);
    { uint32_t* g = bgt2.as<uint32_t>(); for (uint32_t i2 = 0; i2 < 64; ++i2) { g[i2*4+0]=0; g[i2*4+1]=i2*16; g[i2*4+2]=16; g[i2*4+3]=0; } }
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
    d2.args.push_back(vk::Arg::B(bsx2)); d2.args.push_back(vk::Arg::B(by2)); d2.args.push_back(vk::Arg::B(bscr2)); d2.args.push_back(vk::Arg::B(bgt2));
    d2.args.push_back(vk::Arg::V(N2)); d2.args.push_back(vk::Arg::V(K));
    d2.grid[0] = gx2; d2.grid[1] = 1; d2.grid[2] = gy2; d2.tg[0] = 256;
    std::vector<vk::Dispatch> tape(100, d2);
    double sec = ctx.run_graph(tape) / 100.0;
    double gflop = 2.0 * M2 * (double)N2 * K / 1e9;
    printf("timing: %ux%ux%u %.3fms %.1f GFLOPS (%.0f tok/s-equiv dense-only)\n",
           M2, N2, K, sec * 1e3, gflop / sec, M2 / sec);
    printf("PASS iq3xxs_gemm\n");
    return 0;
}
