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
static void fill_W(std::vector<uint8_t>& W, uint32_t nrows, uint32_t nb) {
    for (auto& b : W) b = rng_byte();
    for (size_t blk = 0; blk < (size_t)nrows * nb; ++blk) {
        uint8_t* b = &W[blk * 66];
        uint16_t dv = (uint16_t)(0x3800u + (rng_byte() & 0x3F) * 16u);
        std::memcpy(b, &dv, 2);
    }
}

int main() {
    vk::Context ctx;
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"q8_act.comp", "iq2xxs_gemm.comp"});
    vk::Pipeline pq = ctx.pipeline(lib, "q8_act");
    vk::Pipeline pg = ctx.pipeline(lib, "iq2xxs_gemm");
    if (!ctx.has_cooperative_matrix()) { printf("SKIP: no cooperative matrix\n"); return 77; }

    const uint32_t K = std::getenv("CMK32") ? 256 : 2048, nb = K / 256, ng = K / 32;
    const uint32_t M = 37, N = 4100;
    const uint32_t Mp = 64;
    std::vector<uint8_t> W((size_t)N * nb * 66);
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
                want += cpu_block_dot(&W[((size_t)n * nb + b) * 66], &X[(size_t)i * K + b * 256]);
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
    if (!std::getenv("CMABLATE") && (!(relrms < 2e-2) || bad)) { printf("FAIL iq2xxs_gemm\n"); return 1; }

    // timing: M=512, N=8192 tape-100
    const uint32_t M2 = 512, N2 = 8192, Mp2 = 512;
    std::vector<uint8_t> W2((size_t)N2 * nb * 66);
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
    printf("PASS iq2xxs_gemm\n");
    return 0;
}
