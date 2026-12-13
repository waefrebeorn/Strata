// leg178 probe: cm2_iq2xs (IQ2_XS W via decode callback) runner-orientation GEMM vs iq2xs_gemm incumbent (3039 GFLOPS).
#include "../src/vk_rt.h"
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cstdlib>
static uint16_t f2h(float v) { uint32_t b; std::memcpy(&b, &v, 4); uint32_t s = (b >> 31) & 1u; int e = (int)((b >> 23) & 0xff) - 112; uint32_t m = (b & 0x7fffffu) >> 13; if (e <= 0) return (uint16_t)(s << 15); if (e > 30) return (uint16_t)((s << 15) | (31u << 10)); return (uint16_t)((s << 15) | ((uint32_t)e << 10) | m); }
static float h2f(uint16_t h) { uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff; uint32_t b = s | ((e + 112) << 23) | (m << 13); if (e == 31) b = s | (0xff << 23) | (m << 13); if (e == 0) b = s; float f; std::memcpy(&f, &b, 4); return f; }
static const uint32_t GLO[256] = {
    0x08080808u, 0x0808082bu, 0x08081919u, 0x08082b08u, 0x08082b2bu, 0x08190819u, 0x08191908u, 0x082b0808u,
    0x082b082bu, 0x082b2b08u, 0x082b2b2bu, 0x19080819u, 0x19081908u, 0x19190808u, 0x19192b08u, 0x192b0819u,
    0x192b1908u, 0x2b080808u, 0x2b08082bu, 0x2b082b2bu, 0x2b2b082bu, 0x08080819u, 0x08081908u, 0x08190808u,
    0x08191919u, 0x19080808u, 0x2b081908u, 0x2b192b08u, 0x08080808u, 0x0808082bu, 0x082b082bu, 0x2b08082bu,
    0x08080819u, 0x08081908u, 0x08190808u, 0x082b0819u, 0x082b1908u, 0x19080808u, 0x1908082bu, 0x19082b08u,
    0x192b0808u, 0x2b080819u, 0x2b081908u, 0x2b190808u, 0x2b2b1908u, 0x08080808u, 0x0808082bu, 0x08082b08u,
    0x082b0808u, 0x1908192bu, 0x192b2b19u, 0x2b080808u, 0x2b190819u, 0x08082b19u, 0x08190808u, 0x19080808u,
    0x2b081908u, 0x2b2b1908u, 0x08080808u, 0x08081919u, 0x08082b08u, 0x08191908u, 0x082b2b08u, 0x19080819u,
    0x19081908u, 0x19190808u, 0x1919082bu, 0x2b082b08u, 0x08081908u, 0x19080808u, 0x0808082bu, 0x08191908u,
    0x08080819u, 0x08081908u, 0x08190808u, 0x082b0819u, 0x19080808u, 0x192b0808u, 0x2b081908u, 0x2b190808u,
    0x2b191919u, 0x08080808u, 0x08082b08u, 0x082b0808u, 0x19190808u, 0x19192b2bu, 0x2b080808u, 0x082b1908u,
    0x19081919u, 0x08080808u, 0x08082b08u, 0x082b0808u, 0x082b1919u, 0x19082b19u, 0x2b080808u, 0x08192b08u,
    0x192b082bu, 0x08080808u, 0x0819192bu, 0x08080819u, 0x08081908u, 0x08190808u, 0x19080808u, 0x2b080819u,
    0x08080808u, 0x08081919u, 0x2b2b0808u, 0x19190819u, 0x08080808u, 0x0808082bu, 0x08082b2bu, 0x19081908u,
    0x192b0819u, 0x2b080808u, 0x2b08082bu, 0x082b2b19u, 0x19082b08u, 0x08080808u, 0x0808082bu, 0x08080819u,
    0x08081908u, 0x08190808u, 0x19080808u, 0x1919192bu, 0x08080808u, 0x19080819u, 0x192b1908u, 0x2b190808u,
    0x08082b08u, 0x082b0808u, 0x2b191908u, 0x19081908u, 0x08080819u, 0x08081908u, 0x08190808u, 0x08192b08u,
    0x082b0819u, 0x082b1908u, 0x19080808u, 0x19082b08u, 0x1919192bu, 0x192b0808u, 0x2b080819u, 0x2b081908u,
    0x2b190808u, 0x08080808u, 0x082b0808u, 0x192b0819u, 0x2b080808u, 0x2b081919u, 0x08080819u, 0x08190808u,
    0x19082b08u, 0x1919192bu, 0x192b2b08u, 0x08080808u, 0x08082b08u, 0x082b0808u, 0x2b080808u, 0x2b192b19u,
    0x0819082bu, 0x082b1908u, 0x08080808u, 0x08080819u, 0x08081908u, 0x08190808u, 0x19080808u, 0x19081919u,
    0x08080808u, 0x19192b08u, 0x192b0819u, 0x2b08082bu, 0x19081919u, 0x2b190808u, 0x08080808u, 0x08082b08u,
    0x08190819u, 0x08192b19u, 0x082b0808u, 0x2b080808u, 0x2b082b08u, 0x08081908u, 0x1908082bu, 0x2b2b1908u,
    0x2b190819u, 0x2b190808u, 0x2b19082bu, 0x08082b2bu, 0x08080819u, 0x19191908u, 0x08080808u, 0x08190819u,
    0x08192b19u, 0x192b1908u, 0x19080808u, 0x08082b08u, 0x08081908u, 0x08190808u, 0x19080808u, 0x192b2b08u,
    0x08080808u, 0x19191919u, 0x08192b08u, 0x192b0808u, 0x08080808u, 0x08081919u, 0x08190808u, 0x0819082bu,
    0x2b081908u, 0x1908082bu, 0x08080808u, 0x0808082bu, 0x08082b2bu, 0x19080819u, 0x2b08082bu, 0x08081908u,
    0x08192b08u, 0x19080808u, 0x08190819u, 0x08080819u, 0x08081908u, 0x08190808u, 0x08191919u, 0x19080808u,
    0x192b0808u, 0x08080808u, 0x1908192bu, 0x2b191908u, 0x08082b19u, 0x19080808u, 0x192b0808u, 0x0808082bu,
    0x08081908u, 0x08190819u, 0x08081908u, 0x08190808u, 0x082b1908u, 0x19080808u, 0x2b2b0819u, 0x0819192bu,
    0x2b080808u, 0x19081919u, 0x08080808u, 0x082b082bu, 0x19081908u, 0x19190819u, 0x2b080819u, 0x082b0808u,
    0x0808082bu, 0x19190808u, 0x2b081919u, 0x08082b19u, 0x08080808u, 0x08192b08u, 0x19190808u, 0x08081908u
};
static const uint32_t GHI[256] = {
    0x08080808u, 0x08080808u, 0x08080808u, 0x08080808u, 0x08080808u, 0x08080808u, 0x08080808u, 0x08080808u,
    0x08080808u, 0x08080808u, 0x08080808u, 0x08080808u, 0x08080808u, 0x08080808u, 0x08080808u, 0x08080808u,
    0x08080808u, 0x08080808u, 0x08080808u, 0x08080808u, 0x08080808u, 0x08080819u, 0x08080819u, 0x08080819u,
    0x08080819u, 0x08080819u, 0x08080819u, 0x08080819u, 0x0808082bu, 0x0808082bu, 0x0808082bu, 0x0808082bu,
    0x08081908u, 0x08081908u, 0x08081908u, 0x08081908u, 0x08081908u, 0x08081908u, 0x08081908u, 0x08081908u,
    0x08081908u, 0x08081908u, 0x08081908u, 0x08081908u, 0x08081908u, 0x08081919u, 0x08081919u, 0x08081919u,
    0x08081919u, 0x08081919u, 0x08081919u, 0x08081919u, 0x08081919u, 0x0808192bu, 0x0808192bu, 0x0808192bu,
    0x0808192bu, 0x0808192bu, 0x08082b08u, 0x08082b08u, 0x08082b08u, 0x08082b08u, 0x08082b08u, 0x08082b08u,
    0x08082b08u, 0x08082b08u, 0x08082b08u, 0x08082b08u, 0x08082b19u, 0x08082b19u, 0x08082b2bu, 0x08082b2bu,
    0x08190808u, 0x08190808u, 0x08190808u, 0x08190808u, 0x08190808u, 0x08190808u, 0x08190808u, 0x08190808u,
    0x08190808u, 0x08190819u, 0x08190819u, 0x08190819u, 0x08190819u, 0x08190819u, 0x08190819u, 0x0819082bu,
    0x0819082bu, 0x08191908u, 0x08191908u, 0x08191908u, 0x08191908u, 0x08191908u, 0x08191908u, 0x08191919u,
    0x08191919u, 0x0819192bu, 0x0819192bu, 0x08192b08u, 0x08192b08u, 0x08192b08u, 0x08192b08u, 0x08192b08u,
    0x08192b19u, 0x08192b19u, 0x08192b19u, 0x08192b2bu, 0x082b0808u, 0x082b0808u, 0x082b0808u, 0x082b0808u,
    0x082b0808u, 0x082b0808u, 0x082b0808u, 0x082b0819u, 0x082b0819u, 0x082b082bu, 0x082b082bu, 0x082b1908u,
    0x082b1908u, 0x082b1908u, 0x082b1908u, 0x082b1908u, 0x082b1919u, 0x082b1919u, 0x082b1919u, 0x082b192bu,
    0x082b2b08u, 0x082b2b08u, 0x082b2b08u, 0x082b2b2bu, 0x19080808u, 0x19080808u, 0x19080808u, 0x19080808u,
    0x19080808u, 0x19080808u, 0x19080808u, 0x19080808u, 0x19080808u, 0x19080808u, 0x19080808u, 0x19080808u,
    0x19080808u, 0x19080819u, 0x19080819u, 0x19080819u, 0x19080819u, 0x19080819u, 0x1908082bu, 0x1908082bu,
    0x1908082bu, 0x1908082bu, 0x1908082bu, 0x19081908u, 0x19081908u, 0x19081908u, 0x19081908u, 0x19081908u,
    0x19081919u, 0x19081919u, 0x1908192bu, 0x19082b08u, 0x19082b08u, 0x19082b08u, 0x19082b08u, 0x19082b08u,
    0x19082b19u, 0x19082b19u, 0x19082b19u, 0x19082b19u, 0x19082b2bu, 0x19082b2bu, 0x19190808u, 0x19190808u,
    0x19190808u, 0x19190808u, 0x19190808u, 0x19190808u, 0x19190808u, 0x19190819u, 0x19190819u, 0x19190819u,
    0x1919082bu, 0x19191908u, 0x19191908u, 0x19191919u, 0x1919192bu, 0x1919192bu, 0x19192b08u, 0x19192b08u,
    0x19192b08u, 0x19192b08u, 0x19192b19u, 0x19192b2bu, 0x192b0808u, 0x192b0808u, 0x192b0808u, 0x192b0808u,
    0x192b0819u, 0x192b0819u, 0x192b082bu, 0x192b082bu, 0x192b1908u, 0x192b1908u, 0x192b1919u, 0x192b1919u,
    0x192b1919u, 0x192b2b08u, 0x2b080808u, 0x2b080808u, 0x2b080808u, 0x2b080808u, 0x2b080808u, 0x2b080819u,
    0x2b080819u, 0x2b080819u, 0x2b08082bu, 0x2b081908u, 0x2b081908u, 0x2b081908u, 0x2b081908u, 0x2b081908u,
    0x2b081908u, 0x2b081919u, 0x2b081919u, 0x2b081919u, 0x2b08192bu, 0x2b08192bu, 0x2b08192bu, 0x2b082b08u,
    0x2b082b19u, 0x2b082b2bu, 0x2b190808u, 0x2b190808u, 0x2b190808u, 0x2b190808u, 0x2b190808u, 0x2b190819u,
    0x2b190819u, 0x2b19082bu, 0x2b191908u, 0x2b191908u, 0x2b191908u, 0x2b191919u, 0x2b192b08u, 0x2b192b19u,
    0x2b2b0808u, 0x2b2b0808u, 0x2b2b0808u, 0x2b2b0819u, 0x2b2b082bu, 0x2b2b1908u, 0x2b2b2b08u, 0x2b2b2b19u
};
static uint32_t rng_s = 0x9e3779b9u;
static uint32_t rng_u() { rng_s ^= rng_s << 13; rng_s ^= rng_s >> 17; rng_s ^= rng_s << 5; return rng_s; }
static float rng_f() { return (rng_u() / 4294967296.0f) - 0.5f; }
static int fails = 0;
struct Blk { uint16_t d; uint8_t qs[64]; };  // leg188: IQ2_XXS 66B
static float deq(const Blk& b, uint idx) {  // leg188: mirror ggml dequantFuncIQ2_XXS
    uint ib32 = (idx & 0xE0) >> 5, ib8 = (idx & 0x18) >> 3, iqs = 8 * ib32 + ib8;
    uint qs = b.qs[iqs];
    uint signscale = (uint)b.qs[8*ib32+4] | ((uint)b.qs[8*ib32+5] << 8) | ((uint)b.qs[8*ib32+6] << 16) | ((uint)b.qs[8*ib32+7] << 24);
    float dscale = h2f(b.d) * 0.25f * (0.5f + (float)(signscale >> 28));
    uint sign = (signscale >> (7 * ib8)) & 0x7F;  // bitfieldExtract(signscale, 7*ib8, 7)
    sign |= (uint)__builtin_popcount(sign) << 7;
    uint g2 = ((idx & 4) ? GHI : GLO)[qs];
    g2 >>= (idx & 2) * 8;
    uint gv = (g2 >> ((idx & 1) * 8)) & 0xFF;
    return dscale * (float)(int8_t)(uint8_t)gv * ((sign & (1u << (idx & 7))) ? -1.0f : 1.0f);
}
static void shape_b(vk::Context& ctx, int lg, int la) {
    const uint32_t N = 512, K = 2048, MP = 64, TM = 32, TN = std::getenv("CM2IQ_TN") ? (uint32_t)atoi(std::getenv("CM2IQ_TN")) : 64, TKv = std::getenv("CM2IQ_TK") ? (uint32_t)atoi(std::getenv("CM2IQ_TK")) : 256;  // leg192 env sweep  // leg183: 2 slices x 32rows
    const uint32_t BPE = N * (K / 256);  // blocks per expert = 4096
    vk::Constants cst;
    cst.u(0, MP).u(1, N).u(2, K).u(3, TM).u(4, TN).u(5, TKv).u(7, N).u(9, MP);  // leg187: MX=MP (xstart=ystart in probe)
    if (const char* e = std::getenv("CM2IQ_POS")) cst.u(8, (uint32_t)std::atoi(e));  // leg183 pos-semantics probe
    vk::Pipeline pg = ctx.pipeline(lg, "cm2_iq2xxs_b", cst);
    vk::Pipeline pa = ctx.pipeline(la, "act_f16t");
    std::vector<float> xf((size_t)MP * K), xfr((size_t)MP * K);
    for (size_t i = 0; i < xf.size(); ++i) { xf[i] = rng_f(); xfr[i] = h2f(f2h(xf[i])); }
    for (uint32_t m = 16; m < 32; ++m) for (uint32_t k = 0; k < K; ++k) { xf[(size_t)m * K + k] = 0; xfr[(size_t)m * K + k] = 0; }
    for (uint32_t m = 48; m < 64; ++m) for (uint32_t k = 0; k < K; ++k) { xf[(size_t)m * K + k] = 0; xfr[(size_t)m * K + k] = 0; }
    std::vector<Blk> wb((size_t)2 * BPE);
    for (auto& b : wb) {
        b.d = f2h(0.02f + 0.02f * (rng_u() % 1000) / 1000.0f);
        for (auto& q : b.qs) q = (uint8_t)(rng_u() & 0xFF);
    }
    uint32_t gt[8] = {0, 0, 0, 0, BPE, 32, 32, 0};  // leg187: uvec4 {eblk, ystart, xstart, 0} x2
    uint32_t nm[2] = {64, 2};  // leg187: {np32, nslices32} guard
    vk::Buffer bx = ctx.alloc(xf.size() * 4), bx16 = ctx.alloc(xf.size() * 2), bw = ctx.alloc(wb.size() * sizeof(Blk)), bd = ctx.alloc((size_t)MP * N * 4), bg = ctx.alloc(32), bn = ctx.alloc(8);
    std::memcpy(bx.ptr, xf.data(), xf.size() * 4);
    std::memcpy(bw.ptr, wb.data(), wb.size() * sizeof(Blk));
    std::memcpy(bg.ptr, gt, 32);
    std::memcpy(bn.ptr, nm, 8);
    vk::Dispatch da; da.p = &pa;
    da.args = {vk::Arg::B(bx), vk::Arg::B(bx16), vk::Arg::V(MP), vk::Arg::V(K), vk::Arg::V(K)};
    da.grid[0] = (MP * K + 255) / 256; da.tg[0] = 256;
    vk::Dispatch d; d.p = &pg;
    d.args = {vk::Arg::B(bw), vk::Arg::B(bx16), vk::Arg::B(bd), vk::Arg::B(bg), vk::Arg::B(bn), vk::Arg::V(0u), vk::Arg::V(0u)};  // leg199 PC bases=0
    d.grid[0] = N / TN; d.grid[1] = 2; d.tg[0] = 256;
    ctx.run({da, d});
    {  // leg192: timing (tape x20, net of act)
        std::vector<vk::Dispatch> tape;
        for (int i = 0; i < 20; ++i) { tape.push_back(da); tape.push_back(d); }
        double ms = ctx.run_graph(tape);
        std::fprintf(stderr, "leg192 TN=%u TK=%u grouped=%.3fms TFLOPS=%.2f\n", TN, TKv, ms / 20, 2.0 * 64 * N * K / (ms / 20) / 1e9);
    }
    double se = 0, sa = 0;
    const float* bd_f = bd.as<float>();
    for (uint32_t e = 0; e < 2; ++e) for (uint32_t mm = 0; mm < 16; ++mm) {
        uint32_t m = e * 32 + mm;
        for (uint32_t n = 0; n < N; ++n) {
            double s = 0;
            for (uint32_t k = 0; k < K; ++k) s += (double)xfr[(size_t)m * K + k] * deq(wb[(size_t)e * BPE + (size_t)n * (K / 256) + k / 256], k & 255);
            double got = bd_f[(size_t)m * N + n];
            se += (got - s) * (got - s); sa += s * s;
        }
    }
    double rel = std::sqrt(se / sa);
    if (rel > 2e-3) ++fails;
    std::fprintf(stderr, "cm2iqxxsb relRMS=%.3g POS=%s\\n", rel, std::getenv("CM2IQ_POS") ? std::getenv("CM2IQ_POS") : "0");
}
int main() {
    vk::Context ctx; ctx.kernel_dir = "shaders/q4";
    int lg = ctx.compile({"cm2_iq2xxs_b.comp"}), la = ctx.compile({"act_f16t.comp"});
    shape_b(ctx, lg, la);  // leg183
    std::printf("%s cm2_iq2b\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
