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
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u
};
static uint32_t rng_s = 0x9e3779b9u;
static uint32_t rng_u() { rng_s ^= rng_s << 13; rng_s ^= rng_s >> 17; rng_s ^= rng_s << 5; return rng_s; }
static float rng_f() { return (rng_u() / 4294967296.0f) - 0.5f; }
static int fails = 0;
struct Blk { uint16_t d; uint8_t qs[64]; uint8_t scales[32]; };  // leg191: IQ3_XXS 98B packed (u32 scales would pad to 100!)
static float deq(const Blk& b, uint idx) {  // leg191: mirror ggml dequantFuncIQ3_XXS
    uint iqs = (idx & 0xFC) >> 2;
    uint ib = idx >> 5;
    uint signs = (uint)b.scales[4*ib] | ((uint)b.scales[4*ib+1] << 8) | ((uint)b.scales[4*ib+2] << 16) | ((uint)b.scales[4*ib+3] << 24);
    float db = h2f(b.d) * 0.5f * (0.5f + (float)(signs >> 28));
    uint sign7 = (signs >> (7 * ((iqs / 2) % 4))) & 0x7F;
    uint sign = (sign7 | ((uint)__builtin_popcount(sign7) << 7)) >> (idx & 0x6);
    float sg = (idx & 1) ? (1.0f - 2.0f * (float)((sign >> 1) & 1)) : (1.0f - 2.0f * (float)(sign & 1));
    uint grid = GLO[b.qs[iqs]] >> (16 * ((idx & 2) >> 1));
    uint gv = (grid >> ((idx & 1) * 8)) & 0xFF;
    return db * (float)(int8_t)(uint8_t)gv * sg;
}
static void shape_b(vk::Context& ctx, int lg, int la) {
    const uint32_t N = 512, K = 2048, MP = 64, TM = 32, TN = std::getenv("CM2IQ_TN") ? (uint32_t)atoi(std::getenv("CM2IQ_TN")) : 64, TKv = std::getenv("CM2IQ_TK") ? (uint32_t)atoi(std::getenv("CM2IQ_TK")) : 256;  // leg192 env sweep  // leg183: 2 slices x 32rows
    const uint32_t BPE = N * (K / 256);  // blocks per expert = 4096
    vk::Constants cst;
    cst.u(0, MP).u(1, N).u(2, K).u(3, TM).u(4, TN).u(5, TKv).u(7, N).u(9, MP);  // leg187: MX=MP (xstart=ystart in probe)
    if (const char* e = std::getenv("CM2IQ_POS")) cst.u(8, (uint32_t)std::atoi(e));  // leg183 pos-semantics probe
    vk::Pipeline pg = ctx.pipeline(lg, "cm2_iq3xxs_b", cst);
    vk::Pipeline pa = ctx.pipeline(la, "act_f16t");
    std::vector<float> xf((size_t)MP * K), xfr((size_t)MP * K);
    for (size_t i = 0; i < xf.size(); ++i) { xf[i] = rng_f(); xfr[i] = h2f(f2h(xf[i])); }
    for (uint32_t m = 16; m < 32; ++m) for (uint32_t k = 0; k < K; ++k) { xf[(size_t)m * K + k] = 0; xfr[(size_t)m * K + k] = 0; }
    for (uint32_t m = 48; m < 64; ++m) for (uint32_t k = 0; k < K; ++k) { xf[(size_t)m * K + k] = 0; xfr[(size_t)m * K + k] = 0; }
    std::vector<Blk> wb((size_t)2 * BPE);
    for (auto& b : wb) {
        b.d = f2h(0.02f + 0.02f * (rng_u() % 1000) / 1000.0f);
        for (auto& q : b.qs) q = (uint8_t)(rng_u() & 0xFF);
        for (auto& sc : b.scales) sc = (uint8_t)(rng_u() & 0xFF);  // leg191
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
    std::fprintf(stderr, "cm3iqsb relRMS=%.3g POS=%s\\n", rel, std::getenv("CM2IQ_POS") ? std::getenv("CM2IQ_POS") : "0");
}
int main() {
    vk::Context ctx; ctx.kernel_dir = "shaders/q4";
    int lg = ctx.compile({"cm2_iq3xxs_b.comp"}), la = ctx.compile({"act_f16t.comp"});
    shape_b(ctx, lg, la);  // leg183
    std::printf("%s cm2_iq2b\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
