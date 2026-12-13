// leg184: act_f16t (v1) vs act_f16t2 (v2 shared transpose) parity + timing.
#include "../src/vk_rt.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
static int fails = 0;
static void shape(vk::Context& ctx, int l1, int l2, uint32_t M, uint32_t K, uint32_t XS) {
    vk::Pipeline p1 = ctx.pipeline(l1, "act_f16t"), p2 = ctx.pipeline(l2, "act_f16t2");
    std::vector<float> xf((size_t)M * XS);
    std::mt19937 rng(7); std::uniform_real_distribution<float> uf(-3.f, 3.f);
    for (auto& v : xf) v = uf(rng);
    vk::Buffer bx = ctx.alloc(xf.size() * 4), b1 = ctx.alloc((size_t)M * K * 2), b2 = ctx.alloc((size_t)M * K * 2);
    std::memcpy(bx.ptr, xf.data(), xf.size() * 4);
    vk::Dispatch d1; d1.p = &p1; d1.args = {vk::Arg::B(bx), vk::Arg::B(b1), vk::Arg::V(M), vk::Arg::V(K), vk::Arg::V(XS)};
    d1.grid[0] = (M * K + 255) / 256; d1.tg[0] = 256;
    vk::Dispatch d2; d2.p = &p2; d2.args = {vk::Arg::B(bx), vk::Arg::B(b2), vk::Arg::V(M), vk::Arg::V(K), vk::Arg::V(XS)};
    d2.grid[0] = (K + 31) / 32; d2.grid[1] = (M + 31) / 32; d2.tg[0] = 256;
    ctx.run({d1, d2});
    double worst = 0; uint32_t badat = 0;
    const uint16_t* a = b1.as<uint16_t>(), * b = b2.as<uint16_t>();
    for (size_t i = 0; i < (size_t)M * K; ++i) if (a[i] != b[i]) { if (!badat) badat = (uint32_t)i; ++worst; }
    if (worst) { ++fails; std::fprintf(stderr, "MISMATCH M=%u K=%u XS=%u first=%u n=%g\n", M, K, XS, badat, worst); }
    std::vector<vk::Dispatch> t1, t2;
    for (int i = 0; i < 20; ++i) { t1.push_back(d1); t2.push_back(d2); }
    double ms1 = ctx.run_graph(t1) * 1000.0 / 20.0, ms2 = ctx.run_graph(t2) * 1000.0 / 20.0;
    std::fprintf(stderr, "act M=%u K=%u XS=%u v1 %.3fms v2 %.3fms (%.2fx)\n", M, K, XS, ms1, ms2, ms1 / ms2);
}
int main() {
    vk::Context ctx; ctx.kernel_dir = "shaders/q4";
    int l1 = ctx.compile({"act_f16t.comp"}), l2 = ctx.compile({"act_f16t2.comp"});
    shape(ctx, l1, l2, 512, 2048, 2048);
    shape(ctx, l1, l2, 512, 8192, 8192);
    shape(ctx, l1, l2, 512, 256, 256);
    shape(ctx, l1, l2, 510, 2046, 3000);
    shape(ctx, l1, l2, 37, 129, 256);
    std::printf("%s act_f16t2\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
