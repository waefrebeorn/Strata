// leg194: silu_tpose (fused silu_mul+act_f16t2) parity vs two-kernel tape + timing.
#include "../src/vk_rt.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
static int fails = 0;
static float silu(float v) { return v / (1.0f + std::exp(-v)); }
static void shape(vk::Context& ctx, int lt, int ls, int la, uint32_t rows, uint32_t cols) {
    vk::Pipeline pt = ctx.pipeline(lt, "silu_tpose"), ps = ctx.pipeline(ls, "silu_mul"), pa = ctx.pipeline(la, "act_f16t2");
    std::vector<float> gf((size_t)rows * cols), uf((size_t)rows * cols);
    std::mt19937 rng(11); std::uniform_real_distribution<float> r(-3.f, 3.f);
    for (auto& v : gf) v = r(rng);
    for (auto& v : uf) v = r(rng);
    vk::Buffer bg = ctx.alloc(gf.size() * 4), bg2 = ctx.alloc(gf.size() * 4), bu = ctx.alloc(uf.size() * 4), bt = ctx.alloc((size_t)rows * cols * 2), bb = ctx.alloc((size_t)rows * cols * 2);
    std::memcpy(bg.ptr, gf.data(), gf.size() * 4);
    std::memcpy(bg2.ptr, gf.data(), gf.size() * 4);
    std::memcpy(bu.ptr, uf.data(), uf.size() * 4);
    vk::Dispatch dt; dt.p = &pt; dt.args = {vk::Arg::B(bg), vk::Arg::B(bu), vk::Arg::B(bt), vk::Arg::V(rows), vk::Arg::V(cols)};
    dt.grid[0] = (cols + 31) / 32; dt.grid[1] = (rows + 31) / 32; dt.tg[0] = 256;
    vk::Dispatch ds; ds.p = &ps; ds.args = {vk::Arg::B(bg2), vk::Arg::B(bu), vk::Arg::V(rows * cols)};
    ds.grid[0] = (rows * cols + 255) / 256; ds.tg[0] = 256;
    vk::Dispatch da; da.p = &pa; da.args = {vk::Arg::B(bg2), vk::Arg::B(bb), vk::Arg::V(rows), vk::Arg::V(cols), vk::Arg::V(cols)};
    da.grid[0] = (cols + 31) / 32; da.grid[1] = (rows + 31) / 32; da.tg[0] = 256;
    ctx.run({dt, ds, da});
    const uint16_t* a = bt.as<uint16_t>(), * b = bb.as<uint16_t>();
    uint32_t bad = 0; size_t first = 0;
    for (size_t i = 0; i < (size_t)rows * cols; ++i) if (a[i] != b[i]) { if (!bad) first = i; ++bad; }
    if (bad) { ++fails; std::fprintf(stderr, "MISMATCH rows=%u cols=%u first=%zu n=%u got=%04x want=%04x\n", rows, cols, first, bad, a[first], b[first]); }
    std::vector<vk::Dispatch> t1, t2;
    for (int i = 0; i < 20; ++i) { t1.push_back(dt); t2.push_back(ds); t2.push_back(da); }
    double ms1 = ctx.run_graph(t1) * 1000.0 / 20.0, ms2 = ctx.run_graph(t2) * 1000.0 / 20.0;
    std::fprintf(stderr, "silu_tpose rows=%u cols=%u fused %.3fms two-kernel %.3fms (%.2fx)\n", rows, cols, ms1, ms2, ms2 / ms1);
}
int main() {
    vk::Context ctx; ctx.kernel_dir = "shaders/q4";
    int lt = ctx.compile({"silu_tpose.comp"}), ls = ctx.compile({"silu_mul.comp"}), la = ctx.compile({"act_f16t2.comp"});
    shape(ctx, lt, ls, la, 12032, 512);
    shape(ctx, lt, ls, la, 4096, 2048);
    shape(ctx, lt, ls, la, 37, 129);
    std::printf("%s silu_tpose\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
