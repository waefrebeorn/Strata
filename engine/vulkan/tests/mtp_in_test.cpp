// mtp_in_test.cpp - is the MTP block input built the way the reference code says?
// cur[c][0..n) = e_norm, cur[c][n..2n) = h_norm[c]; nothing collapsed, nothing broadcast except e_norm.
#include "../src/vk_rt.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    const uint32_t n = 2048, hc = 4;
    vk::Context ctx;
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"mtp_input.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "mtp_input");

    vk::Buffer E = ctx.alloc(n * 4), H = ctx.alloc(hc * n * 4), C = ctx.alloc(hc * 2 * n * 4);
    float* e = E.as<float>(); float* h = H.as<float>(); float* c = C.as<float>();
    for (uint32_t i = 0; i < n; ++i) e[i] = std::sin(0.01f * i);
    for (uint32_t i = 0; i < hc * n; ++i) h[i] = std::cos(0.003f * i) * (1.0f + (i / n));

    vk::Dispatch d; d.p = &p;
    d.args = {vk::Arg::B(E), vk::Arg::B(H), vk::Arg::B(C), vk::Arg::V(n)};
    d.grid[0] = hc; d.tg[0] = 256;
    ctx.run({d});

    uint32_t bad = 0;
    for (uint32_t s = 0; s < hc; ++s)
        for (uint32_t i = 0; i < 2 * n; ++i) {
            const float want = i < n ? e[i] : h[s * n + (i - n)];
            if (c[s * 2 * n + i] != want) ++bad;
        }
    std::fprintf(stderr, "mtp_input: %zu floats, %u differ  %s\n", (size_t)hc * 2 * n, bad, bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
