// moe_q_test.cpp - prove (or disprove) the per-layer work-queue scheduler on this GPU.
// See shaders/q4/moe_q_probe.comp for the mechanism and docs/research/STRATA-UPSTREAM-Q4MOE.md
// for why it is the next step: upstream Strata does one launch per MoE layer with a persistent
// grid + queue + per-expert counters; we do 366 dispatches per layer.
#include "../src/vk_rt.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    const uint32_t topk = 8, u1 = 16, u2 = 8, iters = 3;  // 3 SEPARATE dispatches: upstream resets for the next call, not for the next iteration
    const uint32_t n1 = topk * u1, n2 = topk * u2, total = n1 + n2;
    const uint32_t nblocks = (uint32_t)(argc > 1 ? atoi(argv[1]) : 80);
    const uint32_t flip = (uint32_t)(argc > 2 ? atoi(argv[2]) : 0);

    vk::Context ctx;
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"moe_q_probe.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "moe_q_probe");

    vk::Buffer ctr = ctx.alloc(4 * (2 + topk));
    vk::Buffer trc = ctx.alloc(4 * total);
    vk::Buffer inf = ctx.alloc(16);
    std::memset(ctr.as<uint32_t>(), 0, 4 * (2 + topk));
    std::memset(trc.as<uint32_t>(), 0, 4 * total);
    std::memset(inf.as<uint32_t>(), 0, 16);

    vk::Dispatch d;
    d.p = &p;   // iters is a push field; we dispatch iters=1 three times so the end-of-dispatch
                // counter reset is exercised exactly the way upstream uses it (once per layer)
    d.args = {vk::Arg::B(ctr), vk::Arg::B(trc), vk::Arg::B(inf),
              vk::Arg::V(n1), vk::Arg::V(n2), vk::Arg::V(u1),
              vk::Arg::V(u2), vk::Arg::V(topk), vk::Arg::V(1u), vk::Arg::V(nblocks), vk::Arg::V(flip)};
    d.grid[0] = nblocks;
    d.tg[0] = 256;

    const double ms = ctx.run({d, d, d}) * 1e3;
    const uint32_t* t = trc.as<uint32_t>();
    const uint32_t* i = inf.as<uint32_t>();
    const uint32_t* c = ctr.as<uint32_t>();

    uint32_t bad = 0, sum = 0;
    for (uint32_t u = 0; u < total; ++u) {
        if (t[u] != iters) { if (!bad) std::fprintf(stderr, "first bad unit %u: visited %u (want %u)\n", u, t[u], iters); ++bad; }
        sum += t[u];
    }
    std::fprintf(stderr, "blocks=%u total_units=%u iters=%u  %.3f ms  %.1f ns/unit-iter\n", nblocks, total, iters, ms, ms * 1e6 / (total * iters));
    std::fprintf(stderr, "units seen %u (want %u)  spin rounds %u  reset: queue=%u blocks=%u experts[0..%u]=%u..%u\n",
                 i[0], total * iters, i[1], c[0], c[1], topk - 1, c[2], c[2 + topk - 1]);
    const int ok = (bad == 0 && i[0] == total * iters && c[0] == 0 && c[1] == 0);
    std::fprintf(stderr, "%s\n", ok ? "PASS: queue + per-expert counters + reset work on this driver" : "FAIL");
    return ok ? 0 : 1;
}
