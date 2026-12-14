// persist_bar_test.cpp - leg209 spike: grid-wide software barrier cost for a
// persistent Vulkan kernel at grid sizes that must be co-resident.
//
// Runs n_wg workgroups over `iters` barrier rounds, then reports the per-barrier
// cost and whether every workgroup completed (cnt[3] == n_wg) without tripping
// the spin budget (cnt[2] == 0). A co-residency failure shows up as cnt[2] != 0
// or a completion count below n_wg, never as a silent hang.
#include "../src/vk_rt.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    vk::Context ctx;
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"persist_bar_test.comp", "persist_bar128.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "persist_bar_test");
    vk::Pipeline p128 = ctx.pipeline(lib, "persist_bar128");

    vk::Buffer cnt = ctx.alloc(64);
    auto* c = cnt.as<uint32_t>();

    // Measured on this GPU (RTX 5050 Laptop, 20 SMs): the grid stays co-resident
    // up to 80 workgroups at 256 threads and stops being co-resident at 160, so
    // 80 WGs is the megakernel's hard ceiling - every stage has to grid-stride.
    const uint32_t kCoResident = 80u;
    int failures = 0;
    for (uint32_t nwg : {8u, 16u, 20u, 40u, 80u, 160u, 320u, 640u}) {
        const uint32_t iters = 20000;
        std::memset(c, 0, 64);
        vk::Dispatch d;
        d.p = &p;
        d.args = {vk::Arg::B(cnt), vk::Arg::V(nwg), vk::Arg::V(iters), vk::Arg::V(2000000u)};
        d.grid[0] = nwg;
        d.tg[0] = 256;
        const double ms = ctx.run({d}) * 1e3;
        const uint32_t done = c[3], timeout = c[2];
        if (done != nwg || timeout) {
            if (nwg > kCoResident) {  // expected: the grid no longer fits, the spin budget trips instead of hanging
                std::fprintf(stderr, "n_wg=%3u  not co-resident (done=%u/%u timeout=%u) - as expected above %u\n",
                             nwg, done, nwg, timeout, kCoResident);
                continue;
            }
            std::fprintf(stderr, "n_wg=%3u  FAILED done=%u/%u timeout=%u (not co-resident)\n", nwg, done, nwg, timeout);
            ++failures;
            continue;
        }
        std::fprintf(stderr, "n_wg=%3u  %u barriers in %.3fms  %.3f us/barrier\n",
                     nwg, iters, ms, (ms * 1e3) / (double)iters);
        // Empty-grid baseline so the launch cost is separable from the barrier.
        std::memset(c, 0, 64);
        vk::Dispatch d0 = d;
        d0.args[2] = vk::Arg::V(0u);
        const double ms0 = ctx.run({d0}) * 1e3;
        std::fprintf(stderr, "        launch baseline %.3fms\n", ms0);
    }
    // Same litmus at 128 threads per workgroup (the megakernel width): the
    // resident-workgroup count scales with the footprint of a workgroup, so the
    // ceiling mk_gdn may use has to be measured at its own width.
    std::fprintf(stderr, "-- 128 threads/workgroup --\n");
    for (uint32_t nwg : {80u, 160u, 240u, 320u, 480u}) {
        const uint32_t iters = 20000;
        std::memset(c, 0, 64);
        vk::Dispatch d;
        d.p = &p128;
        d.args = {vk::Arg::B(cnt), vk::Arg::V(nwg), vk::Arg::V(iters), vk::Arg::V(2000000u)};
        d.grid[0] = nwg;
        d.tg[0] = 128;
        const double ms = ctx.run({d}) * 1e3;
        const uint32_t done = c[3], timeout = c[2];
        if (done != nwg || timeout) {
            std::fprintf(stderr, "n_wg=%3u  not co-resident (done=%u/%u timeout=%u)\n", nwg, done, nwg, timeout);
            continue;
        }
        std::fprintf(stderr, "n_wg=%3u  %u barriers in %.3fms  %.3f us/barrier\n", nwg, iters, ms, (ms * 1e3) / (double)iters);
    }
    if (failures) { std::fprintf(stderr, "FAIL persist_bar_test (%d sizes)\n", failures); return 1; }
    std::fprintf(stderr, "PASS persist_bar_test\n");
    return 0;
}
