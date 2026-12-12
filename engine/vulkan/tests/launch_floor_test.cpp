// leg150 probe: back-to-back tiny-dispatch floor in one recorded tape.
// 1690 dispatches/token in decode; if floor is ~1us each that's ~1.7ms/tok
// of pure launch gap. Kernel: q8_act32 on 2048 elems (grid 1 WG xtra small).
#include "../src/vk_rt.h"
#include <cstdio>
#include <vector>
int main() {
    vk::Context ctx; ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"q8_act32.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "q8_act32");
    vk::Buffer bx = ctx.alloc(2048 * 4);
    vk::Buffer bxq = ctx.alloc(2048);
    vk::Buffer bxs = ctx.alloc(64 * 4);
    for (int i = 0; i < 2048; ++i) bx.as<float>()[i] = 0.01f * i;
    vk::Dispatch d;
    d.p = &p;
    d.args.push_back(vk::Arg::B(bx));
    d.args.push_back(vk::Arg::B(bxq));
    d.args.push_back(vk::Arg::B(bxs));
    d.args.push_back(vk::Arg::V(2048u));
    d.grid[0] = 1; d.tg[0] = 256;
    // single dispatch timing (sync)
    double one = ctx.run({d});
    std::printf("single sync dispatch: %.1f us\n", one * 1e6);
    // tape of 2000 back-to-back
    const int N = 2000;
    std::vector<vk::Dispatch> tape(N, d);
    std::vector<vk::Dispatch> warm(10, d);
    ctx.run_graph(warm);
    double ms = ctx.run_graph(tape);
    std::printf("tape %d dispatches: %.3f ms -> %.2f us/dispatch (exec+gap)\n", N, ms * 1e3, ms * 1e6 / N);
    // tape of 200 with the same kernel but grid 8 (2048*8 elems work via 8 launches worth of groups? no - same work per dispatch)
    std::printf("PASS launch_floor\n");
    return 0;
}
