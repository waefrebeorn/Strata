// barrier_drain_test.cpp - what does the runtime's per-dispatch barrier actually cost?
// The tape says kernels are 72% of decode wall and 28% is drain/barrier/dispatch. This measures that
// share directly with REAL kernels: N independent GEMVs (distinct outputs, shared input - so no
// barrier between them is required for correctness) in one command buffer, barrier on vs off.
#include "../src/vk_rt.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    const uint32_t rows = 2048, n_in = 2048;      // 1.4 MB of Q4_K per dispatch, decode-shaped
    const uint32_t wbytes = rows * (n_in / 256u) * 144u;

    vk::Context ctx;
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"q4k_mv.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "q4k_mv");

    vk::Buffer W = ctx.alloc(wbytes), X = ctx.alloc(n_in * 4), Y = ctx.alloc((size_t)rows * 4 * 64);
    std::memset(W.ptr, 1, wbytes);
    std::memset(X.ptr, 0, n_in * 4);

    std::fprintf(stderr, "\n %4s %10s %12s %12s %8s\n", "N", "barrier", "total_ms", "us/disp", "GB/s");
    for (int N : {8, 16, 32}) {
        for (int bar = 1; bar >= 0; --bar) {
            std::vector<vk::Dispatch> v;
            for (int i = 0; i < N; ++i) {
                vk::Dispatch d; d.p = &p;
                d.args = {vk::Arg::B(W), vk::Arg::B(X), vk::Arg::B(Y, (size_t)i * rows * 4),
                          vk::Arg::V(n_in), vk::Arg::V(rows)};
                d.grid[0] = (rows + 15) / 16; d.tg[0] = 256;
                d.barrier = bar != 0;
                v.push_back(d);
            }
            ctx.run({v[0]});                          // warm
            const double ms = ctx.run(v) * 1e3;
            const double gb = (double)wbytes * N / 1e9;
            std::fprintf(stderr, " %4d %10s %12.3f %12.1f %8.1f\n", N, bar ? "on" : "off", ms,
                         ms * 1000.0 / N, gb / (ms * 1e-3));
        }
    }
    return 0;
}
