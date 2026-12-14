// launch_lat_test.cpp - what does ONE extra dispatch cost on this driver?
//
// Everything the decode investigation now rests on is a single number: the ~6 us
// per-boundary cost that makes 1,638 dispatches cost 9.96 ms/token of overhead
// (docs/research/DECODE-DISPATCH-BOUND.md). That number was DERIVED (wall minus taped
// kernel time, divided by dispatch count). This measures it directly.
//
// Method: dispatch a near-empty kernel N times inside one command buffer (one tape,
// one submit, so submission cost is constant and drops out of the slope) and fit
// time = a + b*N. b is the per-dispatch cost, a the fixed cost.
//
// b ~= 6 us -> the per-boundary model holds and per-layer fusion is justified.
// b ~= 1.5 us -> that model is wrong and 1,638 launches cannot explain 9.96 ms.
#include "../src/vk_rt.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    vk::Context ctx;
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"persist_bar_test.comp"});
    vk::Pipeline p = ctx.pipeline(lib, "persist_bar_test");

    vk::Buffer cnt = ctx.alloc(64);
    auto* c = cnt.as<uint32_t>();

    // iters=1, 1 workgroup of 32 threads: one barrier round, so the measured time is
    // ~all launch/teardown rather than arithmetic.
    auto one = [&]() {
        vk::Dispatch d;
        d.p = &p;
        d.args = {vk::Arg::B(cnt), vk::Arg::V(1u), vk::Arg::V(1u), vk::Arg::V(2000000u)};
        d.grid[0] = 1;
        d.tg[0] = 32;
        return d;
    };

    const int ns[] = {1, 4, 16, 64, 256, 1024};
    double prev_n = 0, prev_t = 0;
    std::fprintf(stderr, "\n %6s  %10s  %10s  %10s\n", "N", "total_ms", "us/disp", "slope_us");
    for (int N : ns) {
        std::memset(c, 0, 64);
        std::vector<vk::Dispatch> v;
        v.reserve((size_t)N);
        for (int i = 0; i < N; ++i) v.push_back(one());
        const double ms = ctx.run(v) * 1e3;
        const double per = ms * 1000.0 / N;
        double slope = 0;
        if (prev_n > 0) slope = (ms - prev_t) * 1000.0 / (N - prev_n);
        std::fprintf(stderr, " %6d  %10.3f  %10.3f  %10.3f\n", N, ms, per, slope);
        prev_n = N; prev_t = ms;
    }
    // Phase 2: same count, but a DIFFERENT buffer offset per dispatch so the
    // descriptor-set cache cannot hit. If this is much slower than phase 1, the
    // real decode cost is descriptor marshalling, not vkCmdDispatch.
    vk::Buffer alts[16];
    for (int k = 0; k < 16; ++k) alts[k] = ctx.alloc(64);
    std::fprintf(stderr, "\n %6s  %10s  %10s   (buffer varies - cache miss)\n", "N", "total_ms", "us/disp");
    for (int N : ns) {
        std::memset(c, 0, 64);
        std::vector<vk::Dispatch> v;
        v.reserve((size_t)N);
        for (int i = 0; i < N; ++i) {
            vk::Dispatch d = one();
            d.args[0] = vk::Arg::B(alts[i % 16]);  // distinct BUFFER (valid, aligned)
            v.push_back(d);
        }
        const double ms = ctx.run(v) * 1e3;
        std::fprintf(stderr, " %6d  %10.3f  %10.3f\n", N, ms, ms * 1000.0 / N);
    }
    // Phase 3: does INDEPENDENT work overlap? Run the real q8_0_mv GEMV (rows=2048,
    // n_in=2048 -> 4.46 MB of weights) as 1, 2, 4, 8 dispatches into SEPARATE output
    // buffers. They share no data, so the GPU is free to overlap them.
    //   time(k) ~= time(1)        -> fully overlapped, latency is hidden, fusion not needed
    //   time(k) ~= k * time(1)    -> serialised, and one-dispatch-per-matrix is the disease
    int lib2 = ctx.compile({"q8_0_mv.comp"});
    vk::Pipeline mv = ctx.pipeline(lib2, "q8_0_mv");
    const uint32_t rows = 2048, n_in = 2048;
    const size_t wbytes = (size_t)rows * (n_in / 32u) * 34u;
    vk::Buffer W = ctx.alloc(wbytes);
    std::memset(W.as<void>(), 0x11, wbytes);
    // Q8_0 block: fp16 scale then 32 int8. 0x11 everywhere gives a finite (tiny) scale,
    // which is all this phase needs - it measures time, not values.
    vk::Buffer X = ctx.alloc((size_t)n_in * 4);
    std::memset(X.as<void>(), 0, (size_t)n_in * 4);
    vk::Buffer Ys[8];
    for (int k = 0; k < 8; ++k) Ys[k] = ctx.alloc((size_t)rows * 4);
    auto mvone = [&](int k) {
        vk::Dispatch d;
        d.p = &mv;
        d.args = {vk::Arg::B(W), vk::Arg::B(X), vk::Arg::B(Ys[k]), vk::Arg::V(n_in),
                  vk::Arg::V(rows), vk::Arg::V(1.0f)};
        d.grid[0] = (rows + 7) / 8; d.tg[0] = 256;
        return d;
    };
    std::fprintf(stderr, "\n %6s  %10s  %10s   q8_0_mv 4.46 MB, independent outputs\n", "k", "total_ms", "ms/disp");
    double t1 = 0;
    for (int k : {1, 2, 4, 8}) {
        std::vector<vk::Dispatch> v;
        for (int i = 0; i < k; ++i) v.push_back(mvone(i));
        const double ms = ctx.run(v) * 1e3;
        if (k == 1) t1 = ms;
        std::fprintf(stderr, " %6d  %10.3f  %10.3f   ratio_vs_1disp=%.2f\n", k, ms, ms / k,
                     t1 > 0 ? ms / t1 : 0.0);
    }

    std::fprintf(stderr,
                 "\nThe slope with the largest N is the marginal per-dispatch cost with\n"
                 "submission held constant (one tape). Against the 6.08 us derived from the\n"
                 "decode ledger: close -> per-boundary model holds; far below -> it does not.\n");
    return 0;
}
