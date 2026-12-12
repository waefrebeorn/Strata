// leg149 probe: host memcpy throughput into buffers from each vk_rt allocator.
// Prefill staging is memcpy-bound (~13.5 GB/s via ctx.alloc); if another heap
// is faster, pf buffers should move there. Report-only.
#include "../src/vk_rt.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

static double bench(const char* name, vk::Buffer& b, const std::vector<char>& src) {
    if (!b.ptr) { std::printf("%-16s: no host ptr (device-only)\n", name); return 0; }
    std::memcpy(b.ptr, src.data(), src.size());  // warm
    auto t0 = std::chrono::steady_clock::now();
    const int REP = 8;
    for (int i = 0; i < REP; ++i) std::memcpy(b.ptr, src.data(), src.size());
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double gb = (double)src.size() * REP / (el * 1e9);
    std::printf("%-16s: %.2f GB/s host->gpu memcpy (buf %zu B)\n", name, gb, src.size());
    return gb;
}

int main() {
    vk::Context ctx;
    const size_t MB = 256ull << 20;
    std::vector<char> src(MB, 0x5a);
    vk::Buffer a = ctx.alloc(MB);
    vk::Buffer s = ctx.alloc_staging(MB);
    vk::Buffer d = ctx.alloc_device(MB);
    bench("alloc", a, src);
    bench("alloc_staging", s, src);
    bench("alloc_device", d, src);
    // interleaved second round (clock/order effects)
    bench("alloc", a, src);
    bench("alloc_staging", s, src);
    std::printf("PASS memcpy_probe\n");
    return 0;
}
