// leg149 probe: host memcpy throughput into buffers from each vk_rt allocator.
// Prefill staging is memcpy-bound (~13.5 GB/s via ctx.alloc); if another heap
// is faster, pf buffers should move there. Report-only.
#include "../src/vk_rt.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <atomic>
#include <vector>
#include <thread>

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
    {  // leg154: parallel aperture memcpy scaling (disjoint quarters, N threads)
        auto par = [&](int NT) {
            size_t chunk = src.size() / NT;
            auto t0 = std::chrono::steady_clock::now();
            const int REP = 8;
            for (int i = 0; i < REP; ++i) {
                std::vector<std::thread> th;
                for (int t = 0; t < NT; ++t)
                    th.emplace_back([&, t]() { std::memcpy((char*)a.ptr + (size_t)t * chunk, src.data() + (size_t)t * chunk, chunk); });
                for (auto& x : th) x.join();
            }
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("alloc parallel x%d threads-in-loop: %.2f GB/s\n", NT, (double)src.size() * REP / (el * 1e9));
        };
        par(2); par(4); par(8);
        // persistent threads (spawn once, barrier via atomic counter) - steady-state staging shape
        {
            const int NT = 4; size_t chunk = src.size() / NT;
            std::atomic<int> go{0}; std::atomic<int> done{0};
            std::vector<std::thread> th;
            for (int t = 0; t < NT; ++t) th.emplace_back([&, t]() {
                int seen = 0;
                for (;;) {
                    while (go.load(std::memory_order_acquire) == seen) std::this_thread::yield();
                    seen = go.load();
                    if (seen < 0) break;
                    std::memcpy((char*)a.ptr + (size_t)t * chunk, src.data() + (size_t)t * chunk, chunk);
                    done.fetch_add(1, std::memory_order_release);
                }
            });
            const int REP = 8;
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 1; i <= REP; ++i) {
                done.store(0);
                go.store(i, std::memory_order_release);
                while (done.load(std::memory_order_acquire) < NT) std::this_thread::yield();
            }
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            go.store(-1); for (auto& x : th) x.join();
            std::printf("alloc parallel x4 persistent: %.2f GB/s\n", (double)src.size() * REP / (el * 1e9));
        }
    }
    std::printf("PASS memcpy_probe\n");
    return 0;
}
