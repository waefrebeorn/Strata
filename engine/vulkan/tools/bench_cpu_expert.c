// bench_cpu_expert.c - how much host memory bandwidth can a CPU-side expert share actually get?
// Streams a buffer laid out as Q4_K blocks (144 B / 256 weights), dequant nibbles and dots against a
// 256-float activation vector, summing a checksum so nothing is optimised away. This is the ceiling
// for any "compute the non-resident experts on the CPU" path.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <omp.h>

static inline uint8_t b(const uint8_t* p, size_t i) { return p[i]; }

int main(int argc, char** argv) {
    const size_t mb = argc > 1 ? (size_t)atoll(argv[1]) : 2048;
    const int reps = argc > 2 ? atoi(argv[2]) : 3;
    const size_t nbytes = mb << 20;
    const size_t nblk = nbytes / 144;
    uint8_t* w = aligned_alloc(64, nblk * 144);
    if (!w) { fprintf(stderr, "alloc failed\n"); return 1; }
    for (size_t i = 0; i < nblk * 144; i += 4096) w[i] = (uint8_t)(i * 2654435761u >> 24);  // touch pages
    float x[256];
    for (int i = 0; i < 256; ++i) x[i] = (float)(i % 17) * 0.01f;
    printf("threads=%d  buffer=%zu MiB  blocks=%zu\n", omp_get_max_threads(), mb, nblk);

    double best = 0;
    volatile double sink = 0;
    for (int r = 0; r < reps; ++r) {
        double t0 = omp_get_wtime();
        double acc = 0;
        #pragma omp parallel for schedule(static) reduction(+:acc)
        for (size_t k = 0; k < nblk; ++k) {
            const uint8_t* p = w + k * 144;
            const uint16_t h = (uint16_t)(p[0] | (p[1] << 8));
            const float d = (float)(h & 0x03FF) / 1024.0f;
            const uint8_t* qs = p + 16;
            float s = 0;
            for (int j = 0; j < 128; ++j) {
                const uint8_t q = qs[j];
                const float lo = (float)(q & 0xF), hi = (float)(q >> 4);
                s += lo * x[2 * j] + hi * x[2 * j + 1];
            }
            acc += d * s;
        }
        const double dt = omp_get_wtime() - t0;
        const double gbs = (double)nbytes / 1e9 / dt;
        if (gbs > best) best = gbs;
        sink += acc;
        printf("  rep %d: %.3f s  %.1f GB/s  (%.2f GMAC/s)\n", r, dt, gbs, (double)nblk * 256 / 1e9 / dt);
    }
    printf("best %.1f GB/s (dequant+dot)\n", best);
    {   // raw read ceiling
        double bestr = 0;
        for (int r = 0; r < 3; ++r) {
            double t0 = omp_get_wtime();
            uint64_t acc = 0;
            #pragma omp parallel for schedule(static) reduction(+:acc)
            for (size_t k = 0; k < nblk; ++k) {
                const uint64_t* p = (const uint64_t*)(w + k * 144);
                uint64_t s = 0;
                for (int j = 0; j < 18; ++j) s += p[j];
                acc += s;
            }
            const double dt = omp_get_wtime() - t0;
            const double gbs = (double)nbytes / 1e9 / dt;
            if (gbs > bestr) bestr = gbs;
            sink += (double)acc;
        }
        printf("raw read ceiling %.1f GB/s\n", bestr);
    }
    free(w);
    return 0;
}
