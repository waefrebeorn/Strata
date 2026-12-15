// bench_cpu_iq2.c - host IQ2_XXS decode throughput (scalar reference, src/cpu_iq2.c) over a big buffer.
// Block = 66 B / 256 weights. Goal: what GB/s can a CPU expert share get on the REAL expert format?
#include "../src/cpu_iq2.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <omp.h>

int main(int argc, char** argv) {
    const size_t mb = argc > 1 ? (size_t)atoll(argv[1]) : 1024;
    const int reps = argc > 2 ? atoi(argv[2]) : 3;
    const size_t nbytes = mb << 20, nblk = nbytes / 66;
    uint8_t* w = aligned_alloc(64, nblk * 66);
    for (size_t i = 0; i < nblk * 66; ++i) w[i] = (uint8_t)(i * 2654435761u >> 24);
    float x[256];
    for (int i = 0; i < 256; ++i) x[i] = (float)(i % 17) * 0.01f;
    double best = 0; volatile double sink = 0;
    for (int r = 0; r < reps; ++r) {
        double t0 = omp_get_wtime(), acc = 0;
        #pragma omp parallel for schedule(static) reduction(+:acc)
        for (size_t k = 0; k < nblk; ++k) acc += cpu_iq2xxs_block(w + k * 66, x);
        double dt = omp_get_wtime() - t0, gbs = (double)nbytes / 1e9 / dt;
        if (gbs > best) best = gbs;
        sink += acc;
    }
    printf("threads=%d  IQ2_XXS scalar host decode: %.1f GB/s  (%.2f GMAC/s)  blocks=%zu\n",
           omp_get_max_threads(), best, (double)nblk * 256 / 1e9 / (double)(nbytes / 1e9 / best), nblk);
    free(w);
    return 0;
}
