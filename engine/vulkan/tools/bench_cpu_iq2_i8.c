// bench_cpu_iq2_i8.c - host IQ2_XXS row dot: exact AVX2 (float) vs int8 maddubs with x quantised once per
// layer (cpu_iq2_quant256 + cpu_iq2xxs_row_i8q). Reports GB/s and accuracy vs the exact row.
#include "../src/cpu_iq2.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>

int main(int argc, char** argv) {
    const size_t mb = argc > 1 ? (size_t)atoll(argv[1]) : 1024;
    const uint32_t n_in = argc > 2 ? (uint32_t)atoi(argv[2]) : 2048;
    const size_t rowb = (size_t)(n_in / 256u) * 66u;
    const size_t nbytes = mb << 20, nrows = nbytes / rowb;
    uint8_t* w = aligned_alloc(64, nrows * rowb);
    for (size_t i = 0; i < nrows * rowb; ++i) w[i] = (uint8_t)(i * 2654435761u >> 24);
    float x[8192];
    for (uint32_t i = 0; i < n_in; ++i) x[i] = (float)((int)(i % 23) - 11) * 0.05f;
    int8_t qx[8192]; float sc[64];
    cpu_iq2_quant256(x, n_in, qx, sc);

    double absmax = 0, big = 0;
    for (size_t r = 0; r < 256 && r < nrows; ++r) {
        const uint8_t* row = w + r * rowb;
        const double a = cpu_iq2xxs_row(row, x, n_in);
        const double b = cpu_iq2xxs_row_i8q(row, qx, sc, n_in);
        const double e = fabs(a - b);
        if (e > absmax) absmax = e;
        if (fabs(a) > big) big = fabs(a);
    }
    double best_i8 = 0, best_ex = 0;
    for (int rep = 0; rep < 3; ++rep) {
        double t0 = omp_get_wtime(), acc = 0;
        #pragma omp parallel for schedule(static) reduction(+:acc)
        for (size_t r = 0; r < nrows; ++r) acc += cpu_iq2xxs_row_i8q(w + r * rowb, qx, sc, n_in);
        double dt = omp_get_wtime() - t0, gbs = (double)(nrows * rowb) / 1e9 / dt;
        if (gbs > best_i8) best_i8 = gbs;
        t0 = omp_get_wtime(); acc = 0;
        #pragma omp parallel for schedule(static) reduction(+:acc)
        for (size_t r = 0; r < nrows; ++r) acc += cpu_iq2xxs_row(w + r * rowb, x, n_in);
        dt = omp_get_wtime() - t0; gbs = (double)(nrows * rowb) / 1e9 / dt;
        if (gbs > best_ex) best_ex = gbs;
        (void)acc;
    }
    printf("IQ2_XXS rows=%zu n_in=%u  exact %.1f GB/s   int8 %.1f GB/s   max abs err %.4f (max |dot| %.2f)\n",
           nrows, n_in, best_ex, best_i8, absmax, big);
    free(w);
    return 0;
}
