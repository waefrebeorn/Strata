/* cpu_q4k.h - host-side Q4_K matvec for the CPU expert share (leg261).
 * Block format: 144 B / 256 weights = fp16 d, fp16 dmin, 12 B scales (6-bit), 128 B qs.
 * Element mapping: element e = 32*sb + r, sb in 0..7, r in 0..31; byte qs[(sb>>1)*32 + r],
 * nibble = (sb & 1) ? high : low. Matches engine/vulkan shaders/q4/q4k_mv_ilp.comp (parity 4.7e-6).
 * Weights are read straight from the GGUF mmap. AVX2 path when compiled with -mavx2.
 */
#ifndef CPU_Q4K_H
#define CPU_Q4K_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* sum_j W[row, j] * x[j] for one row of n_in weights (n_in % 256 == 0). */
float cpu_q4k_row(const uint8_t* wrow, const float* x, uint32_t n_in);

/* y[i] = sum_j W[i, j] * x[j], i in 0..rows-1; w is rows * (n_in/256) * 144 bytes. */
void cpu_q4k_mv(const uint8_t* w, const float* x, float* y, uint32_t rows, uint32_t n_in);

#ifdef __cplusplus
}
#endif
#endif
