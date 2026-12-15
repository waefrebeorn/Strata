// cpu_iq2.h - host IQ2_XXS decode + row dot (leg272). Tables and math lifted once from the
// iq2xxs_mv reference so tests and the CPU expert share do not each carry their own copy.
#ifndef CPU_IQ2_H
#define CPU_IQ2_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
float cpu_iq2xxs_block(const uint8_t* block, const float* x);   // one 66-byte block, 256 weights
float cpu_iq2xxs_row(const uint8_t* wrow, const float* x, uint32_t n_in);
#ifdef __cplusplus
}
#endif
#endif
