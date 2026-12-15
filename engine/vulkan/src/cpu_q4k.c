/* cpu_q4k.c - host Q4_K matvec (scalar + AVX2). See cpu_q4k.h for the block/element mapping. */
#include "cpu_q4k.h"

#include <string.h>
#include <math.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

static inline float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        const float v = (float)man * (1.0f / 16777216.0f);
        return (h & 0x8000u) ? -v : v;
    }
    f = exp == 31 ? (sign | 0x7F800000u | (man << 13)) : (sign | ((exp - 15 + 127) << 23) | (man << 13));
    float r; memcpy(&r, &f, 4); return r;
}

static inline void scale_min(uint32_t j, const uint8_t* sc, uint32_t* d, uint32_t* m) {
    if (j < 4u) { *d = sc[j] & 63u; *m = sc[j + 4u] & 63u; }
    else if (j == 4u) { *d = (sc[8] & 0xFu) | ((sc[0] >> 6u) << 4u); *m = (sc[8] >> 4u) | ((sc[4] >> 6u) << 4u); }
    else if (j == 5u) { *d = (sc[9] & 0xFu) | ((sc[1] >> 6u) << 4u); *m = (sc[9] >> 4u) | ((sc[5] >> 6u) << 4u); }
    else if (j == 6u) { *d = (sc[10] & 0xFu) | ((sc[2] >> 6u) << 4u); *m = (sc[10] >> 4u) | ((sc[6] >> 6u) << 4u); }
    else { *d = (sc[11] & 0xFu) | ((sc[3] >> 6u) << 4u); *m = (sc[11] >> 4u) | ((sc[7] >> 6u) << 4u); }
}

static float block_scalar(const uint8_t* blk, const float* x) {
    const float d = h2f((uint16_t)(blk[0] | (blk[1] << 8)));
    const float dmin = h2f((uint16_t)(blk[2] | (blk[3] << 8)));
    const uint8_t* sc = blk + 4;
    const uint8_t* qs = blk + 16;
    float acc = 0.0f;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        uint32_t u, v; scale_min(sb, sc, &u, &v);
        const float d1 = d * (float)u, m1v = dmin * (float)v;
        const uint32_t g = sb >> 1, hi = sb & 1u;
        float s = 0.0f, sx = 0.0f;
        for (uint32_t r = 0; r < 32u; ++r) {
            const uint8_t byt = qs[g * 32u + r];
            const uint32_t q = hi ? (byt >> 4u) : (byt & 0xFu);
            const float xv = x[sb * 32u + r];
            s += (float)q * xv; sx += xv;
        }
        acc += d1 * s - m1v * sx;
    }
    return acc;
}

static inline float block_xsum(const float* xp) {
    float s = 0.0f;
    for (int i = 0; i < 32; ++i) s += xp[i];
    return s;
}

#if defined(__AVX2__)
static float block_avx2(const uint8_t* blk, const float* x) {
    const float d = h2f((uint16_t)(blk[0] | (blk[1] << 8)));
    const float dmin = h2f((uint16_t)(blk[2] | (blk[3] << 8)));
    const uint8_t* sc = blk + 4;
    const uint8_t* qs = blk + 16;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    float total = 0.0f;
    for (uint32_t g = 0; g < 4u; ++g) {
        const __m256i bytes = _mm256_loadu_si256((const __m256i*)(qs + g * 32u));
        const __m256i lo = _mm256_and_si256(bytes, m4);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), m4);
        for (uint32_t half = 0; half < 2u; ++half) {
            const __m256i v = half == 0 ? lo : hi;
            const uint32_t sb = 2u * g + half;
            uint32_t u, vm; scale_min(sb, sc, &u, &vm);
            const __m128i b0 = _mm256_castsi256_si128(v), b1 = _mm256_extracti128_si256(v, 1);
            const __m128i q0 = _mm_unpacklo_epi8(b0, _mm_setzero_si128());
            const __m128i q1 = _mm_unpackhi_epi8(b0, _mm_setzero_si128());
            const __m128i q2 = _mm_unpacklo_epi8(b1, _mm_setzero_si128());
            const __m128i q3 = _mm_unpackhi_epi8(b1, _mm_setzero_si128());
            const float* xp = x + sb * 32u;
            __m256 a0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(q0)), _mm256_loadu_ps(xp + 0));
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(q1)), _mm256_loadu_ps(xp + 8), a0);
            __m256 a1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(q2)), _mm256_loadu_ps(xp + 16));
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(q3)), _mm256_loadu_ps(xp + 24), a1);
            __m256 s8 = _mm256_add_ps(a0, a1);
            __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
            s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
            total += (d * (float)u) * _mm_cvtss_f32(s4);
            total -= (dmin * (float)vm) * block_xsum(xp);
        }
    }
    return total;
}
#endif

float cpu_q4k_row(const uint8_t* wrow, const float* x, uint32_t n_in) {
    float acc = 0.0f;
    const uint32_t nb = n_in / 256u;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + (size_t)b * 144u;
#if defined(__AVX2__)
        acc += block_avx2(blk, x + b * 256u);
#else
        acc += block_scalar(blk, x + b * 256u);
#endif
    }
    return acc;
}

void cpu_q4k_mv(const uint8_t* w, const float* x, float* y, uint32_t rows, uint32_t n_in) {
    const size_t row_bytes = (size_t)(n_in / 256u) * 144u;
    for (uint32_t i = 0; i < rows; ++i)
        y[i] = cpu_q4k_row(w + (size_t)i * row_bytes, x, n_in);
}
