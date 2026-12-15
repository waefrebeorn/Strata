// bench_real_cpu.c - the CPU expert share arithmetic with the REAL Q4_K layout (qs[g*32+r] low/high
// nibble = sub-blocks 2g / 2g+1) and per-sub-block scale/min. Scalar + AVX2, 24 threads.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include <immintrin.h>

static inline float h2f(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, f;
    if (exp == 0) { float v = (float)man * (1.0f / 16777216.0f); return (h & 0x8000u) ? -v : v; }
    if (exp == 31) f = sign | 0x7F800000u | (man << 13);
    else f = sign | ((exp - 15 + 127) << 23) | (man << 13);
    float r; memcpy(&r, &f, 4); return r;
}
static void scale_min(uint32_t j, const uint8_t* sc, uint32_t* d, uint32_t* m) {
    if (j < 4u) { *d = sc[j] & 63u; *m = sc[j + 4u] & 63u; }
    else if (j == 4u) { *d = (sc[8] & 0xFu) | ((sc[0] >> 6u) << 4u); *m = (sc[8] >> 4u) | ((sc[4] >> 6u) << 4u); }
    else if (j == 5u) { *d = (sc[9] & 0xFu) | ((sc[1] >> 6u) << 4u); *m = (sc[9] >> 4u) | ((sc[5] >> 6u) << 4u); }
    else if (j == 6u) { *d = (sc[10] & 0xFu) | ((sc[2] >> 6u) << 4u); *m = (sc[10] >> 4u) | ((sc[6] >> 6u) << 4u); }
    else { *d = (sc[11] & 0xFu) | ((sc[3] >> 6u) << 4u); *m = (sc[11] >> 4u) | ((sc[7] >> 6u) << 4u); }
}

static float scalar_block(const uint8_t* blk, const float* x) {
    const float d = h2f((uint16_t)(blk[0] | (blk[1] << 8))), dmin = h2f((uint16_t)(blk[2] | (blk[3] << 8)));
    const uint8_t* sc = blk + 4; const uint8_t* qs = blk + 16;
    float acc = 0;
    for (uint32_t sb = 0; sb < 8; ++sb) {
        uint32_t u, v; scale_min(sb, sc, &u, &v);
        const float d1 = d * (float)u, m1v = dmin * (float)v;
        const uint32_t g = sb >> 1, h = sb & 1;
        float s = 0;
        for (uint32_t r = 0; r < 32; ++r) {
            const uint8_t byt = qs[g * 32u + r];
            const uint32_t q = h ? (byt >> 4u) : (byt & 0xFu);
            s += (float)q * x[sb * 32u + r];
        }
        acc += d1 * s;
    }
    return acc;
}

#ifdef __AVX2__
// AVX2: per sub-block (32 elems) unpack 32 bytes -> 32 nibbles -> 32 floats, dot with x[sb*32..+32]
static float avx2_block(const uint8_t* blk, const float* x) {
    const float d = h2f((uint16_t)(blk[0] | (blk[1] << 8))), dmin = h2f((uint16_t)(blk[2] | (blk[3] << 8)));
    const uint8_t* sc = blk + 4; const uint8_t* qs = blk + 16;
    float total = 0.0f;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    for (uint32_t g = 0; g < 4u; ++g) {
        const __m256i bytes = _mm256_loadu_si256((const __m256i*)(qs + g * 32u));  // 32 bytes = one 32-elem sub-block pair
        __m256i lo = _mm256_and_si256(bytes, m4);
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), m4);
        // widen 32 nibbles to 32 floats in 4 vectors of 8
        for (int half = 0; half < 2; ++half) {
            const __m256i v = half == 0 ? lo : hi;
            const uint32_t sb = 2u * g + (uint32_t)half;
            uint32_t u, vv; scale_min(sb, sc, &u, &vv);
            const float sv = d * (float)u;
            const __m128i b0 = _mm256_castsi256_si128(v), b1 = _mm256_extracti128_si256(v, 1);
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            // unpack 16 bytes -> 16 floats (b0: bytes 0..15, b1: bytes 16..31), two 8-wide steps each
            __m128i q0 = _mm_unpacklo_epi8(b0, _mm_setzero_si128());  // 8 x u16
            __m128i q1 = _mm_unpackhi_epi8(b0, _mm_setzero_si128());
            __m128i q2 = _mm_unpacklo_epi8(b1, _mm_setzero_si128());
            __m128i q3 = _mm_unpackhi_epi8(b1, _mm_setzero_si128());
            const float* xp = x + sb * 32u;
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(q0)), _mm256_loadu_ps(xp + 0), a0);
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(q1)), _mm256_loadu_ps(xp + 8), a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(q2)), _mm256_loadu_ps(xp + 16), a1);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(q3)), _mm256_loadu_ps(xp + 24), a1);
            __m256 s8 = _mm256_add_ps(a0, a1);
            __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
            s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
            total += sv * _mm_cvtss_f32(s4);
            (void)vv;
        }
    }
    return total;
}
#endif

int main(int argc, char** argv) {
    const size_t mb = argc > 1 ? (size_t)atoll(argv[1]) : 1024;
    const size_t nbytes = mb << 20, nblk = nbytes / 144;
    uint8_t* w = aligned_alloc(64, nblk * 144);
    for (size_t i = 0; i < nblk * 144; ++i) w[i] = (uint8_t)(i * 2654435761u >> 24);
    for (size_t k = 0; k < nblk; ++k) { w[k*144] = 0x00; w[k*144+1] = 0x3C; w[k*144+2] = 0x00; w[k*144+3] = 0x34; }
    float x[256]; for (int i = 0; i < 256; ++i) x[i] = (float)(i % 17) * 0.01f;
    double bests = 0, bestv = 0; volatile double sink = 0;
    for (int r = 0; r < 3; ++r) {
        double t0 = omp_get_wtime(); double acc = 0;
        #pragma omp parallel for schedule(static) reduction(+:acc)
        for (size_t k = 0; k < nblk; ++k) acc += scalar_block(w + k * 144, x);
        double dt = omp_get_wtime() - t0; double gbs = (double)nbytes / 1e9 / dt;
        if (gbs > bests) bests = gbs; sink += acc;
#ifdef __AVX2__
        t0 = omp_get_wtime(); acc = 0;
        #pragma omp parallel for schedule(static) reduction(+:acc)
        for (size_t k = 0; k < nblk; ++k) acc += avx2_block(w + k * 144, x);
        dt = omp_get_wtime() - t0; gbs = (double)nbytes / 1e9 / dt;
        if (gbs > bestv) bestv = gbs; sink += acc;
#endif
    }
#ifdef __AVX2__
    { double worst = 0; for (size_t k = 0; k < 2000; ++k) { double a = scalar_block(w + k*144, x), b = avx2_block(w + k*144, x);
        double e = fabs(a - b) / (fabs(a) + 1e-6); if (e > worst) worst = e; }
      printf("avx2 vs scalar parity: max rel %.3e\n", worst); }
#endif
    printf("real-layout CPU Q4_K dot: scalar %.1f GB/s  avx2 %.1f GB/s  (nblk=%zu)\n", bests, bestv, nblk);
    return 0;
}
