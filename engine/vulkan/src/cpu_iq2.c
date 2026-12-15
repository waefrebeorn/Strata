/* cpu_iq2.c - host IQ2_XXS decode (scalar reference). See cpu_iq2.h. */
#include "cpu_iq2.h"
#include <string.h>
#include <math.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

static const uint64_t IQ2XXS_GRID[256] = {
0x0808080808080808,0x080808080808082b,0x0808080808081919,0x0808080808082b08,
0x0808080808082b2b,0x0808080808190819,0x0808080808191908,0x08080808082b0808,
0x08080808082b082b,0x08080808082b2b08,0x08080808082b2b2b,0x0808080819080819,
0x0808080819081908,0x0808080819190808,0x0808080819192b08,0x08080808192b0819,
0x08080808192b1908,0x080808082b080808,0x080808082b08082b,0x080808082b082b2b,
0x080808082b2b082b,0x0808081908080819,0x0808081908081908,0x0808081908190808,
0x0808081908191919,0x0808081919080808,0x080808192b081908,0x080808192b192b08,
0x0808082b08080808,0x0808082b0808082b,0x0808082b082b082b,0x0808082b2b08082b,
0x0808190808080819,0x0808190808081908,0x0808190808190808,0x08081908082b0819,
0x08081908082b1908,0x0808190819080808,0x080819081908082b,0x0808190819082b08,
0x08081908192b0808,0x080819082b080819,0x080819082b081908,0x080819082b190808,
0x080819082b2b1908,0x0808191908080808,0x080819190808082b,0x0808191908082b08,
0x08081919082b0808,0x080819191908192b,0x08081919192b2b19,0x080819192b080808,
0x080819192b190819,0x0808192b08082b19,0x0808192b08190808,0x0808192b19080808,
0x0808192b2b081908,0x0808192b2b2b1908,0x08082b0808080808,0x08082b0808081919,
0x08082b0808082b08,0x08082b0808191908,0x08082b08082b2b08,0x08082b0819080819,
0x08082b0819081908,0x08082b0819190808,0x08082b081919082b,0x08082b082b082b08,
0x08082b1908081908,0x08082b1919080808,0x08082b2b0808082b,0x08082b2b08191908,
0x0819080808080819,0x0819080808081908,0x0819080808190808,0x08190808082b0819,
0x0819080819080808,0x08190808192b0808,0x081908082b081908,0x081908082b190808,
0x081908082b191919,0x0819081908080808,0x0819081908082b08,0x08190819082b0808,
0x0819081919190808,0x0819081919192b2b,0x081908192b080808,0x0819082b082b1908,
0x0819082b19081919,0x0819190808080808,0x0819190808082b08,0x08191908082b0808,
0x08191908082b1919,0x0819190819082b19,0x081919082b080808,0x0819191908192b08,
0x08191919192b082b,0x0819192b08080808,0x0819192b0819192b,0x08192b0808080819,
0x08192b0808081908,0x08192b0808190808,0x08192b0819080808,0x08192b082b080819,
0x08192b1908080808,0x08192b1908081919,0x08192b192b2b0808,0x08192b2b19190819,
0x082b080808080808,0x082b08080808082b,0x082b080808082b2b,0x082b080819081908,
0x082b0808192b0819,0x082b08082b080808,0x082b08082b08082b,0x082b0819082b2b19,
0x082b081919082b08,0x082b082b08080808,0x082b082b0808082b,0x082b190808080819,
0x082b190808081908,0x082b190808190808,0x082b190819080808,0x082b19081919192b,
0x082b191908080808,0x082b191919080819,0x082b1919192b1908,0x082b192b2b190808,
0x082b2b0808082b08,0x082b2b08082b0808,0x082b2b082b191908,0x082b2b2b19081908,
0x1908080808080819,0x1908080808081908,0x1908080808190808,0x1908080808192b08,
0x19080808082b0819,0x19080808082b1908,0x1908080819080808,0x1908080819082b08,
0x190808081919192b,0x19080808192b0808,0x190808082b080819,0x190808082b081908,
0x190808082b190808,0x1908081908080808,0x19080819082b0808,0x19080819192b0819,
0x190808192b080808,0x190808192b081919,0x1908082b08080819,0x1908082b08190808,
0x1908082b19082b08,0x1908082b1919192b,0x1908082b192b2b08,0x1908190808080808,
0x1908190808082b08,0x19081908082b0808,0x190819082b080808,0x190819082b192b19,
0x190819190819082b,0x19081919082b1908,0x1908192b08080808,0x19082b0808080819,
0x19082b0808081908,0x19082b0808190808,0x19082b0819080808,0x19082b0819081919,
0x19082b1908080808,0x19082b1919192b08,0x19082b19192b0819,0x19082b192b08082b,
0x19082b2b19081919,0x19082b2b2b190808,0x1919080808080808,0x1919080808082b08,
0x1919080808190819,0x1919080808192b19,0x19190808082b0808,0x191908082b080808,
0x191908082b082b08,0x1919081908081908,0x191908191908082b,0x191908192b2b1908,
0x1919082b2b190819,0x191919082b190808,0x191919082b19082b,0x1919191908082b2b,
0x1919192b08080819,0x1919192b19191908,0x19192b0808080808,0x19192b0808190819,
0x19192b0808192b19,0x19192b08192b1908,0x19192b1919080808,0x19192b2b08082b08,
0x192b080808081908,0x192b080808190808,0x192b080819080808,0x192b0808192b2b08,
0x192b081908080808,0x192b081919191919,0x192b082b08192b08,0x192b082b192b0808,
0x192b190808080808,0x192b190808081919,0x192b191908190808,0x192b19190819082b,
0x192b19192b081908,0x192b2b081908082b,0x2b08080808080808,0x2b0808080808082b,
0x2b08080808082b2b,0x2b08080819080819,0x2b0808082b08082b,0x2b08081908081908,
0x2b08081908192b08,0x2b08081919080808,0x2b08082b08190819,0x2b08190808080819,
0x2b08190808081908,0x2b08190808190808,0x2b08190808191919,0x2b08190819080808,
0x2b081908192b0808,0x2b08191908080808,0x2b0819191908192b,0x2b0819192b191908,
0x2b08192b08082b19,0x2b08192b19080808,0x2b08192b192b0808,0x2b082b080808082b,
0x2b082b1908081908,0x2b082b2b08190819,0x2b19080808081908,0x2b19080808190808,
0x2b190808082b1908,0x2b19080819080808,0x2b1908082b2b0819,0x2b1908190819192b,
0x2b1908192b080808,0x2b19082b19081919,0x2b19190808080808,0x2b191908082b082b,
0x2b19190819081908,0x2b19191919190819,0x2b192b082b080819,0x2b192b19082b0808,
0x2b2b08080808082b,0x2b2b080819190808,0x2b2b08082b081919,0x2b2b081908082b19,
0x2b2b082b08080808,0x2b2b190808192b08,0x2b2b2b0819190808,0x2b2b2b1908081908
};
static const uint8_t KSIGNS[128] = {
0,129,130,3,132,5,6,135,136,9,10,139,12,141,142,15,
144,17,18,147,20,149,150,23,24,153,154,27,156,29,30,159,
160,33,34,163,36,165,166,39,40,169,170,43,172,45,46,175,
48,177,178,51,180,53,54,183,184,57,58,187,60,189,190,63,
192,65,66,195,68,197,198,71,72,201,202,75,204,77,78,207,
80,209,210,83,212,85,86,215,216,89,90,219,92,221,222,95,
96,225,226,99,228,101,102,231,232,105,106,235,108,237,238,111,
240,113,114,243,116,245,246,119,120,249,250,123,252,125,126,255
};
static float h2f(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    int exp = (h >> 10) & 0x1f;
    uint32_t frac = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) bits = sign;
        else {
            exp = -14;
            while (!(frac & 0x400u)) { frac <<= 1; --exp; }
            frac &= 0x3ffu;
            bits = sign | ((uint32_t)(exp + 127) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (frac << 13);
    } else {
        bits = sign | ((uint32_t)(exp + 112) << 23) | (frac << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

float cpu_iq2xxs_block_scalar(const uint8_t* block, const float* x) {
    uint16_t db; memcpy(&db, block, 2);
    const float d = h2f(db);
    const uint16_t* qs16 = (const uint16_t*)(block + 2);
    float total = 0.0f;  // leg274: float accumulate (was double) - 4x faster scalar, parity still <1e-4
    for (int ib = 0; ib < 8; ++ib) {
        uint32_t aux[2]; memcpy(aux, qs16 + 4*ib, 8);
        const uint8_t* aux8 = (const uint8_t*)aux;
        const float dbv = d * (0.5f + (float)(aux[1] >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            uint8_t signs = KSIGNS[(aux[1] >> (7*l)) & 127];
            const uint8_t* grid = (const uint8_t*)&IQ2XXS_GRID[aux8[l]];
            for (int j = 0; j < 8; ++j) {
                float v = dbv * (float)grid[j];
                if (signs & (1u << j)) v = -v;
                total += (v * x[ib*32 + l*8 + j]);
            }
        }
    }
    return total;
}

#if defined(__AVX2__)
// AVX2: per 8-weight chunk the grid entry expands to 8 floats (cvtepu8_epi32), the ksigns byte becomes a
// per-lane sign mask via variable shift, the sign is an XOR of bit 31 (leg275).
/* leg277: sign byte -> 8-lane sign-bit mask in one load (was srlv+and+sub+slli = 4 ops) */
static uint32_t SIGNMASK[256][8];
__attribute__((constructor)) static void iq2_init_signmask(void) {
    for (int sb = 0; sb < 256; ++sb)
        for (int j = 0; j < 8; ++j) SIGNMASK[sb][j] = ((sb >> j) & 1) ? 0x80000000u : 0u;
}

static float block_avx2(const uint8_t* block, const float* x) {
    uint16_t db; memcpy(&db, block, 2);
    const float d = h2f(db);
    const uint16_t* qs16 = (const uint16_t*)(block + 2);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps(), acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    for (int ib = 0; ib < 8; ++ib) {
        uint32_t aux[2]; memcpy(aux, qs16 + 4 * ib, 8);
        const uint8_t* aux8 = (const uint8_t*)aux;
        const __m256 vdb = _mm256_set1_ps(d * (0.5f + (float)(aux[1] >> 28)) * 0.25f);
        // leg276: all four grid loads (independent) issued before any of the conversions - 4 chunks in flight
        __m128i g0 = _mm_loadl_epi64((const __m128i*)(const void*)((const uint8_t*)&IQ2XXS_GRID[aux8[0]]));
        __m128i g1 = _mm_loadl_epi64((const __m128i*)(const void*)((const uint8_t*)&IQ2XXS_GRID[aux8[1]]));
        __m128i g2 = _mm_loadl_epi64((const __m128i*)(const void*)((const uint8_t*)&IQ2XXS_GRID[aux8[2]]));
        __m128i g3 = _mm_loadl_epi64((const __m128i*)(const void*)((const uint8_t*)&IQ2XXS_GRID[aux8[3]]));
        const uint8_t s0 = KSIGNS[(aux[1] >> 0) & 127], s1 = KSIGNS[(aux[1] >> 7) & 127];
        const uint8_t s2 = KSIGNS[(aux[1] >> 14) & 127], s3 = KSIGNS[(aux[1] >> 21) & 127];
        #define IQ2_LANE(g8, sg, acc, l) do { \
            __m256 q = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g8)); \
            q = _mm256_xor_ps(q, _mm256_loadu_ps((const float*)(const void*)SIGNMASK[sg])); \
            acc = _mm256_fmadd_ps(_mm256_mul_ps(q, vdb), _mm256_loadu_ps(x + ib * 32 + (l) * 8), acc); \
        } while (0)
        IQ2_LANE(g0, s0, acc0, 0); IQ2_LANE(g1, s1, acc1, 1);
        IQ2_LANE(g2, s2, acc2, 2); IQ2_LANE(g3, s3, acc3, 3);
        #undef IQ2_LANE
    }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    return _mm_cvtss_f32(s4);
}
#endif

float cpu_iq2xxs_row(const uint8_t* wrow, const float* x, uint32_t n_in) {
    float acc = 0.0f;
    const uint32_t nb = n_in / 256u;
    for (uint32_t b = 0; b < nb; ++b) acc += cpu_iq2xxs_block(wrow + (size_t)b * 66u, x + b * 256u);
    return acc;
}

float cpu_iq2xxs_block(const uint8_t* block, const float* x) {
#if defined(__AVX2__)
    return block_avx2(block, x);
#else
    return cpu_iq2xxs_block_scalar(block, x);
#endif
}

#if defined(__AVX2__)
static uint8_t SIGNB[256][8];
__attribute__((constructor)) static void iq2_init_signb(void) {
    for (int sb = 0; sb < 256; ++sb)
        for (int j = 0; j < 8; ++j) SIGNB[sb][j] = ((sb >> j) & 1) ? 0xFF : 0x01;
}

/* quantise x to int8 per 256-block (one scale per block). Call ONCE per layer, not per expert. */
void cpu_iq2_quant256(const float* x, uint32_t n_in, int8_t* qx, float* scales) {
    const uint32_t nb = n_in / 256u;
    for (uint32_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 256u;
        float mx = 0.0f;
        for (int i = 0; i < 256; ++i) { const float a = xb[i] < 0 ? -xb[i] : xb[i]; if (a > mx) mx = a; }
        float sc = mx / 127.0f; if (sc <= 0.0f) sc = 1e-30f;
        const float inv = 1.0f / sc;
        int8_t* qb = qx + b * 256u;
        for (int i = 0; i < 256; ++i) {
            long v = lrintf(xb[i] * inv);
            if (v > 127) v = 127; if (v < -127) v = -127;
            qb[i] = (int8_t)v;
        }
        scales[b] = sc;
    }
}

float cpu_iq2xxs_row_i8q(const uint8_t* wrow, const int8_t* qx, const float* scales, uint32_t n_in) {
    const uint32_t nb = n_in / 256u;
    const __m256i ones = _mm256_set1_epi16(1);
    float total = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* block = wrow + (size_t)b * 66u;
        const int8_t* qb = qx + b * 256u;
        uint16_t db; memcpy(&db, block, 2);
        const float d = h2f(db);
        const uint16_t* qs16 = (const uint16_t*)(block + 2);
        __m256 acc = _mm256_setzero_ps();
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t aux[2]; memcpy(aux, qs16 + 4 * ib, 8);
            const uint8_t* aux8 = (const uint8_t*)aux;
            const float dbv = d * (0.5f + (float)(aux[1] >> 28)) * 0.25f;
            __m128i g0 = _mm_loadl_epi64((const __m128i*)(const void*)((const uint8_t*)&IQ2XXS_GRID[aux8[0]]));
            __m128i g1 = _mm_loadl_epi64((const __m128i*)(const void*)((const uint8_t*)&IQ2XXS_GRID[aux8[1]]));
            __m128i g2 = _mm_loadl_epi64((const __m128i*)(const void*)((const uint8_t*)&IQ2XXS_GRID[aux8[2]]));
            __m128i g3 = _mm_loadl_epi64((const __m128i*)(const void*)((const uint8_t*)&IQ2XXS_GRID[aux8[3]]));
            __m128i sv0 = _mm_loadl_epi64((const __m128i*)(const void*)SIGNB[KSIGNS[(aux[1] >> 0) & 127]]);
            __m128i sv1 = _mm_loadl_epi64((const __m128i*)(const void*)SIGNB[KSIGNS[(aux[1] >> 7) & 127]]);
            __m128i sv2 = _mm_loadl_epi64((const __m128i*)(const void*)SIGNB[KSIGNS[(aux[1] >> 14) & 127]]);
            __m128i sv3 = _mm_loadl_epi64((const __m128i*)(const void*)SIGNB[KSIGNS[(aux[1] >> 21) & 127]]);
            const __m256i g32 = _mm256_set_m128i(_mm_unpacklo_epi64(g2, g3), _mm_unpacklo_epi64(g0, g1));
            const __m256i sv = _mm256_set_m128i(_mm_unpacklo_epi64(sv2, sv3), _mm_unpacklo_epi64(sv0, sv1));
            const __m256i xq = _mm256_loadu_si256((const __m256i*)(const void*)(qb + ib * 32));
            const __m256i xsgn = _mm256_sign_epi8(xq, sv);
            const __m256i p16 = _mm256_maddubs_epi16(g32, xsgn);
            const __m256i p32 = _mm256_madd_epi16(p16, ones);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(dbv), acc);
        }
        __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
        total += _mm_cvtss_f32(s4) * scales[b];
    }
    return total;
}
#endif
