/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * bf16.c - products of bf16 weights with float vectors (bf16.h): Gemma 4's
 * per-layer projection (model_ple.c) and Qwen3.8-Flash-Next's mixes of the
 * streams and n-gram embeddings (model_hc.c).
 */
#include "bf16.h"

#include <math.h>
#include <stdatomic.h>
#include <string.h>

#include "quant.h"
#include "vmath.h"

#if defined(__x86_64__)
#include <immintrin.h>

__attribute__((target("avx2,fma"))) static float
dot_avx2(const uint16_t *w, const float *x, uint32_t n)
{
    __m256 acc = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128((const __m128i *)(const void *)(w + i));
        __m256 wf = _mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
        acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + i), acc);
    }
    __m128 s =
        _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    float r = _mm_cvtss_f32(s);
    for (; i < n; i++)
        r += janas_u2f((uint32_t)w[i] << 16) * x[i];
    return r;
}

/* four tokens against one row, the row converted once: for each token the
   same accumulator and the same order as dot_avx2, so the same bits */
__attribute__((target("avx2,fma"))) static void
dot4_avx2(const uint16_t *w, const float *const x[4], uint32_t n, float out[4])
{
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(),
                     _mm256_setzero_ps(), _mm256_setzero_ps()};
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128((const __m128i *)(const void *)(w + i));
        __m256 wf = _mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
#pragma GCC unroll 4
        for (int t = 0; t < 4; t++)
            acc[t] = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x[t] + i), acc[t]);
    }
#pragma GCC unroll 4
    for (int t = 0; t < 4; t++) {
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc[t]),
                              _mm256_extractf128_ps(acc[t], 1));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_movehdup_ps(s));
        float r = _mm_cvtss_f32(s);
        for (uint32_t k = i; k < n; k++)
            r += janas_u2f((uint32_t)w[k] << 16) * x[t][k];
        out[t] = r;
    }
}

/*
 * Rows shorter than this many bytes (a mix's up, 320 numbers) have their
 * weights asked for this far ahead, into L1: in memory those are the next
 * rows', which the hardware prefetcher, following each row, did not fetch
 * in time. 10240 x 320 on 12 threads, from RAM: BF16 104 us a product
 * without, 92 with 2 KB ahead, 89.5 with 4 KB; Q8_0 66 and 57. Long rows
 * (a mix's down, 10240 numbers) are fetched in time already, and with it
 * slow down a little (23 Oct 2026).
 */
#define SHORT_ROW_AHEAD 2048

/* four rows, row elements apart, against one vector: each row with
   dot_avx2's accumulator, order and tail, so the same bits, the four
   chains of fused multiply-adds side by side; pf bytes ahead (0: none) */
__attribute__((target("avx2,fma"), always_inline)) static inline void
dot4r_body(const uint16_t *w, size_t row, const float *x, uint32_t n,
           float out[4], int pf)
{
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(),
                     _mm256_setzero_ps(), _mm256_setzero_ps()};
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
#pragma GCC unroll 4
        for (int r = 0; r < 4; r++) {
            if (pf && (i & 31) == 0) /* a line a row every 32 numbers */
                _mm_prefetch((const char *)(w + r * row + i) + pf, _MM_HINT_T0);
            __m128i h = _mm_loadu_si128(
                (const __m128i *)(const void *)(w + r * row + i));
            __m256 wf = _mm256_castsi256_ps(
                _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
            acc[r] = _mm256_fmadd_ps(wf, xv, acc[r]);
        }
    }
#pragma GCC unroll 4
    for (int r = 0; r < 4; r++) {
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc[r]),
                              _mm256_extractf128_ps(acc[r], 1));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_movehdup_ps(s));
        float v = _mm_cvtss_f32(s);
        for (uint32_t k = i; k < n; k++)
            v += janas_u2f((uint32_t)w[r * row + k] << 16) * x[k];
        out[r] = v;
    }
}

__attribute__((target("avx2,fma"))) static void
dot4r_avx2(const uint16_t *w, size_t row, const float *x, uint32_t n,
           float out[4])
{
    dot4r_body(w, row, x, n, out, 0);
}

__attribute__((target("avx2,fma"))) static void
dot4r_ahead_avx2(const uint16_t *w, size_t row, const float *x, uint32_t n,
                 float out[4])
{
    dot4r_body(w, row, x, n, out, SHORT_ROW_AHEAD);
}
#endif

/* ------------------------------------------------- Q8_0 x float */

#define Q8W_BLOCK 34 /* fp16 scale + 32 int8 */

static float q8w_scale(const uint8_t *b)
{
    uint16_t h;
    memcpy(&h, b, 2);
    return janas_fp16_to_fp32(h);
}

/* the eight lanes added as janas_hsum8 does */
static float sum8(const float a[8])
{
    return ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]));
}

static float q8w_dot_ref(const uint8_t *w, const float *x, uint32_t n)
{
    float acc[8] = {0};
    for (uint32_t b = 0; b < n / 32; b++, w += Q8W_BLOCK, x += 32) {
        const int8_t *q = (const int8_t *)(w + 2);
        float d = q8w_scale(w), bs[8] = {0};
        for (int g = 0; g < 4; g++)
            for (int k = 0; k < 8; k++)
                bs[k] = fmaf((float)q[8 * g + k], x[8 * g + k], bs[k]);
        for (int k = 0; k < 8; k++)
            acc[k] = fmaf(bs[k], d, acc[k]);
    }
    return sum8(acc);
}

#if defined(__x86_64__)
__attribute__((target("avx2,fma"))) static float hsum_avx2(__m256 acc)
{
    __m128 s =
        _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

/* nr rows w[r] against nx vectors x[t] (nr, nx constants where it is
   inlined), out[r * nx + t]: each pair the reference's order; the rows and
   vectors side by side only so that their chains of fused multiply-adds
   overlap. The scale by F16C, exact as janas_fp16_to_fp32. The loops over
   rows and vectors unrolled: rolled, GCC kept the accumulators in memory,
   every fused multiply-add a load and a store, and the kernel ran at a
   quarter of its speed (40 GB/s from L3 on 12 threads, 23 Oct 2026).
   pf: SHORT_ROW_AHEAD's prefetch, or 0. */
__attribute__((target("avx2,fma,f16c"), always_inline)) static inline void
q8w_kern(const uint8_t *const w[], int nr, const float *const x[], int nx,
         uint32_t n, float *out, int pf)
{
    __m256 acc[4][4];
#pragma GCC unroll 4
    for (int r = 0; r < nr; r++)
#pragma GCC unroll 4
        for (int t = 0; t < nx; t++)
            acc[r][t] = _mm256_setzero_ps();
    for (uint32_t b = 0; b < n / 32; b++) {
        __m256 d[4], bs[4][4];
#pragma GCC unroll 4
        for (int r = 0; r < nr; r++) {
            uint16_t h;
            if (pf && (b & 1) == 0) /* a line a row every 68 bytes */
                _mm_prefetch((const char *)(w[r] + (size_t)b * Q8W_BLOCK) + pf,
                             _MM_HINT_T0);
            memcpy(&h, w[r] + (size_t)b * Q8W_BLOCK, 2);
            d[r] = _mm256_set1_ps(_cvtsh_ss(h));
#pragma GCC unroll 4
            for (int t = 0; t < nx; t++)
                bs[r][t] = _mm256_setzero_ps();
        }
#pragma GCC unroll 4
        for (int g = 0; g < 4; g++) {
            __m256 xv[4];
#pragma GCC unroll 4
            for (int t = 0; t < nx; t++)
                xv[t] = _mm256_loadu_ps(x[t] + 32 * b + 8 * g);
#pragma GCC unroll 4
            for (int r = 0; r < nr; r++) {
                __m128i q8 = _mm_loadl_epi64(
                    (const __m128i *)(const void *)(w[r] +
                                                    (size_t)b * Q8W_BLOCK + 2 +
                                                    8 * g));
                __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
#pragma GCC unroll 4
                for (int t = 0; t < nx; t++)
                    bs[r][t] = _mm256_fmadd_ps(qf, xv[t], bs[r][t]);
            }
        }
#pragma GCC unroll 4
        for (int r = 0; r < nr; r++)
#pragma GCC unroll 4
            for (int t = 0; t < nx; t++)
                acc[r][t] = _mm256_fmadd_ps(bs[r][t], d[r], acc[r][t]);
    }
#pragma GCC unroll 4
    for (int r = 0; r < nr; r++)
#pragma GCC unroll 4
        for (int t = 0; t < nx; t++)
            out[r * nx + t] = hsum_avx2(acc[r][t]);
}

__attribute__((target("avx2,fma,f16c"))) static void
q8w_1x1(const uint8_t *w, const float *x, uint32_t n, float *out)
{
    q8w_kern(&w, 1, &x, 1, n, out, 0);
}

__attribute__((target("avx2,fma,f16c"))) static void
q8w_1x4(const uint8_t *w, const float *const x[4], uint32_t n, float *out)
{
    q8w_kern(&w, 1, x, 4, n, out, 0);
}

__attribute__((target("avx2,fma,f16c"))) static void
q8w_4x1(const uint8_t *const w[4], const float *x, uint32_t n, float *out)
{
    q8w_kern(w, 4, &x, 1, n, out, 0);
}

__attribute__((target("avx2,fma,f16c"))) static void
q8w_4x1_ahead(const uint8_t *const w[4], const float *x, uint32_t n, float *out)
{
    q8w_kern(w, 4, &x, 1, n, out, SHORT_ROW_AHEAD);
}

/* AVX2, FMA and F16C, asked once; atomic, as every thread of a product
   may be the first to ask */
static int q8w_lanes(void)
{
    static atomic_int lanes = -1;
    int l = atomic_load_explicit(&lanes, memory_order_relaxed);
    if (l < 0) {
        l = janas_bf16_lanes() && __builtin_cpu_supports("f16c");
        atomic_store_explicit(&lanes, l, memory_order_relaxed);
    }
    return l;
}
#endif

float janas_q8w_dot(const uint8_t *w, const float *x, uint32_t n)
{
#if defined(__x86_64__)
    if (q8w_lanes()) {
        float o;
        q8w_1x1(w, x, n, &o);
        return o;
    }
#endif
    return q8w_dot_ref(w, x, n);
}

void janas_q8w_dot4(const uint8_t *w, const float *const x[4], uint32_t n,
                    float out[4])
{
#if defined(__x86_64__)
    if (q8w_lanes()) {
        q8w_1x4(w, x, n, out);
        return;
    }
#endif
    for (int t = 0; t < 4; t++)
        out[t] = q8w_dot_ref(w, x[t], n);
}

void janas_q8w_dot4r(const uint8_t *w, size_t row, const float *x, uint32_t n,
                     float out[4])
{
#if defined(__x86_64__)
    if (q8w_lanes()) {
        const uint8_t *ws[4] = {w, w + row, w + 2 * row, w + 3 * row};
        if (row < SHORT_ROW_AHEAD)
            q8w_4x1_ahead(ws, x, n, out);
        else
            q8w_4x1(ws, x, n, out);
        return;
    }
#endif
    for (int r = 0; r < 4; r++)
        out[r] = q8w_dot_ref(w + r * row, x, n);
}

#if defined(__x86_64__)
__attribute__((target("avx2"))) static size_t
round_bf16_avx2(const float *x, float *xb, size_t n)
{
    const __m256i one = _mm256_set1_epi32(1), half = _mm256_set1_epi32(0x7fff),
                  hi = _mm256_set1_epi32((int)0xffff0000u),
                  abs = _mm256_set1_epi32(0x7fffffff),
                  inf = _mm256_set1_epi32(0x7f800000);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i u = _mm256_loadu_si256((const __m256i *)(const void *)(x + i));
        __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), one);
        __m256i r = _mm256_and_si256(
            _mm256_add_epi32(u, _mm256_add_epi32(half, lsb)), hi);
        __m256i nan = _mm256_cmpgt_epi32(_mm256_and_si256(u, abs), inf);
        _mm256_storeu_si256((__m256i *)(void *)(xb + i),
                            _mm256_blendv_epi8(r, u, nan));
    }
    return i;
}
#endif

void janas_round_bf16_n(const float *x, float *xb, size_t n)
{
    size_t i = 0;
#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx2"))
        i = round_bf16_avx2(x, xb, n);
#endif
    for (; i < n; i++) {
        uint32_t u;
        memcpy(&u, x + i, 4);
        if ((u & 0x7fffffffu) <= 0x7f800000u) /* not a NaN */
            u = (u + (0x7fffu + ((u >> 16) & 1u))) & 0xffff0000u;
        memcpy(xb + i, &u, 4);
    }
}

int janas_bf16_lanes(void)
{
#if defined(__x86_64__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return 0;
#endif
}

float janas_bf16_dot(const uint16_t *w, const float *x, uint32_t n)
{
#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        return dot_avx2(w, x, n);
#endif
    float r = 0.0f;
    for (uint32_t i = 0; i < n; i++)
        r += janas_u2f((uint32_t)w[i] << 16) * x[i];
    return r;
}

void janas_bf16_dot4r(const uint16_t *w, size_t row, const float *x, uint32_t n,
                      float out[4])
{
#if defined(__x86_64__)
    if (janas_bf16_lanes()) {
        if (row * sizeof(uint16_t) < SHORT_ROW_AHEAD)
            dot4r_ahead_avx2(w, row, x, n, out);
        else
            dot4r_avx2(w, row, x, n, out);
        return;
    }
#endif
    for (int r = 0; r < 4; r++)
        out[r] = janas_bf16_dot(w + r * row, x, n);
}

void janas_bf16_dot4(const uint16_t *w, const float *const x[4], uint32_t n,
                     float out[4])
{
#if defined(__x86_64__)
    if (janas_bf16_lanes()) {
        dot4_avx2(w, x, n, out);
        return;
    }
#endif
    for (int t = 0; t < 4; t++)
        out[t] = janas_bf16_dot(w, x[t], n);
}

#if defined(__x86_64__)
__attribute__((target("avx2,fma"), always_inline)) static inline void
dot4x2_body(const uint16_t *w, size_t row, const float *x, uint32_t n,
            float out[8], size_t pf)
{
    __m256 acc[4][2];
#pragma GCC unroll 4
    for (int r = 0; r < 4; r++)
#pragma GCC unroll 2
        for (int t = 0; t < 2; t++)
            acc[r][t] = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 xv0 = _mm256_loadu_ps(x + i);
        __m256 xv1 = _mm256_loadu_ps(x + n + i);
#pragma GCC unroll 4
        for (int r = 0; r < 4; r++) {
            if (pf && (i & 31) == 0)
                _mm_prefetch((const char *)(w + (size_t)r * row + i) + pf,
                             _MM_HINT_T0);
            __m128i h = _mm_loadu_si128(
                (const __m128i *)(const void *)(w + (size_t)r * row + i));
            __m256 wf = _mm256_castsi256_ps(
                _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
            acc[r][0] = _mm256_fmadd_ps(wf, xv0, acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(wf, xv1, acc[r][1]);
        }
    }
#pragma GCC unroll 4
    for (int r = 0; r < 4; r++)
#pragma GCC unroll 2
        for (int t = 0; t < 2; t++) {
            __m128 s = _mm_add_ps(
                _mm256_castps256_ps128(acc[r][t]),
                _mm256_extractf128_ps(acc[r][t], 1));
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            s = _mm_add_ss(s, _mm_movehdup_ps(s));
            float v = _mm_cvtss_f32(s);
            for (uint32_t k = i; k < n; k++)
                v += janas_u2f((uint32_t)w[(size_t)r * row + k] << 16) *
                     x[(size_t)t * n + k];
            out[t * 4 + r] = v;
        }
}

__attribute__((target("avx2,fma"))) static void
dot4x2_avx2(const uint16_t *w, size_t row, const float *x, uint32_t n,
            float out[8])
{
    dot4x2_body(w, row, x, n, out, 0);
}

__attribute__((target("avx2,fma"))) static void
dot4x2_ahead_avx2(const uint16_t *w, size_t row, const float *x, uint32_t n,
                  float out[8])
{
    dot4x2_body(w, row, x, n, out, row * sizeof(uint16_t) * 4);
}

__attribute__((target("avx2,fma"), always_inline)) static inline void
dot2x3_body(const uint16_t *w, size_t row, const float *x, uint32_t n,
            float out[6], size_t pf)
{
    __m256 acc[2][3];
#pragma GCC unroll 2
    for (int r = 0; r < 2; r++)
#pragma GCC unroll 3
        for (int t = 0; t < 3; t++)
            acc[r][t] = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 xv0 = _mm256_loadu_ps(x + i);
        __m256 xv1 = _mm256_loadu_ps(x + n + i);
        __m256 xv2 = _mm256_loadu_ps(x + 2 * (size_t)n + i);
#pragma GCC unroll 2
        for (int r = 0; r < 2; r++) {
            if (pf && (i & 31) == 0)
                _mm_prefetch((const char *)(w + (size_t)r * row + i) + pf,
                             _MM_HINT_T0);
            __m128i h = _mm_loadu_si128(
                (const __m128i *)(const void *)(w + (size_t)r * row + i));
            __m256 wf = _mm256_castsi256_ps(
                _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
            acc[r][0] = _mm256_fmadd_ps(wf, xv0, acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(wf, xv1, acc[r][1]);
            acc[r][2] = _mm256_fmadd_ps(wf, xv2, acc[r][2]);
        }
    }
#pragma GCC unroll 2
    for (int r = 0; r < 2; r++)
#pragma GCC unroll 3
        for (int t = 0; t < 3; t++) {
            __m128 s = _mm_add_ps(
                _mm256_castps256_ps128(acc[r][t]),
                _mm256_extractf128_ps(acc[r][t], 1));
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            s = _mm_add_ss(s, _mm_movehdup_ps(s));
            float v = _mm_cvtss_f32(s);
            for (uint32_t k = i; k < n; k++)
                v += janas_u2f((uint32_t)w[(size_t)r * row + k] << 16) *
                     x[(size_t)t * n + k];
            out[t * 2 + r] = v;
        }
}

__attribute__((target("avx2,fma"))) static void
dot2x3_avx2(const uint16_t *w, size_t row, const float *x, uint32_t n,
            float out[6])
{
    dot2x3_body(w, row, x, n, out, 0);
}

__attribute__((target("avx2,fma"))) static void
dot2x3_ahead_avx2(const uint16_t *w, size_t row, const float *x, uint32_t n,
                  float out[6])
{
    dot2x3_body(w, row, x, n, out, row * sizeof(uint16_t) * 2);
}

/* two rows against four tokens: eight chains, the weights of each row read
   once for all four; out[t * 2 + r], each the bits of dot_avx2 */
__attribute__((target("avx2,fma"), always_inline)) static inline void
dot2x4_body(const uint16_t *w, size_t row, const float *x, uint32_t n,
            float out[8], size_t pf)
{
    __m256 acc[2][4];
#pragma GCC unroll 2
    for (int r = 0; r < 2; r++)
#pragma GCC unroll 4
        for (int t = 0; t < 4; t++)
            acc[r][t] = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 xv[4];
#pragma GCC unroll 4
        for (int t = 0; t < 4; t++)
            xv[t] = _mm256_loadu_ps(x + (size_t)t * n + i);
#pragma GCC unroll 2
        for (int r = 0; r < 2; r++) {
            if (pf && (i & 31) == 0)
                _mm_prefetch((const char *)(w + (size_t)r * row + i) + pf,
                             _MM_HINT_T0);
            __m128i h = _mm_loadu_si128(
                (const __m128i *)(const void *)(w + (size_t)r * row + i));
            __m256 wf = _mm256_castsi256_ps(
                _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
#pragma GCC unroll 4
            for (int t = 0; t < 4; t++)
                acc[r][t] = _mm256_fmadd_ps(wf, xv[t], acc[r][t]);
        }
    }
#pragma GCC unroll 2
    for (int r = 0; r < 2; r++)
#pragma GCC unroll 4
        for (int t = 0; t < 4; t++) {
            __m128 s = _mm_add_ps(
                _mm256_castps256_ps128(acc[r][t]),
                _mm256_extractf128_ps(acc[r][t], 1));
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            s = _mm_add_ss(s, _mm_movehdup_ps(s));
            float v = _mm_cvtss_f32(s);
            for (uint32_t k = i; k < n; k++)
                v += janas_u2f((uint32_t)w[(size_t)r * row + k] << 16) *
                     x[(size_t)t * n + k];
            out[t * 2 + r] = v;
        }
}

__attribute__((target("avx2,fma"))) static void
dot2x4_pf_avx2(const uint16_t *w, size_t row, const float *x, uint32_t n,
               float out[8], size_t pf)
{
    dot2x4_body(w, row, x, n, out, pf);
}

/* one row against T tokens (T constant): the weight row read once for all
   of them, each token's accumulator and tail as dot_avx2 */
#define BF16_1T_BODY(T, NAME)                                                  \
    __attribute__((target("avx2,fma"), always_inline)) static inline void      \
        NAME(const uint16_t *w, const float *x, uint32_t n, size_t pf,        \
             float out[T])                                                     \
    {                                                                          \
        __m256 acc[T];                                                         \
        _Pragma("GCC unroll 9") for (int t = 0; t < T; t++) acc[t] =          \
            _mm256_setzero_ps();                                               \
        uint32_t i = 0;                                                        \
        for (; i + 8 <= n; i += 8) {                                           \
            if (pf && (i & 31) == 0)                                           \
                _mm_prefetch((const char *)(w + i) + pf, _MM_HINT_T0);         \
            __m128i h =                                                        \
                _mm_loadu_si128((const __m128i *)(const void *)(w + i));       \
            __m256 wf = _mm256_castsi256_ps(                                   \
                _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));              \
            _Pragma("GCC unroll 9") for (int t = 0; t < T; t++) acc[t] =      \
                _mm256_fmadd_ps(                                               \
                    wf, _mm256_loadu_ps(x + (size_t)t * n + i), acc[t]);       \
        }                                                                      \
        _Pragma("GCC unroll 9") for (int t = 0; t < T; t++)                    \
        {                                                                      \
            __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc[t]),              \
                                  _mm256_extractf128_ps(acc[t], 1));           \
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));                            \
            s = _mm_add_ss(s, _mm_movehdup_ps(s));                             \
            float v = _mm_cvtss_f32(s);                                        \
            for (uint32_t k = i; k < n; k++)                                   \
                v += janas_u2f((uint32_t)w[k] << 16) * x[(size_t)t * n + k];   \
            out[t] = v;                                                        \
        }                                                                      \
    }

#define BF16_1T_FN(T)                                                          \
    BF16_1T_BODY(T, bf16_1x##T##_body)                                         \
    __attribute__((target("avx2,fma"))) static void bf16_1x##T##_pf(           \
        const uint16_t *w, const float *x, uint32_t n, float out[T],           \
        size_t pf)                                                             \
    {                                                                          \
        bf16_1x##T##_body(w, x, n, pf, out);                                   \
    }

BF16_1T_FN(2)
BF16_1T_FN(3)
BF16_1T_FN(4)
BF16_1T_FN(5)
BF16_1T_FN(6)
BF16_1T_FN(7)
BF16_1T_FN(8)
BF16_1T_FN(9)
#undef BF16_1T_FN
#undef BF16_1T_BODY
#endif

void janas_bf16_dot4x2(const uint16_t *w, size_t row, const float *x,
                       uint32_t n, float out[8])
{
#if defined(__x86_64__)
    if (janas_bf16_lanes()) {
        if (row * sizeof(uint16_t) < SHORT_ROW_AHEAD)
            dot4x2_ahead_avx2(w, row, x, n, out);
        else
            dot4x2_avx2(w, row, x, n, out);
        return;
    }
#endif
    for (int t = 0; t < 2; t++)
        for (int r = 0; r < 4; r++)
            out[t * 4 + r] =
                janas_bf16_dot(w + (size_t)r * row, x + (size_t)t * n, n);
}

void janas_bf16_dot2x3(const uint16_t *w, size_t row, const float *x,
                       uint32_t n, float out[6])
{
#if defined(__x86_64__)
    if (janas_bf16_lanes()) {
        if (row * sizeof(uint16_t) < SHORT_ROW_AHEAD)
            dot2x3_ahead_avx2(w, row, x, n, out);
        else
            dot2x3_avx2(w, row, x, n, out);
        return;
    }
#endif
    for (int t = 0; t < 3; t++)
        for (int r = 0; r < 2; r++)
            out[t * 2 + r] =
                janas_bf16_dot(w + (size_t)r * row, x + (size_t)t * n, n);
}

void janas_bf16_rows_n(const uint16_t *w, size_t row, const float *x,
                       uint32_t cols, uint32_t nv, uint32_t rows, float *y,
                       size_t y_stride, float scale)
{
    if (!nv || !rows)
        return;
#if defined(__x86_64__)
    if (janas_bf16_lanes()) {
        size_t rb = row * sizeof(uint16_t);
        size_t pf = rb < SHORT_ROW_AHEAD ? SHORT_ROW_AHEAD : 0;
        uint32_t j = 0;
        while (j < nv) {
            uint32_t T = nv - j > 9 ? 9 : nv - j;
            const float *xg = x + (size_t)j * cols;
            uint32_t r = 0;
#define BF16_TAIL_1T(T)                                                        \
    for (; r < rows; r++) {                                                    \
        float o[T];                                                            \
        bf16_1x##T##_pf(w + (size_t)r * row, xg, cols, o, pf);                 \
        for (uint32_t t = 0; t < T; t++) {                                     \
            float v = o[t];                                                    \
            y[(size_t)(j + t) * y_stride + r] =                                \
                scale == 1.0f ? v : v * scale;                                 \
        }                                                                      \
    }
            switch (T) {
            case 1:
                for (; r + 4 <= rows; r += 4) {
                    float o[4];
                    if (pf)
                        dot4r_ahead_avx2(w + (size_t)r * row, row, xg, cols, o);
                    else
                        dot4r_avx2(w + (size_t)r * row, row, xg, cols, o);
                    for (uint32_t k = 0; k < 4; k++) {
                        float v = o[k];
                        y[(size_t)j * y_stride + r + k] =
                            scale == 1.0f ? v : v * scale;
                    }
                }
                for (; r < rows; r++) {
                    float v = janas_bf16_dot(w + (size_t)r * row, xg, cols);
                    y[(size_t)j * y_stride + r] = scale == 1.0f ? v : v * scale;
                }
                break;
            case 2:
                for (; r + 4 <= rows; r += 4) {
                    float o[8];
                    if (pf)
                        dot4x2_ahead_avx2(w + (size_t)r * row, row, xg, cols,
                                          o);
                    else
                        dot4x2_avx2(w + (size_t)r * row, row, xg, cols, o);
                    for (uint32_t t = 0; t < 2; t++)
                        for (uint32_t k = 0; k < 4; k++) {
                            float v = o[t * 4 + k];
                            y[(size_t)(j + t) * y_stride + r + k] =
                                scale == 1.0f ? v : v * scale;
                        }
                }
                BF16_TAIL_1T(2)
                break;
            case 3:
                for (; r + 2 <= rows; r += 2) {
                    float o[6];
                    if (pf)
                        dot2x3_ahead_avx2(w + (size_t)r * row, row, xg, cols,
                                          o);
                    else
                        dot2x3_avx2(w + (size_t)r * row, row, xg, cols, o);
                    for (uint32_t t = 0; t < 3; t++)
                        for (uint32_t k = 0; k < 2; k++) {
                            float v = o[t * 2 + k];
                            y[(size_t)(j + t) * y_stride + r + k] =
                                scale == 1.0f ? v : v * scale;
                        }
                }
                BF16_TAIL_1T(3)
                break;
            case 4:
                for (; r + 2 <= rows; r += 2) {
                    float o[8];
                    dot2x4_pf_avx2(w + (size_t)r * row, row, xg, cols, o, pf);
                    for (uint32_t t = 0; t < 4; t++)
                        for (uint32_t k = 0; k < 2; k++) {
                            float v = o[t * 2 + k];
                            y[(size_t)(j + t) * y_stride + r + k] =
                                scale == 1.0f ? v : v * scale;
                        }
                }
                BF16_TAIL_1T(4)
                break;
            case 5:
                BF16_TAIL_1T(5)
                break;
            case 6:
                BF16_TAIL_1T(6)
                break;
            case 7:
                BF16_TAIL_1T(7)
                break;
            case 8:
                BF16_TAIL_1T(8)
                break;
            default:
                BF16_TAIL_1T(9)
                break;
            }
#undef BF16_TAIL_1T
            j += T;
        }
        return;
    }
#endif
    for (uint32_t t = 0; t < nv; t++)
        for (uint32_t r = 0; r < rows; r++) {
            float v = janas_bf16_dot(w + (size_t)r * row,
                                     x + (size_t)t * cols, cols);
            y[(size_t)t * y_stride + r] = scale == 1.0f ? v : v * scale;
        }
}

/* one row of Q8_0 weights against a group of up to seven tokens */
#if defined(__x86_64__)
#define Q8W_1N_BODY(N, NAME)                                                   \
    __attribute__((target("avx2,fma,f16c"), always_inline)) static inline void \
        NAME(const uint8_t *w, const float *x, uint32_t n, float *out,         \
             size_t pf)                                                        \
    {                                                                          \
        __m256 acc[N], bs[N];                                                  \
        _Pragma("GCC unroll 7") for (int t = 0; t < N; t++) acc[t] =          \
            _mm256_setzero_ps();                                               \
        for (uint32_t b = 0; b < n / 32; b++) {                                \
            if (pf && (b & 1) == 0)                                            \
                _mm_prefetch(                                                  \
                    (const char *)(w + (size_t)b * Q8W_BLOCK) + pf,            \
                    _MM_HINT_T0);                                              \
            uint16_t h;                                                        \
            memcpy(&h, w + (size_t)b * Q8W_BLOCK, 2);                          \
            __m256 d = _mm256_set1_ps(_cvtsh_ss(h));                           \
            _Pragma("GCC unroll 7") for (int t = 0; t < N; t++) bs[t] =       \
                _mm256_setzero_ps();                                           \
            for (int g = 0; g < 4; g++) {                                      \
                __m128i q8 = _mm_loadl_epi64((const __m128i *)(const void *)(  \
                    w + (size_t)b * Q8W_BLOCK + 2 + 8 * g));                   \
                __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));      \
                _Pragma("GCC unroll 7") for (int t = 0; t < N; t++) bs[t] =   \
                    _mm256_fmadd_ps(                                           \
                        qf,                                                    \
                        _mm256_loadu_ps(x + (size_t)t * n + 32 * b + 8 * g),   \
                        bs[t]);                                                \
            }                                                                  \
            _Pragma("GCC unroll 7") for (int t = 0; t < N; t++) acc[t] =      \
                _mm256_fmadd_ps(bs[t], d, acc[t]);                             \
        }                                                                      \
        _Pragma("GCC unroll 7") for (int t = 0; t < N; t++) out[t] =          \
            hsum_avx2(acc[t]);                                                 \
    }

#define Q8W_1N_FN(N)                                                           \
    Q8W_1N_BODY(N, q8w_row1x##N##_body)                                        \
    __attribute__((target("avx2,fma,f16c"))) static void q8w_row1x##N(         \
        const uint8_t *w, const float *x, uint32_t n, float *out, size_t pf)   \
    {                                                                          \
        q8w_row1x##N##_body(w, x, n, out, pf);                                 \
    }

Q8W_1N_FN(2)
Q8W_1N_FN(3)
Q8W_1N_FN(4)
Q8W_1N_FN(5)
Q8W_1N_FN(6)
Q8W_1N_FN(7)
#undef Q8W_1N_FN
#undef Q8W_1N_BODY
#endif

void janas_q8w_rows_n(const uint8_t *w, size_t row_bytes, const float *x,
                      uint32_t cols, uint32_t nv, uint32_t rows, float *y,
                      size_t y_stride, float scale)
{
    if (!nv || !rows)
        return;
#if defined(__x86_64__)
    if (q8w_lanes()) {
        size_t pf = row_bytes < SHORT_ROW_AHEAD ? SHORT_ROW_AHEAD : 0;
        for (uint32_t r = 0; r < rows; r++) {
            const uint8_t *rw = w + (size_t)r * row_bytes;
            uint32_t j = 0;
            while (j < nv) {
                uint32_t rem = nv - j, g;
                if (rem <= 7)
                    g = rem;
                else if (rem <= 9)
                    g = 4;
                else
                    g = 7;
                const float *xg = x + (size_t)j * cols;
                float o[7];
                switch (g) {
                case 1:
                    q8w_1x1(rw, xg, cols, o);
                    break;
                case 2:
                    q8w_row1x2(rw, xg, cols, o, pf);
                    break;
                case 3:
                    q8w_row1x3(rw, xg, cols, o, pf);
                    break;
                case 4:
                    q8w_row1x4(rw, xg, cols, o, pf);
                    break;
                case 5:
                    q8w_row1x5(rw, xg, cols, o, pf);
                    break;
                case 6:
                    q8w_row1x6(rw, xg, cols, o, pf);
                    break;
                default:
                    q8w_row1x7(rw, xg, cols, o, pf);
                    break;
                }
                for (uint32_t t = 0; t < g; t++) {
                    float v = o[t];
                    y[(size_t)(j + t) * y_stride + r] =
                        scale == 1.0f ? v : v * scale;
                }
                j += g;
            }
        }
        return;
    }
#endif
    for (uint32_t t = 0; t < nv; t++)
        for (uint32_t r = 0; r < rows; r++) {
            float v = q8w_dot_ref(w + (size_t)r * row_bytes,
                                  x + (size_t)t * cols, cols);
            y[(size_t)t * y_stride + r] = scale == 1.0f ? v : v * scale;
        }
}
