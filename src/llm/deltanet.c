/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * deltanet.c - Gated DeltaNet step (see deltanet.h).
 */
#include "deltanet.h"

#include <math.h>

#include "quant.h"

#if defined(__x86_64__)
#include <immintrin.h>
#endif

void janas_gdn_step_ref(float *M, const float *q, const float *k,
                        const float *v, float decay, float beta, float scale,
                        float *o, size_t dim, size_t rows)
{
    for (size_t j = 0; j < rows; j++) {
        float *r = M + j * dim, sk = 0.0f, sq = 0.0f;
        for (size_t i = 0; i < dim; i++) {
            r[i] *= decay;
            sk += r[i] * k[i];
        }
        float d = (v[j] - sk) * beta;
        for (size_t i = 0; i < dim; i++) {
            r[i] += d * k[i];
            sq += r[i] * q[i];
        }
        o[j] = sq * scale;
    }
}

#if defined(__x86_64__)
__attribute__((target("avx2,fma"))) static inline float hsum(__m256 a)
{
    __m128 s =
        _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

/*
 * Row by row: the row is decayed and dotted with k in the same loop, then
 * updated and dotted with q; it is read and written once per step.
 */
__attribute__((target("avx2,fma"))) static void
gdn_step_avx2(float *M, const float *q, const float *k, const float *v,
              float decay, float beta, float scale, float *o, size_t dim,
              size_t rows)
{
    __m256 vd = _mm256_set1_ps(decay);
    /* two rows side by side: the same operations and order per row, their
       chains and the shared k/q loads overlapping */
    for (size_t j = 0; j < rows; j += 2) {
        size_t nr = rows - j < 2 ? rows - j : 2;
        float *r[2] = {M + j * dim, M + (j + 1) * dim};
        __m256 a0[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
        __m256 a1[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
        size_t i = 0;
        for (; i + 16 <= dim; i += 16) {
            __m256 kv0 = _mm256_loadu_ps(k + i), kv1 = _mm256_loadu_ps(k + i + 8);
            _Pragma("GCC unroll 2") for (size_t rr = 0; rr < 2; rr++) {
                if (rr >= nr)
                    continue;
                __m256 x0 = _mm256_mul_ps(_mm256_loadu_ps(r[rr] + i), vd);
                __m256 x1 = _mm256_mul_ps(_mm256_loadu_ps(r[rr] + i + 8), vd);
                _mm256_storeu_ps(r[rr] + i, x0);
                _mm256_storeu_ps(r[rr] + i + 8, x1);
                a0[rr] = _mm256_fmadd_ps(x0, kv0, a0[rr]);
                a1[rr] = _mm256_fmadd_ps(x1, kv1, a1[rr]);
            }
        }
        for (; i < dim; i += 8) {
            __m256 kv0 = _mm256_loadu_ps(k + i);
            _Pragma("GCC unroll 2") for (size_t rr = 0; rr < 2; rr++) {
                if (rr >= nr)
                    continue;
                __m256 x0 = _mm256_mul_ps(_mm256_loadu_ps(r[rr] + i), vd);
                _mm256_storeu_ps(r[rr] + i, x0);
                a0[rr] = _mm256_fmadd_ps(x0, kv0, a0[rr]);
            }
        }
        __m256 vdl[2];
        _Pragma("GCC unroll 2") for (size_t rr = 0; rr < 2; rr++) {
            if (rr >= nr)
                continue;
            float d =
                (v[j + rr] - hsum(_mm256_add_ps(a0[rr], a1[rr]))) * beta;
            vdl[rr] = _mm256_set1_ps(d);
            a0[rr] = _mm256_setzero_ps();
            a1[rr] = _mm256_setzero_ps();
        }
        for (i = 0; i + 16 <= dim; i += 16) {
            __m256 kv0 = _mm256_loadu_ps(k + i), kv1 = _mm256_loadu_ps(k + i + 8);
            __m256 qv0 = _mm256_loadu_ps(q + i), qv1 = _mm256_loadu_ps(q + i + 8);
            _Pragma("GCC unroll 2") for (size_t rr = 0; rr < 2; rr++) {
                if (rr >= nr)
                    continue;
                __m256 x0 = _mm256_fmadd_ps(vdl[rr], kv0,
                                            _mm256_loadu_ps(r[rr] + i));
                __m256 x1 = _mm256_fmadd_ps(vdl[rr], kv1,
                                            _mm256_loadu_ps(r[rr] + i + 8));
                _mm256_storeu_ps(r[rr] + i, x0);
                _mm256_storeu_ps(r[rr] + i + 8, x1);
                a0[rr] = _mm256_fmadd_ps(x0, qv0, a0[rr]);
                a1[rr] = _mm256_fmadd_ps(x1, qv1, a1[rr]);
            }
        }
        for (; i < dim; i += 8) {
            __m256 kv0 = _mm256_loadu_ps(k + i), qv0 = _mm256_loadu_ps(q + i);
            _Pragma("GCC unroll 2") for (size_t rr = 0; rr < 2; rr++) {
                if (rr >= nr)
                    continue;
                __m256 x0 = _mm256_fmadd_ps(vdl[rr], kv0,
                                            _mm256_loadu_ps(r[rr] + i));
                _mm256_storeu_ps(r[rr] + i, x0);
                a0[rr] = _mm256_fmadd_ps(x0, qv0, a0[rr]);
            }
        }
        _Pragma("GCC unroll 2") for (size_t rr = 0; rr < 2; rr++) {
            if (rr >= nr)
                continue;
            o[j + rr] = hsum(_mm256_add_ps(a0[rr], a1[rr])) * scale;
        }
    }
}
#endif

static void gdn_step_h_ref(uint16_t *M, const float *q, const float *k,
                           const float *v, float decay, float beta, float scale,
                           float *o, size_t dim, size_t rows)
{
    float r[256];
    for (size_t j = 0; j < rows; j++) {
        uint16_t *m = M + j * dim;
        float sk = 0.0f, sq = 0.0f;
        for (size_t i = 0; i < dim; i++) {
            r[i] = janas_fp16_to_fp32(m[i]) * decay;
            sk += r[i] * k[i];
        }
        float d = (v[j] - sk) * beta;
        for (size_t i = 0; i < dim; i++) {
            r[i] += d * k[i];
            sq += r[i] * q[i];
            m[i] = janas_fp32_to_fp16(r[i]);
        }
        o[j] = sq * scale;
    }
}

#if defined(__x86_64__)
__attribute__((target("avx2,fma,f16c"))) static void
gdn_step_h_avx2(uint16_t *M, const float *q, const float *k, const float *v,
                float decay, float beta, float scale, float *o, size_t dim,
                size_t rows)
{
    __m256 vd = _mm256_set1_ps(decay);
    float r[2][256];
    for (size_t j = 0; j < rows; j += 2) {
        size_t nr = rows - j < 2 ? rows - j : 2;
        uint16_t *m[2] = {M + j * dim, M + (j + 1) * dim};
        __m256 a0[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
        __m256 a1[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
        size_t i = 0;
        for (; i + 16 <= dim; i += 16) {
            __m256 kv0 = _mm256_loadu_ps(k + i), kv1 = _mm256_loadu_ps(k + i + 8);
            _Pragma("GCC unroll 2") for (size_t rr = 0; rr < 2; rr++) {
                if (rr >= nr)
                    continue;
                __m256 x0 = _mm256_mul_ps(
                    _mm256_cvtph_ps(
                        _mm_loadu_si128((const __m128i *)(m[rr] + i))),
                    vd);
                __m256 x1 = _mm256_mul_ps(
                    _mm256_cvtph_ps(
                        _mm_loadu_si128((const __m128i *)(m[rr] + i + 8))),
                    vd);
                _mm256_storeu_ps(r[rr] + i, x0);
                _mm256_storeu_ps(r[rr] + i + 8, x1);
                a0[rr] = _mm256_fmadd_ps(x0, kv0, a0[rr]);
                a1[rr] = _mm256_fmadd_ps(x1, kv1, a1[rr]);
            }
        }
        for (; i < dim; i += 8) {
            __m256 kv0 = _mm256_loadu_ps(k + i);
            _Pragma("GCC unroll 2") for (size_t rr = 0; rr < 2; rr++) {
                if (rr >= nr)
                    continue;
                __m256 x0 = _mm256_mul_ps(
                    _mm256_cvtph_ps(
                        _mm_loadu_si128((const __m128i *)(m[rr] + i))),
                    vd);
                _mm256_storeu_ps(r[rr] + i, x0);
                a0[rr] = _mm256_fmadd_ps(x0, kv0, a0[rr]);
            }
        }
        __m256 vdl[2];
        _Pragma("GCC unroll 2") for (size_t rr = 0; rr < 2; rr++) {
            if (rr >= nr)
                continue;
            float d =
                (v[j + rr] - hsum(_mm256_add_ps(a0[rr], a1[rr]))) * beta;
            vdl[rr] = _mm256_set1_ps(d);
            a0[rr] = _mm256_setzero_ps();
            a1[rr] = _mm256_setzero_ps();
        }
        for (i = 0; i + 16 <= dim; i += 16) {
            __m256 kv0 = _mm256_loadu_ps(k + i), kv1 = _mm256_loadu_ps(k + i + 8);
            __m256 qv0 = _mm256_loadu_ps(q + i), qv1 = _mm256_loadu_ps(q + i + 8);
            _Pragma("GCC unroll 2") for (size_t rr = 0; rr < 2; rr++) {
                if (rr >= nr)
                    continue;
                __m256 x0 = _mm256_fmadd_ps(vdl[rr], kv0,
                                            _mm256_loadu_ps(r[rr] + i));
                __m256 x1 = _mm256_fmadd_ps(vdl[rr], kv1,
                                            _mm256_loadu_ps(r[rr] + i + 8));
                _mm_storeu_si128((__m128i *)(m[rr] + i),
                                 _mm256_cvtps_ph(x0, 0));
                _mm_storeu_si128((__m128i *)(m[rr] + i + 8),
                                 _mm256_cvtps_ph(x1, 0));
                a0[rr] = _mm256_fmadd_ps(x0, qv0, a0[rr]);
                a1[rr] = _mm256_fmadd_ps(x1, qv1, a1[rr]);
            }
        }
        for (; i < dim; i += 8) {
            __m256 kv0 = _mm256_loadu_ps(k + i), qv0 = _mm256_loadu_ps(q + i);
            _Pragma("GCC unroll 2") for (size_t rr = 0; rr < 2; rr++) {
                if (rr >= nr)
                    continue;
                __m256 x0 = _mm256_fmadd_ps(vdl[rr], kv0,
                                            _mm256_loadu_ps(r[rr] + i));
                _mm_storeu_si128((__m128i *)(m[rr] + i),
                                 _mm256_cvtps_ph(x0, 0));
                a0[rr] = _mm256_fmadd_ps(x0, qv0, a0[rr]);
            }
        }
        _Pragma("GCC unroll 2") for (size_t rr = 0; rr < 2; rr++) {
            if (rr >= nr)
                continue;
            o[j + rr] = hsum(_mm256_add_ps(a0[rr], a1[rr])) * scale;
        }
    }
}
#endif

static int use_avx2, use_f16c __attribute__((unused)); /* x86's alone */

__attribute__((constructor)) static void gdn_init(void)
{
#if defined(__x86_64__)
    __builtin_cpu_init();
    use_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    use_f16c = __builtin_cpu_supports("f16c");
#endif
}

void janas_gdn_step(float *M, const float *q, const float *k, const float *v,
                    float decay, float beta, float scale, float *o, size_t dim,
                    size_t rows)
{
#if defined(__x86_64__)
    if (use_avx2) {
        gdn_step_avx2(M, q, k, v, decay, beta, scale, o, dim, rows);
        return;
    }
#endif
    janas_gdn_step_ref(M, q, k, v, decay, beta, scale, o, dim, rows);
}

void janas_gdn_step_h(uint16_t *M, const float *q, const float *k,
                      const float *v, float decay, float beta, float scale,
                      float *o, size_t dim, size_t rows)
{
#if defined(__x86_64__)
    if (use_avx2 && use_f16c) {
        gdn_step_h_avx2(M, q, k, v, decay, beta, scale, o, dim, rows);
        return;
    }
#endif
    gdn_step_h_ref(M, q, k, v, decay, beta, scale, o, dim, rows);
}

const char *janas_gdn_kernel_name(void)
{
    return use_avx2 ? "avx2" : "ref";
}
