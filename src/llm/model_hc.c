/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_hc.c - Qwen3.8-Flash-Next (qwen4exp): the residual in several
 * streams (hyper-connections) and the n-gram embeddings.
 *
 * The residual is hc_n vectors of d_model (four), not one. Before each
 * sublayer - the token mixer, DeltaNet or attention, and the feed-forward -
 * a mix makes its input in place of a norm: every stream normalized with
 * weights of its own, then a gate of low rank over all of them, gate =
 * up(silu(down(streams) / hc_n)), and the input is the mean over the
 * streams of each one times sigmoid(its gate); beside it inject = W
 * streams, hc_n numbers. After the sublayer every stream gets its output
 * times 2 sigmoid(inject / hc_n), a weight centred on 1: a zero inject is
 * the plain residual. The last mix, without inject, is the output norm.
 *
 * The n-gram embeddings (the file's "ple", at layer 1, before its mix):
 * each token's context - itself and the ng_len - 1 tokens before it, an EOS
 * or the start of the sequence cutting it, what lies before reading as EOS
 * - hashed for each length from 2 up into ng_per rows of one table of
 * ng_dim numbers each (16 rows of 160, d_model, a token: 51 billion numbers
 * in the table, read a row at a time from the file). Their concatenation e
 * gives a key per stream and one value: stream c's gate is
 * sigmoid(signed sqrt(norm(key_c) . norm(stream_c) / sqrt(d_model))), and
 * the stream gets value times its gate, plus the silu of a causal conv over
 * that normalized - kernel ng_kernel, dilated by ng_len: positions p, p - 3,
 * p - 6, p - 9, the conv's inputs of earlier positions kept in a ring.
 *
 * What is computed is llama.cpp's src/models/qwen4exp.cpp (build_hc_mix,
 * build_hc_combine, build_ple, llm_graph_input_ple), the reference the
 * logits are compared against; its bf16 matrices meet their inputs rounded
 * to bf16, as there.
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/io_chunk.h"
#include "common/aligned.h"
#include "matvec.h"
#include "vmath.h"

#include "bf16.h"
#include "lamq.h"
#include "model_impl.h"

/* ------------------------------------------------------------------ load */

static int meta_u32(struct janas_llm_model *m, const char *suffix, uint32_t *v)
{
    char key[128];
    snprintf(key, sizeof(key), "%.32s.%s", m->j.h.arch, suffix);
    return janas_jns_meta_u32(&m->j, key, v);
}

/* Element i of an integer array of the architecture's metadata. */
static int meta_at(struct janas_llm_model *m, const char *suffix, uint64_t i,
                   uint64_t *v, uint64_t *count)
{
    char key[128];
    snprintf(key, sizeof(key), "%.32s.%s", m->j.h.arch, suffix);
    return janas_jns_meta_uint_at(&m->j, key, i, v, count);
}

/* A tensor of file j of type type (0 f32, 1 f16, 30 bf16, -1 any the
   products read, -2 any float: f32, f16, bf16) and shape d0 x d1 (d1 0:
   one dimension). */
static const struct janas_jns_tensor *tensor_of(const struct janas_jns *j,
                                                const char *name, int type,
                                                uint64_t d0, uint64_t d1,
                                                char *err, size_t err_len)
{
    const struct janas_jns_tensor *t = janas_jns_tensor(j, name);
    int ok = t && t->dims[0] == d0 && (d1 ? t->dims[1] == d1 : t->n_dims == 1);
    if (ok && type >= 0)
        ok = t->type == (uint32_t)type;
    else if (ok && type == -2)
        ok = t->type == 0 || t->type == 1 || t->type == 30;
    else if (ok)
        ok = t->type == 30 || t->type == JANAS_LAMQ ||
             janas_qtype_block_size((int)t->type) != 0;
    if (!ok)
        snprintf(err, err_len, "tensor %s missing or unexpected", name);
    return ok ? t : NULL;
}

/* LookAtMyQuant's n-gram table (lamq.h): its header, signs, buckets of
   the rows and their prefix counts read into memory, checked; its rows
   stay on the disk */
static int ngl_open(struct janas_llm_model *m, const struct janas_jns_tensor *t)
{
    struct janas_lamq_ple *h = malloc(sizeof(*h));
    if (!h || t->bytes < sizeof(*h) ||
        janas_jns_pread(&m->j, h, sizeof(*h), t->offset) != 0 ||
        h->magic != LAMQ_MAGIC || h->width != m->ng_dim ||
        h->n_rows != t->dims[1] || h->n_buckets == 0 ||
        h->n_buckets > LAMQ_PLE_MAX || h->block_rows != 4096 ||
        h->n_blk != (h->n_rows + 4095) / 4096 || h->total_bytes != t->bytes ||
        h->data_off > t->bytes) {
        free(h);
        return -1;
    }
    size_t ns = (size_t)h->n_buckets * h->width / 8,
           np = (size_t)h->n_blk * h->n_buckets * sizeof(uint32_t);
    for (uint32_t k = 0; k < h->n_buckets; k++)
        if (h->byte_off[k] > t->bytes - h->data_off) {
            free(h);
            return -1;
        }
    m->ngl_sin = malloc(ns);
    m->ngl_bucket = malloc(h->n_rows);
    m->ngl_prefix = malloc(np);
    if (!m->ngl_sin || !m->ngl_bucket || !m->ngl_prefix ||
        h->s_in_off + ns > t->bytes ||
        h->bucket_id_off + h->n_rows > t->bytes ||
        h->prefix_off + np > t->bytes ||
        janas_jns_pread(&m->j, m->ngl_sin, ns, t->offset + h->s_in_off) != 0 ||
        janas_jns_pread(&m->j, m->ngl_bucket, h->n_rows,
                        t->offset + h->bucket_id_off) != 0 ||
        janas_jns_pread(&m->j, m->ngl_prefix, np, t->offset + h->prefix_off) !=
            0) {
        free(h);
        return -1;
    }
    for (uint32_t r = 0; r < h->n_rows; r++)
        if (m->ngl_bucket[r] >= h->n_buckets) {
            free(h);
            return -1;
        }
    m->ngl = h;
    return 0;
}

/* ... of the main model's file */
static const struct janas_jns_tensor *tensor(struct janas_llm_model *m,
                                             const char *name, int type,
                                             uint64_t d0, uint64_t d1,
                                             char *err, size_t err_len)
{
    return tensor_of(&m->j, name, type, d0, d1, err, err_len);
}

int janas_m_hc_load(struct janas_llm_model *m, char *err, size_t err_len)
{
    uint32_t dm = m->d_model;
    m->ng_layer = m->n_layer;
    if (meta_u32(m, "hyper_connection.count", &m->hc_n) ||
        meta_u32(m, "hyper_connection.low_rank", &m->hc_rank) || m->hc_n < 2 ||
        m->hc_n > 16 || m->hc_rank == 0 ||
        /* the low rank's inputs are quantized into hc_q, made for the
           streams' width: a wider rank wrote past it */
        m->hc_rank > m->hc_n * dm) {
        snprintf(err, err_len, "hyper-connections: inconsistent counts");
        return -1;
    }
    uint32_t hd = m->hc_n * dm;
    if (!(m->hco_norm =
              tensor(m, "output_hc_norm.weight", 0, hd, 0, err, err_len)) ||
        !(m->hco_down = tensor(m, "output_hc_down.weight", -1, hd, m->hc_rank,
                               err, err_len)) ||
        !(m->hco_up = tensor(m, "output_hc_up.weight", -1, m->hc_rank, hd, err,
                             err_len)))
        return -1;
    /* the n-gram embeddings: one layer, as llama.cpp reads them */
    uint64_t v, count = 0;
    if (meta_at(m, "ple.layers", 0, &v, &count) != 0)
        return 0; /* none */
    if (count != 1 || v >= m->n_layer ||
        meta_u32(m, "ple.ngram_size", &m->ng_len) ||
        meta_u32(m, "ple.heads_per_ngram", &m->ng_per) ||
        meta_u32(m, "ple.conv_kernel", &m->ng_kernel) ||
        meta_u32(m, "embedding_length_per_layer_input", &m->ng_dim) ||
        m->ng_len < 2 || m->ng_len > JANAS_NG_MAX_LEN || m->ng_per == 0 ||
        /* in 64 bits: 0x80000001 heads wrapped to 2 and passed */
        (uint64_t)(m->ng_len - 1) * m->ng_per > JANAS_NG_MAX_HEADS ||
        m->ng_kernel == 0 || m->ng_kernel > 8 ||
        (uint64_t)(m->ng_len - 1) * m->ng_per * m->ng_dim != dm) {
        snprintf(err, err_len, "n-gram embeddings: inconsistent sizes");
        return -1;
    }
    m->ng_layer = (uint32_t)v;
    uint32_t eos;
    if (meta_u32(m, "ple.eos_token_id", &eos)) {
        snprintf(err, err_len, "n-gram embeddings: no EOS");
        return -1;
    }
    m->ng_eos = (int32_t)eos;
    uint32_t heads = (m->ng_len - 1) * m->ng_per;
    uint64_t rows = 0;
    for (uint32_t i = 0; i < m->ng_len; i++)
        if (meta_at(m, "ple.layer_multipliers", i, &m->ng_mult[i], NULL)) {
            snprintf(err, err_len, "n-gram embeddings: multipliers");
            return -1;
        }
    for (uint32_t h = 0; h < heads; h++) {
        uint64_t off, size;
        if (meta_at(m, "ple.head_offsets", h, &off, NULL) ||
            meta_at(m, "ple.head_vocab_sizes", h, &size, NULL) || size == 0 ||
            off + size > INT32_MAX) {
            snprintf(err, err_len, "n-gram embeddings: head ranges");
            return -1;
        }
        m->ng_off[h] = (uint32_t)off;
        m->ng_vocab[h] = (uint32_t)size;
        if (off + size > rows)
            rows = off + size;
    }
    const struct janas_jns_tensor *t =
        janas_jns_tensor(&m->j, "per_layer_token_embd.weight");
    if (t && t->type == JANAS_LAMQ_PLE) {
        if (t->dims[0] != m->ng_dim || t->dims[1] < rows ||
            ngl_open(m, t) != 0) {
            snprintf(err, err_len,
                     "tensor per_layer_token_embd.weight: a LookAtMyQuant "
                     "table not read");
            return -1;
        }
        m->ng_tab = t;
        m->ple_tok = t; /* its rows read where they are */
        return 0;
    }
    if (!t || t->dims[0] != m->ng_dim || t->dims[1] < rows ||
        janas_qtype_row_bytes((int)t->type, m->ng_dim) == 0 ||
        janas_qtype_row_bytes((int)t->type, m->ng_dim) * t->dims[1] !=
            t->bytes) {
        snprintf(err, err_len,
                 "tensor per_layer_token_embd.weight missing or "
                 "unexpected");
        return -1;
    }
    m->ng_tab = t;
    /* the table is read a row at a time where it is (model_load.c), or
       mapped read-only for the CPU decode's row reads */
    m->ple_tok = t;
    m->ng_rows = NULL;
    if (janas_jns_map_tensor(&m->j, t, &m->ng_map) == 0)
        m->ng_rows = m->ng_map.ptr;
    return 0;
}

int janas_m_hc_layer_load(struct janas_llm_model *m, const struct janas_jns *j,
                          uint32_t l, struct layer *ly, char *err,
                          size_t err_len)
{
    uint32_t dm = m->d_model, hd = m->hc_n * dm;
    static const char *const part[2] = {"attn", "ffn"};
    char name[64];
    /* the mixes' matrices bf16 (the trunk's) or quantized (unsloth's MTP
       block: Q4_K, Q5_0, Q6_K) */
    for (int p = 0; p < 2; p++) {
        snprintf(name, sizeof(name), "blk.%u.hc_%s_norm.weight", l, part[p]);
        if (!(ly->hc_norm[p] = tensor_of(j, name, 0, hd, 0, err, err_len)))
            return -1;
        snprintf(name, sizeof(name), "blk.%u.hc_%s_down.weight", l, part[p]);
        if (!(ly->hc_down[p] =
                  tensor_of(j, name, -1, hd, m->hc_rank, err, err_len)))
            return -1;
        snprintf(name, sizeof(name), "blk.%u.hc_%s_up.weight", l, part[p]);
        if (!(ly->hc_up[p] =
                  tensor_of(j, name, -1, m->hc_rank, hd, err, err_len)))
            return -1;
        snprintf(name, sizeof(name), "blk.%u.hc_%s_inject.weight", l, part[p]);
        if (!(ly->hc_inject[p] =
                  tensor_of(j, name, -1, hd, m->hc_n, err, err_len)))
            return -1;
    }
    /* the n-gram layer is the trunk's */
    if (j != &m->j || l != m->ng_layer)
        return 0;
    if (!ly->rec) {
        /* llama.cpp keeps the conv's history in the recurrent state */
        snprintf(err, err_len, "n-gram embeddings on an attention layer");
        return -1;
    }
    const struct janas_jns_tensor *conv;
    uint32_t ed = (m->ng_len - 1) * m->ng_per * m->ng_dim; /* = dm */
#define NG(field, suffix, type, d0, d1)                                        \
    snprintf(name, sizeof(name), "blk.%u." suffix, l);                         \
    if (!(field = tensor(m, name, type, d0, d1, err, err_len)))                \
        return -1;
    NG(ly->ng_key, "ple_key.weight", -1, ed, hd)
    NG(ly->ng_value, "ple_value.weight", -1, ed, dm)
    NG(ly->ng_nkey, "ple_norm_key.weight", 0, hd, 0)
    NG(ly->ng_nquery, "ple_norm_query.weight", 0, hd, 0)
    NG(ly->ng_nconv, "ple_norm_conv.weight", 0, hd, 0)
    NG(conv, "ple_conv1d.weight", -2, m->ng_kernel, hd)
#undef NG
    size_t nw = (size_t)m->ng_kernel * hd;
    if (!(ly->ng_conv = malloc(nw * sizeof(float)))) {
        snprintf(err, err_len, "out of memory");
        return -1;
    }
    /* channel c's taps k at c * kernel + k in the file, as f32 */
    const uint16_t *h16 = data(m, conv);
    for (size_t i = 0; i < nw; i++)
        ly->ng_conv[i] = conv->type == 0   ? f32(m, conv)[i]
                         : conv->type == 1 ? janas_fp16_to_fp32(h16[i])
                                           : janas_u2f((uint32_t)h16[i] << 16);
    return 0;
}

/* ------------------------------------------------- blockspec CPU copies */

struct sd_item {
    const struct janas_jns_tensor *src;
    const struct janas_jns_tensor **slot;
};

static int sd_add(struct sd_item *items, uint32_t *n, uint32_t cap,
                  const struct janas_jns_tensor *src,
                  const struct janas_jns_tensor **slot)
{
    if (!src || !slot || src->n_dims < 2 ||
        src->type == JANAS_BSQ4_DENSE)
        return 0;
    const uint64_t cols = src->dims[0], rows = src->dims[1];
    if (rows == 0 || cols == 0 || cols % 256 != 0)
        return 0;
    if (src->type == 30) {
        if (src->bytes != cols * rows * 2)
            return 0;
    } else {
        size_t rb = janas_qtype_row_bytes((int)src->type, cols);
        if (!rb || (uint64_t)rb * rows != src->bytes)
            return 0;
    }
    if (*n >= cap)
        return 0;
    items[*n] = (struct sd_item){.src = src, .slot = slot};
    (*n)++;
    return 1;
}

static void sd_dequant_row(const struct janas_jns_tensor *t,
                           const uint8_t *row, float *f, uint64_t cols)
{
    if (t->type == 30) {
        const uint16_t *h = (const uint16_t *)row;
        for (uint64_t i = 0; i < cols; i++)
            f[i] = janas_u2f((uint32_t)h[i] << 16);
        return;
    }
    janas_dequantize((int)t->type, row, f, cols);
}

/* Blockspec decode's dense formats: the stream mixes (down+inject and up),
   the output mix, the MTP block's mixes and the n-gram key/value matrices
   are copied to BSQ4Dense for the CPU path, the source-format tensors stay
   for the GPU token path and the NPU. Returns 0 or -1. */
int janas_m_hc_cpu_dense(struct janas_llm_model *m, char *err, size_t err_len)
{
    const char *e = getenv("JANAS_CPU_DENSE");
    if (e && atoi(e) == 0)
        return 0;
    uint32_t cap = m->n_layer * 6 + 16, n = 0;
    struct sd_item *items = calloc(cap, sizeof(*items));
    if (!items) {
        snprintf(err, err_len, "out of memory for the CPU dense copies");
        return -1;
    }
    for (uint32_t l = 0; l < m->n_layer; l++) {
        struct layer *ly = &m->layers[l];
        for (int p = 0; p < 2; p++) {
            sd_add(items, &n, cap, ly->hc_down[p], &ly->cpu_hc_down[p]);
            sd_add(items, &n, cap, ly->hc_inject[p], &ly->cpu_hc_inject[p]);
            sd_add(items, &n, cap, ly->hc_up[p], &ly->cpu_hc_up[p]);
        }
        if (l == m->ng_layer) {
            sd_add(items, &n, cap, ly->ng_key, &ly->cpu_ng_key);
            sd_add(items, &n, cap, ly->ng_value, &ly->cpu_ng_value);
        }
    }
    if (m->mtp) {
        struct layer *ly = &m->mtp_layer;
        for (int p = 0; p < 2; p++) {
            sd_add(items, &n, cap, ly->hc_down[p], &ly->cpu_hc_down[p]);
            sd_add(items, &n, cap, ly->hc_inject[p], &ly->cpu_hc_inject[p]);
            sd_add(items, &n, cap, ly->hc_up[p], &ly->cpu_hc_up[p]);
        }
        sd_add(items, &n, cap, m->mtp_hco_down, &m->cpu_mtp_hco_down);
        sd_add(items, &n, cap, m->mtp_hco_up, &m->cpu_mtp_hco_up);
    }
    sd_add(items, &n, cap, m->hco_down, &m->cpu_hco_down);
    sd_add(items, &n, cap, m->hco_up, &m->cpu_hco_up);
    if (n == 0) {
        free(items);
        return 0;
    }
    uint64_t total = 0;
    for (uint32_t i = 0; i < n; i++) {
        const struct janas_jns_tensor *s = items[i].src;
        total += s->dims[1] * (s->dims[0] / 256) * 160;
    }
    m->cpu_dense = janas_aligned_alloc(64, total ? total : 64);
    m->cpu_dense_t = calloc(n, sizeof(*m->cpu_dense_t));
    if (!m->cpu_dense || !m->cpu_dense_t) {
        free(items);
        snprintf(err, err_len, "out of memory for the CPU dense copies");
        return -1;
    }
    m->cpu_dense_bytes = total;
    uint64_t cursor = 0;
    uint32_t k = 0;
    for (uint32_t i = 0; i < n; i++) {
        const struct janas_jns_tensor *s = items[i].src;
        const uint64_t cols = s->dims[0], rows = s->dims[1];
        const size_t src_rb = (size_t)(s->bytes / rows);
        const size_t dst_rb = (size_t)(cols / 256) * 160;
        float *f = malloc((size_t)cols * sizeof(float));
        if (!f) {
            free(items);
            snprintf(err, err_len, "out of memory for the CPU dense copies");
            return -1;
        }
        const uint8_t *base = data(m, s);
        uint8_t *dst = m->cpu_dense + cursor;
        for (uint64_t r = 0; r < rows; r++) {
            sd_dequant_row(s, base + (size_t)r * src_rb, f, cols);
            janas_bsq4_dense_quantize_row(f, dst + (size_t)r * dst_rb, cols);
        }
        free(f);
        struct janas_jns_tensor *t = &m->cpu_dense_t[k];
        memset(t, 0, sizeof(*t));
        snprintf(t->name, sizeof(t->name), "%.63s", s->name);
        t->type = JANAS_BSQ4_DENSE;
        t->n_dims = 2;
        t->dims[0] = cols;
        t->dims[1] = rows;
        t->offset = cursor;
        t->bytes = rows * dst_rb;
        *items[i].slot = t;
        k++;
        cursor += rows * dst_rb;
    }
    m->n_cpu_dense = k;
    free(items);
    return 0;
}

/* The buffers of a block of blk tokens; the rings hold the conv's history
   and the tokens' contexts for a block and what comes before it. */
int janas_m_hc_seq_alloc(struct janas_llm_model *m, struct janas_seq *s)
{
    if (!m->hc_n || m->ng_layer >= m->n_layer)
        return 0;
    size_t hd = (size_t)m->hc_n * m->d_model;
    s->ng_tok = malloc((size_t)m->ng_cap * sizeof(int32_t));
    /* whole pages: the GPU may be given the model's own (model_gpu.c) */
    s->ng_hist = janas_aligned_alloc(
        4096, ((size_t)m->ng_cap * hd * sizeof(float) + 4095) & ~4095ul);
    s->ng_hi = 0;
    return s->ng_tok && s->ng_hist ? 0 : -1;
}

void janas_m_hc_seq_free(struct janas_seq *s)
{
    free(s->ng_tok);
    janas_aligned_free(s->ng_hist);
    s->ng_tok = NULL;
    s->ng_hist = NULL;
}

int janas_m_hc_alloc(struct janas_llm_model *m, char *err, size_t err_len)
{
    size_t B = m->blk, hd = (size_t)m->hc_n * m->d_model;
    /* the bf16 products' inputs and outputs where the GPU can be given
       them (janas_gpu_dense_mm: a prompt's blocks) */
    m->hc_res = janas_m_out_alloc(m, B * hd * sizeof(float));
    /* the norms' streams, and at bf16 after them */
    m->hc_xn = janas_m_out_alloc(m, 2 * B * hd * sizeof(float));
    m->hc_lo = janas_m_out_alloc(m, 2 * B * m->hc_rank * sizeof(float));
    m->hc_gate = janas_m_out_alloc(m, B * hd * sizeof(float));
    m->hc_inj = janas_m_out_alloc(m, B * m->hc_n * sizeof(float));
    m->hc_q = malloc(B * hd / JANAS_QK * sizeof(*m->hc_q));
    m->hc_li = janas_aligned_alloc(64, B * (m->hc_rank + m->hc_n) *
                                           sizeof(float));
    if (!m->hc_res || !m->hc_xn || !m->hc_lo || !m->hc_gate || !m->hc_inj ||
        !m->hc_q || !m->hc_li) {
        snprintf(err, err_len, "out of memory");
        return -1;
    }
    if (m->ng_layer < m->n_layer) {
        size_t dm = m->d_model, hist = (size_t)(m->ng_kernel - 1) * m->ng_len;
        /* the GPU prompt path calls ng_begin for a whole gpu_blk block */
        size_t G = m->gpu_blk > B ? m->gpu_blk : B;
        m->ng_cap = (uint32_t)(G + hist + m->ng_len);
        size_t rb =
            m->ngl ? 2 * m->ng_dim + 64
                   : janas_qtype_row_bytes((int)m->ng_tab->type, m->ng_dim);
        /* the model's own sequence's rings (model_seq.c makes the
           others') */
        if (janas_m_hc_seq_alloc(m, &m->seq0) != 0) {
            snprintf(err, err_len, "out of memory");
            return -1;
        }
        /* the embeddings, and at bf16 after them; the GPU path fills
           G tokens at a time */
        m->ng_emb = janas_m_out_alloc(m, 2 * G * dm * sizeof(float));
        m->ng_kq = janas_m_out_alloc(m, B * hd * sizeof(float));
        m->ng_val = janas_m_out_alloc(m, B * dm * sizeof(float));
        m->ng_gv = janas_aligned_alloc(64, B * hd * sizeof(float));
        m->ng_raw = janas_aligned_alloc(64, rb + 64);
        m->ng_q = malloc(B * dm / JANAS_QK * sizeof(*m->ng_q));
        if (!m->ng_emb || !m->ng_kq || !m->ng_val || !m->ng_gv || !m->ng_raw ||
            !m->ng_q) {
            snprintf(err, err_len, "out of memory");
            return -1;
        }
    }
    return 0;
}

void janas_m_hc_free(struct janas_llm_model *m)
{
    if (m->ple_ahead_busy) {
        pthread_join(m->ple_ahead_thr, NULL);
        m->ple_ahead_busy = 0;
    }
    if (m->ng_rows) {
        janas_jns_unmap_tensor(&m->j, &m->ng_map);
        m->ng_rows = NULL;
    }
    janas_aligned_free(m->hc_res);
    free(m->hc_q);
    janas_aligned_free(m->hc_li);
    janas_aligned_free(m->cpu_dense);
    free(m->cpu_dense_t);

    janas_aligned_free(m->hc_xn);
    janas_aligned_free(m->hc_lo);
    janas_aligned_free(m->hc_gate);
    janas_aligned_free(m->hc_inj);
    janas_m_hc_seq_free(&m->seq0);
    janas_aligned_free(m->ng_emb);
    janas_aligned_free(m->ng_kq);
    janas_aligned_free(m->ng_val);
    janas_aligned_free(m->ng_gv);
    janas_aligned_free(m->ng_raw);
    free(m->ng_q);
    for (uint32_t l = 0; m->layers && l < m->n_layer; l++)
        free(m->layers[l].ng_conv);
}

/* --------------------------------------------------------- the products */

/* a plain quantized matrix: not bf16, LookAtMyQuant, or a load-time Q8_0
   mix whose inputs stay at bf16 */
static int plain_quantized(const struct janas_llm_model *m,
                           const struct janas_jns_tensor *t)
{
    return t->type != 0 && t->type != 30 && t->type != JANAS_LAMQ &&
           !(t->reserved == JANAS_TENSOR_FLOAT_IN && t->type == JANAS_Q8_0 &&
             m->hc_quant[0]);
}

/* The weight bytes of a source tensor, or of its CPU BSQ4Dense copy when
   t is one of m->cpu_dense_t. */
static const void *hc_data(const struct janas_llm_model *m,
                           const struct janas_jns_tensor *t)
{
    const uintptr_t p = (uintptr_t)t,
                  a = (uintptr_t)m->cpu_dense_t,
                  b = a + (uintptr_t)m->n_cpu_dense * sizeof(*m->cpu_dense_t);
    if (a && p >= a && p < b)
        return m->cpu_dense + t->offset;
    return data(m, t);
}

/* y (n rows of t's rows) = scale t x (n rows of t's columns): bf16 on x at
   bf16 (xb), or a quantized matrix on x in Q8_K (q) */
static void product(struct janas_llm_model *m, const struct janas_jns_tensor *t,
                    const float *x, const float *xb, struct janas_block_q8k *q,
                    float *y, uint32_t n, float scale)
{
    uint32_t cols = (uint32_t)t->dims[0], rows = (uint32_t)t->dims[1];
    if (t->type == 30) {
        janas_m_bf16_product(m, hc_data(m, t), xb, y, rows, cols, n, scale);
        return;
    }
    /* LookAtMyQuant's (lamq.h): on the floats themselves */
    if (t->type == JANAS_LAMQ) {
        janas_lamq_matvec(hc_data(m, t), m->compute, x, y, n);
        if (scale != 1.0f)
            for (size_t i = 0; i < (size_t)n * rows; i++)
                y[i] *= scale;
        return;
    }
    /* a bf16 mix rewritten as Q8_0 at load (model_hc_quant.c): its inputs
       at bf16 still, not quantized */
    if (t->reserved == JANAS_TENSOR_FLOAT_IN && t->type == JANAS_Q8_0 &&
        m->hc_quant[0]) {
        janas_m_q8w_product(m, hc_data(m, t), xb, y, rows, cols, n, scale);
        return;
    }
    /* a width no multiple of 256 (the gates' rank, 320, in an MTP block's
       Q5_0): the last group padded with zeros, as model_ffn.c does */
    size_t nb = (cols + JANAS_QK - 1) / JANAS_QK;
    for (uint32_t j = 0; j < n; j++) {
        if (cols % JANAS_QK == 0) {
            janas_q8k_quantize(x + (size_t)j * cols, q + j * nb, cols);
            continue;
        }
        float pad[JANAS_QK];
        size_t whole = cols / JANAS_QK * JANAS_QK;
        if (whole)
            janas_q8k_quantize(x + (size_t)j * cols, q + j * nb,
                               (uint32_t)whole);
        memset(pad, 0, sizeof(pad));
        memcpy(pad, x + (size_t)j * cols + whole,
               (cols - whole) * sizeof(float));
        janas_q8k_quantize(pad, q + j * nb + nb - 1, JANAS_QK);
    }
    struct janas_matvec_task tk = {.type = (int)t->type,
                                   .w = hc_data(m, t),
                                   .x = q,
                                   .y = y,
                                   .rows = rows,
                                   .cols = cols,
                                   .n_vec = n,
                                   .x_stride = nb};
    janas_m_products(m, janas_m_gpu(m, 0), &tk, 1);
    if (scale != 1.0f)
        for (size_t i = 0; i < (size_t)n * rows; i++)
            y[i] *= scale;
}

static void to_bf16(const float *x, float *xb, size_t n)
{
    janas_round_bf16_n(x, xb, n);
}

/* ---------------------------------------------------- the streams' mixes */

struct hc_job {
    struct janas_llm_model *m;
    const float *w; /* a norm's weights, hc_n x d_model */
    uint32_t first, n;
    int no_bf16; /* the BSQ4Dense shadows read the floats, not xb */
    int q_quant; /* quantize each normalized stream into m->hc_q */
    uint32_t q_row_blocks;
    const float *comb_x; /* tokens' sublayer output to combine first (BSQ) */
    int fuse_q;          /* mean_one: quantize each 256-piece in the worker */
};

#if defined(__x86_64__)
__attribute__((target("avx2"))) static void combine_avx2(float *s,
                                                         const float *b,
                                                         float w, size_t dm);
#endif

/* each stream normalized with its own weights, then the copy at bf16; a
   thread a stream of a token, so that a single token's four go side by
   side (their sums, in double, one after the other). With comb_x the
   sublayer's output is first added to the streams (the combine of the mix
   before it), in the same operations as combine_worker. */
static void norm_worker(void *arg, int tid, int n_threads)
{
    struct hc_job *t = arg;
    struct janas_llm_model *m = t->m;
    size_t dm = m->d_model, hd = m->hc_n * dm;
    float *xb = m->hc_xn + (size_t)m->blk * hd;
    uint32_t hc = m->hc_n, end = t->n * hc;
    float inv = 1.0f / (float)hc;
    for (uint32_t i = t->first * hc + (uint32_t)tid; i < end;
         i += (uint32_t)n_threads) {
        size_t o = (size_t)i * dm; /* token i / hc, stream i % hc */
        uint32_t j = i / hc, c = i % hc;
        if (t->comb_x) {
            float w = 2.0f * sigmoid(m->hc_inj[(size_t)j * hc + c] * inv);
            float *sp = m->hc_res + o;
            const float *b = t->comb_x + (size_t)j * dm;
#if defined(__x86_64__)
            if (m->avx2) {
                combine_avx2(sp, b, w, dm);
            } else
#endif
                for (size_t k = 0; k < dm; k++)
                    sp[k] += b[k] * w;
        }
        rms_norm(m->hc_xn + o, m->hc_res + o, t->w + (i % hc) * dm,
                 (uint32_t)dm, m->eps);
        if (t->q_quant) {
            janas_q8k_quantize(
                m->hc_xn + o,
                m->hc_q + (size_t)j * t->q_row_blocks +
                    (size_t)c * (dm / JANAS_QK),
                (uint32_t)dm);
        }
        if (!t->no_bf16)
            to_bf16(m->hc_xn + o, xb + o, dm);
    }
}

#if defined(__x86_64__)
/* the same eight at a time: products and sums in the same order */
__attribute__((target("avx2,fma"))) static size_t
mean_avx2(const float *xn, const float *g, float *out, size_t dm, size_t len,
          uint32_t hc, float inv)
{
    const __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        __m256 s = zero;
        for (uint32_t c = 0; c < hc; c++) {
            __m256 e = janas_exp8(
                _mm256_sub_ps(zero, _mm256_loadu_ps(g + (size_t)c * dm + i)));
            __m256 p = _mm256_mul_ps(_mm256_loadu_ps(xn + (size_t)c * dm + i),
                                     _mm256_div_ps(one, _mm256_add_ps(one, e)));
            s = c ? _mm256_add_ps(s, p) : p;
        }
        _mm256_storeu_ps(out + i, _mm256_mul_ps(s, _mm256_set1_ps(inv)));
    }
    return i;
}
#endif

/* elements a .. a + len of token j's mean */
static void mean_part(struct janas_llm_model *m, uint32_t j, size_t a,
                      size_t len)
{
    size_t dm = m->d_model, hd = m->hc_n * dm;
    float inv = 1.0f / (float)m->hc_n;
    const float *xn = m->hc_xn + j * hd + a, *g = m->hc_gate + j * hd + a;
    float *out = m->xn + j * dm + a;
    size_t i = 0;
#if defined(__x86_64__)
    if (m->avx2)
        i = mean_avx2(xn, g, out, dm, len, m->hc_n, inv);
#endif
    for (; i < len; i++) {
        float s = xn[i] * sigmoid(g[i]);
        for (uint32_t c = 1; c < m->hc_n; c++)
            s += xn[c * dm + i] * sigmoid(g[c * dm + i]);
        out[i] = s * inv;
    }
}

/* the input: the mean of the streams, each times sigmoid(its gate), a
   thread a token */
static void mean_worker(void *arg, int tid, int n_threads)
{
    struct hc_job *t = arg;
    struct janas_llm_model *m = t->m;
    size_t dm = m->d_model;
    for (uint32_t j = t->first + (uint32_t)tid; j < t->n;
         j += (uint32_t)n_threads) {
        mean_part(m, j, 0, dm);
        if (m->precise_2pass && m->xq2)
            janas_q8k_quantize2(m->xn + j * dm, m->xq + j * (dm / JANAS_QK),
                                m->xq2 + j * (dm / JANAS_QK), (uint32_t)dm, 0);
        else
            janas_q8k_quantize(m->xn + j * dm, m->xq + j * (dm / JANAS_QK),
                               (uint32_t)dm);
    }
}

/* a single token's mean, a thread a piece of MEAN_PIECE elements (each
   element the same operations as on its own); quantized by the caller */
#define MEAN_PIECE 256
static void mean_one_worker(void *arg, int tid, int n_threads)
{
    struct hc_job *t = arg;
    struct janas_llm_model *m = t->m;
    size_t dm = m->d_model;
    for (size_t a = (size_t)tid * MEAN_PIECE; a < dm;
         a += (size_t)n_threads * MEAN_PIECE) {
        size_t len = dm - a < MEAN_PIECE ? dm - a : MEAN_PIECE;
        mean_part(m, t->first, a, len);
        if (t->fuse_q)
            janas_q8k_quantize(m->xn + (size_t)t->first * dm + a,
                               m->xq + (size_t)t->first * (dm / JANAS_QK) +
                                   a / JANAS_QK,
                               (uint32_t)len);
    }
}

static void run(struct janas_llm_model *m, void (*fn)(void *, int, int),
                struct hc_job *t)
{
    if (t->n - t->first < 2)
        fn(t, 0, 1);
    else
        janas_pool_run(m->compute, fn, t);
}

/* the streams' mix's SiLU, each element the same bits as on its own */
struct silu_job {
    float *lo;
    size_t n;
};

static void silu_worker(void *arg, int tid, int n_threads)
{
    struct silu_job *j = arg;
    for (size_t i = (size_t)tid; i < j->n; i += (size_t)n_threads) {
        float v = j->lo[i];
        j->lo[i] = v / (1.0f + janas_expf(-v));
    }
}

/* Blockspec's HcMixBlock: one thread a token's SiLU and the Q8_K
   quantization of its low-rank row, instead of SiLU on the pool then a
   serial quantization in product(). */
struct hc_silu_q_job {
    float *lo;
    struct janas_block_q8k *q;
    uint32_t k, r;
    size_t nb;
};


/* BSQ4Dense mixes: the down product's rows (lo, then the inject columns if
   fused) scaled, SiLU'd and quantized in one pass, a thread a token. The
   operations are those of the serial extraction and silu_quant_worker. */
struct hc_lo_job {
    struct janas_llm_model *m;
    const float *src;
    float *lo, *inj;
    uint32_t k, r, hc, rr, first;
    float inv;
    struct janas_block_q8k *q;
    int has_inj;
};

static void hc_lo_worker(void *arg, int tid, int n_threads)
{
    struct hc_lo_job *j = arg;
    uint32_t nb = j->r / JANAS_QK;
    for (uint32_t v = (uint32_t)tid; v < j->k; v += (uint32_t)n_threads) {
        const float *src = j->src + (size_t)v * j->rr;
        float *row = j->lo + (size_t)v * j->r;
        for (uint32_t i = 0; i < j->r; i++)
            row[i] = src[i] * j->inv;
        if (j->has_inj && j->inj) {
            float *ij = j->inj + (size_t)(j->first + v) * j->hc;
            for (uint32_t i = 0; i < j->hc; i++)
                ij[i] = src[j->r + i];
        }
        for (uint32_t i = 0; i < j->r; i++) {
            float x = row[i];
            row[i] = x / (1.0f + janas_expf(-x));
        }
        janas_q8k_quantize(row, j->q + (size_t)v * nb, j->r);
    }
}

/*
 * A mix of the block's streams, tokens first .. n - 1: the sublayer's input
 * in xn (and xq), inject (NULL: none, the last mix) in hc_inj.
 */
static void hc_combine(struct janas_llm_model *m, uint32_t n);

#define HC_XT_MAX (96 * 1024)
struct hc_bar_flag {
    _Alignas(64) atomic_int v;
};
struct hc_mix_job {
    struct janas_llm_model *m;
    const float *w;
    size_t dm, hd, r, need_d, need_r;
    uint32_t hc, first, k, rr;
    const uint8_t *cdp, *cup;
    const float *comb_x;
    int fuse_inj;
    struct hc_bar_flag flag[32];
    atomic_int gen;
    atomic_uint down_next, up_next, silu_next, mean_next;
};

static inline void hc_bar(struct hc_mix_job *j, int tid, int nt, int *ph)
{
    int p = ++*ph;
    if (tid == 0) {
        for (int i = 1; i < nt; i++)
            while (atomic_load_explicit(&j->flag[i].v,
                                        memory_order_acquire) < p) {
#if defined(__x86_64__)
                __builtin_ia32_pause();
#endif
            }
        atomic_store_explicit(&j->gen, p, memory_order_release);
    } else {
        atomic_store_explicit(&j->flag[tid].v, p, memory_order_release);
        while (atomic_load_explicit(&j->gen, memory_order_acquire) < p) {
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
    }
}

static uint8_t *hc_xt_buf(size_t need)
{
    static _Thread_local uint8_t *buf;
    static _Thread_local size_t cap;
    if (need > cap) {
        uint8_t *nb = malloc(need);
        if (!nb)
            return NULL;
        free(buf);
        buf = nb;
        cap = need;
    }
    return buf;
}

#if defined(__x86_64__)
__attribute__((target("avx2,fma"))) static void rms_norm_hc_avx2(
    float *out, const float *x, const float *w, uint32_t n, float eps)
{
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++)
        ss += (double)x[i] * x[i];
    float scale = 1.0f / sqrtf((float)(ss / n) + eps);
    __m256 sv = _mm256_set1_ps(scale);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        __m256 wv = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(out + i,
                         _mm256_mul_ps(_mm256_mul_ps(xv, sv), wv));
    }
    for (; i < n; i++)
        out[i] = x[i] * scale * w[i];
}
#endif

static void hc_mix_fused_worker(void *arg, int tid, int nt)
{
    struct hc_mix_job *j = arg;
    struct janas_llm_model *m = j->m;
    uint32_t hc = j->hc, k = j->k, first = j->first;
    size_t dm = j->dm, hd = j->hd, r = j->r;
    uint32_t nb_d = (uint32_t)(hd / JANAS_QK);
    uint32_t nb_r = (uint32_t)(r / JANAS_QK);
    struct janas_block_q8k *qx = m->hc_q + (size_t)first * (hd / JANAS_QK);
    float inv = 1.0f / (float)hc;
    int ph = 0;
    uint8_t *xt = hc_xt_buf(j->need_d > j->need_r ? j->need_d : j->need_r);
    /* stage 1: combine if asked, then normalize + quantize the streams */
    for (uint32_t i = (uint32_t)tid; i < k * hc; i += (uint32_t)nt) {
        uint32_t v = i / hc, c = i % hc, tok = first + v;
        size_t o = (size_t)(first * hc + i) * dm;
        if (j->comb_x) {
            float w = 2.0f * sigmoid(m->hc_inj[(size_t)tok * hc + c] * inv);
            float *sp = m->hc_res + o;
            const float *b = j->comb_x + (size_t)tok * dm;
#if defined(__x86_64__)
            if (m->avx2) {
                combine_avx2(sp, b, w, dm);
            } else
#endif
                for (size_t q = 0; q < dm; q++)
                    sp[q] += b[q] * w;
        }
#if defined(__x86_64__)
        if (m->avx2) {
            rms_norm_hc_avx2(m->hc_xn + o, m->hc_res + o,
                             j->w + (size_t)c * dm, (uint32_t)dm, m->eps);
        } else
#endif
            rms_norm(m->hc_xn + o, m->hc_res + o, j->w + (size_t)c * dm,
                     (uint32_t)dm, m->eps);
        janas_q8k_quantize(m->hc_xn + o,
                           m->hc_q + (size_t)tok * (hd / JANAS_QK) +
                               (size_t)c * (dm / JANAS_QK),
                           (uint32_t)dm);
    }
    hc_bar(j, tid, nt, &ph);
    /* stage 2: down (+ inject columns) on the transformed activations */
    if (xt) {
        janas_bsq4_xt_make(qx, nb_d, k, nb_d, xt);
        uint32_t rows = j->rr, chunk = rows <= 512 ? 4 : 16;
        size_t rb = (size_t)nb_d * 160;
        for (;;) {
            uint32_t r0 = atomic_fetch_add_explicit(&j->down_next, chunk,
                                                    memory_order_relaxed);
            if (r0 >= rows)
                break;
            uint32_t nr = rows - r0 < chunk ? rows - r0 : chunk;
            janas_bsq4_rows_xt(j->cdp + (size_t)r0 * rb, rb, qx, nb_d, xt, k,
                               nb_d, nr, m->hc_li + r0, rows);
        }
    }
    hc_bar(j, tid, nt, &ph);
    /* stage 3a: scale the low-rank rows, take inject, SiLU; blockspec's
       HcMixBlock phase2 chunks of 32, all threads sharing the rows */
    {
        float *lo = m->hc_lo + (size_t)first * r;
        uint32_t per = (uint32_t)r / 32, total = k * per;
        for (;;) {
            uint32_t it = atomic_fetch_add_explicit(&j->silu_next, 1u,
                                                    memory_order_relaxed);
            if (it >= total)
                break;
            uint32_t v = it / per, o = (it % per) * 32;
            const float *src = m->hc_li + (size_t)v * j->rr;
            float *row = lo + (size_t)v * r;
            if (o == 0 && j->fuse_inj) {
                float *ij = m->hc_inj + (size_t)(first + v) * hc;
                for (uint32_t i = 0; i < hc; i++)
                    ij[i] = src[r + i];
            }
            for (uint32_t i = o; i < o + 32; i++) {
                float x = src[i] * inv;
                row[i] = x / (1.0f + janas_expf(-x));
            }
        }
    }
    hc_bar(j, tid, nt, &ph);
    /* stage 3b: quantize the low-rank rows, a token a thread */
    {
        float *lo = m->hc_lo + (size_t)first * r;
        for (uint32_t v = (uint32_t)tid; v < k; v += (uint32_t)nt)
            janas_q8k_quantize(lo + (size_t)v * r, qx + (size_t)v * nb_r,
                               (uint32_t)r);
    }
    hc_bar(j, tid, nt, &ph);
    /* stage 4: up */
    if (xt) {
        janas_bsq4_xt_make(qx, nb_r, k, nb_r, xt);
        uint32_t chunk = 64;
        size_t rb = (size_t)nb_r * 160;
        float *gate = m->hc_gate + (size_t)first * hd;
        for (;;) {
            uint32_t r0 = atomic_fetch_add_explicit(&j->up_next, chunk,
                                                    memory_order_relaxed);
            if (r0 >= (uint32_t)hd)
                break;
            uint32_t nr = (uint32_t)hd - r0 < chunk ? (uint32_t)hd - r0
                                                    : chunk;
            janas_bsq4_rows_xt(j->cup + (size_t)r0 * rb, rb, qx, nb_r, xt, k,
                               nb_r, nr, gate + r0, hd);
        }
    }
    hc_bar(j, tid, nt, &ph);
    /* stage 5: mean over streams, gated, quantized per 256-piece */
    {
        uint32_t blocks = (uint32_t)(dm / MEAN_PIECE);
        uint32_t total = k * blocks;
        for (;;) {
            uint32_t it = atomic_fetch_add_explicit(&j->mean_next, 1u,
                                                    memory_order_relaxed);
            if (it >= total)
                break;
            uint32_t v = it / blocks, b = it % blocks;
            uint32_t tok = first + v;
            size_t a = (size_t)b * MEAN_PIECE;
            size_t len = dm - a < MEAN_PIECE ? dm - a : MEAN_PIECE;
            mean_part(m, tok, a, len);
            janas_q8k_quantize(
                m->xn + (size_t)tok * dm + a,
                m->xq + (size_t)tok * (dm / JANAS_QK) + a / JANAS_QK,
                (uint32_t)len);
        }
    }
}

static void
hc_mix_impl(struct janas_llm_model *m, const struct janas_jns_tensor *norm,
       const struct janas_jns_tensor *down, const struct janas_jns_tensor *up,
       const struct janas_jns_tensor *inject, const struct janas_jns_tensor *cdown,
       const struct janas_jns_tensor *cup, const struct janas_jns_tensor *cinject,
       uint32_t first, uint32_t n, const float *comb_x)
{
    double t0 = now();
    size_t hd = (size_t)m->hc_n * m->d_model, r = m->hc_rank, k = n - first;
    const struct janas_jns_tensor *edown = cdown ? cdown : down;
    const struct janas_jns_tensor *eup = cup ? cup : up;
    const struct janas_jns_tensor *einject = cinject ? cinject : inject;
    const int bsq = edown && edown->type == JANAS_BSQ4_DENSE && eup &&
                    eup->type == JANAS_BSQ4_DENSE &&
                    (!einject || einject->type == JANAS_BSQ4_DENSE) &&
                    m->d_model % JANAS_QK == 0 && hd % JANAS_QK == 0 &&
                    r % JANAS_QK == 0;
    if (comb_x && !bsq) {
        hc_combine(m, n);
        comb_x = NULL;
    }
    cdown = bsq ? edown : NULL;
    cup = bsq ? eup : NULL;
    cinject = bsq ? einject : NULL;
    struct janas_block_q8k *qx = m->hc_q + (size_t)first * (hd / JANAS_QK);
    const uint8_t *cdp = bsq ? hc_data(m, cdown) : NULL,
                  *cip = bsq && cinject ? hc_data(m, cinject) : NULL;
    int fuse_inj = bsq && inject != NULL &&
                   (cip == cdp + cdown->bytes ||
                    cinject->offset == cdown->offset + cdown->bytes);
    if (bsq) {
        size_t need_d = janas_bsq4_xt_bytes(k, hd / JANAS_QK);
        size_t need_r = janas_bsq4_xt_bytes(k, r / JANAS_QK);
        if (m->compute && janas_pool_active(m->compute) >= 2 &&
            janas_pool_active(m->compute) <= 32 && k >= 1 &&
            k <= 8 && (!inject || fuse_inj) &&
            !(m->precise_2pass && m->xq2) &&
            (m->d_model % MEAN_PIECE) == 0 && need_d && need_r &&
            need_d <= HC_XT_MAX && need_r <= HC_XT_MAX) {
            struct hc_mix_job cj = {
                .m = m,
                .w = f32(m, norm),
                .dm = m->d_model,
                .hd = hd,
                .r = r,
                .need_d = need_d,
                .need_r = need_r,
                .hc = m->hc_n,
                .first = first,
                .k = (uint32_t)k,
                .rr = fuse_inj ? (uint32_t)(r + m->hc_n) : (uint32_t)r,
                .cdp = cdp,
                .cup = hc_data(m, cup),
                .comb_x = comb_x,
                .fuse_inj = fuse_inj};
            for (int bi = 0; bi < 32; bi++)
                atomic_init(&cj.flag[bi].v, 0);
            atomic_init(&cj.gen, 0);
            atomic_init(&cj.down_next, 0);
            atomic_init(&cj.up_next, 0);
            atomic_init(&cj.silu_next, 0);
            atomic_init(&cj.mean_next, 0);
            janas_pool_run(m->compute, hc_mix_fused_worker, &cj);
            m->phase[JANAS_PH_MIX] += now() - t0;
            return;
        }
    }
    struct hc_job t = {.m = m,
                       .w = f32(m, norm),
                       .first = first,
                       .n = n,
                       .no_bf16 = bsq,
                       .q_quant = bsq,
                       .q_row_blocks = (uint32_t)(hd / JANAS_QK),
                       .comb_x = bsq ? comb_x : NULL};
    if ((size_t)k * m->hc_n < 2)
        norm_worker(&t, 0, 1);
    else
        janas_pool_run(m->compute, norm_worker, &t);
    /* each product on the inputs at bf16 for a bf16 matrix (the trunk's),
       in Q8_K for a quantized one (an MTP block's), as llama.cpp gives
       them; the BSQ4Dense copies read the floats quantized once */
    const float *x = m->hc_xn + first * hd;
    const float *xb = m->hc_xn + (size_t)m->blk * hd + first * hd;
    float *lo = m->hc_lo + first * r, *lob = m->hc_lo + (size_t)m->blk * r;
    int fused_inj = 0;
    if (bsq) {
        uint32_t rr = fuse_inj ? (uint32_t)(r + m->hc_n) : (uint32_t)r;
        struct janas_matvec_task td = {.type = JANAS_BSQ4_DENSE,
                                       .w = cdp,
                                       .x = qx,
                                       .y = m->hc_li,
                                       .rows = rr,
                                       .cols = hd,
                                       .n_vec = (uint32_t)k,
                                       .x_stride = hd / JANAS_QK};
        janas_m_products(m, janas_m_gpu(m, 0), &td, 1);
        struct hc_lo_job lj = {.m = m,
                               .src = m->hc_li,
                               .lo = lo,
                               .inj = m->hc_inj,
                               .k = (uint32_t)k,
                               .r = (uint32_t)r,
                               .hc = m->hc_n,
                               .rr = rr,
                               .first = first,
                               .inv = 1.0f / (float)m->hc_n,
                               .q = qx,
                               .has_inj = fuse_inj};
        if (k >= 2 && m->compute)
            janas_pool_run(m->compute, hc_lo_worker, &lj);
        else
            hc_lo_worker(&lj, 0, 1);
        fused_inj = fuse_inj;
    } else
        product(m, cdown ? cdown : down, x, xb, m->hc_q, lo, (uint32_t)k,
                1.0f / (float)m->hc_n);
    if (!bsq) {
        struct silu_job sj = {.lo = lo, .n = k * r};
        if (sj.n >= 512 && m->compute)
            janas_pool_run(m->compute, silu_worker, &sj);
        else
            silu_worker(&sj, 0, 1);
    }
    if (!bsq)
        janas_round_bf16_n(lo, lob, k * r);
    if (bsq) {
        struct janas_matvec_task tu = {.type = JANAS_BSQ4_DENSE,
                                       .w = hc_data(m, cup),
                                       .x = qx,
                                       .y = m->hc_gate + first * hd,
                                       .rows = hd,
                                       .cols = r,
                                       .n_vec = (uint32_t)k,
                                       .x_stride = r / JANAS_QK};
        janas_m_products(m, janas_m_gpu(m, 0), &tu, 1);
    } else
        product(m, cup ? cup : up, lo, lob, m->hc_q, m->hc_gate + first * hd,
                (uint32_t)k, 1.0f);
    if (k == 1) {
        size_t dm = m->d_model;
        int fuse_q = !m->precise_2pass && dm % MEAN_PIECE == 0;
        if (fuse_q)
            t.fuse_q = 1;
        janas_pool_run(m->compute, mean_one_worker, &t);
        if (fuse_q)
            ;
        else if (m->precise_2pass && m->xq2)
            janas_q8k_quantize2(m->xn + (size_t)first * dm,
                                m->xq + first * (dm / JANAS_QK),
                                m->xq2 + first * (dm / JANAS_QK), (uint32_t)dm,
                                0);
        else
            janas_q8k_quantize(m->xn + (size_t)first * dm,
                               m->xq + first * (dm / JANAS_QK), (uint32_t)dm);
    } else
        run(m, mean_worker, &t);
    if (inject && !fused_inj) {
        if (bsq) {
            struct janas_matvec_task ti = {.type = JANAS_BSQ4_DENSE,
                                           .w = cip,
                                           .x = qx,
                                           .y = m->hc_inj +
                                                first * m->hc_n,
                                           .rows = m->hc_n,
                                           .cols = hd,
                                           .n_vec = (uint32_t)k,
                                           .x_stride = hd / JANAS_QK};
            janas_m_products(m, janas_m_gpu(m, 0), &ti, 1);
        } else
            product(m, cinject ? cinject : inject, x, xb, m->hc_q,
                    m->hc_inj + first * m->hc_n, (uint32_t)k, 1.0f);
    }
    /* bf16 rounding of the low-rank output only served the bf16/quantized
       matrix (the BSQ4Dense copy reads lo itself) */
    m->phase[JANAS_PH_MIX] += now() - t0;
}

static void
hc_mix(struct janas_llm_model *m, const struct janas_jns_tensor *norm,
       const struct janas_jns_tensor *down, const struct janas_jns_tensor *up,
       const struct janas_jns_tensor *inject, const struct janas_jns_tensor *cdown,
       const struct janas_jns_tensor *cup, const struct janas_jns_tensor *cinject,
       uint32_t first, uint32_t n)
{
    hc_mix_impl(m, norm, down, up, inject, cdown, cup, cinject, first, n,
                NULL);
}

static void
hc_mix_comb(struct janas_llm_model *m, const struct janas_jns_tensor *norm,
            const struct janas_jns_tensor *down,
            const struct janas_jns_tensor *up,
            const struct janas_jns_tensor *inject,
            const struct janas_jns_tensor *cdown,
            const struct janas_jns_tensor *cup,
            const struct janas_jns_tensor *cinject, uint32_t first, uint32_t n,
            const float *comb_x)
{
    hc_mix_impl(m, norm, down, up, inject, cdown, cup, cinject, first, n,
                comb_x);
}

#if defined(__x86_64__)
/* s += b * w, eight at a time: multiply and add as the scalar's, the same bits */
__attribute__((target("avx2"))) static void combine_avx2(float *s, const float *b,
                                                         float w, size_t dm)
{
    __m256 wv = _mm256_set1_ps(w);
    size_t i = 0;
    for (; i + 8 <= dm; i += 8)
        _mm256_storeu_ps(
            s + i, _mm256_add_ps(_mm256_loadu_ps(s + i),
                                 _mm256_mul_ps(_mm256_loadu_ps(b + i), wv)));
    for (; i < dm; i++)
        s[i] += b[i] * w;
}
#endif

/* every stream += the sublayer's output (in x) times 2 sigmoid(inject /
   hc_n) */
static void combine_worker(void *arg, int tid, int n_threads)
{
    struct hc_job *t = arg;
    struct janas_llm_model *m = t->m;
    size_t dm = m->d_model, hd = m->hc_n * dm;
    float inv = 1.0f / (float)m->hc_n;
    uint32_t total = (t->n - t->first) * m->hc_n;
    for (uint32_t it = (uint32_t)tid; it < total;
         it += (uint32_t)n_threads) {
        uint32_t j = t->first + it / m->hc_n, c = it % m->hc_n;
        const float *b = m->x + (size_t)j * dm;
        float w = 2.0f * sigmoid(m->hc_inj[(size_t)j * m->hc_n + c] * inv);
        float *s = m->hc_res + (size_t)j * hd + (size_t)c * dm;
#if defined(__x86_64__)
        if (m->avx2) {
            combine_avx2(s, b, w, dm);
            continue;
        }
#endif
        for (size_t i = 0; i < dm; i++)
            s[i] += b[i] * w;
    }
}

static void hc_combine(struct janas_llm_model *m, uint32_t n)
{
    struct hc_job t = {.m = m, .n = n};
    run(m, combine_worker, &t);
}

/* Every stream of token j += b times 2 sigmoid(inject / hc_n): one row, for
   blockspec's batched MTP prefill (only the last row's sublayers run). */
static void hc_combine_row(struct janas_llm_model *m, uint32_t j, const float *b)
{
    size_t dm = m->d_model, hd = (size_t)m->hc_n * dm;
    float inv = 1.0f / (float)m->hc_n;
    for (uint32_t c = 0; c < m->hc_n; c++) {
        float w = 2.0f * sigmoid(m->hc_inj[(size_t)j * m->hc_n + c] * inv);
        float *s = m->hc_res + (size_t)j * hd + (size_t)c * dm;
#if defined(__x86_64__)
        if (m->avx2) {
            combine_avx2(s, b, w, dm);
            continue;
        }
#endif
        for (size_t i = 0; i < dm; i++)
            s[i] += b[i] * w;
    }
}

void janas_m_hc_head(struct janas_llm_model *m, uint32_t first, uint32_t n)
{
    hc_mix(m, m->hco_norm, m->hco_down, m->hco_up, NULL, m->cpu_hco_down,
           m->cpu_hco_up, NULL, first, n);
}

int janas_m_cpu_head(struct janas_llm_model *m, const float *hidden,
                     float *logits)
{
    if (!m || !m->hc_n || !m->output || !hidden || !logits)
        return -1;
    size_t dm = m->d_model, hd = (size_t)m->hc_n * dm;
    memcpy(m->hc_res, hidden, hd * sizeof(float));
    double td = now();
    janas_m_hc_head(m, 0, 1);
    struct janas_matvec_task to = {.type = (int)m->output->type,
                                   .w = data(m, m->output),
                                   .x = m->xq,
                                   .y = logits,
                                   .rows = m->n_vocab,
                                   .cols = dm,
                                   .n_vec = 1};
    int go = m->gpu_off, nu = m->npu_use;
    m->gpu_off = 1;
    m->npu_use = 0;
    janas_m_products(m, NULL, &to, 1);
    m->gpu_off = go;
    m->npu_use = nu;
    if (m->softcap > 0.0f && !m->vs_n)
        for (uint32_t i = 0; i < m->n_vocab; i++)
            logits[i] =
                m->softcap * tanhf(logits[i] / m->softcap);
    m->phase[JANAS_PH_OUTPUT] += now() - td;
    return 0;
}

/* ------------------------------------------------------- the MTP block */

/*
 * As llama.cpp's graph_mtp (PR #28243): each stream of the trunk's residual
 * normalized with weights of its own, beside the token's normalized
 * embedding - "per stream, not pooled: pooling before the projection
 * discards the hyper-connection residual" - projected back to d_model: the
 * block's own streams; then its layer as the trunk's, its attention dense
 * (QSA left for later there too, "a numerical superset below the
 * 2048-token budget"); its streams kept for the next draft, then its final
 * mix.
 */
struct mtp_prep_job {
    struct janas_llm_model *m;
    const float *hidden;
    uint32_t n;
    float *scratch;
};

static void mtp_prep_worker(void *arg, int tid, int nt)
{
    struct mtp_prep_job *p = arg;
    struct janas_llm_model *m = p->m;
    size_t dm = m->d_model, hd = (size_t)m->hc_n * dm, nbc = 2 * dm / JANAS_QK;
    const float *en = f32(m, m->enorm), *hn = f32(m, m->hnorm);
    float *c = p->scratch + (size_t)tid * 2 * dm;
    for (uint32_t j = (uint32_t)tid; j < p->n; j += (uint32_t)nt) {
        rms_norm(c, m->x + (size_t)j * dm, en, (uint32_t)dm, m->eps);
        for (uint32_t s = 0; s < m->hc_n; s++) {
            rms_norm(c + dm, p->hidden + (size_t)j * hd + s * dm,
                     hn + s * dm, (uint32_t)dm, m->eps);
            janas_q8k_quantize(c, m->catq + ((size_t)j * m->hc_n + s) * nbc,
                               (uint32_t)(2 * dm));
        }
    }
}

int janas_m_hc_mtp(struct janas_llm_model *m, const float *hidden, uint32_t n,
                   uint32_t pos0, uint32_t first, float *logits,
                   int all_logits)
{
    size_t dm = m->d_model, hd = (size_t)m->hc_n * dm;
    const struct layer *ly = &m->mtp_layer;
    if (n >= 64u && m->compute) {
        int nthreads = janas_pool_active(m->compute);
        if (nthreads < 1)
            nthreads = 1;
        float *scratch = malloc((size_t)nthreads * 2 * dm * sizeof(float));
        if (!scratch)
            return -1;
        struct mtp_prep_job pj = {m, hidden, n, scratch};
        janas_pool_run(m->compute, mtp_prep_worker, &pj);
        free(scratch);
    } else { /* a few tokens (drafts): the plain loop, no pool wake */
        size_t nbc = 2 * dm / JANAS_QK;
        const float *en = f32(m, m->enorm), *hn = f32(m, m->hnorm);
        float *c = m->cat;
        for (uint32_t j = 0; j < n; j++) {
            rms_norm(c, m->x + (size_t)j * dm, en, (uint32_t)dm, m->eps);
            for (uint32_t s = 0; s < m->hc_n; s++) {
                rms_norm(c + dm, hidden + (size_t)j * hd + s * dm,
                         hn + s * dm, (uint32_t)dm, m->eps);
                janas_q8k_quantize(c,
                                   m->catq + ((size_t)j * m->hc_n + s) * nbc,
                                   (uint32_t)(2 * dm));
            }
        }
    }
    /* stream s of token j at row j hc_n + s: the residual's layout */
    struct janas_matvec_task tp = {.type = (int)m->eh_proj->type,
                                   .w = data(m, m->eh_proj),
                                   .x = m->catq,
                                   .y = m->hc_res,
                                   .rows = dm,
                                   .cols = 2 * dm,
                                   .n_vec = (size_t)n * m->hc_n};
    janas_m_products(m, janas_m_gpu(m, 0), &tp, 1);
    if (!all_logits && n >= 64u && m->gtok_mtp_state == 1) {
        int g = janas_m_mtp_gpu_layer(m, n, pos0, first, logits != NULL,
                                      logits);
        if (g != 0)
            return g;
    }
    hc_mix(m, ly->hc_norm[0], ly->hc_down[0], ly->hc_up[0], ly->hc_inject[0],
           ly->cpu_hc_down[0], ly->cpu_hc_up[0], ly->cpu_hc_inject[0], 0, n);
    memset(m->x, 0, (size_t)n * dm * sizeof(float));
    janas_m_attn_layer(m, ly, n, pos0);
    if (n > 1 && !all_logits && !getenv("JANAS_MTP_BATCH_FULL")) {
        /* Blockspec's MtpPrefillBlock: the batch's attention fills the MTP
           KV cache for every row, but only the last row's streams go on
           through the combine, the feed-forward, the MoE and the head. */
        hc_mix_comb(m, ly->hc_norm[1], ly->hc_down[1], ly->hc_up[1],
                    ly->hc_inject[1], ly->cpu_hc_down[1], ly->cpu_hc_up[1],
                    ly->cpu_hc_inject[1], n - 1, n, m->x);
        memcpy(m->xn, m->xn + (size_t)(n - 1) * dm, dm * sizeof(float));
        memcpy(m->xq, m->xq + (size_t)(n - 1) * (dm / JANAS_QK),
               (dm / JANAS_QK) * sizeof(*m->xq));
        if (m->precise_2pass && m->xq2)
            memcpy(m->xq2, m->xq2 + (size_t)(n - 1) * (dm / JANAS_QK),
                   (dm / JANAS_QK) * sizeof(*m->xq2));
        memset(m->x, 0, dm * sizeof(float));
        if (janas_m_moe_block(m, ly, m->mtp_cache, m->mtp_jl, m->mtp_cl, 1,
                              MOE_ALL) != 0)
            return -1;
        hc_combine_row(m, n - 1, m->x);
        memcpy(m->mtp_hid + (size_t)(n - 1) * hd,
               m->hc_res + (size_t)(n - 1) * hd, hd * sizeof(float));
        hc_mix(m, m->mtp_hco_norm, m->mtp_hco_down, m->mtp_hco_up, NULL,
               m->cpu_mtp_hco_down, m->cpu_mtp_hco_up, NULL, n - 1, n);
        return 0;
    }
    hc_mix_comb(m, ly->hc_norm[1], ly->hc_down[1], ly->hc_up[1],
                ly->hc_inject[1], ly->cpu_hc_down[1], ly->cpu_hc_up[1],
                ly->cpu_hc_inject[1], 0, n, m->x);
    memset(m->x, 0, (size_t)n * dm * sizeof(float));
    if (janas_m_moe_block(m, ly, m->mtp_cache, m->mtp_jl, m->mtp_cl, n,
                          MOE_ALL) != 0)
        return -1;
    /* the wide streams, which the next draft step reads (h_nextn) */
    if (first == 0) {
        hc_mix_comb(m, m->mtp_hco_norm, m->mtp_hco_down, m->mtp_hco_up, NULL,
                    m->cpu_mtp_hco_down, m->cpu_mtp_hco_up, NULL, first, n,
                    m->x);
        memcpy(m->mtp_hid, m->hc_res, (size_t)n * hd * sizeof(float));
    } else {
        hc_combine(m, n);
        memcpy(m->mtp_hid, m->hc_res, (size_t)n * hd * sizeof(float));
        hc_mix(m, m->mtp_hco_norm, m->mtp_hco_down, m->mtp_hco_up, NULL,
               m->cpu_mtp_hco_down, m->cpu_mtp_hco_up, NULL, first, n);
    }
    /* Blockspec's attention-drift fix: keep the recursive draft hidden
       states norm-bounded when a step chains on its own output. The logits
       above were made from the unnormalized streams, as there; only the
       hidden handed to the next draft step is normalized, per stream with
       unit weight (BLOCKSPEC_MTP_POSTNORM=0 or JANAS_MTP_POSTNORM=0 turns
       it off for A/B runs). */
    if (n == 1) {
        static int postnorm = -1;
        if (postnorm < 0) {
            const char *e = getenv("JANAS_MTP_POSTNORM");
            if (!e || !*e)
                e = getenv("BLOCKSPEC_MTP_POSTNORM");
            postnorm = !(e && e[0] == '0');
        }
        if (postnorm) {
            for (uint32_t s = 0; s < m->hc_n; s++) {
                float *v = m->mtp_hid + (size_t)s * dm;
                double ss = 0.0;
                for (size_t i = 0; i < dm; i++)
                    ss += (double)v[i] * v[i];
                float scale = 1.0f / sqrtf((float)(ss / (double)dm) + m->eps);
                for (size_t i = 0; i < dm; i++)
                    v[i] *= scale;
            }
        }
    }
    return 0;
}

/* ---------------------------------------------------- the n-gram layer */

/* token at position p of sequence sq (ng_hi and what came before it, in
   the ring) */
static int32_t ring_tok(const struct janas_llm_model *m,
                        const struct janas_seq *sq, uint32_t p)
{
    return sq->ng_tok[p % m->ng_cap];
}

/* the rows of the table the token at position p reads: heads in the order
   of the lengths, 2 first */
static void ng_rows(const struct janas_llm_model *m, const struct janas_seq *sq,
                    uint32_t p, uint32_t *row)
{
    int64_t ctx[JANAS_NG_MAX_LEN];
    ctx[0] = ring_tok(m, sq, p);
    int cut = 0;
    for (uint32_t s = 1; s < m->ng_len; s++) {
        /* the token s back; none before the start: EOS from there on, as
           an EOS among them - not the token's own */
        int32_t t = !cut && p >= s ? ring_tok(m, sq, p - s) : -1;
        cut = cut || t < 0 || t == m->ng_eos;
        ctx[s] = cut ? m->ng_eos : t;
    }
    for (uint32_t len = 2; len <= m->ng_len; len++) {
        uint64_t mixed = (uint64_t)ctx[0] * m->ng_mult[0];
        for (uint32_t j = 1; j < len; j++)
            mixed ^= (uint64_t)ctx[j] * m->ng_mult[j];
        for (uint32_t g = 0; g < m->ng_per; g++) {
            uint32_t h = (len - 2) * m->ng_per + g;
            row[h] = (uint32_t)(mixed % m->ng_vocab[h]) + m->ng_off[h];
        }
    }
}

static void ng_rows_ex(const struct janas_llm_model *m,
                       const struct janas_seq *sq, const int32_t *tokens,
                       uint32_t n, uint32_t pos0, uint32_t p, uint32_t *row);

/* Ask the kernel to bring this block's n-gram rows into memory before the
   n-gram layer reads them (CPU decode: overlaps with the layers before it). */
void janas_m_hc_ple_prefetch(struct janas_llm_model *m, const int32_t *tokens,
                             uint32_t n, uint32_t pos0)
{
    if (!m || !m->ng_rows || m->ng_layer >= m->n_layer || !tokens || !n ||
        m->ngl || m->ple_ram)
        return;
    uint32_t heads = (m->ng_len - 1) * m->ng_per;
    size_t rb = janas_qtype_row_bytes((int)m->ng_tab->type, m->ng_dim);
    if (!heads || !rb || !m->cur)
        return;
    uint32_t rows[JANAS_NG_MAX_HEADS * 8];
    uint32_t total = 0;
    for (uint32_t j = 0; j < n && total + heads <= sizeof(rows) / sizeof(*rows); j++) {
        ng_rows_ex(m, m->cur, tokens, n, pos0, pos0 + j, rows + total);
        total += heads;
    }
    if (total)
        janas_prefetch_rows(m->ng_rows, rows, total, rb);
}

/* a token's embeddings: its rows of the table, read from the file */
static int ng_embed(struct janas_llm_model *m, const struct janas_seq *sq,
                    uint32_t p, float *e)
{
    uint32_t row[JANAS_NG_MAX_HEADS], heads = (m->ng_len - 1) * m->ng_per;
    ng_rows(m, sq, p, row);
    if (m->ngl) { /* LookAtMyQuant's (lamq.h) */
        for (uint32_t h = 0; h < heads; h++)
            if (janas_lamq_ple_row(m->ngl, m->ngl_bucket, m->ngl_prefix,
                                   m->ngl_sin, m->ple_ram ? -1 : m->j.fd,
                                   m->ple_ram
                                       ? (uint64_t)(uintptr_t)data(m, m->ng_tab)
                                       : m->ng_tab->offset,
                                   row[h], e + (size_t)h * m->ng_dim) != 0)
                return -1;
        return 0;
    }
    size_t rb = janas_qtype_row_bytes((int)m->ng_tab->type, m->ng_dim);
    for (uint32_t h = 0; h < heads; h++) {
        if (m->ple_ram) { /* the table in memory (janas_llm_options) */
            janas_dequantize((int)m->ng_tab->type,
                             (const uint8_t *)data(m, m->ng_tab) +
                                 (uint64_t)row[h] * rb,
                             e + (size_t)h * m->ng_dim, m->ng_dim);
            continue;
        }
        if (m->ng_rows) {
            janas_dequantize((int)m->ng_tab->type,
                             m->ng_rows + (uint64_t)row[h] * rb,
                             e + (size_t)h * m->ng_dim, m->ng_dim);
            continue;
        }
        if (janas_jns_pread(&m->j, m->ng_raw, rb,
                            m->ng_tab->offset + (uint64_t)row[h] * rb) != 0)
            return -1;
        janas_dequantize((int)m->ng_tab->type, m->ng_raw,
                         e + (size_t)h * m->ng_dim, m->ng_dim);
    }
    return 0;
}

/* the n-gram table's rows of one piece, read and dequantized by the pool:
   a token reads one small row per head from the file, and the reads'
   latency paid one after the other was outside the eight phases' time */
#define NG_EMBED_RAW 4096
struct ng_embed_job {
    struct janas_llm_model *m;
    const uint32_t *rows; /* n * heads, token-major */
    uint32_t r0, n, heads;
    size_t rb;
    atomic_int err;
};

static void ng_embed_worker(void *arg, int tid, int n_threads)
{
    struct ng_embed_job *j = arg;
    struct janas_llm_model *m = j->m;
    size_t dm = m->d_model, dim = m->ng_dim;
    uint8_t raw[NG_EMBED_RAW];
    uint32_t total = j->n * j->heads;
    for (uint32_t it = (uint32_t)tid; it < total; it += (uint32_t)n_threads) {
        if (atomic_load_explicit(&j->err, memory_order_relaxed))
            return;
        uint32_t jj = it / j->heads, h = it % j->heads;
        uint32_t row = j->rows[it];
        const uint8_t *src;
        if (m->ng_rows) {
            src = m->ng_rows + (uint64_t)row * j->rb;
        } else {
            if (janas_jns_pread(&m->j, raw, j->rb,
                                m->ng_tab->offset +
                                    (uint64_t)row * j->rb) != 0) {
                atomic_store_explicit(&j->err, 1, memory_order_relaxed);
                return;
            }
            src = raw;
        }
        janas_dequantize(
            (int)m->ng_tab->type, src,
            m->ng_emb + (size_t)(j->r0 + jj) * dm + (size_t)h * dim, dim);
    }
}

/* the embeddings of tokens pos0 .. pos0 + n - 1 into ng_emb rows r0 on */
static int ng_embed_batch(struct janas_llm_model *m, struct janas_seq *sq,
                          uint32_t pos0, uint32_t r0, uint32_t n)
{
    uint32_t heads = (m->ng_len - 1) * m->ng_per;
    size_t rb = janas_qtype_row_bytes((int)m->ng_tab->type, m->ng_dim);
    int mapped = m->ng_rows != NULL && !m->ngl && !m->ple_ram;
    int parallel = !m->ngl && !m->ple_ram && m->compute && rb &&
                   rb <= NG_EMBED_RAW && (uint64_t)n * heads >= 2;
    if (parallel) {
        uint32_t total = n * heads;
        uint32_t *rows = malloc((size_t)total * sizeof(*rows));
        if (rows) {
            for (uint32_t j = 0; j < n; j++) {
                uint32_t tmp[JANAS_NG_MAX_HEADS];
                ng_rows(m, sq, pos0 + j, tmp);
                memcpy(rows + (size_t)j * heads, tmp,
                       (size_t)heads * sizeof(*tmp));
            }
            if (mapped)
                janas_prefetch_rows(m->ng_rows, rows, total, rb);
            struct ng_embed_job job = {.m = m,
                                       .rows = rows,
                                       .r0 = r0,
                                       .n = n,
                                       .heads = heads,
                                       .rb = rb};
            atomic_init(&job.err, 0);
            janas_pool_run(m->compute, ng_embed_worker, &job);
            int failed = atomic_load_explicit(&job.err, memory_order_relaxed);
            free(rows);
            return failed ? -1 : 0;
        }
    }
    for (uint32_t j = 0; j < n; j++)
        if (ng_embed(m, sq, pos0 + j,
                     m->ng_emb + (size_t)(r0 + j) * m->d_model) != 0)
            return -1;
    return 0;
}

/* a piece of the pass: rows r0 .. r0 + n - 1 of the block, positions pos0
   on, of sequence sq */
struct ng_job {
    struct janas_llm_model *m;
    const struct layer *ly;
    struct janas_seq *sq;
    uint32_t r0, n, pos0;
};

/* the streams' gates, the gated values and the conv's inputs */
static void gate_worker(void *arg, int tid, int n_threads)
{
    struct ng_job *a = arg;
    struct janas_llm_model *m = a->m;
    const struct layer *ly = a->ly;
    size_t dm = m->d_model, hd = m->hc_n * dm;
    const float *nk = f32(m, ly->ng_nkey), *nq = f32(m, ly->ng_nquery),
                *nc = f32(m, ly->ng_nconv);
    float isd = 1.0f / sqrtf((float)dm);
    uint32_t hc = m->hc_n, total = a->n * hc;
    for (uint32_t it = (uint32_t)tid; it < total; it += (uint32_t)n_threads) {
        uint32_t i = it / hc, c = it % hc;
        uint32_t j = a->r0 + i;
        float *key = m->ng_kq + j * hd, *gv = m->ng_gv + j * hd;
        float *in = a->sq->ng_hist + (size_t)((a->pos0 + i) % m->ng_cap) * hd;
        const float *val = m->ng_val + j * dm;
        float *kc = key + c * dm, *g = gv + c * dm;
        rms_norm(kc, kc, nk + c * dm, (uint32_t)dm, m->eps);
        /* the stream as a query, normalized, into gv for a moment */
        rms_norm(g, m->hc_res + j * hd + c * dm, nq + c * dm, (uint32_t)dm,
                 m->eps);
        double dot = 0.0;
        for (size_t k = 0; k < dm; k++)
            dot += (double)kc[k] * g[k];
        float s = (float)dot * isd;
        float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        float gt = sigmoid(s > 0 ? mag : s < 0 ? -mag : 0.0f);
        for (size_t k = 0; k < dm; k++)
            g[k] = val[k] * gt;
        rms_norm(in + c * dm, g, nc + c * dm, (uint32_t)dm, m->eps);
    }
}

/* the conv over positions, dilated by ng_len, its silu, and the streams'
   new values: stream += gated value + silu(conv). Channels are independent:
   a chunk of them is a work item, so a single token fills the pool. */
#define NG_CONV_CHUNK 64
static void conv_worker(void *arg, int tid, int n_threads)
{
    struct ng_job *a = arg;
    struct janas_llm_model *m = a->m;
    const float *w = a->ly->ng_conv;
    const float *hist = a->sq->ng_hist;
    size_t hd = (size_t)m->hc_n * m->d_model, K = m->ng_kernel;
    uint32_t chunks = (uint32_t)((hd + NG_CONV_CHUNK - 1) / NG_CONV_CHUNK);
    uint32_t total = a->n * chunks;
    for (uint32_t it = (uint32_t)tid; it < total; it += (uint32_t)n_threads) {
        uint32_t i = it / chunks, ch = it % chunks;
        uint32_t j = a->r0 + i, p = a->pos0 + i;
        const float *tap[8];
        for (size_t k = 0; k < K; k++) {
            /* tap k reads (K - 1 - k) * ng_len positions back */
            uint32_t back = (uint32_t)(K - 1 - k) * m->ng_len;
            tap[k] = p >= back ? hist + (size_t)((p - back) % m->ng_cap) * hd
                               : NULL; /* before the start: zeros */
        }
        float *s = m->hc_res + j * hd;
        const float *gv = m->ng_gv + j * hd;
        size_t c0 = (size_t)ch * NG_CONV_CHUNK;
        size_t c1 = c0 + NG_CONV_CHUNK < hd ? c0 + NG_CONV_CHUNK : hd;
        for (size_t c = c0; c < c1; c++) {
            float acc = 0.0f;
            for (size_t k = 0; k < K; k++) {
                float term = tap[k] ? w[c * K + k] * tap[k][c] : 0.0f;
                acc = k ? acc + term : term;
            }
            float silu = acc / (1.0f + janas_expf(-acc));
            s[c] += gv[c] + silu;
        }
    }
}

/* a piece's tokens into its sequence's ring and their embeddings into rows
   r0 on of ng_emb */
static int ng_begin(struct janas_llm_model *m, struct janas_seq *sq,
                    const int32_t *tokens, uint32_t r0, uint32_t n,
                    uint32_t pos0)
{
    uint32_t hist = (m->ng_kernel - 1) * m->ng_len;
    uint32_t need = pos0 < hist ? 0 : pos0 - hist; /* oldest position read */
    if (pos0 == 0)
        sq->ng_hi = 0;
    /* the history must be there: not past what the ring has seen, nor
       older than it keeps */
    if (pos0 > sq->ng_hi ||
        (pos0 && sq->ng_hi > m->ng_cap && need < sq->ng_hi - m->ng_cap))
        return -1;
    for (uint32_t j = 0; j < n; j++)
        sq->ng_tok[(pos0 + j) % m->ng_cap] = tokens[j];
    return ng_embed_batch(m, sq, pos0, r0, n);
}

int janas_m_hc_ng_begin(struct janas_llm_model *m, const int32_t *tokens,
                        uint32_t n, uint32_t pos0)
{
    if (m->ng_layer >= m->n_layer)
        return 0;
    return ng_begin(m, m->cur, tokens, 0, n, pos0);
}

/* PLE read_ahead: the rows the next block's tokens will read, by the
   same hash as ng_rows, from tokens[pos0 .. pos0 + n) (the block on the
   ring before pos0 for the context that reaches before it) */
static int32_t ng_tok_ex(const struct janas_llm_model *m,
                         const struct janas_seq *sq, const int32_t *tokens,
                         uint32_t n, uint32_t pos0, uint32_t p)
{
    if (p >= pos0 && p - pos0 < n)
        return tokens[p - pos0];
    return ring_tok(m, sq, p);
}

static void ng_rows_ex(const struct janas_llm_model *m,
                       const struct janas_seq *sq, const int32_t *tokens,
                       uint32_t n, uint32_t pos0, uint32_t p, uint32_t *row)
{
    int64_t ctx[JANAS_NG_MAX_LEN];
    ctx[0] = ng_tok_ex(m, sq, tokens, n, pos0, p);
    int cut = 0;
    for (uint32_t s = 1; s < m->ng_len; s++) {
        int32_t t = !cut && p >= s
                        ? ng_tok_ex(m, sq, tokens, n, pos0, p - s)
                        : -1;
        cut = cut || t < 0 || t == m->ng_eos;
        ctx[s] = cut ? m->ng_eos : t;
    }
    for (uint32_t len = 2; len <= m->ng_len; len++) {
        uint64_t mixed = (uint64_t)ctx[0] * m->ng_mult[0];
        for (uint32_t j = 1; j < len; j++)
            mixed ^= (uint64_t)ctx[j] * m->ng_mult[j];
        for (uint32_t g = 0; g < m->ng_per; g++) {
            uint32_t h = (len - 2) * m->ng_per + g;
            row[h] = (uint32_t)(mixed % m->ng_vocab[h]) + m->ng_off[h];
        }
    }
}

struct ple_ahead_job {
    struct janas_llm_model *m;
    uint32_t *rows;
    uint32_t nrows;
    size_t rb;
};

static void *ple_ahead_main(void *arg)
{
    struct ple_ahead_job *j = arg;
    struct janas_llm_model *m = j->m;
    size_t rb = j->rb;
    uint8_t *buf = malloc(rb + 64);
    if (buf) {
        uint64_t base = m->ng_tab->offset;
        for (uint32_t i = 0; i < j->nrows; i++)
            (void)janas_jns_pread(&m->j, buf, rb,
                                  base + (uint64_t)j->rows[i] * rb);
        free(buf);
    }
    free(j->rows);
    free(j);
    return NULL;
}

void janas_m_hc_ple_ahead(struct janas_llm_model *m, const int32_t *tokens,
                          uint32_t n, uint32_t pos0, uint32_t t0,
                          uint32_t count)
{
    if (!m || m->ng_layer >= m->n_layer || !m->ng_tab || m->ple_ram ||
        m->ngl || t0 >= n || !count)
        return;
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("JANAS_PLE_AHEAD");
        on = !e || atoi(e) != 0;
    }
    if (!on)
        return;
    if (m->ple_ahead_busy) {
        pthread_join(m->ple_ahead_thr, NULL);
        m->ple_ahead_busy = 0;
    }
    uint32_t heads = (m->ng_len - 1) * m->ng_per;
    size_t rb = janas_qtype_row_bytes((int)m->ng_tab->type, m->ng_dim);
    if (!heads || !rb || rb > 8192)
        return;
    if (count > n - t0)
        count = n - t0;
    size_t nrows = (size_t)count * heads;
    uint32_t *rows = malloc(nrows * sizeof(*rows));
    struct ple_ahead_job *j = malloc(sizeof(*j));
    if (!rows || !j) {
        free(rows);
        free(j);
        return;
    }
    for (uint32_t i = 0; i < count; i++)
        ng_rows_ex(m, m->cur, tokens, n, pos0, pos0 + t0 + i,
                   rows + (size_t)i * heads);
    j->m = m;
    j->rows = rows;
    j->nrows = (uint32_t)nrows;
    j->rb = rb;
    if (pthread_create(&m->ple_ahead_thr, NULL, ple_ahead_main, j) == 0)
        m->ple_ahead_busy = 1;
    else {
        free(rows);
        free(j);
    }
}

/* the pieces of the pass (janas_llm_model_forward_parts), each on its own
   sequence's rings; one on m->cur otherwise */
static uint32_t ng_pieces(struct janas_llm_model *m, const int32_t *tokens,
                          uint32_t n, uint32_t pos0, struct ng_job *job,
                          const struct layer *ly)
{
    if (janas_m_on_cur(m)) {
        job[0] = (struct ng_job){
            .m = m, .ly = ly, .sq = m->cur, .r0 = 0, .n = n, .pos0 = pos0};
        (void)tokens;
        return 1;
    }
    for (uint32_t i = 0; i < m->n_parts; i++)
        job[i] = (struct ng_job){.m = m,
                                 .ly = ly,
                                 .sq = m->parts[i].seq,
                                 .r0 = m->part_row0[i],
                                 .n = m->parts[i].n,
                                 .pos0 = m->parts[i].pos0};
    return m->n_parts;
}

static int ng_layer(struct janas_llm_model *m, const struct layer *ly,
                    const int32_t *tokens, uint32_t n, uint32_t pos0)
{
    struct ng_job one, *job = &one;
    if (!janas_m_on_cur(m) && !(job = malloc(m->n_parts * sizeof(*job))))
        return -1;
    uint32_t np = ng_pieces(m, tokens, n, pos0, job, ly);
    for (uint32_t i = 0; i < np; i++)
        if (ng_begin(m, job[i].sq, tokens + job[i].r0, job[i].r0, job[i].n,
                     job[i].pos0) != 0) {
            if (job != &one)
                free(job);
            return -1;
        }
    size_t dm = m->d_model;
    float *eb = m->ng_emb + (size_t)m->blk * dm;
    const struct janas_jns_tensor *ngk = ly->cpu_ng_key ? ly->cpu_ng_key
                                                        : ly->ng_key;
    const struct janas_jns_tensor *ngv = ly->cpu_ng_value ? ly->cpu_ng_value
                                                          : ly->ng_value;
    const int ng_bsq = ly->cpu_ng_key && ly->cpu_ng_value;
    if (!ng_bsq)
        to_bf16(m->ng_emb, eb, (size_t)n * dm);
    if (dm % JANAS_QK == 0 && plain_quantized(m, ngk) &&
        plain_quantized(m, ngv)) {
        size_t nb = dm / JANAS_QK;
        for (uint32_t j = 0; j < n; j++)
            janas_q8k_quantize(m->ng_emb + (size_t)j * dm,
                               m->ng_q + (size_t)j * nb, (uint32_t)dm);
        struct janas_matvec_task tkv[2] = {
            {.type = (int)ngk->type,
             .w = hc_data(m, ngk),
             .x = m->ng_q,
             .y = m->ng_kq,
             .rows = (uint32_t)ngk->dims[1],
             .cols = dm,
             .n_vec = n,
             .x_stride = nb},
            {.type = (int)ngv->type,
             .w = hc_data(m, ngv),
             .x = m->ng_q,
             .y = m->ng_val,
             .rows = (uint32_t)ngv->dims[1],
             .cols = dm,
             .n_vec = n,
             .x_stride = nb}};
        janas_m_products(m, janas_m_gpu(m, 0), tkv, 2);
    } else {
        product(m, ngk, m->ng_emb, eb, m->ng_q, m->ng_kq, n, 1.0f);
        product(m, ngv, m->ng_emb, eb, m->ng_q, m->ng_val, n, 1.0f);
    }
    /* each piece's gates first, then its conv, which reads the inputs the
       gates wrote for the positions before */
    for (uint32_t i = 0; i < np; i++) {
        if (m->compute)
            janas_pool_run(m->compute, gate_worker, &job[i]);
        else
            gate_worker(&job[i], 0, 1);
        if (m->compute)
            janas_pool_run(m->compute, conv_worker, &job[i]);
        else
            conv_worker(&job[i], 0, 1);
        job[i].sq->ng_hi = job[i].pos0 + job[i].n;
    }
    if (job != &one)
        free(job);
    return 0;
}

int janas_m_hc_ng(struct janas_llm_model *m, const struct layer *ly,
                  const int32_t *tokens, uint32_t n, uint32_t pos0)
{
    return ng_layer(m, ly, tokens, n, pos0);
}

/*
 * The context moved along (janas_llm_model_shift): positions keep .. keep +
 * drop - 1 forgotten, those after them drop places down. The conv's
 * history is a summary of the last positions, as llama.cpp keeps it in its
 * recurrent state: the last ones, whatever their places, are moved to their
 * new places - from a copy, since in the ring a place may still hold an
 * entry to be moved - and the tokens with them.
 */
int janas_m_hc_shift(struct janas_llm_model *m, uint32_t keep, uint32_t drop,
                     uint32_t n_kv)
{
    if (m->ng_layer >= m->n_layer || n_kv == 0)
        return 0;
    struct janas_seq *sq = m->cur;
    uint32_t hist = (m->ng_kernel - 1) * m->ng_len, n = n_kv - drop;
    uint32_t from = n > hist ? n - hist : 0;
    size_t hd = (size_t)m->hc_n * m->d_model;
    /* the ring must reach n_kv (places past it, drafts taken back, are
       computed again) and still hold every place read */
    if (sq->ng_hi < n_kv)
        return -1;
    float *tmp = malloc((size_t)(n - from) * hd * sizeof(float));
    int32_t *tok = malloc((size_t)(n - from) * sizeof(int32_t) + 1);
    if (!tmp || !tok) {
        free(tmp);
        free(tok);
        return -1;
    }
    for (uint32_t q = from; q < n; q++) {
        uint32_t old = q < keep ? q : q + drop; /* where it was */
        if (sq->ng_hi > m->ng_cap && old < sq->ng_hi - m->ng_cap) {
            free(tmp);
            free(tok);
            return -1;
        }
        memcpy(tmp + (size_t)(q - from) * hd,
               sq->ng_hist + (size_t)(old % m->ng_cap) * hd,
               hd * sizeof(float));
        tok[q - from] = sq->ng_tok[old % m->ng_cap];
    }
    for (uint32_t q = from; q < n; q++) {
        memcpy(sq->ng_hist + (size_t)(q % m->ng_cap) * hd,
               tmp + (size_t)(q - from) * hd, hd * sizeof(float));
        sq->ng_tok[q % m->ng_cap] = tok[q - from];
    }
    free(tmp);
    free(tok);
    sq->ng_hi = n;
    return 0;
}

/* ------------------------------------------------------------ the layers */

void janas_m_hc_start(struct janas_llm_model *m, uint32_t n)
{
    size_t dm = m->d_model, hd = (size_t)m->hc_n * dm;
    /* every stream starts as the embedding */
    for (uint32_t j = 0; j < n; j++)
        for (uint32_t c = 0; c < m->hc_n; c++)
            memcpy(m->hc_res + j * hd + c * dm, m->x + j * dm,
                   dm * sizeof(float));
}

int janas_m_hc_layer(struct janas_llm_model *m, uint32_t l,
                     const int32_t *tokens, uint32_t n, uint32_t pos0)
{
    size_t dm = m->d_model, hd = (size_t)m->hc_n * dm;
    (void)hd;
    m->ana_layer = l;
    const struct layer *ly = &m->layers[l];
    if (l == m->ng_layer && ng_layer(m, ly, tokens, n, pos0) != 0)
        return -1;
    hc_mix(m, ly->hc_norm[0], ly->hc_down[0], ly->hc_up[0], ly->hc_inject[0],
           ly->cpu_hc_down[0], ly->cpu_hc_up[0], ly->cpu_hc_inject[0], 0, n);
    trace_row(m, "hc_attn_mixed", m->xn + (size_t)(n - 1) * dm, (uint32_t)dm);
    /* the sublayers add their outputs to x: zero, the output alone */
    memset(m->x, 0, (size_t)n * dm * sizeof(float));
    if (ly->rec)
        janas_m_rec_layer(m, ly, n);
    else
        janas_m_attn_layer(m, ly, n, pos0);
    hc_mix_comb(m, ly->hc_norm[1], ly->hc_down[1], ly->hc_up[1],
                ly->hc_inject[1], ly->cpu_hc_down[1], ly->cpu_hc_up[1],
                ly->cpu_hc_inject[1], 0, n, m->x);
    trace_row(m, "hc_ffn_mixed", m->xn + (size_t)(n - 1) * dm, (uint32_t)dm);
    memset(m->x, 0, (size_t)n * dm * sizeof(float));
    if (janas_m_moe_block(m, ly, m->cache, &m->j.layers[l], l, n, MOE_ALL) != 0)
        return -1;
    trace_row(m, "ffn_out", m->x + (size_t)(n - 1) * dm, (uint32_t)dm);
    hc_combine(m, n);
    if (m->trace) {
        /* JANAS_TRACE=1: the last stream after each layer, last token,
           as llama.cpp's l_last row (job/tests/c/layer_trace.c) */
        const float *v = m->hc_res + (size_t)(n - 1) * hd + hd - dm;
        double nn = 0;
        for (size_t i = 0; i < dm; i++)
            nn += (double)v[i] * v[i];
        fprintf(stderr, "l_out-%-3u norm %10.4f  %9.4f %9.4f %9.4f %9.4f\n", l,
                sqrt(nn), v[0], v[1], v[2], v[3]);
        /* JANAS_TRACE=3: every stream, the first one first */
        for (uint32_t st = 0; m->trace >= 3 && st < m->hc_n; st++) {
            const float *w = m->hc_res + (size_t)(n - 1) * hd + st * dm;
            double sn = 0;
            for (size_t i = 0; i < dm; i++)
                sn += (double)w[i] * w[i];
            fprintf(stderr, "l_stream-%u-%-3u norm %10.4f  %9.4f %9.4f %9.4f\n",
                    st, l, sqrt(sn), w[0], w[1], w[2]);
        }
    }
    return 0;
}

int janas_m_hc_layers(struct janas_llm_model *m, const int32_t *tokens,
                      uint32_t n, uint32_t pos0)
{
    /* the whole layers on the NPU, where the pass has it */
    int r = janas_m_npu_hc(m, tokens, n, pos0);
    if (r == 0)
        return 0;
    if (r == -2)
        return -1;
    janas_m_hc_start(m, n);
    for (uint32_t l = 0; l < m->n_layer; l++)
        if (janas_m_hc_layer(m, l, tokens, n, pos0) != 0)
            return -1;
    return 0;
}
