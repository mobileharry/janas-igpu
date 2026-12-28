/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/* Portions adapted from inferzero (Apache-2.0, Copyright the inferzero authors).
   See docs/inferzero/LICENSE, docs/inferzero/NOTICE and docs/INFERZERO-PORT.md. */
/*
 * gpu_token_hc.c - Qwen3.8-Flash-Next's streams in the whole token on the
 * GPU (gpu_token_impl.h): the mixes that make each sublayer's input from
 * the four streams of the residual, the combines that add its output back,
 * and the n-gram embeddings of its second layer, as model_hc.c computes
 * them. Each mix matrix's product is bf16 or Q8_0 as that matrix's kind
 * says, on inputs rounded to bf16, in dense_mm.comp's tiles; the norms and
 * sums in the GPU's order, NOT bit for bit with the CPU.
 */
#include "gpu_token_impl.h"

#include <stdlib.h>
#include <string.h>

#if defined(JANAS_GPU_SPV) && __has_include(<vulkan/vulkan.h>)

#include "hc_norm.h" /* janas_spv_hc_norm */
#include "hc_inject.h" /* janas_spv_hc_inject */
#include "hc_act.h"  /* janas_spv_hc_act */
#include "hc_mean.h" /* janas_spv_hc_mean */
#include "hc_upmix.h" /* janas_spv_hc_upmix */
#include "hc_upmix_bsq.h" /* janas_spv_hc_upmix_bsq */
#include "hc_comb.h" /* janas_spv_hc_comb */
#include "ng_gate.h" /* janas_spv_ng_gate */
#include "ng_conv.h" /* janas_spv_ng_conv */

/* The precise path's f32 activation inputs to BF16 mixer rows, on with
   the chunk prefill. */
static int precise_mix_f32(void)
{
    static int on = -1;
    if (on < 0) {
        const char *c = getenv("JANAS_CHUNK_PREFILL");
        on = c && atoi(c) > 0;
    }
    return on;
}

void janas_gt_rec_bf16(struct janas_gpu *g, VkPipeline *bound,
                       VkDeviceAddress w, VkDeviceAddress x, VkDeviceAddress y,
                       uint32_t rows, uint32_t cols, uint32_t ys, uint32_t n,
                       float scale)
{
    janas_gt_rec_dense(g, bound, 1, w, x, y, rows, cols, ys, n, scale);
}

void janas_gt_rec_dense(struct janas_gpu *g, VkPipeline *bound, int kind,
                        VkDeviceAddress w, VkDeviceAddress x, VkDeviceAddress y,
                        uint32_t rows, uint32_t cols, uint32_t ys, uint32_t n,
                        float scale)
{
    struct push_dm pd = {
        .rows = rows, .cols = cols, .nv = n, .ys = ys, .scale = scale};
    janas_g_push_addr(pd.w, w);
    janas_g_push_addr(pd.x, x);
    janas_g_push_addr(pd.y, y);
    /* a workgroup a row on a few vectors (dense_mv.comp), tiles else */
    int mv = n <= DENSE_MV_MAX && g->pipe_dv[kind];
    janas_gt_bind(g, bound, mv ? g->pipe_dv[kind] : g->pipe_dm[kind]);
    janas_gt_push(g, &pd, sizeof(pd));
    if (mv)
        g->vkCmdDispatch(g->cb, rows, (n + 3) / 4, 1);
    else
        g->vkCmdDispatch(g->cb, (rows + 63) / 64, (n + 127) / 128, 1);
}

/* x rounded to bf16 into xb (silu 0), or SiLU(x) in place and that into
   xb (silu 1): n floats */
static void rec_act(struct janas_gpu *g, struct janas_gpu_tok *t,
                    VkPipeline *bound, VkDeviceAddress x, VkDeviceAddress xb,
                    uint32_t n, int silu, float scale)
{
    struct push_ha pa = {.n = n, .silu = (uint32_t)silu, .scale = scale};
    janas_g_push_addr(pa.x, x);
    janas_g_push_addr(pa.xb, xb);
    janas_gt_bind(g, bound, t->p_ha);
    janas_gt_push(g, &pa, sizeof(pa));
    g->vkCmdDispatch(g->cb, (n + 255) / 256, 1, 1);
}

void janas_gt_rec_hc_mix(struct janas_gpu *g, struct janas_gpu_tok *t,
                         const struct janas_gpu_tok_model *md,
                         const struct janas_gpu_tok_layer *ly, int k,
                         VkPipeline *bound, VkDeviceAddress xnf, uint32_t n,
                         VkDeviceAddress add_out)
{
    VkDeviceAddress B = t->buf.addr;
    uint32_t dm = md->dm, hc = md->hc, hd = hc * dm, r = md->hc_rank;
    const float *norm = k < 2 ? ly->hc_norm[k] : md->hco_norm;
    const uint16_t *down = k < 2 ? ly->hc_down[k] : md->hco_down,
                   *up = k < 2 ? ly->hc_up[k] : md->hco_up,
                   *inject = k < 2 ? ly->hc_inject[k] : NULL;
    int dk = k < 2 ? ly->hc_down_kind[k] : md->hco_down_kind;
    int uk = k < 2 ? ly->hc_up_kind[k] : md->hco_up_kind;
    int ik = k < 2 ? ly->hc_inject_kind[k] : 0;
    /* each stream normalized, and at bf16 where the mixes read bf16 */
    int f32mix = precise_mix_f32();
    static int shown;
    if (!shown && getenv("JANAS_GPU_VERBOSE")) {
        shown = 1;
        fprintf(stderr,
                "hc mix: dm %u hc %u hd %u r %u kinds d%d u%d i%d inject %d\n",
                dm, hc, hd, r, dk, uk, ik, inject != NULL);
    }
    int q8 = f32mix && dm == 2048 && dk == 2 && uk == 2 &&
             (!inject || ik == 2) && n >= JANAS_GPU_FAST_N &&
             hd % JANAS_QK == 0 && r % JANAS_QK == 0 && g->pipe_mm80;
    int bsq = f32mix && dm == 2048 && dk == 3 && uk == 3 &&
              (!inject || ik == 3) && hd % JANAS_QK == 0 && r % JANAS_QK == 0 &&
              g->pipe_bsq4;
    static int shownq8;
    if (!shownq8 && getenv("JANAS_GPU_VERBOSE")) {
        shownq8 = 1;
        fprintf(stderr, "hc mix q8 %d\n", q8);
    }
    VkDeviceAddress nw_addr =
        janas_gt_addr_of(g, norm, (size_t)hd * 4);
    VkDeviceAddress up_addr = janas_gt_addr_of(
        g, up, janas_gt_hc_bytes(uk, hd, r));
    int use_upmix = q8 && dm == 2048 && hc == 4 && r == 256 && uk == 2 &&
                    nw_addr && up_addr && !getenv("JANAS_HC_UPMIX_OFF");
    int use_ub = bsq && dm == 2048 && hc == 4 && r == 256 && uk == 3 &&
                 nw_addr && up_addr && t->p_hupb &&
                 !getenv("JANAS_HC_UPMIX_OFF");
    int mixup = use_upmix || use_ub;
    struct push_hn pn = {.d = dm, .hc = hc, .eps = md->eps};
    janas_g_push_addr(pn.res, B + t->o_res);
    janas_g_push_addr(pn.w, nw_addr);
    janas_g_push_addr(pn.xn, mixup ? 0 : B + t->o_hxn);
    janas_g_push_addr(pn.rinv, mixup ? B + t->o_hrinv : 0);
    janas_g_push_addr(pn.xb, f32mix ? 0 : B + t->o_hxb);
    janas_g_push_addr(pn.q32, (q8 || bsq) ? B + t->o_hcq32 : 0);
    janas_g_push_addr(pn.out, add_out);
    janas_g_push_addr(pn.inj, add_out ? B + t->o_inj : 0);
    pn.add = add_out ? 1u : 0u;
    pn.noxn = mixup ? 1u : 0u;
    janas_gt_bind(g, bound, t->p_hn);
    janas_gt_push(g, &pn, sizeof(pn));
    g->vkCmdDispatch(g->cb, 1, n, 1);
    janas_g_compute_barrier(g);
    janas_gt_stamp(g, t, PH_HCN);
    /* the gates' low rank: down / hc, its SiLU and bf16; up; and inject
       beside them, on the same input. Each matrix bf16 or Q8_0 by its own
       kind. Q8_0 mixes on a fast prompt: activations quantized to q32 (in
       the norm above) and the integer-dot tiles of q80_mmq */
    if (q8 || bsq) {
        struct janas_matvec_task td = {.type = bsq ? JANAS_BSQ4_DENSE
                                                   : JANAS_Q8_0,
                                       .w = down,
                                       .rows = r,
                                       .cols = hd,
                                       .n_vec = n};
        if (janas_g_record_task(g, bound, &td, r, B + t->o_hcq32,
                                B + t->o_lo, r) != 0) {
            if (bsq)
                return;
            q8 = 0;
        }
    }
    if (!q8 && !bsq)
        janas_gt_rec_dense(g, bound, dk,
                           janas_gt_addr_of(g, down,
                                            janas_gt_hc_bytes(dk, r, hd)),
                           B + (f32mix ? t->o_hxn : t->o_hxb), B + t->o_lo,
                           r, hd, r, n, 1.0f / (float)hc);
    if (inject) {
        int dj = 0;
        if (bsq) {
            struct janas_matvec_task ti = {.type = JANAS_BSQ4_DENSE,
                                           .w = inject,
                                           .rows = hc,
                                           .cols = hd,
                                           .n_vec = n};
            if (janas_g_record_task(g, bound, &ti, hc, B + t->o_hcq32,
                                    B + t->o_inj, hc) != 0)
                return;
            dj = 1;
        } else if (q8 && t->p_inj && hc <= 4) {
            struct push_inj pi = {.rows = hc,
                                  .nb = hd / JANAS_QK,
                                  .nv = n,
                                  .xs = hd / JANAS_QK,
                                  .ys = hc};
            janas_g_push_addr(
                pi.w, janas_gt_addr_of(g, inject,
                                       janas_gt_hc_bytes(ik, hc, hd)));
            janas_g_push_addr(pi.x, B + t->o_hcq32);
            janas_g_push_addr(pi.y, B + t->o_inj);
            janas_gt_bind(g, bound, t->p_inj);
            janas_gt_push(g, &pi, sizeof(pi));
            g->vkCmdDispatch(g->cb, 1, (n + 31) / 32, 1);
            dj = 1;
        }
        if (!dj)
            janas_gt_rec_dense(g, bound, ik,
                               janas_gt_addr_of(g, inject,
                                                janas_gt_hc_bytes(ik, hc, hd)),
                               B + (f32mix ? t->o_hxn : t->o_hxb),
                               B + t->o_inj, hc, hd, hc, n, 1.0f);
    }
    janas_g_compute_barrier(g);
    rec_act(g, t, bound, B + t->o_lo, (q8 || bsq) ? 0 : B + t->o_lob, n * r,
            1, (q8 || bsq) ? 1.0f / (float)hc : 0.0f);
    janas_g_compute_barrier(g);
    if (mixup) {
        janas_gt_rec_quant32(g, t, bound, B + t->o_lo, B + t->o_hcq32, r, n,
                             0.0f);
        struct push_hup pu = {.n = n, .dm = dm, .hc = hc, .mode = 1u};
        janas_g_push_addr(pu.w, up_addr);
        janas_g_push_addr(pu.x, B + t->o_hcq32);
        janas_g_push_addr(pu.res, B + t->o_res);
        janas_g_push_addr(pu.rinv, B + t->o_hrinv);
        janas_g_push_addr(pu.xn, 0);
        janas_g_push_addr(pu.nw, nw_addr);
        janas_g_push_addr(pu.out, xnf);
        janas_gt_bind(g, bound, use_ub ? t->p_hupb : t->p_hup);
        janas_gt_push(g, &pu, sizeof(pu));
        g->vkCmdDispatch(g->cb, dm / 16u, 1, 1);
        janas_g_compute_barrier(g);
        janas_gt_stamp(g, t, PH_HDM);
        /* the mean's quantized layouts, as hc_mean wrote them */
        janas_gt_rec_norm_quant(g, t, bound, xnf, 0, 0, 0, 0, dm, md->eps,
                                n);
        janas_gt_stamp(g, t, PH_HCD);
    } else {
        if (q8 || bsq) {
            janas_gt_rec_quant32(g, t, bound, B + t->o_lo, B + t->o_hcq32, r,
                                 n, 0.0f);
            struct janas_matvec_task tu = {.type = bsq ? JANAS_BSQ4_DENSE
                                                       : JANAS_Q8_0,
                                           .w = up,
                                           .rows = hd,
                                           .cols = r,
                                           .n_vec = n};
            if (janas_g_record_task(g, bound, &tu, hd, B + t->o_hcq32,
                                    B + t->o_hg, hd) != 0) {
                if (bsq)
                    return;
                janas_gt_rec_dense(g, bound, uk,
                                   janas_gt_addr_of(g, up,
                                                    janas_gt_hc_bytes(uk, hd, r)),
                                   B + (f32mix ? t->o_lo : t->o_lob),
                                   B + t->o_hg, hd, r, hd, n, 1.0f);
            }
        } else
            janas_gt_rec_dense(g, bound, uk,
                               janas_gt_addr_of(g, up,
                                                janas_gt_hc_bytes(uk, hd, r)),
                               B + (f32mix ? t->o_lo : t->o_lob), B + t->o_hg,
                               hd, r, hd, n, 1.0f);
        janas_g_compute_barrier(g);
        janas_gt_stamp(g, t, PH_HDM);
        /* the input: the streams' mean, each times sigmoid(its gate),
           straight into xnf and both quantized layouts */
        struct push_hm pm = {.d = dm, .hc = hc};
        janas_g_push_addr(pm.xn, B + t->o_hxn);
        janas_g_push_addr(pm.g, B + t->o_hg);
        janas_g_push_addr(pm.out, xnf);
        janas_g_push_addr(pm.q256, 0);
        janas_g_push_addr(pm.q32, 0);
        janas_gt_bind(g, bound, t->p_hm);
        janas_gt_push(g, &pm, sizeof(pm));
        g->vkCmdDispatch(g->cb, (dm + 255) / 256, n, 1);
        janas_g_compute_barrier(g);
        /* quantize the mean with norm_quant.comp (the same path the Q8
           mix's upmix uses), not hc_mean's own copies */
        janas_gt_rec_norm_quant(g, t, bound, xnf, 0, 0, 0, 0, dm, md->eps,
                                n);
        janas_gt_stamp(g, t, PH_HCD);
    }
}

void janas_gt_rec_hc_combine(struct janas_gpu *g, struct janas_gpu_tok *t,
                             const struct janas_gpu_tok_model *md,
                             VkPipeline *bound, VkDeviceAddress out, int init,
                             uint32_t n)
{
    VkDeviceAddress B = t->buf.addr;
    uint32_t hd = md->hc * md->dm;
    struct push_hcb pc = {.d = md->dm, .hc = md->hc, .init = (uint32_t)init};
    janas_g_push_addr(pc.res, B + t->o_res);
    janas_g_push_addr(pc.out, out);
    janas_g_push_addr(pc.inj, B + t->o_inj);
    janas_gt_bind(g, bound, t->p_hcb);
    janas_gt_push(g, &pc, sizeof(pc));
    g->vkCmdDispatch(g->cb, (hd + 255) / 256, n, 1);
    janas_g_compute_barrier(g);
}

int janas_gt_rec_ng(struct janas_gpu *g, struct janas_gpu_tok *t,
                    const struct janas_gpu_tok_model *md,
                    const struct janas_gpu_tok_layer *ly, VkPipeline *bound,
                    uint32_t n)
{
    VkDeviceAddress B = t->buf.addr;
    uint32_t dm = md->dm, hc = md->hc, hd = hc * dm;
    VkDeviceAddress HIST =
        janas_gt_addr_of(g, md->ng_hist, (size_t)md->ng_cap * hd * 4);
    if (!HIST)
        return -1;
    /* the embeddings (the caller's rows of the table) quantized for the
       key product, and at bf16 for the value's */
    janas_gt_rec_norm_quant(g, t, bound, B + t->o_ngemb, 0, 0, 0, 0, dm,
                            md->eps, n);
    int kbf = ly->ng_key.type == 30;
    if (kbf) {
        rec_act(g, t, bound, B + t->o_ngemb, B + t->o_ngeb, n * dm, 0, 0.0f);
        janas_g_compute_barrier(g);
        janas_gt_rec_bf16(
            g, bound,
            janas_gt_addr_of(g, ly->ng_key.w, (size_t)hd * dm * 2),
            B + t->o_ngeb, B + t->o_ngk, hd, dm, hd, n, 1.0f);
    } else if (janas_gt_rec_product(g, t, bound, &ly->ng_key, 0,
                                    B + t->o_ngk, n, hd) != 0)
        return -1;
    /* the value: quantized as the key, on the same Q8_K rows of the
       embeddings (model_hc.c product), or bf16 on them at bf16 */
    if (ly->ng_value_q.rows) {
        if (janas_gt_rec_product(g, t, bound, &ly->ng_value_q, 0, B + t->o_ngv,
                                 n, dm) != 0)
            return -1;
    } else {
        if (!kbf) {
            rec_act(g, t, bound, B + t->o_ngemb, B + t->o_ngeb, n * dm, 0,
                    0.0f);
            janas_g_compute_barrier(g);
        }
        janas_gt_rec_bf16(
            g, bound, janas_gt_addr_of(g, ly->ng_value, (size_t)dm * dm * 2),
            B + t->o_ngeb, B + t->o_ngv, dm, dm, dm, n, 1.0f);
    }
    janas_g_compute_barrier(g);
    struct push_ngg pg = {.d = dm, .hc = hc, .cap = md->ng_cap, .eps = md->eps};
    janas_g_push_addr(pg.kq, B + t->o_ngk);
    janas_g_push_addr(pg.res, B + t->o_res);
    janas_g_push_addr(pg.val, B + t->o_ngv);
    janas_g_push_addr(pg.nk, janas_gt_addr_of(g, ly->ng_nk, (size_t)hd * 4));
    janas_g_push_addr(pg.nq, janas_gt_addr_of(g, ly->ng_nq, (size_t)hd * 4));
    janas_g_push_addr(pg.nc, janas_gt_addr_of(g, ly->ng_nc, (size_t)hd * 4));
    janas_g_push_addr(pg.gv, B + t->o_nggv);
    janas_g_push_addr(pg.hist, HIST);
    janas_g_push_addr(pg.pos, B + t->o_pos);
    janas_gt_bind(g, bound, t->p_ngg);
    janas_gt_push(g, &pg, sizeof(pg));
    g->vkCmdDispatch(g->cb, hc, n, 1);
    janas_g_compute_barrier(g);
    struct push_ngc pc = {
        .hd = hd, .cap = md->ng_cap, .k = md->ng_kernel, .len = md->ng_len};
    janas_g_push_addr(pc.res, B + t->o_res);
    janas_g_push_addr(pc.gv, B + t->o_nggv);
    janas_g_push_addr(pc.w, B + t->o_ngw);
    janas_g_push_addr(pc.hist, HIST);
    janas_g_push_addr(pc.pos, B + t->o_pos);
    janas_gt_bind(g, bound, t->p_ngc);
    janas_gt_push(g, &pc, sizeof(pc));
    g->vkCmdDispatch(g->cb, (hd + 255) / 256, n, 1);
    janas_g_compute_barrier(g);
    return 0;
}

int janas_gt_hc_create(struct janas_gpu *g, struct janas_gpu_tok *t,
                       const struct janas_gpu_tok_model *md)
{
    if (janas_g_make_pipeline(g, janas_spv_hc_norm, sizeof(janas_spv_hc_norm),
                              &t->sm_hn, &t->p_hn, 0) != VK_SUCCESS ||
        janas_g_make_pipeline(g, janas_spv_hc_act, sizeof(janas_spv_hc_act),
                              &t->sm_ha, &t->p_ha, 0) != VK_SUCCESS ||
        janas_g_make_pipeline(g, janas_spv_hc_mean, sizeof(janas_spv_hc_mean),
                              &t->sm_hm, &t->p_hm, 0) != VK_SUCCESS ||
        janas_g_make_pipeline(g, janas_spv_hc_comb, sizeof(janas_spv_hc_comb),
                              &t->sm_hcb, &t->p_hcb, 0) != VK_SUCCESS ||
        janas_g_make_pipeline(g, janas_spv_ng_gate, sizeof(janas_spv_ng_gate),
                              &t->sm_ngg, &t->p_ngg, 0) != VK_SUCCESS ||
        janas_g_make_pipeline(g, janas_spv_ng_conv, sizeof(janas_spv_ng_conv),
                              &t->sm_ngc, &t->p_ngc, 0) != VK_SUCCESS ||
        janas_g_make_pipeline(g, janas_spv_hc_inject,
                              sizeof(janas_spv_hc_inject), &t->sm_inj,
                              &t->p_inj, 0) != VK_SUCCESS ||
        janas_g_make_pipeline(g, janas_spv_hc_upmix,
                              sizeof(janas_spv_hc_upmix), &t->sm_hup,
                              &t->p_hup, 0) != VK_SUCCESS ||
        !g->pipe_dm[1])
        return -1;
    if (janas_g_make_pipeline(g, janas_spv_hc_upmix_bsq,
                              sizeof(janas_spv_hc_upmix_bsq), &t->sm_hupb,
                              &t->p_hupb, 0) != VK_SUCCESS) {
        t->p_hupb = VK_NULL_HANDLE;
        t->sm_hupb = VK_NULL_HANDLE;
    }
    /* the n-gram layer's conv taps, copied once (the model's own are not
       where the GPU reads) */
    if (md->ng_layer < md->n_layer) {
        size_t bytes = (size_t)md->hc * md->dm * md->ng_kernel * 4;
        memcpy(t->buf.map + t->o_ngw, md->layers[md->ng_layer].ng_conv, bytes);
        janas_gt_sync_range(g, t, t->o_ngw, bytes, 1);
    }
    return 0;
}

void janas_gt_hc_destroy(struct janas_gpu *g, struct janas_gpu_tok *t)
{
    VkPipeline p[9] = {t->p_hn, t->p_ha, t->p_hm,  t->p_hcb, t->p_ngg,
                       t->p_ngc, t->p_inj, t->p_hup, t->p_hupb};
    VkShaderModule s[9] = {t->sm_hn,  t->sm_ha,  t->sm_hm, t->sm_hcb,
                           t->sm_ngg, t->sm_ngc, t->sm_inj, t->sm_hup,
                           t->sm_hupb};
    for (int i = 0; i < 9; i++) {
        if (p[i])
            g->vkDestroyPipeline(g->dev, p[i], NULL);
        if (s[i])
            g->vkDestroyShaderModule(g->dev, s[i], NULL);
    }
}

#endif
