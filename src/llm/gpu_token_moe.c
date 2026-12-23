/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * gpu_token_moe.c - a mixture's layers in the whole token on the GPU
 * (gpu_token_impl.h): its router's choice made on the GPU, sorted on the
 * CPU between two submissions, its experts' products and their sum.
 */
#include "gpu_token_impl.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>

#include "quant.h"

#if defined(JANAS_GPU_SPV) && __has_include(<vulkan/vulkan.h>)

/* A mixture's submissions for one block shape, freed (two for each of the
   n_layer + 1 segments, its products and the rest, the array too). */
void janas_gt_free_segments(struct janas_gpu *g, struct janas_gpu_tok *t,
                            VkCommandBuffer **seg)
{
    if (!*seg)
        return;
    for (uint32_t s = 0; s < 2 * t->n_seg; s++)
        if ((*seg)[s])
            g->vkFreeCommandBuffers(g->dev, g->cp, 1, &(*seg)[s]);
    free(*seg);
    *seg = NULL;
}

/* A mixture's layer l up to its router's choice, on the block normalized
   in q256 and XNF: the shared expert into SH, the router's logits, then
   each token's experts and weights (PE, PW, SHW), for the CPU to read. */
int janas_gt_rec_router(struct janas_gpu *g, struct janas_gpu_tok *t,
                        const struct janas_gpu_tok_model *md,
                        const struct janas_gpu_tok_layer *ly, uint32_t l,
                        VkPipeline *bound, uint32_t n)
{
    VkDeviceAddress B = t->buf.addr;
    uint32_t ne = md->n_expert;
    if (ly->sh_gate_w.type &&
        janas_gt_rec_ffn(g, t, bound, &ly->sh_gate_w, &ly->sh_up, &ly->sh_down,
                         n, B + t->o_sh) != 0)
        return -1;
    /* the router's input: the feed-forward's normalized input, or Gemma
       4's own (o_rin) */
    janas_gt_rec_dense(g, bound, 0, B + t->par[(size_t)l * PAR_N + PAR_R],
                       B + (ly->pre_norm2 ? t->o_rin : t->o_xnf), B + t->o_r,
                       ne + (ly->sh_gate ? 1 : 0), md->dm, ne + 1, n, 1.0f);
    janas_g_compute_barrier(g);
    struct push_tk pk = {
        .ne = ne, .rs = ne + 1, .k = md->k, .n = n, .sh = ly->sh_gate != NULL};
    /* Gemma 4: each expert's own output scale, on its weight */
    janas_g_push_addr(
        pk.es, ly->exp_scale ? janas_gt_addr_of(g, ly->exp_scale, ne * 4) : 0);
    janas_g_push_addr(pk.r, B + t->o_r);
    janas_g_push_addr(pk.pe, B + t->o_pe);
    janas_g_push_addr(pk.pw, B + t->o_pw);
    janas_g_push_addr(pk.shw, B + t->o_shw);
    janas_gt_bind(g, bound, t->p_tk);
    janas_gt_push(g, &pk, sizeof(pk));
    g->vkCmdDispatch(g->cb, n, 1, 1); /* a workgroup a token */
    janas_g_compute_barrier(g);
    janas_gt_stamp(g, t, PH_ROUTER);
    return 0;
}

/* The matvec with ID for an expert's matrix of type ty on a block of n
   tokens (gpu.c pipe_mvid: a few vectors an expert, read at the weights'
   pace and bit for bit with the CPU), or NULL: *_mmid's tiles, 64 rows by
   16 vectors, most of them empty then. */
static VkPipeline by_rows(const struct janas_gpu *g,
                          const struct janas_gpu_tok *t, int ty, uint32_t n)
{
    int i = ty == JANAS_Q3_K     ? 0
            : ty == JANAS_Q4_K   ? 1
            : ty == JANAS_Q6_K   ? 2
            : ty == JANAS_Q6_K_P ? 3
            : ty == JANAS_MXFP4  ? 4
            : ty == JANAS_Q2_0   ? 5
            : ty == JANAS_Q5_1   ? 6
            : ty == JANAS_Q8_0   ? 7
            : ty == JANAS_Q5_K   ? 8
                                 : -1;
    /* Q5_1 and Q8_0 have no tiles (*_mmid): by rows on any block */
    if (i == 6 || i == 7)
        return g->pipe_mvid[i];
    return n <= t->mvid_n && i >= 0 ? g->pipe_mvid[i] : VK_NULL_HANDLE;
}

/* R40: IQ4_XS experts in wide tiles of 128 vectors (iq4xs_wmid.comp),
   where the products would otherwise use iq4xs_mmid's tiles of 16:
   each matrix read once for up to 128 vectors, same arithmetic. */
static int iq4xs_wide(const struct janas_gpu *g, uint32_t type,
                      int by_rows_p, uint32_t n)
{
    if (type != JANAS_IQ4_XS || by_rows_p || !g->pipe_idx4w || n <= 16)
        return 0;
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("JANAS_GPU_WIDE_IQ4");
        on = !e || atoi(e) != 0;
    }
    return on;
}

/* An expert product's dispatch, indirect: a matvec's (rows in the
   workgroups' y) or a *_mmid's (in x), the table at tab, its tiles from
   uvec4 tiles on; cols the rows' weights, nb their groups of 256 with the
   one a row may end inside */
static void experts_product(struct janas_gpu *g, struct janas_gpu_tok *t,
                            VkPipeline *bound, VkPipeline mv, VkPipeline id,
                            VkDeviceAddress tab, uint32_t rows, uint32_t cols,
                            uint32_t nb, uint32_t tiles, uint32_t ngroups,
                            size_t ind, uint32_t q2off)
{
    if (mv) {
        /* the whole groups and the tail's blocks of 32 (b32_matvec's) */
        struct push pm = {.rows = rows,
                          .nb = cols / JANAS_QK,
                          .nv = tiles,
                          .tail = cols % JANAS_QK / 32,
                          .q2off = q2off};
        janas_g_push_addr(pm.w, tab);
        janas_gt_bind(g, bound, mv);
        janas_gt_push(g, &pm, sizeof(pm));
    } else {
        struct push_id pi = {.rows = rows,
                             .nb = nb,
                             .tiles = tiles,
                             .ngroups = ngroups,
                             .q2off = q2off};
        janas_g_push_addr(pi.t, tab);
        janas_gt_bind(g, bound, id);
        janas_gt_push(g, &pi, sizeof(pi));
    }
    g->vkCmdDispatchIndirect(g->cb, t->buf.buf, ind);
}

/* A mixture's experts on the block whose router chose them (plan wrote
   their tables and sizes): the activations gathered in the experts'
   order, gate and up, the activation, down, then each token's weighted
   sum (and the shared expert) into YD. Experts in blocks of 32 (MXFP4)
   read the activations in that layout: the block's q32, and the
   activation quantized into it (expert_act.comp's KIND 1). */
void janas_gt_rec_experts(struct janas_gpu *g, struct janas_gpu_tok *t,
                          const struct janas_gpu_tok_model *md,
                          const struct janas_gpu_tok_layer *ly,
                          VkPipeline *bound, VkDeviceAddress YD, uint32_t n,
                          int part)
{
    VkDeviceAddress B = t->buf.addr;
    uint32_t np = n * md->k, nbd = md->dm / JANAS_QK, nbf = t->effp / JANAS_QK;
    int dt = ly->down.type, gtp = ly->gate.type;
    if (part == 2)
        goto sum;
    int g32 = janas_g_x_in_32(gtp), d32 = janas_g_x_in_32(dt);
    struct push_ga pg = {.nb = nbd};
    janas_g_push_addr(pg.src, B + (g32 ? t->o_q32 : t->o_q256));
    janas_g_push_addr(pg.dst, B + t->o_xg);
    janas_g_push_addr(pg.tok, B + t->o_gt);
    janas_gt_bind(g, bound, t->p_ga);
    janas_gt_push(g, &pg, sizeof(pg));
    g->vkCmdDispatch(g->cb, np, 1, 1);
    if (t->two_pass && t->o_xgb) {
        janas_g_push_addr(pg.src, B + (g32 ? t->o_q32b : t->o_q256b));
        janas_g_push_addr(pg.dst, B + t->o_xgb);
        janas_gt_push(g, &pg, sizeof(pg));
        g->vkCmdDispatch(g->cb, np, 1, 1);
    }
    janas_g_compute_barrier(g);
    uint32_t q2g = t->two_pass && t->o_xgb
                       ? (uint32_t)(t->o_xgb - t->o_xg)
                       : 0,
             q2d = t->two_pass && t->o_eh2
                       ? (uint32_t)(t->o_eh2 - t->o_eh)
                       : 0;
    int w8 = t->w8_on && gtp == JANAS_IQ4_XS && g->pipe_idxd &&
             g->pipe_idxw;
    if (w8) {
        uint32_t nsb = md->dm / 256u;
        uint32_t threads = md->eff * 64u * 2u * nsb;
        uint64_t chunk = (uint64_t)md->eff * md->dm +
                         (uint64_t)md->eff * nsb * 40ull;
        for (uint32_t gi = 0; gi < 4u; gi++) {
            struct push_w8d pd;
            janas_g_push_addr(pd.at, t->w8_at);
            janas_g_push_addr(pd.wg, t->w8_base);
            janas_g_push_addr(pd.wu, t->w8_base + 64ull * chunk);
            pd.e0 = gi * 64u;
            pd.rows = md->eff;
            pd.cols = md->dm;
            janas_gt_bind(g, bound, g->pipe_idxd);
            janas_gt_push(g, &pd, sizeof(pd));
            g->vkCmdDispatch(g->cb, (threads + 255u) / 256u, 1, 1);
            janas_g_compute_barrier(g);
            experts_product(g, t, bound, VK_NULL_HANDLE, g->pipe_idxw,
                            B + t->o_tab1, md->eff, md->dm, nbd,
                            t->tiles1 + gi * 2240u, md->dm / 32,
                            t->o_ind + 32u + gi * 16u, 0);
            janas_g_compute_barrier(g);
        }
    } else {
        int byr = by_rows(g, t, gtp, n) != VK_NULL_HANDLE;
        int wide4 = iq4xs_wide(g, gtp, byr, n);
        experts_product(g, t, bound, byr ? by_rows(g, t, gtp, n)
                                         : VK_NULL_HANDLE,
                        gtp == JANAS_MXFP4  ? g->pipe_idmx
                        : gtp == JANAS_Q3_K ? g->pipe_id3
                        : gtp == JANAS_Q2_0 ? g->pipe_idb[2]
                        : gtp == JANAS_IQ4_XS
                            ? (wide4 ? g->pipe_idx4w
                                     : g->pipe_idx4 ? g->pipe_idx4
                                                    : g->pipe_iqm[N_IQK + 1])
                              : g->pipe_id4,
                        B + t->o_tab1, md->eff, md->dm, nbd, t->tiles1,
                        md->dm / 32, t->o_ind, q2g);
        janas_g_compute_barrier(g);
    }
    janas_gt_stamp(g, t, PH_GATEUP);
    struct push_ac ac = {.blocks = np * nbf, .gelu = (uint32_t)t->gelu};
    janas_g_push_addr(ac.g, B + t->o_egu);
    janas_g_push_addr(ac.u, B + t->o_egu + (size_t)np * t->effp * 4);
    janas_g_push_addr(ac.x, B + t->o_eh);
    if (t->two_pass && t->o_eh2)
        janas_g_push_addr(ac.x2, B + t->o_eh2);
    janas_gt_bind(g, bound, d32 ? g->pipea32 : g->pipea);
    janas_gt_push(g, &ac, sizeof(ac));
    g->vkCmdDispatch(g->cb, np * nbf, 1, 1);
    janas_g_compute_barrier(g);
    janas_gt_stamp(g, t, PH_ACT);
    experts_product(g, t, bound, by_rows(g, t, dt, n),
                    dt == JANAS_Q4_K    ? g->pipe_id4
                    : dt == JANAS_Q6_K  ? g->pipe_id6s
                    : dt == JANAS_MXFP4 ? g->pipe_idmx
                    : dt == JANAS_Q3_K  ? g->pipe_id3
                    : dt == JANAS_Q2_0  ? g->pipe_idb[2]
                    : dt == JANAS_Q5_K  ? g->pipe_id5
                                        : g->pipe_id6,
                    B + t->o_tab2, md->dm, md->eff, nbf, t->tiles2,
                    md->eff / 32, t->o_ind + 16, q2d);
    janas_g_compute_barrier(g);
    janas_gt_stamp(g, t, PH_DOWN);
    if (part == 1)
        return;
sum:;
    struct push_cb pc = {
        .dm = md->dm, .k = md->k, .has_sh = ly->sh_gate_w.type != 0};
    janas_g_push_addr(pc.dout, B + t->o_dout);
    janas_g_push_addr(pc.pw, B + t->o_pw);
    janas_g_push_addr(pc.inv, B + t->o_inv);
    janas_g_push_addr(pc.sh, B + t->o_sh);
    janas_g_push_addr(pc.shw, B + t->o_shw);
    janas_g_push_addr(pc.y, YD);
    janas_gt_bind(g, bound, t->p_cb);
    janas_gt_push(g, &pc, sizeof(pc));
    g->vkCmdDispatch(g->cb, md->dm / JANAS_QK, n, 1);
    janas_g_compute_barrier(g);
    janas_gt_stamp(g, t, PH_COMBINE);
}

/* An entry of a *_mmid table: weights, activations, outputs (ys floats
   apart), vectors, and the down matrix's bare planes (or 0). */
static void table_entry(uint32_t *e, VkDeviceAddress w, VkDeviceAddress x,
                        VkDeviceAddress y, uint32_t nv, uint32_t ys,
                        VkDeviceAddress p0, VkDeviceAddress p1)
{
    janas_g_push_addr(e, w);
    janas_g_push_addr(e + 2, x);
    janas_g_push_addr(e + 4, y);
    e[6] = nv;
    e[7] = ys;
    janas_g_push_addr(e + 8, p0);
    janas_g_push_addr(e + 10, p1);
}

/* The experts read into the tier a stage at a time */
#define UP_SLOTS 8
/* The tier's slots looked at for the one to give up, from where the last
   search stopped: the one of the expert used least among them */
#define TIER_SCAN 16
/* The tier in allocations of 1 GiB at most: some drivers take no larger */
#define TIER_PIECE ((size_t)1 << 30)
/* MiB kept on the card for a group's stash and the like, made after the
   tier where the room is the driver's (janas_gt_tier_create) */
#define TIER_AFTER_MB 256

static VkDeviceAddress tier_addr(const struct janas_gpu_tok *t, uint32_t s)
{
    return t->tier[s / t->per].addr +
           (VkDeviceAddress)(s % t->per) * t->slot_bytes;
}

int janas_gt_tier_create(struct janas_gpu *g, struct janas_gpu_tok *t,
                         const struct janas_gpu_tok_model *md)
{
    size_t sb = (md->slot_bytes + 255) / 256 * 256,
           all = (size_t)md->n_layer * md->n_expert;
    /* what the caller asks, within the room the card has left; where that
       room is what the driver says is free (janas_gpu_room_live), less
       what is made after the tier: its stage of reads, the plan of its
       slots (janas_gt_tier_fill) and a group's stash
       (janas_gt_stash_make, qwen4exp's streams 160 MB at 4,096 tokens) */
    size_t want = md->tier_bytes, room = janas_gpu_local_room(g);
    if (room && janas_gpu_room_live(g)) {
        size_t after = UP_SLOTS * sb + all * 48 + ((size_t)TIER_AFTER_MB << 20);
        room = room > after ? room - after : 0;
        if (!room)
            return -1;
    }
    if (room && want > room)
        want = room;
    size_t per = TIER_PIECE / sb, n = want / sb;
    if (n > all)
        n = all;
    if (per == 0 || n > per * TIER_PIECES)
        n = per * TIER_PIECES;
    if (n < md->n_expert) /* not even a layer's: no tier, nor this path */
        return -1;
    for (size_t at = 0, i = 0; at < n; at += per, i++)
        if (janas_g_make_local(g, &t->tier[i],
                               (n - at < per ? n - at : per) * sb) != 0)
            return -1;
    t->per = (uint32_t)per;
    if (janas_g_make_stage(g, &t->up, UP_SLOTS * sb, 1) != 0)
        return -1;
    t->slot_of = malloc(all * sizeof(*t->slot_of));
    t->uses = calloc(all, sizeof(*t->uses));
    t->owner = malloc(n * sizeof(*t->owner));
    t->stamp = calloc(n, sizeof(*t->stamp));
    t->ra = malloc(md->n_expert * sizeof(*t->ra));
    t->rb = malloc(md->n_expert * sizeof(*t->rb));
    t->on_gpu = malloc(md->n_expert * sizeof(*t->on_gpu));
    t->gpu_slot = malloc(md->n_expert * sizeof(*t->gpu_slot));
    t->on_cpu = malloc(md->n_expert * sizeof(*t->on_cpu));
    t->miss = malloc(md->n_expert * sizeof(*t->miss));
    t->cpu_slots = malloc(md->n_expert * sizeof(*t->cpu_slots));
    t->cps = malloc((UP_SLOTS + md->n_expert) * sizeof(*t->cps));
    if (!t->slot_of || !t->uses || !t->owner || !t->stamp || !t->ra || !t->rb ||
        !t->on_gpu || !t->gpu_slot || !t->on_cpu || !t->miss || !t->cpu_slots ||
        !t->cps)
        return -1;
    for (size_t i = 0; i < all; i++)
        t->slot_of[i] = -1;
    for (size_t i = 0; i < n; i++)
        t->owner[i] = UINT32_MAX;
    t->n_slot = t->n_free = (uint32_t)n;
    t->slot_bytes = sb;
    return 0;
}

void janas_gt_tier_destroy(struct janas_gpu *g, struct janas_gpu_tok *t)
{
    for (int i = 0; i <= TIER_PIECES + 1; i++) {
        struct stage *st = i < TIER_PIECES    ? &t->tier[i]
                           : i == TIER_PIECES ? &t->up
                                              : &t->at;
        janas_g_free_stage(g, st);
    }
    free(t->slot_of);
    free(t->uses);
    free(t->owner);
    free(t->stamp);
    free(t->ra);
    free(t->rb);
    free(t->on_gpu);
    free(t->gpu_slot);
    free(t->on_cpu);
    free(t->miss);
    free(t->cpu_slots);
    free(t->cps);
}

/* A slot of the tier for expert key (layer * n_expert + e): a free one,
   or among TIER_SCAN the one of the expert used least, if less than key
   and no expert of this plan's (stamp); -1 if none. */
static int32_t tier_take(struct janas_gpu_tok *t, uint32_t key)
{
    int32_t s = -1;
    if (t->n_free) {
        s = (int32_t)(t->n_slot - t->n_free--);
    } else {
        uint32_t best = t->uses[key];
        for (uint32_t i = 0; i < TIER_SCAN && i < t->n_slot; i++) {
            uint32_t c = (t->scan + i) % t->n_slot, o = t->owner[c];
            if (t->stamp[c] != t->plan_no && t->uses[o] < best) {
                best = t->uses[o];
                s = (int32_t)c;
            }
        }
        t->scan = (t->scan + TIER_SCAN) % t->n_slot;
        if (s < 0)
            return -1;
        t->slot_of[t->owner[s]] = -1;
    }
    t->owner[s] = key;
    t->slot_of[key] = s;
    t->stamp[s] = t->plan_no;
    return s;
}

/* Experts slots[0..n) read into the tier's slots dst[0..n), through the
   stage, a submission for each UP_SLOTS of them but the last, whose copies
   are left in t->cps (their number): or -1. */
static int tier_load(struct janas_gpu *g, struct janas_gpu_tok *t,
                     const uint8_t *const *slots, const int32_t *dst,
                     uint32_t n, size_t bytes)
{
    uint32_t c = 0;
    for (uint32_t i0 = 0; i0 < n; i0 += UP_SLOTS) {
        c = n - i0 < UP_SLOTS ? n - i0 : UP_SLOTS;
        for (uint32_t i = 0; i < c; i++)
            memcpy(t->up.map + (size_t)i * t->slot_bytes, slots[i0 + i], bytes);
        if (!t->up.coherent) {
            VkMappedMemoryRange mr = {.sType =
                                          VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
                                      .memory = t->up.mem,
                                      .offset = 0,
                                      .size = VK_WHOLE_SIZE};
            g->vkFlushMappedMemoryRanges(g->dev, 1, &mr);
        }
        for (uint32_t i = 0; i < c; i++)
            t->cps[i] = (struct janas_g_cp){
                .src = t->up.buf,
                .dst = t->tier[dst[i0 + i] / t->per].buf,
                .so = (VkDeviceSize)i * t->slot_bytes,
                .dof = (VkDeviceSize)(dst[i0 + i] % t->per) * t->slot_bytes,
                .bytes = bytes};
        if (i0 + c < n && janas_g_copies(g, t->cps, c) != 0)
            return -1;
    }
    t->tier_loads += n;
    return (int)c;
}

/* The experts of a layer moe_plan.comp takes at most (its MAXE) */
#define GPLAN_MAX_EXPERTS GT_GPLAN_MAX_EXPERTS

/* A mixture's layer l on the GPU with a table of the addresses of all its
   experts, rebuilt from the cache before its segment runs: every expert of
   the layer is asked of fetch at once (the cache keeps a request's experts
   together, expert_cache.h) and its address is written into t->at's row of
   the layer. The segment's commands then plan on the GPU (moe_plan.comp)
   from the router's choice, no CPU sort or table writing each block. 0, or
   -1 (the cache could not give the whole layer). */
static int arena_layer_table(struct janas_gpu *g, struct janas_gpu_tok *t,
                             const struct janas_gpu_tok_model *md, uint32_t l,
                             const uint32_t *ids, const uint8_t *const *slots,
                             uint32_t nu)
{
    uint32_t ne = md->n_expert;
    const struct janas_gpu_tok_layer *ly = &md->layers[l];
    /* the tables in host-cached memory the GPU reads in place: a layer's
       row is written before its segment is submitted, no copy each layer */
    if (!t->at.buf) {
        if (janas_g_make_stage(g, &t->at, (size_t)md->n_layer * ne * 48,
                               1) != 0) {
            if (getenv("JANAS_GPU_VERBOSE"))
                fprintf(stderr, "gpu arena layer fill: at alloc failed\n");
            return -1;
        }
    }
    size_t need = (size_t)ne * 48;
    if (t->at.bytes < (size_t)md->n_layer * need)
        return -1;
    uint32_t nbd = md->dm / JANAS_QK, nbf = t->effp / JANAS_QK;
    size_t gb = (size_t)md->eff * janas_qtype_row_bytes(ly->gate.type, md->dm),
           db = (size_t)md->dm * janas_qtype_row_bytes(ly->down.type, md->eff) +
                4,
           pb = (size_t)md->dm * nbf * JANAS_Q6KP_PLANE;
    size_t at_off = (size_t)l * ne * 48;
    uint32_t *w = (uint32_t *)(t->at.map + at_off);
    memset(w, 0, need);
    for (uint32_t i = 0; i < nu; i++) {
        uint32_t e = ids[i];
        const uint8_t *s = slots[i];
        VkDeviceAddress wg = janas_gt_addr_of(g, s + ly->off[0], gb),
                        wu = janas_gt_addr_of(g, s + ly->off[1], gb),
                        wd = janas_gt_addr_of(g, s + ly->off[2], db), p0 = 0,
                        p1 = 0;
        if (ly->down.type == JANAS_Q6_K_P &&
            ((ly->poff[0] && !(p0 = janas_gt_addr_of(g, s + ly->poff[0], pb))) ||
             (ly->poff[1] && !(p1 = janas_gt_addr_of(g, s + ly->poff[1], pb)))))
            return -1;
        if (!wg || !wu || !wd)
            return -1;
        uint32_t *en = w + 12 * e;
        janas_g_push_addr(en, wg);
        janas_g_push_addr(en + 2, wu);
        janas_g_push_addr(en + 4, wd);
        janas_g_push_addr(en + 6, p0);
        janas_g_push_addr(en + 8, p1);
        en[10] = en[11] = 0;
        (void)nbd;
    }
    if (!t->at.coherent) {
        VkMappedMemoryRange mr = {.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
                                  .memory = t->at.mem,
                                  .offset = at_off,
                                  .size = need};
        g->vkFlushMappedMemoryRanges(g->dev, 1, &mr);
    }
    t->tier_loads += nu;
    return 0;
}

int janas_gt_arena_layer_fill(struct janas_gpu *g, struct janas_gpu_tok *t,
                              const struct janas_gpu_tok_model *md, uint32_t l,
                              const uint8_t *mask)
{
    uint32_t ne = md->n_expert;
    if (ne > GPLAN_MAX_EXPERTS || !md->fetch || !t->p_pl)
        return -1;
    uint32_t ids[GPLAN_MAX_EXPERTS], nu = 0;
    for (uint32_t e = 0; e < ne; e++)
        if (!mask || (mask[e >> 3] & (1u << (e & 7))))
            ids[nu++] = e;
    if (nu && md->fetch(md->ctx, l, ids, nu, t->slots) != 0) {
        if (getenv("JANAS_GPU_VERBOSE"))
            fprintf(stderr, "gpu arena layer fill: fetch failed layer %u\n", l);
        return -1;
    }
    return arena_layer_table(g, t, md, l, ids, t->slots, nu);
}

/* Note the experts the router chose for layer l in a segment that just
   ran (pe: n tokens, k each), for the layer plan's next fill to fetch only
   those. */
static void host_side(struct janas_gpu *g, struct janas_gpu_tok *t, size_t off,
                      size_t bytes, int flush);

static void lp_note(struct janas_gpu *g, struct janas_gpu_tok *t,
                    const struct janas_gpu_tok_model *md, uint32_t l,
                    uint32_t n)
{
    if (!t->layer_plan || !t->lp_used || l >= md->n_layer)
        return;
    host_side(g, t, t->o_pe, (size_t)n * md->k * 4, 0);
    const uint32_t *pe = (const uint32_t *)(t->buf.map + t->o_pe);
    uint8_t *mask = t->lp_used + (size_t)l * 64u;
    uint32_t np = n * md->k;
    for (uint32_t p = 0; p < np; p++) {
        uint32_t e = pe[p];
        if (e < md->n_expert)
            mask[e >> 3] |= (uint8_t)(1u << (e & 7));
    }
}

int janas_gt_tier_fill(struct janas_gpu *g, struct janas_gpu_tok *t,
                       const struct janas_gpu_tok_model *md)
{
    uint32_t ne = md->n_expert, nl = md->n_layer;
    if (t->gplan_tried)
        return t->gplan ? 0 : -1;
    t->gplan_tried = 1;
    const char *ev = getenv("JANAS_GPU_GPLAN");
    if ((ev && atoi(ev) == 0) || !t->p_pl || ne > GPLAN_MAX_EXPERTS ||
        t->n_slot < (size_t)nl * ne)
        return -1;
    size_t ab = (size_t)nl * ne * 48;
    if (janas_g_make_local(g, &t->at, ab) != 0)
        return -1;
    /* layer by layer, the next one read ahead, UP_SLOTS experts a stage */
    uint32_t ids[UP_SLOTS];
    const uint8_t *src[UP_SLOTS], *keep[UP_SLOTS];
    int32_t dst[UP_SLOTS];
    if (md->prefetch)
        md->prefetch(md->ctx, 0, NULL, 0);
    for (uint32_t l = 0; l < nl; l++) {
        if (md->prefetch && l + 1 < nl)
            md->prefetch(md->ctx, l + 1, NULL, 0);
        for (uint32_t e0 = 0; e0 < ne; e0 += UP_SLOTS) {
            uint32_t c = ne - e0 < UP_SLOTS ? ne - e0 : UP_SLOTS, m = 0;
            for (uint32_t i = 0; i < c; i++)
                ids[i] = e0 + i;
            if (md->fetch(md->ctx, l, ids, c, src) != 0)
                return -1;
            for (uint32_t i = 0; i < c; i++) {
                uint32_t key = l * ne + ids[i];
                if (t->slot_of[key] >= 0)
                    continue; /* there from an earlier plan */
                if ((dst[m] = tier_take(t, key)) < 0)
                    return -1;
                keep[m++] = src[i];
            }
            int ncp = m ? tier_load(g, t, keep, dst, m, md->slot_bytes) : 0;
            if (ncp < 0 || (ncp && janas_g_copies(g, t->cps, (uint32_t)ncp)))
                return -1;
        }
    }
    /* the addresses, through the stage */
    uint32_t *w = (uint32_t *)t->up.map;
    size_t per = t->up.bytes / 48; /* experts a copy */
    for (size_t k0 = 0; k0 < (size_t)nl * ne; k0 += per) {
        size_t c = (size_t)nl * ne - k0 < per ? (size_t)nl * ne - k0 : per;
        for (size_t i = 0; i < c; i++) {
            uint32_t key = (uint32_t)(k0 + i), l = key / ne;
            const struct janas_gpu_tok_layer *ly = &md->layers[l];
            VkDeviceAddress s = tier_addr(t, (uint32_t)t->slot_of[key]), p0 = 0,
                            p1 = 0;
            if (ly->down.type == JANAS_Q6_K_P) {
                p0 = ly->poff[0] ? s + ly->poff[0] : 0;
                p1 = ly->poff[1] ? s + ly->poff[1] : 0;
            }
            uint32_t *e = w + 12 * i;
            janas_g_push_addr(e, s + ly->off[0]);
            janas_g_push_addr(e + 2, s + ly->off[1]);
            janas_g_push_addr(e + 4, s + ly->off[2]);
            janas_g_push_addr(e + 6, p0);
            janas_g_push_addr(e + 8, p1);
            e[10] = e[11] = 0;
        }
        if (!t->up.coherent) {
            VkMappedMemoryRange mr = {.sType =
                                          VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
                                      .memory = t->up.mem,
                                      .offset = 0,
                                      .size = VK_WHOLE_SIZE};
            g->vkFlushMappedMemoryRanges(g->dev, 1, &mr);
        }
        if (janas_g_copy(g, t->up.buf, 0, t->at.buf, k0 * 48, c * 48) != 0)
            return -1;
    }
    t->gplan = 1;
    if (getenv("JANAS_GPU_VERBOSE"))
        fprintf(stderr,
                "gpu experts: every one in the tier, the plan on the GPU, "
                "a pass in one submission\n");
    return 0;
}

void janas_gt_rec_plan(struct janas_gpu *g, struct janas_gpu_tok *t,
                       const struct janas_gpu_tok_model *md, uint32_t l,
                       VkPipeline *bound, uint32_t n)
{
    const struct janas_gpu_tok_layer *ly = &md->layers[l];
    int r1 = by_rows(g, t, ly->gate.type, n) != VK_NULL_HANDLE,
        r2 = by_rows(g, t, ly->down.type, n) != VK_NULL_HANDLE;
    struct push_pl pp = {.pe = (uint32_t)t->o_pe,
                         .gt = (uint32_t)t->o_gt,
                         .inv = (uint32_t)t->o_inv,
                         .t1 = (uint32_t)t->o_tab1,
                         .t2 = (uint32_t)t->o_tab2,
                         .ind = (uint32_t)t->o_ind,
                         .xg = (uint32_t)t->o_xg,
                         .egu = (uint32_t)t->o_egu,
                         .eh = (uint32_t)t->o_eh,
                         .dout = (uint32_t)t->o_dout,
                         .n = n,
                         .k = md->k,
                         .ne = md->n_expert,
                         .nbd = md->dm / JANAS_QK,
                         .nbf = t->effp / JANAS_QK,
                         .ep = t->effp,
                         .dm = md->dm,
                         .eff = md->eff,
                         .s1 = (t->w8_on && ly->gate.type == JANAS_IQ4_XS)
                                   ? 128
                                   : r1 ? MVID_NV
                                        : (iq4xs_wide(g, ly->gate.type, r1,
                                                      n)
                                               ? 128
                                               : 16),
                         .s2 = r2 ? MVID_NV
                                  : (ly->down.type == JANAS_Q4_K && g->pipe_id4
                                         ? 128
                                         : 16),
                         .tiles1 = t->tiles1,
                         .tiles2 = t->tiles2};
    janas_g_push_addr(pp.at,
                      t->at.addr + (VkDeviceAddress)l * md->n_expert * 48);
    janas_g_push_addr(pp.b, t->buf.addr);
    janas_g_push_addr(pp.w8, t->w8_on ? t->w8_base : 0);
    pp.w8on = (uint32_t)t->w8_on;
    janas_gt_bind(g, bound, t->p_pl);
    janas_gt_push(g, &pp, sizeof(pp));
    g->vkCmdDispatch(g->cb, 1, 1, 1);
    /* the tables read by the products, their sizes by the dispatches */
    VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                          .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                          .dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                           VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
    g->vkCmdPipelineBarrier(g->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                            0, 1, &mb, 0, NULL, 0, NULL);
    janas_gt_stamp(g, t, PH_BETWEEN);
}

/* The host's side of bytes [off, off + bytes) of buf: on a card with
   memory of its own the mirror's cache lines (the pass's commands copy
   them), else buf's own. */
static void host_side(struct janas_gpu *g, struct janas_gpu_tok *t, size_t off,
                      size_t bytes, int flush)
{
    if (t->local)
        janas_gt_mirror_cache(g, t, off, bytes, flush);
    else
        janas_gt_sync_range(g, t, off, bytes, flush);
}

/*
 * Between two of a mixture's submissions, on the CPU: layer l's choice (n
 * tokens, k experts each) read back and sorted by expert, as model_ffn.c
 * does - each row's token, each pair's row - the experts' slots asked of
 * the model, the tables of the products and the sizes of their dispatches
 * written. 0, or -1 (an expert unreadable, or out of the GPU's reach).
 */
static int plan(struct janas_gpu *g, struct janas_gpu_tok *t,
                const struct janas_gpu_tok_model *md, uint32_t l, uint32_t n)
{
    const struct janas_gpu_tok_layer *ly = &md->layers[l];
    uint32_t k = md->k, ne = md->n_expert, np = n * k, nd = 0;
    uint32_t nbd = md->dm / JANAS_QK, nbf = t->effp / JANAS_QK, ep = t->effp;
    host_side(g, t, t->o_pe, (size_t)np * 4, 0);
    const uint32_t *pe = (const uint32_t *)(t->buf.map + t->o_pe);
    uint32_t *cnt = t->cnt, *gt = (uint32_t *)(t->buf.map + t->o_gt),
             *inv = (uint32_t *)(t->buf.map + t->o_inv);
    memset(cnt, 0, (ne + 1) * sizeof(*cnt));
    for (uint32_t p = 0; p < np; p++) {
        if (pe[p] >= ne) {
            if (getenv("JANAS_GPU_VERBOSE"))
                fprintf(stderr, "gpu plan: pe>=ne l=%u p=%u e=%u ne=%u\n", l,
                        p, pe[p], ne);
            return -1;
        }
        cnt[pe[p] + 1]++;
    }
    if (md->routed)
        md->routed(md->ctx, l, n, k, pe);
    for (uint32_t e = 0; e < ne; e++) {
        if (cnt[e + 1])
            t->ids[nd++] = e;
        cnt[e + 1] += cnt[e];
        t->fill[e] = cnt[e];
    }
    for (uint32_t p = 0; p < np; p++) {
        uint32_t r = t->fill[pe[p]]++;
        gt[r] = p / k;
        inv[p] = r;
    }
    /* the experts the GPU computes, and where it reads them: all of them,
       as the cache holds them; or, with a tier, those in it or read into
       it now, the others computed by the CPU into their rows */
    uint32_t ng = 0, nc = 0, nm = 0;
    int ncp = 0; /* copies left for one submission */
    if (!t->n_slot) {
        if (md->fetch(md->ctx, l, t->ids, nd, t->slots) != 0) {
            if (getenv("JANAS_GPU_VERBOSE"))
                fprintf(stderr, "gpu plan: fetch failed l=%u nd=%u\n", l, nd);
            return -1;
        }
        for (uint32_t i = 0; i < nd; i++)
            t->ids[ng++] = t->ids[i];
    } else {
        uint32_t base = l * ne;
        t->plan_no++;
        for (uint32_t i = 0; i < nd; i++) {
            uint32_t e = t->ids[i];
            t->uses[base + e]++;
            if (t->slot_of[base + e] >= 0) {
                t->stamp[t->slot_of[base + e]] = t->plan_no;
                t->on_gpu[ng] = e;
                t->gpu_slot[ng++] = (uint32_t)t->slot_of[base + e];
                t->tier_hits++;
            } else {
                t->miss[nm++] = e;
            }
        }
        struct timespec f0, f1;
        if (t->qp)
            clock_gettime(CLOCK_MONOTONIC, &f0);
        if (nm && md->fetch(md->ctx, l, t->miss, nm, t->cpu_slots) != 0)
            return -1;
        if (t->qp) {
            clock_gettime(CLOCK_MONOTONIC, &f1);
            t->fetch_ns += (double)(f1.tv_sec - f0.tv_sec) * 1e9 +
                           (double)(f1.tv_nsec - f0.tv_nsec);
        }
        /* misses into the tier where it gives up an expert used less;
           the rest to the CPU */
        int32_t *dst = (int32_t *)t->fill; /* free until the sort below */
        const uint8_t **src = t->slots;
        uint32_t nl = 0;
        for (uint32_t i = 0; i < nm; i++) {
            uint32_t e = t->miss[i];
            int32_t s2 = tier_take(t, base + e);
            if (s2 >= 0) {
                dst[nl] = s2;
                t->miss[nl] = e; /* nl <= i: read already */
                src[nl++] = t->cpu_slots[i];
                t->on_gpu[ng] = e;
                t->gpu_slot[ng++] = (uint32_t)s2;
            } else {
                t->on_cpu[nc] = e;
                t->cpu_slots[nc++] = t->cpu_slots[i];
            }
        }
        if (nl && (ncp = tier_load(g, t, src, dst, nl, md->slot_bytes)) < 0)
            return -1;
        /* once on the card the cache's copies go first: JANAS_GPU_DEMOTE=0
           keeps them where they were */
        if (nl && md->demote)
            md->demote(md->ctx, l, t->miss, nl);
        for (uint32_t i = 0; i < ng; i++)
            t->ids[i] = t->on_gpu[i];
        t->cpu_experts += nc;
    }
    /* the fill of each expert again (t->fill held the slots above) */
    for (uint32_t e = 0; e < ne; e++)
        t->fill[e] = cnt[e];
    VkDeviceAddress B = t->buf.addr;
    uint32_t *t1 = (uint32_t *)(t->buf.map + t->o_tab1),
             *t2 = (uint32_t *)(t->buf.map + t->o_tab2);
    uint32_t n1 = 0, n2 = 0; /* tiles */
    /* vectors a tile: a matvec's workgroup's, or a *_mmid's */
    int r1 = by_rows(g, t, ly->gate.type, n) != VK_NULL_HANDLE,
        r2 = by_rows(g, t, ly->down.type, n) != VK_NULL_HANDLE;
    uint32_t s1 = r1 ? MVID_NV
                     : (iq4xs_wide(g, ly->gate.type, r1, n) ? 128 : 16),
             s2 = r2 ? MVID_NV
                     : (ly->down.type == JANAS_Q4_K && g->pipe_id4 ? 128 : 16);
    /* the matrices' bytes; a down matrix's rows may end inside a group */
    size_t gb = (size_t)md->eff * janas_qtype_row_bytes(ly->gate.type, md->dm),
           db = (size_t)md->dm * janas_qtype_row_bytes(ly->down.type, md->eff) +
                4,
           pb = (size_t)md->dm * nbf * JANAS_Q6KP_PLANE;
    for (uint32_t i = 0; i < ng; i++) {
        uint32_t e = t->ids[i], a = cnt[e], nv = cnt[e + 1] - a;
        VkDeviceAddress wg, wu, wd, p0 = 0, p1 = 0;
        if (t->n_slot) {
            VkDeviceAddress s = tier_addr(t, t->gpu_slot[i]);
            wg = s + ly->off[0], wu = s + ly->off[1], wd = s + ly->off[2];
            if (ly->down.type == JANAS_Q6_K_P) {
                p0 = ly->poff[0] ? s + ly->poff[0] : 0;
                p1 = ly->poff[1] ? s + ly->poff[1] : 0;
            }
        } else {
            const uint8_t *s = t->slots[i];
            wg = janas_gt_addr_of(g, s + ly->off[0], gb);
            wu = janas_gt_addr_of(g, s + ly->off[1], gb);
            wd = janas_gt_addr_of(g, s + ly->off[2], db);
            /* the planes the cache holds (none, one or both: level 1-3) */
            if (ly->down.type == JANAS_Q6_K_P &&
                ((ly->poff[0] &&
                  !(p0 = janas_gt_addr_of(g, s + ly->poff[0], pb))) ||
                 (ly->poff[1] &&
                  !(p1 = janas_gt_addr_of(g, s + ly->poff[1], pb)))))
                return -1;
        }
        if (!wg || !wu || !wd) {
            if (getenv("JANAS_GPU_VERBOSE"))
                fprintf(stderr,
                        "gpu plan: addr missing l=%u expert %u wg=%llx wu=%llx "
                        "wd=%llx\n",
                        l, e, (unsigned long long)wg, (unsigned long long)wu,
                        (unsigned long long)wd);
            return -1;
        }
        VkDeviceAddress x = B + t->o_xg + (VkDeviceAddress)a * nbd * 320;
        /* gate and up at ep floats a pair: the rows past eff stay zero */
        table_entry(t1 + 12 * (2 * i), wg, x,
                    B + t->o_egu + (VkDeviceAddress)a * ep * 4, nv, ep, 0, 0);
        table_entry(t1 + 12 * (2 * i + 1), wu, x,
                    B + t->o_egu + ((VkDeviceAddress)np + a) * ep * 4, nv, ep,
                    0, 0);
        table_entry(t2 + 12 * i, wd,
                    B + t->o_eh + (VkDeviceAddress)a * nbf * 320,
                    B + t->o_dout + (VkDeviceAddress)a * md->dm * 4, nv, md->dm,
                    p0, p1);
        for (uint32_t v = 0; v < nv; v += s1) {
            uint32_t *u = t1 + 4 * (t->tiles1 + n1);
            u[0] = 2 * i, u[1] = v, u[2] = u[3] = 0;
            u[4] = 2 * i + 1, u[5] = v, u[6] = u[7] = 0;
            n1 += 2;
        }
        for (uint32_t v = 0; v < nv; v += s2) {
            uint32_t *u = t2 + 4 * (t->tiles2 + n2++);
            u[0] = i, u[1] = v, u[2] = u[3] = 0;
        }
    }
    /* a matvec's rows in its workgroups' y, a *_mmid's in x */
    uint32_t *ind = (uint32_t *)(t->buf.map + t->o_ind);
    ind[0] = r1 ? 1 : (md->eff + 63) / 64, ind[2] = n1;
    ind[1] = r1 ? (md->eff + 63) / 64 : 1;
    ind[4] = r2 ? 1 : (md->dm + 63) / 64, ind[6] = n2;
    ind[5] = r2 ? (md->dm + 63) / 64 : 1;
    /* o_gt to o_ind are one range (gpu_token.c's layout), copied by the
       next submission */
    host_side(g, t, t->o_gt, t->o_ind + 32 - t->o_gt, 1);
    /* the last experts read into the tier, in the next segment's
       submission: a submission of their own, waited for, cost a round trip
       a layer; the CPU's experts left for cpu_part */
    if (ncp && janas_g_record_copies(g, t->cps, (uint32_t)ncp, 1) != 0)
        return -1;
    t->cp_pending = ncp != 0;
    t->pend_nc = nc;
    return 0;
}

int janas_gt_mtp_plan(struct janas_gpu *g, struct janas_gpu_tok *t,
                      const struct janas_gpu_tok_model *md, uint32_t n)
{
    return plan(g, t, md, 0, n);
}

/*
 * The experts plan left to the CPU (t->pend_nc), from layer l's normalized
 * input (copied to the mirror by the last submission) into their rows,
 * while the GPU computes its own; their copies to the card's memory
 * recorded in t->cb_rows, after a barrier on all that went before, for the
 * submission of the rest of the segment. 0, or -1.
 */
static int cpu_part(struct janas_gpu *g, struct janas_gpu_tok *t,
                    const struct janas_gpu_tok_model *md, uint32_t l,
                    uint32_t n)
{
    uint32_t nc = t->pend_nc, *cnt = t->cnt,
             *gt = (uint32_t *)(t->buf.map + t->o_gt), ncp = 0;
    for (uint32_t i = 0; i < nc; i++)
        t->ra[i] = cnt[t->on_cpu[i]], t->rb[i] = cnt[t->on_cpu[i] + 1];
    host_side(g, t, t->o_xnf, (size_t)n * md->dm * 4, 0);
    /* a single token: layer l + 1's likeliest experts not on the card read
       ahead, while the CPU computes its own and the GPU the rest of the
       segment, as the CPU's path reads ahead. Without it every miss was
       read when its layer asked, the GPU waiting: Qwen3-Next-80B with a
       4 GiB cache and a card of 2.5 GiB (issue #63), 39 ms of a pass's 190
       in the cache's reads, 0 read ahead (14 Nov 2026) */
    if (n == 1 && md->rank_ahead && md->read_ahead && t->n_slot &&
        l + 1 < md->n_layer && md->ahead_k <= 32) {
        uint32_t ids[32], keep[32], nk = 0, ne = md->n_expert;
        if (md->rank_ahead(md->ctx, l, (const float *)(t->buf.map + t->o_xnf),
                           md->ahead_k, ids) == 0) {
            for (uint32_t i = 0; i < md->ahead_k; i++)
                if (t->slot_of[(size_t)(l + 1) * ne + ids[i]] < 0)
                    keep[nk++] = ids[i];
            if (nk)
                md->read_ahead(md->ctx, l + 1, keep, nk);
        }
    }
    struct timespec c0, c1;
    if (t->qp)
        clock_gettime(CLOCK_MONOTONIC, &c0);
    if (md->cpu_rows(md->ctx, l, n, (const float *)(t->buf.map + t->o_xnf), nc,
                     t->on_cpu, t->cpu_slots, t->ra, t->rb, gt,
                     (float *)(t->buf.map + t->o_dout)) != 0)
        return -1;
    if (t->qp) {
        clock_gettime(CLOCK_MONOTONIC, &c1);
        t->cpu_ns += (double)(c1.tv_sec - c0.tv_sec) * 1e9 +
                     (double)(c1.tv_nsec - c0.tv_nsec);
    }
    for (uint32_t i = 0; i < nc; i++) {
        size_t o = t->o_dout + (size_t)t->ra[i] * md->dm * 4,
               b = (size_t)(t->rb[i] - t->ra[i]) * md->dm * 4;
        host_side(g, t, o, b, 1);
        if (t->local)
            t->cps[ncp++] = (struct janas_g_cp){.src = t->mirror.buf,
                                                .dst = t->buf.buf,
                                                .so = o,
                                                .dof = o,
                                                .bytes = b};
    }
    if (!t->cb_rows) {
        VkCommandBufferAllocateInfo ca = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = g->cp,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1};
        if (g->vkAllocateCommandBuffers(g->dev, &ca, &t->cb_rows) !=
            VK_SUCCESS) {
            t->cb_rows = VK_NULL_HANDLE;
            return -1;
        }
    }
    VkCommandBufferBeginInfo bb = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    if (g->vkResetCommandBuffer(t->cb_rows, 0) != VK_SUCCESS ||
        g->vkBeginCommandBuffer(t->cb_rows, &bb) != VK_SUCCESS)
        return -1;
    /* after the products submitted before, without a wait between */
    VkMemoryBarrier all = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                           .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                           .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT |
                                            VK_ACCESS_MEMORY_WRITE_BIT};
    g->vkCmdPipelineBarrier(t->cb_rows, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &all, 0,
                            NULL, 0, NULL);
    for (uint32_t i = 0; i < ncp; i++) {
        VkBufferCopy cp = {.srcOffset = t->cps[i].so,
                           .dstOffset = t->cps[i].dof,
                           .size = t->cps[i].bytes};
        g->vkCmdCopyBuffer(t->cb_rows, t->cps[i].src, t->cps[i].dst, 1, &cp);
    }
    if (ncp)
        g->vkCmdPipelineBarrier(t->cb_rows, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &all,
                                0, NULL, 0, NULL);
    return g->vkEndCommandBuffer(t->cb_rows) == VK_SUCCESS ? 0 : -1;
}

static double gt_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
static double g_fill_s, g_rec_s, g_sub_s, g_stash_s, g_plan_s;
static int g_fills;

/* The experts of layer l read ahead, where md->prefetch lets it: the
   mask of the pass before (lp_prev), or every missing expert when there
   is none. 0 or -1 by md->prefetch ignored. */
static void prefetch_ahead(struct janas_gpu *g, struct janas_gpu_tok *t,
                           const struct janas_gpu_tok_model *md, uint32_t l)
{
    (void)g;
    if (!md->prefetch || !t->layer_plan || l >= md->n_layer)
        return;
    const uint8_t *m = t->lp_prev ? t->lp_prev + (size_t)l * 64u : NULL;
    uint32_t want[GPLAN_MAX_EXPERTS], nw = 0;
    for (uint32_t e = 0; m && e < md->n_expert; e++)
        if (m[e >> 3] & (1u << (e & 7)))
            want[nw++] = e;
    if (nw)
        md->prefetch(md->ctx, l, want, nw);
    else
        md->prefetch(md->ctx, l, NULL, 0);
}

/* Segment s of a block of n tokens (seg: its shape's submissions): the
   plan of layer s - 1 on the CPU, then the submissions; ahead: layer s's
   experts read while the GPU computes. 0, or -1. */
static int seg_step(struct janas_gpu *g, struct janas_gpu_tok *t,
                    const struct janas_gpu_tok_model *md, VkCommandBuffer *seg,
                    uint32_t s, uint32_t n, uint32_t first, int hi,
                    uint32_t nch, int ahead)
{
    struct timespec p0, p1;
    double d0 = gt_now();
    if (t->qp)
        clock_gettime(CLOCK_MONOTONIC, &p0);
    if (s && t->layer_plan && !t->moe_joined) {
        if (t->lp_layer != s - 1) {
            const uint8_t *mask =
                t->lp_used ? t->lp_used + (size_t)(s - 1) * 64u : NULL;
            if (janas_gt_arena_layer_fill(g, t, md, s - 1, mask) != 0) {
                if (getenv("JANAS_GPU_VERBOSE"))
                    fprintf(stderr, "gpu seg_step: layer fill failed s=%u\n",
                            s);
                return -1;
            }
            t->lp_layer = s - 1;
            g_fill_s += gt_now() - d0;
            g_fills++;
        }
    } else if (s && !t->moe_joined && plan(g, t, md, s - 1, n) != 0) {
        if (getenv("JANAS_GPU_VERBOSE"))
            fprintf(stderr, "gpu seg_step: cpu plan failed s=%u\n", s);
        return -1;
    } else if (s) {
        g_plan_s += gt_now() - d0;
    }
    if (t->qp) {
        clock_gettime(CLOCK_MONOTONIC, &p1);
        t->plan_ns += (double)(p1.tv_sec - p0.tv_sec) * 1e9 +
                      (double)(p1.tv_nsec - p0.tv_nsec);
    }
    /* layer s's experts read while the GPU computes up to its router's
       choice, as the CPU's path reads the next layer's (model_ffn.c
       janas_m_prefetch_block): without, the GPU waited for each layer's
       reads, and on Qwen3.6-35B, whose experts do not all fit, the cache
       found 79% of them instead of 87% and the prompt was no faster (10
       Oct 2026) */
    if (ahead && s + 1 < t->n_seg) {
        if (t->layer_plan) {
            /* the layer's experts as the pass before chose them (the
               router's choice of this one is known only once it runs) */
            prefetch_ahead(g, t, md, s);
        } else {
            /* those the card's tier does not hold: the ones it holds were
               read again from the disk into slots of the cache in memory,
               giving up others that the next block read again in turn - on
               an RTX 5060 Ti a prompt went at 245-269 tokens/s, where the
               CPU alone read it at 385-400 (issue #50, 16 Nov 2026) */
            uint32_t want[4096], nw = 0; /* n_expert <= 4096, checked */
            for (uint32_t e = 0; e < md->n_expert; e++)
                if (!t->slot_of ||
                    t->slot_of[(size_t)s * md->n_expert + e] < 0)
                    want[nw++] = e;
            if (nw)
                md->prefetch(md->ctx, s, want, nw);
        }
    }
    /* past the first: the segment's products of the experts, then the
       rest - the CPU computing its experts between the two submissions,
       the GPU its own. qwen4exp's streams too: until 6 Dec 2026 they went
       whole, the rows of the experts the card's tier lacked never computed
       (on a card with memory of its own the top token was the CPU's at 4
       positions of 60) */
    int split = s != 0;
    VkCommandBuffer *a = &seg[2 * s], *b = &seg[2 * s + 1];
    double r0 = gt_now();
    if ((!*a && janas_gt_make_cb(g, t, md, a, n, first, hi, nch, (int)s,
                                 split) != 0) ||
        (split && !*b &&
         janas_gt_make_cb(g, t, md, b, n, first, hi, nch, (int)s, 2) != 0))
        return -1;
    g_rec_s += gt_now() - r0;
    double q0 = gt_now();
    VkCommandBuffer pre = t->cp_pending ? g->cb : VK_NULL_HANDLE;
    t->cp_pending = 0;
    if (!split) {
        if (janas_gt_submit_wait2(g, pre, a) != 0)
            return -1;
    } else if (!t->pend_nc) {
        VkCommandBuffer l3[3] = {pre, *a, *b};
        if (janas_gt_submit_list(g, l3, 3, 1) != 0)
            return -1;
    } else {
        VkCommandBuffer l2[2] = {pre, *a};
        if (janas_gt_submit_list(g, l2, 2, 0) != 0 ||
            cpu_part(g, t, md, s - 1, n) != 0)
            return -1;
        VkCommandBuffer r2[2] = {t->cb_rows, *b};
        if (janas_gt_submit_list(g, r2, 2, 1) != 0)
            return -1;
    }
    g_sub_s += gt_now() - q0;
    t->pend_nc = 0;
    return 0;
}

/* The submissions of a block shape ([n][ai][hi]) recorded for nch runs,
   or NULL (out of memory) */
VkCommandBuffer *janas_gt_segments(struct janas_gpu *g, struct janas_gpu_tok *t,
                                   uint32_t n, int ai, int hi, uint32_t nch)
{
    VkCommandBuffer **seg = &t->seg_cb[n][ai][hi];
    if (*seg && t->seg_nch[n][ai][hi] != nch)
        janas_gt_free_segments(g, t, seg); /* recorded for other runs: again */
    if (!*seg) {
        *seg = calloc(2 * t->n_seg, sizeof(**seg));
        if (!*seg)
            return NULL;
        t->seg_nch[n][ai][hi] = nch;
    }
    return *seg;
}

/* A group's submissions for a block shape and its runs: seg_cb's where it
   holds them for those runs or holds none, else one of t->gseg - never one
   this group took already (age past start): NULL then, or out of memory. */
static VkCommandBuffer *group_segments(struct janas_gpu *g,
                                       struct janas_gpu_tok *t, uint32_t n,
                                       int ai, int hi, uint32_t nch,
                                       uint32_t start)
{
    if (!t->seg_cb[n][ai][hi] || t->seg_nch[n][ai][hi] == nch)
        return janas_gt_segments(g, t, n, ai, hi, nch);
    struct gseg *old = NULL;
    for (int i = 0; i < GT_GSEG; i++) {
        struct gseg *e = &t->gseg[i];
        if (e->cb && e->n == n && e->ai == ai && e->hi == hi && e->nch == nch) {
            e->age = ++t->gseg_age;
            return e->cb;
        }
        if (!e->cb) { /* a free one first */
            if (!old || old->cb)
                old = e;
        } else if (e->age <= start && (!old || (old->cb && e->age < old->age)))
            old = e;
    }
    if (!old)
        return NULL;
    janas_gt_free_segments(g, t, &old->cb);
    if (!(old->cb = calloc(2 * t->n_seg, sizeof(*old->cb))))
        return NULL;
    old->n = n, old->ai = ai, old->hi = hi, old->nch = nch;
    old->age = ++t->gseg_age;
    return old->cb;
}

void janas_gt_free_gseg(struct janas_gpu *g, struct janas_gpu_tok *t)
{
    for (int i = 0; i < GT_GSEG; i++)
        janas_gt_free_segments(g, t, &t->gseg[i].cb);
}

/* A mixture's block: its n_layer + 1 submissions, each recorded once for
   its shape and runs, the CPU's plan between two of them. 0, or -1. */
int janas_gt_run_segments(struct janas_gpu *g, struct janas_gpu_tok *t,
                          const struct janas_gpu_tok_model *md, uint32_t n,
                          uint32_t first, int ai, int hi, uint32_t nch)
{
    VkCommandBuffer *seg = janas_gt_segments(g, t, n, ai, hi, nch);
    if (!seg)
        return -1;
    /* a block whose tokens choose some 4 times each expert or more: those
       few that no token takes are under 2% (e^-4) */
    int ahead = md->prefetch && (size_t)n * md->k >= 4 * (size_t)md->n_expert;
    t->moe_joined = 0;
    t->join_rec = 0;
    t->cp_pending = 0, t->pend_nc = 0, t->lp_layer = UINT32_MAX;
    if (t->lp_used)
        memset(t->lp_used, 0, (size_t)md->n_layer * 64u);
    g_fill_s = g_rec_s = g_sub_s = g_stash_s = g_plan_s = 0;
    g_fills = 0;
    double w0 = gt_now();
    for (uint32_t s = 0; s < t->n_seg; s++) {
        if (seg_step(g, t, md, seg, s, n, first, hi, nch, ahead) != 0) {
            if (getenv("JANAS_GPU_VERBOSE"))
                fprintf(stderr,
                        "gpu run_segments: failed s=%u n=%u layer_plan=%d "
                        "lp_layer=%u\n",
                        s, n, t->layer_plan, t->lp_layer);
            return -1;
        }
        lp_note(g, t, md, s, n);
    }
    if (t->lp_used && t->lp_prev) {
        memcpy(t->lp_prev, t->lp_used, (size_t)md->n_layer * 64u);
        if (getenv("JANAS_GPU_VERBOSE")) {
            uint32_t tot = 0;
            for (uint32_t l = 0; l < md->n_layer; l++)
                for (uint32_t e = 0; e < md->n_expert; e++)
                    tot += (t->lp_used[(size_t)l * 64u + (e >> 3)] >>
                            (e & 7)) &
                           1u;
            fprintf(stderr, "gpu layer plan union: %u experts (%u a layer)\n",
                    tot, tot / md->n_layer);
        }
    }
    if (getenv("JANAS_GPU_VERBOSE"))
        fprintf(stderr,
                "gpu run_segments done n=%u: %.2fs total, fill %.2fs (%d), "
                "plan %.2fs, record %.2fs, submit %.2fs, stash %.2fs\n",
                n, gt_now() - w0, g_fill_s, g_fills, g_plan_s, g_rec_s, g_sub_s,
                g_stash_s);
    return 0;
}

/*
 * A group of blocks layer by layer (issue #93; janas_gpu_tok_group): what
 * a block carries from one of its segments to the next - the residual's
 * two buffers, the feed-forward's input (floats, and quantized in blocks of
 * 256 and of 32), the shared expert's output and weight, the router's
 * choice and weights, its RoPE tables and the pass's words - kept for each
 * block in t->stash while the others run the same segment. Every other
 * buffer is made and used within a segment. The ranges of a block of n
 * tokens, at most GT_CARRY; their bytes in the stash, 256-aligned.
 */
#define GT_CARRY 14
static uint32_t carry(const struct janas_gpu_tok *t,
                      const struct janas_gpu_tok_model *md, uint32_t n,
                      size_t *off, size_t *len, size_t *total, int ng)
{
    uint32_t qd = md->n_head * md->hd, nc = 0;
    size_t big = md->dm > qd ? md->dm : qd,
           q = (size_t)n * big / JANAS_QK * 320, f = (size_t)n * md->dm * 4,
           p = (size_t)n * md->k * 4;
    /* qwen4exp: the streams replace the residual's two buffers, and the
       indexer's RoPE tables and the n-gram embeddings kept a block have to
       reach the layers that read them */
    if (md->hc) {
        size_t o[GT_CARRY], l[GT_CARRY], at = 0;
        uint32_t m = 0, need32 = 0;
        for (uint32_t l = 0; l < md->n_layer; l++) {
            const struct janas_gpu_tok_layer *ly = &md->layers[l];
            need32 |= (uint32_t)(janas_g_x_in_32(ly->gate.type) ||
                                 janas_g_x_in_32(ly->down.type) ||
                                 janas_g_x_in_32(ly->sh_gate_w.type) ||
                                 janas_g_x_in_32(ly->sh_down.type));
        }
        size_t qc = (size_t)n * md->dm / JANAS_QK * 320;
        o[m] = t->o_res, l[m++] = (size_t)n * md->hc * md->dm * 4;
        o[m] = t->o_yd, l[m++] = (size_t)n * md->dm * 4;
        o[m] = t->o_inj, l[m++] = (size_t)n * md->hc * 4;
        if (t->n_slot)
            o[m] = t->o_xnf, l[m++] = f;
        o[m] = t->o_q256, l[m++] = qc;
        if (need32 || t->n_slot) /* the experts' input: blocks of 32 too */
            o[m] = t->o_q32, l[m++] = qc;
        o[m] = t->o_sh, l[m++] = f;
        o[m] = t->o_pe, l[m++] = p;
        o[m] = t->o_pw, l[m++] = p;
        o[m] = t->o_shw, l[m++] = (size_t)n * 4;
        o[m] = t->o_rope, l[m++] = (size_t)n * md->n_rot * 4;
        o[m] = t->o_pos, l[m++] = JANAS_GT_POS_BYTES;
        if (ng && md->ng_layer < md->n_layer && t->o_ngemb) {
            o[m] = t->o_ngemb;
            l[m++] = f;
        }
        if (md->ix_heads && t->o_ixrope) {
            o[m] = t->o_ixrope;
            l[m++] = ((size_t)n + n / md->ix_ratio + 2) * md->n_rot * 4;
        }
        for (uint32_t i = 0; i < m; i++) {
            off[nc] = o[i];
            len[nc++] = l[i];
            at += (l[i] + 255) / 256 * 256;
        }
        *total = at;
        return nc;
    }
    size_t o[] = {t->o_x,  t->o_x1, t->o_q256, t->o_q32,  t->o_xnf, t->o_sh,
                  t->o_pe, t->o_pw, t->o_shw,  t->o_rope, t->o_pos},
           l[] = {f,
                  f,
                  q,
                  q,
                  f,
                  f,
                  p,
                  p,
                  (size_t)n * 4,
                  (size_t)n * md->n_rot * 4,
                  JANAS_GT_POS_BYTES};
    size_t at = 0;
    for (uint32_t i = 0; i < sizeof(o) / sizeof(o[0]); i++) {
        off[nc] = o[i];
        len[nc++] = l[i];
        at += (l[i] + 255) / 256 * 256;
    }
    *total = at;
    return nc;
}

/* A carried token-buffer range's offset and bytes inside one stash slot:
   the order of carry()'s ranges, each 256-aligned, at its highest length
   (the slot's layout is t->stash_len's). 0, or -1 when not carried. */
static int carry_find(const struct janas_gpu_tok *t,
                      const struct janas_gpu_tok_model *md, size_t off,
                      size_t *slot_off, size_t *len)
{
    size_t o[GT_CARRY], l[GT_CARRY], tot, at = 0;
    uint32_t nr = carry(t, md, t->stash_len, o, l, &tot, 1);
    for (uint32_t i = 0; i < nr; i++) {
        if (o[i] == off) {
            if (slot_off)
                *slot_off = at;
            if (len)
                *len = l[i];
            return 0;
        }
        at += (l[i] + 255) / 256 * 256;
    }
    return -1;
}

/* Whether any layer's routed experts read activations in blocks of 32 (a
   join needs their q32 layout carried then). */
static int join_need32(const struct janas_gpu_tok_model *md)
{
    for (uint32_t l = 0; l < md->n_layer; l++) {
        const struct janas_gpu_tok_layer *ly = &md->layers[l];
        if (janas_g_x_in_32(ly->gate.type) || janas_g_x_in_32(ly->down.type))
            return 1;
    }
    return 0;
}

/* Block sb's carried ranges into its place in the stash (sb >= 0), then
   block lb's back from there (lb >= 0), in one submission, waited for. */
static int stash_move(struct janas_gpu *g, struct janas_gpu_tok *t,
                      const struct janas_gpu_tok_model *md, int sb, uint32_t sn,
                      int lb, uint32_t ln, int save_ng, int load_ng)
{
    size_t off[GT_CARRY], len[GT_CARRY], per = t->stash_per;
    carry(t, md, t->stash_len, off, len, &per, 1); /* each block's place */
    VkCommandBufferBeginInfo bb = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    if (g->vkResetCommandBuffer(g->cb, 0) != VK_SUCCESS ||
        g->vkBeginCommandBuffer(g->cb, &bb) != VK_SUCCESS) {
        if (getenv("JANAS_GPU_VERBOSE"))
            fprintf(stderr, "stash_move: begin failed sb=%d lb=%d\n", sb, lb);
        return -1;
    }
    VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                          .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                          .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT |
                                           VK_ACCESS_MEMORY_WRITE_BIT};
    for (int k = 0; k < 2; k++) {
        int b = k ? lb : sb;
        if (b < 0)
            continue;
        size_t lo[GT_CARRY], ll[GT_CARRY], tot;
        uint32_t nr = carry(t, md, k ? ln : sn, lo, ll, &tot, 1);
        VkBufferCopy cp[GT_CARRY];
        size_t at = (size_t)b * per;
        uint32_t nc = 0;
        int join = t->moe_joined && t->join_rec;
        int slim = k && join;
        int lsave = !k && join;
        int q32unused = join && !join_need32(md);
        int ng = k ? load_ng : save_ng;
        for (uint32_t i = 0; i < nr; i++) {
            /* segments in the joined stage write these before reading;
               the joined stage's own yd and xnf never outlive it */
            int skip = (!ng && lo[i] == t->o_ngemb) ||
                       (slim && (lo[i] == t->o_q256 || lo[i] == t->o_q32 ||
                                 lo[i] == t->o_sh || lo[i] == t->o_pe ||
                                 lo[i] == t->o_pw || lo[i] == t->o_shw ||
                                 lo[i] == t->o_xnf));
            if (lsave && (lo[i] == t->o_yd || lo[i] == t->o_xnf ||
                          (q32unused && lo[i] == t->o_q32)))
                skip = 1;
            if (!skip)
                cp[nc++] = (VkBufferCopy){.srcOffset = k ? at : lo[i],
                                          .dstOffset = k ? lo[i] : at,
                                          .size = ll[i]};
            at += (len[i] + 255) / 256 * 256;
        }
        nr = nc;
        g->vkCmdPipelineBarrier(g->cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb,
                                0, NULL, 0, NULL);
        g->vkCmdCopyBuffer(g->cb, k ? t->stash.buf : t->buf.buf,
                           k ? t->buf.buf : t->stash.buf, nr, cp);
        /* on a card with memory of its own the plan reads the router's
           choice, and cpu_part the experts' input, from the mirror, where
           a segment's end left the last block's: the loaded block's too */
        if (k && t->local) {
            VkBufferCopy mc[GT_CARRY];
            uint32_t nm = 0;
            for (uint32_t i = 0; i < nr; i++)
                if (lo[i] == t->o_pe || (lo[i] == t->o_xnf && t->n_slot)) {
                    mc[nm] = cp[i];
                    mc[nm++].dstOffset = lo[i];
                }
            if (nm)
                g->vkCmdCopyBuffer(g->cb, t->stash.buf, t->mirror.buf, nm, mc);
        }
    }
    g->vkCmdPipelineBarrier(g->cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
                            NULL, 0, NULL);
    if (g->vkEndCommandBuffer(g->cb) != VK_SUCCESS) {
        if (getenv("JANAS_GPU_VERBOSE"))
            fprintf(stderr, "stash_move: end failed sb=%d lb=%d\n", sb, lb);
        return -1;
    }
    VkSubmitInfo sub = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                        .commandBufferCount = 1,
                        .pCommandBuffers = &g->cb};
    pthread_mutex_lock(&g->qlock);
    VkResult qr = g->vkQueueSubmit(g->queue, 1, &sub, g->fence);
    pthread_mutex_unlock(&g->qlock);
    int ok = qr == VK_SUCCESS;
    VkResult fr = ok ? g->vkWaitForFences(g->dev, 1, &g->fence, VK_TRUE,
                                          UINT64_MAX)
                     : qr;
    ok = ok && fr == VK_SUCCESS;
    if (!ok && getenv("JANAS_GPU_VERBOSE"))
        fprintf(stderr, "stash_move: submit failed sb=%d lb=%d qr=%d fr=%d\n",
                sb, lb, (int)qr, (int)fr);
    if (qr == VK_SUCCESS)
        g->vkResetFences(g->dev, 1, &g->fence);
    if (ok && lb >= 0 && t->local) {
        janas_gt_mirror_cache(g, t, t->o_pe, (size_t)ln * md->k * 4, 0);
        janas_gt_mirror_cache(g, t, t->o_xnf, (size_t)ln * md->dm * 4, 0);
    }
    return ok ? 0 : -1;
}

int janas_gt_stash_make(struct janas_gpu *g, struct janas_gpu_tok *t,
                        const struct janas_gpu_tok_model *md, uint32_t nbk,
                        uint32_t lmax)
{
    size_t off[GT_CARRY], len[GT_CARRY], per;
    carry(t, md, lmax, off, len, &per, 1);
    t->stash_per = per;
    t->stash_len = lmax;
    if (t->stash.buf && t->stash.bytes >= per * nbk)
        return 0;
    janas_g_free_stage(g, &t->stash);
    return janas_g_make_local(g, &t->stash, per * nbk);
}

static void group_profile_print(struct janas_gpu *g, struct janas_gpu_tok *t,
                                double wall)
{
    static const char *const nm[PH_N] = {
        "norm+quant",    "q k v",       "q k norm+rope", "attention",
        "attn merge",    "wo",          "gate+up",       "act",
        "down",          "output",      "ssm q k v z",   "ssm beta+alpha",
        "ssm conv",      "ssm recurrence", "ssm gate",   "router",
        "experts' sum",  "between segs", "hc mean",      "hc norm",
        "hc dense"};
    if (!t->qp || !t->n_ts || t->n_ts > MAX_TS)
        return;
    uint64_t *ts = malloc((size_t)t->n_ts * sizeof(*ts));
    if (!ts)
        return;
    if (g->vkGetQueryPoolResults(g->dev, t->qp, 0, t->n_ts, sizeof(*ts) * t->n_ts,
                                 ts, sizeof(uint64_t),
                                 VK_QUERY_RESULT_64_BIT |
                                     VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
        double ns[PH_N];
        memset(ns, 0, sizeof(ns));
        double all = 0;
        for (uint32_t i = 1; i < t->n_ts; i++) {
            double d = (double)((ts[i] - ts[i - 1]) & g->ts_mask) *
                       g->ts_period;
            ns[t->ph_of[i]] += d;
            all += d;
        }
        fprintf(stderr,
                "gpu group profile nts=%u: %.2fs gpu-span, wall %.2fs\n",
                t->n_ts, all * 1e-9, wall);
        for (int i = 0; i < PH_N; i++)
            if (ns[i] > 0)
                fprintf(stderr, "  %-14s %8.1f ms %5.1f%%\n", nm[i],
                        ns[i] * 1e-6, all > 0 ? 100.0 * ns[i] / all : 0.0);
    }
    free(ts);
}

/* R40: one layer's experts over the group's blocks joined (the W8 path's
   first half): the inputs the segments carried in the stash slots are
   gathered into one token buffer workspace, the plan and the experts run
   once over the group's tokens, and each block's result goes back into its
   slot. */
struct join_ws {
    uint32_t q256, q32, pe, pw, shw, sh, xg, egu, eh, dout, gt, inv, tab1,
        tab2, ind, yd, w8;
};

static int join_layout(const struct janas_gpu_tok *t,
                       const struct janas_gpu_tok_model *md, uint32_t n,
                       struct join_ws *w, int use_w8)
{
    size_t at = t->jb;
    size_t np = (size_t)n * md->k, nbd = md->dm / JANAS_QK;
    /* the experts' input: rows of NBD blocks of 256 (packed, as the
       experts' gather and products take them) */
    size_t q = (size_t)n * nbd * 320;
#define JT(Map, Bytes)                                                         \
    do {                                                                       \
        at = (at + 255) / 256 * 256;                                           \
        if (at + (Bytes) > t->buf.bytes)                                       \
            return -1;                                                         \
        w->Map = (uint32_t)at;                                                 \
        at += (Bytes);                                                         \
    } while (0)
    JT(q256, q);
    JT(q32, q);
    JT(pe, np * 4);
    JT(pw, np * 4);
    JT(shw, (size_t)n * 4);
    JT(sh, (size_t)n * md->dm * 4);
    JT(xg, np * nbd * 320);
    JT(egu, np * t->effp * 2 * 4);
    JT(eh, np * (t->effp / JANAS_QK) * 320);
    JT(dout, np * md->dm * 4);
    JT(gt, np * 4);
    JT(inv, np * 4);
    size_t nt = np / 16, nm = (size_t)n * md->k / MVID_NV;
    if (nm > nt)
        nt = nm;
    size_t tb1 = (t->tiles1 + 2 * (nt + md->n_expert)) * 16,
           tb2 = (t->tiles2 + nt + md->n_expert) * 16,
           tb1w = ((size_t)t->tiles1 + 4 * 2240) * 16,
           tb2w = ((size_t)t->tiles2 + 4 * 1120) * 16;
    JT(tab1, tb1 > tb1w ? tb1 : tb1w);
    JT(tab2, tb2 > tb2w ? tb2 : tb2w);
    JT(ind, 256);
    JT(yd, (size_t)n * md->dm * 4);
    /* W8: 64 experts' gate and up weights and inferzero-layout headers */
    size_t wb = (size_t)md->eff * md->dm,
           sb = (size_t)md->eff * (md->dm / 256) * 40;
    if (use_w8)
        JT(w8, 64 * 2 * (wb + sb));
    else
        w->w8 = 0;
#undef JT
    return 0;
}

static int join_layer(struct janas_gpu *g, struct janas_gpu_tok *t,
                      const struct janas_gpu_tok_model *md, uint32_t l,
                      const struct join_ws *w, uint32_t nbk,
                      const uint32_t *len, uint32_t n, int load_ng, int use_w8)
{
    size_t
        sv_q256 = t->o_q256, sv_q32 = t->o_q32, sv_pe = t->o_pe,
        sv_pw = t->o_pw, sv_shw = t->o_shw, sv_sh = t->o_sh, sv_xg = t->o_xg,
        sv_egu = t->o_egu, sv_eh = t->o_eh, sv_dout = t->o_dout,
        sv_gt = t->o_gt, sv_inv = t->o_inv, sv_tab1 = t->o_tab1,
        sv_tab2 = t->o_tab2, sv_ind = t->o_ind, sv_yd = t->o_yd;
    size_t qstride = (size_t)md->dm / JANAS_QK * 320;
    size_t per = t->stash_per;
    size_t off_q256, off_q32, off_pe, off_pw, off_sh, off_shw, off_yd;
    if (carry_find(t, md, sv_q256, &off_q256, NULL) != 0 ||
        carry_find(t, md, sv_q32, &off_q32, NULL) != 0 ||
        carry_find(t, md, sv_pe, &off_pe, NULL) != 0 ||
        carry_find(t, md, sv_pw, &off_pw, NULL) != 0 ||
        carry_find(t, md, sv_sh, &off_sh, NULL) != 0 ||
        carry_find(t, md, sv_shw, &off_shw, NULL) != 0 ||
        carry_find(t, md, sv_yd, &off_yd, NULL) != 0) {
        if (getenv("JANAS_GPU_VERBOSE"))
            fprintf(stderr, "gpu join_layer: a carried range is missing\n");
        return -1;
    }
    VkCommandBufferBeginInfo bb = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    if (g->vkResetCommandBuffer(g->cb, 0) != VK_SUCCESS ||
        g->vkBeginCommandBuffer(g->cb, &bb) != VK_SUCCESS)
        return -1;
    /* each block's inputs from its stash slot into the joined workspace */
    VkBufferCopy in[6 * JANAS_GT_GROUP_MAX];
    uint32_t ni = 0, r0 = 0;
    int need32 = join_need32(md);
    for (uint32_t b = 0; b < nbk; b++) {
        size_t sl = (size_t)b * per, nk = len[b];
#define JCP(SrcOff, DstOff, Bytes)                                             \
    in[ni++] = (VkBufferCopy){.srcOffset = sl + (SrcOff),                      \
                              .dstOffset = (DstOff),                           \
                              .size = (Bytes)}
        JCP(off_q256, w->q256 + (size_t)r0 * qstride, nk * qstride);
        if (need32)
            JCP(off_q32, w->q32 + (size_t)r0 * qstride, nk * qstride);
        JCP(off_pe, w->pe + (size_t)r0 * md->k * 4, nk * md->k * 4);
        JCP(off_pw, w->pw + (size_t)r0 * md->k * 4, nk * md->k * 4);
        JCP(off_sh, w->sh + (size_t)r0 * md->dm * 4, nk * md->dm * 4);
        JCP(off_shw, w->shw + (size_t)r0 * 4, nk * 4);
#undef JCP
        r0 += len[b];
    }
    g->vkCmdCopyBuffer(g->cb, t->stash.buf, t->buf.buf, ni, in);
    VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                          .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                          .dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                           VK_ACCESS_SHADER_WRITE_BIT};
    g->vkCmdPipelineBarrier(g->cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                            0, 1, &mb, 0, NULL, 0, NULL);
    /* the joined offsets take the helpers' fields; put them back after */
    t->o_q256 = w->q256, t->o_q32 = w->q32;
    t->o_pe = w->pe, t->o_pw = w->pw;
    t->o_shw = w->shw, t->o_sh = w->sh;
    t->o_xg = w->xg, t->o_egu = w->egu, t->o_eh = w->eh,
    t->o_dout = w->dout;
    t->o_gt = w->gt, t->o_inv = w->inv;
    t->o_tab1 = w->tab1, t->o_tab2 = w->tab2, t->o_ind = w->ind;
    VkPipeline bound = VK_NULL_HANDLE;
    t->w8_base = t->buf.addr + w->w8;
    t->w8_at = t->at.addr + (uint64_t)l * md->n_expert * 48;
    t->w8_on = use_w8;
    janas_gt_rec_plan(g, t, md, l, &bound, n);
    const struct janas_gpu_tok_layer *ly =
        md->blayers ? &md->blayers[l] : &md->layers[l];
    janas_gt_rec_experts(g, t, md, ly, &bound, t->buf.addr + w->yd, n, 0);
    t->w8_on = 0;
    t->o_q256 = sv_q256, t->o_q32 = sv_q32;
    t->o_pe = sv_pe, t->o_pw = sv_pw;
    t->o_shw = sv_shw, t->o_sh = sv_sh;
    t->o_xg = sv_xg, t->o_egu = sv_egu, t->o_eh = sv_eh,
    t->o_dout = sv_dout;
    t->o_gt = sv_gt, t->o_inv = sv_inv;
    t->o_tab1 = sv_tab1, t->o_tab2 = sv_tab2, t->o_ind = sv_ind;
    /* each block's result back into its stash slot */
    VkMemoryBarrier mb2 = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                           .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                           .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT};
    g->vkCmdPipelineBarrier(g->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb2, 0,
                            NULL, 0, NULL);
    VkBufferCopy out[JANAS_GT_GROUP_MAX];
    r0 = 0;
    for (uint32_t b = 0; b < nbk; b++) {
        out[b] = (VkBufferCopy){
            .srcOffset = w->yd + (size_t)r0 * md->dm * 4,
            .dstOffset = (size_t)b * per + off_yd,
            .size = (size_t)len[b] * md->dm * 4};
        r0 += len[b];
    }
    g->vkCmdCopyBuffer(g->cb, t->buf.buf, t->stash.buf, nbk, out);
    VkMemoryBarrier mb3 = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                           .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                           .dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                            VK_ACCESS_SHADER_WRITE_BIT |
                                            VK_ACCESS_TRANSFER_READ_BIT};
    g->vkCmdPipelineBarrier(g->cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, 1, &mb3, 0, NULL, 0, NULL);
    /* the first block's state back into the token's buffer, in the same
       submission as the layer's experts */
    {
        size_t slo[GT_CARRY], sll[GT_CARRY], sp;
        carry(t, md, t->stash_len, slo, sll, &sp, 1);
        size_t lo[GT_CARRY], ll[GT_CARRY], tt;
        uint32_t nr = carry(t, md, len[0], lo, ll, &tt, 1);
        VkBufferCopy l0[GT_CARRY];
        uint32_t nl = 0;
        size_t at = 0;
        for (uint32_t i = 0; i < nr; i++) {
            int skip =
                (!load_ng && lo[i] == t->o_ngemb) ||
                lo[i] == t->o_q256 || lo[i] == t->o_q32 ||
                lo[i] == t->o_sh || lo[i] == t->o_pe ||
                lo[i] == t->o_pw || lo[i] == t->o_shw ||
                lo[i] == t->o_xnf;
            if (!skip)
                l0[nl++] = (VkBufferCopy){.srcOffset = at,
                                          .dstOffset = lo[i],
                                          .size = ll[i]};
            at += (sll[i] + 255) / 256 * 256;
        }
        if (nl)
            g->vkCmdCopyBuffer(g->cb, t->stash.buf, t->buf.buf, nl, l0);
    }
    VkMemoryBarrier mb4 = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                           .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                           .dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                            VK_ACCESS_SHADER_WRITE_BIT};
    g->vkCmdPipelineBarrier(g->cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                            0, 1, &mb4, 0, NULL, 0, NULL);
    if (g->vkEndCommandBuffer(g->cb) != VK_SUCCESS) {
        if (getenv("JANAS_GPU_VERBOSE"))
            fprintf(stderr, "gpu join_layer: end failed\n");
        return -1;
    }
    VkSubmitInfo sub = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                        .commandBufferCount = 1,
                        .pCommandBuffers = &g->cb};
    pthread_mutex_lock(&g->qlock);
    int ok = g->vkQueueSubmit(g->queue, 1, &sub, g->fence) == VK_SUCCESS;
    pthread_mutex_unlock(&g->qlock);
    ok = ok && g->vkWaitForFences(g->dev, 1, &g->fence, VK_TRUE, UINT64_MAX) ==
                   VK_SUCCESS;
    g->vkResetFences(g->dev, 1, &g->fence);
    if (!ok && getenv("JANAS_GPU_VERBOSE"))
        fprintf(stderr, "gpu join_layer: submit/wait failed\n");
    return ok ? 0 : -1;
}

int janas_gt_run_group(struct janas_gpu *g, struct janas_gpu_tok *t,
                       const struct janas_gpu_tok_model *md, uint32_t nbk,
                       const uint32_t *len, const uint32_t *nch, int hi,
                       int (*in)(void *ctx, uint32_t b),
                       int (*out)(void *ctx, uint32_t b), void *ctx)
{
    int gp = getenv("JANAS_GPU_GROUP_PROFILE") != NULL && t->qp;
    if (gp) {
        t->n_ts = 0;
        VkCommandBufferBeginInfo bb = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        if (g->vkResetCommandBuffer(g->cb, 0) == VK_SUCCESS &&
            g->vkBeginCommandBuffer(g->cb, &bb) == VK_SUCCESS) {
            g->vkCmdResetQueryPool(g->cb, t->qp, 0, MAX_TS);
            if (g->vkEndCommandBuffer(g->cb) == VK_SUCCESS) {
                VkSubmitInfo sub = {
                    .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    .commandBufferCount = 1,
                    .pCommandBuffers = &g->cb};
                pthread_mutex_lock(&g->qlock);
                int ok = g->vkQueueSubmit(g->queue, 1, &sub, g->fence) ==
                         VK_SUCCESS;
                pthread_mutex_unlock(&g->qlock);
                ok = ok &&
                     g->vkWaitForFences(g->dev, 1, &g->fence, VK_TRUE,
                                        UINT64_MAX) == VK_SUCCESS;
                g->vkResetFences(g->dev, 1, &g->fence);
                if (!ok)
                    gp = 0;
            }
        }
    }
    /* each block's submissions: its logits (the last one's) or none */
    VkCommandBuffer *seg[JANAS_GT_GROUP_MAX];
    if (nbk > JANAS_GT_GROUP_MAX)
        return -1;
    uint32_t start = t->gseg_age;
    for (uint32_t b = 0; b < nbk; b++) {
        if (len[b] < 1 || len[b] > t->nb ||
            !(seg[b] = group_segments(g, t, len[b], b + 1 < nbk ? 2 : 0, hi,
                                      nch[b], start)))
            return -1;
    }
    int ahead =
        md->prefetch && (size_t)len[0] * md->k >= 4 * (size_t)md->n_expert;
    t->cp_pending = 0, t->pend_nc = 0, t->lp_layer = UINT32_MAX;
    if (t->lp_used)
        memset(t->lp_used, 0, (size_t)md->n_layer * 64u);
    g_fill_s = g_rec_s = g_sub_s = g_stash_s = g_plan_s = 0;
    g_fills = 0;
    double w0 = gt_now();
    const char *je = getenv("JANAS_MOE_JOIN");
    const char *we = getenv("JANAS_MOE_W8");
    int use_w8 = g->pipe_idxd && g->pipe_idxw && we && atoi(we) > 0;
    int joined = je && atoi(je) != 0 && md->hc && md->n_expert &&
                 t->layer_plan && t->p_pl && md->n_layer >= 2;
    struct join_ws ws;
    uint32_t total = 0;
    for (uint32_t b = 0; b < nbk && joined; b++)
        total += len[b];
    if (joined && join_layout(t, md, total, &ws, use_w8) != 0)
        joined = 0;
    t->moe_joined = joined;
    if (joined) {
        t->join_rec = 1;
        /* layer 0: attention and router of every block */
        for (uint32_t b = 0; b < nbk; b++) {
            if (in(ctx, b) != 0) {
                if (getenv("JANAS_GPU_VERBOSE"))
                    fprintf(stderr, "gpu join: in failed b=%u\n", b);
                return -1;
            }
            uint32_t first = b + 1 < nbk ? len[b] : len[b] - 1;
            if (seg_step(g, t, md, seg[b], 0, len[b], first, hi, nch[b],
                         ahead && !b) != 0) {
                if (getenv("JANAS_GPU_VERBOSE"))
                    fprintf(stderr, "gpu join: seg0 failed b=%u\n", b);
                return -1;
            }
            lp_note(g, t, md, 0, len[b]);
            double z0 = gt_now();
            if (stash_move(g, t, md, (int)b, len[b], -1, 0, 1, 1) != 0) {
                if (getenv("JANAS_GPU_VERBOSE"))
                    fprintf(stderr, "gpu join: save0 failed b=%u\n", b);
                return -1;
            }
            g_stash_s += gt_now() - z0;
        }
        for (uint32_t l = 0; l < md->n_layer; l++) {
            const uint8_t *mask =
                t->lp_used ? t->lp_used + (size_t)l * 64u : NULL;
            double z0 = gt_now();
            if (janas_gt_arena_layer_fill(g, t, md, l, mask) != 0) {
                if (getenv("JANAS_GPU_VERBOSE"))
                    fprintf(stderr, "gpu join: layer fill failed l=%u\n", l);
                return -1;
            }
            t->lp_layer = l;
            g_fill_s += gt_now() - z0;
            g_fills++;
            uint32_t s = l + 1;
            int lng = s <= md->ng_layer;
            int sng = s < md->ng_layer;
            z0 = gt_now();
            if (join_layer(g, t, md, l, &ws, nbk, len, total, lng,
                           use_w8) != 0) {
                if (getenv("JANAS_GPU_VERBOSE"))
                    fprintf(stderr, "gpu join: layer stage failed l=%u\n", l);
                return -1;
            }
            g_plan_s += gt_now() - z0;
            if (s + 1 == t->n_seg) {
                for (uint32_t b = 0; b < nbk; b++) {
                    if (b > 0) {
                        z0 = gt_now();
                        if (stash_move(g, t, md, -1, 0, (int)b, len[b], 1,
                                       lng) != 0) {
                            if (getenv("JANAS_GPU_VERBOSE"))
                                fprintf(stderr,
                                        "gpu join: load failed l=%u b=%u\n",
                                        l, b);
                            return -1;
                        }
                        g_stash_s += gt_now() - z0;
                    }
                    uint32_t first = b + 1 < nbk ? len[b] : len[b] - 1;
                    if (seg_step(g, t, md, seg[b], s, len[b], first, hi,
                                 nch[b], ahead && !b) != 0) {
                        if (getenv("JANAS_GPU_VERBOSE"))
                            fprintf(stderr, "gpu join: seg failed l=%u b=%u\n",
                                    l, b);
                        return -1;
                    }
                    lp_note(g, t, md, s, len[b]);
                    if (out(ctx, b) != 0) {
                        if (getenv("JANAS_GPU_VERBOSE"))
                            fprintf(stderr, "gpu join: out failed l=%u b=%u\n",
                                    l, b);
                        return -1;
                    }
                }
            } else {
                for (uint32_t b = 0; b < nbk; b++) {
                    uint32_t first = b + 1 < nbk ? len[b] : len[b] - 1;
                    if (seg_step(g, t, md, seg[b], s, len[b], first, hi,
                                 nch[b], ahead && !b) != 0) {
                        if (getenv("JANAS_GPU_VERBOSE"))
                            fprintf(stderr, "gpu join: seg failed l=%u b=%u\n",
                                    l, b);
                        return -1;
                    }
                    lp_note(g, t, md, s, len[b]);
                    int nb = b + 1 < nbk ? (int)b + 1 : -1;
                    z0 = gt_now();
                    if (stash_move(g, t, md, (int)b, len[b], nb,
                                   nb < 0 ? 0 : len[nb], sng, lng) != 0) {
                        if (getenv("JANAS_GPU_VERBOSE"))
                            fprintf(stderr,
                                    "gpu join: save/load failed l=%u b=%u\n",
                                    l, b);
                        return -1;
                    }
                    g_stash_s += gt_now() - z0;
                }
            }
        }
        t->join_rec = 0;
        t->moe_joined = 0;
    } else {
        for (uint32_t s = 0; s < t->n_seg; s++)
            for (uint32_t b = 0; b < nbk; b++) {
                if (!s && in(ctx, b) != 0)
                    return -1;
                uint32_t first = b + 1 < nbk ? len[b] : len[b] - 1;
                if (seg_step(g, t, md, seg[b], s, len[b], first, hi, nch[b],
                             ahead && !b) != 0)
                    return -1;
                lp_note(g, t, md, s, len[b]);
                if (s + 1 == t->n_seg) { /* done: its outputs, the next back */
                    if (out(ctx, b) != 0)
                        return -1;
                    double z0 = gt_now();
                    if (b + 1 < nbk &&
                        stash_move(g, t, md, -1, 0, (int)b + 1, len[b + 1],
                                   1, s <= md->ng_layer) != 0)
                        return -1;
                    g_stash_s += gt_now() - z0;
                    continue;
                }
                /* this block aside, the next one back (block 0 again past the
                   last); the first segment's blocks start from their inputs */
                int nb = b + 1 < nbk ? (int)b + 1 : 0;
                int lb = b + 1 < nbk && !s ? -1 : nb;
                if (lb == (int)b)
                    continue;
                double z0 = gt_now();
                if (stash_move(g, t, md, (int)b, len[b], lb,
                               lb < 0 ? 0 : len[lb], s <= md->ng_layer,
                               (s ? s - 1 : 0) <= md->ng_layer) != 0)
                    return -1;
                g_stash_s += gt_now() - z0;
            }
    }
    if (t->lp_used && t->lp_prev) {
        memcpy(t->lp_prev, t->lp_used, (size_t)md->n_layer * 64u);
        if (getenv("JANAS_GPU_VERBOSE")) {
            uint32_t tot = 0;
            for (uint32_t l = 0; l < md->n_layer; l++)
                for (uint32_t e = 0; e < md->n_expert; e++)
                    tot += (t->lp_used[(size_t)l * 64u + (e >> 3)] >>
                            (e & 7)) &
                           1u;
            fprintf(stderr, "gpu layer plan union: %u experts (%u a layer)\n",
                    tot, tot / md->n_layer);
        }
    }
    double w1 = gt_now();
    if (getenv("JANAS_GPU_VERBOSE"))
        fprintf(stderr,
                "gpu run_group done nbk=%u: %.2fs total, fill %.2fs (%d), "
                "plan %.2fs, record %.2fs, submit %.2fs, stash %.2fs\n",
                nbk, w1 - w0, g_fill_s, g_fills, g_plan_s, g_rec_s,
                g_sub_s, g_stash_s);
    if (gp)
        group_profile_print(g, t, w1 - w0);
    return 0;
}

#endif
