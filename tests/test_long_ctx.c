/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Harry Chen */
/*
 * test_long_ctx.c - the long-context threshold and the shared-host expert
 * arena budget used by the 128K profile.
 */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llm/expert_cache.h"
#include "llm/expert_cache_impl.h"
#include "llm/gpu_token.h"

static int fail;
static int checks;

static void check(int ok, const char *what)
{
    checks++;
    if (!ok) {
        printf("FAIL: %s\n", what);
        fail = 1;
    }
}

int main(void)
{
    check(JANAS_LONG_CTX_THRESHOLD == 32768u, "long context threshold is 32768");
    check(!janas_long_ctx(0), "empty context is not long");
    check(!janas_long_ctx(JANAS_LONG_CTX_THRESHOLD),
          "32768 is the short profile");
    check(janas_long_ctx(JANAS_LONG_CTX_THRESHOLD + 1),
          "32769 is the long profile");
    check(janas_long_ctx(131072), "128K is the long profile");
    check(janas_long_ctx_ring_rows(256) == 256, "ring rows start at 256");
    check(janas_long_ctx_ring_rows(257) == 512, "ring rows round up");
    check(janas_long_ctx_ring_rows(8192) == 8192, "exact power of two stays");
    check(janas_long_ctx_ring_rows(8193) == 16384, "ring rows double");
    size_t nb = 512, ix_nbs = 32768;
    check(!janas_gt_ixsc_shared(0, nb * ix_nbs, nb, (uint32_t)ix_nbs),
          "short context does not share the part buffer");
    check(!janas_gt_ixsc_shared(1, nb * ix_nbs - 1, nb, (uint32_t)ix_nbs),
          "long context needs the whole scratch");
    check(janas_gt_ixsc_shared(1, nb * ix_nbs, nb, (uint32_t)ix_nbs),
          "long context can share the part buffer");
    uint64_t budget = janas_expert_cache_gpu_prefix_budget();
    check(budget == (uint64_t)12 << 30, "prefix budget is 12 GiB");
    check(budget > JANAS_ARENA_GUARD, "prefix budget covers the guard page");
    check(janas_expert_cache_gpu_prefix(NULL, budget) == 0,
          "no cache has no GPU prefix");
    struct janas_expert_cache c;
    memset(&c, 0, sizeof c);
    c.n_cls = 1;
    c.slot_bytes = 8192;
    c.n_slots = 100;
    pthread_mutex_init(&c.api_lock, NULL);
    check(janas_expert_cache_gpu_prefix(&c, (uint64_t)100 * 8192) == 0,
          "whole arena needs no prefix");
    check(janas_expert_cache_gpu_prefix(&c, JANAS_ARENA_GUARD) == 0,
          "guard alone has no slots");
    uint64_t lim = (uint64_t)10 * 8192;
    check(janas_expert_cache_gpu_prefix(&c, lim) ==
              (uint64_t)9 * 8192 + JANAS_ARENA_GUARD,
          "prefix keeps whole slots plus the guard page");
    free(c.swap_buf);
    pthread_mutex_destroy(&c.api_lock);
    printf("test_long_ctx: %d checks, %s\n", checks, fail ? "FAILED" : "ok");
    return fail;
}
