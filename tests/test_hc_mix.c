/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_hc_mix.c - qwen4exp's stream-mix matrices: each may be bf16 or Q8_0,
 * and the GPU's kind and byte count follow the matrix's own type: Q4_K is
 * not a mix format the whole token takes.
 */
#include <stdio.h>
#include <stdlib.h>

#include "llm/gpu_token.h"
#include "llm/quant.h"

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
    check(janas_gt_hc_kind(30) == 1, "bf16 (type 30) is kind 1");
    check(janas_gt_hc_kind(JANAS_Q8_0) == 2, "Q8_0 is kind 2");
    check(janas_gt_hc_kind(JANAS_BSQ4_DENSE) == 3,
          "BSQ4Dense is kind 3");
    check(janas_gt_hc_kind(JANAS_Q4_K) == 0, "Q4_K is not a mix kind");
    check(janas_gt_hc_kind(0) == 0, "untyped is not a mix kind");
    check(janas_gt_hc_bytes(1, 256, 8192) == (size_t)256 * 8192 * 2,
          "bf16 down is rows x cols x 2");
    check(janas_gt_hc_bytes(1, 4, 8192) == (size_t)4 * 8192 * 2,
          "bf16 inject is rows x cols x 2");
    check(janas_gt_hc_bytes(2, 256, 8192) == (size_t)256 * (8192 / 32) * 34,
          "Q8_0 down is rows x cols/32 x 34");
    check(janas_gt_hc_bytes(2, 8192, 256) == (size_t)8192 * (256 / 32) * 34,
          "Q8_0 up is rows x cols/32 x 34");
    check(janas_gt_hc_bytes(2, 4, 8192) == (size_t)4 * (8192 / 32) * 34,
          "Q8_0 inject is rows x cols/32 x 34");
    check(janas_gt_hc_bytes(2, 4, 8191) == 0,
          "Q8_0 cols not a multiple of 32 is refused");
    check(janas_gt_hc_bytes(3, 256, 8192) == (size_t)256 * (8192 / 256) * 160,
          "BSQ4Dense down is rows x cols/256 x 160");
    check(janas_gt_hc_bytes(3, 8192, 256) == (size_t)8192 * 160,
          "BSQ4Dense up is rows x 160");
    check(janas_gt_hc_bytes(3, 4, 8192) == (size_t)4 * (8192 / 256) * 160,
          "BSQ4Dense inject is rows x cols/256 x 160");
    check(janas_gt_hc_bytes(3, 4, 8191) == 0,
          "BSQ4Dense cols not a multiple of 256 is refused");
    check(janas_gt_hc_bytes(0, 256, 8192) == 0, "unknown kind has no bytes");
    check(janas_gt_hc_bytes(4, 256, 8192) == 0, "bad kind has no bytes");
    printf("test_hc_mix: %d checks, %s\n", checks, fail ? "FAILED" : "ok");
    return fail;
}
