/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Harry Chen */
/*
 * test_lazy.c - reserved virtual memory committed on demand: boundaries,
 * idempotent commits and zero-filled newly committed pages.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "common/lazy.h"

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
    size_t page = janas_lazy_page_size();
    check(page >= 4096 && (page & (page - 1)) == 0,
          "page size is a power of two and at least 4096");
    check(janas_lazy_reserve(0) == NULL, "zero bytes cannot be reserved");
    check(janas_lazy_commit(NULL, 0, 64) == 0,
          "committing without a reservation is a no-op");
    check(janas_lazy_commit(NULL, 0, 0) == 0, "empty commit is a no-op");
    size_t bytes = page * 3 + 17;
    uint8_t *p = janas_lazy_reserve(bytes);
    check(p != NULL, "reserve succeeds");
    if (!p)
        return 1;
    check(janas_lazy_commit(p, 0, page) == 0, "first page commits");
    memset(p, 0x5a, page);
    check(p[0] == 0x5a && p[page - 1] == 0x5a,
          "first page readable and writable");
    check(janas_lazy_commit(p, 0, page) == 0,
          "recommitting an already committed page succeeds");
    check(janas_lazy_commit(p, page, page) == 0, "second page commits");
    check(p[page] == 0 && p[page * 2 - 1] == 0,
          "newly committed page is zero filled");
    check(janas_lazy_commit(p, page + 7, page + 5) == 0,
          "unaligned commit crossing page boundaries succeeds");
    p[page + 7] = 0x33;
    p[page * 2 + 4] = 0x44;
    check(p[page + 7] == 0x33 && p[page * 2 + 4] == 0x44,
          "bytes across a page boundary stay readable and writable");
    check(janas_lazy_commit(p, bytes - 1, 1) == 0,
          "last byte's page commits");
    p[page * 3 + 2] = 0x55;
    p[bytes - 1] = 0x66;
    check(p[page * 3 + 2] == 0x55 && p[bytes - 1] == 0x66,
          "last page and last byte of the reservation are usable");
    check(janas_lazy_commit(p, 0, bytes) == 0,
          "committing the whole reservation again succeeds");
    uint8_t *q = janas_lazy_reserve(page * 2);
    check(q != NULL, "second reservation succeeds");
    if (q) {
        check(janas_lazy_commit(q, 0, page) == 0, "second reservation page 0");
        check(janas_lazy_commit(q, page - 4, 8) == 0,
              "small range crossing a page boundary commits both pages");
        check(q[page] == 0 && q[page + 3] == 0,
              "page after the crossing range is zero filled");
        q[page + 2] = 0x77;
        check(q[page + 2] == 0x77, "page after the crossing range is usable");
        janas_lazy_release(q, page * 2);
    }
    janas_lazy_release(p, bytes);
    janas_lazy_release(NULL, bytes);
    printf("test_lazy: %d checks, %s\n", checks, fail ? "FAILED" : "ok");
    return fail;
}
