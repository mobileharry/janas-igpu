/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Harry Chen */
/*
 * lazy.h - reserved virtual memory committed on first use. Long-context
 * host buffers that are only touched up to the current position use this to
 * keep idle private commit low while preserving the full capacity.
 */
#ifndef JANAS_COMMON_LAZY_H
#define JANAS_COMMON_LAZY_H

#include <stddef.h>

/* Reserve bytes (zeroed when committed); NULL on failure. */
void *janas_lazy_reserve(size_t bytes);

/* Commit [off, off + len) of a reservation, rounded to pages. Returns 0 on
 * success, -1 on failure. Already committed pages are skipped. */
int janas_lazy_commit(void *p, size_t off, size_t len);

/* Release a reservation and all its committed pages. */
void janas_lazy_release(void *p, size_t bytes);

/* The page size used by the reservation (for callers that align ranges). */
size_t janas_lazy_page_size(void);

#endif
