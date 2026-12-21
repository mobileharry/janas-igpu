/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Harry Chen */
/* lazy.c - reserved virtual memory committed on first use (see lazy.h). */
#include "lazy.h"

#include <stdint.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

size_t janas_lazy_page_size(void)
{
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwPageSize ? (size_t)si.dwPageSize : 4096u;
#else
    long p = sysconf(_SC_PAGESIZE);
    return p > 0 ? (size_t)p : 4096u;
#endif
}

void *janas_lazy_reserve(size_t bytes)
{
    if (bytes == 0)
        return NULL;
    size_t page = janas_lazy_page_size();
    if (bytes > SIZE_MAX - page)
        return NULL;
    bytes = (bytes + page - 1) / page * page;
#ifdef _WIN32
    return VirtualAlloc(NULL, (SIZE_T)bytes, MEM_RESERVE, PAGE_NOACCESS);
#else
    void *p = mmap(NULL, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? NULL : p;
#endif
}

int janas_lazy_commit(void *p, size_t off, size_t len)
{
    if (!p || !len)
        return 0;
    size_t page = janas_lazy_page_size();
    if (off > SIZE_MAX - len)
        return -1;
    size_t start = off, end = off + len;
    if (start > SIZE_MAX - page)
        return -1;
    off = start / page * page;
    if (end < off + page)
        end = off + page;
    if (end > SIZE_MAX - (page - 1))
        return -1;
    end = (end + page - 1) / page * page;
#ifdef _WIN32
    uint8_t *base = p;
    uint8_t *at = base + off, *stop = base + end;
    while (at < stop) {
        MEMORY_BASIC_INFORMATION m;
        if (!VirtualQuery(at, &m, sizeof m))
            return -1;
        uint8_t *next = (uint8_t *)m.BaseAddress + m.RegionSize;
        if (next <= at)
            return -1;
        if (m.State == MEM_COMMIT) {
            at = next;
            continue;
        }
        if (next > stop)
            next = stop;
        if (!VirtualAlloc(at, (SIZE_T)(next - at), MEM_COMMIT, PAGE_READWRITE))
            return -1;
        at = next;
    }
#else
    if (mprotect((uint8_t *)p + off, end - off, PROT_READ | PROT_WRITE) != 0)
        return -1;
#endif
    return 0;
}

void janas_lazy_release(void *p, size_t bytes)
{
    if (!p)
        return;
#ifdef _WIN32
    (void)bytes;
    VirtualFree(p, 0, MEM_RELEASE);
#else
    size_t page = janas_lazy_page_size();
    if (bytes)
        bytes = (bytes + page - 1) / page * page;
    munmap(p, bytes ? bytes : page);
#endif
}
