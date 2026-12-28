/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * sysinfo.c - see sysinfo.h. The order of the CPUs, for every system, and
 * what POSIX tells alike on Linux and macOS. What each system tells of its
 * CPUs and memory: sysinfo_linux.c, sysinfo_mac.c, sysinfo_win.c.
 */
#define _GNU_SOURCE
#include "sysinfo.h"
#include "pool.h"
#include "sysinfo_os.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int janas_cpu_layout(const int *allowed, int n_allowed,
                     struct janas_cpu_layout *l)
{
    int cand[JANAS_MAX_CPUS], nc = 0;
    if (allowed) {
        for (int i = 0; i < n_allowed && nc < JANAS_MAX_CPUS; i++)
            cand[nc++] = allowed[i];
    } else {
        nc = janas_os_allowed_cpus(cand, JANAS_MAX_CPUS);
    }
    if (nc <= 0)
        return -1;
    /* kind 0 performance, 1 efficiency, 2 low-power efficiency */
    int kind[JANAS_MAX_CPUS], leader[JANAS_MAX_CPUS];
    janas_os_cpu_kinds(cand, nc, kind, leader);
    l->n = l->n_p_cores = l->n_p_threads = 0;
    /* Blockspec R59's compute pool reserve: leave one efficiency core out
       of the pool by default (never zero, never all of them) so the OS
       keeps a fast CPU while the pool runs at realtime priority. Only the
       full layout is trimmed; a caller's allowed subset is taken as given,
       so api.c's layout and model_load's subset do not reserve twice. */
    int e_total = 0, p_lead[64], np_lead = 0, p_sibs = 0;
    for (int i = 0; i < nc; i++) {
        if (kind[i] == 1)
            e_total++;
        if (kind[i] == 0) {
            int seen = 0;
            for (int j = 0; j < np_lead; j++)
                seen |= p_lead[j] == leader[i];
            if (!seen && np_lead < 64)
                p_lead[np_lead++] = leader[i];
            else if (seen)
                p_sibs++;
        }
    }
    int drop_p[64], n_drop_p = 0;
    if (!allowed) {
        int reserve_p = 0;
        const char *rp = getenv("JANAS_RESERVE_P_CORES");
        if (!rp || !*rp)
            rp = getenv("BLOCKSPEC_RESERVE_P_CORES");
        if (rp && *rp) {
            long v = atol(rp);
            if (v >= 0 && v < 64)
                reserve_p = (int)v;
        }
        if (reserve_p > 0 && np_lead > reserve_p && p_sibs >= reserve_p)
            for (int r = 0; r < reserve_p; r++)
                drop_p[n_drop_p++] = p_lead[np_lead - 1 - r];
    }
    int keep_e = e_total;
    if (!allowed && e_total > 0) {
        int reserve_e = 1;
        const char *re = getenv("JANAS_RESERVE_E_CORES");
        if (!re || !*re)
            re = getenv("BLOCKSPEC_RESERVE_E_CORES");
        if (re && *re) {
            long v = atol(re);
            if (v >= 1 && v < 64)
                reserve_e = (int)v;
        }
        if (e_total > reserve_e)
            keep_e = e_total - reserve_e;
    }
    /* P leaders, P siblings, E leaders, E siblings */
    int e_seen = 0;
    for (int pass = 0; pass < 4; pass++)
        for (int i = 0; i < nc; i++) {
            int k = pass < 2 ? 0 : 1, want_leader = pass % 2 == 0;
            if (kind[i] != k)
                continue;
            int first = 1;
            for (int j = 0; j < i && first; j++)
                first = !(kind[j] == k && leader[j] == leader[i]);
            if (first != want_leader)
                continue;
            if (k == 1) {
                if (e_seen++ >= keep_e)
                    continue;
            } else {
                int drop = 0;
                for (int j = 0; j < n_drop_p; j++)
                    drop |= drop_p[j] == leader[i];
                if (drop)
                    continue;
            }
            l->cpus[l->n++] = cand[i];
            if (pass == 0)
                l->n_p_cores++;
            if (pass <= 1)
                l->n_p_threads++;
        }
    if (l->n == 0)
        return -1;
    return 0;
}

#ifndef _WIN32
#include <sys/resource.h>
#include <unistd.h>

double janas_cpu_seconds(void)
{
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0)
        return -1;
    return (double)ru.ru_utime.tv_sec + (double)ru.ru_utime.tv_usec * 1e-6 +
           (double)ru.ru_stime.tv_sec + (double)ru.ru_stime.tv_usec * 1e-6;
}

int janas_cpu_count(void)
{
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
}

#endif /* !_WIN32 */
