/* cpuinfo.c — CPU 拓扑探测实现 */
#define _GNU_SOURCE
#include "cpuinfo.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/types.h>
#include <sched.h>

static cpu_info g_ci;
static int g_ready = 0;

static uint64_t read_u64_file(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    unsigned long long v = 0;
    if (fscanf(f, "%llu", &v) != 1) v = 0;
    fclose(f);
    return (uint64_t)v;
}

/* 按频率给核分档：以最高频为基准，>=80% 视为大核 */
static void classify(cpu_info *ci) {
    uint64_t fmax = 0, fmin = ~0ULL;
    int have = 0;
    for (int i = 0; i < ci->n_cores; i++) {
        if (ci->freq_khz[i] == 0) continue;
        have = 1;
        if (ci->freq_khz[i] > fmax) fmax = ci->freq_khz[i];
        if (ci->freq_khz[i] < fmin) fmin = ci->freq_khz[i];
    }

    if (!have || fmax == fmin) {
        /* 频率全相同（这台 A55 x8 就是这种情况），或读不到：
         * 视为同构，线程数用总核数，但不超过 8
         * （超过物理核数没有收益，还会因调度抖动变慢） */
        ci->n_big = ci->n_cores;
        ci->n_little = 0;
        ci->big_first_index = 0;
        ci->recommended_threads = ci->n_cores > 8 ? 8 : ci->n_cores;
        return;
    }

    uint64_t threshold = fmax * 8 / 10;   /* 80% 分界 */
    ci->n_big = 0;
    ci->n_little = 0;
    ci->big_first_index = -1;
    for (int i = 0; i < ci->n_cores; i++) {
        if (ci->freq_khz[i] >= threshold) {
            if (ci->big_first_index < 0) ci->big_first_index = i;
            ci->n_big++;
        } else {
            ci->n_little++;
        }
    }
    if (ci->n_big < 1) { ci->n_big = 1; ci->big_first_index = ci->n_cores - 1; }

    /* 关键：#21763 的教训 —— 线程数不应超过大核数。
     * 但大核很少（例如 1 个 X925）时全用大核也不划算，
     * 因为大核之间也需并行；这里取 min(big, 8)，
     * 若大核 <= 2 则允许加 2 个中等核（fmax*0.6 以上）。 */
    int rec = ci->n_big;
    if (ci->n_big <= 2) {
        /* 找一个中间档：>= 60% 最高频 */
        uint64_t mid = fmax * 6 / 10;
        int n_mid = 0;
        for (int i = 0; i < ci->n_cores; i++)
            if (ci->freq_khz[i] >= mid) n_mid++;
        rec = n_mid;
    }
    if (rec > 8) rec = 8;
    if (rec < 1) rec = 1;
    ci->recommended_threads = rec;
}

const cpu_info *cpuinfo_get(void) {
    if (g_ready) return &g_ci;
    memset(&g_ci, 0, sizeof(g_ci));
    g_ci.big_first_index = -1;

    long nc = sysconf(_SC_NPROCESSORS_ONLN);
    if (nc < 1) nc = 1;
    if (nc > CPUINFO_MAX_CORES) nc = CPUINFO_MAX_CORES;
    g_ci.n_cores = (int)nc;

    for (int i = 0; i < g_ci.n_cores; i++) {
        char p[128];
        snprintf(p, sizeof(p),
                 "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
        g_ci.freq_khz[i] = read_u64_file(p);
    }
    classify(&g_ci);
    g_ready = 1;
    return &g_ci;
}

void cpuinfo_dump(const cpu_info *ci) {
    if (!ci) return;
    fprintf(stderr, "[cpu] cores=%d big=%d little=%d threads=%d big_start=%d\n",
            ci->n_cores, ci->n_big, ci->n_little,
            ci->recommended_threads, ci->big_first_index);
    fprintf(stderr, "[cpu] freq(kHz):");
    for (int i = 0; i < ci->n_cores && i < 16; i++)
        fprintf(stderr, " %llu", (unsigned long long)ci->freq_khz[i]);
    fprintf(stderr, "\n");
}


/* ---------- 当前允许的 CPU（随 cpuset 变化） ---------- */

int cpu_allowed_count(void) {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0) return 0;
    int n = 0;
    for (int i = 0; i < CPU_SETSIZE; i++) if (CPU_ISSET(i, &set)) n++;
    return n;
#else
    return 0;
#endif
}

int cpu_allowed_list(char *buf, int cap) {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0) return 0;
    int n = 0, i = 0;
    buf[0] = '\0';
    while (i < CPU_SETSIZE) {
        if (!CPU_ISSET(i, &set)) { i++; continue; }
        int j = i;
        while (j + 1 < CPU_SETSIZE && CPU_ISSET(j + 1, &set)) j++;
        int w;
        if (j == i) w = snprintf(buf + n, (size_t)(cap - n), i ? ",%d" : "%d", i);
        else        w = snprintf(buf + n, (size_t)(cap - n), i ? ",%d-%d" : "%d-%d", i, j);
        if (w <= 0 || n + w >= cap) break;
        n += w;
        i = j + 1;
    }
    return n;
#else
    (void)buf; (void)cap;
    return 0;
#endif
}
