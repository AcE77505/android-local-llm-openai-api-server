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

/* 给核分档。
 *
 * 首选 cpu_capacity（内核算力评分，同频大小核就靠它区分）：
 *   例：4xA55 cpu_capacity=365 + 4xA76 cpu_capacity=1024，主频全是 2.0GHz。
 *   只读 cpuinfo_max_freq 会把 8 个核看成完全一样 → 判成同构 → 8 线程等分，
 *   A76 干完在 pthread_join 上等 A55，实测 decode 从 179ms 退化到 382ms。
 * 取 >= 最快核 50% 的核为性能层。
 *
 * 没有 cpu_capacity 时才退回按频率聚类（>=80% 分界）；频率全同则判为同构。
 */
static void classify(cpu_info *ci) {
    uint32_t cmax = 0;
    int have_cap = 0;
    for (int i = 0; i < ci->n_cores; i++) {
        if (ci->capacity[i] == 0) continue;
        have_cap = 1;
        if (ci->capacity[i] > cmax) cmax = ci->capacity[i];
    }

    if (have_cap) {
        /* 算力全相同 -> 同构，不绑核、线程数用总核数（上限 8） */
        int same = 1;
        for (int i = 1; i < ci->n_cores; i++)
            if (ci->capacity[i] != ci->capacity[0]) { same = 0; break; }
        if (!same) {
            uint32_t thr = cmax / 2;   /* 50% 分界 */
            ci->n_big = 0;
            ci->n_little = 0;
            ci->big_first_index = -1;
            ci->big_mask = 0;
            for (int i = 0; i < ci->n_cores; i++) {
                if (ci->capacity[i] >= thr) {
                    if (ci->big_first_index < 0) ci->big_first_index = i;
                    ci->n_big++;
                    if (i < 32) ci->big_mask |= (1u << i);
                } else {
                    ci->n_little++;
                }
            }
            if (ci->n_big < 1) {          /* 兜底：至少留一个 */
                ci->n_big = 1;
                ci->big_first_index = ci->n_cores - 1;
                ci->big_mask = (1u << ci->big_first_index);
            }
            int rec = ci->n_big;
            if (rec > 8) rec = 8;
            if (rec < 1) rec = 1;
            ci->recommended_threads = rec;
            return;
        }
    }

    /* ---- 无 cpu_capacity：按频率聚类 ---- */
    uint64_t fmax = 0, fmin = ~0ULL;
    int have = 0;
    for (int i = 0; i < ci->n_cores; i++) {
        if (ci->freq_khz[i] == 0) continue;
        have = 1;
        if (ci->freq_khz[i] > fmax) fmax = ci->freq_khz[i];
        if (ci->freq_khz[i] < fmin) fmin = ci->freq_khz[i];
    }

    if (!have || fmax == fmin) {
        /* 频率全同（或读不到）：**无法**证明是同构，但也没有可用信号。
         * 当作同构处理，线程数用总核数、上限 8，且不绑核。 */
        ci->n_big = ci->n_cores;
        ci->n_little = 0;
        ci->big_first_index = 0;
        ci->big_mask = 0;                  /* 0 = 不限制 */
        ci->recommended_threads = ci->n_cores > 8 ? 8 : ci->n_cores;
        return;
    }

    uint64_t threshold = fmax * 8 / 10;   /* 80% 分界 */
    ci->n_big = 0;
    ci->n_little = 0;
    ci->big_first_index = -1;
    ci->big_mask = 0;
    for (int i = 0; i < ci->n_cores; i++) {
        if (ci->freq_khz[i] >= threshold) {
            if (ci->big_first_index < 0) ci->big_first_index = i;
            ci->n_big++;
            if (i < 32) ci->big_mask |= (1u << i);
        } else {
            ci->n_little++;
        }
    }
    if (ci->n_big < 1) {
        ci->n_big = 1;
        ci->big_first_index = ci->n_cores - 1;
        ci->big_mask = (1u << ci->big_first_index);
    }

    /* 关键：#21763 的教训 —— 线程数不应超过大核数。
     * 但大核很少（例如 1 个 X925）时全用大核也不划算，
     * 这里接近频率（fmax*0.6 以上）的核补到最多 2 个位置，
     * 只是**改线程数**，绑核掩码仍只用性能层。 */
    int rec = ci->n_big;
    if (ci->n_big <= 2) {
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
        snprintf(p, sizeof(p),
                 "/sys/devices/system/cpu/cpu%d/cpu_capacity", i);
        g_ci.capacity[i] = (uint32_t)read_u64_file(p);
    }
    classify(&g_ci);
    g_ready = 1;
    return &g_ci;
}

void cpuinfo_dump(const cpu_info *ci) {
    if (!ci) return;
    fprintf(stderr, "[cpu] cores=%d big=%d little=%d threads=%d big_start=%d mask=0x%x\n",
            ci->n_cores, ci->n_big, ci->n_little,
            ci->recommended_threads, ci->big_first_index, ci->big_mask);
    fprintf(stderr, "[cpu] freq(kHz):");
    for (int i = 0; i < ci->n_cores && i < 16; i++)
        fprintf(stderr, " %llu", (unsigned long long)ci->freq_khz[i]);
    fprintf(stderr, "\n[cpu] capacity:");
    for (int i = 0; i < ci->n_cores && i < 16; i++)
        fprintf(stderr, " %u", ci->capacity[i]);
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

/* 本轮计算该用哪些核（位掩码）。0 = 不限制。 */
uint32_t cpu_compute_mask(void) {
#if defined(__linux__)
    const cpu_info *ci = cpuinfo_get();
    if (ci->big_mask == 0) return 0;        /* 同构或探测失败 -> 不绑核 */

    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0) return ci->big_mask;

    uint32_t m = 0;
    for (int i = 0; i < CPU_SETSIZE && i < 32; i++)
        if ((ci->big_mask & (1u << i)) && CPU_ISSET(i, &set)) m |= (1u << i);
    if (m != 0) return m;

    /* 性能层全被 cpuset 排除了（后台只剩小核）：没得挑，用允许的全体 */
    m = 0;
    for (int i = 0; i < CPU_SETSIZE && i < 32; i++)
        if (CPU_ISSET(i, &set)) m |= (1u << i);
    return m;
#else
    return 0;
#endif
}
