/* cpuinfo.h — Android/Linux CPU 拓扑探测
 *
 * 目的：避免 llama.cpp issue #21763 那个坑——
 * MediaTek/骁龙 上线程数超过大核数会导致性能崩坏（实测 35ms -> 3843ms）。
 *
 * 策略：
 *  1) 读 /sys/devices/system/cpu/cpuN/cpufreq/cpuinfo_max_freq 得到每核最大频率
 *  2) 按频率聚类，较高频率的那一组视为"大核"（performance cluster）
 *  3) 线程数默认 = 大核数（若无法区分则用总核数，但上限 8）
 *  4) 同时探测 LITTLE/BIG 的 core id，避免跨 cluster 调度抖动
 */
#ifndef CPUINFO_H
#define CPUINFO_H

#include <stdint.h>

#define CPUINFO_MAX_CORES 32

typedef struct {
    int      n_cores;                  /* 系统核数 */
    int      n_big;                    /* 高性能核数 */
    int      n_little;                 /* 能效核数 */
    uint64_t freq_khz[CPUINFO_MAX_CORES];  /* 每核最大频率，0 表示未知 */
    int      recommended_threads;       /* 建议线程数 */
    int      big_first_index;           /* 大核起始 id（-1 表示未知） */
} cpu_info;

/* 探测一次（结果缓存） */
const cpu_info *cpuinfo_get(void);

/* 打印摘要（调试用） */
void cpuinfo_dump(const cpu_info *ci);

#endif
