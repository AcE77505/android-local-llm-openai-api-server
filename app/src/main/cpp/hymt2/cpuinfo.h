/* cpuinfo.h — Android/Linux CPU 拓扑探测
 *
 * 目的：避免 llama.cpp issue #21763 那个坑——
 * MediaTek/骁龙 上线程数超过大核数会导致性能崩坏（实测 35ms -> 3843ms）。
 *
 * 策略：
 *  1) 读 /sys/devices/system/cpu/cpuN/cpu_capacity 得到每核相对算力（首选）
 *     读不到时退回 /sys/devices/system/cpu/cpuN/cpufreq/cpuinfo_max_freq
 *  2) 算力 >= 最快核 50% 的核视为"性能层"（performance tier）
 *     —— 只看频率是不够的：同频大小核（如 4xA76 + 4xA55 都在 2.0GHz）
 *        频率完全一样，按频率聚类会把它判成同构，decode 被小核拖慢 2 倍。
 *  3) 线程数默认 = 性能层核数（同构则用总核数，上限 8）
 *  4) 计算期间把工作线程绑到性能层的核上，避免小核成为屏障上的落后者
 */
#ifndef CPUINFO_H
#define CPUINFO_H

#include <stdint.h>

#define CPUINFO_MAX_CORES 32

typedef struct {
    int      n_cores;                  /* 系统核数 */
    int      n_big;                    /* 性能层核数 */
    int      n_little;                 /* 其余核数 */
    uint64_t freq_khz[CPUINFO_MAX_CORES];  /* 每核最大频率，0 表示未知 */
    uint32_t capacity[CPUINFO_MAX_CORES];  /* 每核相对算力（cpu_capacity），0 表示未知 */
    uint32_t big_mask;                 /* 性能层核的位掩码 */
    int      recommended_threads;       /* 建议线程数 */
    int      big_first_index;           /* 大核起始 id（-1 表示未知） */
} cpu_info;

/* 探测一次（结果缓存） */
const cpu_info *cpuinfo_get(void);

/* 当前进程**此刻**被允许使用的 CPU 数（读 sched_getaffinity）。
 *
 * 为什么不能用 sysconf(_SC_NPROCESSORS_ONLN) 或 Java 的
 * availableProcessors()：Android 会根据进程状态把它在 cpuset 组之间
 * 搬来搬去（前台 top-app / 后台 background 的核数不同），而这两个接口
 * 报的是系统总核数（恒为 8），与实际可用的核不一致。
 *
 * 返回 0 表示读取失败（调用方应退回原线程数）。
 */
int cpu_allowed_count(void);

/* 把当前允许的核列表写进 buf（形如 "0-1"），返回长度；失败返回 0 */
int cpu_allowed_list(char *buf, int cap);

/* 本轮计算该用哪些核（位掩码）：
 *  - 取性能层（见文件头第 2 条）
 *  - 与此刻 sched_getaffinity 允许的核求交（后台 cpuset 可能只剩小核）
 *  - 求交为空时退回"允许集全体"（后台只剩小核，没得挑）
 * 返回 0 表示不限制（同构芯片或探测失败）——调用方按原逻辑，不要绑核。
 */
uint32_t cpu_compute_mask(void);

/* 打印摘要（调试用） */
void cpuinfo_dump(const cpu_info *ci);

#endif
