/* isa.h — ARM ISA 特性运行时探测
 *
 * 为什么必须运行时探测：
 *   用 -march=...i8mm 编出的二进制一旦遇到不支持的 CPU 就直接 SIGILL。
 *   本机 (Cortex-A55 / MT6873) 只到 ARMv8.2-A + dotprod，不含 i8mm
 *   （实测直接 Illegal instruction）。
 *   而高通骁龙 8 Elite 的 Oryon (X925/A725) 支持 i8mm + bf16。
 *   所以同一个二进制必须能在两种设备上都跑 -> 运行时按 /proc/cpuinfo 分流。
 *
 * 探测方式：读 /proc/cpuinfo 的 Features 字段（Android 上可靠）。
 */
#ifndef ISA_H
#define ISA_H

typedef struct {
    int neon;      /* asimd */
    int dotprod;   /* asimddp  -> vdotq_s32 (ARMv8.2) */
    int i8mm;      /* i8mm     -> vmmlaq_s32 (ARMv8.6) */
    int bf16;      /* bf16     -> bfdot (ARMv8.6) */
    int sve;
    int sve2;
} isa_caps;

/* 探测（缓存结果） */
const isa_caps *isa_get(void);
void isa_dump(const isa_caps *c);

#endif
