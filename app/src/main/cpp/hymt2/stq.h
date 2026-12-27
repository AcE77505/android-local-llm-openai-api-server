/* stq.h — STQ1_0 (Sherry 1.25-bit 三值量化) 反量化
 *
 * 格式规格（全部经真实 GGUF 数据验证）:
 *   256 个权重一个 block，42 字节 = qs[32] + sign[8] + d(fp16)
 *   - qs:  每字节 2 个 group 的 4-bit codebook 索引 -> 64 个 group
 *   - sign: 每字节 8 个 group 的 1-bit 全局符号翻转 -> 64 位刚好用完
 *   - 每 group 覆盖 4 个权重，采用 stride-16 布局：
 *       group g (0..63):  chunk=g/16, gloc=g%16
 *       写入 y[chunk*64 + gloc + p*16], p=0..3
 *   - codebook 32 项：(sign<<4)|code 索引，每项 4 个 2-bit 值，
 *     值 0b00=-1, 0b01=0, 0b10=+1, 0b11=无效
 *   - 解码: y = (lane - 1) * d
 *
 * 关键不兼容点（必须记住）:
 *   官方文件把 STQ1_0 标为 type 42，而上游 llama.cpp 把 42 定义为
 *   GGML_TYPE_Q2_0(18B/64)。按 Q2_0 解析必然尺寸不符/越界。
 */
#ifndef STQ_H
#define STQ_H

#include <stdint.h>
#include <stddef.h>

/* 一个 STQ1_0 block 恰好 42 字节 */
typedef struct {
    uint8_t  qs[32];
    uint8_t  sign[8];
    uint16_t d;      /* fp16 小端 */
} block_stq1_0;

#define QK_STQ 256

/* fp16 -> fp32（不依赖 libm 的 frexp，用位运算实现，保证在无 FPU 辅助环境也正确） */
static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            /* 次正规数：规格化 */
            int e = -1;
            do { e++; mant <<= 1; } while ((mant & 0x400) == 0);
            mant &= 0x3FF;
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);   /* inf / nan */
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    union { uint32_t u; float f; } cv;
    cv.u = bits;
    return cv.f;
}

/* 反量化一个 block 到 256 个 float */
void stq_dequant_block(const block_stq1_0 *x, float *y);

/* 反量化 n 个权重（必须是 256 的倍数） */
void stq_dequant_row(const void *src, float *y, int64_t n);

/* 校验一个 block 是否符合 3:4 稀疏规则（每 group 恰好 1 个 0）。
 * 返回违规 group 数，正常为 0 */
int stq_validate_block(const block_stq1_0 *x);

#endif
