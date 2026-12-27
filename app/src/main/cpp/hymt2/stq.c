/* stq.c — STQ1_0 反量化实现
 *
 * 逐行对照 PR #22836 的 dequantize_row_stq1_0 语义，并用真实 GGUF
 * 的 blk.0.attn_k.weight 数据做过 100% 一致性验证。
 */
#include "stq.h"

/* codebook：索引 (sign<<4)|code
 * sign=0 半区：第一个非零 lane 为 +1
 * sign=1 半区：所有非零 lane 取反
 * 每字节低->高 2bit 依次对应 p=0,1,2,3 四个 lane
 */
static const uint8_t STQ_CODEBOOK[32] = {
    /* sign = 0 */
    0xA9, 0x89, 0x29, 0x09, 0xA6, 0x86, 0x26, 0x06,
    0x9A, 0x92, 0x1A, 0x12, 0x6A, 0x62, 0x4A, 0x42,
    /* sign = 1 */
    0x01, 0x21, 0x81, 0xA1, 0x04, 0x24, 0x84, 0xA4,
    0x10, 0x18, 0x90, 0x98, 0x40, 0x48, 0x60, 0x68,
};

void stq_dequant_block(const block_stq1_0 *x, float *y) {
    const float d = fp16_to_fp32(x->d);

    /* 64 个 group：qs 每字节存 2 个 group 的低/高半字节 */
    for (int g = 0; g < 64; ++g) {
        const uint8_t code = (uint8_t)((x->qs[g >> 1] >> (4 * (g & 1))) & 0x0F);
        const uint8_t sign = (uint8_t)((x->sign[g >> 3] >> (g & 7)) & 0x01);

        /* 关键：查表索引必须把 sign 放到 bit4，与 llama.cpp 的
         * qpack = codebook[(sign << 4) | code] 完全一致 */
        const uint8_t qpack = STQ_CODEBOOK[((uint32_t)sign << 4) | code];

        /* stride-16 布局：group g 落在 chunk*64 + gloc + p*16 */
        const int chunk = g >> 4;        /* g / 16 */
        const int gloc  = g & 15;        /* g % 16  */
        const int base  = chunk * 64 + gloc;

        y[base +  0] = (float)((int)((qpack >> 0) & 0x3) - 1) * d;
        y[base + 16] = (float)((int)((qpack >> 2) & 0x3) - 1) * d;
        y[base + 32] = (float)((int)((qpack >> 4) & 0x3) - 1) * d;
        y[base + 48] = (float)((int)((qpack >> 6) & 0x3) - 1) * d;
    }
}

void stq_dequant_row(const void *src, float *y, int64_t n) {
    const block_stq1_0 *x = (const block_stq1_0 *)src;
    const int64_t nb = n / QK_STQ;
    for (int64_t i = 0; i < nb; ++i)
        stq_dequant_block(&x[i], y + i * QK_STQ);
}

int stq_validate_block(const block_stq1_0 *x) {
    float y[QK_STQ];
    stq_dequant_block(x, y);
    int bad = 0;
    const float d = fp16_to_fp32(x->d);
    for (int g = 0; g < 64; ++g) {
        const int chunk = g >> 4;
        const int gloc  = g & 15;
        const int base  = chunk * 64 + gloc;
        int zeros = 0, nonz = 0, badv = 0;
        for (int p = 0; p < 4; ++p) {
            const float v = y[base + p * 16];
            if (v == 0.0f) { zeros++; }
            else {
                nonz++;
                if (!(v == d || v == -d)) badv++;
            }
        }
        /* 3:4 规则：恰好 1 个 0，3 个 ±d */
        if (zeros != 1 || nonz != 3 || badv != 0) bad++;
    }
    return bad;
}

/* 供 q6k_neon.c 等外部模块使用，避免头文件重复定义 */
float stq_fp16_to_fp32(uint16_t h) { return fp16_to_fp32(h); }
