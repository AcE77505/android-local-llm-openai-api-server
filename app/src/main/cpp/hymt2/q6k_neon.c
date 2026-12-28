/* q6k_neon.c — Q6_K 的 NEON 反量化
 *
 * Q6_K 布局（210 字节 / 256 权重）：
 *   ql[128]    ql[l] / ql[l+32] 各含 2 个 4-bit 低位
 *   qh[64]     qh[l] 含 4 个 2-bit 高位，分别补到上面 4 个 4-bit 的 bit4-5
 *   scales[16] 每 16 个权重一个 int8 scale
 *   d          fp16 全局缩放
 *
 * 与 matmul.c 里标量版 dequant_q6k_row 逐位等价：
 *   对 half=0/1、l=0..31：
 *     q1 = (ql[l]      & 0xF) | (((qh[l] >> 0) & 3) << 4) - 32
 *     q2 = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4) - 32
 *     q3 = (ql[l]      >> 4)  | (((qh[l] >> 4) & 3) << 4) - 32
 *     q4 = (ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4) - 32
 *   写往 y[l+0]、y[l+32]、y[l+64]、y[l+96]，再乘 d * scales[is]，
 *   其中 is = l/16，且 half 使 sc 指针前移 8。
 *
 * 这里只做解包与乘法，运算顺序与标量版一致，结果逐位相同。
 */
#include "q6k_neon.h"
#include <stdint.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>

typedef struct {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
} block_q6_K_n;

static inline float h2f_n(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            int e = -1;
            do { e++; mant <<= 1; } while ((mant & 0x400) == 0);
            mant &= 0x3FF;
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    union { uint32_t u; float f; } cv; cv.u = bits; return cv.f;
}

/* 把 16 个 int8 值乘以 scale 后写入 y（每 4 个一组转到 fp32） */
static inline void store_scaled(int8x16_t q, float *y, float s) {
    const int16x8_t lo16 = vmovl_s8(vget_low_s8(q));    /* 0..7  */
    const int16x8_t hi16 = vmovl_s8(vget_high_s8(q));   /* 8..15 */
    vst1q_f32(y + 0,  vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),  s));
    vst1q_f32(y + 4,  vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), s));
    vst1q_f32(y + 8,  vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),  s));
    vst1q_f32(y + 12, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), s));
}

void q6k_dequant_row_neon(void *dst, const void *src, uint64_t n) {
    const uint64_t nb = n / 256;
    float *y = (float *)dst;
    const block_q6_K_n *x = (const block_q6_K_n *)src;

    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const uint8x16_t mask03 = vdupq_n_u8(0x03);
    const int8x16_t  c32    = vdupq_n_s8(32);

    for (uint64_t b = 0; b < nb; b++) {
        const float d = h2f_n(x[b].d);
        const uint8_t *ql = x[b].ql;
        const uint8_t *qh = x[b].qh;
        const int8_t  *sc = x[b].scales;
        float *yy = y + b * 256;

        for (int half = 0; half < 2; half++) {
            for (int g = 0; g < 2; g++) {
                const int l = g * 16;      /* 0 或 16 */

                const uint8x16_t a_lo = vld1q_u8(ql + half * 64 + l);
                const uint8x16_t b_lo = vld1q_u8(ql + half * 64 + l + 32);
                const uint8x16_t hi   = vld1q_u8(qh + half * 32 + l);

                const uint8x16_t a_l4 = vandq_u8(a_lo, mask0f);
                const uint8x16_t a_h4 = vshrq_n_u8(a_lo, 4);
                const uint8x16_t b_l4 = vandq_u8(b_lo, mask0f);
                const uint8x16_t b_h4 = vshrq_n_u8(b_lo, 4);

                const uint8x16_t h0 = vandq_u8(hi, mask03);
                const uint8x16_t h1 = vandq_u8(vshrq_n_u8(hi, 2), mask03);
                const uint8x16_t h2 = vandq_u8(vshrq_n_u8(hi, 4), mask03);
                const uint8x16_t h3 = vandq_u8(vshrq_n_u8(hi, 6), mask03);

                const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(a_l4, vshlq_n_u8(h0, 4))), c32);
                const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(b_l4, vshlq_n_u8(h1, 4))), c32);
                const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(a_h4, vshlq_n_u8(h2, 4))), c32);
                const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(b_h4, vshlq_n_u8(h3, 4))), c32);

                /* scale 下标：is = l/16，每 half 前移 8；g 也是 0/1，
                 * 故 half*8 + g。标量版里 q1/q2/q3/q4 用 is+0/+2/+4/+6。 */
                const int base_i = half * 8 + g;

                const int off = half * 128 + l;
                store_scaled(q1, yy + off +  0, d * (float)sc[base_i + 0]);
                store_scaled(q2, yy + off + 32, d * (float)sc[base_i + 2]);
                store_scaled(q3, yy + off + 64, d * (float)sc[base_i + 4]);
                store_scaled(q4, yy + off + 96, d * (float)sc[base_i + 6]);
            }
        }
    }
}

int q6k_neon_available(void) { return 1; }

#else

void q6k_dequant_row_neon(void *dst, const void *src, uint64_t n) {
    (void)dst; (void)src; (void)n;
}
int q6k_neon_available(void) { return 0; }

#endif
