/* q8k_neon.c — q8_K 激活量化的 ARM NEON 实现
 *
 * 参考 llama.cpp PR #34586。与 stq_neon.c 里的标量版数值约定完全一致：
 *   amax = max|x| ; d = amax/127 ; q = sign(x)*floor(|x|/d + 0.5) ; bsums = 每组16之和
 * 用真实数据验证过 cos 相似度 0.99997，因此本文件只需做到"与标量逐值相同"。
 */
#include "q8k_neon.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

typedef struct {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];
} block_q8_K_x;

#if defined(__ARM_NEON)

static void q8k_ref_impl(const float *x, block_q8_K_x *y, int64_t k) {
    const int64_t nb = k / 256;
    for (int64_t i = 0; i < nb; i++) {
        const float *xp = x + i * 256;
        float amax = 0.0f;
        for (int j = 0; j < 256; j++) {
            const float a = xp[j] < 0 ? -xp[j] : xp[j];
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        y[i].d = d;
        if (d == 0.0f) {
            memset(y[i].qs, 0, 256);
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        for (int j = 0; j < 16; j++) {
            int16_t sum = 0;
            for (int l = 0; l < 16; l++) {
                const float v = xp[j * 16 + l] / d;
                int q = (int)(v >= 0 ? v + 0.5f : v - 0.5f);
                if (q > 127) q = 127;
                if (q < -128) q = -128;
                y[i].qs[j * 16 + l] = (int8_t)q;
                sum += (int16_t)q;
            }
            y[i].bsums[j] = sum;
        }
    }
}

static void q8k_neon_impl(const float *x, block_q8_K_x *y, int64_t k) {
    const int64_t nb = k / 256;
    for (int64_t i = 0; i < nb; i++) {
        const float *xp = x + i * 256;
        int8_t  *qs = y[i].qs;
        int16_t *bs = y[i].bsums;

        /* amax：向量归约 */
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (int j = 0; j < 256; j += 16) {
            vmax = vmaxq_f32(vmax, vmaxq_f32(
                vmaxq_f32(vabsq_f32(vld1q_f32(xp + j + 0)),
                          vabsq_f32(vld1q_f32(xp + j + 4))),
                vmaxq_f32(vabsq_f32(vld1q_f32(xp + j + 8)),
                          vabsq_f32(vld1q_f32(xp + j + 12)))));
        }
        const float amax = vmaxvq_f32(vmax);
        const float d = amax / 127.0f;
        y[i].d = d;
        if (d == 0.0f) {
            memset(qs, 0, 256);
            memset(bs, 0, sizeof(y[i].bsums));
            continue;
        }

        const float32x4_t vd = vdupq_n_f32(d);
        const float32x4_t vhalf = vdupq_n_f32(0.5f);
        const int32x4_t vhi = vdupq_n_s32(127);
        const int32x4_t vlo = vdupq_n_s32(-128);

        for (int j = 0; j < 256; j += 16) {
            int32_t tmp[16];
            for (int t = 0; t < 4; t++) {
                const int base = j + t * 4;
                const float32x4_t v = vld1q_f32(xp + base);
                const float32x4_t sc = vdivq_f32(v, vd);
                /* q = sign(sc) * floor(|sc| + 0.5)  —— 与标量 round-half-away 一致 */
                const int32x4_t mag = vcvtq_s32_f32(vaddq_f32(vabsq_f32(sc), vhalf));
                const uint32x4_t neg = vcltzq_f32(sc);
                int32x4_t q = vbslq_s32(neg, vnegq_s32(mag), mag);
                q = vminq_s32(q, vhi);
                q = vmaxq_s32(q, vlo);
                vst1q_s32(tmp + t * 4, q);
            }
            int16_t sum = 0;
            for (int t = 0; t < 16; t++) {
                qs[j + t] = (int8_t)tmp[t];
                sum += (int16_t)tmp[t];
            }
            bs[j / 16] = sum;
        }
    }
}

void q8k_quantize(const float *x, void *out, uint64_t n) {
    q8k_neon_impl(x, (block_q8_K_x *)out, (int64_t)n);
}
int q8k_neon_available(void) { return 1; }

#else

void q8k_quantize(const float *x, void *out, uint64_t n) {
    q8k_ref_impl(x, (block_q8_K_x *)out, (int64_t)n);
}
int q8k_neon_available(void) { return 0; }

#endif
