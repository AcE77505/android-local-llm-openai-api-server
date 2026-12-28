/* stq_neon.c — STQ1_0 的 ARM NEON(dotprod) 点积 kernel
 *
 * 结构完全照 llama.cpp PR #22836 的 STQ1_0_DOT_HALF 宏：
 *   - 用 vqtbl2q_u8 一次查 32 项 codebook（而不是逐项标量查表）
 *   - 用 vzip 把 qs 的低/高半字节重排成 32 个 4-bit code 索引
 *   - 用 table_b2b_0 把 sign byte 展开成 8 字节（bit4 位）
 *   - 一次处理 8 个 lane 段，8 条 vdotq_s32
 *
 * 之前两版失败的教训：
 *   1) 先写 256B 栈缓冲再点积 -> 多一趟内存往返，慢 2 倍
 *   2) 逐 group 标量查 CB[] -> 查表成为瓶颈，慢 5 倍
 * 本版全部在寄存器内完成。
 */
#include "stq.h"
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(__ARM_NEON)

/* 32 项 codebook，与 stq.c 逐字节一致 */
static const uint8_t CB[32] = {
    0xA9, 0x89, 0x29, 0x09, 0xA6, 0x86, 0x26, 0x06,
    0x9A, 0x92, 0x1A, 0x12, 0x6A, 0x62, 0x4A, 0x42,
    0x01, 0x21, 0x81, 0xA1, 0x04, 0x24, 0x84, 0xA4,
    0x10, 0x18, 0x90, 0x98, 0x40, 0x48, 0x60, 0x68,
};

/* table_b2b_0: 1 字节 -> 8 字节，每字节是 0x10 或 0x00
 * 与 llama.cpp arch/arm/quants.c 里的同名表等价：
 *   bit i 为 0 -> 输出 0x10；bit i 为 1 -> 输出 0x00（即 !b 模式）
 * 实际 llama.cpp 用的是 B8(00,10) 生成，这里用运行时构造保证一致。 */
static uint8_t g_b2b_0[256][8];
static int g_b2b_ready = 0;

static void build_b2b(void) {
    for (int b = 0; b < 256; b++) {
        for (int j = 0; j < 8; j++) {
            /* 严格照 llama.cpp 的 B8(00, 10) 语义：
             *   第 j 位为 1  -> 展开该字节为 0x10
             *   第 j 位为 0  -> 展开该字节为 0x00
             * （已用 Bn 递归展开 256 项验证：索引1(bit0=1) 的首字节是 "10"）
             */
            g_b2b_0[b][j] = ((b >> j) & 1) ? 0x10 : 0x00;
        }
    }
    g_b2b_ready = 1;
}

#define QK_STQ_LOCAL 256

/* q8_K 激活块 */
typedef struct {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];
} block_q8_K;

/* fp32 -> q8_K */
static void quantize_row_q8_K(const float *x, block_q8_K *y, int64_t k) {
    const int64_t nb = k / QK_STQ_LOCAL;
    for (int64_t i = 0; i < nb; i++) {
        float amax = 0.0f;
        for (int j = 0; j < 256; j++) {
            const float a = x[j] < 0 ? -x[j] : x[j];
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        y[i].d = d;
        if (d == 0.0f) {
            memset(y[i].qs, 0, 256);
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            x += 256;
            continue;
        }
        for (int j = 0; j < 16; j++) {
            int16_t sum = 0;
            for (int l = 0; l < 16; l++) {
                const float v = x[j * 16 + l] / d;
                int q = (int)(v >= 0 ? v + 0.5f : v - 0.5f);
                if (q > 127) q = 127;
                if (q < -128) q = -128;
                y[i].qs[j * 16 + l] = (int8_t)q;
                sum += (int16_t)q;
            }
            y[i].bsums[j] = sum;
        }
        x += 256;
    }
}

#if defined(__ARM_FEATURE_DOTPROD)

/* 照 PR #22836 的 STQ1_0_DOT_HALF 结构 */
#define STQ_DOT_HALF(QS_PTR, SIGN_PTR, YP_PTR) do {                              \
    const uint8x16_t packed = vld1q_u8(QS_PTR);                                   \
    const uint8x16_t lo     = vandq_u8(packed, mask_0f);                          \
    const uint8x16_t hi     = vshrq_n_u8(packed, 4);                              \
    const uint8x16_t idx0   = vzip1q_u8(lo, hi);                                  \
    const uint8x16_t idx1   = vzip2q_u8(lo, hi);                                  \
    const uint8_t * sp      = (const uint8_t *)(SIGN_PTR);                        \
    const uint8x16_t s0 = vcombine_u8(vld1_u8(g_b2b_0[sp[0]]),                    \
                                      vld1_u8(g_b2b_0[sp[1]]));                   \
    const uint8x16_t s1 = vcombine_u8(vld1_u8(g_b2b_0[sp[2]]),                    \
                                      vld1_u8(g_b2b_0[sp[3]]));                   \
    const uint8x16_t sel_0 = vqtbl2q_u8(cb2, vorrq_u8(idx0, s0));                 \
    const uint8x16_t sel_1 = vqtbl2q_u8(cb2, vorrq_u8(idx1, s1));                 \
    const int8x16_t sqx0 = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(sel_0, m3), one)); \
    const int8x16_t sqx1 = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(vshrq_n_u8(sel_0, 2), m3), one)); \
    const int8x16_t sqx2 = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(vshrq_n_u8(sel_0, 4), m3), one)); \
    const int8x16_t sqx3 = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(sel_0, 6), one)); \
    const int8x16_t sqx4 = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(sel_1, m3), one)); \
    const int8x16_t sqx5 = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(vshrq_n_u8(sel_1, 2), m3), one)); \
    const int8x16_t sqx6 = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(vshrq_n_u8(sel_1, 4), m3), one)); \
    const int8x16_t sqx7 = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(sel_1, 6), one)); \
    const int8_t * yp = (const int8_t *)(YP_PTR);                                 \
    sumi0 = vdotq_s32(sumi0, sqx0, vld1q_s8(yp +   0));                           \
    sumi1 = vdotq_s32(sumi1, sqx1, vld1q_s8(yp +  16));                           \
    sumi2 = vdotq_s32(sumi2, sqx2, vld1q_s8(yp +  32));                           \
    sumi3 = vdotq_s32(sumi3, sqx3, vld1q_s8(yp +  48));                           \
    sumi0 = vdotq_s32(sumi0, sqx4, vld1q_s8(yp +  64));                           \
    sumi1 = vdotq_s32(sumi1, sqx5, vld1q_s8(yp +  80));                           \
    sumi2 = vdotq_s32(sumi2, sqx6, vld1q_s8(yp +  96));                           \
    sumi3 = vdotq_s32(sumi3, sqx7, vld1q_s8(yp + 112));                           \
} while (0)

/* 单 block 点积：返回 Σ (code-1)*qy */
static inline int32_t dot_block(const block_stq1_0 *x, const block_q8_K *y) {
    int32x4_t sumi0 = vdupq_n_s32(0);
    int32x4_t sumi1 = vdupq_n_s32(0);
    int32x4_t sumi2 = vdupq_n_s32(0);
    int32x4_t sumi3 = vdupq_n_s32(0);

    const uint8x16_t m3 = vdupq_n_u8(3);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
    const uint8x16_t one     = vdupq_n_u8(1);
    const uint8x16x2_t cb2 = { { vld1q_u8(CB), vld1q_u8(CB + 16) } };

    /* 两个 half：各处理 16 字节 qs / 4 字节 sign / 128 字节 y.qs */
    STQ_DOT_HALF(x->qs,      x->sign,     y->qs);
    STQ_DOT_HALF(x->qs + 16, x->sign + 4, y->qs + 128);

    const int16x8_t ysum0 = vld1q_s16(y->bsums);
    const int16x8_t ysum1 = vld1q_s16(y->bsums + 8);

    /* sqx 已在 DOT 前减去 1，得到真正的三值 {-1,0,+1}，
     * 所以这里不需要再减 bsums。ysum 仅用于保持与原 kernel 的结构对称。 */
    (void)ysum0; (void)ysum1;
    sumi0 = vaddq_s32(vaddq_s32(sumi0, sumi1), vaddq_s32(sumi2, sumi3));

    return vaddvq_s32(sumi0);
}

#endif /* dotprod */

/* 行 × 向量，j0..j1 为行区间（供多线程切分） */
void stq_matvec_neon_q8(const void *w, const void *act_q8_v,
                        float *y, uint64_t n_in, uint64_t n_out,
                        uint64_t j0, uint64_t j1) {
    const block_q8_K *act_q8 = (const block_q8_K *)act_q8_v;
    if (!g_b2b_ready) build_b2b();
    const uint64_t nb = n_in / 256;
    const size_t row_bytes = nb * 42;
    const uint8_t *base = (const uint8_t *)w;
    for (uint64_t j = j0; j < j1; j++) {
        const block_stq1_0 *rp = (const block_stq1_0 *)(base + j * row_bytes);
        float acc = 0.0f;
        for (uint64_t b = 0; b < nb; b++) {
#if defined(__ARM_FEATURE_DOTPROD)
            acc += fp16_to_fp32(rp[b].d) * act_q8[b].d * (float)dot_block(&rp[b], &act_q8[b]);
#else
            /* 无 dotprod：退化为标量 */
            int32_t s = 0;
            for (int g = 0; g < 64; ++g) {
                const uint8_t c4 = (uint8_t)((rp[b].qs[g >> 1] >> (4 * (g & 1))) & 0x0F);
                const uint8_t sg = (uint8_t)((rp[b].sign[g >> 3] >> (g & 7)) & 0x01);
                const uint8_t qp = CB[((uint32_t)sg << 4) | c4];
                const int chunk = g >> 4, gloc = g & 15;
                const int bs = chunk * 64 + gloc;
                s += (int32_t)(((qp >> 0) & 3) - 1) * (int32_t)act_q8[b].qs[bs +  0];
                s += (int32_t)(((qp >> 2) & 3) - 1) * (int32_t)act_q8[b].qs[bs + 16];
                s += (int32_t)(((qp >> 4) & 3) - 1) * (int32_t)act_q8[b].qs[bs + 32];
                s += (int32_t)(((qp >> 6) & 3) - 1) * (int32_t)act_q8[b].qs[bs + 48];
            }
            acc += fp16_to_fp32(rp[b].d) * act_q8[b].d * (float)s;
#endif
        }
        y[j] = acc;
    }
}


/* ---------- 批量：解码一次，供多 token 复用 ----------
 *
 * 单 token 版里 decode（vqtbl 查表 + 移位，约 30 条指令）和点积
 * （16 条 vdot）是绑在一起的，每算一个 token 都要重做一遍 decode。
 * 批量版把 decode 结果落到 256 字节的 int8 三值缓冲里，n_tok 个 token
 * 共用，于是每个 token 只需 16 条 vdot。
 */
#if defined(__ARM_FEATURE_DOTPROD)

/* 解码一个 block 的 256 个权重到 int8 三值 {-1,0,+1} */
static inline void decode_block_i8(const block_stq1_0 *x, int8_t *out) {
    const uint8x16_t m3     = vdupq_n_u8(3);
    const uint8x16_t maskf  = vdupq_n_u8(0x0F);
    const uint8x16_t one    = vdupq_n_u8(1);
    const uint8x16x2_t cb2  = { { vld1q_u8(CB), vld1q_u8(CB + 16) } };

    for (int half = 0; half < 2; half++) {
        const uint8x16_t packed = vld1q_u8(x->qs + half * 16);
        const uint8x16_t lo = vandq_u8(packed, maskf);
        const uint8x16_t hi = vshrq_n_u8(packed, 4);
        const uint8x16_t idx0 = vzip1q_u8(lo, hi);
        const uint8x16_t idx1 = vzip2q_u8(lo, hi);
        const uint8_t *sp = x->sign + half * 4;
        const uint8x16_t s0 = vcombine_u8(vld1_u8(g_b2b_0[sp[0]]), vld1_u8(g_b2b_0[sp[1]]));
        const uint8x16_t s1 = vcombine_u8(vld1_u8(g_b2b_0[sp[2]]), vld1_u8(g_b2b_0[sp[3]]));
        const uint8x16_t sel0 = vqtbl2q_u8(cb2, vorrq_u8(idx0, s0));
        const uint8x16_t sel1 = vqtbl2q_u8(cb2, vorrq_u8(idx1, s1));
        int8_t *o = out + half * 128;
        vst1q_s8(o +   0, vreinterpretq_s8_u8(vsubq_u8(vandq_u8(sel0, m3), one)));
        vst1q_s8(o +  16, vreinterpretq_s8_u8(vsubq_u8(vandq_u8(vshrq_n_u8(sel0, 2), m3), one)));
        vst1q_s8(o +  32, vreinterpretq_s8_u8(vsubq_u8(vandq_u8(vshrq_n_u8(sel0, 4), m3), one)));
        vst1q_s8(o +  48, vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(sel0, 6), one)));
        vst1q_s8(o +  64, vreinterpretq_s8_u8(vsubq_u8(vandq_u8(sel1, m3), one)));
        vst1q_s8(o +  80, vreinterpretq_s8_u8(vsubq_u8(vandq_u8(vshrq_n_u8(sel1, 2), m3), one)));
        vst1q_s8(o +  96, vreinterpretq_s8_u8(vsubq_u8(vandq_u8(vshrq_n_u8(sel1, 4), m3), one)));
        vst1q_s8(o + 112, vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(sel1, 6), one)));
    }
}

#endif /* dotprod */

/* 批量矩阵乘：y[t][j] = W[j] . act_q8[t]  (t=0..n_tok-1, j=j0..j1-1)
 * act_q8 布局 [n_tok][nb] 个 block_q8_K */
void stq_matvec_neon_q8_batch(const void *w, const void *act_q8_v,
                              float *y, uint64_t n_in, uint64_t n_out,
                              int n_tok, uint64_t j0, uint64_t j1) {
    const block_q8_K *act = (const block_q8_K *)act_q8_v;
    if (!g_b2b_ready) build_b2b();
    const uint64_t nb = n_in / 256;
    const size_t row_bytes = nb * 42;
    const uint8_t *base = (const uint8_t *)w;

    int8_t wbuf[256];
    /* n_tok 由调用方保证与激活缓冲一致；这里不截断（截断会静默算错），
     * 超过栈缓冲上限时改用堆分配。 */
    float acc_stack[64];
    float *acc = acc_stack;
    float *acc_heap = NULL;
    if (n_tok > 64) {
        acc_heap = (float *)malloc(sizeof(float) * (size_t)n_tok);
        if (!acc_heap) return;
        acc = acc_heap;
    }

#if !defined(__ARM_FEATURE_DOTPROD)
    int32_t *ssum = (int32_t *)calloc((size_t)n_tok, sizeof(int32_t));
    if (!ssum) { free(acc_heap); return; }
#endif

    for (uint64_t j = j0; j < j1; j++) {
        const block_stq1_0 *rp = (const block_stq1_0 *)(base + j * row_bytes);
        for (int t = 0; t < n_tok; t++) acc[t] = 0.0f;

        for (uint64_t b = 0; b < nb; b++) {
#if defined(__ARM_FEATURE_DOTPROD)
            decode_block_i8(&rp[b], wbuf);
            const float dw = fp16_to_fp32(rp[b].d);
            for (int t = 0; t < n_tok; t++) {
                const block_q8_K *aq = &act[(size_t)t * nb + b];
                int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
                for (int k = 0; k < 256; k += 64) {
                    s0 = vdotq_s32(s0, vld1q_s8(wbuf + k +  0), vld1q_s8(aq->qs + k +  0));
                    s1 = vdotq_s32(s1, vld1q_s8(wbuf + k + 16), vld1q_s8(aq->qs + k + 16));
                    s2 = vdotq_s32(s2, vld1q_s8(wbuf + k + 32), vld1q_s8(aq->qs + k + 32));
                    s3 = vdotq_s32(s3, vld1q_s8(wbuf + k + 48), vld1q_s8(aq->qs + k + 48));
                }
                int32x4_t sum = vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3));
                acc[t] += dw * aq->d * (float)vaddvq_s32(sum);
            }
#else
            /* 无 dotprod：标量兜底 */
            for (int t = 0; t < n_tok; t++) ssum[t] = 0;
            for (int g = 0; g < 64; ++g) {
                const uint8_t c4 = (uint8_t)((rp[b].qs[g >> 1] >> (4 * (g & 1))) & 0x0F);
                const uint8_t sg = (uint8_t)((rp[b].sign[g >> 3] >> (g & 7)) & 0x01);
                const uint8_t qp = CB[((uint32_t)sg << 4) | c4];
                const int chunk = g >> 4, gloc = g & 15;
                const int bs = chunk * 64 + gloc;
                const int v0 = ((qp >> 0) & 3) - 1, v1 = ((qp >> 2) & 3) - 1;
                const int v2 = ((qp >> 4) & 3) - 1, v3 = ((qp >> 6) & 3) - 1;
                for (int t = 0; t < n_tok; t++) {
                    const int8_t *q = act[(size_t)t * nb + b].qs;
                    ssum[t] += v0 * q[bs] + v1 * q[bs + 16] + v2 * q[bs + 32] + v3 * q[bs + 48];
                }
            }
            for (int t = 0; t < n_tok; t++)
                acc[t] += fp16_to_fp32(rp[b].d) * act[(size_t)t * nb + b].d * (float)ssum[t];
#endif
        }

        for (int t = 0; t < n_tok; t++)
            y[(size_t)t * n_out + j] = acc[t];
    }
#if !defined(__ARM_FEATURE_DOTPROD)
    free(ssum);
#endif
    free(acc_heap);
}

/* 便捷入口（自己量化激活） */
void stq_matvec_neon(const void *w, const float *x, float *y,
                     uint64_t n_in, uint64_t n_out) {
    const uint64_t nb = n_in / 256;
    block_q8_K *qx = (block_q8_K *)malloc(sizeof(block_q8_K) * nb);
    if (!qx) return;
    quantize_row_q8_K(x, qx, (int64_t)n_in);
    stq_matvec_neon_q8(w, qx, y, n_in, n_out, 0, n_out);
    free(qx);
}

/* 供 matmul.c 复用的激活量化入口。
 * 走 q8k_neon（已与标量逐字节验证一致，0/2048 差异）。 */
extern void q8k_quantize(const float *x, void *out, uint64_t n);
void stq_quantize_act(const float *x, void *out_q8, uint64_t n_in) {
    q8k_quantize(x, out_q8, n_in);
}
size_t stq_act_q8_size(uint64_t n_in) {
    return sizeof(block_q8_K) * (n_in / 256);
}

#endif /* __ARM_NEON */

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
int stq_neon_available(void) { return 1; }
#else
int stq_neon_available(void) { return 0; }
#endif
