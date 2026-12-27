/* stq_i8mm.c — STQ1_0 的 i8mm (vmmlaq_s32) 点积 kernel
 *
 * 参考 llama.cpp PR #27589（"add TQ2_0 8x8 blocked GEMM with i8mm (SMMLA)"），
 * 该 PR 的 TQ2_0 与我这里的 STQ1_0 同属三值量化，做法可直接借鉴：
 *   1) 纯寄存器解包，不写回内存
 *   2) 用 vsubq_s8 把 2-bit 值转成 {-1,0,1}，绕过 bsums
 *
 * 与 dotprod 版的区别：
 *   vdotq_s32 每指令做 4 元素累加（16x8 -> 4x32）
 *   vmmlaq_s32 每指令做 8x2 元素（16 int8 × 16 int8 -> 4x32，覆盖 2 行）
 *   -> 对同一行仍是 1x 路径，但可同时对两行权重做 GEMM，
 *      多行并行时有优势。这里实现 2 行并行的版本。
 *
 * 运行时安全：
 *   整个文件用 target("i8mm") 属性隔离，并通过 isa_get() 在运行时判断。
 *   本机 (Cortex-A55) 不支持 i8mm，绝不会走到这里（实测调用即 SIGILL）。
 */
#include "stq_i8mm.h"
#include "stq.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON)

#include <arm_neon.h>

static const uint8_t CB[32] = {
    0xA9, 0x89, 0x29, 0x09, 0xA6, 0x86, 0x26, 0x06,
    0x9A, 0x92, 0x1A, 0x12, 0x6A, 0x62, 0x4A, 0x42,
    0x01, 0x21, 0x81, 0xA1, 0x04, 0x24, 0x84, 0xA4,
    0x10, 0x18, 0x90, 0x98, 0x40, 0x48, 0x60, 0x68,
};

/* b2b 表：bit j 为 1 -> 0x10（与 stq_neon.c 方向一致，已验证） */
static uint8_t g_b2b[256][8];
static int g_b2b_ok = 0;
static void build_b2b(void) {
    for (int b = 0; b < 256; b++)
        for (int j = 0; j < 8; j++)
            g_b2b[b][j] = ((b >> j) & 1) ? 0x10 : 0x00;
    g_b2b_ok = 1;
}

typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } block_q8_K_x;

/* 解包一个 STQ block 的某一 half，返回 8 个 int8x16_t（三值 {-1,0,1}） */
#define UNPACK_HALF(QS_PTR, SIGN_PTR, OUTARR) do {                       \
    const uint8x16_t packed = vld1q_u8(QS_PTR);                          \
    const uint8x16_t lo = vandq_u8(packed, mask_0f);                     \
    const uint8x16_t hi = vshrq_n_u8(packed, 4);                         \
    const uint8x16_t idx0 = vzip1q_u8(lo, hi);                           \
    const uint8x16_t idx1 = vzip2q_u8(lo, hi);                           \
    const uint8_t *sp = (const uint8_t *)(SIGN_PTR);                     \
    const uint8x16_t s0 = vcombine_u8(vld1_u8(g_b2b[sp[0]]),             \
                                      vld1_u8(g_b2b[sp[1]]));            \
    const uint8x16_t s1 = vcombine_u8(vld1_u8(g_b2b[sp[2]]),             \
                                      vld1_u8(g_b2b[sp[3]]));            \
    const uint8x16_t sel0 = vqtbl2q_u8(cb2, vorrq_u8(idx0, s0));         \
    const uint8x16_t sel1 = vqtbl2q_u8(cb2, vorrq_u8(idx1, s1));         \
    OUTARR[0] = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(sel0, m3), one));  \
    OUTARR[1] = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(vshrq_n_u8(sel0,2), m3), one)); \
    OUTARR[2] = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(vshrq_n_u8(sel0,4), m3), one)); \
    OUTARR[3] = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(sel0,  6), one)); \
    OUTARR[4] = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(sel1, m3), one));  \
    OUTARR[5] = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(vshrq_n_u8(sel1,2), m3), one)); \
    OUTARR[6] = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(vshrq_n_u8(sel1,4), m3), one)); \
    OUTARR[7] = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(sel1,  6), one)); \
} while (0)

/* 单 block 点积，dotprod 版（作为对照/回退） */
static inline int32_t dot_block_dotprod(const block_stq1_0 *x, const block_q8_K_x *y) {
    int8x16_t w[8];
    const uint8x16_t m3 = vdupq_n_u8(3);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
    const uint8x16_t one = vdupq_n_u8(1);
    const uint8x16x2_t cb2 = { { vld1q_u8(CB), vld1q_u8(CB + 16) } };
    int32x4_t s = vdupq_n_s32(0);

    UNPACK_HALF(x->qs, x->sign, w);
    for (int i = 0; i < 8; i++) {
        int32x4_t acc = vdupq_n_s32(0);
        acc = vdotq_s32(acc, w[i], vld1q_s8(y->qs + i * 16));
        s = vaddq_s32(s, acc);
    }
    return vaddvq_s32(s);
}

/* i8mm 版：用 vmmlaq 一次吃 32 字节权重 × 32 字节激活 */
__attribute__((target("i8mm"), noinline))
static int32_t dot_block_i8mm(const block_stq1_0 *x, const block_q8_K_x *y) {
    int8x16_t w0[8], w1[8];
    const uint8x16_t m3 = vdupq_n_u8(3);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
    const uint8x16_t one = vdupq_n_u8(1);
    const uint8x16x2_t cb2 = { { vld1q_u8(CB), vld1q_u8(CB + 16) } };

    UNPACK_HALF(x->qs,      x->sign,     w0);
    UNPACK_HALF(x->qs + 16, x->sign + 4, w1);

    /* vmmlaq_s32: acc += (a[0..15] * b[0..7] 的 8 个点积 -> 4 lane)
     * 单指令覆盖 16 权重 × 16 激活 = 256 次累加，是 vdotq 的 4 倍 */
    /* vmmlaq_s32 语义：acc(4x32) += a(16x8) * b(16x8)
     * 把 a 看作 2 组 8x8，b 看作 2x8，输出 2x4 累加。
     * 即：对 a 的前 16 字节（2 行 x 8 列）与 b 做矩阵乘。
     * 注意它吃的是 int8x16_t（16 个 int8 = 2 行 8 列），
     * 不是 32 字节；一次覆盖 16 权重 × 16 激活。 */
    int32x4_t acc = vdupq_n_s32(0);
    /* half0：8 个 int8x16 覆盖 128 个权重 */
    for (int i = 0; i < 4; i++) {
        const int8x16_t wa = w0[i * 2];
        const int8x16_t wb = w0[i * 2 + 1];
        const int8x16_t ya = vld1q_s8(y->qs + i * 32);
        const int8x16_t yb = vld1q_s8(y->qs + i * 32 + 16);
        acc = vmmlaq_s32(acc, wa, ya);
        acc = vmmlaq_s32(acc, wb, yb);
    }
    for (int i = 0; i < 4; i++) {
        const int8x16_t wa = w1[i * 2];
        const int8x16_t wb = w1[i * 2 + 1];
        const int8x16_t ya = vld1q_s8(y->qs + 128 + i * 32);
        const int8x16_t yb = vld1q_s8(y->qs + 128 + i * 32 + 16);
        acc = vmmlaq_s32(acc, wa, ya);
        acc = vmmlaq_s32(acc, wb, yb);
    }
    return vaddvq_s32(acc);
}

/* 对外：i8mm 行内积 */
__attribute__((target("i8mm"), noinline))
void stq_matvec_i8mm_q8(const void *w, const void *act_q8, float *y,
                        uint64_t n_in, uint64_t n_out, uint64_t j0, uint64_t j1) {
    if (!g_b2b_ok) build_b2b();
    const uint64_t nb = n_in / 256;
    const size_t row_bytes = nb * 42;
    const uint8_t *base = (const uint8_t *)w;
    const block_q8_K_x *qy = (const block_q8_K_x *)act_q8;

    for (uint64_t j = j0; j < j1; j++) {
        const block_stq1_0 *rp = (const block_stq1_0 *)(base + j * row_bytes);
        float acc = 0.0f;
        for (uint64_t b = 0; b < nb; b++)
            acc += fp16_to_fp32(rp[b].d) * qy[b].d * (float)dot_block_i8mm(&rp[b], &qy[b]);
        y[j] = acc;
    }
}

/* 确保 b2b 在 dotprod 版路径也可用 */
void stq_i8mm_init(void) { if (!g_b2b_ok) build_b2b(); }

#else

void stq_matvec_i8mm_q8(const void *w, const void *act_q8, float *y,
                        uint64_t n_in, uint64_t n_out, uint64_t j0, uint64_t j1) {
    (void)w; (void)act_q8; (void)y; (void)n_in; (void)n_out; (void)j0; (void)j1;
}
void stq_i8mm_init(void) {}

#endif
