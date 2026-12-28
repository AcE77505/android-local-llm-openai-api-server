/* q6k_neon.h — Q6_K 的 NEON 反量化
 *
 * Q6_K 在本模型里只有 token_embd（兼作 lm_head），但那一个张量就有
 * 193.6 MB，且 lm_head 每次生成都要把它完整过一遍（12 万行 × 2048），
 * 标量反量化时单次约 200 ms，是生成阶段的头号开销。
 */
#ifndef Q6K_NEON_H
#define Q6K_NEON_H

#include <stdint.h>

/* 把 n 个 Q6_K 权重反量化成 fp32（n 必须是 256 的倍数）。
 * 结果与标量版逐位相同。 */
void q6k_dequant_row_neon(void *dst, const void *src, uint64_t n);

/* NEON 版是否可用（编译期决定） */
int q6k_neon_available(void);

#endif
