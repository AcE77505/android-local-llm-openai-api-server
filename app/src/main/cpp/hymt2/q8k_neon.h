#ifndef Q8K_NEON_H
#define Q8K_NEON_H
#include <stdint.h>
#include <stddef.h>
/* 量化 n 个 fp32 到 q8_K 块（n 必须是 256 的倍数）。
 * out 布局与 stq_act_q8_size 一致。 */
void q8k_quantize(const float *x, void *out, uint64_t n);
int  q8k_neon_available(void);
#endif
