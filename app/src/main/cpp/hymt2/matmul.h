/* matmul.h — 即时反量化的矩阵乘
 *
 * 权重格式：GGUF 里的 row = ne[0] 个元素一行，共 ne[1] 行
 *   y[j] = sum_i x[i] * W[j][i]
 * 每个 W[j][i] 块在计算时现场解码，不整块展开。
 */
#ifndef MATMUL_H
#define MATMUL_H

#include "gguf.h"

/* 通用反量化到 fp32 行缓冲（按需，不是全量） */
void dequant_row(const void *src, uint32_t type, float *out, uint64_t n_per_row);

/* y[n_out] = W[n_out][n_in] * x[n_in]
 * W 的 ne[0]=n_in, ne[1]=n_out
 */
void matvec(const void *w, uint32_t type, const float *x, float *y,
            uint64_t n_in, uint64_t n_out);

#endif

/* 线程数控制 */
int  matvec_nthreads(void);
void matvec_set_nthreads(int n);
