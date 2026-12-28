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
 * n_tok==1 的稳态生成走这条（STQ1_0 有 NEON 整数点积快路径）。
 */
void matvec(const void *w, uint32_t type, const float *x, float *y,
            uint64_t n_in, uint64_t n_out);

/* 批量版：x 是 [n_tok][n_in]，y 是 [n_tok][n_out]（均连续）。
 *
 * 为什么需要它：单 token 时每算一行都要把该行的量化块解码一次，
 * 而且整份权重（本模型 461MB）每个 token 都要从头读一遍；
 * prefill N 个 token 就是 N 遍。批量后一行只解码/读取一次，
 * 结果供 n_tok 个 token 共用，权重侧开销摊薄 n_tok 倍。
 */
void matmul_batch(const void *w, uint32_t type, const float *x, float *y,
                  uint64_t n_in, uint64_t n_out, int n_tok);

#endif

/* 线程数控制 */
int  matvec_nthreads(void);
void matvec_set_nthreads(int n);

/* 按“此刻进程被允许使用的核数”重新封顶线程数（Android 会在前后台
 * 之间切换 cpuset，可用核数会变）。每次前向之前调用。 */
int  matvec_refresh_threads(void);

/* 配置要求的线程数（0 表示未指定） */
int  matvec_requested_threads(void);
