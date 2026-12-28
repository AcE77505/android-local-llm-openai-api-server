/* ops.h — 基础算子
 *
 * 设计原则：不把 1.8B 权重整体反量化成 fp32（那要 7.2GB），
 * 而是按需"即时反量化"：做矩阵乘时逐块解码，算完即弃。
 * 这样常驻内存只有 mmap 的文件页 + 激活值。
 */
#ifndef OPS_H
#define OPS_H

#include <stdint.h>
#include <stddef.h>

/* RMSNorm: y = x / rms(x) * w    （fp32，eps 来自 GGUF） */
void rms_norm(float *y, const float *x, const float *w, int n, float eps);

/* SiLU: x * sigmoid(x) */
void silu_inplace(float *x, int n);

/* softmax（原地） */
void softmax_inplace(float *x, int n);

/* 就地缩放 */
void scale_inplace(float *x, int n, float s);

/* 逐元素乘 */
void mul_inplace(float *dst, const float *src, int n);

/* 逐元素加 */
void add_inplace(float *dst, const float *src, int n);

/* 预先算好某个位置的 RoPE 的 cos/sin 表（缓存最近一次的位置与原值）。
 * 旧实现每个 head、每一层都重新 pow + cos + sin，一层里同样 pos 的
 * 三角函数被算了 (n_head + n_head_kv) 次、共 n_layer 层。
 * 非原地版本：结果写入调用者提供的 c/s 数组，长度 half。 */
void rope_prepare(int pos, int half, float freq_base, float *c, float *s);

/* 用预计算表做 RoPE（NEOX 风格）。
 *   x:      [n_head * head_dim] 单个位置的向量
 *   n_head: head 数
 *   head_dim: 每 head 维度（必须偶数）
 *   c/s:    rope_prepare 准备好的表，长度 head_dim/2
 *
 * NEOX 布局：把 head_dim 平分成前后两半，
 *   x[i] 与 x[i + head_dim/2] 配对旋转（而不是交错配对）
 */
void rope_apply(float *x, int n_head, int head_dim, const float *c, const float *s);

/* RoPE（NEOX 风格，与 llama.cpp 的 GGML_ROPE_TYPE_NEOX 一致）
 * 自带 cos/sin 计算，等价于 rope_prepare + rope_apply，
 * 保留给需要单点计算的调用方。 */
void rope_neox(float *x, int n_head, int head_dim, int pos, float freq_base);

/* fp16 -> fp32（供 ops 内部用） */
float h2f(uint16_t h);

#endif
