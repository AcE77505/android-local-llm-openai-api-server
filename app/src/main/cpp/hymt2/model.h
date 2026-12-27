/* model.h — Hy-MT2 1.25-bit 推理引擎
 *
 * 结构完全按 llama.cpp src/models/hunyuan-vl.cpp 的 graph 构建顺序：
 *   每层: x -> rmsnorm -> qkv -> rope -> q_norm/k_norm -> attn -> +residual
 *         -> rmsnorm -> ffn(gate/up -> silu*mul -> down) -> +residual
 *   末:  rmsnorm -> lm_head(复用 tok_embd)
 *
 * 注意顺序陷阱：RoPE 作用在 q/k norm【之前】，与多数模型相反。
 */
#ifndef MODEL_H
#define MODEL_H

#include "gguf.h"
#include "tok.h"
#include <stdint.h>

typedef struct {
    /* 超参 */
    int n_layer, n_embd, n_ff, n_head, n_head_kv, head_dim, n_vocab;
    int n_ctx;              /* 实际使用的上下文长度（不是元数据里的 262144！） */
    float eps, rope_base;

    /* 权重指针（指向 mmap，不复制） */
    const void *tok_embd;   uint32_t tok_embd_t;
    const float *output_norm;

    const void  **attn_norm;   /* [n_layer] fp32 */
    const void  **wq, **wk, **wv, **wo;
    uint32_t    *wq_t, *wk_t, *wv_t, *wo_t;
    const float **q_norm, **k_norm;
    const float **ffn_norm;
    const void  **ffn_gate, **ffn_up, **ffn_down;
    uint32_t    *fg_t, *fu_t, *fd_t;

    gguf_file *g;
    /* 运行时状态 */
    float *kv_k, *kv_v;     /* [n_layer][n_ctx][n_head_kv * head_dim] */
    int    n_past;
} model;

int  model_load(model *m, gguf_file *g, int n_ctx);
void model_free(model *m);

/* 前向：输入 token id 数组，返回 logits（长度 n_vocab），指向内部缓冲 */
float *model_forward(model *m, const int *ids, int n_tokens, int pos_start);

/* 贪心采样：返回 logits 中最大的 token id（排除 banned 列表里的） */
int  sample_greedy(const float *logits, int n_vocab);

#endif
