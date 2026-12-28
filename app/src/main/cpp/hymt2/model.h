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

/* 批量前向一次最多处理多少个 token（限制工作区内存）。
 * 64 token 时各激活缓冲合计约 5 MB，对手机可接受。 */
#define MODEL_WS_TOKENS 64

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

    /* 复用的激活工作区（加载时一次性分配，前向过程中不再 malloc）。
     * 旧实现每个 token 要 malloc/free 十几次、每层再 malloc 两次，
     * prompt 越长堆压力越大。每个缓冲都是 [ws_cap][dim] 连续排布。 */
    int    ws_cap;
    float *ws_x, *ws_xn;        /* [cap][n_embd] */
    float *ws_q, *ws_attn;      /* [cap][n_head * head_dim] */
    float *ws_k, *ws_v;         /* [cap][n_head_kv * head_dim] */
    float *ws_proj;             /* [cap][n_embd] */
    float *ws_g, *ws_u;         /* [cap][n_ff] */
    float *ws_score;            /* [n_ctx] 注意力分数，逐 token 复用 */
    float *rope_c, *rope_s;     /* [head_dim/2] RoPE 预计算表 */
    float *logits;              /* [n_vocab]，model_forward 返回此缓冲，调用者不 free */
} model;

int  model_load(model *m, gguf_file *g, int n_ctx);
void model_free(model *m);

/* 前向：输入 token id 数组，返回 logits（长度 n_vocab，指向内部缓冲）。
 *
 * 全部走批量路径：一次前向把整段 token 一起算，每行权重只解码一次，
 * 供本次所有 token 共用（旧实现是逐 token 串行，461 MB 权重每个 token
 * 都要重读一遍）。超过 MODEL_WS_TOKENS 时自动分块。
 *
 * 只有最后一个 token 会真正算 lm_head —— 词表 12 万行、Q6_K 反量化，
 * 单次就要 200 ms 以上，中间 token 算它纯属浪费。
 */
float *model_forward(model *m, const int *ids, int n_tokens, int pos_start);

/* 贪心采样：返回 logits 中最大的 token id（排除 banned 列表里的） */
int  sample_greedy(const float *logits, int n_vocab);

#endif
