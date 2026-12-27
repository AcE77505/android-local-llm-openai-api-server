/* model.c — Hy-MT2 1.25-bit 前向推理 */
#include "model.h"
#include "matmul.h"
#include "ops.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* 取权重指针 + 类型 */
static const void *tp(const gguf_file *g, const char *name, uint32_t *type, int *ok) {
    const gguf_tensor *t = gguf_find_tensor(g, name);
    if (!t) { *ok = 0; return NULL; }
    *type = t->type;
    return gguf_tensor_data(g, t);
}

int model_load(model *m, gguf_file *g, int n_ctx) {
    memset(m, 0, sizeof(*m));
    m->g = g;

    m->n_layer  = (int)gguf_get_u64(g, "hunyuan-dense.block_count", 0);
    m->n_embd   = (int)gguf_get_u64(g, "hunyuan-dense.embedding_length", 0);
    m->n_ff     = (int)gguf_get_u64(g, "hunyuan-dense.feed_forward_length", 0);
    m->n_head   = (int)gguf_get_u64(g, "hunyuan-dense.attention.head_count", 0);
    m->n_head_kv= (int)gguf_get_u64(g, "hunyuan-dense.attention.head_count_kv", 0);
    m->head_dim = (int)gguf_get_u64(g, "hunyuan-dense.attention.key_length", 0);
    m->n_vocab  = (int)gguf_arr_len(g, "tokenizer.ggml.tokens");

    const gguf_kv *ek = gguf_find_kv(g, "hunyuan-dense.attention.layer_norm_rms_epsilon");
    m->eps = ek ? (float)ek->val_f64 : 1e-5f;
    const gguf_kv *rb = gguf_find_kv(g, "hunyuan-dense.rope.freq_base");
    m->rope_base = rb ? (float)rb->val_f64 : 10000.0f;

    m->n_ctx = n_ctx;
    if (m->n_layer <= 0 || m->n_embd <= 0 || m->n_vocab <= 0) return -1;

    int ok = 1;
    uint32_t t;
    m->tok_embd = tp(g, "token_embd.weight", &t, &ok); m->tok_embd_t = t;
    m->output_norm = (const float *)tp(g, "output_norm.weight", &t, &ok);

    m->attn_norm = (const void **)calloc(m->n_layer, sizeof(void *));
    m->wq = (const void **)calloc(m->n_layer, sizeof(void *));
    m->wk = (const void **)calloc(m->n_layer, sizeof(void *));
    m->wv = (const void **)calloc(m->n_layer, sizeof(void *));
    m->wo = (const void **)calloc(m->n_layer, sizeof(void *));
    m->wq_t = (uint32_t *)calloc(m->n_layer, sizeof(uint32_t));
    m->wk_t = (uint32_t *)calloc(m->n_layer, sizeof(uint32_t));
    m->wv_t = (uint32_t *)calloc(m->n_layer, sizeof(uint32_t));
    m->wo_t = (uint32_t *)calloc(m->n_layer, sizeof(uint32_t));
    m->q_norm = (const float **)calloc(m->n_layer, sizeof(void *));
    m->k_norm = (const float **)calloc(m->n_layer, sizeof(void *));
    m->ffn_norm = (const float **)calloc(m->n_layer, sizeof(void *));
    m->ffn_gate = (const void **)calloc(m->n_layer, sizeof(void *));
    m->ffn_up   = (const void **)calloc(m->n_layer, sizeof(void *));
    m->ffn_down = (const void **)calloc(m->n_layer, sizeof(void *));
    m->fg_t = (uint32_t *)calloc(m->n_layer, sizeof(uint32_t));
    m->fu_t = (uint32_t *)calloc(m->n_layer, sizeof(uint32_t));
    m->fd_t = (uint32_t *)calloc(m->n_layer, sizeof(uint32_t));

    char nm[128];
    for (int i = 0; i < m->n_layer; i++) {
        #define GET(field, fmt, tyvar) do { \
            snprintf(nm, sizeof(nm), fmt, i); \
            m->field[i] = tp(g, nm, &t, &ok); \
            if (tyvar) m->tyvar[i] = t; \
        } while (0)
        snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight", i);
        m->attn_norm[i] = tp(g, nm, &t, &ok);
        snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", i);
        m->wq[i] = tp(g, nm, &t, &ok); m->wq_t[i] = t;
        snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", i);
        m->wk[i] = tp(g, nm, &t, &ok); m->wk_t[i] = t;
        snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", i);
        m->wv[i] = tp(g, nm, &t, &ok); m->wv_t[i] = t;
        snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", i);
        m->wo[i] = tp(g, nm, &t, &ok); m->wo_t[i] = t;
        snprintf(nm, sizeof(nm), "blk.%d.attn_q_norm.weight", i);
        m->q_norm[i] = (const float *)tp(g, nm, &t, &ok);
        snprintf(nm, sizeof(nm), "blk.%d.attn_k_norm.weight", i);
        m->k_norm[i] = (const float *)tp(g, nm, &t, &ok);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_norm.weight", i);
        m->ffn_norm[i] = (const float *)tp(g, nm, &t, &ok);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate.weight", i);
        m->ffn_gate[i] = tp(g, nm, &t, &ok); m->fg_t[i] = t;
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", i);
        m->ffn_up[i] = tp(g, nm, &t, &ok); m->fu_t[i] = t;
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", i);
        m->ffn_down[i] = tp(g, nm, &t, &ok); m->fd_t[i] = t;
        #undef GET
    }
    if (!ok) return -2;

    /* KV cache: [n_layer][n_ctx][n_head_kv * head_dim] */
    size_t kvsz = (size_t)m->n_layer * m->n_ctx * m->n_head_kv * m->head_dim;
    m->kv_k = (float *)calloc(kvsz, sizeof(float));
    m->kv_v = (float *)calloc(kvsz, sizeof(float));
    if (!m->kv_k || !m->kv_v) return -3;
    m->n_past = 0;
    return 0;
}

void model_free(model *m) {
    free(m->attn_norm); free(m->wq); free(m->wk); free(m->wv); free(m->wo);
    free(m->wq_t); free(m->wk_t); free(m->wv_t); free(m->wo_t);
    free(m->q_norm); free(m->k_norm); free(m->ffn_norm);
    free(m->ffn_gate); free(m->ffn_up); free(m->ffn_down);
    free(m->fg_t); free(m->fu_t); free(m->fd_t);
    free(m->kv_k); free(m->kv_v);
    memset(m, 0, sizeof(*m));
}

/* 单 token 前向。pos = 该 token 的位置 */
static void forward_one(model *m, int id, int pos, float *logits) {
    const int E = m->n_embd, H = m->n_head, HKV = m->n_head_kv, D = m->head_dim;
    const int qdim = H * D, kvdim = HKV * D;

    float *x  = (float *)malloc(sizeof(float) * E);
    float *xn = (float *)malloc(sizeof(float) * E);
    float *q  = (float *)malloc(sizeof(float) * qdim);
    float *k  = (float *)malloc(sizeof(float) * kvdim);
    float *v  = (float *)malloc(sizeof(float) * kvdim);
    float *attn_out = (float *)malloc(sizeof(float) * qdim);
    float *proj = (float *)malloc(sizeof(float) * E);
    float *g   = (float *)malloc(sizeof(float) * m->n_ff);
    float *u   = (float *)malloc(sizeof(float) * m->n_ff);
    float *sc  = (float *)malloc(sizeof(float) * (pos + 1));

    /* token embedding（Q6_K，可能是单行，取第 id 行） */
    {
        /* token_embd 形状 [n_embd, n_vocab]：ne[0]=n_embd 是一行 */
        size_t rowb = ggml_row_size(m->tok_embd_t, (uint64_t)E);
        const void *rp = (const uint8_t *)m->tok_embd + (size_t)id * rowb;
        dequant_row(rp, m->tok_embd_t, x, (uint64_t)E);
    }

    for (int il = 0; il < m->n_layer; il++) {
        float *residual = (float *)malloc(sizeof(float) * E);
        memcpy(residual, x, sizeof(float) * E);

        /* --- attention --- */
        rms_norm(xn, x, (const float *)m->attn_norm[il], E, m->eps);

        matvec(m->wq[il], m->wq_t[il], xn, q, (uint64_t)E, (uint64_t)qdim);
        matvec(m->wk[il], m->wk_t[il], xn, k, (uint64_t)E, (uint64_t)kvdim);
        matvec(m->wv[il], m->wv_t[il], xn, v, (uint64_t)E, (uint64_t)kvdim);

        /* RoPE —— 注意在 q/k norm 之前！ */
        rope_neox(q, H,   D, pos, m->rope_base);
        rope_neox(k, HKV, D, pos, m->rope_base);

        /* q_norm / k_norm（RMSNorm，无权重平移，直接按 head 归一） */
        for (int h = 0; h < H; h++)
            rms_norm(q + (size_t)h * D, q + (size_t)h * D, m->q_norm[il], D, m->eps);
        for (int h = 0; h < HKV; h++)
            rms_norm(k + (size_t)h * D, k + (size_t)h * D, m->k_norm[il], D, m->eps);

        /* 存入 KV cache */
        {
            size_t base = ((size_t)il * m->n_ctx + (size_t)pos) * (size_t)kvdim;
            memcpy(m->kv_k + base, k, sizeof(float) * kvdim);
            memcpy(m->kv_v + base, v, sizeof(float) * kvdim);
        }

        /* 多头注意力（GQA：n_head 个 q 头共享 n_head_kv 个 kv 头） */
        const float kq_scale = 1.0f / sqrtf((float)D);
        const int grp = H / HKV;
        for (int h = 0; h < H; h++) {
            const int hkv = h / grp;
            float *qp = q + (size_t)h * D;
            /* 算 score */
            for (int t = 0; t <= pos; t++) {
                size_t kb = ((size_t)il * m->n_ctx + (size_t)t) * (size_t)kvdim + (size_t)hkv * D;
                const float *kp = m->kv_k + kb;
                float acc = 0.0f;
                for (int d = 0; d < D; d++) acc += qp[d] * kp[d];
                sc[t] = acc * kq_scale;
            }
            softmax_inplace(sc, pos + 1);
            /* 加权求和 */
            float *outp = attn_out + (size_t)h * D;
            memset(outp, 0, sizeof(float) * D);
            for (int t = 0; t <= pos; t++) {
                size_t vb = ((size_t)il * m->n_ctx + (size_t)t) * (size_t)kvdim + (size_t)hkv * D;
                const float *vp = m->kv_v + vb;
                float w = sc[t];
                for (int d = 0; d < D; d++) outp[d] += w * vp[d];
            }
        }

        /* wo 投影 + residual */
        matvec(m->wo[il], m->wo_t[il], attn_out, proj, (uint64_t)qdim, (uint64_t)E);
        add_inplace(proj, residual, E);
        memcpy(x, proj, sizeof(float) * E);
        free(residual);
        residual = NULL;

        /* --- FFN --- */
        residual = (float *)malloc(sizeof(float) * E);   /* 重新分配，不能复用已释放的指针 */
        memcpy(residual, x, sizeof(float) * E);
        rms_norm(xn, x, m->ffn_norm[il], E, m->eps);

        matvec(m->ffn_gate[il], m->fg_t[il], xn, g, (uint64_t)E, (uint64_t)m->n_ff);
        matvec(m->ffn_up[il],   m->fu_t[il], xn, u, (uint64_t)E, (uint64_t)m->n_ff);
        silu_inplace(g, m->n_ff);
        mul_inplace(g, u, m->n_ff);
        matvec(m->ffn_down[il], m->fd_t[il], g, proj, (uint64_t)m->n_ff, (uint64_t)E);
        add_inplace(proj, residual, E);
        memcpy(x, proj, sizeof(float) * E);
        free(residual);
    }

    /* final norm + lm_head（复用 tok_embd，GGUF 里没有独立 output 张量） */
    rms_norm(xn, x, m->output_norm, E, m->eps);
    matvec(m->tok_embd, m->tok_embd_t, xn, logits, (uint64_t)E, (uint64_t)m->n_vocab);

    free(x); free(xn); free(q); free(k); free(v);
    free(attn_out); free(proj); free(g); free(u); free(sc);
}

float *model_forward(model *m, const int *ids, int n_tokens, int pos_start) {
    float *logits = (float *)malloc(sizeof(float) * m->n_vocab);
    for (int i = 0; i < n_tokens; i++)
        forward_one(m, ids[i], pos_start + i, logits);
    m->n_past = pos_start + n_tokens;
    return logits;
}

int sample_greedy(const float *logits, int n_vocab) {
    int best = 0;
    float bv = logits[0];
    for (int i = 1; i < n_vocab; i++) if (logits[i] > bv) { bv = logits[i]; best = i; }
    return best;
}
