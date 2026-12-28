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
    }
    if (!ok) return -2;

    /* KV cache: [n_layer][n_ctx][n_head_kv * head_dim] */
    size_t kvsz = (size_t)m->n_layer * m->n_ctx * m->n_head_kv * m->head_dim;
    m->kv_k = (float *)calloc(kvsz, sizeof(float));
    m->kv_v = (float *)calloc(kvsz, sizeof(float));
    if (!m->kv_k || !m->kv_v) return -3;

    /* ---- 一次性分配激活工作区，前向过程中不再 malloc ---- */
    const int E = m->n_embd, FF = m->n_ff;
    const int qdim = m->n_head * m->head_dim;
    const int kvdim = m->n_head_kv * m->head_dim;
    const int cap = MODEL_WS_TOKENS;
    m->ws_cap = cap;

    #define ALLOC(field, count, mult) do {                                  \
        m->field = (float *)calloc((size_t)(count) * (size_t)(mult), sizeof(float)); \
        if (!m->field) return -4;                                           \
    } while (0)

    ALLOC(ws_x,    cap, E);
    ALLOC(ws_xn,   cap, E);
    ALLOC(ws_q,    cap, qdim);
    ALLOC(ws_attn, cap, qdim);
    ALLOC(ws_k,    cap, kvdim);
    ALLOC(ws_v,    cap, kvdim);
    ALLOC(ws_proj, cap, E);
    ALLOC(ws_g,    cap, FF);
    ALLOC(ws_u,    cap, FF);
    #undef ALLOC

    m->ws_score = (float *)calloc((size_t)n_ctx, sizeof(float));
    m->rope_c   = (float *)calloc((size_t)(m->head_dim / 2), sizeof(float));
    m->rope_s   = (float *)calloc((size_t)(m->head_dim / 2), sizeof(float));
    m->logits   = (float *)calloc((size_t)m->n_vocab, sizeof(float));
    if (!m->ws_score || !m->rope_c || !m->rope_s || !m->logits) return -4;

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
    free(m->ws_x); free(m->ws_xn);
    free(m->ws_q); free(m->ws_attn);
    free(m->ws_k); free(m->ws_v);
    free(m->ws_proj); free(m->ws_g); free(m->ws_u);
    free(m->ws_score); free(m->rope_c); free(m->rope_s);
    free(m->logits);
    memset(m, 0, sizeof(*m));
}

/* 处理一段（<= ws_cap 个）token 的前向。
 * need_logits 为真时，对这段的最后一个 token 算 final norm + lm_head。 */
static void forward_chunk(model *m, const int *ids, int n, int pos_start, int need_logits) {
    const int E = m->n_embd, FF = m->n_ff;
    const int H = m->n_head, HKV = m->n_head_kv, D = m->head_dim;
    const int qdim = H * D, kvdim = HKV * D;
    const size_t rowb_embd = ggml_row_size(m->tok_embd_t, (uint64_t)E);

    float *X    = m->ws_x;
    float *XN   = m->ws_xn;
    float *Q    = m->ws_q;
    float *ATT  = m->ws_attn;
    float *K    = m->ws_k;
    float *V    = m->ws_v;
    float *PROJ = m->ws_proj;
    float *G    = m->ws_g;
    float *U    = m->ws_u;

    /* --- 1) token embedding（每 token 只反量化一行） --- */
    for (int t = 0; t < n; t++) {
        const void *rp = (const uint8_t *)m->tok_embd + (size_t)ids[t] * rowb_embd;
        dequant_row(rp, m->tok_embd_t, X + (size_t)t * E, (uint64_t)E);
    }

    /* --- 2) 逐层 --- */
    for (int il = 0; il < m->n_layer; il++) {
        /* attention 前的 rmsnorm，逐 token */
        for (int t = 0; t < n; t++)
            rms_norm(XN + (size_t)t * E, X + (size_t)t * E,
                     (const float *)m->attn_norm[il], E, m->eps);

        /* qkv：批量，一行权重只解码一次供给 n 个 token */
        matmul_batch(m->wq[il], m->wq_t[il], XN, Q, (uint64_t)E, (uint64_t)qdim, n);
        matmul_batch(m->wk[il], m->wk_t[il], XN, K, (uint64_t)E, (uint64_t)kvdim, n);
        matmul_batch(m->wv[il], m->wv_t[il], XN, V, (uint64_t)E, (uint64_t)kvdim, n);

        for (int t = 0; t < n; t++) {
            const int pos = pos_start + t;
            float *qp = Q + (size_t)t * qdim;
            float *kp = K + (size_t)t * kvdim;
            float *vp = V + (size_t)t * kvdim;

            /* RoPE（在 q/k norm 之前，本模型特有），cos/sin 每个位置只算一次 */
            rope_prepare(pos, D / 2, m->rope_base, m->rope_c, m->rope_s);
            rope_apply(qp, H,   D, m->rope_c, m->rope_s);
            rope_apply(kp, HKV, D, m->rope_c, m->rope_s);

            /* q_norm / k_norm：按 head 做 RMSNorm */
            for (int h = 0; h < H; h++)
                rms_norm(qp + (size_t)h * D, qp + (size_t)h * D, m->q_norm[il], D, m->eps);
            for (int h = 0; h < HKV; h++)
                rms_norm(kp + (size_t)h * D, kp + (size_t)h * D, m->k_norm[il], D, m->eps);

            /* 写 KV cache */
            size_t base = ((size_t)il * m->n_ctx + (size_t)pos) * (size_t)kvdim;
            memcpy(m->kv_k + base, kp, sizeof(float) * kvdim);
            memcpy(m->kv_v + base, vp, sizeof(float) * kvdim);

            /* 多头注意力（GQA） */
            const float kq_scale = 1.0f / sqrtf((float)D);
            const int grp = H / HKV;
            float *outp_all = ATT + (size_t)t * qdim;
            for (int h = 0; h < H; h++) {
                const int hkv = h / grp;
                float *qhp = qp + (size_t)h * D;
                float *sc = m->ws_score;
                /* 注意：这里刻意保持标量累加顺序。
                 * 换成 NEON 4 路累加后实测并无性能收益（注意力不是瓶颈），
                 * 但会因累加顺序改变引入 ~1e-6 的误差，经 32 层放大后
                 * logits 最大偏差达 0.52，故不采用。 */
                for (int tt = 0; tt <= pos; tt++) {
                    size_t kb = ((size_t)il * m->n_ctx + (size_t)tt) * (size_t)kvdim
                                + (size_t)hkv * D;
                    const float *khp = m->kv_k + kb;
                    float acc = 0.0f;
                    for (int d = 0; d < D; d++) acc += qhp[d] * khp[d];
                    sc[tt] = acc * kq_scale;
                }
                softmax_inplace(sc, pos + 1);
                float *outp = outp_all + (size_t)h * D;
                memset(outp, 0, sizeof(float) * D);
                for (int tt = 0; tt <= pos; tt++) {
                    size_t vb = ((size_t)il * m->n_ctx + (size_t)tt) * (size_t)kvdim
                                + (size_t)hkv * D;
                    const float *vhp = m->kv_v + vb;
                    const float w = sc[tt];
                    for (int d = 0; d < D; d++) outp[d] += w * vhp[d];
                }
            }
        }

        /* wo 投影（批量）+ residual */
        matmul_batch(m->wo[il], m->wo_t[il], ATT, PROJ, (uint64_t)qdim, (uint64_t)E, n);
        for (int t = 0; t < n; t++)
            add_inplace(PROJ + (size_t)t * E, X + (size_t)t * E, E);

        /* FFN 前的 rmsnorm：把 PROJ 当作新的 X */
        for (int t = 0; t < n; t++)
            rms_norm(XN + (size_t)t * E, PROJ + (size_t)t * E,
                     m->ffn_norm[il], E, m->eps);

        matmul_batch(m->ffn_gate[il], m->fg_t[il], XN, G, (uint64_t)E, (uint64_t)FF, n);
        matmul_batch(m->ffn_up[il],   m->fu_t[il], XN, U, (uint64_t)E, (uint64_t)FF, n);
        for (int t = 0; t < n; t++) {
            float *gp = G + (size_t)t * FF;
            float *up = U + (size_t)t * FF;
            silu_inplace(gp, FF);
            mul_inplace(gp, up, FF);
        }

        /* down 投影（批量）：y 写回 X，直接叠加 residual（PROJ 里是残差后的值） */
        matmul_batch(m->ffn_down[il], m->fd_t[il], G, X, (uint64_t)FF, (uint64_t)E, n);
        for (int t = 0; t < n; t++)
            add_inplace(X + (size_t)t * E, PROJ + (size_t)t * E, E);
    }

    /* --- 3) 只对最后一个 token 算 lm_head --- */
    if (need_logits) {
        float *last = X + (size_t)(n - 1) * E;
        float *xn = XN;    /* 复用第一个 slot 作临时 final-norm 输出 */
        rms_norm(xn, last, m->output_norm, E, m->eps);
        matvec(m->tok_embd, m->tok_embd_t, xn, m->logits, (uint64_t)E, (uint64_t)m->n_vocab);
    }
}

float *model_forward(model *m, const int *ids, int n_tokens, int pos_start) {
    if (n_tokens <= 0) return NULL;

    /* 每次前向都按当前 cpuset 允许的核数重算线程数：
     * App 在前后台之间切换时可用核会变，线程数超了会互相等屏障。 */
    matvec_refresh_threads();

    /* 分块：每块不超过工作区容量 */
    int off = 0;
    while (off < n_tokens) {
        int n = n_tokens - off;
        if (n > m->ws_cap) n = m->ws_cap;
        int last = (off + n == n_tokens);
        forward_chunk(m, ids + off, n, pos_start + off, last);
        off += n;
    }

    m->n_past = pos_start + n_tokens;
    return m->logits;
}

int sample_greedy(const float *logits, int n_vocab) {
    int best = 0;
    float bv = logits[0];
    for (int i = 1; i < n_vocab; i++) if (logits[i] > bv) { bv = logits[i]; best = i; }
    return best;
}
