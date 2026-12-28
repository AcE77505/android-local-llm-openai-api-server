/* matmul.c — 即时反量化矩阵乘
 *
 * 三层策略（按优先级）：
 *  1) STQ1_0 且编译了 NEON dotprod：走 stq_matvec_neon_q8（int8 整数点积）
 *     激活值只量化一次，所有行复用；多线程按行切分
 *  2) 其它量化类型（Q6_K/F32/F16）：行缓冲 + 多线程
 *  3) 行数太少（<128）：线程开销不划算，走单线程
 */
#include "matmul.h"
#include "stq.h"
#include "ops.h"
#include "cpuinfo.h"
#include "isa.h"
#include "stq_i8mm.h"
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>

/* NEON 入口（在 stq_neon.c 中实现，无 NEON 时该文件为空） */
extern void   stq_quantize_act(const float *x, void *out_q8, uint64_t n_in);
extern size_t stq_act_q8_size(uint64_t n_in);
extern void   stq_matvec_neon_q8(const void *w, const void *act_q8, float *y,
                                 uint64_t n_in, uint64_t n_out,
                                 uint64_t j0, uint64_t j1);
extern int    stq_neon_available(void);
/* 批量：解码一次供 n_tok 个 token 复用（stq_neon.c） */
extern void   stq_matvec_neon_q8_batch(const void *w, const void *act_q8,
                                       float *y, uint64_t n_in, uint64_t n_out,
                                       int n_tok, uint64_t j0, uint64_t j1);

typedef struct {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
} block_q6_K;

static void dequant_q6k_row(const block_q6_K *x, float *y, uint64_t n) {
    const uint64_t nb = n / 256;
    for (uint64_t i = 0; i < nb; i++) {
        const float d = h2f(x[i].d);
        const uint8_t *ql = x[i].ql;
        const uint8_t *qh = x[i].qh;
        const int8_t  *sc = x[i].scales;
        float *yy = y + i * 256;
        for (int half = 0; half < 2; half++) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                yy[l + 0]  = d * sc[is + 0] * q1;
                yy[l + 32] = d * sc[is + 2] * q2;
                yy[l + 64] = d * sc[is + 4] * q3;
                yy[l + 96] = d * sc[is + 6] * q4;
            }
            yy += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

static void dequant_f32_row(const float *x, float *y, uint64_t n) { memcpy(y, x, sizeof(float) * n); }
static void dequant_f16_row(const uint16_t *x, float *y, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) y[i] = h2f(x[i]);
}

void dequant_row(const void *src, uint32_t type, float *out, uint64_t n_per_row) {
    switch (type) {
        case GGML_TYPE_F32:    dequant_f32_row((const float *)src, out, n_per_row); break;
        case GGML_TYPE_F16:    dequant_f16_row((const uint16_t *)src, out, n_per_row); break;
        case GGML_TYPE_Q6_K:   dequant_q6k_row((const block_q6_K *)src, out, n_per_row); break;
        case GGML_TYPE_STQ1_0: stq_dequant_row(src, out, (int64_t)n_per_row); break;
        default: break;
    }
}

/* ---------- 多线程 ---------- */
typedef struct {
    const uint8_t *base;
    size_t   row_bytes;
    uint32_t type;
    const float *x;
    float   *y;
    uint64_t n_in, n_out, j0, j1;
    const void *q8;     /* 预量化的激活（仅 STQ1_0 路径） */
    int      use_neon;
    int      use_i8mm;
} mv_job;

static int g_nthreads = 0;

static void *mv_worker(void *arg) {
    mv_job *jb = (mv_job *)arg;
    if (jb->use_neon && jb->q8) {
        if (jb->use_i8mm)
            stq_matvec_i8mm_q8(jb->base, jb->q8, jb->y, jb->n_in, jb->n_out, jb->j0, jb->j1);
        else
            stq_matvec_neon_q8(jb->base, jb->q8, jb->y, jb->n_in, jb->n_out, jb->j0, jb->j1);
        return NULL;
    }
    float *row = (float *)malloc(sizeof(float) * jb->n_in);
    if (!row) return NULL;
    for (uint64_t j = jb->j0; j < jb->j1; j++) {
        dequant_row(jb->base + (size_t)j * jb->row_bytes, jb->type, row, jb->n_in);
        float acc = 0.0f;
        const float *xp = jb->x;
        for (uint64_t i = 0; i < jb->n_in; i++) acc += row[i] * xp[i];
        jb->y[j] = acc;
    }
    free(row);
    return NULL;
}

int matvec_nthreads(void) {
    if (g_nthreads <= 0) {
        /* 用 cpuinfo 的拓扑感知建议值：
         * 避免 llama.cpp #21763 里 MediaTek 大小核架构
         * "线程数超过大核数 -> 性能崩坏 100 倍" 的坑 */
        const cpu_info *ci = cpuinfo_get();
        g_nthreads = ci->recommended_threads;
        if (g_nthreads < 1) g_nthreads = 1;
        if (g_nthreads > 16) g_nthreads = 16;
    }
    return g_nthreads;
}
void matvec_set_nthreads(int n) { g_nthreads = n < 1 ? 1 : n; }

void matvec(const void *w, uint32_t type, const float *x, float *y,
            uint64_t n_in, uint64_t n_out) {
    const size_t row_bytes = ggml_row_size(type, n_in);
    const uint8_t *base = (const uint8_t *)w;
    int nt = matvec_nthreads();

    /* 决定走 NEON q8 路径吗 */
    int use_neon = 0;
    void *q8 = NULL;
    int use_i8mm = 0;
    if (type == GGML_TYPE_STQ1_0 && stq_neon_available() && (n_in % 256) == 0) {
        q8 = malloc(stq_act_q8_size(n_in));
        if (q8) {
            stq_quantize_act(x, q8, n_in);
            use_neon = 1;
            /* 运行时判断：只有 CPU 真的支持 i8mm 才走 vmmlaq 路径。
             * 本机 Cortex-A55 不支持，实测调用即 SIGILL，必须拦住。 */
            const isa_caps *ic = isa_get();
            if (ic->i8mm) { use_i8mm = 1; stq_i8mm_init(); }
        }
    }

    if (n_out < 128 || nt <= 1) {
        if (use_neon) {
            if (use_i8mm)
                stq_matvec_i8mm_q8(base, q8, y, n_in, n_out, 0, n_out);
            else
                stq_matvec_neon_q8(base, q8, y, n_in, n_out, 0, n_out);
        } else {
            float *row = (float *)malloc(sizeof(float) * n_in);
            if (row) {
                for (uint64_t j = 0; j < n_out; j++) {
                    dequant_row(base + (size_t)j * row_bytes, type, row, n_in);
                    float acc = 0.0f;
                    for (uint64_t i = 0; i < n_in; i++) acc += row[i] * x[i];
                    y[j] = acc;
                }
                free(row);
            }
        }
        free(q8);
        return;
    }

    pthread_t th[16];
    mv_job jb[16];
    int started = 0;
    uint64_t per = (n_out + (uint64_t)nt - 1) / (uint64_t)nt;
    for (int k = 0; k < nt; k++) {
        uint64_t j0 = (uint64_t)k * per;
        if (j0 >= n_out) break;
        uint64_t j1 = j0 + per; if (j1 > n_out) j1 = n_out;
        jb[k] = (mv_job){ base, row_bytes, type, x, y, n_in, n_out, j0, j1, q8, use_neon, use_i8mm };
        if (pthread_create(&th[k], NULL, mv_worker, &jb[k]) != 0) {
            mv_worker(&jb[k]);
        } else started++;
    }
    for (int k = 0; k < started; k++) pthread_join(th[k], NULL);
    free(q8);
}


/* ---------- 批量矩阵乘（prefill 用） ----------
 *
 * 外层按输出行并行，每行只解码一次，然后对 n_tok 个 token 各做一次点积。
 * 关键收益是内存侧：整份权重每行只读一遍，而不是每个 token 读一遍。
 */
typedef struct {
    const uint8_t *base;
    size_t   row_bytes;
    uint32_t type;
    const float *x;      /* [n_tok][n_in] */
    float   *y;          /* [n_tok][n_out] */
    uint64_t n_in, n_out, j0, j1;
    int      n_tok;
    const void *q8;      /* 预量化的激活 [n_tok][nb] */
    int      use_neon;
} mm_job;

static void mm_do_rows(mm_job *jb) {
    if (jb->use_neon && jb->q8) {
        stq_matvec_neon_q8_batch(jb->base, jb->q8, jb->y, jb->n_in, jb->n_out,
                                 jb->n_tok, jb->j0, jb->j1);
        return;
    }
    float *row = (float *)malloc(sizeof(float) * jb->n_in);
    if (!row) return;
    const int ntok = jb->n_tok;
    for (uint64_t j = jb->j0; j < jb->j1; j++) {
        dequant_row(jb->base + (size_t)j * jb->row_bytes, jb->type, row, jb->n_in);
        for (int t = 0; t < ntok; t++) {
            const float *xp = jb->x + (size_t)t * jb->n_in;
            float acc = 0.0f;
            for (uint64_t i = 0; i < jb->n_in; i++) acc += row[i] * xp[i];
            jb->y[(size_t)t * jb->n_out + j] = acc;
        }
    }
    free(row);
}

static void *mm_worker(void *arg) {
    mm_do_rows((mm_job *)arg);
    return NULL;
}

void matmul_batch(const void *w, uint32_t type, const float *x, float *y,
                  uint64_t n_in, uint64_t n_out, int n_tok) {
    if (n_tok <= 0) return;
    if (n_tok == 1) { matvec(w, type, x, y, n_in, n_out); return; }

    const size_t row_bytes = ggml_row_size(type, n_in);
    const uint8_t *base = (const uint8_t *)w;
    int nt = matvec_nthreads();

    /* STQ1_0：把每个 token 的激活量化一次，之后整批共用 */
    void *q8 = NULL;
    int use_neon = 0;
    if (type == GGML_TYPE_STQ1_0 && stq_neon_available() && (n_in % 256) == 0) {
        const size_t one = stq_act_q8_size(n_in);
        q8 = malloc(one * (size_t)n_tok);
        if (q8) {
            for (int t = 0; t < n_tok; t++)
                stq_quantize_act(x + (size_t)t * n_in, (uint8_t *)q8 + one * (size_t)t, n_in);
            use_neon = 1;
        }
    }

    /* 行数少时线程开销不划算 */
    if (n_out < 128 || nt <= 1) {
        mm_job jb = { base, row_bytes, type, x, y, n_in, n_out, 0, n_out, n_tok, q8, use_neon };
        mm_do_rows(&jb);
        free(q8);
        return;
    }

    pthread_t th[16];
    mm_job jb[16];
    int started = 0;
    uint64_t per = (n_out + (uint64_t)nt - 1) / (uint64_t)nt;
    for (int k = 0; k < nt; k++) {
        uint64_t j0 = (uint64_t)k * per;
        if (j0 >= n_out) break;
        uint64_t j1 = j0 + per; if (j1 > n_out) j1 = n_out;
        jb[k] = (mm_job){ base, row_bytes, type, x, y, n_in, n_out, j0, j1, n_tok, q8, use_neon };
        if (pthread_create(&th[k], NULL, mm_worker, &jb[k]) != 0) {
            mm_worker(&jb[k]);
        } else started++;
    }
    for (int k = 0; k < started; k++) pthread_join(th[k], NULL);
    free(q8);
}
