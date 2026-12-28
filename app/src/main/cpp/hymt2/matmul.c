/* matmul.c — 即时反量化矩阵乘
 *
 * 三层策略（按优先级）：
 *  1) STQ1_0 且编译了 NEON dotprod：走 stq_matvec_neon_q8（int8 整数点积）
 *     激活值只量化一次，所有行复用；多线程按行切分
 *  2) 其它量化类型（Q6_K/F32/F16）：行缓冲 + 多线程
 *  3) 行数太少（<128）：线程开销不划算，走单线程
 */
#define _GNU_SOURCE
#include "matmul.h"
#include "stq.h"
#include "ops.h"
#include "cpuinfo.h"
#include "isa.h"
#include "stq_i8mm.h"
#include "q6k_neon.h"
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>
#include <sched.h>

/* 把当前线程绑到 mask 指定的核上。mask==0 表示不限制。
 * 不绑核的后果：线程会被调度器分散到大小核，而 matmul 是逐行等分的，
 * 慢核线程成为屏障上的落后者 —— 实测同频 4xA76+4xA55 上 decode 慢 2.1 倍。 */
static void bind_self(uint32_t mask) {
    if (mask == 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int i = 0; i < CPU_SETSIZE && i < 32; i++)
        if (mask & (1u << i)) CPU_SET(i, &set);
    if (CPU_COUNT(&set) > 0) sched_setaffinity(0, sizeof(set), &set);
}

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

/* fp32 点积（NEON）。4 路累加减少依赖链。 */
#if defined(__ARM_NEON)
#include <arm_neon.h>
static float dot_f32_neon(const float *a, const float *b, uint64_t n) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    uint64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vmlaq_f32(s0, vld1q_f32(a + i +  0), vld1q_f32(b + i +  0));
        s1 = vmlaq_f32(s1, vld1q_f32(a + i +  4), vld1q_f32(b + i +  4));
        s2 = vmlaq_f32(s2, vld1q_f32(a + i +  8), vld1q_f32(b + i +  8));
        s3 = vmlaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= n; i += 4)
        s0 = vmlaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    float acc = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; i++) acc += a[i] * b[i];
    return acc;
}
#else
static float dot_f32_neon(const float *a, const float *b, uint64_t n) {
    float acc = 0.0f;
    for (uint64_t i = 0; i < n; i++) acc += a[i] * b[i];
    return acc;
}
#endif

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
    uint32_t mask;      /* 绑核掩码（0 = 不限制） */
} mv_job;

static int g_nthreads = 0;

static void *mv_worker(void *arg) {
    mv_job *jb = (mv_job *)arg;
    bind_self(jb->mask);
    if (jb->use_neon && jb->q8) {
        if (jb->use_i8mm)
            stq_matvec_i8mm_q8(jb->base, jb->q8, jb->y, jb->n_in, jb->n_out, jb->j0, jb->j1);
        else
            stq_matvec_neon_q8(jb->base, jb->q8, jb->y, jb->n_in, jb->n_out, jb->j0, jb->j1);
        return NULL;
    }
    float *row = (float *)malloc(sizeof(float) * jb->n_in);
    if (!row) return NULL;
    /* Q6_K：用 NEON 反量化，再 NEON 点积；其余类型走通用路径 */
    const int use_q6k_neon = (jb->type == GGML_TYPE_Q6_K && q6k_neon_available());
    for (uint64_t j = jb->j0; j < jb->j1; j++) {
        const void *src = jb->base + (size_t)j * jb->row_bytes;
        if (use_q6k_neon) {
            q6k_dequant_row_neon(row, src, jb->n_in);
            jb->y[j] = dot_f32_neon(row, jb->x, jb->n_in);
        } else {
            dequant_row(src, jb->type, row, jb->n_in);
            float acc = 0.0f;
            const float *xp = jb->x;
            for (uint64_t i = 0; i < jb->n_in; i++) acc += row[i] * xp[i];
            jb->y[j] = acc;
        }
    }
    free(row);
    return NULL;
}

/* 用户/配置要求的线程数（0 = 用拓扑推荐值） */
static int g_req_threads = 0;
/* 拓扑推荐值，单独存一份：不能被“按 allowed 封顶”的结果覆盖，
 * 否则从后台回到前台后线程数永远回不去了。 */
static int g_rec_threads = 0;

int matvec_nthreads(void) {
    if (g_nthreads <= 0) {
        if (g_rec_threads <= 0) {
            /* 用 cpuinfo 的拓扑感知建议值：
             * 避免 llama.cpp #21763 里 MediaTek 大小核架构
             * "线程数超过大核数 -> 性能崩坏 100 倍" 的坑 */
            const cpu_info *ci = cpuinfo_get();
            g_rec_threads = ci->recommended_threads;
            if (g_rec_threads < 1) g_rec_threads = 1;
            if (g_rec_threads > 16) g_rec_threads = 16;
        }
        g_nthreads = g_rec_threads;
    }
    return g_nthreads;
}

void matvec_set_nthreads(int n) { g_nthreads = n < 1 ? 1 : n; g_req_threads = n; }

/* Android 会按进程状态把 App 在 cpuset 组之间搬（前台/后台可用核不同），
 * 而在后台时可用核通常更少。线程数一旦超过允许的核数，所有线程会在
 * 屏障上互相等待，性能崩坏（见 ggtts #236、fanakai/den #27：
 * 6/8 线程在 4 核可用时 decode 从 31.7 掉到 0.25 tok/s）。
 *
 * 每次前向之前调用：按“此刻”允许的核数把线程数封顶。
 * 返回生效的线程数。 */
int matvec_refresh_threads(void) {
    int want = g_req_threads;
    if (want <= 0) {
        if (g_rec_threads <= 0) matvec_nthreads();  /* 触发一次计算并缓存推荐值 */
        want = g_rec_threads;
    }
    if (want <= 0) want = 1;
    int allowed = cpu_allowed_count();
    int eff = want;
    if (allowed > 0 && eff > allowed) eff = allowed;
    /* 再按"允许且属于性能层"的核数封顶：小核是屏障上的落后者，
     * 线程数超过性能层核数只会让大核线程去等小核线程。 */
    uint32_t m = cpu_compute_mask();
    if (m) {
        int nbig = 0;
        for (int i = 0; i < 32; i++) if (m & (1u << i)) nbig++;
        if (nbig > 0 && eff > nbig) eff = nbig;
    }
    if (eff < 1) eff = 1;
    if (eff > 16) eff = 16;
    g_nthreads = eff;
    return eff;
}

int matvec_requested_threads(void) { return g_req_threads; }

void matvec(const void *w, uint32_t type, const float *x, float *y,
            uint64_t n_in, uint64_t n_out) {
    const size_t row_bytes = ggml_row_size(type, n_in);
    const uint8_t *base = (const uint8_t *)w;
    int nt = matvec_nthreads();
    const uint32_t mask = cpu_compute_mask();
    bind_self(mask);   /* 调用线程也要在性能核上：量化激活等都是它在做 */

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
                const int q6k = (type == GGML_TYPE_Q6_K && q6k_neon_available());
                for (uint64_t j = 0; j < n_out; j++) {
                    const void *src = base + (size_t)j * row_bytes;
                    if (q6k) {
                        q6k_dequant_row_neon(row, src, n_in);
                        y[j] = dot_f32_neon(row, x, n_in);
                    } else {
                        dequant_row(src, type, row, n_in);
                        float acc = 0.0f;
                        for (uint64_t i = 0; i < n_in; i++) acc += row[i] * x[i];
                        y[j] = acc;
                    }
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
        jb[k] = (mv_job){ base, row_bytes, type, x, y, n_in, n_out, j0, j1, q8, use_neon, use_i8mm, mask };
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
    uint32_t mask;       /* 绑核掩码（0 = 不限制） */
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
    const int q6k = (jb->type == GGML_TYPE_Q6_K && q6k_neon_available());
    for (uint64_t j = jb->j0; j < jb->j1; j++) {
        const void *src = jb->base + (size_t)j * jb->row_bytes;
        if (q6k) q6k_dequant_row_neon(row, src, jb->n_in);
        else     dequant_row(src, jb->type, row, jb->n_in);
        for (int t = 0; t < ntok; t++) {
            const float *xp = jb->x + (size_t)t * jb->n_in;
            float acc;
            if (q6k) {
                acc = dot_f32_neon(row, xp, jb->n_in);
            } else {
                acc = 0.0f;
                for (uint64_t i = 0; i < jb->n_in; i++) acc += row[i] * xp[i];
            }
            jb->y[(size_t)t * jb->n_out + j] = acc;
        }
    }
    free(row);
}

static void *mm_worker(void *arg) {
    mm_job *jb = (mm_job *)arg;
    bind_self(jb->mask);
    mm_do_rows(jb);
    return NULL;
}

void matmul_batch(const void *w, uint32_t type, const float *x, float *y,
                  uint64_t n_in, uint64_t n_out, int n_tok) {
    if (n_tok <= 0) return;
    if (n_tok == 1) { matvec(w, type, x, y, n_in, n_out); return; }

    const size_t row_bytes = ggml_row_size(type, n_in);
    const uint8_t *base = (const uint8_t *)w;
    int nt = matvec_nthreads();
    const uint32_t mask = cpu_compute_mask();
    bind_self(mask);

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
        mm_job jb = { base, row_bytes, type, x, y, n_in, n_out, 0, n_out, n_tok, q8, use_neon, mask };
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
        jb[k] = (mm_job){ base, row_bytes, type, x, y, n_in, n_out, j0, j1, n_tok, q8, use_neon, mask };
        if (pthread_create(&th[k], NULL, mm_worker, &jb[k]) != 0) {
            mm_worker(&jb[k]);
        } else started++;
    }
    for (int k = 0; k < started; k++) pthread_join(th[k], NULL);
    free(q8);
}
