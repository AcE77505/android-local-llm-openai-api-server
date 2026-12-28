/* ops.c — 基础算子实现 */
#include "ops.h"
#include <math.h>
#include <string.h>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

float h2f(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            int e = -1;
            do { e++; mant <<= 1; } while ((mant & 0x400) == 0);
            mant &= 0x3FF;
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    union { uint32_t u; float f; } cv; cv.u = bits; return cv.f;
}

void rms_norm(float *y, const float *x, const float *w, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float rms = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    if (w) for (int i = 0; i < n; i++) y[i] = x[i] * rms * w[i];
    else   for (int i = 0; i < n; i++) y[i] = x[i] * rms;
}

void silu_inplace(float *x, int n) {
    for (int i = 0; i < n; i++) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}

void softmax_inplace(float *x, int n) {
    if (n <= 0) return;
    float mx = x[0];
    for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    double sum = 0.0;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    float inv = (float)(1.0 / sum);
    for (int i = 0; i < n; i++) x[i] *= inv;
}

void scale_inplace(float *x, int n, float s) { for (int i = 0; i < n; i++) x[i] *= s; }
void mul_inplace(float *dst, const float *src, int n) { for (int i = 0; i < n; i++) dst[i] *= src[i]; }
void add_inplace(float *dst, const float *src, int n) { for (int i = 0; i < n; i++) dst[i] += src[i]; }

/* RoPE 的 cos/sin 只与 (pos, i) 有关，与 head 和层无关。
 * 旧实现把 pow/cos/sin 放在 head 循环里，一层内同一 pos 被算了
 * (n_head + n_head_kv) 次，再乘 n_layer —— 纯浪费。
 * 现在每个位置只算一次，各 head 共用。 */
void rope_prepare(int pos, int half, float freq_base, float *c, float *s) {
    if (half <= 0) return;
    const double base = (double)freq_base;
    for (int i = 0; i < half; i++) {
        double theta = (double)pos * pow(base, -(double)i / (double)half);
        c[i] = (float)cos(theta);
        s[i] = (float)sin(theta);
    }
}

void rope_apply(float *x, int n_head, int head_dim, const float *c, const float *s) {
    const int half = head_dim / 2;
    for (int h = 0; h < n_head; h++) {
        float *p = x + (size_t)h * head_dim;
        for (int i = 0; i < half; i++) {
            float a = p[i];
            float b = p[i + half];
            float ci = c[i], si = s[i];
            p[i]        = a * ci - b * si;
            p[i + half] = a * si + b * ci;
        }
    }
}

/* NEOX RoPE（保留：等价于 rope_prepare + rope_apply） */
void rope_neox(float *x, int n_head, int head_dim, int pos, float freq_base) {
    const int half = head_dim / 2;
    for (int h = 0; h < n_head; h++) {
        float *p = x + (size_t)h * head_dim;
        for (int i = 0; i < half; i++) {
            double theta = (double)pos * pow((double)freq_base, -2.0 * (double)i / (double)head_dim);
            float c = (float)cos(theta);
            float s = (float)sin(theta);
            float a = p[i];
            float b = p[i + half];
            p[i]        = a * c - b * s;
            p[i + half] = a * s + b * c;
        }
    }
}
