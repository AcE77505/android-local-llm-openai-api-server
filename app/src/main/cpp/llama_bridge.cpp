// JNI bridge — 用 hymt2 引擎（自带 STQ1_0 1.25-bit 支持）实现，
// 保持与上游 Kotlin 层完全相同的 JNI 签名，因此 Kotlin 代码零改动。
//
// 上游原本依赖 llama.cpp 的 C API；llama.cpp 无法加载 Hy-MT2 1.25-bit
// （STQ1_0 内核在 PR #22836，未合并），所以这里换成自研纯 C 引擎。
//
// 接口映射：
//   load        -> gguf_open + tok_init + model_load
//   tokenize    -> tok_encode（含特殊 token 切分）
//   eval        -> 记录 token 到待处理队列（实际前向延迟到 sample）
//   sample      -> model_forward 一次 + 采样
//   tokenToPiece-> tok_decode_token
//   clear       -> 重置 KV 位置
//
// 为什么把前向推迟到 sample：
//   上游的调用序列是 eval(prompt) -> sample -> eval(1 token) -> sample ...
//   hymt2 的 model_forward 对"给定整段序列"一次算完并返回最后位置的 logits，
//   所以 eval 只累积 token，sample 时才真正跑前向。结果等价且少一次往返。

#include <jni.h>
#include <android/log.h>

#include <cstring>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>

extern "C" {
#include "hymt2/gguf.h"
#include "hymt2/tok.h"
#include "hymt2/model.h"
#include "hymt2/chat.h"
#include "hymt2/cpuinfo.h"
#include "hymt2/isa.h"
#include "hymt2/matmul.h"

}

#define LOG_TAG "Hymt2Bridge"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

struct ModelState {
    gguf_file  g{};
    tokenizer  tok{};
    model      m{};
    int        n_ctx   = 0;
    int        n_batch = 512;

    // 待处理 token（eval 累积，sample 时一次性前向）
    std::vector<int> pending;
    // 已经进入 KV cache 的 token 数
    int        n_past  = 0;
    // 最近一次前向得到的 logits
    float     *logits  = nullptr;
    // 生成历史（用于重复惩罚）
    std::vector<int> history;
    bool       opened  = false;
};

std::mt19937_64& rng() {
    static std::mt19937_64 gen(std::random_device{}());
    return gen;
}

inline ModelState *getState(jlong handle) {
    return reinterpret_cast<ModelState *>(static_cast<intptr_t>(handle));
}

void softmax(std::vector<float> &v) {
    float mx = -1e30f;
    for (float x : v) mx = std::max(mx, x);
    double sum = 0.0;
    for (float &x : v) { x = std::exp(x - mx); sum += x; }
    for (float &x : v) x = static_cast<float>(x / sum);
}

// 把可能含非法 UTF-8 的字节串转 jstring（与上游同款容错转换）
jstring bytesToJString(JNIEnv *env, const char *bytes, size_t len) {
    std::u16string out;
    out.reserve(len);
    for (size_t i = 0; i < len; ) {
        unsigned char c = static_cast<unsigned char>(bytes[i]);
        if (c < 0x80) { out.push_back(static_cast<char16_t>(c)); i++; }
        else if ((c >> 5) == 0x6 && i + 1 < len) {
            unsigned char c2 = static_cast<unsigned char>(bytes[i + 1]);
            if ((c2 & 0xC0) == 0x80) { out.push_back(static_cast<char16_t>(((c & 0x1F) << 6) | (c2 & 0x3F))); i += 2; }
            else { out.push_back(0xFFFD); i++; }
        } else if ((c >> 4) == 0xE && i + 2 < len) {
            unsigned char c2 = static_cast<unsigned char>(bytes[i + 1]);
            unsigned char c3 = static_cast<unsigned char>(bytes[i + 2]);
            if ((c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80) {
                out.push_back(static_cast<char16_t>(((c & 0x0F) << 12) | ((c2 & 0x3F) << 6) | (c3 & 0x3F)));
                i += 3;
            } else { out.push_back(0xFFFD); i++; }
        } else if ((c >> 3) == 0x1E && i + 3 < len) {
            unsigned char c2 = static_cast<unsigned char>(bytes[i + 1]);
            unsigned char c3 = static_cast<unsigned char>(bytes[i + 2]);
            unsigned char c4 = static_cast<unsigned char>(bytes[i + 3]);
            if ((c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80 && (c4 & 0xC0) == 0x80) {
                uint32_t cp = ((c & 0x07) << 18) | ((c2 & 0x3F) << 12) | ((c3 & 0x3F) << 6) | (c4 & 0x3F);
                cp -= 0x10000;
                out.push_back(static_cast<char16_t>(0xD800 + (cp >> 10)));
                out.push_back(static_cast<char16_t>(0xDC00 + (cp & 0x3FF)));
                i += 4;
            } else { out.push_back(0xFFFD); i++; }
        } else { out.push_back(0xFFFD); i++; }
    }
    return env->NewString(reinterpret_cast<const jchar *>(out.data()), static_cast<jsize>(out.size()));
}

} // namespace

extern "C" {

JNIEXPORT void JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_backendInit(JNIEnv *, jclass) {
    const isa_caps *ic = isa_get();
    const cpu_info *ci = cpuinfo_get();
    isa_dump(ic);
    cpuinfo_dump(ci);
    LOGI("hymt2 backend init: neon=%d dotprod=%d i8mm=%d, cores=%d big=%d "
         "threads=%d perf_mask=0x%x",
         ic->neon, ic->dotprod, ic->i8mm, ci->n_cores, ci->n_big,
         ci->recommended_threads, (unsigned)ci->big_mask);
}

JNIEXPORT void JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_backendFree(JNIEnv *, jclass) {
    LOGI("hymt2 backend free");
}

JNIEXPORT jlong JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_load(
        JNIEnv *env, jclass, jstring jpath, jint n_ctx, jint n_gpu_layers,
        jint n_threads, jint n_batch) {
    const char *path = env->GetStringUTFChars(jpath, nullptr);
    if (!path) return 0;

    ModelState *s = new ModelState();
    s->n_ctx   = n_ctx;
    s->n_batch = n_batch > 0 ? n_batch : 512;

    // n_gpu_layers 在本引擎里无效（纯 CPU + NEON），记录一下便于排查
    LOGI("load: path=%s ctx=%d gpu_req=%d threads_req=%d", path, n_ctx, n_gpu_layers, n_threads);

    if (gguf_open(&s->g, path) != 0) {
        LOGE("gguf_open failed: %s", path);
        env->ReleaseStringUTFChars(jpath, path);
        delete s; return 0;
    }
    s->opened = true;

    if (tok_init(&s->tok, &s->g) != 0) {
        LOGE("tok_init failed");
        gguf_close(&s->g);
        env->ReleaseStringUTFChars(jpath, path);
        delete s; return 0;
    }

    // 线程数：显式传入 > 0 就用它，否则用拓扑推荐值
    if (n_threads > 0) matvec_set_nthreads(n_threads);

    if (model_load(&s->m, &s->g, s->n_ctx) != 0) {
        LOGE("model_load failed");
        tok_free(&s->tok);
        gguf_close(&s->g);
        env->ReleaseStringUTFChars(jpath, path);
        delete s; return 0;
    }

    env->ReleaseStringUTFChars(jpath, path);

    s->logits = static_cast<float *>(malloc(sizeof(float) * s->m.n_vocab));
    if (!s->logits) {
        LOGE("logits alloc failed");
        model_free(&s->m); tok_free(&s->tok); gguf_close(&s->g);
        delete s; return 0;
    }

    {
        char al[64] = "";
        cpu_allowed_list(al, (int)sizeof(al));
        LOGI("model loaded: layers=%d embd=%d vocab=%d ctx=%d threads=%d "
             "allowed_cpus=%d [%s] perf_mask=0x%x",
             s->m.n_layer, s->m.n_embd, s->m.n_vocab, s->m.n_ctx, matvec_nthreads(),
             cpu_allowed_count(), al, (unsigned)cpu_compute_mask());
    }
    return reinterpret_cast<jlong>(s);
}

JNIEXPORT void JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_unload(JNIEnv *, jclass, jlong handle) {
    ModelState *s = getState(handle);
    if (!s) return;
    if (s->logits) free(s->logits);
    if (s->opened) {
        model_free(&s->m);
        tok_free(&s->tok);
        gguf_close(&s->g);
    }
    delete s;
    LOGI("model unloaded");
}

JNIEXPORT jstring JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_getChatTemplate(JNIEnv *env, jclass, jlong handle) {
    ModelState *s = getState(handle);
    if (!s || !s->opened) return nullptr;
    // 直接从 GGUF 元数据读原始 chat template
    const char *tpl = gguf_get_str(&s->g, "tokenizer.chat_template");
    if (!tpl) return nullptr;
    return bytesToJString(env, tpl, strlen(tpl));
}

JNIEXPORT jintArray JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_tokenize(
        JNIEnv *env, jclass, jlong handle, jstring jtext) {
    ModelState *s = getState(handle);
    if (!s || !s->opened) return nullptr;

    const char *text = env->GetStringUTFChars(jtext, nullptr);
    if (!text) return nullptr;

    int *ids = nullptr;
    int n = tok_encode(&s->tok, text, &ids);   // 已含特殊 token 切分
    env->ReleaseStringUTFChars(jtext, text);

    jintArray out = env->NewIntArray(n > 0 ? n : 0);
    if (n > 0 && out) env->SetIntArrayRegion(out, 0, n, reinterpret_cast<jint *>(ids));
    free(ids);
    return out;
}

JNIEXPORT jint JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_eval(JNIEnv *env, jclass, jlong handle, jintArray jtokens) {
    ModelState *s = getState(handle);
    if (!s || !s->opened) return -1;

    jsize n = env->GetArrayLength(jtokens);
    if (n == 0) return 0;

    std::vector<int> toks(n);
    env->GetIntArrayRegion(jtokens, 0, n, reinterpret_cast<jint *>(toks.data()));

    // 只累积，真正前向在 sample 里做
    for (int t : toks) s->pending.push_back(t);
    return 0;
}

JNIEXPORT jint JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_sample(
        JNIEnv *, jclass, jlong handle,
        jfloat temperature, jint top_k, jfloat top_p,
        jfloat repeat_penalty, jint repeat_last_n) {
    ModelState *s = getState(handle);
    if (!s || !s->opened || s->pending.empty()) return -1;

    const int n_vocab = s->m.n_vocab;

    // 检查上下文是否够用
    if (s->n_past + (int)s->pending.size() >= s->m.n_ctx) {
        LOGE("context full: n_past=%d pending=%zu n_ctx=%d",
             s->n_past, s->pending.size(), s->m.n_ctx);
        return -1;
    }

    // 真正前向：从 n_past 位置开始处理 pending 全部 token
    float *lg = model_forward(&s->m, s->pending.data(), (int)s->pending.size(), s->n_past);
    if (!lg) {
        LOGE("model_forward returned null");
        return -1;
    }
    // lg 指向 model 内部缓冲（m.logits），生命周期到 unload，不可 free
    memcpy(s->logits, lg, sizeof(float) * n_vocab);

    s->n_past += (int)s->pending.size();
    for (int t : s->pending) s->history.push_back(t);
    s->pending.clear();

    std::vector<float> L(s->logits, s->logits + n_vocab);

    // 重复惩罚
    if (repeat_penalty != 1.0f && !s->history.empty()) {
        int lookback = std::min(repeat_last_n, (int)s->history.size());
        for (int i = 1; i <= lookback; i++) {
            int t = s->history[s->history.size() - i];
            if (t >= 0 && t < n_vocab) {
                if (L[t] > 0) L[t] /= repeat_penalty;
                else          L[t] *= repeat_penalty;
            }
        }
    }

    if (temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < n_vocab; i++) if (L[i] > L[best]) best = i;
        return best;
    }

    for (float &x : L) x /= temperature;

    if (top_k > 0 && top_k < n_vocab) {
        std::vector<std::pair<float,int>> sorted(n_vocab);
        for (int i = 0; i < n_vocab; i++) sorted[i] = {L[i], i};
        std::partial_sort(sorted.begin(), sorted.begin() + top_k, sorted.end(),
            [](const std::pair<float,int>&a, const std::pair<float,int>&b){ return a.first > b.first; });
        float cutoff = sorted[top_k - 1].first;
        for (int i = 0; i < n_vocab; i++) if (L[i] < cutoff) L[i] = -1e30f;
    }

    softmax(L);

    if (top_p > 0.0f && top_p < 1.0f) {
        std::vector<std::pair<float,int>> sorted(n_vocab);
        for (int i = 0; i < n_vocab; i++) sorted[i] = {L[i], i};
        std::sort(sorted.begin(), sorted.end(),
            [](const std::pair<float,int>&a, const std::pair<float,int>&b){ return a.first > b.first; });
        double cum = 0.0; float cutoff = 0.0f;
        for (int i = 0; i < n_vocab; i++) {
            cum += sorted[i].first;
            if (cum >= top_p) { cutoff = sorted[i].first; break; }
        }
        double keep = 0.0;
        for (int i = 0; i < n_vocab; i++) {
            if (L[i] < cutoff) L[i] = 0.0f; else keep += L[i];
        }
        if (keep > 0.0) for (int i = 0; i < n_vocab; i++) if (L[i] > 0.0f) L[i] = (float)(L[i] / keep);
    }

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng());
    double acc = 0.0;
    for (int i = 0; i < n_vocab; i++) {
        acc += L[i];
        if (r < acc) return i;
    }
    int best = 0;
    for (int i = 1; i < n_vocab; i++) if (L[i] > L[best]) best = i;
    return best;
}

JNIEXPORT jstring JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_tokenToPiece(
        JNIEnv *env, jclass, jlong handle, jint token) {
    ModelState *s = getState(handle);
    if (!s || !s->opened) return nullptr;

    char buf[1024];
    int n = tok_decode_token(&s->tok, token, buf, (int)sizeof(buf) - 1);
    if (n <= 0) return nullptr;   // 特殊 token 不输出（tok_decode_token 已跳过 type 3/4）
    return bytesToJString(env, buf, static_cast<size_t>(n));
}

JNIEXPORT jint JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_eosToken(JNIEnv *, jclass, jlong handle) {
    ModelState *s = getState(handle);
    if (!s || !s->opened) return -1;
    return (jint)s->tok.eos;
}

JNIEXPORT jint JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_bosToken(JNIEnv *, jclass, jlong handle) {
    ModelState *s = getState(handle);
    if (!s || !s->opened) return -1;
    return (jint)s->tok.bos;
}

JNIEXPORT jint JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_contextLength(JNIEnv *, jclass, jlong handle) {
    ModelState *s = getState(handle);
    if (!s) return -1;
    return (jint)s->n_ctx;
}

JNIEXPORT void JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_clear(JNIEnv *, jclass, jlong handle) {
    ModelState *s = getState(handle);
    if (!s || !s->opened) return;
    s->pending.clear();
    s->history.clear();
    s->n_past = 0;
    s->m.n_past = 0;
    LOGI("session cleared");
}

} // extern "C"
