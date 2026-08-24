// JNI bridge between Kotlin (com.aibendi.llm.core.inference.LlamaBridge) and
// llama.cpp. Implements a minimal, robust streaming text-completion interface:
//
//   load() -> handle
//   tokenize(handle, text) -> int[]
//   eval(handle, tokens) -> 0/-1
//   sample(handle, temp, topK, topP, repeatPenalty, repeatLastN) -> token
//   tokenToPiece(handle, token) -> string
//
// Sampling (temperature/top-k/top-p/repeat-penalty) is implemented manually on
// top of llama_get_logits() to avoid depending on the frequently-changing
// llama_sampler API surface.
//
// NOTE: llama.cpp's C API changes between releases. This file targets a
// relatively recent version (llama.h with llama_tokenize returning int32_t,
// llama_token_to_piece taking an int32_t lstrip). See README for the pinned
// commit.

#include <jni.h>
#include <android/log.h>

#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>

#include "llama.h"

#define LOG_TAG "LlamaBridge"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

struct ModelState {
    llama_model*   model = nullptr;
    const llama_vocab* vocab = nullptr;   // master API: vocab is decoupled from model
    llama_context* ctx   = nullptr;
    llama_batch    batch = {};
    int            n_ctx  = 0;
    int            n_batch = 512;
    int            n_past = 0;              // current KV-cache position
    std::vector<llama_token> history;        // decoded tokens (for repeat penalty)
};

std::mt19937_64& rng() {
    static std::mt19937_64 gen(std::random_device{}());
    return gen;
}

inline ModelState* getState(jlong handle) {
    return reinterpret_cast<ModelState*>(static_cast<intptr_t>(handle));
}

// Softmax over a logits vector in-place.
void softmax(std::vector<float>& v) {
    float max = -1e30f;
    for (float x : v) max = std::max(max, x);
    double sum = 0.0;
    for (float& x : v) { x = std::exp(x - max); sum += x; }
    for (float& x : v) x = static_cast<float>(x / sum);
}

// Convert raw (possibly invalid) UTF-8 bytes into a jstring. llama.cpp token
// pieces can contain half-decoded multibyte sequences or byte-fallback tokens,
// so NewStringUTF (which requires valid Modified UTF-8) would abort the VM.
// Invalid bytes are replaced with U+FFFD, mirroring Java's decoder behavior.
jstring bytesToJString(JNIEnv* env, const char* bytes, size_t len) {
    std::u16string out;
    out.reserve(len);
    for (size_t i = 0; i < len; ) {
        unsigned char c = static_cast<unsigned char>(bytes[i]);
        if (c < 0x80) {
            out.push_back(static_cast<char16_t>(c));
            i++;
        } else if ((c >> 5) == 0x6 && i + 1 < len) {          // 110xxxxx
            unsigned char c2 = static_cast<unsigned char>(bytes[i + 1]);
            if ((c2 & 0xC0) == 0x80) {
                out.push_back(static_cast<char16_t>(((c & 0x1F) << 6) | (c2 & 0x3F)));
                i += 2;
            } else { out.push_back(0xFFFD); i++; }
        } else if ((c >> 4) == 0xE && i + 2 < len) {          // 1110xxxx
            unsigned char c2 = static_cast<unsigned char>(bytes[i + 1]);
            unsigned char c3 = static_cast<unsigned char>(bytes[i + 2]);
            if ((c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80) {
                out.push_back(static_cast<char16_t>(((c & 0x0F) << 12) | ((c2 & 0x3F) << 6) | (c3 & 0x3F)));
                i += 3;
            } else { out.push_back(0xFFFD); i++; }
        } else if ((c >> 3) == 0x1E && i + 3 < len) {         // 11110xxx -> surrogate pair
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
        } else {
            out.push_back(0xFFFD);
            i++;
        }
    }
    return env->NewString(reinterpret_cast<const jchar*>(out.data()), static_cast<jsize>(out.size()));
}

} // namespace

extern "C" {

JNIEXPORT void JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_backendInit(JNIEnv*, jclass) {
    llama_backend_init();
    LOGI("llama backend initialized");
}

JNIEXPORT void JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_backendFree(JNIEnv*, jclass) {
    llama_backend_free();
}

JNIEXPORT jlong JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_load(
        JNIEnv* env, jclass,
        jstring jpath, jint n_ctx, jint n_gpu_layers, jint n_threads, jint n_batch) {
    const char* path = env->GetStringUTFChars(jpath, nullptr);
    if (!path) return 0;

    ModelState* s = new ModelState();
    s->n_ctx = n_ctx;
    s->n_batch = n_batch > 0 ? n_batch : 512;

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    // Keep the model mmap'd; avoids a large heap copy and speeds load on flash.
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;

    s->model = llama_load_model_from_file(path, mparams);
    env->ReleaseStringUTFChars(jpath, path);
    if (!s->model) {
        LOGE("failed to load model: %s", path);
        delete s;
        return 0;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = s->n_batch;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;

    s->ctx = llama_new_context_with_model(s->model, cparams);
    if (!s->ctx) {
        LOGE("failed to create context");
        llama_free_model(s->model);
        delete s;
        return 0;
    }

    s->vocab = llama_model_get_vocab(s->model);
    s->batch = llama_batch_init(s->n_batch, 0, 1);
    LOGI("model loaded: ctx=%d batch=%d threads=%d gpu=%d", n_ctx, s->n_batch, n_threads, n_gpu_layers);
    return reinterpret_cast<jlong>(s);
}

JNIEXPORT void JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_unload(JNIEnv*, jclass, jlong handle) {
    ModelState* s = getState(handle);
    if (!s) return;
    if (s->batch.token != nullptr) llama_batch_free(s->batch);
    if (s->ctx) llama_free(s->ctx);
    if (s->model) llama_free_model(s->model);
    delete s;
    LOGI("model unloaded");
}

JNIEXPORT jstring JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_getChatTemplate(JNIEnv* env, jclass, jlong handle) {
    ModelState* s = getState(handle);
    if (!s || !s->model) return nullptr;
    char buf[16384];
    int32_t n = llama_model_meta_val_str(s->model, "tokenizer.chat_template", buf, sizeof(buf));
    if (n <= 0) return nullptr;
    return bytesToJString(env, buf, static_cast<size_t>(n));
}

JNIEXPORT jintArray JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_tokenize(JNIEnv* env, jclass, jlong handle, jstring jtext) {
    ModelState* s = getState(handle);
    if (!s || !s->model) return nullptr;

    const char* text = env->GetStringUTFChars(jtext, nullptr);
    if (!text) return nullptr;
    int32_t len = static_cast<int32_t>(strlen(text));

    // First pass: count tokens. Newer llama.cpp returns the (negative) number
    // of tokens that would be produced when the buffer is too small.
    // parse_special=true: chat templates use special tokens like <|im_start|>;
    // without parsing them the model sees plain text and produces gibberish.
    int32_t n = llama_tokenize(s->vocab, text, len, nullptr, 0, true, true);
    if (n == INT32_MIN) {
        env->ReleaseStringUTFChars(jtext, text);
        return nullptr;
    }
    int32_t need = n < 0 ? -n : n;
    if (need == 0) {
        env->ReleaseStringUTFChars(jtext, text);
        return env->NewIntArray(0);
    }

    std::vector<llama_token> tokens(need);
    n = llama_tokenize(s->vocab, text, len, tokens.data(), need, true, true);
    env->ReleaseStringUTFChars(jtext, text);

    if (n < 0) return nullptr;
    jintArray out = env->NewIntArray(n);
    env->SetIntArrayRegion(out, 0, n, reinterpret_cast<jint*>(tokens.data()));
    return out;
}

JNIEXPORT jint JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_eval(JNIEnv* env, jclass, jlong handle, jintArray jtokens) {
    ModelState* s = getState(handle);
    if (!s || !s->ctx) return -1;

    jsize n = env->GetArrayLength(jtokens);
    if (n == 0) return 0;
    std::vector<llama_token> tokens(n);
    env->GetIntArrayRegion(jtokens, 0, n, reinterpret_cast<jint*>(tokens.data()));

    size_t processed = 0;
    while (processed < (size_t)n) {
        size_t chunk = std::min((size_t)s->n_batch, (size_t)n - processed);
        // llama_batch_add/llama_batch_clear were removed in newer llama.cpp;
        // fill the batch fields manually (n_seq_max == 1 from llama_batch_init).
        s->batch.n_tokens = 0;
        for (size_t i = 0; i < chunk; i++) {
            s->batch.token[s->batch.n_tokens]     = tokens[processed + i];
            s->batch.pos[s->batch.n_tokens]       = s->n_past + static_cast<int>(i);
            s->batch.n_seq_id[s->batch.n_tokens]  = 1;
            s->batch.seq_id[s->batch.n_tokens][0] = 0;
            // Request logits only for the last token of the whole input; that is
            // what sample() reads via llama_get_logits. With logits all zero,
            // decode produces no output logits and sampling reads garbage.
            s->batch.logits[s->batch.n_tokens]    = (processed + i == (size_t)n - 1) ? 1 : 0;
            s->batch.n_tokens++;
        }
        if (llama_decode(s->ctx, s->batch) != 0) {
            LOGE("llama_decode failed");
            return -1;
        }
        s->n_past += static_cast<int>(chunk);
        processed += chunk;
    }

    // Append to history for repeat penalty (capped to avoid unbounded growth).
    for (llama_token t : tokens) s->history.push_back(t);
    if (s->history.size() > 4096) {
        s->history.erase(s->history.begin(), s->history.begin() + (s->history.size() - 4096));
    }
    return 0;
}

JNIEXPORT jint JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_sample(
        JNIEnv*, jclass, jlong handle,
        jfloat temperature, jint top_k, jfloat top_p, jfloat repeat_penalty, jint repeat_last_n) {
    ModelState* s = getState(handle);
    if (!s || !s->ctx || !s->vocab) return -1;

    int n_vocab = llama_vocab_n_tokens(s->vocab);
    float* logits = llama_get_logits(s->ctx);
    std::vector<float> L(logits, logits + n_vocab);

    // Repeat penalty (look back at most repeat_last_n tokens).
    if (repeat_penalty != 1.0f && !s->history.empty()) {
        int lookback = std::min(repeat_last_n, (int)s->history.size());
        for (int i = 1; i <= lookback; i++) {
            llama_token t = s->history[s->history.size() - i];
            if (t < n_vocab) {
                if (L[t] > 0) L[t] /= repeat_penalty;
                else           L[t] *= repeat_penalty;
            }
        }
    }

    // Greedy when temperature <= 0.
    if (temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < n_vocab; i++) if (L[i] > L[best]) best = i;
        return best;
    }

    // Temperature scaling happens in logits space.
    for (float& x : L) x /= temperature;

    // Top-k filter in logits space: everything below the k-th largest logit is
    // set to -inf so softmax (below) assigns it ~0 probability. NOTE: we must
    // NOT call softmax on a filtered-but-zeroed vector again, because exp(0)
    // would resurrect every filtered token.
    if (top_k > 0 && top_k < n_vocab) {
        std::vector<std::pair<float,int>> sorted(n_vocab);
        for (int i = 0; i < n_vocab; i++) sorted[i] = {L[i], i};
        std::partial_sort(sorted.begin(), sorted.begin() + top_k, sorted.end(),
            [](const std::pair<float,int>& a, const std::pair<float,int>& b){ return a.first > b.first; });
        float cutoff = sorted[top_k - 1].first;
        for (int i = 0; i < n_vocab; i++) if (L[i] < cutoff) L[i] = -1e30f;
    }

    // Single softmax over the (possibly top-k filtered) logits.
    softmax(L);

    // Top-p (nucleus) filter in probability space; renormalize survivors only.
    if (top_p > 0.0f && top_p < 1.0f) {
        std::vector<std::pair<float,int>> sorted(n_vocab);
        for (int i = 0; i < n_vocab; i++) sorted[i] = {L[i], i};
        std::sort(sorted.begin(), sorted.end(),
            [](const std::pair<float,int>& a, const std::pair<float,int>& b){ return a.first > b.first; });
        double cum = 0.0;
        float cutoff = 0.0f;
        for (int i = 0; i < n_vocab; i++) {
            cum += sorted[i].first;
            if (cum >= top_p) { cutoff = sorted[i].first; break; }
        }
        double keep_sum = 0.0;
        for (int i = 0; i < n_vocab; i++) {
            if (L[i] < cutoff) L[i] = 0.0f;
            else keep_sum += L[i];
        }
        if (keep_sum > 0.0) {
            for (int i = 0; i < n_vocab; i++) if (L[i] > 0.0f) L[i] = static_cast<float>(L[i] / keep_sum);
        }
    }

    // Multinomial sample.
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng());
    double cum = 0.0;
    for (int i = 0; i < n_vocab; i++) {
        cum += L[i];
        if (r < cum) return i;
    }
    // Fallback: highest probability.
    int best = 0;
    for (int i = 1; i < n_vocab; i++) if (L[i] > L[best]) best = i;
    return best;
}

JNIEXPORT jstring JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_tokenToPiece(JNIEnv* env, jclass, jlong handle, jint token) {
    ModelState* s = getState(handle);
    if (!s || !s->vocab) return nullptr;
    char buf[1024];
    // lstrip=0 (keep raw piece), special=false (skip special tokens' text).
    // The buffer is NOT null-terminated; use the returned byte count and a
    // fault-tolerant converter (pieces may contain invalid UTF-8 sequences).
    int32_t n = llama_token_to_piece(s->vocab, token, buf, sizeof(buf), 0, false);
    if (n <= 0) {
        // Control/special tokens (e.g. DeepSeek-R1's "\u0000\u0000\u0000"
        // chain-of-thought separator) yield no text with special=false. Render
        // them with special=true so the reasoning splitter can see the boundary.
        n = llama_token_to_piece(s->vocab, token, buf, sizeof(buf), 0, true);
    }
    if (n < 0) return nullptr;
    return bytesToJString(env, buf, static_cast<size_t>(n));
}

JNIEXPORT jint JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_eosToken(JNIEnv*, jclass, jlong handle) {
    ModelState* s = getState(handle);
    if (!s || !s->vocab) return -1;
    return (jint)llama_vocab_eos(s->vocab);
}

JNIEXPORT jint JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_bosToken(JNIEnv*, jclass, jlong handle) {
    ModelState* s = getState(handle);
    if (!s || !s->vocab) return -1;
    return (jint)llama_vocab_bos(s->vocab);
}

JNIEXPORT jint JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_contextLength(JNIEnv*, jclass, jlong handle) {
    ModelState* s = getState(handle);
    if (!s) return -1;
    return (jint)s->n_ctx;
}

JNIEXPORT void JNICALL
Java_com_aibendi_llm_core_inference_LlamaBridge_clear(JNIEnv*, jclass, jlong handle) {
    ModelState* s = getState(handle);
    if (!s || !s->ctx) return;
    // Newer llama.cpp dropped llama_kv_cache_clear(); use the memory API instead.
    llama_memory_clear(llama_get_memory(s->ctx), true);
    s->n_past = 0;
    s->history.clear();
}

} // extern "C"
