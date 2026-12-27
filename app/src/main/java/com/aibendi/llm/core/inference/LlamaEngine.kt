package com.aibendi.llm.core.inference

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import com.aibendi.llm.core.log.LogSink

/** Incremental token -> text assembler that handles both byte-BPE (leading
 *  space) and SentencePiece (▁) vocab conventions. */
class StreamingDetokenizer {
    private val sb = StringBuilder()
    private var started = false

    /** Feed one raw token piece; returns the normalized delta to emit. */
    fun feed(piece: String): String {
        var p = piece.replace('\u2581', ' ')
        if (!started) {
            p = p.trimStart(' ')
            if (p.isEmpty()) return ""
            started = true
            sb.append(p)
            return p
        }
        sb.append(p)
        return p
    }

    fun text(): String = sb.toString()
}

class InferenceException(message: String) : Exception(message)

/**
 * Kotlin driver over [LlamaBridge]. Owns one loaded model and serializes
 * generation so the local HTTP server never runs two decodes concurrently on
 * the same context.
 */
class LlamaEngine {
    private val mutex = Mutex()
    private var handle: Long = 0

    var isLoaded: Boolean = false
        private set

    /** Raw chat template read from the model, if any. */
    var chatTemplate: String? = null
        private set

    fun load(modelPath: String, cfg: LoadConfig): Result<Unit> {
        if (isLoaded) unload()
        LogSink.i("LlamaEngine", "load: path=$modelPath ctx=${cfg.nCtx} gpu=${cfg.nGpuLayers} threads=${cfg.nThreads} batch=${cfg.nBatch}")
        val t0 = System.currentTimeMillis()
        val h = LlamaBridge.load(modelPath, cfg.nCtx, cfg.nGpuLayers, cfg.nThreads, cfg.nBatch)
        if (h == 0L) {
            LogSink.e("LlamaEngine", "模型加载失败 path=$modelPath")
            return Result.failure(InferenceException("模型加载失败，请确认是有效的 GGUF 文件且内存足够"))
        }
        handle = h
        chatTemplate = LlamaBridge.getChatTemplate(h)
        isLoaded = true
        LogSink.i("LlamaEngine", "模型加载成功 耗时=${System.currentTimeMillis() - t0}ms ctx=${LlamaBridge.contextLength(h)}")
        return Result.success(Unit)
    }

    fun unload() {
        if (handle != 0L) {
            LogSink.i("LlamaEngine", "unload")
            LlamaBridge.unload(handle)
            handle = 0
        }
        isLoaded = false
        chatTemplate = null
    }

    /** Reset conversation state (KV cache + sampling history). */
    fun clearSession() {
        if (handle != 0L) LlamaBridge.clear(handle)
    }

    fun contextLength(): Int =
        if (handle != 0L) LlamaBridge.contextLength(handle) else 0

    /** Approximate token count for [text] using the loaded model's tokenizer. */
    fun countTokens(text: String): Int =
        if (handle != 0L) LlamaBridge.tokenize(handle, text).size else 0

    /**
     * Generate text for [prompt], streaming detokenized deltas to [onToken].
     * [shouldStop] receives the full generated text so far each step; returning
     * true ends generation early (e.g. for OpenAI "stop" sequences). Returns the
     * full generated text. Thread-safe: only one generation runs at a time.
     */
    suspend fun generate(
        prompt: String,
        cfg: GenerationConfig,
        onToken: (String) -> Unit = {},
        shouldStop: (String) -> Boolean = { false },
    ): String = mutex.withLock {
        withContext(Dispatchers.Default) {
            if (!isLoaded) throw InferenceException("未加载模型")
            if (prompt.isEmpty()) return@withContext ""

            val t0 = System.currentTimeMillis()
            val tokens = LlamaBridge.tokenize(handle, prompt)
            LogSink.i("LlamaEngine", "generate: prompt_tokens=${tokens.size} maxTokens=${cfg.maxTokens} temp=${cfg.temperature}")
            if (tokens.isEmpty()) {
                LogSink.w("LlamaEngine", "tokenize 结果为空")
                return@withContext ""
            }
            if (LlamaBridge.eval(handle, tokens) != 0) {
                LogSink.e("LlamaEngine", "eval(prompt) 失败")
                throw InferenceException("推理失败：KV cache 解码出错")
            }

            val eos = LlamaBridge.eosToken(handle)
            val detok = StreamingDetokenizer()
            var count = 0
            // Hard timeout so a slow reasoning model can never hog the engine
            // (and every later request) forever on a weak device.
            val deadline = System.currentTimeMillis() + 600_000L
            while (count < cfg.maxTokens && System.currentTimeMillis() < deadline) {
                val token = LlamaBridge.sample(
                    handle, cfg.temperature, cfg.topK, cfg.topP,
                    cfg.repeatPenalty, cfg.repeatLastN,
                )
                if (token < 0) break
                if (token == eos) break
                val piece = LlamaBridge.tokenToPiece(handle, token) ?: ""
                val delta = detok.feed(piece)
                if (delta.isNotEmpty()) onToken(delta)
                if (shouldStop(detok.text())) break
                if (LlamaBridge.eval(handle, intArrayOf(token)) != 0) break
                count++
            }
            val out = detok.text()
            LogSink.i("LlamaEngine",
                "generate 完成: out_tokens=$count 耗时=${System.currentTimeMillis() - t0}ms 字符数=${out.length}")
            out
        }
    }
}
