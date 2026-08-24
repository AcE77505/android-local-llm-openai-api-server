package com.aibendi.llm.core.inference

/**
 * Native method declarations matching `llama_bridge.cpp`.
 *
 * The bridge exposes a minimal streaming interface: load a model, tokenize a
 * prompt, decode it, then sample tokens one at a time. Sampling is done in
 * native code (top-k/top-p/temperature/repeat-penalty).
 */
object LlamaBridge {

    init {
        System.loadLibrary("llama_bridge")
    }

    /** Initialize the llama backend. Call once per process. */
    external fun backendInit()

    /** Free the llama backend. */
    external fun backendFree()

    /**
     * Load a GGUF model and create a context. Returns an opaque handle (>0) or
     * 0 on failure.
     *
     * @param nGpuLayers number of layers offloaded to GPU (0 = CPU only)
     * @param nThreads   CPU thread count
     * @param nBatch     prompt decode batch size
     */
    external fun load(
        modelPath: String,
        nCtx: Int,
        nGpuLayers: Int,
        nThreads: Int,
        nBatch: Int,
    ): Long

    external fun unload(handle: Long)

    /** Raw chat template embedded in the model metadata (e.g. "tokenizer.chat_template"). */
    external fun getChatTemplate(handle: Long): String?

    external fun tokenize(handle: Long, text: String): IntArray

    /** Decode a sequence of tokens into the KV cache. Returns 0 on success, -1 on error. */
    external fun eval(handle: Long, tokens: IntArray): Int

    /** Sample the next token from the last decode. Returns -1 on error. */
    external fun sample(
        handle: Long,
        temperature: Float,
        topK: Int,
        topP: Float,
        repeatPenalty: Float,
        repeatLastN: Int,
    ): Int

    /** Render a token back to text (raw piece, special tokens suppressed). */
    external fun tokenToPiece(handle: Long, token: Int): String?

    external fun eosToken(handle: Long): Int
    external fun bosToken(handle: Long): Int
    external fun contextLength(handle: Long): Int

    /** Clear the KV cache and history (start a fresh conversation). */
    external fun clear(handle: Long)
}
