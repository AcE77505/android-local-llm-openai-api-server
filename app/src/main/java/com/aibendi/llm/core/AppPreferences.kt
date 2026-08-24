package com.aibendi.llm.core

import android.content.Context
import android.content.SharedPreferences
import com.aibendi.llm.core.inference.GenerationConfig
import com.aibendi.llm.core.inference.LoadConfig
import java.security.SecureRandom

/**
 * Persistent settings backed by SharedPreferences: API key, network config,
 * selected model, and generation/load parameters.
 */
class AppPreferences(context: Context) {

    private val sp: SharedPreferences =
        context.getSharedPreferences("aibendi", Context.MODE_PRIVATE)

    // ---- API key ----------------------------------------------------------
    fun apiKey(): String {
        var key = sp.getString(KEY_API, null)
        if (key.isNullOrBlank()) {
            key = generateKey()
            sp.edit().putString(KEY_API, key).apply()
        }
        return key
    }

    fun resetApiKey(): String {
        val key = generateKey()
        sp.edit().putString(KEY_API, key).apply()
        return key
    }

    private fun generateKey(): String {
        val bytes = ByteArray(24)
        SecureRandom().nextBytes(bytes)
        return "sk-" + bytes.joinToString("") { "%02x".format(it.toInt() and 0xff) }
    }

    // ---- Network ----------------------------------------------------------
    var port: Int
        get() = sp.getInt(KEY_PORT, 8080)
        set(value) = sp.edit().putInt(KEY_PORT, value).apply()

    var lanEnabled: Boolean
        get() = sp.getBoolean(KEY_LAN, false)
        set(value) = sp.edit().putBoolean(KEY_LAN, value).apply()

    // ---- Selected model ----------------------------------------------------
    var modelPath: String?
        get() = sp.getString(KEY_MODEL, null)
        set(value) = sp.edit().putString(KEY_MODEL, value).apply()

    // ---- Generation config -------------------------------------------------
    fun generationConfig(): GenerationConfig = GenerationConfig(
        temperature = sp.getFloat(KEY_TEMP, 0.8f),
        topK = sp.getInt(KEY_TOPK, 40),
        topP = sp.getFloat(KEY_TOPP, 0.95f),
        repeatPenalty = sp.getFloat(KEY_REPEAT, 1.1f),
        maxTokens = sp.getInt(KEY_MAXTOK, 512),
    )

    fun saveGenerationConfig(c: GenerationConfig) {
        sp.edit()
            .putFloat(KEY_TEMP, c.temperature)
            .putInt(KEY_TOPK, c.topK)
            .putFloat(KEY_TOPP, c.topP)
            .putFloat(KEY_REPEAT, c.repeatPenalty)
            .putInt(KEY_MAXTOK, c.maxTokens)
            .apply()
    }

    // ---- Load config -------------------------------------------------------
    /** GPU offload layers: -1 = all layers on GPU (Vulkan), 0 = CPU only. */
    var gpuLayers: Int
        get() = sp.getInt(KEY_GPU, 0)
        set(value) = sp.edit().putInt(KEY_GPU, value).apply()

    fun loadConfig(): LoadConfig = LoadConfig(
        nCtx = sp.getInt(KEY_NCTX, 4096),
        nGpuLayers = gpuLayers,
        nThreads = sp.getInt(KEY_THREADS, 4),
        nBatch = sp.getInt(KEY_BATCH, 512),
    )

    fun saveLoadConfig(c: LoadConfig) {
        sp.edit()
            .putInt(KEY_NCTX, c.nCtx)
            .putInt(KEY_GPU, c.nGpuLayers)
            .putInt(KEY_THREADS, c.nThreads)
            .putInt(KEY_BATCH, c.nBatch)
            .apply()
    }

    companion object {
        private const val KEY_API = "api_key"
        private const val KEY_PORT = "port"
        private const val KEY_LAN = "lan_enabled"
        private const val KEY_MODEL = "model_path"
        private const val KEY_TEMP = "temperature"
        private const val KEY_TOPK = "top_k"
        private const val KEY_TOPP = "top_p"
        private const val KEY_REPEAT = "repeat_penalty"
        private const val KEY_MAXTOK = "max_tokens"
        private const val KEY_NCTX = "n_ctx"
        private const val KEY_GPU = "n_gpu_layers"
        private const val KEY_THREADS = "n_threads"
        private const val KEY_BATCH = "n_batch"
    }
}
