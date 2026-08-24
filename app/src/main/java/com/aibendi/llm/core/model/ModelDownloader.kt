package com.aibendi.llm.core.model

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.io.IOException
import java.net.ConnectException
import java.net.SocketTimeoutException
import java.util.concurrent.TimeUnit

/** A curated "one-click" model to download. */
data class PresetModel(
    val id: String,
    val displayName: String,
    val repo: String,
    val filename: String,
    val approxSizeMB: Int,
    val minRamGB: Int,
    /** True if the repo is mirrored on ModelScope (modelscope.cn), which is
     *  reachable from mainland networks where huggingface.co is not. */
    val modelscopeFirst: Boolean = false,
) {
    /** Candidate URLs tried in order until one succeeds. */
    val downloadUrls: List<String>
        get() = buildList {
            if (modelscopeFirst) {
                add("https://modelscope.cn/models/$repo/resolve/master/$filename")
            }
            add("https://huggingface.co/$repo/resolve/main/$filename")
            add("https://hf-mirror.com/$repo/resolve/main/$filename")
        }
}

object ModelCatalog {
    /** Ordered by RAM requirement — users pick the largest their phone can fit. */
    val presets = listOf(
        PresetModel("r1distill15b", "DeepSeek-R1-Distill-1.5B（深度思考）", "unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF",
            "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf", 1100, 3, modelscopeFirst = true),
        PresetModel("qwen1.5b", "Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
            "qwen2.5-1.5b-instruct-q4_k_m.gguf", 1100, 3, modelscopeFirst = true),
        PresetModel("gemma2b", "Gemma-2-2B-it", "bartowski/gemma-2-2b-it-GGUF",
            "gemma-2-2b-it-Q4_K_M.gguf", 1600, 3, modelscopeFirst = true),
        PresetModel("qwen3b", "Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct-GGUF",
            "qwen2.5-3b-instruct-q4_k_m.gguf", 2100, 4, modelscopeFirst = true),
        PresetModel("llama3b", "Llama-3.2-3B-Instruct", "bartowski/Llama-3.2-3B-Instruct-GGUF",
            "Llama-3.2-3B-Instruct-Q4_K_M.gguf", 2000, 4, modelscopeFirst = true),
        PresetModel("phi3.5", "Phi-3.5-mini-instruct", "bartowski/Phi-3.5-mini-instruct-GGUF",
            "Phi-3.5-mini-instruct-Q4_K_M.gguf", 2400, 4, modelscopeFirst = true),
        PresetModel("qwen7b", "Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-7B-Instruct-GGUF",
            "qwen2.5-7b-instruct-q4_k_m.gguf", 4700, 8),
        PresetModel("llama8b", "Llama-3.1-8B-Instruct", "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
            "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf", 4900, 8, modelscopeFirst = true),
    )
}

/** Downloads GGUF models (with mirror fallback) and reports progress. */
class ModelDownloader(
    private val client: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(30, TimeUnit.SECONDS)
        .readTimeout(180, TimeUnit.SECONDS)
        .build(),
    private val modelsDir: File,
) {
    class DownloadException(message: String, cause: Throwable? = null) : Exception(message, cause)

    /** Try [urls] in order; on network failure fall back to the next mirror. */
    suspend fun download(urls: List<String>, filename: String, onProgress: (Float) -> Unit = {}): Result<File> =
        withContext(Dispatchers.IO) {
            if (urls.isEmpty()) return@withContext Result.failure(DownloadException("没有可用的下载地址"))
            var lastError: Throwable? = null
            for (url in urls) {
                val r = tryDownload(url, filename, onProgress)
                if (r.isSuccess) return@withContext r
                lastError = r.exceptionOrNull()
            }
            Result.failure(lastError ?: DownloadException("下载失败"))
        }

    private fun tryDownload(url: String, filename: String, onProgress: (Float) -> Unit): Result<File> =
        runCatching {
            if (!url.startsWith("https://")) throw DownloadException("仅支持 HTTPS 下载地址")
            val request = Request.Builder().url(url).build()
            client.newCall(request).execute().use { response ->
                if (!response.isSuccessful) {
                    throw DownloadException("下载失败：HTTP ${response.code}（$url）")
                }
                val body = response.body ?: throw DownloadException("空响应体")
                val total = body.contentLength()
                val dest = File(modelsDir, filename)
                val tmp = File(modelsDir, "$filename.part")
                var downloaded = 0L
                body.byteStream().use { input ->
                    tmp.outputStream().use { output ->
                        val buf = ByteArray(64 * 1024)
                        while (true) {
                            val n = input.read(buf)
                            if (n < 0) break
                            output.write(buf, 0, n)
                            downloaded += n
                            if (total > 0) onProgress(downloaded.toFloat() / total)
                        }
                    }
                }
                if (!tmp.renameTo(dest)) {
                    tmp.copyTo(dest, overwrite = true)
                    tmp.delete()
                }
                dest
            }
        }.recoverCatching { e ->
            tmpCleanup(modelsDir, filename)
            when (e) {
                is ConnectException, is SocketTimeoutException ->
                    throw DownloadException("无法连接下载服务器（网络不通或需代理），已尝试镜像源", e)
                is DownloadException -> throw e
                else -> throw DownloadException("下载失败：${e.message}", e)
            }
        }

    private fun tmpCleanup(modelsDir: File, filename: String) {
        runCatching { File(modelsDir, "$filename.part").delete() }
    }
}
