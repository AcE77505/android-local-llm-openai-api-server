package com.aibendi.llm.core.model

import android.content.Context
import android.net.Uri
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

/** A GGUF model file discovered on disk. */
data class ModelInfo(
    val name: String,
    val path: String,
    val sizeBytes: Long,
) {
    val sizeLabel: String
        get() {
            val gb = sizeBytes / 1024.0 / 1024.0 / 1024.0
            return if (gb >= 1.0) "%.2f GB".format(gb) else "%.0f MB".format(sizeBytes / 1024.0 / 1024.0)
        }
}

/** Handles discovery, import, and deletion of GGUF models on disk. */
class ModelManager(private val context: Context) {

    fun modelsDir(): File = File(context.filesDir, "models").apply { mkdirs() }

    suspend fun listModels(): List<ModelInfo> = withContext(Dispatchers.IO) {
        modelsDir().listFiles { f -> f.isFile && f.name.endsWith(".gguf") }
            ?.sortedByDescending { it.lastModified() }
            ?.map { ModelInfo(it.name, it.absolutePath, it.length()) }
            ?: emptyList()
    }

    /** Copy a user-picked .gguf (from SAF) into the models directory. */
    suspend fun importModel(uri: Uri, displayName: String): Result<ModelInfo> =
        withContext(Dispatchers.IO) {
            runCatching {
                val safeName = displayName.ifBlank { "imported-${System.currentTimeMillis()}.gguf" }
                val name = if (safeName.endsWith(".gguf")) safeName else "$safeName.gguf"
                val dest = File(modelsDir(), name)
                context.contentResolver.openInputStream(uri)?.use { input ->
                    dest.outputStream().use { output -> input.copyTo(output) }
                } ?: throw IllegalStateException("无法读取所选文件")
                ModelInfo(dest.name, dest.absolutePath, dest.length())
            }
        }

    fun deleteModel(path: String): Boolean {
        return try {
            File(path).takeIf { it.exists() }?.delete() ?: false
        } catch (_: Exception) {
            false
        }
    }
}
