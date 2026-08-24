package com.aibendi.llm.ui

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.aibendi.llm.core.AppPreferences
import com.aibendi.llm.core.model.ModelCatalog
import com.aibendi.llm.core.model.ModelDownloader
import com.aibendi.llm.core.model.ModelInfo
import com.aibendi.llm.core.model.ModelManager
import com.aibendi.llm.core.model.PresetModel
import com.aibendi.llm.core.network.NetworkUtils
import com.aibendi.llm.core.service.LlmForegroundService
import com.aibendi.llm.core.service.ServerState
import com.aibendi.llm.core.service.ServerStateHolder
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

data class DownloadStatus(val name: String, val progress: Float)

class MainViewModel(app: Application) : AndroidViewModel(app) {

    private val prefs = AppPreferences(app)
    private val modelManager = ModelManager(app)
    private val downloader = ModelDownloader(modelsDir = modelManager.modelsDir())

    val serverState: StateFlow<ServerState> = ServerStateHolder.state

    private val _models = MutableStateFlow<List<ModelInfo>>(emptyList())
    val models: StateFlow<List<ModelInfo>> = _models.asStateFlow()

    private val _apiKey = MutableStateFlow(prefs.apiKey())
    val apiKey: StateFlow<String> = _apiKey.asStateFlow()

    private val _port = MutableStateFlow(prefs.port.toString())
    val port: StateFlow<String> = _port.asStateFlow()

    private val _lanEnabled = MutableStateFlow(prefs.lanEnabled)
    val lanEnabled: StateFlow<Boolean> = _lanEnabled.asStateFlow()

    private val _gpuEnabled = MutableStateFlow(prefs.gpuLayers != 0)
    val gpuEnabled: StateFlow<Boolean> = _gpuEnabled.asStateFlow()

    private val _selectedModel = MutableStateFlow(prefs.modelPath)
    val selectedModel: StateFlow<String?> = _selectedModel.asStateFlow()

    private val _download = MutableStateFlow<DownloadStatus?>(null)
    val download: StateFlow<DownloadStatus?> = _download.asStateFlow()

    private val _message = MutableStateFlow<String?>(null)
    val message: StateFlow<String?> = _message.asStateFlow()

    val presets: List<PresetModel> = ModelCatalog.presets

    init {
        // Keep the UI's server state in sync with the persisted port even when
        // the service is not running (so the shown base URL follows changes).
        ServerStateHolder.update { it.copy(port = prefs.port) }
        refreshModels()
    }

    fun refreshModels() {
        viewModelScope.launch {
            runCatching { _models.value = modelManager.listModels() }
        }
    }

    // ---- Server control ----------------------------------------------------

    fun startServer() = LlmForegroundService.start(getApplication())

    fun stopServer() = LlmForegroundService.stop(getApplication())

    private fun restartIfRunning() {
        if (ServerStateHolder.state.value.running) {
            LlmForegroundService.stop(getApplication())
            viewModelScope.launch {
                delay(500)
                LlmForegroundService.start(getApplication())
            }
        }
    }

    // ---- Settings ----------------------------------------------------------

    fun setPort(value: String) {
        val digits = value.filter { it.isDigit() }
        val p = digits.toIntOrNull()
        if (p != null && p in 1024..65535) {
            _port.value = p.toString()
            prefs.port = p
            // Update the observable state so the base URL shown on screen
            // follows immediately, even while the service is stopped.
            ServerStateHolder.update {
                it.copy(
                    port = p,
                    lanIp = if (it.lanEnabled) NetworkUtils.getLocalIpAddress() else it.lanIp,
                )
            }
            restartIfRunning()
        } else {
            // Keep the raw input visible but don't apply an invalid port.
            _port.value = digits
        }
    }

    fun setLanEnabled(enabled: Boolean) {
        _lanEnabled.value = enabled
        prefs.lanEnabled = enabled
        ServerStateHolder.update {
            it.copy(
                lanEnabled = enabled,
                lanIp = if (enabled) NetworkUtils.getLocalIpAddress() else null,
            )
        }
        restartIfRunning()
    }

    fun setGpuEnabled(enabled: Boolean) {
        _gpuEnabled.value = enabled
        prefs.gpuLayers = if (enabled) -1 else 0
        restartIfRunning()
    }

    fun resetApiKey() {
        _apiKey.value = prefs.resetApiKey()
        _message.value = "API Key 已重置"
    }

    // ---- Model management --------------------------------------------------

    fun selectModel(path: String) {
        _selectedModel.value = path
        prefs.modelPath = path
        restartIfRunning()
    }

    fun deleteModel(path: String) {
        if (modelManager.deleteModel(path)) {
            if (prefs.modelPath == path) {
                prefs.modelPath = null
                _selectedModel.value = null
            }
            refreshModels()
        }
    }

    fun importModel(uri: Uri, displayName: String) {
        viewModelScope.launch {
            _message.value = "正在导入…"
            val result = modelManager.importModel(uri, displayName)
            if (result.isSuccess) {
                _message.value = "已导入 ${result.getOrNull()?.name}"
                refreshModels()
            } else {
                _message.value = "导入失败：${result.exceptionOrNull()?.message}"
            }
        }
    }

    fun downloadPreset(preset: PresetModel) {
        download(preset.downloadUrls, preset.filename)
    }

    fun downloadCustom(url: String, filename: String) {
        val name = filename.ifBlank { "model-${System.currentTimeMillis()}.gguf" }
            .let { if (it.endsWith(".gguf")) it else "$it.gguf" }
        download(listOf(url), name)
    }

    private fun download(urls: List<String>, filename: String) {
        viewModelScope.launch {
            _download.value = DownloadStatus(filename, 0f)
            val result = downloader.download(urls, filename) { p ->
                _download.value = DownloadStatus(filename, p)
            }
            _download.value = null
            if (result.isSuccess) {
                _message.value = "下载完成：$filename"
                refreshModels()
            } else {
                _message.value = "下载失败：${result.exceptionOrNull()?.message}"
            }
        }
    }

    fun clearMessage() { _message.value = null }
}
