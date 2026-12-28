package com.aibendi.llm.ui

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Download
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Key
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.filled.Wifi
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarDuration
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import com.aibendi.llm.R
import com.aibendi.llm.core.model.ModelInfo
import com.aibendi.llm.core.model.PresetModel
import com.aibendi.llm.core.service.OverlayKeepAlive
import com.aibendi.llm.core.service.ServerState

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun MainScreen(viewModel: MainViewModel) {
    var showAbout by remember { mutableStateOf(false) }
    if (showAbout) {
        AboutScreen(onBack = { showAbout = false })
        return
    }
    val state by viewModel.serverState.collectAsState()
    val models by viewModel.models.collectAsState()
    val apiKey by viewModel.apiKey.collectAsState()
    val port by viewModel.port.collectAsState()
    val lan by viewModel.lanEnabled.collectAsState()
    val gpu by viewModel.gpuEnabled.collectAsState()
    val selected by viewModel.selectedModel.collectAsState()
    val download by viewModel.download.collectAsState()
    val message by viewModel.message.collectAsState()

    val context = LocalContext.current
    val snackbar = remember { SnackbarHostState() }

    LaunchedEffect(message) {
        message?.let {
            val isError = it.startsWith("下载失败") || it.startsWith("导入失败")
            snackbar.showSnackbar(
                it,
                duration = if (isError) SnackbarDuration.Long else SnackbarDuration.Short,
            )
            viewModel.clearMessage()
        }
    }

    // Double-check: whenever a download finishes (state flips back to null),
    // refresh the downloaded-model list so a newly completed model always shows.
    LaunchedEffect(download) {
        if (download == null) viewModel.refreshModels()
    }

    val importLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri ->
        if (uri != null) {
            val name = queryDisplayName(context, uri) ?: "imported-gguf"
            viewModel.importModel(uri, name)
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(stringResource(R.string.app_name)) },
                actions = {
                    IconButton(onClick = { showAbout = true }) {
                        Icon(Icons.Default.Info, contentDescription = "关于")
                    }
                },
            )
        },
        snackbarHost = { SnackbarHost(snackbar) },
    ) { padding ->
        LazyColumn(
            modifier = Modifier.fillMaxSize().padding(padding),
            contentPadding = androidx.compose.foundation.layout.PaddingValues(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            item { StatusCard(state, viewModel::startServer, viewModel::stopServer) }
            item { EndpointCard(state, apiKey) }
            item { ApiKeyCard(apiKey, viewModel::resetApiKey) }
            item {
                NetworkCard(
                    port = port,
                    lan = lan,
                    gpu = gpu,
                    onPortChange = viewModel::setPort,
                    onLanChange = viewModel::setLanEnabled,
                    onGpuChange = viewModel::setGpuEnabled,
                )
            }
            item { OverlayCard() }
            item {
                ModelsCard(
                    models = models,
                    selected = selected,
                    presets = viewModel.presets,
                    download = download,
                    onSelect = viewModel::selectModel,
                    onDelete = viewModel::deleteModel,
                    onImport = { importLauncher.launch(arrayOf("*/*")) },
                    onDownloadPreset = viewModel::downloadPreset,
                    onDownloadCustom = viewModel::downloadCustom,
                )
            }
        }
    }
}

@Composable
private fun StatusCard(state: ServerState, onStart: () -> Unit, onStop: () -> Unit) {
    SectionCard("服务状态") {
        Row(verticalAlignment = Alignment.CenterVertically) {
            val dot = when {
                state.loading -> "启动中…"
                state.running -> if (state.modelLoaded) "运行中 · 模型已就绪" else "运行中 · 未加载模型"
                else -> "已停止"
            }
            Column(Modifier.weight(1f)) {
                Text(dot, style = MaterialTheme.typography.titleMedium)
                if (state.error != null) {
                    Spacer(Modifier.height(4.dp))
                    Text(state.error, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
                }
            }
            if (state.loading) {
                CircularProgressIndicator(Modifier.width(24.dp).height(24.dp), strokeWidth = 2.dp)
            } else if (state.running) {
                Button(onClick = onStop) {
                    Icon(Icons.Default.Stop, contentDescription = null)
                    Spacer(Modifier.width(6.dp))
                    Text("停止")
                }
            } else {
                Button(onClick = onStart) {
                    Icon(Icons.Default.PlayArrow, contentDescription = null)
                    Spacer(Modifier.width(6.dp))
                    Text("启动")
                }
            }
        }
    }
}

@Composable
private fun EndpointCard(state: ServerState, apiKey: String) {
    SectionCard("接口地址（给其它软件用）") {
        CopyRow("本机地址", state.localUrl)
        state.lanUrl?.let { CopyRow("局域网地址", it) }
        Text(
            "在需要接 API 的软件里，把 Base URL 填上面的地址，密钥填下方 API Key，模型名可随意填。",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun ApiKeyCard(apiKey: String, onReset: () -> Unit) {
    val context = LocalContext.current
    SectionCard("API Key") {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                apiKey,
                modifier = Modifier.weight(1f),
                fontFamily = FontFamily.Monospace,
                style = MaterialTheme.typography.bodyMedium,
            )
            IconButton(onClick = { copyText(context, apiKey) }) {
                Icon(Icons.Default.ContentCopy, contentDescription = "复制")
            }
            IconButton(onClick = onReset) {
                Icon(Icons.Default.Refresh, contentDescription = "重置")
            }
        }
    }
}

@Composable
private fun NetworkCard(
    port: String,
    lan: Boolean,
    gpu: Boolean,
    onPortChange: (String) -> Unit,
    onLanChange: (Boolean) -> Unit,
    onGpuChange: (Boolean) -> Unit,
) {
    SectionCard("网络") {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(Icons.Default.Wifi, contentDescription = null)
            Spacer(Modifier.width(8.dp))
            Column(Modifier.weight(1f)) {
                Text("允许局域网访问", style = MaterialTheme.typography.bodyLarge)
                Text("开启后同一 WiFi / 热点下的其它设备也能调用", style = MaterialTheme.typography.bodySmall)
            }
            Switch(checked = lan, onCheckedChange = onLanChange)
        }
        Spacer(Modifier.height(8.dp))
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(Icons.Default.Settings, contentDescription = null)
            Spacer(Modifier.width(8.dp))
            Column(Modifier.weight(1f)) {
                Text("GPU 加速（Vulkan）", style = MaterialTheme.typography.bodyLarge)
                Text("开启后使用手机 GPU 推理，速度更快；不支持时自动回退 CPU", style = MaterialTheme.typography.bodySmall)
            }
            Switch(checked = gpu, onCheckedChange = onGpuChange)
        }
        Spacer(Modifier.height(8.dp))
        OutlinedTextField(
            value = port,
            onValueChange = onPortChange,
            label = { Text("端口") },
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
        )
    }
}

@Composable
private fun OverlayCard() {
    val context = LocalContext.current
    // 从系统设置页返回后会重新绘制，这里直接读当前授权状态
    val granted = OverlayKeepAlive.canDrawOverlays(context)
    SectionCard("后台全核（悬浮窗保活）") {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text(
                    if (granted) "悬浮窗权限：已授权" else "悬浮窗权限：未授权",
                    style = MaterialTheme.typography.bodyMedium,
                )
                Text(
                    "服务运行时挂一个 1x1 的透明悬浮窗，让系统把本进程留在前台 cpuset，" +
                        "后台时也能使用全部 CPU 核心。授权后重新启动服务生效。",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            if (!granted) {
                Spacer(Modifier.width(8.dp))
                OutlinedButton(onClick = { OverlayKeepAlive.requestPermission(context) }) {
                    Text("去授权")
                }
            }
        }
    }
}

@Composable
private fun ModelsCard(
    models: List<ModelInfo>,
    selected: String?,
    presets: List<PresetModel>,
    download: DownloadStatus?,
    onSelect: (String) -> Unit,
    onDelete: (String) -> Unit,
    onImport: () -> Unit,
    onDownloadPreset: (PresetModel) -> Unit,
    onDownloadCustom: (String, String) -> Unit,
) {
    val context = LocalContext.current
    var showCustomDialog by remember { mutableStateOf(false) }

    SectionCard("模型") {
        Text("已下载模型", style = MaterialTheme.typography.titleSmall)
        if (models.isEmpty()) {
            Text("暂无模型，请先下载或导入", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        } else {
            models.forEach { m ->
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                    RadioButton(
                        selected = selected == m.path,
                        onClick = { onSelect(m.path) },
                    )
                    Column(Modifier.weight(1f)) {
                        Text(m.name, style = MaterialTheme.typography.bodyMedium)
                        Text(m.sizeLabel, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                    // Copy the OpenAI model id (= file name without .gguf), so
                    // users can paste it into the "model" field of other apps.
                    IconButton(onClick = { copyText(context, m.name.removeSuffix(".gguf")) }) {
                        Icon(Icons.Default.ContentCopy, contentDescription = "复制模型 ID")
                    }
                    IconButton(onClick = { onDelete(m.path) }) {
                        Icon(Icons.Default.Delete, contentDescription = "删除")
                    }
                }
            }
        }

        Spacer(Modifier.height(8.dp))
        OutlinedButton(onClick = onImport, modifier = Modifier.fillMaxWidth()) {
            Icon(Icons.Default.Add, contentDescription = null)
            Spacer(Modifier.width(6.dp))
            Text("导入本地 GGUF")
        }

        Spacer(Modifier.height(16.dp))
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("一键下载", style = MaterialTheme.typography.titleSmall, modifier = Modifier.weight(1f))
            TextButton(onClick = { showCustomDialog = true }) { Text("自定义") }
        }

        download?.let { d ->
            Column(Modifier.fillMaxWidth().padding(vertical = 4.dp)) {
                Text("${d.name}  ${(d.progress * 100).toInt()}%", style = MaterialTheme.typography.bodySmall)
                LinearProgressIndicator(progress = { d.progress }, modifier = Modifier.fillMaxWidth())
            }
        }

        presets.forEach { p ->
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                Column(Modifier.weight(1f)) {
                    Text(p.displayName, style = MaterialTheme.typography.bodyMedium)
                    Text("约 ${p.approxSizeMB} MB · 需 ≥${p.minRamGB}GB 内存", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                IconButton(onClick = { onDownloadPreset(p) }, enabled = download == null) {
                    Icon(Icons.Default.Download, contentDescription = "下载")
                }
            }
        }
    }

    if (showCustomDialog) {
        var url by remember { mutableStateOf("") }
        var name by remember { mutableStateOf("") }
        AlertDialog(
            onDismissRequest = { showCustomDialog = false },
            title = { Text("自定义下载") },
            text = {
                Column {
                    OutlinedTextField(url, { url = it }, label = { Text("HuggingFace 直链 URL") }, singleLine = true)
                    Spacer(Modifier.height(8.dp))
                    OutlinedTextField(name, { name = it }, label = { Text("保存文件名（.gguf）") }, singleLine = true)
                }
            },
            confirmButton = {
                TextButton(onClick = {
                    if (url.isNotBlank()) onDownloadCustom(url.trim(), name.trim())
                    showCustomDialog = false
                }) { Text("下载") }
            },
            dismissButton = { TextButton(onClick = { showCustomDialog = false }) { Text("取消") } },
        )
    }
}

@Composable
private fun SectionCard(title: String, content: @Composable () -> Unit) {
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp)) {
            Text(title, style = MaterialTheme.typography.titleMedium)
            Spacer(Modifier.height(12.dp))
            content()
        }
    }
}

@Composable
private fun CopyRow(label: String, value: String) {
    val context = LocalContext.current
    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp)) {
        Column(Modifier.weight(1f)) {
            Text(label, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Text(value, fontFamily = FontFamily.Monospace, style = MaterialTheme.typography.bodyMedium)
        }
        IconButton(onClick = { copyText(context, value) }) {
            Icon(Icons.Default.ContentCopy, contentDescription = "复制")
        }
    }
}

private fun copyText(context: Context, text: String) {
    val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
    cm.setPrimaryClip(ClipData.newPlainText("text", text))
}

private fun queryDisplayName(context: Context, uri: Uri): String? = try {
    context.contentResolver.query(uri, null, null, null, null)?.use { c ->
        val idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
        if (idx >= 0 && c.moveToFirst()) c.getString(idx) else null
    }
} catch (_: Exception) {
    null
}
