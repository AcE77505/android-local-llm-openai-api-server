package com.aibendi.llm.core.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.os.IBinder
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import com.aibendi.llm.MainActivity
import com.aibendi.llm.R
import com.aibendi.llm.core.AppPreferences
import com.aibendi.llm.core.inference.InferenceException
import com.aibendi.llm.core.inference.LlamaEngine
import com.aibendi.llm.core.network.NetworkUtils
import com.aibendi.llm.core.server.LlmServer
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import java.io.File

/**
 * Foreground service that keeps the local inference engine + HTTP server alive
 * in the background, exposing the OpenAI-compatible API to on-device apps and
 * (optionally) LAN clients.
 */
class LlmForegroundService : Service() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private lateinit var prefs: AppPreferences
    private val engine = LlamaEngine()
    private var server: LlmServer? = null
    private var startJob: Job? = null

    override fun onCreate() {
        super.onCreate()
        prefs = AppPreferences(this)
        createChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_START -> startServer()
            ACTION_STOP -> stopServer()
        }
        return START_NOT_STICKY
    }

    private fun startServer() {
        startForeground(NOTIF_ID, buildNotification("正在启动…"))
        // 1x1 保活悬浮窗：让本进程在后台也留在 foreground cpuset（拿全核）。
        // 没有悬浮窗权限时 show() 返回 false，不影响服务本身。
        OverlayKeepAlive.show(applicationContext)
        if (startJob?.isActive == true) return

        startJob = scope.launch {
            try {
                ServerStateHolder.update {
                    it.copy(
                        running = true, loading = true, error = null,
                        port = prefs.port, lanEnabled = prefs.lanEnabled,
                        lanIp = if (prefs.lanEnabled) NetworkUtils.getLocalIpAddress() else null,
                    )
                }

                // Load the selected model (if any) before serving requests.
                val modelPath = prefs.modelPath
                if (modelPath != null && File(modelPath).exists()) {
                    val result = engine.load(modelPath, prefs.loadConfig())
                    if (result.isFailure) {
                        throw InferenceException(result.exceptionOrNull()?.message ?: "模型加载失败")
                    }
                }
                ServerStateHolder.update {
                    it.copy(
                        loading = false,
                        modelLoaded = engine.isLoaded,
                        modelName = modelPath?.let { p -> File(p).nameWithoutExtension },
                    )
                }

                val s = LlmServer(prefs, engine, scope, prefs.port)
                s.start()
                server = s
                ServerStateHolder.update { it.copy(loading = false) }

                val nm = getSystemService(NotificationManager::class.java)
                nm?.notify(NOTIF_ID, buildNotification(if (engine.isLoaded) "模型已就绪" else "服务运行中（未加载模型）"))
            } catch (e: Exception) {
                ServerStateHolder.update {
                    it.copy(loading = false, running = false, error = e.message ?: "启动失败")
                }
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
            }
        }
    }

    private fun stopServer() {
        startJob?.cancel()
        server?.stop()
        server = null
        engine.unload()
        ServerStateHolder.reset()
        OverlayKeepAlive.hide(applicationContext)
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        startJob?.cancel()
        server?.stop()
        server = null
        engine.unload()
        OverlayKeepAlive.hide(applicationContext)
        scope.cancel()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    // ---- Notification -----------------------------------------------------

    private fun createChannel() {
        val channel = NotificationChannel(
            CHANNEL_ID, "本地 AI 服务", NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = "保持本地模型 API 服务在后台运行"
        }
        getSystemService(NotificationManager::class.java)?.createNotificationChannel(channel)
    }

    private fun buildNotification(text: String): Notification {
        val pendingIntent = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_launcher_foreground)
            .setContentTitle("AI 本地服务")
            .setContentText(text)
            .setOngoing(true)
            .setContentIntent(pendingIntent)
            .build()
    }

    companion object {
        private const val CHANNEL_ID = "llm_service"
        private const val NOTIF_ID = 1001
        const val ACTION_START = "com.aibendi.llm.action.START"
        const val ACTION_STOP = "com.aibendi.llm.action.STOP"

        fun start(context: Context) {
            val intent = Intent(context, LlmForegroundService::class.java).setAction(ACTION_START)
            ContextCompat.startForegroundService(context, intent)
        }

        fun stop(context: Context) {
            context.startService(Intent(context, LlmForegroundService::class.java).setAction(ACTION_STOP))
        }
    }
}
