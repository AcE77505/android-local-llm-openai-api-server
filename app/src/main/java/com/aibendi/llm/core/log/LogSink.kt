package com.aibendi.llm.core.log

import android.content.Context
import android.os.Process
import android.util.Log
import java.io.File
import java.io.FileWriter
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * 日志落盘（上游项目原本只有 logcat，没有写文件的能力，这里新增）。
 *
 * 设计要点：
 *  - 文件放在 App 私有目录 files/logs/，无需存储权限
 *  - 单文件追加写，超过 MAX_BYTES 自动轮转为 .old（只留一份，避免占空间）
 *  - 每次写都 flush，进程被杀也能保留现场
 *  - 线程安全：同步写，日志量不大（每 token 一条级别）
 *  - 同时输出到 logcat，保持原有调试体验
 *
 * 用法：
 *   LogSink.init(context)          // Application.onCreate 里调用一次
 *   LogSink.i("TAG", "msg")
 *   LogSink.w(context, "TAG", "msg")
 *   LogSink.e("TAG", "msg", throwable)
 */
object LogSink {

    private const val MAX_BYTES = 4L * 1024 * 1024   // 4 MB 后轮转
    private var logFile: File? = null
    private val fmt = SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS", Locale.US)
    private val lock = Any()

    /** 在 Application.onCreate 调用一次 */
    fun init(context: Context) {
        synchronized(lock) {
            if (logFile != null) return
            val dir = File(context.filesDir, "logs")
            if (!dir.exists()) dir.mkdirs()
            val f = File(dir, "app.log")
            logFile = f
            // 进程启动标记，便于区分不同运行
            write("I", "LogSink", "==== 进程启动 pid=${Process.myPid()} ====")
        }
    }

    /** 日志文件绝对路径（暴露给 UI 显示/分享） */
    fun logPath(): String? = logFile?.absolutePath

    /** 读回全部日志文本（供 UI 展示或导出） */
    fun readAll(): String {
        val f = logFile ?: return ""
        return try {
            if (f.exists()) f.readText() else ""
        } catch (e: IOException) {
            ""
        }
    }

    /** 清空日志文件 */
    fun clear() {
        synchronized(lock) {
            try {
                logFile?.let { if (it.exists()) it.writeText("") }
            } catch (_: IOException) {}
        }
    }

    fun v(tag: String, msg: String) = write("V", tag, msg)
    fun d(tag: String, msg: String) = write("D", tag, msg)
    fun i(tag: String, msg: String) = write("I", tag, msg)
    fun w(tag: String, msg: String) = write("W", tag, msg)

    fun e(tag: String, msg: String, tr: Throwable? = null) {
        write("E", tag, if (tr != null) "$msg\n${tr.stackTraceToString()}" else msg)
    }

    private fun write(level: String, tag: String, msg: String) {
        // 先走 logcat（保持原有体验）
        when (level) {
            "V" -> Log.v(tag, msg)
            "D" -> Log.d(tag, msg)
            "I" -> Log.i(tag, msg)
            "W" -> Log.w(tag, msg)
            else -> Log.e(tag, msg)
        }
        val f = logFile ?: return
        synchronized(lock) {
            try {
                rotateIfNeeded(f)
                val line = "${fmt.format(Date())} $level/$tag: $msg\n"
                FileWriter(f, true).use { it.append(line) }
            } catch (_: IOException) {
                // 日志写失败不能影响主流程
            }
        }
    }

    private fun rotateIfNeeded(f: File) {
        if (f.exists() && f.length() > MAX_BYTES) {
            val old = File(f.parentFile, "app.log.old")
            if (old.exists()) old.delete()
            f.renameTo(old)
        }
    }
}
