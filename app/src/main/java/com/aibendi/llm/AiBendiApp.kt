package com.aibendi.llm

import android.app.Application
import com.aibendi.llm.core.inference.LlamaBridge
import com.aibendi.llm.core.log.LogSink
import java.lang.Thread

class AiBendiApp : Application() {
    override fun onCreate() {
        super.onCreate()

        // 日志落盘必须最先初始化，否则早于它发生的日志不会进文件
        LogSink.init(this)

        // 未捕获异常也写进日志，方便用户回传排查
        val prev = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { t, e ->
            LogSink.e("Crash", "未捕获异常 in ${t.name}", e)
            prev?.uncaughtException(t, e)
        }

        LogSink.i("App", "AiBendiApp.onCreate")
        // Initialize the llama backend once per process.
        LlamaBridge.backendInit()
        LogSink.i("App", "backendInit 完成")
    }
}
