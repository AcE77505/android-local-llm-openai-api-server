package com.aibendi.llm.core.service

import android.content.Context
import android.content.Intent
import android.graphics.PixelFormat
import android.net.Uri
import android.os.Build
import android.provider.Settings
import android.view.Gravity
import android.view.View
import android.view.WindowManager

/**
 * 1x1 像素的后台保活悬浮窗。
 *
 * 为什么要它：Android 按进程状态分配 cpuset。App 退到后台会进
 * `cpuset/background`（本机只给 CPU 0-1），推理线程数被迫减半。实测带一个
 * 可见的 `TYPE_APPLICATION_OVERLAY` 窗口的进程会被系统留在
 * `schedGroup=2` → `cpuset/foreground`（0-7），即便前台是别的 App。
 *
 * 实现参考 `oopnv70-lab/FloatingWindowDemo` 的 `FloatingWindowService` 与
 * `OverlayPermission`：
 *   - Android 6.0+ `SYSTEM_ALERT_WINDOW` 必须走
 *     `Settings.ACTION_MANAGE_OVERLAY_PERMISSION` 由用户手动开启；
 *   - API 26+ 用 `TYPE_APPLICATION_OVERLAY`，更低版本回退 `TYPE_PHONE`；
 *   - `addView` 失败（部分 ROM 会拦截）需要兜底，不能崩。
 *
 * 与原示例的差别：这里不要拖动/点击/关闭按钮，只要一个 1x1 的透明、
 * 不可触摸、不抢焦点的窗口。
 */
object OverlayKeepAlive {

    private var view: View? = null

    /** 是否有悬浮窗权限。 */
    fun canDrawOverlays(context: Context): Boolean =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            Settings.canDrawOverlays(context)
        } else {
            true
        }

    /** 跳到系统设置页引导用户开启悬浮窗权限。 */
    fun requestPermission(context: Context) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.M) return
        val intent = Intent(
            Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
            Uri.parse("package:${context.packageName}"),
        )
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        context.startActivity(intent)
    }

    @Suppress("DEPRECATION")
    private fun overlayWindowType(): Int =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        } else {
            WindowManager.LayoutParams.TYPE_PHONE
        }

    /**
     * 显示 1x1 保活窗。已显示则直接返回 true；没有权限或 addView 失败返回 false。
     * 不注册任何触摸/点击监听（FLAG_NOT_TOUCHABLE），也不会拿焦点。
     */
    @Synchronized
    fun show(context: Context): Boolean {
        if (view != null) return true
        if (!canDrawOverlays(context)) return false
        val wm = context.getSystemService(Context.WINDOW_SERVICE) as? WindowManager ?: return false

        val v = View(context)
        val lp = WindowManager.LayoutParams(
            1, 1, overlayWindowType(),
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
                    or WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
                    or WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            x = 0
            y = 0
        }

        return try {
            wm.addView(v, lp)
            view = v
            true
        } catch (e: Exception) {
            // 部分 ROM 即使 canDrawOverlays() 为 true 也会拦 addView，兜底不崩
            false
        }
    }

    /** 移除保活窗（服务停止 / 销毁时调用）。 */
    @Synchronized
    fun hide(context: Context) {
        val v = view ?: return
        try {
            (context.getSystemService(Context.WINDOW_SERVICE) as? WindowManager)?.removeView(v)
        } catch (_: Exception) {
            // 窗口可能已随进程/权限变化被移除，忽略
        }
        view = null
    }

    /** 当前是否已挂上悬浮窗。 */
    fun isShown(): Boolean = view != null
}
