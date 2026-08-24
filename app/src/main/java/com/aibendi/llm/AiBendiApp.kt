package com.aibendi.llm

import android.app.Application
import com.aibendi.llm.core.inference.LlamaBridge

class AiBendiApp : Application() {
    override fun onCreate() {
        super.onCreate()
        // Initialize the llama backend once per process.
        LlamaBridge.backendInit()
    }
}
