package com.aibendi.llm.core.inference

/** Sampling / generation parameters for a completion request. */
data class GenerationConfig(
    val temperature: Float = 0.8f,
    val topK: Int = 40,
    val topP: Float = 0.95f,
    val repeatPenalty: Float = 1.1f,
    val repeatLastN: Int = 64,
    val maxTokens: Int = 200,
)

/** How to run the model (CPU-only vs GPU offload). */
data class LoadConfig(
    val nCtx: Int = 4096,
    val nGpuLayers: Int = 0,
    val nThreads: Int = 4,
    val nBatch: Int = 512,
)
