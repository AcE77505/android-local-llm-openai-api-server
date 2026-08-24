package com.aibendi.llm.core.server

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonPrimitive

/** OpenAI-compatible request/response shapes. */

@Serializable
data class ChatMessageDto(
    val role: String,
    val content: String,
)

@Serializable
data class ChatCompletionRequest(
    val model: String? = null,
    val messages: List<ChatMessageDto> = emptyList(),
    val stream: Boolean = false,
    val temperature: Float? = null,
    @SerialName("top_p") val topP: Float? = null,
    @SerialName("max_tokens") val maxTokens: Int? = null,
    val stop: JsonElement? = null,
)

@Serializable
data class CompletionRequest(
    val model: String? = null,
    val prompt: String = "",
    val stream: Boolean = false,
    val temperature: Float? = null,
    @SerialName("top_p") val topP: Float? = null,
    @SerialName("max_tokens") val maxTokens: Int? = null,
    val stop: JsonElement? = null,
)

val apiJson = Json {
    ignoreUnknownKeys = true
    encodeDefaults = false
    isLenient = true
}

/** Accept both `"stop": "foo"` and `"stop": ["a","b"]`. */
fun JsonElement?.toStringList(): List<String>? = when (this) {
    null -> null
    is JsonPrimitive -> if (isString) listOf(content) else null
    is JsonArray -> mapNotNull { (it as? JsonPrimitive)?.takeIf { p -> p.isString }?.content }
    else -> null
}
