package com.aibendi.llm.core.server

import com.aibendi.llm.core.AppPreferences
import com.aibendi.llm.core.inference.ChatMessage
import com.aibendi.llm.core.inference.ChatTemplate
import com.aibendi.llm.core.inference.GenerationConfig
import com.aibendi.llm.core.inference.InferenceException
import com.aibendi.llm.core.inference.LlamaEngine
import fi.iki.elonen.NanoHTTPD
import fi.iki.elonen.NanoHTTPD.IHTTPSession
import fi.iki.elonen.NanoHTTPD.Method
import fi.iki.elonen.NanoHTTPD.Response
import fi.iki.elonen.NanoHTTPD.Response.Status
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.io.File
import java.io.IOException
import java.io.PipedInputStream
import java.io.PipedOutputStream
import java.security.SecureRandom

/**
 * Embedded OpenAI-compatible HTTP server.
 *
 * Endpoints:
 *   GET  /health                 -> status (no auth)
 *   GET  /v1/models              -> list loaded model (auth required)
 *   POST /v1/chat/completions    -> chat completion, streaming + non-streaming
 *   POST /v1/completions         -> legacy text completion
 *
 * Auth: `Authorization: Bearer <key>` or `X-Api-Key: <key>`.
 */
class LlmServer(
    private val prefs: AppPreferences,
    private val engine: LlamaEngine,
    private val scope: CoroutineScope,
    port: Int,
) : NanoHTTPD(port) {

    private val random = SecureRandom()

    val modelName: String
        get() = prefs.modelPath?.let { File(it).nameWithoutExtension } ?: "local-model"

    override fun serve(session: IHTTPSession): Response {
        // When LAN is disabled, reject requests from non-loopback clients so the
        // endpoint is only reachable by apps on this device (127.0.0.1).
        if (!prefs.lanEnabled && !isLoopback(session.remoteIpAddress)) {
            return withCors(jsonError(Status.FORBIDDEN, "LAN access is disabled"))
        }
        val resp = try {
            route(session)
        } catch (e: InferenceException) {
            jsonError(Status.INTERNAL_ERROR, e.message ?: "inference error")
        } catch (e: Exception) {
            jsonError(Status.INTERNAL_ERROR, e.message ?: "internal error")
        }
        return withCors(resp)
    }

    private fun route(session: IHTTPSession): Response {
        // Normalize the path so clients configured with a Base URL that already
        // ends in /v1 (producing /v1/v1/chat/completions), omits it entirely
        // (/chat/completions), or appends a trailing slash all still work.
        var path = session.uri.substringBefore('?').trimEnd('/')
        while (path.startsWith("/v1/v1/")) path = path.removePrefix("/v1")
        val p = if (path.startsWith("/v1/")) path.removePrefix("/v1") else path
        val method = session.method

        // CORS preflight.
        if (method == Method.OPTIONS) {
            return NanoHTTPD.newFixedLengthResponse(Status.NO_CONTENT, "text/plain", "")
        }

        // Health/root is open so clients can probe connectivity.
        if (p.isEmpty() || p == "/health") {
            return health()
        }

        if (!authorized(session)) {
            return jsonError(Status.UNAUTHORIZED, "invalid or missing API key")
        }

        return when {
            p == "/models" && method == Method.GET -> models()
            p == "/chat/completions" && method == Method.POST -> chatCompletions(session)
            p == "/completions" && method == Method.POST -> completions(session)
            p == "/embeddings" && method == Method.POST ->
                jsonError(Status.NOT_IMPLEMENTED, "embeddings are not supported yet")
            else -> jsonError(Status.NOT_FOUND, "not found")
        }
    }

    // ---- Auth -------------------------------------------------------------

    private fun isLoopback(ip: String?): Boolean =
        ip.isNullOrEmpty() || ip == "127.0.0.1" || ip == "::1" || ip == "0:0:0:0:0:0:0:1"

    private fun authorized(session: IHTTPSession): Boolean {
        val key = prefs.apiKey()
        val auth = session.headers["authorization"]?.trim()
        if (!auth.isNullOrBlank()) {
            // Accept "Bearer <key>", plain "<key>", and X-Api-Key so that any
            // OpenAI-compatible client works.
            val candidate = auth.substringAfter("Bearer ", missingDelimiterValue = auth).trim()
            return candidate == key
        }
        return session.headers["x-api-key"] == key
    }

    // ---- Endpoints --------------------------------------------------------

    private fun health(): Response {
        val json = buildJsonObject {
            put("status", if (engine.isLoaded) "ready" else "no_model")
            put("model", modelName)
            put("model_loaded", engine.isLoaded)
        }
        return jsonResponse(json.toString())
    }

    private fun models(): Response {
        val json = buildJsonObject {
            put("object", "list")
            put("data", buildJsonObject {
                put("id", modelName)
                put("object", "model")
                put("created", System.currentTimeMillis() / 1000)
                put("owned_by", "aibendi")
            }.let { kotlinx.serialization.json.JsonArray(listOf(it)) })
        }
        return jsonResponse(json.toString())
    }

    private fun chatCompletions(session: IHTTPSession): Response {
        val req = parseChatRequest(session) ?: return jsonError(Status.BAD_REQUEST, "invalid JSON body")
        if (req.messages.isEmpty()) return jsonError(Status.BAD_REQUEST, "\"messages\" is required")

        val messages = req.messages.map { ChatMessage(it.role, it.content) }
        val kind = ChatTemplate.detect(engine.chatTemplate, modelName)
        val prompt = ChatTemplate.render(messages, kind)

        // Each OpenAI request is stateless: reset KV cache + sampling history
        // so consecutive calls do not bleed context into each other.
        engine.clearSession()

        val base = prefs.generationConfig()
        val cfg = GenerationConfig(
            temperature = req.temperature ?: base.temperature,
            topP = req.topP ?: base.topP,
            maxTokens = req.maxTokens ?: base.maxTokens,
            topK = base.topK,
            repeatPenalty = base.repeatPenalty,
        )
        val stops = req.stop.toStringList()?.filter { it.isNotEmpty() } ?: emptyList()

        return if (req.stream) chatStream(prompt, cfg, stops) else chatOnce(prompt, cfg, stops)
    }

    private fun completions(session: IHTTPSession): Response {
        val req = try {
            apiJson.decodeFromString<CompletionRequest>(readBody(session))
        } catch (_: Exception) {
            return jsonError(Status.BAD_REQUEST, "invalid JSON body")
        }
        val base = prefs.generationConfig()
        val cfg = GenerationConfig(
            temperature = req.temperature ?: base.temperature,
            topP = req.topP ?: base.topP,
            maxTokens = req.maxTokens ?: base.maxTokens,
            topK = base.topK,
            repeatPenalty = base.repeatPenalty,
        )
        val stops = req.stop.toStringList()?.filter { it.isNotEmpty() } ?: emptyList()
        val prompt = req.prompt

        // Stateless request semantics (same as chat/completions).
        engine.clearSession()

        val id = "cmpl-" + randomId()
        val created = System.currentTimeMillis() / 1000
        val promptTokens = engine.countTokens(prompt)

        if (!req.stream) {
            val sb = StringBuilder()
            runBlocking {
                engine.generate(prompt, cfg, onToken = { sb.append(it) }, shouldStop = { full -> hitStop(full, stops) })
            }
            val text = truncateAtStop(sb.toString(), stops)
            val completionTokens = engine.countTokens(text)
            val json = buildJsonObject {
                put("id", id)
                put("object", "text_completion")
                put("created", created)
                put("model", modelName)
                put("choices", kotlinx.serialization.json.JsonArray(listOf(buildJsonObject {
                    put("index", 0)
                    put("text", text)
                    put("finish_reason", "stop")
                })))
                put("usage", buildJsonObject {
                    put("prompt_tokens", promptTokens)
                    put("completion_tokens", completionTokens)
                    put("total_tokens", promptTokens + completionTokens)
                })
            }
            return jsonResponse(json.toString())
        }

        return textStream(id, created, prompt, cfg, stops, promptTokens)
    }

    // ---- Chat completion response builders --------------------------------

    private fun chatOnce(prompt: String, cfg: GenerationConfig, stops: List<String>): Response {
        val id = "chatcmpl-" + randomId()
        val created = System.currentTimeMillis() / 1000
        val promptTokens = engine.countTokens(prompt)
        val sb = StringBuilder()
        runBlocking {
            engine.generate(prompt, cfg, onToken = { sb.append(it) }, shouldStop = { full -> hitStop(full, stops) })
        }
        val text = truncateAtStop(sb.toString(), stops)
        val (reasoning, answer) = splitReasoning(text)
        val completionTokens = engine.countTokens(text)
        val json = buildJsonObject {
            put("id", id)
            put("object", "chat.completion")
            put("created", created)
            put("model", modelName)
            put("choices", kotlinx.serialization.json.JsonArray(listOf(buildJsonObject {
                put("index", 0)
                put("message", buildJsonObject {
                    put("role", "assistant")
                    // DeepSeek-style field: clients like ChatBox/Cherry Studio show
                    // this as the visible chain-of-thought.
                    if (reasoning != null) put("reasoning_content", reasoning)
                    put("content", answer)
                })
                put("finish_reason", "stop")
            })))
            put("usage", buildJsonObject {
                put("prompt_tokens", promptTokens)
                put("completion_tokens", completionTokens)
                put("total_tokens", promptTokens + completionTokens)
            })
        }
        return jsonResponse(json.toString())
    }

    private fun chatStream(prompt: String, cfg: GenerationConfig, stops: List<String>): Response {
        val id = "chatcmpl-" + randomId()
        val created = System.currentTimeMillis() / 1000

        return sseResponse { out ->
            writeSse(out, chunkJson(id, created, null, role = "assistant", finish = null, reasoning = null))
            // Stream chain-of-thought in the DeepSeek protocol: reasoning chunks
            // go to delta.reasoning_content, the final answer to delta.content.
            val buf = StringBuilder()
            var phase = 0 // 0 = before first separator, 1 = reasoning, 2 = answer
            var sep = REASONING_SEPS.first()
            engine.generate(prompt, cfg,
                onToken = { delta ->
                    buf.append(delta)
                    when (phase) {
                        0 -> {
                            val found = findReasoningSep(buf.toString())
                            if (found != null) {
                                buf.delete(0, found.second + found.first.length)
                                sep = found.first
                                phase = 1
                            } else if (buf.length > 32) {
                                // No reasoning marker early on: plain model, so
                                // stream everything as content instead of buffering
                                // forever (a full answer may be < 8192 chars).
                                val chunk = buf.toString()
                                buf.setLength(0)
                                writeSse(out, chunkJson(id, created, chunk, null, null, null))
                                phase = 2
                            }
                        }
                        1 -> {
                            val idx = buf.indexOf(sep)
                            if (idx >= 0) {
                                val reasoning = buf.substring(0, idx).trim()
                                buf.delete(0, idx + sep.length)
                                if (reasoning.isNotEmpty()) {
                                    writeSse(out, chunkJson(id, created, null, null, null, reasoning))
                                }
                                phase = 2
                            } else if (buf.length > 8) {
                                // Keep the tail in case the separator spans chunks.
                                val keep = buf.length - 8
                                val chunk = buf.substring(0, keep)
                                buf.delete(0, keep)
                                writeSse(out, chunkJson(id, created, null, null, null, chunk))
                            }
                        }
                        2 -> {
                            val chunk = buf.toString()
                            buf.setLength(0)
                            if (chunk.isNotEmpty()) {
                                writeSse(out, chunkJson(id, created, chunk, null, null, null))
                            }
                        }
                    }
                },
                shouldStop = { full -> hitStop(full, stops) },
            )
            // Always flush any remaining buffered text (phase 0 leftovers for
            // plain models, or the tail after the last separator).
            if (buf.isNotEmpty()) {
                writeSse(out, chunkJson(id, created, buf.toString(), null, null, null))
            }
            writeSse(out, chunkJson(id, created, null, role = null, finish = "stop", reasoning = null))
            writeSse(out, "[DONE]")
        }
    }

    private fun textStream(
        id: String,
        created: Long,
        prompt: String,
        cfg: GenerationConfig,
        stops: List<String>,
        promptTokens: Int,
    ): Response {
        return sseResponse { out ->
            val sb = StringBuilder()
            engine.generate(prompt, cfg,
                onToken = { delta ->
                    sb.append(delta)
                    writeSse(out, textChunkJson(id, created, delta, null))
                },
                shouldStop = { full -> hitStop(full, stops) },
            )
            writeSse(out, textChunkJson(id, created, null, "stop"))
            writeSse(out, "[DONE]")
        }
    }

    // ---- Streaming plumbing ----------------------------------------------

    /** Builds an SSE chunked response; [body] runs in the server scope. */
    private fun sseResponse(body: suspend (PipedOutputStream) -> Unit): Response {
        val pipedIn = PipedInputStream(1 shl 20)
        val pipedOut = PipedOutputStream(pipedIn)
        scope.launch {
            try {
                pipedOut.use { out -> body(out) }
            } catch (_: IOException) {
                // client disconnected
            } catch (e: Exception) {
                try {
                    writeSse(pipedOut, buildJsonObject {
                        put("error", buildJsonObject { put("message", e.message ?: "error") })
                    }.toString())
                } catch (_: IOException) {
                }
            }
        }
        val resp = NanoHTTPD.newChunkedResponse(Status.OK, "text/event-stream", pipedIn)
        resp.addHeader("Cache-Control", "no-cache")
        resp.addHeader("X-Accel-Buffering", "no")
        return resp
    }

    private fun writeSse(out: PipedOutputStream, data: String) {
        val bytes = ("data: $data\n\n").toByteArray(Charsets.UTF_8)
        out.write(bytes)
        out.flush()
    }

    // ---- JSON helpers -----------------------------------------------------

    private fun chunkJson(id: String, created: Long, content: String?, role: String?, finish: String?, reasoning: String?): String =
        buildJsonObject {
            put("id", id)
            put("object", "chat.completion.chunk")
            put("created", created)
            put("model", modelName)
            put("choices", kotlinx.serialization.json.JsonArray(listOf(buildJsonObject {
                put("index", 0)
                put("delta", buildJsonObject {
                    if (content != null) put("content", content)
                    if (reasoning != null) put("reasoning_content", reasoning)
                    if (role != null) put("role", role)
                })
                put("finish_reason", finish)
            })))
        }.toString()

    private fun textChunkJson(id: String, created: Long, text: String?, finish: String?): String =
        buildJsonObject {
            put("id", id)
            put("object", "text_completion")
            put("created", created)
            put("model", modelName)
            put("choices", kotlinx.serialization.json.JsonArray(listOf(buildJsonObject {
                put("index", 0)
                put("text", text ?: "")
                put("finish_reason", finish)
            })))
        }.toString()

    private fun jsonResponse(body: String): Response =
        NanoHTTPD.newFixedLengthResponse(Status.OK, "application/json", body)
            .also { it.addHeader("Connection", "close") }

    private fun jsonError(status: Response.Status, message: String): Response {
        val body = buildJsonObject {
            put("error", buildJsonObject {
                put("message", message)
                put("type", status.name.lowercase())
            })
        }.toString()
        return NanoHTTPD.newFixedLengthResponse(status, "application/json", body)
            .also { it.addHeader("Connection", "close") }
    }

    private fun withCors(resp: Response): Response {
        resp.addHeader("Access-Control-Allow-Origin", "*")
        resp.addHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        resp.addHeader("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Api-Key")
        // NOTE: do NOT add "Connection: close" here. JSON responses add it
        // themselves (keeps NanoHTTPD 2.3.1's keep-alive misparse away), but SSE
        // streams MUST stay keep-alive so OkHttp EventSource can read the stream.
        return resp
    }

    // ---- Misc helpers -----------------------------------------------------

    private fun parseChatRequest(session: IHTTPSession): ChatCompletionRequest? =
        try {
            apiJson.decodeFromString<ChatCompletionRequest>(readBody(session))
        } catch (_: Exception) {
            null
        }

    /**
     * 读取请求体。
     *
     * 不用 NanoHTTPD 的 parseBody()：它用 ContentType.getEncoding() 解 body，
     * 而请求头没写 charset 时 getEncoding() 会退回 US-ASCII，所有非 ASCII 字节
     * 都被替换成 U+FFFD（不可逆）——实测同样的中文请求，转义写法 prompt_tokens=11，
     * 原始 UTF-8 写法 prompt_tokens=17 且输出变乱。
     *
     * 这里直接从会话流里读原始字节，按 UTF-8 解码（等价于给 Content-Type
     * 补上 charset=utf-8，但不要求客户端写）。
     */
    private fun readBody(session: IHTTPSession): String {
        val len = session.headers["content-length"]?.trim()?.toIntOrNull() ?: 0
        if (len <= 0) return ""
        val buf = ByteArray(len)
        var off = 0
        val ins = session.inputStream
        while (off < len) {
            val r = try { ins.read(buf, off, len - off) } catch (_: Exception) { -1 }
            if (r <= 0) break
            off += r
        }
        // 与原实现一致：去掉首尾空白（JSON 自身对空白不敏感）
        return String(buf, 0, off, Charsets.UTF_8).trim()
    }

    private fun hitStop(full: String, stops: List<String>): Boolean =
        stops.any { it.isNotEmpty() && full.contains(it) }

    /** Chain-of-thought separators used by DeepSeek-R1 distills: the official
     * 3-NUL control token and the "<end>" rendering used by unsloth GGUF files. */
    private val REASONING_SEPS = listOf("\u0000\u0000\u0000", "<end>")

    /** Returns (separator, index) of the earliest reasoning separator in [s]. */
    private fun findReasoningSep(s: String): Pair<String, Int>? =
        REASONING_SEPS.mapNotNull { sep -> s.indexOf(sep).takeIf { it >= 0 }?.let { sep to it } }
            .minByOrNull { it.second }

    /** Splits raw output into (reasoning, answer). Returns (null, text) when no
     * chain-of-thought marker is present (plain models, truncated generations). */
    private fun splitReasoning(text: String): Pair<String?, String> {
        for (sep in REASONING_SEPS) {
            val parts = text.split(sep)
            if (parts.size >= 3) {
                val reasoning = parts[1].trim().takeIf { it.isNotEmpty() }
                val answer = parts.drop(2).joinToString(sep).trim()
                if (reasoning != null && answer.isNotEmpty()) return reasoning to answer
            }
        }
        return null to text
    }

    private fun truncateAtStop(text: String, stops: List<String>): String {
        val idx = stops.filter { it.isNotEmpty() }
            .mapNotNull { text.indexOf(it).takeIf { i -> i >= 0 } }
            .minOrNull()
        return if (idx != null) text.substring(0, idx) else text
    }


    private fun randomId(): String {
        val bytes = ByteArray(12)
        random.nextBytes(bytes)
        return bytes.joinToString("") { "%02x".format(it) }
    }
}
