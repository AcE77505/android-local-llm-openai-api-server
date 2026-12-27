package com.aibendi.llm.core.inference

/**
 * A single chat message (OpenAI-compatible shape).
 */
data class ChatMessage(val role: String, val content: String)

enum class ChatTemplateKind { CHATML, LLAMA3, GEMMA, PHI, MISTRAL, ALPACA, HUNYUAN }

/**
 * Applies the correct chat template so the model "knows" it is in a chat and
 * follows the instruction format. This is what keeps responses coherent —
 * without it, raw models just autocomplete the text.
 *
 * We detect the family from either the model's embedded template metadata or
 * the file name, then render the prompt with the canonical special tokens.
 */
object ChatTemplate {

    fun detect(embeddedTemplate: String?, modelName: String): ChatTemplateKind {
        val t = embeddedTemplate.orEmpty()
        return when {
            // Hy-MT2 / Hunyuan：模板里用 <｜hy_User｜> / <｜hy_Assistant｜>
            t.contains("hy_User") || t.contains("hy_Assistant") ||
                    t.contains("hy_begin") -> ChatTemplateKind.HUNYUAN
            t.contains("<|start_header_id|>") || t.contains("<|eot_id|>") -> ChatTemplateKind.LLAMA3
            t.contains("<start_of_turn>") -> ChatTemplateKind.GEMMA
            t.contains("<|im_start|>") -> ChatTemplateKind.CHATML
            t.contains("<|system|>") -> ChatTemplateKind.PHI
            t.contains("[INST]") -> ChatTemplateKind.MISTRAL
            t.contains("### User") || t.contains("### Human") -> ChatTemplateKind.ALPACA
            else -> detectFromName(modelName)
        }
    }

    private fun detectFromName(name: String): ChatTemplateKind {
        val n = name.lowercase()
        return when {
            n.contains("hy-mt") || n.contains("hunyuan") || n.contains("hymt") -> ChatTemplateKind.HUNYUAN
            n.contains("llama-3") || n.contains("llama3") || n.contains("llama-3.1") -> ChatTemplateKind.LLAMA3
            n.contains("gemma") -> ChatTemplateKind.GEMMA
            n.contains("phi-3") || n.contains("phi3") || n.contains("phi-4") || n.contains("phi4") -> ChatTemplateKind.PHI
            n.contains("mistral") || n.contains("zephyr") || n.contains("mixtral") -> ChatTemplateKind.MISTRAL
            n.contains("alpaca") -> ChatTemplateKind.ALPACA
            // Qwen, ChatGLM, Yi, DeepSeek, and most modern instruct models use ChatML.
            else -> ChatTemplateKind.CHATML
        }
    }

    fun render(messages: List<ChatMessage>, kind: ChatTemplateKind): String {
        val sys = messages.firstOrNull { it.role == "system" }?.content
        val turns = messages.filter { it.role == "user" || it.role == "assistant" }
        if (turns.isEmpty()) return ""

        return when (kind) {
            ChatTemplateKind.CHATML -> renderChatML(sys, turns)
            ChatTemplateKind.LLAMA3 -> renderLlama3(sys, turns)
            ChatTemplateKind.GEMMA -> renderGemma(sys, turns)
            ChatTemplateKind.PHI -> renderPhi(sys, turns)
            ChatTemplateKind.MISTRAL -> renderMistral(sys, turns)
            ChatTemplateKind.ALPACA -> renderAlpaca(sys, turns)
            ChatTemplateKind.HUNYUAN -> renderHunyuan(sys, turns)
        }
    }

    private fun renderChatML(sys: String?, turns: List<ChatMessage>): String {
        val sb = StringBuilder()
        if (!sys.isNullOrBlank()) {
            sb.append("<|im_start|>system\n").append(sys).append("<|im_end|>\n")
        }
        for (m in turns) {
            sb.append("<|im_start|>").append(m.role).append('\n')
                .append(m.content).append("<|im_end|>\n")
        }
        sb.append("<|im_start|>assistant\n")
        return sb.toString()
    }

    private fun renderLlama3(sys: String?, turns: List<ChatMessage>): String {
        val sb = StringBuilder("<|begin_of_text|>")
        if (!sys.isNullOrBlank()) {
            sb.append("<|start_header_id|>system<|end_header_id|>\n\n")
                .append(sys).append("<|eot_id|>")
        }
        for (m in turns) {
            sb.append("<|start_header_id|>").append(m.role).append("<|end_header_id|>\n\n")
                .append(m.content).append("<|eot_id|>")
        }
        sb.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return sb.toString()
    }

    private fun renderGemma(sys: String?, turns: List<ChatMessage>): String {
        val sb = StringBuilder()
        if (!sys.isNullOrBlank()) {
            sb.append("<start_of_turn>user\n").append(sys).append("<end_of_turn>\n")
        }
        for (m in turns) {
            val role = if (m.role == "assistant") "model" else m.role
            sb.append("<start_of_turn>").append(role).append('\n')
                .append(m.content).append("<end_of_turn>\n")
        }
        sb.append("<start_of_turn>model\n")
        return sb.toString()
    }

    private fun renderPhi(sys: String?, turns: List<ChatMessage>): String {
        val sb = StringBuilder()
        if (!sys.isNullOrBlank()) {
            sb.append("<|system|>\n").append(sys).append("<|end|>\n")
        }
        for (m in turns) {
            sb.append("<|").append(m.role).append("|>\n")
                .append(m.content).append("<|end|>\n")
        }
        sb.append("<|assistant|>\n")
        return sb.toString()
    }

    private fun renderMistral(sys: String?, turns: List<ChatMessage>): String {
        val sb = StringBuilder("<s>")
        for (m in turns) {
            sb.append("[INST] ")
            if (!sys.isNullOrBlank()) sb.append(sys).append("\n\n")
            sb.append(m.content).append(" [/INST]")
        }
        return sb.toString()
    }

    /**
     * Hy-MT2 / Hunyuan 模板（严格照 GGUF 里 tokenizer.chat_template 的语义）：
     *
     *   <｜hy_begin▁of▁sentence｜>
     *   [<system><｜hy_place▁holder▁no▁3｜>]              // 仅当有 system
     *   <｜hy_User｜>{user content}
     *   <｜hy_Assistant｜>{assistant content}<｜hy_place▁holder▁no▁2｜>
     *   ...
     *   <｜hy_Assistant｜>                              // generation prompt
     *
     * 这些 <｜hy_xxx｜> 必须作为特殊 token 被分词器整体识别。否则会被 BPE
     * 拆成普通碎片，模型无法识别对话结构，表现为收到 prompt 却立刻输出
     * eos（completion_tokens=0）。
     */
    private fun renderHunyuan(sys: String?, turns: List<ChatMessage>): String {
        val sb = StringBuilder()
        sb.append("<｜hy_begin▁of▁sentence｜>")
        if (!sys.isNullOrBlank()) {
            sb.append(sys).append("<｜hy_place▁holder▁no▁3｜>")
        }
        for (m in turns) {
            when (m.role) {
                "user" -> sb.append("<｜hy_User｜>").append(m.content)
                "assistant" -> sb.append("<｜hy_Assistant｜>").append(m.content)
                    .append("<｜hy_place▁holder▁no▁2｜>")
            }
        }
        sb.append("<｜hy_Assistant｜>")
        return sb.toString()
    }

    private fun renderAlpaca(sys: String?, turns: List<ChatMessage>): String {
        val sb = StringBuilder()
        if (!sys.isNullOrBlank()) {
            sb.append("### System:\n").append(sys).append("\n\n")
        }
        for (m in turns) {
            val label = if (m.role == "assistant") "### Assistant:" else "### User:"
            sb.append(label).append('\n').append(m.content).append("\n\n")
        }
        sb.append("### Assistant:\n")
        return sb.toString()
    }
}
