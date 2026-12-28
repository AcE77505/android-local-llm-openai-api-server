# AI 本地部署（StarDeploy）

> **本仓库说明**：这是 [woaiys3/android-local-llm-openai-api-server](https://github.com/woaiys3/android-local-llm-openai-api-server) 的二次开发版本。
> 推理引擎已从 `llama.cpp` 换为自研的 **hymt2**（纯 C，零依赖），以支持 **Hy-MT2-1.8B-1.25bit** 的 `STQ1_0` 三值量化
> （该量化内核在 llama.cpp [PR #22836](https://github.com/ggml-org/llama.cpp/pull/22836)，至今未合并）。
> 同时新增日志落盘（`files/logs/app.log`）。发布产物为**未签名** APK（上游未提交 keystore）。
> 构建由 `.github/workflows/build-apk.yml` 自动完成。

**下载安装包 → [dshaa.xin/projects/stardeploy.html](https://dshaa.xin/projects/stardeploy.html)**

一个安卓 App：**一键在手机上本地部署大模型**，并暴露一个 **OpenAI 兼容的 HTTP API**（地址 + 密钥），让任何支持 OpenAI 格式的软件（桌面客户端、脚本、其它 App、网页 UI 等）都能像调用普通 API 一样调用它。

> 核心思路：手机本地用 `hymt2` 引擎推理 GGUF 模型，App 内嵌一个轻量 HTTP 服务，提供 `/v1/chat/completions` 等标准接口。

---

## 功能

- ✅ **一键本地推理**：自研 `hymt2` 引擎 + GGUF 量化模型，CPU 多线程（线程数按当前允许的核数自适应）
- ✅ **OpenAI 兼容 API**：`/v1/models`、`/v1/chat/completions`（支持流式 SSE）、`/v1/completions`
- ✅ **API Key 鉴权**：App 生成密钥，服务端校验 `Authorization: Bearer <key>` / `X-Api-Key`
- ✅ **前台服务**：切后台也能持续提供服务，通知栏显示状态
- ✅ **后台全核保活**：服务运行时挂一个 1×1 透明悬浮窗（需「显示在其他应用上层」权限），避免后台被系统压到少数核心
- ✅ **本机 / 局域网**：默认仅 `127.0.0.1`（本机其它 App 用），可一键开启局域网供其它设备访问
- ✅ **模型管理**：HuggingFace 一键下载 GGUF，或从本地存储导入
- ✅ **正确聊天模板**：自动识别 ChatML / Llama3 / Gemma / Phi / Mistral / Alpaca / Hunyuan，保证回答质量

---

## 目录结构

```
app/src/main/
├── cpp/
│   ├── CMakeLists.txt          # 编译 hymt2 引擎 + JNI 桥
│   ├── llama_bridge.cpp        # JNI 桥：加载/分词/解码/采样
│   └── hymt2/                  # 自研推理引擎（纯 C，零依赖）
└── java/com/aibendi/llm/
    ├── core/
    │   ├── inference/          # LlamaBridge(JNI) / LlamaEngine(驱动) / ChatTemplate(聊天模板)
    │   ├── model/              # ModelManager / ModelDownloader / 模型目录
    │   ├── server/             # LlmServer(NanoHTTPD) / OpenAI 兼容接口
    │   ├── service/            # 前台服务 + 状态容器
    │   ├── network/            # 局域网 IP 获取
    │   └── AppPreferences.kt   # 配置持久化
    └── ui/                     # Jetpack Compose 界面
```

---

## 环境要求

| 项目 | 要求 |
| --- | --- |
| Android Studio | 最新稳定版（推荐 Hedgehog 或更新） |
| JDK | 17 |
| NDK | 26.1.10909125（`gradle.properties`/`build.gradle.kts` 已固定） |
| CMake | 3.22.1 |
| 手机 | Android 8.0+（arm64） |

---

## 验证状态（2026-08 模拟器实测）

已在本地 x86_64 模拟器（AVD `dsh-test`, Android 8.1）完成端到端验证：

| 项目 | 结果 |
|---|---|
| 编译 | ✅ `assembleDebug` 通过（arm64-v8a + x86_64 双 ABI） |
| 安装启动 | ✅ 正常安装运行，无崩溃 |
| 主页 UI | ✅ 服务状态/接口地址/API Key/网络开关/模型列表完整显示 |
| 关于页 | ✅ 作者 woaiys3（忆梦不自知）、开源致谢、版本号 |
| 服务启动 | ✅ 前台服务 + 端口 8080 监听 |
| API 鉴权 | ✅ 无 Key→401，错误 Key→401，正确 Key→200 |
| `/v1/models` | ✅ 返回模型列表 |
| `/v1/chat/completions` | ✅ 非流式 + SSE 流式均正常，Qwen2.5-0.5B 实测输出正确 |
| 连续请求 | ✅ 每次请求独立（KV cache 自动重置） |
| 一键下载 | ✅ 魔搭（modelscope.cn）镜像源实测可达，1.5B 模型下载进度正常 |
| 自定义端口 | ✅ 端口可改（如 9090），本机/局域网地址实时联动，服务按新端口监听 |
| 复制模型 ID | ✅ 已下载模型行提供复制按钮（模型名去 .gguf，即 OpenAI `model` 字段值） |
| 深度思考 | ✅ 预置 DeepSeek-R1-Distill-1.5B，API 返回 `reasoning_content`（非流式+流式），客户端可正常显示思考过程 |
| 接入兼容性 | ✅ 支持 `Authorization: Bearer`/无前缀/`X-Api-Key` 三种鉴权；`Connection: close` 修复 keep-alive 400 错误；连续请求正常 |
| 路径宽容化 | ✅ `/v1/...`、无前缀、重复 `/v1/v1/`、尾部斜杠均接受（修复第三方客户端 404） |
| Vulkan GPU 加速 | ❌ 暂未接入（`hymt2` 引擎当前为纯 CPU 推理，界面上的「GPU 加速」开关暂时无效） |
| SSE 流式 | ✅ 流式响应保持 keep-alive（非流式 close），第三方客户端 EventSource 可正常流式解码（修复 `data: [DONE]` 被当 JSON 解析的问题） |

> 注：`app/build.gradle.kts` 的 debug 构建含 `x86_64`（本地模拟器测试用）；**release 构建只含 `arm64-v8a`**（分享给真机用户）。

## 使用说明

### 1. 准备模型

打开 App → 「模型」卡片：

- **一键下载**：点选内置的推荐模型（按手机内存自动分类），等待下载完成
- **导入本地 GGUF**：把 `.gguf` 文件放到手机，点「导入」选择它

选好模型后点主界面「启动」。

### 2. 在别的软件里接入

以常见配置方式为例（OpenAI 兼容客户端通用）：

| 配置项 | 填什么 |
| --- | --- |
| **Base URL / API 地址** | `http://127.0.0.1:8080`（本机其它 App）<br>或 `http://<手机IP>:8080`（局域网设备） |
| **API Key** | App 界面显示的 `sk-...` 密钥 |
| **模型名** | 随便填（`/v1/models` 会返回实际模型名，但请求里可不校验） |

支持这些标准接口：

```
GET  /health                    # 健康检查（无需鉴权）
GET  /v1/models                 # 模型列表
POST /v1/chat/completions       # 对话补全（支持 stream）
POST /v1/completions            # 文本补全（支持 stream）
```

鉴权方式（二选一）：

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer sk-你的密钥" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"你好"}]}'
```

### 3. 局域网访问

「网络」卡片打开「允许局域网访问」→ 手机和电脑连同一 WiFi（或手机开热点）→ 用界面显示的「局域网地址」在电脑上调用。App 会自动重启服务以应用变更。

> 安全提示：开启局域网后，同一网络内的设备都能访问。密钥仍是必填的，请妥善保管；仅在可信网络开启。

---

## 模型选型（性能 + 智力权衡）

GGUF 量化模型在「体积 / 速度 / 智力」间权衡。**按手机内存选择**（Q4_K_M 是性价比最高的量化档）：

| 手机内存 | 推荐模型 | 大小 | 说明 |
| --- | --- | --- | --- |
| ≥3GB | Qwen2.5-1.5B / Gemma-2-2B | ~1.5GB | 流畅，适合简单问答/辅助 |
| ≥4GB | Qwen2.5-3B / Llama-3.2-3B / Phi-3.5 | ~2GB | 均衡，日常够用 |
| ≥8GB | Qwen2.5-7B / Llama-3.1-8B | ~5GB | 明显更聪明，主流选择 |
| ≥12GB | Qwen2.5-14B / Phi-4-14B | ~9GB | 接近桌面端体验（需手动导入） |

**关于「智力」**：
- 同参数下，`Instruct` 版本比 base 版更会听话；Q4_K_M 量化几乎不损失能力
- 上下文长度 `n_ctx` 默认 4096，内存大可选 8192（在「模型」加载配置里调）
- 温度默认 0.8，写代码/严谨场景可降到 0.2~0.5

**关于「性能」**：
- CPU 多线程：默认 4 线程；实际线程数会按进程当前允许的核数封顶（前后台切换时自动跟随）
- GPU 加速：`hymt2` 引擎暂未接入 Vulkan，当前为纯 CPU 推理，是后续优化方向

---

## 已知限制与后续规划

- ❌ 暂不支持 `embeddings` 接口（返回 501）
- ❌ 仅支持纯文本（多模态/视觉暂不支持）
- ❌ 单请求串行（同一时刻只推理一个请求，并发请求会排队）
- ⬜ 流式输出的 `stop` 序列截断是「生成后裁剪」，非实时中断（对特殊 token 型停止符无影响）
- ⬜ 同时加载多个模型、按 `model` 字段路由
- ⬜ Vulkan/GPU 后端（`hymt2` 引擎暂未接入）
- ⬜ 量化/自定义参数界面

---

## 技术选型说明

| 组件 | 选型 | 理由 |
| --- | --- | --- |
| 推理引擎 | `hymt2`（自研） | 支持 Hy-MT2 的 `STQ1_0` 三值量化（官方 llama.cpp 尚未支持），纯 C 零依赖 |
| HTTP 服务 | `NanoHTTPD` | 纯 Java 嵌入式服务器，无额外依赖，够用且轻量 |
| 模型格式 | GGUF（Q4_K_M） | 内存占用与质量的最佳平衡点 |
| UI | Jetpack Compose | 现代声明式 UI，开发效率高 |
| 下载 | OkHttp | 支持流式进度、断点友好（后续可加断点续传） |
