# hymt2 引擎改造：做了什么、没做什么

> 本文记录本分支相对上游 `woaiys3/android-local-llm-openai-api-server` 的改动、验证状态与已知缺口，供维护者接手参考。

## 背景

上游使用 `llama.cpp` 作为推理引擎。`llama.cpp` 目前**不支持** Hy-MT2-1.8B-1.25bit 所用的 `STQ1_0` 三值量化格式：该格式的内核只存在于 [ggml-org/llama.cpp#22836](https://github.com/ggml-org/llama.cpp/pull/22836)（截至撰写时仍未合并），而上游把 type id 42 解释为 `GGML_TYPE_Q2_0`，因此官方 llama.cpp 发行版无法加载该 GGUF。

本分支把推理引擎替换为自研的 **hymt2**（纯 C，零第三方依赖），以实现对 `STQ1_0` 的完整支持，并顺带补强若干上游缺陷。

---

## 做了什么

### 1. 推理引擎替换（核心）

- 新增 `app/src/main/cpp/hymt2/`，纯 C 实现，无外部依赖。
- 删除 `llama.cpp` git 子模块（`.gitmodules` 与 `app/src/main/cpp/llama.cpp/`）。
- `llama_bridge.cpp` 改为调用 hymt2，**JNI 签名保持不变**，Kotlin 层零改动。
- 支持 **Hy-MT2-1.8B-1.25bit**：
  - `STQ1_0` 反量化（42 字节 / 256 权重，1.3125 bpw，"3:4 稀疏"三值格式）
  - `Q6_K` 反量化（`token_embd` / `lm_head`）
  - F32 权重（各层 norm）
- 计算路径（运行时按 CPU 能力选择，回退安全）：
  - **NEON dotprod**（`sdot`）为基线，`-march=armv8.2-a+dotprod`
  - **i8mm**（`vmmlaq_s32`）可选，独立编译单元 + 运行时探测（`/proc/cpuinfo`），仅在做 `+i8mm` 的 CPU 上启用
  - 多线程矩阵乘 + 大小核拓扑感知的线程数选择
- `STQ1_0` 的整数点积以 `q8_K` 量化激活为输入，避免把权重展开成 fp32 再计算（内存流量约降为 1/24）。

### 2. 日志落盘（新增）

上游只有 `__android_log_print`（写 logcat），本分支新增文件日志：

- 位置：`files/logs/app.log`，4 MB 轮转为 `app.log.old`
- 内容：进程启动、模型加载（含耗时）、生成统计（prompt/output token 数、耗时）、未捕获异常
- 接入点：`AiBendiApp.onCreate`、`LlamaEngine` 的 load / unload / generate

### 3. Chat template 修复

上游 `ChatTemplate` 只支持 6 种模板（ChatML / Llama3 / Gemma / Phi / Mistral / Alpaca），**缺少 Hy-MT2 所用的 Hunyuan 格式**。后果是 prompt 被按 ChatML 渲染，`<|im_start|>` 等 token 在 Hy-MT2 词表中不存在、被 BPE 拆成碎片，模型无法识别对话结构，**收到请求后立即输出 eos，返回空结果**。

修复：新增 `HUNYUAN` 类型，`detect()` 优先识别 `hy_User` / `hy_Assistant` / `hy_begin`，新增 `renderHunyuan()` 严格按 GGUF 内嵌模板渲染。

> 注：正确渲染后 prompt 的 token 数由 38 降为 24，首个生成 token 由 eos 变为正常文本。

### 4. 构建与 CI

- 新增 `.github/workflows/build-apk.yml`：在 GitHub 上自动构建 release APK 并上传为 artifact / Release 附件。
- 修复上游缺失的构建文件与配置（见下节"顺带修掉的上游缺陷"）。

### 5. 顺带修掉的上游缺陷

| 缺陷 | 处理 |
|---|---|
| 未提交 `gradlew` 脚本 | 已补上，并在 CI 用 `setup-gradle` 提供系统 Gradle 兜底 |
| 未提交 `gradle-wrapper.jar` | 同上（改用系统 Gradle 规避） |
| `build.gradle.kts` 硬编码某 Windows 本机路径（`C:/Android/.../ninja.exe`） | 删除 |
| `build.gradle.kts` 引用未提交的 `release.keystore` | 改为条件式：存在则用，不存在则产出未签名 APK |
| `debug` 构建配置里含 x86_64 ABI（CI 中徒增编译量） | 移除 |
| `android-actions/setup-android@v3` 与 runner 预装 SDK 版本冲突 | 改用 runner 自带 SDK 安装 NDK/CMake |

---

### 6. 预填充批量化（修复首请求慢）

**问题**：`model_forward` 对 prompt 里的每个 token 各跑一次完整的 32 层前向，
每层都要把该层全部量化权重重新解码一遍。整份权重 461 MB，prompt 有多少 token
就从头读多少遍，所以耗时随 prompt 长度线性叠加（8 token 约 5.5 s，40 token 约 24 s，
120 token 约 76 s）。表现为"第一个请求特别慢"。

**改动**：

| 位置 | 改动 |
|---|---|
| `matmul.c` | 新增 `matmul_batch()`：外层按输出行并行，**每行只解码一次**，再对 n_tok 个 token 各做一次点积 |
| `stq_neon.c` | 新增 `stq_matvec_neon_q8_batch()`：把单 token 版里与点积绑在一起的 decode（`vqtbl` 查表 + 移位，约 30 条指令）单独抽出来，结果落进 256 字节 int8 三值缓冲供 n_tok 个 token 共用 |
| `model.c` | 前向改为真批量：qkv / wo / gate / up / down 全部走 `matmul_batch`；激活工作区在 `model_load` 一次性分配，前向过程中不再 malloc |
| `model.c` | **只对最后一个 token 算 lm_head**。词表 120818 行、Q6_K 反量化，单次就要约 200 ms，中间 token 算它纯属浪费 |
| `ops.c` | RoPE 的 cos/sin 按位置预计算一次；旧实现每个 head、每一层都重算 `pow`/`cos`/`sin` |
| `model.h` / `model.c` | `model_forward` 改为返回内部 logits 缓冲（调用方不再 free）；超过 64 token 自动分块 |

**实测**（本机 Cortex-A55，`-O3 -march=armv8.2-a+dotprod`，单次纯 CPU）：

| prompt token | 改前 | 改后 | 加速 |
|---|---|---|---|
| 8 | 4788 ms | 1017 ms | 4.7× |
| 40 | 24408 ms | 3725 ms | 6.6× |
| 120 | 76266 ms | 12465 ms | 6.1× |

**数值一致性**：新旧实现逐元素对比 logits，120818 个值 **完全相同**
（max abs diff = 0）；增量生成 8 步的 KV cache 路径同样 966544 个值全部相同。
生成阶段（单 token 步进）速度未退化（约 590 ms/step，与改前持平）。

**仍未做**：注意力仍是逐 token 的标量循环；`lm_head` 的 Q6_K 仍是标量反量化
（单次约 200 ms，已是当前 prefill 中占比最大的一项）。

## 没做什么 / 未验证

### 未实现

- **Vulkan / GPU 加速**：未接入。`llama.cpp` 的 Vulkan 后端要求 Vulkan 1.2 core 特性（timeline semaphore 等），且其 `ggml-vulkan` 并无 `STQ1_0` 的 shader 实现，需要自行编写 shader。当前 APK 为纯 CPU 推理。
- **OpenCL 路径**：仅做了能力探测，未实现 kernel（同样需要自行编写 `STQ1_0` 的 OpenCL kernel）。
- **线程池**：每个 matmul 仍单独创建线程。按运算量估算，线程创建/回收开销占比很小（个位数百分比），故未做。
- **Q6_K 的 NEON kernel**：写过一版但不正确（通道到 scale 的映射搞错），已放弃。评估其收益仅约 4–5%，不值得冒正确性风险。文件保留但未接入主路径。

### 未验证

- **真机端到端**：APK 的构建、`.so` 打包、JNI 符号导出均已验证；**App 安装后能否完整加载模型并输出正确译文，尚未在修复后的版本上确认**。Chat template 与预填充批量化两项修复的正确性均由本机 CLI 对同一 GGUF 逐元素比对 logits 证明（数值完全相同），但未在 App 内端到端跑通。
- **i8mm 路径**：kernel 已写好并可编译，但在支持 i8mm 的 CPU 上**未做过实测**。
- **性能**：生成阶段约 0.6 s/token（单 token 步进，取决于 SoC 与散热）；prefill 速度见「6. 预填充批量化」的实测表。**未与 `llama.cpp` 在同机型做严格对比**。
- **并发**：服务端推理为串行（单模型上下文互斥），并发请求会排队。

### 已知问题

- ~~首次请求耗时偏高~~：已修复，见上文「6. 预填充批量化」。
- 上游 `ChatTemplate` 的 `detectFromName()` 在模型名不含 `hy-mt` / `hunyuan` / `hymt` 时才回退到 ChatML 猜测；若用户导入其他 Hunyuan 系列模型，需确认名称匹配生效。

---

## 发布与签名

- 发布产物为**未签名 APK**。上游仓库未提交 keystore（`.gitignore` 屏蔽 `*.keystore`）。
- 若上游日后提供 keystore，CI 会自动改为签名构建（`build.gradle.kts` 已做条件判断）。

## 许可

上游项目为 MIT License。hymt2 引擎为本分支新增实现，随本仓库以相同许可分发。模型权重不在本仓库内，遵循其各自许可。
