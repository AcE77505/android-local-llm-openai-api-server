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

**实测**（本机 4×A76 + 4×A55，`-O3 -march=armv8.2-a+dotprod`，单次纯 CPU）：

| prompt token | 改前 | 改后 | 加速 |
|---|---|---|---|
| 8 | 4788 ms | 1017 ms | 4.7× |
| 40 | 24408 ms | 3725 ms | 6.6× |
| 120 | 76266 ms | 12465 ms | 6.1× |

**数值一致性**：新旧实现逐元素对比 logits，120818 个值 **完全相同**
（max abs diff = 0）；增量生成 8 步的 KV cache 路径同样 966544 个值全部相同。
生成阶段（单 token 步进）速度未退化（约 590 ms/step，与改前持平）。

**仍未做**：注意力仍是逐 token 的标量循环（试过向量化，无收益且改变累加顺序，见「6b」）；
`lm_head` 的 Q6_K 已改 NEON，见「6b」。

### 6b. Q6_K NEON 反量化（lm_head 提速）

`lm_head` 复用 `token_embd`（Q6_K，193.6 MB，120818 行 × 2048），每次生成
都要把整张表过一遍。原来走的是标量 `dequant_q6k_row` + 标量点积，单次约
200 ms，是生成阶段（单 token 步进）最大的单项开销。

改动：新增 `q6k_neon.c/.h`（`q6k_dequant_row_neon`），`matvec` 的 Q6_K 路径
改用 NEON 解包 + NEON 点积。

实测（全核）：`lm_head` 单次 **212.6 → 66.1 ms**，生成单步 **670 → 422 ms**。

数值：**反量化本身与标量版逐位相同**（256/256 完全一致，单独写测试验证过）。
整条 logits 有 ~1.8e-5 的差异，来源是 NEON 点积的 4 路累加顺序（fp32 舍入），
argmax 与 top5 不变。

**试过但放弃**：把注意力内层（score 点积 / 加权求和）也换成 NEON。
实测没有性能收益（注意力量占比很小，8 token→120 token 的 prefill 每 token
耗时反而下降，说明它不是 O(n²) 主导），但因累加顺序改变，经 32 层放大后
logits 最大偏差达到 0.52，故不采用，保持标量累加顺序。

### 7. 后台可用核数自适应（无 root）

**现象**：App 退到后台后，Android 把它挪到 `cpuset/background` 组，本机该组
只允许 CPU 0-1，而配置的线程数是 4。线程数超过允许核数时，线程会在同步点
互相等，性能崩坏（参见 ggtts #236、fanakai/den #27：4 核可用时用 6/8 线程，
decode 从 31.7 tok/s 掉到 0.25 tok/s）。

**为什么不能用 root 解决**：设备虽已 root，但用户设备普遍没有。cpuset 由系统
按进程状态设置，非 root 无法修改（实测 `sched_setaffinity(0-7)` 返回 0 但
实际仍被限制在 0-1，cpuset 是硬限制）。

**修法**（来自 fanakai/den #27「Pick threads from the cores Android allows」）：

| 位置 | 改动 |
|---|---|
| `cpuinfo.c` | 新增 `cpu_allowed_count()` / `cpu_allowed_list()`：读 `sched_getaffinity` 拿**此刻**允许的核。不能用 `sysconf(_SC_NPROCESSORS_ONLN)` 或 Java 的 `availableProcessors()` —— 它们恒报系统总核数（8），与实际可用核不一致 |
| `matmul.c` | 新增 `matvec_refresh_threads()`：把线程数封顶到当前允许的核数；`g_rec_threads` 与生效值分开存，避免封顶结果污染推荐值（否则回到前台恢复不了） |
| `model.c` | `model_forward` 开头调用 `matvec_refresh_threads()` —— 每次前向都重算，cpuset 变了能立刻跟上 |
| `llama_bridge.cpp` | 加载日志里打印 `allowed_cpus` 与可用核列表，便于排查 |

**实测**（本机，bench）：

| 场景 | allowed | 生效线程 | prefill 8 token |
|---|---|---|---|
| 全核 | 8 (`0-7`) | 8 | 880 ms |
| 后台（限 2 核）配置 threads=8 | 2 (`0-1`) | 2 | 2876 → 2064 ms |
| 后台（限 2 核）配置 threads=4 | 2 (`0-1`) | 2 | 2666 ms |
| 限 1 核 | 1 (`0`) | 1 | 3439 ms |

数值一致性：全核与 2 核下 logits 均与改前逐元素相同（0 差异）。

### 8. 后台全核：1x1 悬浮窗保活 + UTF-8 请求体修复

**悬浮窗保活**（移植自 `oopnv70-lab/FloatingWindowDemo` 的
`FloatingWindowService` / `OverlayPermission`，去掉拖动/点击/关闭按钮）

本机实测：`bin.mt.plus` 带一个可见的 `TYPE_APPLICATION_OVERLAY` 窗口、
两个 Activity 窗口都 `isVisible=false`、它也不是前台焦点，但
`schedGroup=2` → `cpuset/foreground`（0-7）；而 `com.aibendi.llm` 只有
前台服务（`schedGroup=0` → `/background` 0-1）。两者 `oom=200`、
`curProcState=5` 完全一致，唯一差别就是 `hasOverlayUi=true`。

改动：

| 文件 | 内容 |
|---|---|
| `AndroidManifest.xml` | 加 `SYSTEM_ALERT_WINDOW` 权限 |
| `core/service/OverlayKeepAlive.kt`（新） | 1x1 透明窗口：`TYPE_APPLICATION_OVERLAY`（API 26+）/`TYPE_PHONE` 回退；`FLAG_NOT_FOCUSABLE or FLAG_NOT_TOUCHABLE or FLAG_LAYOUT_NO_LIMITS`；`addView` 失败兜底；`canDrawOverlays` / `requestPermission` |
| `core/service/LlmForegroundService.kt` | `startServer()` 里 `OverlayKeepAlive.show()`，`stopServer()`/`onDestroy()` 里 `hide()` |
| `ui/MainScreen.kt` | 新增「后台全核（悬浮窗保活）」卡片，未授权时给「去授权」按钮跳系统设置 |

注意：`SYSTEM_ALERT_WINDOW` 必须用户手动授权（系统设置 → 显示在其他应用上层），
且这是本机/华为 ROM 的实测结论，不是 AOSP 保证（AOSP 中 overlay 只给
`SCHED_GROUP_DEFAULT`）。

**装上新 APK、授权并重启服务后的实测**（App 不在前台，焦点在别的 App）：

| 项 | 值 |
|---|---|
| 焦点窗口 | 其他 App（本 App 不在前台） |
| `setSchedGroup` | **2**（改前 0） |
| cpuset / schedtune | `/foreground` |
| `Cpus_allowed_list` | **`0-7`**（29 个线程全部 0-7） |
| `hasOverlayUi` | true |
| 悬浮窗 | `(1x1) ty=APPLICATION_OVERLAY fl=NOT_FOCUSABLE NOT_TOUCHABLE LAYOUT_NO_LIMITS` |

同一翻译请求（11 prompt / 6 completion）耗时从 2 核时的 9.7 s 降到 **5.7 s**，
与全核基线一致。注意 `nThreads` 配置默认是 4 且界面没有入口，所以当前是
4 线程跑在 8 个允许核上（`matvec_refresh_threads` 取 `min(配置, allowed)`）。

**UTF-8 请求体修复**（`LlmServer.readBody`）

NanoHTTPD 2.3.1 的 `parseBody()` 用 `ContentType.getEncoding()` 解码 body：
`Content-Type` 没带 `charset=` 时它退到 **US-ASCII**，非 ASCII 字节被替换成
U+FFFD（不可逆）。实测同一句中文：`json.dumps`（`\uXXXX` 转义）`prompt_tokens=11`
且译文正确；原始 UTF-8 `prompt_tokens=17` 且输出乱掉。

改为直接从 `session.inputStream` 读 `content-length` 个原始字节、按 UTF-8 解码
（等价于给 Content-Type 补 `charset=utf-8`，但不要求客户端写）。

**实测（装新 APK 后）**：原始 UTF-8 body 的 `prompt_tokens` 由 17 变回 11，
译文恢复为 `The weather is nice today.`；`你好` 由 5 变回 4。与 `\uXXXX`
转义写法结果一致。

### 9. 同频大小核识别 + decode 绑核（decode ×1.5~2.1）

**问题**：`cpuinfo.c` 原来只按 `cpuinfo_max_freq` 聚类判大小核。有的 SoC 大小核
**同频**——本机实测 4×Cortex-A55（`CPU part 0xd05`，`cpu_capacity=365`）+
4×Cortex-A76（`0xd0b`，`cpu_capacity=1024`），主频全是 2000 MHz。按频率分不开，
于是被判成"同构 8 核"→ 8 线程、每条 matmul 输出行**平均**切 8 份 →
A76 线程干完在 `pthread_join` 上等 A55 线程。实测整进程 `taskset` 限到 4 个大核
（0xf0）后 decode 单步显著变快（见下表），说明这就是瓶颈。

**修法**：

| 位置 | 改动 |
|---|---|
| `cpuinfo.c` | 优先读 `/sys/devices/system/cpu/cpuN/cpu_capacity`（同频大小核只有它能区分）；取 `>= 最快核 50%` 为"性能层"，写入 `big_mask`；读不到才退回按频率聚类；`recommended_threads` = 性能层核数 |
| `cpuinfo.c` | 新增 `cpu_compute_mask()`：性能层 ∩ 当前 `sched_getaffinity` 允许的核；交集为空（后台只剩小核）退回允许集全体；同构芯片返回 0（不限制） |
| `matmul.c` | 新增 `bind_self()`：`matvec`/`matmul_batch` 里调用线程 + 每个 worker 线程 `sched_setaffinity` 绑到 `cpu_compute_mask()` |
| `matmul.c` | `matvec_refresh_threads()` 再按"允许且属于性能层"的核数封顶线程数 |
| `llama_bridge.cpp` | 启动/加载日志打印 `big=`、`perf_mask=` |

**实测**（同一份源码 A/B：`speed4` 20 步 decode，24 token prefill）：

| 版本 | prefill 24 | decode 20 步 |
|---|---|---|
| 改前（8 线程/8 核） | 1.80–2.03 s | 0.414–0.425 s/tok |
| 改后（4 线程/4 大核，绑核） | 1.34–1.36 s | 0.270–0.282 s/tok |
| 对照：改前源码 `taskset f0` | — | 0.275–0.280 s/tok（与改后一致） |

即：改后自带绑核的效果 = 用 `taskset` 手动限大核，**decode 约 1.5×**（本机某次
`hymt2-cli` 差值测量看到 2.1×，不同轮次波动较大，以 `speed4` 同轮 A/B 为准）。
prefill 也顺带变快（batched 路径同样绑大核、4 线程）。

**注意**：`matvec_refresh_threads` 的后台 cpuset 自适应仍生效——后台只允许
`0-1`（小核）时，`cpu_compute_mask` 交集为空 → 退回允许集，仍是 2 线程。

## 没做什么 / 未验证

### 未实现

- **Vulkan / GPU 加速**：未接入。`llama.cpp` 的 Vulkan 后端要求 Vulkan 1.2 core 特性（timeline semaphore 等），且其 `ggml-vulkan` 并无 `STQ1_0` 的 shader 实现，需要自行编写 shader。当前 APK 为纯 CPU 推理。
- **OpenCL 路径**：仅做了能力探测，未实现 kernel（同样需要自行编写 `STQ1_0` 的 OpenCL kernel）。
- **线程池**：每个 matmul 仍单独创建线程。按运算量估算，线程创建/回收开销占比很小（个位数百分比），故未做。
- ~~Q6_K 的 NEON kernel~~：已重新实现并接入主路径，见「6b」。

### 未验证

- **真机端到端**：已在真机上通过 HTTP 验证（App 安装新 APK 后，`/v1/chat/completions` 返回正确译文 `The weather is nice today.`，usage 正常；chat template、预填充批量化、Q6_K NEON、UTF-8 解码均在真机上生效）。未做的是 App **界面交互**层面的走查。engine 层数值一致性另有本机 CLI 逐元素比对 logits 为证。
- **i8mm 路径**：kernel 已写好并可编译，但在支持 i8mm 的 CPU 上**未做过实测**。
- **性能**：生成阶段 4 大核约 0.27 s/step（改前 8 核等分约 0.42 s/step）、2 核约 2.1 s/step（单 token 步进，取决于 SoC 与散热）；prefill 速度见「6. 预填充批量化」、lm_head/生成单步见「6b Q6_K NEON」的实测表。**未与 `llama.cpp` 在同机型做严格对比**。
- **并发**：服务端推理为串行（单模型上下文互斥），并发请求会排队。

### 已知问题

- ~~首次请求耗时偏高~~：已修复，见上文「6. 预填充批量化」。
- App 的 `nThreads` 默认 4，界面没有可调入口。**不要**为了"吃满 8 核"把默认改大：
  本机是 4×A76 + 4×A55 **同频**大小核，线程数超过性能层核数（4）只会让大核线程
  去等小核线程（见「9」）。现由 `cpu_compute_mask()` 绑大核 + `matvec_refresh_threads`
  封顶到性能层核数兜底。
- 上游 `ChatTemplate` 的 `detectFromName()` 在模型名不含 `hy-mt` / `hunyuan` / `hymt` 时才回退到 ChatML 猜测；若用户导入其他 Hunyuan 系列模型，需确认名称匹配生效。

---

## 发布与签名

- 发布产物为**未签名 APK**。上游仓库未提交 keystore（`.gitignore` 屏蔽 `*.keystore`）。
- 若上游日后提供 keystore，CI 会自动改为签名构建（`build.gradle.kts` 已做条件判断）。

## 许可

上游项目为 MIT License。hymt2 引擎为本分支新增实现，随本仓库以相同许可分发。模型权重不在本仓库内，遵循其各自许可。
