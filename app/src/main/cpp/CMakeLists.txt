cmake_minimum_required(VERSION 3.18)
project(aibendi_llm C CXX)

# ---------------------------------------------------------------------------
# 用自研 hymt2 引擎替代 llama.cpp。
#
# 原因：llama.cpp 无法加载 Hy-MT2-1.8B-1.25bit（STQ1_0 三值量化内核在 PR
# #22836，至今未合并）。hymt2 是纯 C 的零依赖实现，自带 STQ1_0 / Q6_K
# 反量化、GPT-2 BPE 分词器、ARM NEON(dotprod/i8mm) 矩阵乘。
#
# 架构策略：
#   基线编译 armv8.2-a+dotprod（所有 ARMv8.2 以上设备都安全）
#   i8mm / bf16 等更高特性用函数级 __attribute__((target(...))) 隔离，
#   运行时读 /proc/cpuinfo 决定走哪条路径 —— 同一个二进制既能在
#   天玑（A55，无 i8mm）跑，也能在骁龙 8 Elite（Oryon，有 i8mm）跑。
# ---------------------------------------------------------------------------

set(HYMT2_DIR ${CMAKE_CURRENT_SOURCE_DIR}/hymt2)

set(HYMT2_SOURCES
    ${HYMT2_DIR}/gguf.c
    ${HYMT2_DIR}/tok.c
    ${HYMT2_DIR}/stq.c
    ${HYMT2_DIR}/stq_neon.c
    ${HYMT2_DIR}/stq_i8mm.c
    ${HYMT2_DIR}/q8k_neon.c
    ${HYMT2_DIR}/q6k_neon.c
    ${HYMT2_DIR}/ops.c
    ${HYMT2_DIR}/matmul.c
    ${HYMT2_DIR}/model.c
    ${HYMT2_DIR}/cpuinfo.c
    ${HYMT2_DIR}/isa.c
    ${HYMT2_DIR}/chat.c
)

add_library(llama_bridge SHARED llama_bridge.cpp ${HYMT2_SOURCES})

target_include_directories(llama_bridge PRIVATE ${HYMT2_DIR})

# 基线 ISA：只开 dotprod，保证 A55/A7x/Adreno 设备都能跑
target_compile_options(llama_bridge PRIVATE
    -O3
    -fvisibility=hidden
    -march=armv8.2-a+dotprod
)

# 按文件单独抬高 ISA：i8mm 只在这个文件里编，且用 target 属性隔离
set_source_files_properties(
    ${HYMT2_DIR}/stq_i8mm.c
    PROPERTIES COMPILE_OPTIONS "-march=armv8.6-a+i8mm+dotprod"
)

target_link_libraries(llama_bridge
    android
    log
    m
)

# 日志：把 native 日志同时写入文件（见 LogSink 说明）
target_compile_definitions(llama_bridge PRIVATE
    HYMT2_APP_LOG=1
)
