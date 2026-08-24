cmake_minimum_required(VERSION 3.18)
project(aibendi_llm C CXX)

# ---------------------------------------------------------------------------
# llama.cpp is expected as a git submodule at app/src/main/cpp/llama.cpp
#   git submodule add https://github.com/ggerganov/llama.cpp app/src/main/cpp/llama.cpp
# ---------------------------------------------------------------------------

set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL           OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS    OFF)

# Optional Vulkan GPU acceleration. Requires the Vulkan validation/loader libs
# to be present on-device (they are on most devices with a GPU driver).
set(GGML_VULKAN ON CACHE BOOL "Enable Vulkan backend" FORCE)

add_subdirectory(llama.cpp)

add_library(llama_bridge SHARED llama_bridge.cpp)

target_include_directories(llama_bridge PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/include
    ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/ggml/include
)

# NDK's android-26 libvulkan.so only exports Vulkan 1.0 symbols, but the
# ggml-vulkan backend calls 1.1 entry points (vkGetPhysicalDeviceFeatures2).
# Link against the android-28 stub; on older devices the backend will fail to
# initialize and llama.cpp falls back to the CPU backend.
if (ANDROID_ABI STREQUAL "arm64-v8a")
    set(VK_LIB_SUBDIR aarch64-linux-android)
elseif (ANDROID_ABI STREQUAL "x86_64")
    set(VK_LIB_SUBDIR x86_64-linux-android)
endif()
set(VK_LIB "${CMAKE_SYSROOT}/usr/lib/${VK_LIB_SUBDIR}/28/libvulkan.so")

target_link_libraries(llama_bridge
    llama
    ggml
    "${VK_LIB}"
    android
    log
)

target_compile_options(llama_bridge PRIVATE -O2 -fvisibility=hidden)
