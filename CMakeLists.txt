cmake_minimum_required(VERSION 3.20)
project(cuda_lab LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 架构：4090 sm_89；1060 sm_61，按需删减
set(CMAKE_CUDA_ARCHITECTURES 89)

# 公共 CUDA 基础 flag，所有配置都带上
set(CUDA_COMMON_FLAGS "--expt-relaxed-constexpr")

# --------------------------
# 按构建类型区分
# --------------------------
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    # Debug：不做性能分析，关闭额外 profiling 标记
    set(CMAKE_CUDA_FLAGS "${CUDA_COMMON_FLAGS}")

elseif(CMAKE_BUILD_TYPE STREQUAL "Release")
    # Release：默认优化，加 lineinfo 方便轻量看源码映射
    set(CMAKE_CUDA_FLAGS "${CUDA_COMMON_FLAGS} -g -lineinfo")

elseif(CMAKE_BUILD_TYPE STREQUAL "Profiling")
    # 专门给 ncu：设备端强优化 + lineinfo；主机侧不要 Debug RTC
    set(CMAKE_CUDA_FLAGS "${CUDA_COMMON_FLAGS} -O3 -g -lineinfo")

    if(MSVC)
        # Windows MSVC：关闭 RTC、去掉 incompatible debug 检查
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/RTC->>)
    endif()
endif()

# 平台差异化主机编译器选项
if(MSVC)
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
else()
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)
endif()

message(STATUS "CMAKE_CUDA_COMPILER: ${CMAKE_CUDA_COMPILER}")
message(STATUS "CMAKE_CUDA_STANDARD: ${CMAKE_CUDA_STANDARD}")
message(STATUS "CMAKE_CUDA_ARCHITECTURES: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "CMAKE_BUILD_TYPE: ${CMAKE_BUILD_TYPE}")

# 目标
add_executable(01_vec_add 01_vec_add.cu)
add_executable(02_transpose 02_transpose.cu)
add_executable(02_transpose_swizzle 02_transpose_swizzle.cu)

target_link_libraries(01_vec_add PRIVATE CUDA::cudart)
target_link_libraries(02_transpose PRIVATE CUDA::cudart)
target_link_libraries(02_transpose_swizzle PRIVATE CUDA::cudart)
