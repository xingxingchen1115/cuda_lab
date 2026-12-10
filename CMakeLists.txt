
cmake_minimum_required(VERSION 3.20)
project(cuda_lab LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# 4090 可用 89
# 1060 可用 61
set(CMAKE_CUDA_ARCHITECTURES 61;89)

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --expt-relaxed-constexpr -g -lineinfo")


message(STATUS "CMAKE_CUDA_COMPILER: ${CMAKE_CUDA_COMPILER}")
message(STATUS "CMAKE_CUDA_STANDARD: ${CMAKE_CUDA_STANDARD}")
message(STATUS "CMAKE_CUDA_ARCHITECTURES: ${CMAKE_CUDA_ARCHITECTURES}")

add_executable(01_vec_add 01_vec_add.cu)
add_executable(02_transpose 02_transpose.cu)