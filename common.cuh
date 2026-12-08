#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call) do{                                                \
    cudaError_t err__ = (call);                                             \
    if (err__ != cudaSuccess){                                              \
        std::fprintf(stderr, "CUDA error at %s:%d: %s (%s)\n",              \
                    __FILE__, __LINE__, cudaGetErrorString(err__),      \
                    cudaGetErrorName(err__));                               \
        std::exit(EXIT_FAILURE);                                            \
    }                                                                       \
} while(0)                                                                  \

/*
    计时函数
*/
struct GpuTimer {
    cudaEvent_t start{}, stop{};
    GpuTimer(){
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
    }

    ~GpuTimer(){
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    void tic(cudaStream_t s = nullptr) {CUDA_CHECK(cudaEventRecord(start, s));}
    float toc_ms(cudaStream_t s = nullptr) {
        CUDA_CHECK(cudaEventRecord(stop, s));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        return ms;
    }
};