
#include <vector>
#include <cmath>
#include "common.cuh"


__global__ void axpy_grid_stride(float a, const float* __restrict__ x,
                               float* __restrict__ y, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = tid; i < n; i += stride) {
        y[i] = a * x[i] + y[i];
    }
}

int main() {
    constexpr int N = 1 << 25; // ~33.5M floats (~128MB per array)
    constexpr size_t bytes = static_cast<size_t>(N) * sizeof(float);

    // 1. Pageable host memory
    std::vector<float> h_x_pageable(N, 2.0f);
    std::vector<float> h_y_pageable(N, 1.0f);

    float *d_x = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));

    GpuTimer timer;
    timer.tic();
    CUDA_CHECK(cudaMemcpy(d_x, h_x_pageable.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y_pageable.data(), bytes, cudaMemcpyHostToDevice));
    float pageable_h2d_ms = timer.toc_ms();

    int threads = 256;
    // 固定 Grid 大小，通过 grid-stride loop 覆盖全量数据
    int blocks = 256;
    timer.tic();
    axpy_grid_stride<<<blocks, threads>>>(3.0f, d_x, d_y, N);
    CUDA_CHECK(cudaGetLastError());
    float kernel_ms = timer.toc_ms();

    CUDA_CHECK(cudaMemcpy(h_y_pageable.data(), d_y, bytes, cudaMemcpyDeviceToHost));

    // 2. Pinned host memory
    float *h_x_pinned = nullptr, *h_y_pinned = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_x_pinned, bytes));
    CUDA_CHECK(cudaMallocHost(&h_y_pinned, bytes));
    for (int i = 0; i < N; ++i) {
        h_x_pinned[i] = 2.0f;
        h_y_pinned[i] = 1.0f;
    }

    CUDA_CHECK(cudaMemset(d_y, 0, bytes));
    CUDA_CHECK(cudaMemcpy(d_y, h_y_pinned, bytes, cudaMemcpyHostToDevice));
    timer.tic();
    CUDA_CHECK(cudaMemcpy(d_x, h_x_pinned, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y_pinned, bytes, cudaMemcpyHostToDevice));
    float pinned_h2d_ms = timer.toc_ms();

    // 校验结果: 3.0 * 2.0 + 1.0 = 7.0
    float max_err = 0.0f;
    for (int i = 0; i < N; ++i) {
        max_err = std::fmax(max_err, std::fabs(h_y_pageable[i] - 7.0f));
    }

    std::printf("Max error: %e\n", max_err);
    std::printf("Pageable H2D (2x %.1f MB): %.3f ms\n", bytes / 1e6, pageable_h2d_ms);
    std::printf("Pinned   H2D (2x %.1f MB): %.3f ms\n", bytes / 1e6, pinned_h2d_ms);
    std::printf("Kernel time: %.3f ms\n", kernel_ms);

    CUDA_CHECK(cudaFreeHost(h_x_pinned));
    CUDA_CHECK(cudaFreeHost(h_y_pinned));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    return 0;
}