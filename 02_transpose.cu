
#include <vector>
#include <cmath>
#include "common.cuh"

constexpr int TILE_DIM = 32;
constexpr int BLOCK_ROW = 8;//每个block处理32*32的tile, 每个线程处理4行

template<bool USE_PADDING>
__global__ void transposed_shared(const float* __restrict__ input, float* __restrict__ output, int width, int height)
{
    // 申请共享内存 32*32
    constexpr int PAD = USE_PADDING ? 1 : 0;
    __shared__ float tile[TILE_DIM][TILE_DIM + PAD];

    // 每个block处理32*32的tile,所以转置前block的坐标
    int x_i = blockIdx.x * TILE_DIM + threadIdx.x;
    int y_i = blockIdx.y * TILE_DIM + threadIdx.y;

    // 合并读全局内存 -> 写入共享内存: 每个线程读取4行的同列数据，比如(0，0)->(4,0)->(8,0)->(12,0)
    #pragma unroll
    for (int j = 0; j < TILE_DIM; j+=BLOCK_ROW)
    {
        int r = y_i + j;
        if (r < height && x_i < width)
        {
            tile[threadIdx.y + j][threadIdx.x] = input[r * width + x_i];
        }
    }
    __syncthreads();

    //转置后block的坐标；
    int x_o = blockIdx.y * TILE_DIM + threadIdx.x;
    int y_o = blockIdx.x * TILE_DIM + threadIdx.y;
    for (int j = 0; j < TILE_DIM; j+=BLOCK_ROW)
    {
        int r = y_o + j;
        if (r < width && x_o < height) // 维度也要一起交换
        {
            // 注意: tile[col][row] 实现转置；若 USE_PADDING==false，同 warp 内 threadIdx.x 变化时
            // 访问 tile[...][threadIdx.x] 会在同一 bank 产生冲突
            output[r*height + x_o] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

int main()
{
    constexpr int ROWS = 4096;
    constexpr int COLS = 4096;
    constexpr size_t BYTES = static_cast<size_t>(ROWS*COLS*sizeof(float));

    std::vector<float> h_i(ROWS*COLS);
    for (size_t i = 0; i < ROWS*COLS; i++)
    {
        h_i[i] = (i % 101) * 0.1f;
    }

    //申请设备内存
    float* d_i = nullptr;
    float* d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_i, BYTES));
    CUDA_CHECK(cudaMalloc(&d_o, BYTES));

    //从主机拷贝到设备
    CUDA_CHECK(cudaMemcpy(d_i, h_i.data(), BYTES, cudaMemcpyHostToDevice));

    //设置网格和块的尺寸
    dim3 block(TILE_DIM, BLOCK_ROW);
    dim3 grid((COLS + TILE_DIM - 1) / TILE_DIM, (ROWS + TILE_DIM - 1) / TILE_DIM);//注意第一维是行，用COLS来算
    

    //预热
    transposed_shared<false><<<grid, block>>>(d_i, d_o, ROWS, COLS);
    transposed_shared<true><<<grid, block>>>(d_i, d_o, ROWS, COLS);
    CUDA_CHECK(cudaDeviceSynchronize());

    //启动核函数
    GpuTimer timer;
    timer.tic();
    for (int i = 0; i < 20; i++)
    {
        transposed_shared<false><<<grid, block>>>(d_i, d_o, ROWS, COLS);
    }
    float ms_nopad = timer.toc_ms() / 20.0f;

    timer.tic();
    for (int i = 0; i < 20; i++)
    {
        transposed_shared<true><<<grid, block>>>(d_i, d_o, ROWS, COLS);
    }
    float ms_pad = timer.toc_ms() / 20.0f;

    //从设备拷贝到主机
    std::vector<float> h_o(ROWS*COLS);
    CUDA_CHECK(cudaMemcpy(h_o.data(), d_o, BYTES, cudaMemcpyDeviceToHost));

    //随机抽查正确性
    float max_err = 0.0f;
    for (int i = 0; i < ROWS; i += 17)
    {
        for (int j = 0; j < COLS; j += 19)
        {
            float a = h_i[i*COLS + j];
            float b = h_o[j*ROWS + i];
            max_err = std::fmax(max_err, std::fabs(a-b));
        }
    }

    //有效数据读写总量
    double gb_moved = 2.0 * static_cast<double>(BYTES) / 1e9;
    std::printf("max sample error is: %.3e\n", max_err);
    std::printf("No-pad avg: %.3f ms (%.2f GB/s)\n", ms_nopad, gb_moved / (ms_nopad / 1e3));
    std::printf("Pad avg: %.3f ms (%.2f GB/s)\n", ms_pad, gb_moved / (ms_pad / 1e3));
}