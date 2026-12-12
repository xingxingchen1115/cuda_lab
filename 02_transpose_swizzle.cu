
#include <vector>
#include <cmath>
#include "common.cuh"


constexpr int TILE_DIM = 32;
constexpr int BLOCK_ROWS = 8;

__global__ void transposeSwizzle(float* __restrict__ output, const float* __restrict__ input, int width, int height) 
{
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    __shared__ float tile[TILE_DIM][TILE_DIM];

    for (int i = 0; i < TILE_DIM; i += BLOCK_ROWS)//i是步进循环变量，不是tile内部行号
    {
        int j = i + y;
        int row = threadIdx.y + i;//row是tile内部逻辑行
        if (x < width && j < height)
        {
            //从全局内存加载到共享内存
            //swizzle the memory access pattern for coalescing
            int swizzle_x = threadIdx.x ^ row;
            tile[threadIdx.y + i][swizzle_x] = input[j * width + x];
        }
    }
    __syncthreads();

    //转置后block的坐标
    int x_o= blockIdx.y * TILE_DIM + threadIdx.x;
    int y_o= blockIdx.x * TILE_DIM + threadIdx.y;

    //从共享内存写回全局内存
    for (int i = 0; i < TILE_DIM; i += BLOCK_ROWS)
    {
        int j = i + y_o;
        int col_t = threadIdx.y + i;
        if (x_o < height && j < width)
        {
            int row_t = threadIdx.x;
            int swizzle_x = col_t ^ row_t;
            // 转置前tile[threadIdx.y + i][swizzle_x], 逻辑位置是(tr, tc)，tile本身是物理位置
            // 转置后的逻辑位置是(tc, tr)，对应swizzle之后的tile物理位置tile[tc][tr^tc], 其中tc = threadIdx.x, tr = threadIdx.y + i。因此tile[threadIdx.x][(threadIdx.y + i) ^ threadIdx.x]
            output[j * height + x_o] = tile[threadIdx.x][swizzle_x];
        }
    }
}

int main()
{
    //定义矩阵A的size
    constexpr int COLS = 1024;
    constexpr int ROWS = 1024;

    //矩阵A初始化
    std::vector<float> h_A(ROWS*COLS);
    for (int i = 0; i < ROWS*COLS; i++)
    {
        h_A[i] = (i % 101) * 0.1f;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  
    }

    //申请设备内存
    float* d_A = nullptr;
    float* d_B = nullptr;
    constexpr size_t BYTES = static_cast<size_t>(ROWS*COLS*sizeof(float));
    CUDA_CHECK(cudaMalloc(&d_A, BYTES));
    CUDA_CHECK(cudaMalloc(&d_B, BYTES));

    //从主机拷贝到设备
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), BYTES, cudaMemcpyHostToDevice));

    //设置网格和块的尺寸
    dim3 grid((COLS + TILE_DIM - 1) / TILE_DIM,  (ROWS + TILE_DIM - 1) / TILE_DIM);
    dim3 block(TILE_DIM, BLOCK_ROWS);

    //执行核函数
    GpuTimer timer;
    timer.tic();
    for (int i = 0; i < 20; i++)
    {
        transposeSwizzle<<<grid, block>>>(d_B, d_A, COLS, ROWS);
    }
    float ms_swizzle = timer.toc_ms() / 20.0f;


    std::vector<float> h_B;
    h_B.resize( ROWS * COLS );
    //从设备拷贝至主机
    CUDA_CHECK(cudaMemcpy(h_B.data(), d_B, BYTES, cudaMemcpyDeviceToHost));

    //随机抽查正确性
    float max_err = 0.0f;
    for (int i = 0; i < ROWS; i += 17)
    {
        for (int j = 0; j < COLS; j += 19)
        {
            float a = h_A[i*COLS + j];
            float b = h_B[j*ROWS + i];
            max_err = std::fmax(max_err, std::fabs(a-b));
        }
    }

    //有效数据读写总量
    double gb_moved = 2.0 * static_cast<double>(BYTES) / 1e9;
    std::printf("max sample error is: %.3e\n", max_err);
    std::printf("SWIZZLE avg: %.3f ms (%.2f GB/s)\n", ms_swizzle, gb_moved / (ms_swizzle / 1e3));
    return 0;
}