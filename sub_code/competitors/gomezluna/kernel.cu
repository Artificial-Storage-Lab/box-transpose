#include <torch/extension.h>

#include <cstdint>

void launch_bs(float* data, int64_t batch, int64_t P, int64_t Q, int64_t W, int threads);

void launch_pttwac(float* data, uint32_t* done, int64_t batch, int64_t P, int64_t Q, int64_t W);

void launch_pttwac_packed(float* data, uint32_t* done, int64_t batch, int64_t P, int64_t Q, int64_t W);

void launch_pttwac_strided(float* data, uint32_t* done, int64_t batch, int64_t P, int64_t Q, int64_t W,
                            int64_t grid_cap);

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cuda/atomic>

extern __shared__ float smem[];

__global__ void bs_kernel(float* data, long long batch, long long P, long long Q, long long W)
{
    long long PQ = P * Q;
    long long L  = PQ - 1;
    long long total = PQ * W;
    long long b  = blockIdx.x;
    float* tile  = data + b * total;

    for (long long t = threadIdx.x; t < total; t += blockDim.x) {
        long long k = t / W;
        long long w = t % W;
        long long kp = (k == L) ? L : (k * P) % L;
        smem[kp * W + w] = tile[t];
    }
    __syncthreads();
    for (long long t = threadIdx.x; t < total; t += blockDim.x) {
        tile[t] = smem[t];
    }
}

void launch_bs(float* data, int64_t batch, int64_t P, int64_t Q, int64_t W, int threads)
{
    size_t smem_bytes = (size_t)P * Q * W * sizeof(float);
    cudaError_t err = cudaFuncSetAttribute((const void*)bs_kernel,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);

    TORCH_CHECK(err == cudaSuccess, "bs: tile of ", P, "x", Q, "x", W, " needs ", smem_bytes,
                " bytes of shared memory, more than this GPU allows per block: ", cudaGetErrorString(err));
    bs_kernel<<<(unsigned int)batch, threads, smem_bytes>>>(data, batch, P, Q, W);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__device__ __forceinline__ bool claim(unsigned int* done, long long pos)
{
    long long word = pos >> 5;
    unsigned int mask = 1u << (pos & 31);
    cuda::atomic_ref<unsigned int, cuda::thread_scope_device> ref(done[word]);
    unsigned int old = ref.fetch_or(mask, cuda::memory_order_seq_cst);
    return (old & mask) != 0;
}

__device__ __forceinline__ bool already_claimed(unsigned int* done, long long pos)
{
    long long word = pos >> 5;
    unsigned int mask = 1u << (pos & 31);
    cuda::atomic_ref<unsigned int, cuda::thread_scope_device> ref(done[word]);
    return (ref.load(cuda::memory_order_seq_cst) & mask) != 0;
}

__global__ void pttwac_kernel(float* data, unsigned int* done, long long batch, long long P, long long Q,
                               long long row_stride, long long chunk_width)
{
    long long PQ = P * Q;
    long long L  = PQ - 1;

    long long block_gid = blockIdx.x;
    long long b     = block_gid / PQ;
    long long start = block_gid % PQ;

    if (start == 0 || start == L) return;

    long long nxt = (start * P) % L;
    if (nxt == start) return;

    unsigned int* done_b = done + b * ((PQ + 31) / 32);
    float* grp = data + b * PQ * row_stride;

    const int MAX_LOCAL = 16;
    float r1[MAX_LOCAL];
    int n_owned = 0;
    for (long long idx = threadIdx.x; idx < chunk_width; idx += blockDim.x) {
        r1[n_owned++] = grp[start * row_stride + idx];
    }

    cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_device);

    __shared__ int start_claimed;
    __shared__ int stop_flag;
    if (threadIdx.x == 0) {
        start_claimed = already_claimed(done_b, start) ? 1 : 0;
    }
    __syncthreads();
    if (start_claimed) return;

    for (long long safety = 0; safety <= PQ; safety++) {
        float r2[MAX_LOCAL];
        int k = 0;
        for (long long idx = threadIdx.x; idx < chunk_width; idx += blockDim.x) {
            r2[k++] = grp[nxt * row_stride + idx];
        }

        cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_device);

        if (threadIdx.x == 0) {
            stop_flag = claim(done_b, nxt) ? 1 : 0;
        }
        __syncthreads();

        if (stop_flag) break;

        cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_device);

        k = 0;
        for (long long idx = threadIdx.x; idx < chunk_width; idx += blockDim.x) {
            grp[nxt * row_stride + idx] = r1[k];
            r1[k] = r2[k];
            k++;
        }

        nxt = (nxt == L) ? L : (nxt * P) % L;
        __syncthreads();
    }
}

constexpr long long MAX_GRID_BLOCKS = 2'000'000'000LL;

void launch_pttwac(float* data, uint32_t* done, int64_t batch, int64_t P, int64_t Q, int64_t W)
{
    const long long MAX_LOCAL = 16;
    long long PQ = P * Q;

    long long batch_chunk = std::max<long long>(1, MAX_GRID_BLOCKS / PQ);

    for (long long b0 = 0; b0 < batch; b0 += batch_chunk) {
        long long this_batch = std::min<long long>(batch_chunk, batch - b0);
        long long n_words = this_batch * ((PQ + 31) / 32);
        float* data_b = data + b0 * PQ * W;
        uint32_t* done_b = done;

        for (long long w0 = 0; w0 < W; ) {
            long long block_threads = std::min<long long>(W - w0, 256);
            if (block_threads < 1) block_threads = 1;
            long long chunk_width = std::min<long long>(W - w0, MAX_LOCAL * block_threads);

            cudaMemsetAsync(done_b, 0, n_words * sizeof(uint32_t));
            long long blocks = this_batch * PQ;
            pttwac_kernel<<<(unsigned int)blocks, (unsigned int)block_threads>>>(
                data_b + w0, done_b, this_batch, P, Q,  W, chunk_width);

            w0 += chunk_width;
        }
    }
}

__global__ void pttwac_kernel_packed(
    float* __restrict__ data, unsigned int* __restrict__ done,
    long long P, long long Q, long long W,
    long long tiles_per_block, long long blocks_per_batch)
{
    long long PQ = P * Q;
    long long L  = PQ - 1;

    long long local_tile = threadIdx.x / W;
    long long local_idx  = threadIdx.x % W;
    long long b          = blockIdx.x / blocks_per_batch;
    long long start      = (blockIdx.x % blocks_per_batch) * tiles_per_block + local_tile;

    bool active = (start < PQ) && (start != 0) && (start != L);
    long long nxt = start;
    if (active) {
        nxt = (start * P) % L;
        if (nxt == start) active = false;
    }

    unsigned int* done_b = done + b * ((PQ + 31) / 32);
    float* grp = data + b * PQ * W;

    float r1 = active ? grp[start * W + local_idx] : 0.0f;

    cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_device);

    __shared__ int start_claimed[32];
    __shared__ int stop_flag[32];
    if (local_idx == 0) {
        start_claimed[local_tile] = active ? (already_claimed(done_b, start) ? 1 : 0) : 1;
    }
    __syncthreads();
    if (start_claimed[local_tile]) active = false;

    for (long long safety = 0; safety <= PQ; safety++) {
        float r2 = active ? grp[nxt * W + local_idx] : 0.0f;

        cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_device);

        if (local_idx == 0 && active) {
            stop_flag[local_tile] = claim(done_b, nxt) ? 1 : 0;
        }
        __syncthreads();
        if (active && stop_flag[local_tile]) active = false;

        if (active) {
            cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_device);
            grp[nxt * W + local_idx] = r1;
            r1 = r2;
            nxt = (nxt == L) ? L : (nxt * P) % L;
        }

        if (!__syncthreads_or(active)) break;
    }
}

void launch_pttwac_packed(float* data, uint32_t* done, int64_t batch,
                          int64_t P, int64_t Q, int64_t W)
{
    long long PQ = P * Q;
    long long tiles_per_block = std::max<long long>(1, std::min<long long>(32, 256 / W));
    long long block_threads = tiles_per_block * W;
    long long blocks_per_batch = (PQ + tiles_per_block - 1) / tiles_per_block;

    long long batch_chunk = std::max<long long>(1, MAX_GRID_BLOCKS / blocks_per_batch);
    for (long long b0 = 0; b0 < batch; b0 += batch_chunk) {
        long long this_batch = std::min<long long>(batch_chunk, batch - b0);
        pttwac_kernel_packed<<<(unsigned int)(this_batch * blocks_per_batch),
                               (unsigned int)block_threads>>>(
            data + b0 * PQ * W, done + b0 * ((PQ + 31) / 32),
            P, Q, W, tiles_per_block, blocks_per_batch);
    }
}

__global__ void pttwac_kernel_batch_strided(float* data, unsigned int* done, long long batch, long long P, long long Q,
                                             long long row_stride, long long chunk_width, long long batch_cap)
{
    long long PQ = P * Q;
    long long L  = PQ - 1;

    long long start   = blockIdx.x % PQ;
    long long b_lane   = blockIdx.x / PQ;

    for (long long b = b_lane; b < batch; b += batch_cap) {
        if (start == 0 || start == L) continue;

        long long nxt = (start * P) % L;
        if (nxt == start) continue;

        unsigned int* done_b = done + b * ((PQ + 31) / 32);
        float* grp = data + b * PQ * row_stride;

        const int MAX_LOCAL = 16;
        float r1[MAX_LOCAL];
        int n_owned = 0;
        for (long long idx = threadIdx.x; idx < chunk_width; idx += blockDim.x) {
            r1[n_owned++] = grp[start * row_stride + idx];
        }

        cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_device);

        __shared__ int start_claimed;
        __shared__ int stop_flag;
        if (threadIdx.x == 0) {
            start_claimed = already_claimed(done_b, start) ? 1 : 0;
        }
        __syncthreads();
        if (start_claimed) continue;

        for (long long safety = 0; safety <= PQ; safety++) {
            float r2[MAX_LOCAL];
            int k = 0;
            for (long long idx = threadIdx.x; idx < chunk_width; idx += blockDim.x) {
                r2[k++] = grp[nxt * row_stride + idx];
            }

            cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_device);

            if (threadIdx.x == 0) {
                stop_flag = claim(done_b, nxt) ? 1 : 0;
            }
            __syncthreads();

            if (stop_flag) break;

            cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_device);

            k = 0;
            for (long long idx = threadIdx.x; idx < chunk_width; idx += blockDim.x) {
                grp[nxt * row_stride + idx] = r1[k];
                r1[k] = r2[k];
                k++;
            }

            nxt = (nxt == L) ? L : (nxt * P) % L;
            __syncthreads();
        }
    }
}

void launch_pttwac_strided(float* data, uint32_t* done, int64_t batch, int64_t P, int64_t Q, int64_t W,
                            int64_t grid_cap)
{
    const long long MAX_LOCAL = 16;
    long long PQ = P * Q;
    long long n_words = batch * ((PQ + 31) / 32);

    long long batch_cap = std::max<long long>(1, grid_cap / PQ);
    batch_cap = std::min<long long>(batch_cap, batch);

    for (long long w0 = 0; w0 < W; ) {
        long long block_threads = std::min<long long>(W - w0, 256);
        if (block_threads < 1) block_threads = 1;
        long long chunk_width = std::min<long long>(W - w0, MAX_LOCAL * block_threads);

        cudaMemsetAsync(done, 0, n_words * sizeof(uint32_t));
        long long blocks = batch_cap * PQ;
        pttwac_kernel_batch_strided<<<(unsigned int)blocks, (unsigned int)block_threads>>>(
            data + w0, done, batch, P, Q,  W, chunk_width, batch_cap);

        w0 += chunk_width;
    }
}

#include <torch/extension.h>

static int threads_for(int64_t size)
{
    if (size >= 256) return 256;
    int t = 32;
    while (t < size) t *= 2;
    return t;
}

void py_bs(torch::Tensor data, int64_t batch, int64_t P, int64_t Q, int64_t W)
{
    launch_bs(data.data_ptr<float>(), batch, P, Q, W, threads_for(P * Q * W));
}

void py_pttwac(torch::Tensor data, torch::Tensor done, int64_t batch, int64_t P, int64_t Q, int64_t W)
{
    launch_pttwac(data.data_ptr<float>(), reinterpret_cast<uint32_t*>(done.data_ptr<int32_t>()),
                  batch, P, Q, W);
}

void py_pttwac_packed(torch::Tensor data, torch::Tensor done, int64_t batch, int64_t P, int64_t Q, int64_t W)
{
    launch_pttwac_packed(data.data_ptr<float>(), reinterpret_cast<uint32_t*>(done.data_ptr<int32_t>()),
                         batch, P, Q, W);
}

void py_pttwac_strided(torch::Tensor data, torch::Tensor done, int64_t batch, int64_t P, int64_t Q, int64_t W,
                        int64_t grid_cap)
{
    launch_pttwac_strided(data.data_ptr<float>(), reinterpret_cast<uint32_t*>(done.data_ptr<int32_t>()),
                          batch, P, Q, W, grid_cap);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bs",     &py_bs,     "batched on-chip tile transpose of W-wide elements (N-D generalization)");
    m.def("pttwac", &py_pttwac, "atomic-claim cycle-following transpose, chunked internally for large W");
    m.def("pttwac_packed", &py_pttwac_packed,
          "Section 5.2 tuning: same algorithm, several grid positions per block");
    m.def("pttwac_strided", &py_pttwac_strided,
          "same algorithm, grid capped at grid_cap blocks with internal striding over (batch,position)");
}
