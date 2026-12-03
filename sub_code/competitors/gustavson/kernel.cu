#include <torch/extension.h>

#include <cstdint>

void launch_gather(const float* data, const int64_t* seg_s, float* B,
                    int64_t n_segments, int64_t batch, int64_t MN, int64_t W,
                    int64_t batch_offset, int threads);

void launch_shift(float* data, const int64_t* seg_s, const int64_t* seg_len,
                   const int64_t* seg_pred, const float* B,
                   int64_t m, int64_t q, int64_t n_segments, int64_t batch, int64_t W,
                   const int64_t* rmap_dim, const int64_t* rmap_src, const int64_t* rmap_dst,
                   int n_rmap, int64_t batch_offset, int threads);

void launch_square_swap(float* data, int64_t batch, int64_t n, int64_t W, int threads);

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <algorithm>

static constexpr int BLOCK_BUDGET = 256;

static void layout_for(int64_t W, int& threads_per_unit, int& units_per_block)
{
    threads_per_unit = 1;
    while (threads_per_unit < W && threads_per_unit < BLOCK_BUDGET) threads_per_unit *= 2;
    units_per_block = std::max<int>(1, BLOCK_BUDGET / threads_per_unit);
}

__global__ void gather_kernel(const float* data, const int64_t* seg_s, float* B,
                               int64_t n_segments, int64_t batch, int64_t MN, int64_t W,
                               int64_t batch0, int units_per_block, int threads_per_unit)
{
    int local_unit = threadIdx.x / threads_per_unit;
    int w_local = threadIdx.x % threads_per_unit;
    if (local_unit >= units_per_block) return;
    int64_t blk = (int64_t)blockIdx.x * units_per_block + local_unit;
    if (blk >= n_segments * batch) return;

    int64_t seg = blk % n_segments;
    int64_t b = blk / n_segments;
    const float* src = data + (batch0 + b) * MN * W + seg_s[seg] * W;
    float* dst = B + blk * W;
    for (int64_t w = w_local; w < W; w += threads_per_unit) dst[w] = src[w];
}

static constexpr int MAX_RMAP = 16;

struct Remap {
    int64_t dim[MAX_RMAP], src[MAX_RMAP], dst[MAX_RMAP];
    int n;

    __device__ int64_t operator()(int64_t w) const
    {
        if (n == 0) return w;
        int64_t o = 0;
        for (int i = 0; i < n; i++) o += ((w / src[i]) % dim[i]) * dst[i];
        return o;
    }
};

__global__ void shift_kernel(float* data, const int64_t* seg_s, const int64_t* seg_len,
                              const int64_t* seg_pred, const float* B,
                              int64_t m, int64_t q, int64_t n_segments, int64_t batch, int64_t W,
                              int64_t batch0, int units_per_block, int threads_per_unit,
                              Remap rmap)
{
    int local_unit = threadIdx.x / threads_per_unit;
    int w_local = threadIdx.x % threads_per_unit;
    if (local_unit >= units_per_block) return;
    int64_t blk = (int64_t)blockIdx.x * units_per_block + local_unit;
    if (blk >= n_segments * batch) return;

    int64_t seg = blk % n_segments;
    int64_t b = blk / n_segments;
    float* base = data + (batch0 + b) * (q + 1) * W;

    int64_t k1 = seg_s[seg];
    int64_t len = seg_len[seg];
    for (int64_t step = 0; step < len - 1; step++) {
        int64_t k2 = (k1 * m) % q;
        for (int64_t w = w_local; w < W; w += threads_per_unit)
            base[k1 * W + rmap(w)] = base[k2 * W + w];
        k1 = k2;
    }
    const float* pred = B + (b * n_segments + seg_pred[seg]) * W;
    for (int64_t w = w_local; w < W; w += threads_per_unit) base[k1 * W + rmap(w)] = pred[w];
}

__global__ void shift_fused_kernel(float* data, const int64_t* seg_s, const int64_t* seg_len,
                                    const int64_t* seg_pred, const float* B,
                                    int64_t m, int64_t q, int64_t n_segments, int64_t W,
                                    int64_t batch0, Remap rmap)
{
    int64_t blk = (int64_t)blockIdx.x;
    int64_t seg = blk % n_segments;
    int64_t b = blk / n_segments;
    int tpu = blockDim.x;
    int w_local = threadIdx.x;

    float* base = data + (batch0 + b) * (q + 1) * W;
    int64_t k1 = seg_s[seg];
    int64_t len = seg_len[seg];
    for (int64_t step = 0; step < len - 1; step++) {
        int64_t k2 = (k1 * m) % q;
        for (int64_t w = w_local; w < W; w += tpu) base[k1 * W + rmap(w)] = base[k2 * W + w];
        k1 = k2;
        __syncthreads();
    }
    const float* pred = B + (b * n_segments + seg_pred[seg]) * W;
    for (int64_t w = w_local; w < W; w += tpu) base[k1 * W + rmap(w)] = pred[w];
}

static constexpr int64_t MAX_GRID_BLOCKS = 2'000'000'000LL;

void launch_gather(const float* data, const int64_t* seg_s, float* B,
                    int64_t n_segments, int64_t batch, int64_t MN, int64_t W,
                    int64_t batch_offset, int )
{
    if (n_segments == 0 || batch == 0) return;
    int threads_per_unit, units_per_block;
    layout_for(W, threads_per_unit, units_per_block);
    int64_t blocks_per_batch = (n_segments + units_per_block - 1) / units_per_block;
    int64_t batch_chunk = std::max<int64_t>(1, MAX_GRID_BLOCKS / std::max<int64_t>(1, blocks_per_batch));

    for (int64_t b0 = 0; b0 < batch; b0 += batch_chunk) {
        int64_t this_batch = std::min<int64_t>(batch_chunk, batch - b0);
        int64_t blocks = blocks_per_batch * this_batch;
        gather_kernel<<<(unsigned int)blocks, threads_per_unit * units_per_block>>>(
            data, seg_s, B + b0 * n_segments * W, n_segments, this_batch, MN, W,
            batch_offset + b0, units_per_block, threads_per_unit);
    }
}

void launch_shift(float* data, const int64_t* seg_s, const int64_t* seg_len,
                   const int64_t* seg_pred, const float* B,
                   int64_t m, int64_t q, int64_t n_segments, int64_t batch, int64_t W,
                   const int64_t* rmap_dim, const int64_t* rmap_src, const int64_t* rmap_dst,
                   int n_rmap, int64_t batch_offset, int )
{
    if (n_segments == 0 || batch == 0) return;
    int threads_per_unit, units_per_block;
    layout_for(W, threads_per_unit, units_per_block);
    int64_t blocks_per_batch = (n_segments + units_per_block - 1) / units_per_block;
    int64_t batch_chunk = std::max<int64_t>(1, MAX_GRID_BLOCKS / std::max<int64_t>(1, blocks_per_batch));

    TORCH_CHECK(n_rmap <= MAX_RMAP, "shift: fused remap over ", n_rmap,
                " trailing axes exceeds MAX_RMAP = ", MAX_RMAP);
    Remap rmap;
    rmap.n = n_rmap;
    for (int i = 0; i < n_rmap && i < MAX_RMAP; i++) {
        rmap.dim[i] = rmap_dim[i];
        rmap.src[i] = rmap_src[i];
        rmap.dst[i] = rmap_dst[i];
    }

    if (n_rmap > 0) {

        blocks_per_batch = n_segments;
        batch_chunk = std::max<int64_t>(1, MAX_GRID_BLOCKS / std::max<int64_t>(1, blocks_per_batch));
        for (int64_t b0 = 0; b0 < batch; b0 += batch_chunk) {
            int64_t this_batch = std::min<int64_t>(batch_chunk, batch - b0);
            int64_t blocks = blocks_per_batch * this_batch;
            shift_fused_kernel<<<(unsigned int)blocks, threads_per_unit>>>(
                data, seg_s, seg_len, seg_pred, B + b0 * n_segments * W,
                m, q, n_segments, W, batch_offset + b0, rmap);
        }
        return;
    }

    for (int64_t b0 = 0; b0 < batch; b0 += batch_chunk) {
        int64_t this_batch = std::min<int64_t>(batch_chunk, batch - b0);
        int64_t blocks = blocks_per_batch * this_batch;
        shift_kernel<<<(unsigned int)blocks, threads_per_unit * units_per_block>>>(
            data, seg_s, seg_len, seg_pred, B + b0 * n_segments * W,
            m, q, n_segments, this_batch, W, batch_offset + b0, units_per_block,
            threads_per_unit, rmap);
    }
}

__global__ void square_swap_kernel(float* data, int64_t batch, int64_t n, int64_t W, int64_t batch0,
                                    int units_per_block, int threads_per_unit)
{
    int64_t nn = n * n;
    int local_unit = threadIdx.x / threads_per_unit;
    int w_local = threadIdx.x % threads_per_unit;
    if (local_unit >= units_per_block) return;
    int64_t blk = (int64_t)blockIdx.x * units_per_block + local_unit;
    if (blk >= nn * batch) return;

    int64_t b = blk / nn;
    int64_t r = blk % nn;
    int64_t i = r / n;
    int64_t j = r % n;
    if (i >= j) return;

    float* base = data + (batch0 + b) * nn * W;
    float* pi = base + i * n * W + j * W;
    float* pj = base + j * n * W + i * W;
    for (int64_t w = w_local; w < W; w += threads_per_unit) {
        float tmp = pi[w];
        pi[w] = pj[w];
        pj[w] = tmp;
    }
}

void launch_square_swap(float* data, int64_t batch, int64_t n, int64_t W, int  )
{
    if (batch == 0 || n == 0) return;
    int64_t nn = n * n;
    int threads_per_unit, units_per_block;
    layout_for(W, threads_per_unit, units_per_block);
    int64_t blocks_per_batch = (nn + units_per_block - 1) / units_per_block;
    int64_t batch_chunk = std::max<int64_t>(1, MAX_GRID_BLOCKS / std::max<int64_t>(1, blocks_per_batch));

    for (int64_t b0 = 0; b0 < batch; b0 += batch_chunk) {
        int64_t this_batch = std::min<int64_t>(batch_chunk, batch - b0);
        int64_t blocks = blocks_per_batch * this_batch;
        square_swap_kernel<<<(unsigned int)blocks, threads_per_unit * units_per_block>>>(
            data, this_batch, n, W, b0, units_per_block, threads_per_unit);
    }
}

#include <torch/extension.h>

void py_gather(torch::Tensor data, torch::Tensor seg_s, torch::Tensor B,
               int64_t n_segments, int64_t batch, int64_t MN, int64_t W, int64_t batch_offset)
{
    launch_gather(data.data_ptr<float>(), seg_s.data_ptr<int64_t>(), B.data_ptr<float>(),
                  n_segments, batch, MN, W, batch_offset, 0);
}

void py_shift(torch::Tensor data, torch::Tensor seg_s, torch::Tensor seg_len,
              torch::Tensor seg_pred, torch::Tensor B, int64_t m, int64_t q,
              int64_t n_segments, int64_t batch, int64_t W,
              torch::Tensor rmap_dim, torch::Tensor rmap_src, torch::Tensor rmap_dst,
              int64_t batch_offset)
{

    TORCH_CHECK(rmap_dim.device().is_cpu() && rmap_dim.scalar_type() == torch::kInt64,
                "rmap tables must be int64 CPU tensors");
    TORCH_CHECK(rmap_dim.numel() == rmap_src.numel() && rmap_dim.numel() == rmap_dst.numel(),
                "rmap tables must be the same length");
    launch_shift(data.data_ptr<float>(), seg_s.data_ptr<int64_t>(), seg_len.data_ptr<int64_t>(),
                 seg_pred.data_ptr<int64_t>(), B.data_ptr<float>(), m, q, n_segments, batch, W,
                 rmap_dim.data_ptr<int64_t>(), rmap_src.data_ptr<int64_t>(),
                 rmap_dst.data_ptr<int64_t>(), (int)rmap_dim.numel(), batch_offset, 0);
}

void py_square_swap(torch::Tensor data, int64_t batch, int64_t n, int64_t W)
{
    launch_square_swap(data.data_ptr<float>(), batch, n, W, 0);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gather", &py_gather, "gather segment endpoint W-wide chunks before shifting, across batch");
    m.def("shift",  &py_shift,  "bounded-segment cycle shift via P^-1, W-wide chunks, across batch");
    m.def("square_swap", &py_square_swap,
          "paper's Section 5 square fast path: direct (i,j)/(j,i) pairwise swap, no GKKLEADERS");
}
