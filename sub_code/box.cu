#include <torch/extension.h>

__device__ __forceinline__ int lt_next(int p, int rows, int cols)
{
    return (p % cols) * rows + p / cols;
}

template <typename T>
__global__ void square_swap_kernel(T* __restrict__ data,
                                   long long outer_count,
                                   int n,
                                   long long item_count)
{
    const long long total  = (long long)n * n;
    const long long work   = outer_count * total * item_count;
    const long long stride = (long long)gridDim.x * blockDim.x;

    for (long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         t < work; t += stride) {
        const long long lane = t % item_count;
        const long long rest = t / item_count;
        const long long p    = rest % total;
        const long long outer = rest / total;
        const int i = (int)(p / n);
        const int j = (int)(p % n);
        if (i >= j) continue;

        const long long base = outer * total * item_count;
        const long long a = base + p * item_count + lane;
        const long long b = base + ((long long)j * n + i) * item_count + lane;
        const T tmp = data[a];
        data[a] = data[b];
        data[b] = tmp;
    }
}

template <typename T>
__global__ void leader_swap_narrow_kernel(T* __restrict__ data,
                                          long long outer_count,
                                          int rows,
                                          int cols,
                                          long long item_count)
{
    const long long total       = (long long)rows * cols;
    const long long matrix_span = total * item_count;
    const long long n_ops       = outer_count * total;
    const long long stride      = (long long)gridDim.x * blockDim.x;

    for (long long op = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         op < n_ops; op += stride) {
        const int p           = (int)(op % total);
        const long long outer = op / total;

        if (p == 0 || (long long)p >= total - 1) continue;
        int q = lt_next(p, rows, cols);
        if (q == p) continue;
        bool lead = true;
        while (q != p) {
            if (q < p) { lead = false; break; }
            q = lt_next(q, rows, cols);
        }
        if (!lead) continue;

        const long long base = outer * matrix_span;
        for (long long lane = 0; lane < item_count; lane++) {
            T carry = data[base + (long long)p * item_count + lane];
            int r = p;
            do {
                const int next = lt_next(r, rows, cols);
                const long long addr = base + (long long)next * item_count + lane;
                const T old = data[addr];
                data[addr] = carry;
                carry = old;
                r = next;
            } while (r != p);
        }
    }
}

template <typename T>
__global__ void leader_swap_kernel(T* __restrict__ data,
                                   long long outer_count,
                                   int rows,
                                   int cols,
                                   long long item_count)
{
    const long long total       = (long long)rows * cols;
    const long long matrix_span = total * item_count;
    const long long n_ops       = outer_count * total;
    const long long lane_stride = (long long)gridDim.y * blockDim.x;

    __shared__ int s_leader;

    for (long long op = blockIdx.x; op < n_ops; op += gridDim.x) {
        const int p           = (int)(op % total);
        const long long outer = op / total;

        if (threadIdx.x == 0) {
            int lead = 0;

            if (p > 0 && (long long)p < total - 1) {
                int q = lt_next(p, rows, cols);
                if (q != p) {
                    lead = 1;
                    while (q != p) {
                        if (q < p) { lead = 0; break; }
                        q = lt_next(q, rows, cols);
                    }
                }
            }
            s_leader = lead;
        }
        __syncthreads();

        if (s_leader) {
            const long long base = outer * matrix_span;
            for (long long lane = (long long)blockIdx.y * blockDim.x + threadIdx.x;
                 lane < item_count; lane += lane_stride) {
                T carry = data[base + (long long)p * item_count + lane];
                int q = p;
                do {
                    const int next = lt_next(q, rows, cols);
                    const long long addr = base + (long long)next * item_count + lane;
                    const T old = data[addr];
                    data[addr] = carry;
                    carry = old;
                    q = next;
                } while (q != p);
            }
        }
        __syncthreads();
    }
}

void launch_box_swap_leader(float* data,
                            long long outer_count,
                            long long rows,
                            long long cols,
                            long long item_size)
{
    if (outer_count <= 0 || rows <= 0 || cols <= 0 || item_size <= 0) return;
    if (rows == 1 || cols == 1) return;

    const int BLOCK = 256;
    const long long MAX_GRID_X = (1LL << 31) - 1;
    const long long MAX_GRID_Y = 65535;
    const bool vec4 = (item_size % 4) == 0;
    const long long item_count = vec4 ? item_size / 4 : item_size;
    float4* data4 = reinterpret_cast<float4*>(data);

    if (rows == cols) {
        const long long work = outer_count * rows * cols * item_count;
        long long blocks = (work + BLOCK - 1) / BLOCK;
        if (blocks > 65535 * 8) blocks = 65535 * 8;
        if (blocks < 1) blocks = 1;
        if (vec4) {
            square_swap_kernel<float4><<<(unsigned int)blocks, BLOCK>>>(
                data4, outer_count, (int)rows, item_count);
        } else {
            square_swap_kernel<float><<<(unsigned int)blocks, BLOCK>>>(
                data, outer_count, (int)rows, item_count);
        }
        return;
    }

    if (item_count < BLOCK) {
        const long long n_ops = outer_count * rows * cols;
        long long blocks = (n_ops + BLOCK - 1) / BLOCK;
        if (blocks > 65535 * 8) blocks = 65535 * 8;
        if (blocks < 1) blocks = 1;
        if (vec4) {
            leader_swap_narrow_kernel<float4><<<(unsigned int)blocks, BLOCK>>>(
                data4, outer_count, (int)rows, (int)cols, item_count);
        } else {
            leader_swap_narrow_kernel<float><<<(unsigned int)blocks, BLOCK>>>(
                data, outer_count, (int)rows, (int)cols, item_count);
        }
        return;
    }

    dim3 grid;
    grid.x = (unsigned int)min(outer_count * rows * cols, MAX_GRID_X);
    grid.y = (unsigned int)min((item_count + BLOCK - 1) / BLOCK, MAX_GRID_Y);
    if (vec4) {
        leader_swap_kernel<float4><<<grid, BLOCK>>>(
            data4, outer_count, (int)rows, (int)cols, item_count);
    } else {
        leader_swap_kernel<float><<<grid, BLOCK>>>(
            data, outer_count, (int)rows, (int)cols, item_count);
    }
}

void box_swap(torch::Tensor data, int64_t outer_count, int64_t rows, int64_t cols, int64_t item_size)
{
    launch_box_swap_leader(data.data_ptr<float>(), outer_count, rows, cols, item_size);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("box_swap", &box_swap);
}
