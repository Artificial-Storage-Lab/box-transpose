#include <torch/extension.h>

#include <cstdint>

#define ITT_STEP_C2R_ROT 0
#define ITT_STEP_C2R_SHF 1
#define ITT_STEP_R2C_ROT 2
#define ITT_STEP_R2C_SHF 3

void launch_col_onchip(float* data, int64_t batch, int64_t M, int64_t K, int64_t W,
                       int64_t param, int64_t T, int step, int threads);
void launch_row_onchip(float* data, int64_t batch, int64_t M, int64_t K, int64_t W,
                       int64_t b, int64_t T, int r2c, int threads);
void launch_lin_onchip(float* data, int64_t batch, int64_t M, int64_t K, int64_t W,
                       int64_t T, int threads);

void launch_col_batch(float* data, float* buf, int64_t batch, int64_t M, int64_t K, int64_t W,
                      int64_t param, int64_t g0, int64_t n, int step);
void launch_row_batch(float* data, float* buf, int64_t batch, int64_t M, int64_t K, int64_t W,
                      int64_t b, int64_t g0, int64_t n, int r2c);
void launch_lin_batch(float* data, float* buf, int64_t batch, int64_t M, int64_t K, int64_t W,
                      int64_t g0, int64_t n);

void launch_row_batch_gather(float* data, float* buf, int64_t batch, int64_t M, int64_t K,
                             int64_t W, int64_t b, int64_t c, int64_t ainv, int64_t g0, int64_t n);

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define TPB 256

static inline int blocks_for(long long total, int tpb)
{
    long long b = (total + tpb - 1) / tpb;
    if (b < 1) b = 1;
    if (b > 1048576) b = 1048576;
    return (int)b;
}

struct FD { unsigned int mul; unsigned int sh; };

static FD make_fd(long long d, long long xmax)
{
    if (d < 1) d = 1;
    if (xmax < 1) xmax = 1;
    unsigned int s = 0;
    unsigned long long need = (unsigned long long)xmax * (unsigned long long)d;
    while (s < 62 && (1ULL << s) < need) s++;
    unsigned long long mul = ((1ULL << s) + (unsigned long long)d - 1) / (unsigned long long)d;
    FD f;
    f.mul = (unsigned int)mul;
    f.sh  = s;
    return f;
}

__device__ __forceinline__ unsigned int fd_q(unsigned int x, FD f)
{
    return (unsigned int)(((unsigned long long)x * f.mul) >> f.sh);
}

template <typename I> struct Sr {
    static __device__ __forceinline__ I q(I x, I d, FD) { return x / d; }
    static __device__ __forceinline__ I r(I x, I d, FD) { return x % d; }
};
template <> struct Sr<int> {
    static __device__ __forceinline__ int q(int x, int d, FD f) { return (int)fd_q((unsigned)x, f); }
    static __device__ __forceinline__ int r(int x, int d, FD f) { return x - (int)fd_q((unsigned)x, f) * d; }
};

struct Rec { FD MW, KW, W, K, M, MK, P, TW; };

#define STEP_C2R_ROT 0
#define STEP_C2R_SHF 1
#define STEP_R2C_ROT 2
#define STEP_R2C_SHF 3

template <typename I, int STEP>
__device__ __forceinline__ I col_map(I i, I j, I M, I K, I param, Rec rc)
{
    if (STEP == STEP_C2R_ROT) return Sr<I>::r(i + Sr<I>::q(j, param, rc.P), M, rc.M);
    if (STEP == STEP_R2C_ROT) return Sr<I>::r(i + M - Sr<I>::r(Sr<I>::q(j, param, rc.P), M, rc.M), M, rc.M);
    return Sr<I>::r(j + i * K - Sr<I>::q(i, param, rc.P), M, rc.M);
}

template <typename I, int STEP>
__global__ void col_onchip_kernel(float* data, I batch, I M, I K, I W, I param, I T, Rec rc)
{
    extern __shared__ float smem[];
    I ninst_all = batch * K;
    I g0 = (I)blockIdx.x * T;
    I n  = (ninst_all - g0 < T) ? (ninst_all - g0) : T;

    bool full = (n == T);
    I nW = n * W;
    I total = M * nW;
    for (I idx = (I)threadIdx.x; idx < total; idx += (I)blockDim.x) {
        I i = full ? Sr<I>::q(idx, nW, rc.TW) : idx / nW;
        I rem = idx - i * nW;
        I t = Sr<I>::q(rem, W, rc.W), w = rem - t * W;
        I g = g0 + t, bidx = Sr<I>::q(g, K, rc.K), j = g - bidx * K;
        I s = col_map<I, STEP>(i, j, M, K, param, rc);
        if (STEP == STEP_R2C_SHF) smem[s * nW + t * W + w] = data[bidx * M * K * W + i * K * W + j * W + w];
        else                      smem[idx] = data[bidx * M * K * W + s * K * W + j * W + w];
    }
    __syncthreads();
    for (I idx = (I)threadIdx.x; idx < total; idx += (I)blockDim.x) {
        I i = full ? Sr<I>::q(idx, nW, rc.TW) : idx / nW;
        I rem = idx - i * nW;
        I t = Sr<I>::q(rem, W, rc.W), w = rem - t * W;
        I g = g0 + t, bidx = Sr<I>::q(g, K, rc.K), j = g - bidx * K;
        data[bidx * M * K * W + i * K * W + j * W + w] = smem[idx];
    }
}

template <typename I, bool R2C>
__global__ void row_onchip_kernel(float* data, I batch, I M, I K, I W, I b, I T, Rec rc)
{
    extern __shared__ float smem[];
    I ninst_all = batch * M;
    I g0 = (I)blockIdx.x * T;
    I n  = (ninst_all - g0 < T) ? (ninst_all - g0) : T;
    I KW = K * W;
    I total = n * KW;
    for (I idx = (I)threadIdx.x; idx < total; idx += (I)blockDim.x) {
        I t = Sr<I>::q(idx, KW, rc.KW), rem = idx - t * KW;
        I j = Sr<I>::q(rem, W, rc.W), w = rem - j * W;
        I g = g0 + t, bidx = Sr<I>::q(g, M, rc.M), i = g - bidx * M;
        I d = Sr<I>::r(Sr<I>::r(i + Sr<I>::q(j, b, rc.P), M, rc.M) + j * M, K, rc.K);
        if (R2C) smem[idx] = data[bidx * M * KW + i * KW + d * W + w];
        else     smem[t * KW + d * W + w] = data[bidx * M * KW + i * KW + j * W + w];
    }
    __syncthreads();
    for (I idx = (I)threadIdx.x; idx < total; idx += (I)blockDim.x) {
        I t = Sr<I>::q(idx, KW, rc.KW), rem = idx - t * KW;
        I j = Sr<I>::q(rem, W, rc.W), w = rem - j * W;
        I g = g0 + t, bidx = Sr<I>::q(g, M, rc.M), i = g - bidx * M;
        data[bidx * M * KW + i * KW + j * W + w] = smem[t * KW + j * W + w];
    }
}

template <typename I>
__global__ void lin_onchip_kernel(float* data, I batch, I M, I K, I W, I T, Rec rc)
{
    extern __shared__ float smem[];
    I ninst_all = batch * W;
    I g0 = (I)blockIdx.x * T;
    I n  = (ninst_all - g0 < T) ? (ninst_all - g0) : T;
    I MK = M * K;
    I total = n * MK;
    for (I idx = (I)threadIdx.x; idx < total; idx += (I)blockDim.x) {
        I t = Sr<I>::q(idx, MK, rc.MK), rem = idx - t * MK;
        I m = Sr<I>::q(rem, K, rc.K), k = rem - m * K;
        I g = g0 + t, bidx = Sr<I>::q(g, W, rc.W), w = g - bidx * W;
        smem[t * MK + k * M + m] = data[bidx * MK * W + m * K * W + k * W + w];
    }
    __syncthreads();
    for (I idx = (I)threadIdx.x; idx < total; idx += (I)blockDim.x) {
        I t = Sr<I>::q(idx, MK, rc.MK), rem = idx - t * MK;
        I g = g0 + t, bidx = Sr<I>::q(g, W, rc.W), w = g - bidx * W;
        data[bidx * MK * W + rem * W + w] = smem[idx];
    }
}

template <typename I, int STEP>
__global__ void col_stage_kernel(const float* data, float* buf, I batch, I M, I K, I W,
                                 I param, I g0, I n, Rec rc)
{
    I nW = n * W, total = M * nW;
    I stride = (I)gridDim.x * (I)blockDim.x;
    for (I idx = (I)blockIdx.x * (I)blockDim.x + (I)threadIdx.x; idx < total; idx += stride) {
        I i = Sr<I>::q(idx, nW, rc.TW), rem = idx - i * nW;
        I t = Sr<I>::q(rem, W, rc.W), w = rem - t * W;
        I g = g0 + t, bidx = Sr<I>::q(g, K, rc.K), j = g - bidx * K;
        I s = col_map<I, STEP>(i, j, M, K, param, rc);
        if (STEP == STEP_R2C_SHF) buf[s * nW + t * W + w] = data[bidx * M * K * W + i * K * W + j * W + w];
        else                      buf[idx] = data[bidx * M * K * W + s * K * W + j * W + w];
    }
}

template <typename I>
__global__ void col_writeback_kernel(float* data, const float* buf, I batch, I M, I K, I W,
                                     I g0, I n, Rec rc)
{
    I nW = n * W, total = M * nW;
    I stride = (I)gridDim.x * (I)blockDim.x;
    for (I idx = (I)blockIdx.x * (I)blockDim.x + (I)threadIdx.x; idx < total; idx += stride) {
        I i = Sr<I>::q(idx, nW, rc.TW), rem = idx - i * nW;
        I t = Sr<I>::q(rem, W, rc.W), w = rem - t * W;
        I g = g0 + t, bidx = Sr<I>::q(g, K, rc.K), j = g - bidx * K;
        data[bidx * M * K * W + i * K * W + j * W + w] = buf[idx];
    }
}

template <typename I>
__device__ __forceinline__ I d_inv(I i, I k, I M, I K, I b, I c, I ainv)
{
    I l = ((k - i) % c + c) % c;
    I A = (i + l) % M;
    I t = (((k - A) % K + K) % K) / c;
    return l * b + (b > 1 ? (I)(((long long)t * (long long)ainv) % (long long)b) : (I)0);
}

template <typename I>
__global__ void row_stage_gather_kernel(const float* data, float* buf, I batch, I M, I K, I W,
                                        I b, I c, I ainv, I g0, I n, Rec rc)
{
    I KW = K * W, total = n * KW;
    I stride = (I)gridDim.x * (I)blockDim.x;
    for (I idx = (I)blockIdx.x * (I)blockDim.x + (I)threadIdx.x; idx < total; idx += stride) {
        I t = Sr<I>::q(idx, KW, rc.KW), rem = idx - t * KW;
        I k = Sr<I>::q(rem, W, rc.W), w = rem - k * W;
        I g = g0 + t, bidx = Sr<I>::q(g, M, rc.M), i = g - bidx * M;
        buf[idx] = data[bidx * M * KW + i * KW + d_inv<I>(i, k, M, K, b, c, ainv) * W + w];
    }
}

template <typename I, bool R2C>
__global__ void row_stage_kernel(const float* data, float* buf, I batch, I M, I K, I W,
                                 I b, I g0, I n, Rec rc)
{
    I KW = K * W, total = n * KW;
    I stride = (I)gridDim.x * (I)blockDim.x;
    for (I idx = (I)blockIdx.x * (I)blockDim.x + (I)threadIdx.x; idx < total; idx += stride) {
        I t = Sr<I>::q(idx, KW, rc.KW), rem = idx - t * KW;
        I j = Sr<I>::q(rem, W, rc.W), w = rem - j * W;
        I g = g0 + t, bidx = Sr<I>::q(g, M, rc.M), i = g - bidx * M;
        I d = Sr<I>::r(Sr<I>::r(i + Sr<I>::q(j, b, rc.P), M, rc.M) + j * M, K, rc.K);
        if (R2C) buf[idx] = data[bidx * M * KW + i * KW + d * W + w];
        else     buf[t * KW + d * W + w] = data[bidx * M * KW + i * KW + j * W + w];
    }
}

template <typename I>
__global__ void row_writeback_kernel(float* data, const float* buf, I batch, I M, I K, I W,
                                     I g0, I n, Rec rc)
{
    I KW = K * W, total = n * KW;
    I stride = (I)gridDim.x * (I)blockDim.x;
    for (I idx = (I)blockIdx.x * (I)blockDim.x + (I)threadIdx.x; idx < total; idx += stride) {
        I t = Sr<I>::q(idx, KW, rc.KW), rem = idx - t * KW;
        I j = Sr<I>::q(rem, W, rc.W), w = rem - j * W;
        I g = g0 + t, bidx = Sr<I>::q(g, M, rc.M), i = g - bidx * M;
        data[bidx * M * KW + i * KW + j * W + w] = buf[idx];
    }
}

template <typename I>
__global__ void lin_stage_kernel(const float* data, float* buf, I batch, I M, I K, I W,
                                 I g0, I n, Rec rc)
{
    I MK = M * K, total = n * MK;
    I stride = (I)gridDim.x * (I)blockDim.x;
    for (I idx = (I)blockIdx.x * (I)blockDim.x + (I)threadIdx.x; idx < total; idx += stride) {
        I t = Sr<I>::q(idx, MK, rc.MK), rem = idx - t * MK;
        I m = Sr<I>::q(rem, K, rc.K), k = rem - m * K;
        I g = g0 + t, bidx = Sr<I>::q(g, W, rc.W), w = g - bidx * W;
        buf[t * MK + k * M + m] = data[bidx * MK * W + m * K * W + k * W + w];
    }
}

template <typename I>
__global__ void lin_writeback_kernel(float* data, const float* buf, I batch, I M, I K, I W,
                                     I g0, I n, Rec rc)
{
    I MK = M * K, total = n * MK;
    I stride = (I)gridDim.x * (I)blockDim.x;
    for (I idx = (I)blockIdx.x * (I)blockDim.x + (I)threadIdx.x; idx < total; idx += stride) {
        I t = Sr<I>::q(idx, MK, rc.MK), rem = idx - t * MK;
        I g = g0 + t, bidx = Sr<I>::q(g, W, rc.W), w = g - bidx * W;
        data[bidx * MK * W + rem * W + w] = buf[idx];
    }
}

static void die(const char* who, long long batch, long long M, long long K, long long W,
                long long T, unsigned grid, int threads, size_t smem)
{
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return;
    fprintf(stderr, "[ittpd] %s FAILED batch=%lld M=%lld K=%lld W=%lld T=%lld grid=%u "
            "threads=%d smem=%zu -> %s\n", who, batch, M, K, W, T, grid, threads, smem,
            cudaGetErrorString(e));
    fflush(stderr);
    abort();
}

template <typename KFn>
static void raise_smem(KFn kernel, size_t bytes, size_t& high_water)
{
    if (bytes > high_water) {
        cudaFuncSetAttribute((const void*)kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
        high_water = bytes;
    }
}

static size_t hw[16] = {0};

#define USE32(batch, M, K, W) \
    (((long long)(batch) * (M) * (K) * (W) + (long long)(M) * (K) + (K) + (M) + (W)) < 2147483647LL)

static Rec make_rec(long long batch, long long M, long long K, long long W, long long param,
                    long long tw = 1)
{
    long long X = batch * M * K * W + M * K + M + K + W;
    Rec rc;
    rc.MW = make_fd(M * W, X);
    rc.KW = make_fd(K * W, X);
    rc.W  = make_fd(W, X);
    rc.K  = make_fd(K, X);
    rc.M  = make_fd(M, X);
    rc.MK = make_fd(M * K, X);
    rc.P  = make_fd(param, X);
    rc.TW = make_fd(tw, X);
    return rc;
}

#define DISPATCH_COL(STEP, KERNAME) \
    do { \
        Rec rc = make_rec(batch, M, K, W, param, T * W); \
        size_t smem = (size_t)T * M * W * sizeof(float); \
        unsigned grid = (unsigned)((batch * K + T - 1) / T); \
        if (USE32(batch, M, K, W)) { \
            raise_smem(col_onchip_kernel<int, STEP>, smem, hw[KERNAME]); \
            col_onchip_kernel<int, STEP><<<grid, threads, smem>>>( \
                data, (int)batch, (int)M, (int)K, (int)W, (int)param, (int)T, rc); \
        } else { \
            raise_smem(col_onchip_kernel<long long, STEP>, smem, hw[KERNAME + 1]); \
            col_onchip_kernel<long long, STEP><<<grid, threads, smem>>>( \
                data, batch, M, K, W, param, T, rc); \
        } \
    } while (0)

void launch_col_onchip(float* data, int64_t batch, int64_t M, int64_t K, int64_t W,
                       int64_t param, int64_t T, int step, int threads)
{
    if (step == STEP_C2R_ROT)      DISPATCH_COL(STEP_C2R_ROT, 0);
    else if (step == STEP_C2R_SHF) DISPATCH_COL(STEP_C2R_SHF, 2);
    else if (step == STEP_R2C_ROT) DISPATCH_COL(STEP_R2C_ROT, 4);
    else                           DISPATCH_COL(STEP_R2C_SHF, 6);
}

void launch_row_onchip(float* data, int64_t batch, int64_t M, int64_t K, int64_t W,
                       int64_t b, int64_t T, int r2c, int threads)
{
    Rec rc = make_rec(batch, M, K, W, b);
    size_t smem = (size_t)T * K * W * sizeof(float);
    unsigned grid = (unsigned)((batch * M + T - 1) / T);
    if (USE32(batch, M, K, W)) {
        if (r2c) { raise_smem(row_onchip_kernel<int, true>, smem, hw[8]);
                   row_onchip_kernel<int, true><<<grid, threads, smem>>>(data, (int)batch, (int)M, (int)K, (int)W, (int)b, (int)T, rc); }
        else     { raise_smem(row_onchip_kernel<int, false>, smem, hw[10]);
                   row_onchip_kernel<int, false><<<grid, threads, smem>>>(data, (int)batch, (int)M, (int)K, (int)W, (int)b, (int)T, rc); }
    } else {
        if (r2c) { raise_smem(row_onchip_kernel<long long, true>, smem, hw[9]);
                   row_onchip_kernel<long long, true><<<grid, threads, smem>>>(data, batch, M, K, W, b, T, rc); }
        else     { raise_smem(row_onchip_kernel<long long, false>, smem, hw[11]);
                   row_onchip_kernel<long long, false><<<grid, threads, smem>>>(data, batch, M, K, W, b, T, rc); }
    }
    die("row_onchip", batch, M, K, W, T, grid, threads, smem);
}

void launch_lin_onchip(float* data, int64_t batch, int64_t M, int64_t K, int64_t W,
                       int64_t T, int threads)
{
    Rec rc = make_rec(batch, M, K, W, 1);
    size_t smem = (size_t)T * M * K * sizeof(float);
    unsigned grid = (unsigned)((batch * W + T - 1) / T);
    if (USE32(batch, M, K, W)) {
        raise_smem(lin_onchip_kernel<int>, smem, hw[12]);
        lin_onchip_kernel<int><<<grid, threads, smem>>>(data, (int)batch, (int)M, (int)K, (int)W, (int)T, rc);
    } else {
        raise_smem(lin_onchip_kernel<long long>, smem, hw[13]);
        lin_onchip_kernel<long long><<<grid, threads, smem>>>(data, batch, M, K, W, T, rc);
    }
    die("lin_onchip", batch, M, K, W, T, grid, threads, smem);
}

#define DISPATCH_COL_BATCH(STEP) \
    do { \
        if (USE32(batch, M, K, W)) { \
            col_stage_kernel<int, STEP><<<g, TPB>>>(data, buf, (int)batch, (int)M, (int)K, \
                (int)W, (int)param, (int)g0, (int)n, rc); \
            col_writeback_kernel<int><<<g, TPB>>>(data, buf, (int)batch, (int)M, (int)K, \
                (int)W, (int)g0, (int)n, rc); \
        } else { \
            col_stage_kernel<long long, STEP><<<g, TPB>>>(data, buf, batch, M, K, W, param, g0, n, rc); \
            col_writeback_kernel<long long><<<g, TPB>>>(data, buf, batch, M, K, W, g0, n, rc); \
        } \
    } while (0)

void launch_col_batch(float* data, float* buf, int64_t batch, int64_t M, int64_t K, int64_t W,
                      int64_t param, int64_t g0, int64_t n, int step)
{
    Rec rc = make_rec(batch, M, K, W, param, n * W);
    int g = blocks_for(n * M * W, TPB);
    if (step == STEP_C2R_ROT)      DISPATCH_COL_BATCH(STEP_C2R_ROT);
    else if (step == STEP_C2R_SHF) DISPATCH_COL_BATCH(STEP_C2R_SHF);
    else if (step == STEP_R2C_ROT) DISPATCH_COL_BATCH(STEP_R2C_ROT);
    else                           DISPATCH_COL_BATCH(STEP_R2C_SHF);
}

void launch_row_batch_gather(float* data, float* buf, int64_t batch, int64_t M, int64_t K,
                             int64_t W, int64_t b, int64_t c, int64_t ainv, int64_t g0, int64_t n)
{
    Rec rc = make_rec(batch, M, K, W, b);
    int g = blocks_for(n * K * W, TPB);
    if (USE32(batch, M, K, W)) {
        row_stage_gather_kernel<int><<<g, TPB>>>(data, buf, (int)batch, (int)M, (int)K, (int)W,
                                                 (int)b, (int)c, (int)ainv, (int)g0, (int)n, rc);
        row_writeback_kernel<int><<<g, TPB>>>(data, buf, (int)batch, (int)M, (int)K, (int)W, (int)g0, (int)n, rc);
    } else {
        row_stage_gather_kernel<long long><<<g, TPB>>>(data, buf, batch, M, K, W, b, c, ainv, g0, n, rc);
        row_writeback_kernel<long long><<<g, TPB>>>(data, buf, batch, M, K, W, g0, n, rc);
    }
}

void launch_row_batch(float* data, float* buf, int64_t batch, int64_t M, int64_t K, int64_t W,
                      int64_t b, int64_t g0, int64_t n, int r2c)
{
    Rec rc = make_rec(batch, M, K, W, b);
    int g = blocks_for(n * K * W, TPB);
    if (USE32(batch, M, K, W)) {
        if (r2c) row_stage_kernel<int, true><<<g, TPB>>>(data, buf, (int)batch, (int)M, (int)K, (int)W, (int)b, (int)g0, (int)n, rc);
        else     row_stage_kernel<int, false><<<g, TPB>>>(data, buf, (int)batch, (int)M, (int)K, (int)W, (int)b, (int)g0, (int)n, rc);
        row_writeback_kernel<int><<<g, TPB>>>(data, buf, (int)batch, (int)M, (int)K, (int)W, (int)g0, (int)n, rc);
    } else {
        if (r2c) row_stage_kernel<long long, true><<<g, TPB>>>(data, buf, batch, M, K, W, b, g0, n, rc);
        else     row_stage_kernel<long long, false><<<g, TPB>>>(data, buf, batch, M, K, W, b, g0, n, rc);
        row_writeback_kernel<long long><<<g, TPB>>>(data, buf, batch, M, K, W, g0, n, rc);
    }
    die("row_batch", batch, M, K, W, n, g, TPB, 0);
}

void launch_lin_batch(float* data, float* buf, int64_t batch, int64_t M, int64_t K, int64_t W,
                      int64_t g0, int64_t n)
{
    Rec rc = make_rec(batch, M, K, W, 1);
    int g = blocks_for(n * M * K, TPB);
    if (USE32(batch, M, K, W)) {
        lin_stage_kernel<int><<<g, TPB>>>(data, buf, (int)batch, (int)M, (int)K, (int)W, (int)g0, (int)n, rc);
        lin_writeback_kernel<int><<<g, TPB>>>(data, buf, (int)batch, (int)M, (int)K, (int)W, (int)g0, (int)n, rc);
    } else {
        lin_stage_kernel<long long><<<g, TPB>>>(data, buf, batch, M, K, W, g0, n, rc);
        lin_writeback_kernel<long long><<<g, TPB>>>(data, buf, batch, M, K, W, g0, n, rc);
    }
    die("lin_batch", batch, M, K, W, n, g, TPB, 0);
}

#include <torch/extension.h>

static int threads_for(int64_t tile)
{
    if (tile >= 256) return 256;
    int t = 32;
    while (t < tile) t *= 2;
    return t;
}

void py_col_onchip(torch::Tensor d, int64_t batch, int64_t M, int64_t K, int64_t W,
                   int64_t param, int64_t T, int64_t step)
{ launch_col_onchip(d.data_ptr<float>(), batch, M, K, W, param, T, (int)step, threads_for(T * M * W)); }

void py_row_onchip(torch::Tensor d, int64_t batch, int64_t M, int64_t K, int64_t W,
                   int64_t b, int64_t T, int64_t r2c)
{ launch_row_onchip(d.data_ptr<float>(), batch, M, K, W, b, T, (int)r2c, threads_for(T * K * W)); }

void py_lin_onchip(torch::Tensor d, int64_t batch, int64_t M, int64_t K, int64_t W, int64_t T)
{ launch_lin_onchip(d.data_ptr<float>(), batch, M, K, W, T, threads_for(T * M * K)); }

void py_col_batch(torch::Tensor d, torch::Tensor buf, int64_t batch, int64_t M, int64_t K,
                  int64_t W, int64_t param, int64_t g0, int64_t n, int64_t step)
{ launch_col_batch(d.data_ptr<float>(), buf.data_ptr<float>(), batch, M, K, W, param, g0, n, (int)step); }

void py_row_batch(torch::Tensor d, torch::Tensor buf, int64_t batch, int64_t M, int64_t K,
                  int64_t W, int64_t b, int64_t g0, int64_t n, int64_t r2c)
{ launch_row_batch(d.data_ptr<float>(), buf.data_ptr<float>(), batch, M, K, W, b, g0, n, (int)r2c); }

void py_lin_batch(torch::Tensor d, torch::Tensor buf, int64_t batch, int64_t M, int64_t K,
                  int64_t W, int64_t g0, int64_t n)
{ launch_lin_batch(d.data_ptr<float>(), buf.data_ptr<float>(), batch, M, K, W, g0, n); }

void py_row_batch_gather(torch::Tensor d, torch::Tensor buf, int64_t batch, int64_t M, int64_t K,
                         int64_t W, int64_t b, int64_t c, int64_t ainv, int64_t g0, int64_t n)
{ launch_row_batch_gather(d.data_ptr<float>(), buf.data_ptr<float>(), batch, M, K, W, b, c, ainv, g0, n); }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
    mod.def("row_batch_gather", &py_row_batch_gather, "C2R row shuffle as a gather, Catanzaro section 4.2");
    mod.def("col_onchip", &py_col_onchip, "column step, shared-memory temp, T instances per block");
    mod.def("row_onchip", &py_row_onchip, "row shuffle, shared-memory temp, T instances per block");
    mod.def("lin_onchip", &py_lin_onchip, "linearization, shared-memory temp, T slices per block");
    mod.def("col_batch",  &py_col_batch,  "column step, global temp, instances [g0, g0+n)");
    mod.def("row_batch",  &py_row_batch,  "row shuffle, global temp, instances [g0, g0+n)");
    mod.def("lin_batch",  &py_lin_batch,  "linearization, global temp, slices [g0, g0+n)");
}
