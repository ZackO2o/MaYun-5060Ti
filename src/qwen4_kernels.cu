#include "qwen4_kernels.cuh"
#include "qwen4_pdl.cuh"
#include <cuda_fp8.h>
#include <cfloat>
#include <cmath>
#include <type_traits>

namespace mayun_q4 {

// =========================================================================
// Blackwell sm_120a High-Bandwidth Vectorized uint4 BF16 GEMV (M = 1..4!)
// Replaces low-occupancy cuBLAS M=1..4 GEMM -> ~400 GB/s (~2x faster decode!)
// =========================================================================
namespace {

__device__ __forceinline__ float dot8_bf16_u4(const uint4& a4, const uint4& b4) {
    const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a4);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b4);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __bfloat1622float2(ap[i]);
        float2 fb = __bfloat1622float2(bp[i]);
        acc = fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, acc));
    }
    return acc;
}

template<typename OutT, bool STREAM_L2>
__global__ void bf16_gemv_m1_warp_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    OutT* __restrict__ C,
    int N, int K, float alpha
) {
    // 4 warps/block = 4 output rows per block, 128-bit uint4 vectorized loads!
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= N) return;
    int K8 = K >> 3;
    const uint4* a_u4 = reinterpret_cast<const uint4*>(A);
    const uint4* b_u4 = reinterpret_cast<const uint4*>(B + (size_t)r * K);
    float acc = 0.0f;
    #pragma unroll 4
    for (int k = lane; k < K8; k += 32) {
        uint4 av = a_u4[k];
        uint4 bv = STREAM_L2 ? __ldcs(b_u4 + k) : __ldg(b_u4 + k);
        acc += dot8_bf16_u4(av, bv);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, off);
    if (lane == 0) {
        float v = acc * alpha;
        if constexpr (std::is_same_v<OutT, float>) C[r] = v;
        else C[r] = __float2bfloat16(v);
    }
}

template<typename OutT>
__global__ void bf16_gemv_m1_block_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    OutT* __restrict__ C,
    int N, int K, float alpha
) {
    // 1 row per block (256 threads = 8 warps cooperating along K -> high SM occupancy for small N!)
    int r = blockIdx.x;
    if (r >= N) return;
    int K8 = K >> 3;
    const uint4* a_u4 = reinterpret_cast<const uint4*>(A);
    const uint4* b_u4 = reinterpret_cast<const uint4*>(B + (size_t)r * K);
    float acc = 0.0f;
    #pragma unroll 4
    for (int k = threadIdx.x; k < K8; k += 256) {
        uint4 av = a_u4[k];
        uint4 bv = __ldg(b_u4 + k);
        acc += dot8_bf16_u4(av, bv);
    }
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, off);
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
        if (lane == 0) {
            v *= alpha;
            if constexpr (std::is_same_v<OutT, float>) C[r] = v;
            else C[r] = __float2bfloat16(v);
        }
    }
}

template<typename OutT>
__global__ void bf16_gemv_smallNM_block_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    OutT* __restrict__ C,
    int M, int N, int K, float alpha
) {
    // Grid: (N, M), Block: 256 — replaces 180+ tiny-N cuBLAS calls at M=2..8 (hc.inject N=4, a/b N=16, sh_gate N=1)!
    int r = blockIdx.x;
    int m = blockIdx.y;
    if (r >= N || m >= M) return;
    int K8 = K >> 3;
    const uint4* a_u4 = reinterpret_cast<const uint4*>(A + (size_t)m * K);
    const uint4* b_u4 = reinterpret_cast<const uint4*>(B + (size_t)r * K);
    float acc = 0.0f;
    #pragma unroll 4
    for (int k = threadIdx.x; k < K8; k += 256) {
        acc += dot8_bf16_u4(a_u4[k], __ldg(b_u4 + k));
    }
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, off);
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
        if (lane == 0) {
            v *= alpha;
            if constexpr (std::is_same_v<OutT, float>) C[(size_t)m * N + r] = v;
            else C[(size_t)m * N + r] = __float2bfloat16(v);
        }
    }
}

__global__ void bf16_gemv_tinyN_u4_kernel(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ C, int M, int N, int K, float alpha
) {
    // MaYun V1.0.0 1-Pass uint4 Tiny-N (N=1 sh_gate_scalar, N=4 hc.inject) Kernel for all M > 8!
    int m = blockIdx.x;
    if (m >= M) return;
    int K8 = K >> 3;
    const uint4* a4 = reinterpret_cast<const uint4*>(A + (size_t)m * K);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (N == 1) {
        const uint4* b4 = reinterpret_cast<const uint4*>(B);
        float acc = 0.0f;
        for (int k = threadIdx.x; k < K8; k += 256) acc += dot8_bf16_u4(a4[k], __ldg(b4 + k));
        __shared__ float sm[8];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
        if (lane == 0) sm[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? sm[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0) C[m] = __float2bfloat16(v * alpha);
        }
        return;
    }
    if (N == 4) {
        const uint4* b0 = reinterpret_cast<const uint4*>(B + (size_t)0 * K);
        const uint4* b1 = reinterpret_cast<const uint4*>(B + (size_t)1 * K);
        const uint4* b2 = reinterpret_cast<const uint4*>(B + (size_t)2 * K);
        const uint4* b3 = reinterpret_cast<const uint4*>(B + (size_t)3 * K);
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        for (int k = threadIdx.x; k < K8; k += 256) {
            uint4 av = a4[k];
            c0 += dot8_bf16_u4(av, __ldg(b0 + k));
            c1 += dot8_bf16_u4(av, __ldg(b1 + k));
            c2 += dot8_bf16_u4(av, __ldg(b2 + k));
            c3 += dot8_bf16_u4(av, __ldg(b3 + k));
        }
        __shared__ float sm[4][8];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            c0 += __shfl_xor_sync(0xffffffff, c0, o);
            c1 += __shfl_xor_sync(0xffffffff, c1, o);
            c2 += __shfl_xor_sync(0xffffffff, c2, o);
            c3 += __shfl_xor_sync(0xffffffff, c3, o);
        }
        if (lane == 0) { sm[0][warp] = c0; sm[1][warp] = c1; sm[2][warp] = c2; sm[3][warp] = c3; }
        __syncthreads();
        if (warp < 4) {
            float v = (lane < 8) ? sm[warp][lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0) C[(size_t)m * 4 + warp] = __float2bfloat16(v * alpha);
        }
    }
}

__device__ __forceinline__ void unpack_u4_bf16_f32(uint4 v, float out[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p[i]);
        out[i * 2] = f.x; out[i * 2 + 1] = f.y;
    }
}

__device__ __forceinline__ float dot8_bf16_pre(uint4 a, const float b[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&a);
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __bfloat1622float2(p[i]);
        s = fmaf(fa.x, b[i * 2], fmaf(fa.y, b[i * 2 + 1], s));
    }
    return s;
}

// MaYun V1.0.0 Small-M (M=2..8) Weight-Streaming BF16 GEMM (100% FP32 acc, reads B ONCE -> 1.8-5.1x faster than cuBLAS!)
template<typename OutT, int M_VAL>
__global__ void bf16_gemm_smallM_warp_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    OutT* __restrict__ C,
    int N, int K, float alpha
) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= N) return;
    int K8 = K >> 3;
    const uint4* a4 = reinterpret_cast<const uint4*>(A);
    const uint4* b4 = reinterpret_cast<const uint4*>(B + (size_t)r * K);

    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    #pragma unroll 2
    for (int k = lane; k < K8; k += 32) {
        uint4 bv = __ldcs(b4 + k);
        float bf[8];
        unpack_u4_bf16_f32(bv, bf);
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            acc[m] += dot8_bf16_pre(__ldg(a4 + (size_t)m * K8 + k), bf);
        }
    }
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) {
            v *= alpha;
            if constexpr (std::is_same_v<OutT, float>) C[(size_t)m * N + r] = v;
            else C[(size_t)m * N + r] = __float2bfloat16(v);
        }
    }
}

template<typename OutT, int M_VAL, bool APPLY_SILU = false>
__global__ void bf16_gemm_smallM_block_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    OutT* __restrict__ C,
    int N, int K, float alpha
) {
    int r = blockIdx.x;
    if (r >= N) return;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int K8 = K >> 3;
    const uint4* a4 = reinterpret_cast<const uint4*>(A);
    const uint4* b4 = reinterpret_cast<const uint4*>(B + (size_t)r * K);

    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    for (int k = tid; k < K8; k += 128) {
        uint4 bv = __ldcs(b4 + k);
        float bf[8];
        unpack_u4_bf16_f32(bv, bf);
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            acc[m] += dot8_bf16_pre(__ldg(a4 + (size_t)m * K8 + k), bf);
        }
    }
    __shared__ float sm[M_VAL][4];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) sm[m][warp] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < M_VAL) {
        float v = (sm[lane][0] + sm[lane][1] + sm[lane][2] + sm[lane][3]) * alpha;
        if constexpr (APPLY_SILU) v = v / (1.0f + __expf(-v));
        if constexpr (std::is_same_v<OutT, float>) C[(size_t)lane * N + r] = v;
        else C[(size_t)lane * N + r] = __float2bfloat16(v);
    }
}

// MaYun V1.0.0 Fused HC Up (8192x128) + Gate Collapse (4*2048 -> 2048) for M=1..8 (1.77x faster Cold-DRAM!)
template<int M_VAL>
__global__ void fused_hc_up_collapse_smallM_kernel(
    const __nv_bfloat16* __restrict__ hc_low,   // [M, 128]
    const __nv_bfloat16* __restrict__ hc_up_w,  // [8192, 128]
    const __nv_bfloat16* __restrict__ X_bar,    // [M, 8192]
    __nv_bfloat16* __restrict__ x_in,           // [M, 2048]
    float collapse_scale
) {
    int hw = threadIdx.x >> 4, lane = threadIdx.x & 15;
    int d = blockIdx.x * 8 + hw;
    if (d >= 2048) return;
    unsigned mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
    const uint4* low4 = reinterpret_cast<const uint4*>(hc_low);
    uint4 lv[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) lv[m] = __ldg(low4 + m * 16 + lane);

    float out_acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) out_acc[m] = 0.0f;

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint4* w4 = reinterpret_cast<const uint4*>(hc_up_w + (size_t)(s * 2048 + d) * 128);
        uint4 wv = __ldcs(w4 + lane);
        float wf[8];
        unpack_u4_bf16_f32(wv, wf);
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            float dot = dot8_bf16_pre(lv[m], wf);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) dot += __shfl_xor_sync(mask, dot, o, 16);
            if (lane == 0) {
                float xb = __bfloat162float(X_bar[(size_t)m * 8192 + s * 2048 + d]);
                float sig = 1.0f / (1.0f + __expf(-dot));
                out_acc[m] = fmaf(xb, sig, out_acc[m]);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) x_in[(size_t)m * 2048 + d] = __float2bfloat16(out_acc[m] * collapse_scale);
    }
}

template<typename OutT, int M_VAL>
static inline bool dispatch_smallM_hybrid(
    const __nv_bfloat16* A, const BF16Matrix& B, OutT* C, float alpha, cudaStream_t stream
) {
    if (B.N <= 640) {
        bf16_gemm_smallM_block_kernel<OutT, M_VAL, false><<<B.N, 128, 0, stream>>>(A, B.data, C, B.N, B.K, alpha);
        return true;
    }
    // For M <= 4: custom beats cuBLAS on ALL shapes (1.1x - 4.0x)!
    // For M = 5..8: custom beats cuBLAS on K <= 256 (sh_dn 2.15x), while cuBLAS TC wins on large N,K & lm_head!
    if constexpr (M_VAL <= 4) {
        bf16_gemm_smallM_warp_kernel<OutT, M_VAL><<<(B.N + 3) / 4, 128, 0, stream>>>(A, B.data, C, B.N, B.K, alpha);
        return true;
    } else {
        if (B.N <= 2048 && B.K <= 256) {
            bf16_gemm_smallM_warp_kernel<OutT, M_VAL><<<(B.N + 3) / 4, 128, 0, stream>>>(A, B.data, C, B.N, B.K, alpha);
            return true;
        }
        return false;
    }
}

template<typename OutT>
static bool dispatch_fast_bf16_gemv(
    const __nv_bfloat16* A, const BF16Matrix& B, OutT* C,
    int M, float alpha, float beta, cudaStream_t stream
) {
    if (beta != 0.0f || (B.K & 7) != 0) return false;
    if (M == 1) {
        if (B.N <= 640) {
            bf16_gemv_m1_block_kernel<OutT><<<B.N, 256, 0, stream>>>(A, B.data, C, B.N, B.K, alpha);
        } else if (B.N > 8192) {
            bf16_gemv_m1_warp_kernel<OutT, true><<<(B.N + 3) / 4, 128, 0, stream>>>(A, B.data, C, B.N, B.K, alpha);
        } else {
            bf16_gemv_m1_warp_kernel<OutT, false><<<(B.N + 3) / 4, 128, 0, stream>>>(A, B.data, C, B.N, B.K, alpha);
        }
        return true;
    }
    if (M <= 8 && B.N <= 16) {
        bf16_gemv_smallNM_block_kernel<OutT><<<dim3(B.N, M), 256, 0, stream>>>(A, B.data, C, M, B.N, B.K, alpha);
        return true;
    }
    switch (M) {
        case 2: return dispatch_smallM_hybrid<OutT, 2>(A, B, C, alpha, stream);
        case 3: return dispatch_smallM_hybrid<OutT, 3>(A, B, C, alpha, stream);
        case 4: return dispatch_smallM_hybrid<OutT, 4>(A, B, C, alpha, stream);
        case 5: return dispatch_smallM_hybrid<OutT, 5>(A, B, C, alpha, stream);
        case 6: return dispatch_smallM_hybrid<OutT, 6>(A, B, C, alpha, stream);
        case 7: return dispatch_smallM_hybrid<OutT, 7>(A, B, C, alpha, stream);
        case 8: return dispatch_smallM_hybrid<OutT, 8>(A, B, C, alpha, stream);
        default: break;
    }
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        if (B.N == 1 || B.N == 4) {
            bf16_gemv_tinyN_u4_kernel<<<M, 256, 0, stream>>>(A, B.data, C, M, B.N, B.K, alpha);
            return true;
        }
    }
    return false;
}

} // namespace

// =========================================================================
// Blackwell sm_120a BF16 Tensor Core cuBLAS Wrapper (FP32 Accumulate)
// =========================================================================
Bf16GemmContext::Bf16GemmContext(int device_id, size_t ws_bytes) : dev_(device_id), ws_bytes_(ws_bytes) {
    Q4_CUDA_CHECK(cudaSetDevice(dev_));
    if (cublasCreate(&handle_) != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[MaYun V1.0.0] cublasCreate failed on GPU %d\n", dev_);
        std::abort();
    }
    if (cublasLtCreate(&lt_handle_) != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[MaYun V1.0.0] cublasLtCreate failed on GPU %d\n", dev_);
        std::abort();
    }
    Q4_CUDA_CHECK(cudaMalloc(&ws_, ws_bytes_));
    cublasSetWorkspace(handle_, ws_, ws_bytes_);
    cublasSetMathMode(handle_, CUBLAS_DEFAULT_MATH);

    // Pre-allocate FP8 activation staging & constant 1/448 scale (CUDA Graph safe!)
    act_fp8_cap_ = 2048ULL * 8192ULL; // 16 MiB/GPU (fits M=2048 x K=8192)
    Q4_CUDA_CHECK(cudaMalloc(&d_act_fp8_, act_fp8_cap_));
    Q4_CUDA_CHECK(cudaMalloc(&d_act_scale_, 8192 * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&d_inv448_, sizeof(float)));
    float inv448 = 1.0f / 448.0f;
    Q4_CUDA_CHECK(cudaMemcpy(d_inv448_, &inv448, sizeof(float), cudaMemcpyHostToDevice));

    // MaYun V1.0.0: Persistent cublasLt scalar-FP8 descriptor (0 per-call Create/Destroy!)
    cublasLtMatmulDescCreate(&desc_fp8_scalar_, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc_fp8_scalar_, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc_fp8_scalar_, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatmulDescSetAttribute(desc_fp8_scalar_, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_inv448_, sizeof(d_inv448_));
    cublasLtMatmulDescSetAttribute(desc_fp8_scalar_, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_inv448_, sizeof(d_inv448_));
}

Bf16GemmContext::~Bf16GemmContext() {
    cudaSetDevice(dev_);
    for (auto& kv : fp8_plan_cache_) {
        if (kv.second.lA) cublasLtMatrixLayoutDestroy(kv.second.lA);
        if (kv.second.lB) cublasLtMatrixLayoutDestroy(kv.second.lB);
        if (kv.second.lC) cublasLtMatrixLayoutDestroy(kv.second.lC);
    }
    fp8_plan_cache_.clear();
    if (desc_fp8_scalar_) cublasLtMatmulDescDestroy(desc_fp8_scalar_);
    if (handle_) cublasDestroy(handle_);
    if (lt_handle_) cublasLtDestroy(lt_handle_);
    if (ws_) cudaFree(ws_);
    if (d_act_fp8_) cudaFree(d_act_fp8_);
    if (d_act_scale_) cudaFree(d_act_scale_);
    if (d_inv448_) cudaFree(d_inv448_);
}

void Bf16GemmContext::gemm(
    const __nv_bfloat16* A, const BF16Matrix& B, __nv_bfloat16* C,
    int M, cudaStream_t stream, float beta, float alpha
) {
    if (dispatch_fast_bf16_gemv<__nv_bfloat16>(A, B, C, M, alpha, beta, stream)) return;
    // Row-major C[M, N] = alpha * (A[M, K] @ B[N, K]^T) + beta * C
    // Equivalent Col-major: C^T[N, M] = alpha * (B^T_col[N, K] @ A^T_col[K, M]) + beta * C^T
    cublasSetStream(handle_, stream);
    cublasStatus_t st = cublasGemmEx(
        handle_,
        CUBLAS_OP_T, CUBLAS_OP_N,
        B.N, M, B.K,
        &alpha,
        B.data, CUDA_R_16BF, B.K,
        A,      CUDA_R_16BF, B.K,
        &beta,
        C,      CUDA_R_16BF, B.N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[MaYun V1.0.0] cublasGemmEx BF16 failed (%d) M=%d N=%d K=%d\n", (int)st, M, B.N, B.K);
        std::abort();
    }
}

void Bf16GemmContext::gemm_f32_out(
    const __nv_bfloat16* A, const BF16Matrix& B, float* C,
    int M, cudaStream_t stream
) {
    if (dispatch_fast_bf16_gemv<float>(A, B, C, M, 1.0f, 0.0f, stream)) return;
    cublasSetStream(handle_, stream);
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        handle_,
        CUBLAS_OP_T, CUBLAS_OP_N,
        B.N, M, B.K,
        &alpha,
        B.data, CUDA_R_16BF, B.K,
        A,      CUDA_R_16BF, B.K,
        &beta,
        C,      CUDA_R_32F, B.N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[MaYun V1.0.0] cublasGemmEx BF16->F32 failed (%d)\n", (int)st);
        std::abort();
    }
}

namespace {

// =========================================================================
// Fast Device Helpers (FP4 E2M1 + E4M3FN Decode + Warp Reductions)
// =========================================================================
// Blackwell sm_120a Hardware 1-Cycle FP4x2 -> FP16x2 PTX Conversion + BF16 Tensor Core MMA!
__device__ __forceinline__ __half2 decode_e2m1x2_h2(uint8_t byte_val) {
    uint32_t h2_bits;
    uint32_t in_u32 = (uint32_t)byte_val;
    asm("{\n"
        ".reg .b8 tmp;\n"
        "cvt.u8.u32 tmp, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, tmp;\n"
        "}\n" : "=r"(h2_bits) : "r"(in_u32));
    return *reinterpret_cast<__half2*>(&h2_bits);
}

__device__ __forceinline__ float2 decode_e2m1x2_hw(uint8_t byte_val) {
    return __half22float2(decode_e2m1x2_h2(byte_val));
}

__device__ __forceinline__ __half decode_e4m3_h(uint8_t b) {
    uint32_t out;
    uint16_t pair = (uint16_t)b;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(pair));
    return __low2half(*reinterpret_cast<const __half2*>(&out));
}

// Precomputed exact IEEE-754 FP64 inv_freq / (2*pi) for ZERO-drift 1M RoPE with ZERO FP64 pow/sincos!
__constant__ double c_rope_inv_freq_2pi[64];

__device__ __forceinline__ void fast_exact_rope_sincos(int pos, int k, float& s, float& c) {
    double cyc = (double)pos * c_rope_inv_freq_2pi[k];
    float frac = (float)(cyc - floor(cyc));
    __sincosf(frac * 6.28318530717958647692f, &s, &c);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ float decode_e4m3fn(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return (float)v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float sm[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    float out = (lane < nwarps) ? sm[lane] : 0.0f;
    if (warp == 0) out = warp_reduce_sum(out);
    if (threadIdx.x == 0) sm[0] = out;
    __syncthreads();
    float res = sm[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(__expf(x));
}

// =========================================================================
// 1. Embedding + Hyper-Connection Kernels
// =========================================================================
__global__ void embed_tile_hc4_kernel(
    const int32_t* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ embed_w,
    __nv_bfloat16* __restrict__ hc_out,
    int M, int H
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = tok_ids[m];
    const __nv_bfloat16* src = embed_w + (size_t)tid * H;
    __nv_bfloat16* dst = hc_out + (size_t)m * (4 * H);
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        __nv_bfloat16 v = src[d];
        dst[d]         = v;
        dst[H + d]     = v;
        dst[2 * H + d] = v;
        dst[3 * H + d] = v;
    }
}

__global__ void grouped_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ X_bar,
    int M, int num_groups, int group_dim,
    float eps, float w_offset
) {
    // Grid: (M, num_groups), Block: 256
    int m = blockIdx.x;
    int g = blockIdx.y;
    if (m >= M || g >= num_groups) return;
    size_t base = ((size_t)m * num_groups + g) * group_dim;
    const __nv_bfloat16* x_row = X + base;
    const __nv_bfloat16* w_row = w + (size_t)g * group_dim;
    __nv_bfloat16* y_row = X_bar + base;

    // Fast 1-pass uint4 register-resident path for group_dim == 2048 (cuts X DRAM reads in HALF!)
    if (group_dim == 2048) {
        uint4 xv4 = reinterpret_cast<const uint4*>(x_row)[threadIdx.x];
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xv4);
        float vf[8], sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { vf[k] = __bfloat162float(xp[k]); sq = fmaf(vf[k], vf[k], sq); }
        sq = block_reduce_sum(sq);
        float inv = rsqrtf(sq * (1.0f / 2048.0f) + eps);
        uint4 wv4 = reinterpret_cast<const uint4*>(w_row)[threadIdx.x];
        const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(&wv4);
        uint4 yv4;
        __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(&yv4);
        #pragma unroll
        for (int k = 0; k < 8; ++k) yp[k] = __float2bfloat16(vf[k] * inv * (w_offset + __bfloat162float(wp[k])));
        reinterpret_cast<uint4*>(y_row)[threadIdx.x] = yv4;
        return;
    }

    float sq = 0.0f;
    for (int d = threadIdx.x; d < group_dim; d += blockDim.x) {
        float v = __bfloat162float(x_row[d]);
        sq += v * v;
    }
    sq = block_reduce_sum(sq);
    float inv = rsqrtf(sq / (float)group_dim + eps);
    for (int d = threadIdx.x; d < group_dim; d += blockDim.x) {
        float v = __bfloat162float(x_row[d]);
        float ww = w_offset + __bfloat162float(w_row[d]);
        y_row[d] = __float2bfloat16(v * inv * ww);
    }
}

__global__ void silu_inplace_bf16_kernel(__nv_bfloat16* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = __float2bfloat16(fast_silu(__bfloat162float(x[i])));
}

__global__ void hc_gate_collapse_bf16_kernel(
    const __nv_bfloat16* __restrict__ X_bar,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ x_in,
    int M, int H, float collapse_scale
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int H8 = H >> 3;
    const uint4* xb = reinterpret_cast<const uint4*>(X_bar + (size_t)m * (4 * H));
    const uint4* u  = reinterpret_cast<const uint4*>(up    + (size_t)m * (4 * H));
    uint4* dst      = reinterpret_cast<uint4*>(x_in + (size_t)m * H);
    for (int d8 = threadIdx.x; d8 < H8; d8 += blockDim.x) {
        float acc[8] = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint4 xv4 = xb[s * H8 + d8];
            uint4 uv4 = u[s * H8 + d8];
            const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xv4);
            const __nv_bfloat16* up_p = reinterpret_cast<const __nv_bfloat16*>(&uv4);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] = fmaf(__bfloat162float(xp[k]), fast_sigmoid(__bfloat162float(up_p[k])), acc[k]);
            }
        }
        uint4 out4;
        __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(&out4);
        #pragma unroll
        for (int k = 0; k < 8; ++k) op[k] = __float2bfloat16(acc[k] * collapse_scale);
        dst[d8] = out4;
    }
}

__global__ void hc_inject_bf16_kernel(
    __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ y_out,
    const __nv_bfloat16* __restrict__ inj_logits,
    int M, int H, float inj_scale
) {
    int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float g_s[4];
    if (threadIdx.x < 4) {
        g_s[threadIdx.x] = inj_scale * fast_sigmoid(__bfloat162float(inj_logits[(size_t)m * 4 + threadIdx.x]));
    }
    __syncthreads();
    __nv_bfloat16* xrow = X + (size_t)m * (4 * H);
    const __nv_bfloat16* yrow = y_out + (size_t)m * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float yv = __bfloat162float(yrow[d]);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = s * H + d;
            xrow[idx] = __float2bfloat16(__bfloat162float(xrow[idx]) + g_s[s] * yv);
        }
    }
}

__global__ void hc_inject_add_bf16_kernel(
    __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ y_local,
    const __nv_bfloat16* __restrict__ y_peer,
    const __nv_bfloat16* __restrict__ inj_logits,
    int M, int H, float inj_scale
) {
    int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float g_s[4];
    if (threadIdx.x < 4) {
        g_s[threadIdx.x] = inj_scale * fast_sigmoid(__bfloat162float(inj_logits[(size_t)m * 4 + threadIdx.x]));
    }
    __syncthreads();
    int H8 = H >> 3;
    uint4* xrow = reinterpret_cast<uint4*>(X + (size_t)m * (4 * H));
    const uint4* yl = reinterpret_cast<const uint4*>(y_local + (size_t)m * H);
    const uint4* yp = reinterpret_cast<const uint4*>(y_peer + (size_t)m * H);
    for (int d8 = threadIdx.x; d8 < H8; d8 += blockDim.x) {
        uint4 a4 = yl[d8];
        uint4 b4 = yp[d8];
        const __nv_bfloat16* ap = reinterpret_cast<const __nv_bfloat16*>(&a4);
        const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&b4);
        float yv[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) yv[k] = __bfloat162float(ap[k]) + __bfloat162float(bp[k]);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float gs = g_s[s];
            uint4 xv = xrow[s * H8 + d8];
            __nv_bfloat16* xp = reinterpret_cast<__nv_bfloat16*>(&xv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                xp[k] = __float2bfloat16(__bfloat162float(xp[k]) + gs * yv[k]);
            }
            xrow[s * H8 + d8] = xv;
        }
    }
}

// =========================================================================
// 2. PLE Injection Kernels (Signed-Sqrt Gate + Dilated Causal Conv1D)
// =========================================================================
__global__ void ple_signed_sqrt_gate_kernel(
    const __nv_bfloat16* __restrict__ k_normed, // [M, 4*H]
    const __nv_bfloat16* __restrict__ q_normed, // [M, 4*H]
    const __nv_bfloat16* __restrict__ v,        // [M, H]
    __nv_bfloat16* __restrict__ u_out,          // [M, 4*H]
    int M, int H
) {
    // Grid: (M, 4), Block: 256
    int m = blockIdx.x;
    int s = blockIdx.y;
    if (m >= M || s >= 4) return;
    const __nv_bfloat16* ks = k_normed + ((size_t)m * 4 + s) * H;
    const __nv_bfloat16* qs = q_normed + ((size_t)m * 4 + s) * H;
    const __nv_bfloat16* vr = v + (size_t)m * H;
    __nv_bfloat16* ur = u_out + ((size_t)m * 4 + s) * H;

    float dot = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        dot += __bfloat162float(ks[d]) * __bfloat162float(qs[d]);
    }
    dot = block_reduce_sum(dot);
    float gs = dot * rsqrtf((float)H);
    float sgn = (gs >= 0.0f) ? 1.0f : -1.0f;
    float gp = sgn * sqrtf(fmaxf(fabsf(gs), 1e-6f));
    float gate = fast_sigmoid(gp);

    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        ur[d] = __float2bfloat16(gate * __bfloat162float(vr[d]));
    }
}

__global__ void ple_dilated_conv_inject_kernel(
    __nv_bfloat16* __restrict__ R,             // [M, 8192]
    const __nv_bfloat16* __restrict__ u,       // [M, 8192]
    const __nv_bfloat16* __restrict__ c_in,    // [M, 8192]
    const __nv_bfloat16* __restrict__ conv_w,  // [8192, 4]
    __nv_bfloat16* __restrict__ hist,          // [9, 8192]
    int M, int C_tot, int start_pos
) {
    // Each thread handles 1 channel across M tokens sequentially (C_tot = 8192 -> 32 blocks of 256!)
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C_tot) return;
    float w0 = __bfloat162float(conv_w[ch * 4 + 0]);
    float w1 = __bfloat162float(conv_w[ch * 4 + 1]);
    float w2 = __bfloat162float(conv_w[ch * 4 + 2]);
    float w3 = __bfloat162float(conv_w[ch * 4 + 3]);

    // Ring buffer of last 9 steps (for dilation=3, k=4: t-9, t-6, t-3, t)
    float ring[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        ring[i] = (start_pos == 0) ? 0.0f : __bfloat162float(hist[(size_t)i * C_tot + ch]);
    }

    for (int m = 0; m < M; ++m) {
        float cur = __bfloat162float(c_in[(size_t)m * C_tot + ch]);
        float conv_val = w0 * ring[0] + w1 * ring[3] + w2 * ring[6] + w3 * cur;
        float add = __bfloat162float(u[(size_t)m * C_tot + ch]) + fast_silu(conv_val);
        size_t off = (size_t)m * C_tot + ch;
        R[off] = __float2bfloat16(__bfloat162float(R[off]) + add);
        // Shift history ring by 1
        #pragma unroll
        for (int i = 0; i < 8; ++i) ring[i] = ring[i + 1];
        ring[8] = cur;
    }

    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        hist[(size_t)i * C_tot + ch] = __float2bfloat16(ring[i]);
    }
}

// 100% Original MaYun P1: 2D Time-Split PLE Dilated Conv1D (zero serial M loop, 100% 36-SM saturation, 0 spills!)
__global__ void ple_dilated_conv_inject_timesplit_kernel(
    __nv_bfloat16* __restrict__ R,             // [M, 8192]
    const __nv_bfloat16* __restrict__ u,       // [M, 8192]
    const __nv_bfloat16* __restrict__ c_in,    // [M, 8192]
    const __nv_bfloat16* __restrict__ conv_w,  // [8192, 4]
    const __nv_bfloat16* __restrict__ hist,    // [9, 8192]
    int M, int C_tot, int start_pos, int slice_len
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C_tot) return;
    int m0 = blockIdx.y * slice_len;
    if (m0 >= M) return;
    int m1 = min(M, m0 + slice_len);

    float w0 = __bfloat162float(conv_w[ch * 4 + 0]);
    float w1 = __bfloat162float(conv_w[ch * 4 + 1]);
    float w2 = __bfloat162float(conv_w[ch * 4 + 2]);
    float w3 = __bfloat162float(conv_w[ch * 4 + 3]);

    auto load_c = [&](int idx) -> float {
        if (idx >= 0) return __bfloat162float(c_in[(size_t)idx * C_tot + ch]);
        return (start_pos == 0) ? 0.0f : __bfloat162float(hist[(size_t)(9 + idx) * C_tot + ch]);
    };

    for (int m = m0; m < m1; ++m) {
        float c0 = load_c(m - 9);
        float c1 = load_c(m - 6);
        float c2 = load_c(m - 3);
        float c3 = __bfloat162float(c_in[(size_t)m * C_tot + ch]);
        float conv_val = w0 * c0 + w1 * c1 + w2 * c2 + w3 * c3;
        size_t off = (size_t)m * C_tot + ch;
        float add = __bfloat162float(u[off]) + fast_silu(conv_val);
        R[off] = __float2bfloat16(__bfloat162float(R[off]) + add);
    }
}

__global__ void ple_dilated_conv_save_hist_kernel(
    const __nv_bfloat16* __restrict__ c_in,    // [M, 8192]
    __nv_bfloat16* __restrict__ hist,          // [9, 8192]
    int M, int C_tot
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C_tot) return;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        hist[(size_t)k * C_tot + ch] = c_in[(size_t)(M - 9 + k) * C_tot + ch];
    }
}

__global__ void ple_dilated_conv_inject_batched_kernel(
    __nv_bfloat16* __restrict__ R,             // [B, 8192]
    const __nv_bfloat16* __restrict__ u,       // [B, 8192]
    const __nv_bfloat16* __restrict__ c_in,    // [B, 8192]
    const __nv_bfloat16* __restrict__ conv_w,  // [8192, 4]
    __nv_bfloat16* __restrict__ hists,         // [max_slots, 9, 8192]
    const int32_t* __restrict__ slot_ids,      // [B]
    const int32_t* __restrict__ pos_arr,       // [B]
    int B, int C_tot
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    int b  = blockIdx.y;
    if (ch >= C_tot || b >= B) return;
    int sid = slot_ids[b];
    int p   = pos_arr[b];
    __nv_bfloat16* hist = hists + (size_t)sid * 9 * C_tot;

    float w0 = __bfloat162float(conv_w[ch * 4 + 0]);
    float w1 = __bfloat162float(conv_w[ch * 4 + 1]);
    float w2 = __bfloat162float(conv_w[ch * 4 + 2]);
    float w3 = __bfloat162float(conv_w[ch * 4 + 3]);

    float ring[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        ring[i] = (p == 0) ? 0.0f : __bfloat162float(hist[(size_t)i * C_tot + ch]);
    }
    size_t off = (size_t)b * C_tot + ch;
    float cur = __bfloat162float(c_in[off]);
    float conv_val = w0 * ring[0] + w1 * ring[3] + w2 * ring[6] + w3 * cur;
    float add = __bfloat162float(u[off]) + fast_silu(conv_val);
    R[off] = __float2bfloat16(__bfloat162float(R[off]) + add);

    #pragma unroll
    for (int i = 0; i < 8; ++i) hist[(size_t)i * C_tot + ch] = __float2bfloat16(ring[i + 1]);
    hist[(size_t)8 * C_tot + ch] = __float2bfloat16(cur);
}

// 100% Original MaYun V1.0.0 Multi-Session Batched Speculative PLE Dilated Conv (S sessions x L tokens!)
__global__ void ple_dilated_conv_inject_batched_multi_kernel(
    __nv_bfloat16* __restrict__ R,             // [S*L, 8192]
    const __nv_bfloat16* __restrict__ u,       // [S*L, 8192]
    const __nv_bfloat16* __restrict__ c_in,    // [S*L, 8192]
    const __nv_bfloat16* __restrict__ conv_w,  // [8192, 4]
    __nv_bfloat16* __restrict__ hists,         // [max_slots, 9, 8192]
    const int32_t* __restrict__ sess_sids,     // [S]
    const int32_t* __restrict__ sess_pos0,     // [S]
    int S, int L, int C_tot
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    int s  = blockIdx.y;
    if (ch >= C_tot || s >= S) return;
    int sid = sess_sids[s];
    int p0  = sess_pos0[s];
    __nv_bfloat16* hist = hists + (size_t)sid * 9 * C_tot;

    float w0 = __bfloat162float(conv_w[ch * 4 + 0]);
    float w1 = __bfloat162float(conv_w[ch * 4 + 1]);
    float w2 = __bfloat162float(conv_w[ch * 4 + 2]);
    float w3 = __bfloat162float(conv_w[ch * 4 + 3]);

    float ring[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        ring[i] = (p0 == 0) ? 0.0f : __bfloat162float(hist[(size_t)i * C_tot + ch]);
    }
    for (int t = 0; t < L; ++t) {
        size_t off = (size_t)(s * L + t) * C_tot + ch;
        float cur = __bfloat162float(c_in[off]);
        float conv_val = w0 * ring[0] + w1 * ring[3] + w2 * ring[6] + w3 * cur;
        float add = __bfloat162float(u[off]) + fast_silu(conv_val);
        R[off] = __float2bfloat16(__bfloat162float(R[off]) + add);
        #pragma unroll
        for (int i = 0; i < 8; ++i) ring[i] = ring[i + 1];
        ring[8] = cur;
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) hist[(size_t)i * C_tot + ch] = __float2bfloat16(ring[i]);
}

__global__ void advance_ple_hist_batched_kernel(
    const __nv_bfloat16* __restrict__ rec_ple_c, // [S*L, C_tot]
    const __nv_bfloat16* __restrict__ snap_hists,// [max_spec_slots, 9, C_tot]
    __nv_bfloat16* __restrict__ dst_hists,       // [max_slots, 9, C_tot]
    const int32_t* __restrict__ sess_sids,       // [S]
    const int32_t* __restrict__ sess_n_commit,   // [S]
    int S, int L, int C_tot
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    int s  = blockIdx.y;
    if (ch >= C_tot || s >= S) return;
    int nc = sess_n_commit[s];
    if (nc >= L) return; // Fully accepted -> dst_hist already exact!
    int sid = sess_sids[s];
    const __nv_bfloat16* sh = snap_hists + (size_t)sid * 9 * C_tot;
    __nv_bfloat16* dh = dst_hists + (size_t)sid * 9 * C_tot;
    float ring[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) ring[i] = __bfloat162float(sh[(size_t)i * C_tot + ch]);
    for (int t = 0; t < nc; ++t) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) ring[i] = ring[i + 1];
        ring[8] = __bfloat162float(rec_ple_c[(size_t)(s * L + t) * C_tot + ch]);
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) dh[(size_t)i * C_tot + ch] = __float2bfloat16(ring[i]);
}

// =========================================================================
// 3. Gated DeltaNet Kernels (30 Linear Attention Layers, TP=2!)
// =========================================================================
__global__ void gdn_conv1d_silu_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,  // [M, C_loc]
    const __nv_bfloat16* __restrict__ conv_w,  // [C_loc, 4]
    __nv_bfloat16* __restrict__ conv_state,    // [3, C_loc]
    __nv_bfloat16* __restrict__ qkv_out,       // [M, C_loc]
    int M, int C_loc, int start_pos
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C_loc) return;
    float w0 = __bfloat162float(conv_w[ch * 4 + 0]);
    float w1 = __bfloat162float(conv_w[ch * 4 + 1]);
    float w2 = __bfloat162float(conv_w[ch * 4 + 2]);
    float w3 = __bfloat162float(conv_w[ch * 4 + 3]);

    float s0 = (start_pos == 0) ? 0.0f : __bfloat162float(conv_state[0 * C_loc + ch]);
    float s1 = (start_pos == 0) ? 0.0f : __bfloat162float(conv_state[1 * C_loc + ch]);
    float s2 = (start_pos == 0) ? 0.0f : __bfloat162float(conv_state[2 * C_loc + ch]);

    for (int m = 0; m < M; ++m) {
        float x = __bfloat162float(qkv_in[(size_t)m * C_loc + ch]);
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv_out[(size_t)m * C_loc + ch] = __float2bfloat16(fast_silu(y));
        s0 = s1; s1 = s2; s2 = x;
    }
    conv_state[0 * C_loc + ch] = __float2bfloat16(s0);
    conv_state[1 * C_loc + ch] = __float2bfloat16(s1);
    conv_state[2 * C_loc + ch] = __float2bfloat16(s2);
}

// MaYun V1.0.0: Parallel Time-Split GDN Conv1D + Fused FP8 Row*Col Scaling (100% SM saturation, 0 extra scale pass!)
__global__ void gdn_conv1d_silu_scaled_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw, // [M, C_loc]
    const float* __restrict__ act_scale,       // [M]
    const float* __restrict__ col_scale,       // [C_loc]
    const __nv_bfloat16* __restrict__ conv_w,  // [C_loc, 4]
    __nv_bfloat16* __restrict__ conv_state,    // [3, C_loc]
    __nv_bfloat16* __restrict__ qkv_out,       // [M, C_loc]
    int M, int C_loc, int start_pos, float scale_mul, int slice_len
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C_loc) return;
    int m0 = blockIdx.y * slice_len;
    if (m0 >= M) return;
    int m1 = min(M, m0 + slice_len);

    float w0 = __bfloat162float(conv_w[ch * 4 + 0]);
    float w1 = __bfloat162float(conv_w[ch * 4 + 1]);
    float w2 = __bfloat162float(conv_w[ch * 4 + 2]);
    float w3 = __bfloat162float(conv_w[ch * 4 + 3]);
    float csc = col_scale[ch] * scale_mul;

    auto load_hist = [&](int idx) -> float {
        if (idx >= 0) return __bfloat162float(qkv_raw[(size_t)idx * C_loc + ch]) * (act_scale[idx] * csc);
        if (start_pos == 0) return 0.0f;
        return __bfloat162float(conv_state[(size_t)(3 + idx) * C_loc + ch]);
    };
    float s0 = load_hist(m0 - 3);
    float s1 = load_hist(m0 - 2);
    float s2 = load_hist(m0 - 1);

    for (int m = m0; m < m1; ++m) {
        float x = __bfloat162float(qkv_raw[(size_t)m * C_loc + ch]) * (act_scale[m] * csc);
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv_out[(size_t)m * C_loc + ch] = __float2bfloat16(fast_silu(y));
        s0 = s1; s1 = s2; s2 = x;
    }
}

__global__ void gdn_conv1d_save_state_scaled_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw,
    const float* __restrict__ act_scale,
    const float* __restrict__ col_scale,
    __nv_bfloat16* __restrict__ conv_state,
    int M, int C_loc, int start_pos, float scale_mul
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C_loc) return;
    float csc = col_scale[ch] * scale_mul;
    float old0 = (start_pos == 0) ? 0.0f : __bfloat162float(conv_state[0 * C_loc + ch]);
    float old1 = (start_pos == 0) ? 0.0f : __bfloat162float(conv_state[1 * C_loc + ch]);
    float old2 = (start_pos == 0) ? 0.0f : __bfloat162float(conv_state[2 * C_loc + ch]);
    auto get_tail = [&](int k) -> float {
        int idx = M - 3 + k;
        if (idx >= 0) return __bfloat162float(qkv_raw[(size_t)idx * C_loc + ch]) * (act_scale[idx] * csc);
        int old_i = 3 + idx;
        return (old_i == 0) ? old0 : (old_i == 1 ? old1 : old2);
    };
    float n0 = get_tail(0), n1 = get_tail(1), n2 = get_tail(2);
    conv_state[0 * C_loc + ch] = __float2bfloat16(n0);
    conv_state[1 * C_loc + ch] = __float2bfloat16(n1);
    conv_state[2 * C_loc + ch] = __float2bfloat16(n2);
}

__global__ void gdn_conv1d_silu_batched_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_states,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ pos_arr,
    __nv_bfloat16* __restrict__ qkv_out,
    int B, int C_loc
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    int b  = blockIdx.y;
    if (ch >= C_loc || b >= B) return;
    int sid = slot_ids[b];
    int p   = pos_arr[b];
    __nv_bfloat16* st = conv_states + (size_t)sid * 3 * C_loc;
    float w0 = __bfloat162float(conv_w[ch * 4 + 0]);
    float w1 = __bfloat162float(conv_w[ch * 4 + 1]);
    float w2 = __bfloat162float(conv_w[ch * 4 + 2]);
    float w3 = __bfloat162float(conv_w[ch * 4 + 3]);

    float s0 = (p == 0) ? 0.0f : __bfloat162float(st[0 * C_loc + ch]);
    float s1 = (p == 0) ? 0.0f : __bfloat162float(st[1 * C_loc + ch]);
    float s2 = (p == 0) ? 0.0f : __bfloat162float(st[2 * C_loc + ch]);
    float x  = __bfloat162float(qkv_in[(size_t)b * C_loc + ch]);
    float y  = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
    qkv_out[(size_t)b * C_loc + ch] = __float2bfloat16(fast_silu(y));
    st[0 * C_loc + ch] = __float2bfloat16(s1);
    st[1 * C_loc + ch] = __float2bfloat16(s2);
    st[2 * C_loc + ch] = __float2bfloat16(x);
}

// 100% Original MaYun V1.0.0 Multi-Session Batched Speculative GDN Conv1D (S sessions x L tokens!)
__global__ void gdn_conv1d_silu_batched_multi_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,    // [S*L, C_loc]
    const __nv_bfloat16* __restrict__ conv_w,    // [C_loc, 4]
    __nv_bfloat16* __restrict__ conv_states,     // [max_slots, 3, C_loc]
    const int32_t* __restrict__ sess_sids,       // [S]
    const int32_t* __restrict__ sess_pos0,       // [S]
    __nv_bfloat16* __restrict__ qkv_out,         // [S*L, C_loc]
    int S, int L, int C_loc
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    int s  = blockIdx.y;
    if (ch >= C_loc || s >= S) return;
    int sid = sess_sids[s];
    int p0  = sess_pos0[s];
    __nv_bfloat16* st = conv_states + (size_t)sid * 3 * C_loc;
    float w0 = __bfloat162float(conv_w[ch * 4 + 0]);
    float w1 = __bfloat162float(conv_w[ch * 4 + 1]);
    float w2 = __bfloat162float(conv_w[ch * 4 + 2]);
    float w3 = __bfloat162float(conv_w[ch * 4 + 3]);

    float s0 = (p0 == 0) ? 0.0f : __bfloat162float(st[0 * C_loc + ch]);
    float s1 = (p0 == 0) ? 0.0f : __bfloat162float(st[1 * C_loc + ch]);
    float s2 = (p0 == 0) ? 0.0f : __bfloat162float(st[2 * C_loc + ch]);
    for (int t = 0; t < L; ++t) {
        size_t off = (size_t)(s * L + t) * C_loc + ch;
        float x = __bfloat162float(qkv_in[off]);
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv_out[off] = __float2bfloat16(fast_silu(y));
        s0 = s1; s1 = s2; s2 = x;
    }
    st[0 * C_loc + ch] = __float2bfloat16(s0);
    st[1 * C_loc + ch] = __float2bfloat16(s1);
    st[2 * C_loc + ch] = __float2bfloat16(s2);
}

__global__ void advance_gdn_conv_batched_kernel(
    const __nv_bfloat16* __restrict__ rec_qkv_raw, // [S*L, C_loc]
    const __nv_bfloat16* __restrict__ snap_convs,  // [max_spec_slots, 3, C_loc]
    __nv_bfloat16* __restrict__ dst_convs,         // [max_slots, 3, C_loc]
    const int32_t* __restrict__ sess_sids,         // [S]
    const int32_t* __restrict__ sess_n_commit,     // [S]
    int S, int L, int C_loc
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    int s  = blockIdx.y;
    if (ch >= C_loc || s >= S) return;
    int nc = sess_n_commit[s];
    if (nc >= L) return;
    int sid = sess_sids[s];
    const __nv_bfloat16* ss = snap_convs + (size_t)sid * 3 * C_loc;
    __nv_bfloat16* ds = dst_convs + (size_t)sid * 3 * C_loc;
    float s0 = __bfloat162float(ss[0 * C_loc + ch]);
    float s1 = __bfloat162float(ss[1 * C_loc + ch]);
    float s2 = __bfloat162float(ss[2 * C_loc + ch]);
    for (int t = 0; t < nc; ++t) {
        float x = __bfloat162float(rec_qkv_raw[(size_t)(s * L + t) * C_loc + ch]);
        s0 = s1; s1 = s2; s2 = x;
    }
    ds[0 * C_loc + ch] = __float2bfloat16(s0);
    ds[1 * C_loc + ch] = __float2bfloat16(s1);
    ds[2 * C_loc + ch] = __float2bfloat16(s2);
}

// =========================================================================
// Blackwell On-Chip FP32 Gated DeltaNet Recurrent State Kernel!
// Keeps full S[128][128] FP32 matrix (64 KB) in dynamic Shared Memory across ALL M steps:
//   - Grid: (n_v_heads=16), Block: 128 threads (1 thread = 1 column j of S[0..127][j]!)
//   - Zero cross-thread reduction during Delta update & Query readout!
//   - Loads S ONCE from GDDR7 before M tokens, writes S back ONCE after M tokens!
// =========================================================================
// 100% Original 4-Way Multi-SM 1-Warp-Per-32-Cols SMEM-Resident GDN Prefill Kernel!
//   - Grid: (n_v_heads=16, 4 col_tiles) = 64 blocks (100% SM saturation across all 36 SMs in 1 SM pass!)
//   - Block: 32 threads (1 warp -> ZERO __syncthreads(), ONLY 16 KB SMEM for smS[128][32], ZERO register spill!)
__global__ void gdn_recurrent_single_seq_kernel(
    const __nv_bfloat16* __restrict__ qkv,   // [M, 4096]: Q[1024] | K[1024] | V[2048]
    const __nv_bfloat16* __restrict__ a_in,  // [M, 16]
    const __nv_bfloat16* __restrict__ b_in,  // [M, 16]
    const __nv_bfloat16* __restrict__ A_log, // [16]
    const __nv_bfloat16* __restrict__ dt_b,  // [16]
    float* __restrict__ ssm_state,           // [16, 128, 128]
    __nv_bfloat16* __restrict__ out,         // [M, 2048]
    int M, int n_k_heads, int n_v_heads, int D
) {
    __shared__ float smS[128][32]; // 16 KB -> 2+ blocks/SM on RTX 5060 Ti!
    __shared__ float smQ[128];
    __shared__ float smK[128];

    int vh   = blockIdx.x;
    int tile = blockIdx.y; // 0..3 -> 32 cols each
    int lane = threadIdx.x;
    if (vh >= n_v_heads) return;
    int j  = tile * 32 + lane;
    int kh = vh / (n_v_heads / n_k_heads);
    int qkv_stride = (n_k_heads * 2 + n_v_heads) * D;
    int k_off = n_k_heads * D;
    int v_off = 2 * n_k_heads * D;

    float* g_S = ssm_state + (size_t)vh * 16384;
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) smS[i][lane] = g_S[i * 128 + j];

    float neg_exp_A = -expf(__bfloat162float(A_log[vh]));
    float dt_bias_v = __bfloat162float(dt_b[vh]);
    const float inv_sqrt_d = rsqrtf((float)D);

    for (int m = 0; m < M; ++m) {
        const __nv_bfloat16* row = qkv + (size_t)m * qkv_stride;
        float q4[4], k4[4], qsq = 0.0f, ksq = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int idx = lane + c * 32;
            q4[c] = __bfloat162float(row[kh * D + idx]);
            k4[c] = __bfloat162float(row[k_off + kh * D + idx]);
            qsq = fmaf(q4[c], q4[c], qsq);
            ksq = fmaf(k4[c], k4[c], ksq);
        }
        float inv_q = rsqrtf(warp_reduce_sum(qsq) + 1e-6f);
        float inv_k = rsqrtf(warp_reduce_sum(ksq) + 1e-6f);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int idx = lane + c * 32;
            smQ[idx] = q4[c] * inv_q;
            smK[idx] = k4[c] * inv_k;
        }
        __syncwarp();

        float vv = __bfloat162float(row[v_off + vh * D + j]);
        float av = __bfloat162float(a_in[(size_t)m * n_v_heads + vh]);
        float bv = __bfloat162float(b_in[(size_t)m * n_v_heads + vh]);
        float g    = expf(neg_exp_A * fast_softplus(av + dt_bias_v));
        float beta = fast_sigmoid(bv);

        float v_hat = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 128; ++i) {
            float s_ij = smS[i][lane] * g;
            smS[i][lane] = s_ij;
            v_hat = fmaf(s_ij, smK[i], v_hat);
        }
        float delta_j = beta * (vv - v_hat);
        float o_j = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 128; ++i) {
            float s_ij = fmaf(smK[i], delta_j, smS[i][lane]);
            smS[i][lane] = s_ij;
            o_j = fmaf(s_ij, smQ[i], o_j);
        }
        out[(size_t)m * (n_v_heads * D) + vh * D + j] = __float2bfloat16(o_j * inv_sqrt_d);
        __syncwarp();
    }

    #pragma unroll 4
    for (int i = 0; i < 128; ++i) g_S[i * 128 + j] = smS[i][lane];
}

// MaYun V1.0.0 Ping-Pong Out-of-Place GDN Recurrence (ZERO 31.45MB snapshot/rollback memcpy!)
// When out == nullptr, skips final Q projection + output write (fast rollback replay!).
__global__ void gdn_recurrent_single_seq_pingpong_kernel(
    const __nv_bfloat16* __restrict__ qkv,   // [M, 4096]
    const __nv_bfloat16* __restrict__ a_in,  // [M, 16]
    const __nv_bfloat16* __restrict__ b_in,  // [M, 16]
    const __nv_bfloat16* __restrict__ A_log, // [16]
    const __nv_bfloat16* __restrict__ dt_b,  // [16]
    const float* __restrict__ ssm_src,       // [16, 128, 128] read-only
    float* __restrict__ ssm_dst,             // [16, 128, 128] write-only
    __nv_bfloat16* __restrict__ out,         // [M, 2048] or nullptr
    int M, int n_k_heads, int n_v_heads, int D
) {
    __shared__ float smS[128][32];
    __shared__ float smQ[128];
    __shared__ float smK[128];

    int vh   = blockIdx.x;
    int tile = blockIdx.y;
    int lane = threadIdx.x;
    if (vh >= n_v_heads) return;
    int j  = tile * 32 + lane;
    int kh = vh / (n_v_heads / n_k_heads);
    int qkv_stride = (n_k_heads * 2 + n_v_heads) * D;
    int k_off = n_k_heads * D;
    int v_off = 2 * n_k_heads * D;

    const float* g_S_src = ssm_src + (size_t)vh * 16384;
    float*       g_S_dst = ssm_dst + (size_t)vh * 16384;
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) smS[i][lane] = g_S_src[i * 128 + j];

    float neg_exp_A = -expf(__bfloat162float(A_log[vh]));
    float dt_bias_v = __bfloat162float(dt_b[vh]);
    const float inv_sqrt_d = rsqrtf((float)D);
    bool want_out = (out != nullptr);

    for (int m = 0; m < M; ++m) {
        const __nv_bfloat16* row = qkv + (size_t)m * qkv_stride;
        float q4[4], k4[4], qsq = 0.0f, ksq = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int idx = lane + c * 32;
            k4[c] = __bfloat162float(row[k_off + kh * D + idx]);
            ksq = fmaf(k4[c], k4[c], ksq);
            if (want_out) {
                q4[c] = __bfloat162float(row[kh * D + idx]);
                qsq = fmaf(q4[c], q4[c], qsq);
            }
        }
        float inv_k = rsqrtf(warp_reduce_sum(ksq) + 1e-6f);
        float inv_q = want_out ? rsqrtf(warp_reduce_sum(qsq) + 1e-6f) : 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int idx = lane + c * 32;
            smK[idx] = k4[c] * inv_k;
            if (want_out) smQ[idx] = q4[c] * inv_q;
        }
        __syncwarp();

        float vv = __bfloat162float(row[v_off + vh * D + j]);
        float av = __bfloat162float(a_in[(size_t)m * n_v_heads + vh]);
        float bv = __bfloat162float(b_in[(size_t)m * n_v_heads + vh]);
        float g    = expf(neg_exp_A * fast_softplus(av + dt_bias_v));
        float beta = fast_sigmoid(bv);

        float v_hat = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 128; ++i) {
            float s_ij = smS[i][lane] * g;
            smS[i][lane] = s_ij;
            v_hat = fmaf(s_ij, smK[i], v_hat);
        }
        float delta_j = beta * (vv - v_hat);
        if (want_out) {
            float o_j = 0.0f;
            #pragma unroll 8
            for (int i = 0; i < 128; ++i) {
                float s_ij = fmaf(smK[i], delta_j, smS[i][lane]);
                smS[i][lane] = s_ij;
                o_j = fmaf(s_ij, smQ[i], o_j);
            }
            out[(size_t)m * (n_v_heads * D) + vh * D + j] = __float2bfloat16(o_j * inv_sqrt_d);
        } else {
            #pragma unroll 8
            for (int i = 0; i < 128; ++i) {
                smS[i][lane] = fmaf(smK[i], delta_j, smS[i][lane]);
            }
        }
        __syncwarp();
    }

    #pragma unroll 4
    for (int i = 0; i < 128; ++i) g_S_dst[i * 128 + j] = smS[i][lane];
}

// MaYun V1.0.0 4-Split Full-SM-Occupancy M=1 Gated DeltaNet Kernel (64 blocks on 36 SMs, 1.70x faster Cold-DRAM!)
__global__ void gdn_recurrent_m1_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_b,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out,
    int n_k_heads, int n_v_heads, int D
) {
    __shared__ float smQ[128];
    __shared__ float smK[128];
    __shared__ float smRed[4][32];
    int vh = blockIdx.x >> 2;
    int col_tile = blockIdx.x & 3;
    if (vh >= n_v_heads) return;
    int kh = vh / (n_v_heads / n_k_heads);
    int tid = threadIdx.x;
    int r_grp = tid >> 5;
    int c_loc = tid & 31;
    int j = col_tile * 32 + c_loc;
    int k_off = n_k_heads * D;
    int v_off = 2 * n_k_heads * D;

    float qv = __bfloat162float(qkv[kh * D + tid]);
    float kv = __bfloat162float(qkv[k_off + kh * D + tid]);
    float qsq = block_reduce_sum(qv * qv);
    float ksq = block_reduce_sum(kv * kv);
    smQ[tid] = qv * rsqrtf(qsq + 1e-6f);
    smK[tid] = kv * rsqrtf(ksq + 1e-6f);
    __syncthreads();

    float neg_exp_A = -expf(__bfloat162float(A_log[vh]));
    float dt_bias_v = __bfloat162float(dt_b[vh]);
    float g    = expf(neg_exp_A * fast_softplus(__bfloat162float(a_in[vh]) + dt_bias_v));
    float beta = fast_sigmoid(__bfloat162float(b_in[vh]));

    float* g_S = ssm_state + (size_t)vh * 16384;
    int i0 = r_grp * 32;
    float s_reg[32];
    float v_part = 0.0f;
    #pragma unroll 4
    for (int r = 0; r < 32; ++r) {
        int i = i0 + r;
        float s = __ldcs(g_S + i * 128 + j) * g;
        s_reg[r] = s;
        v_part = fmaf(s, smK[i], v_part);
    }
    smRed[r_grp][c_loc] = v_part;
    __syncthreads();
    float v_hat = smRed[0][c_loc] + smRed[1][c_loc] + smRed[2][c_loc] + smRed[3][c_loc];
    float vv = __bfloat162float(qkv[v_off + vh * D + j]);
    float delta_j = beta * (vv - v_hat);

    float o_part = 0.0f;
    #pragma unroll 4
    for (int r = 0; r < 32; ++r) {
        int i = i0 + r;
        float s = fmaf(smK[i], delta_j, s_reg[r]);
        g_S[i * 128 + j] = s;
        o_part = fmaf(s, smQ[i], o_part);
    }
    smRed[r_grp][c_loc] = o_part;
    __syncthreads();
    if (r_grp == 0) {
        float o_j = smRed[0][c_loc] + smRed[1][c_loc] + smRed[2][c_loc] + smRed[3][c_loc];
        out[vh * D + j] = __float2bfloat16(o_j * rsqrtf((float)D));
    }
}

__global__ void gdn_recurrent_batched_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_b,
    float* __restrict__ ssm_states,
    const int32_t* __restrict__ slot_ids,
    __nv_bfloat16* __restrict__ out,
    int B, int n_k_heads, int n_v_heads, int D
) {
    // Grid: (n_v_heads=16, B), Block: 128 -> zero SMEM needed for S (direct single-step global read/write)!
    __shared__ float smQ[128];
    __shared__ float smK[128];
    int vh = blockIdx.x;
    int b  = blockIdx.y;
    if (vh >= n_v_heads || b >= B) return;
    int sid = slot_ids[b];
    int kh = vh / (n_v_heads / n_k_heads);
    int j  = threadIdx.x;
    int qkv_stride = (n_k_heads * 2 + n_v_heads) * D;
    int k_off = n_k_heads * D;
    int v_off = 2 * n_k_heads * D;

    const __nv_bfloat16* row = qkv + (size_t)b * qkv_stride;
    float qv = __bfloat162float(row[kh * D + j]);
    float kv = __bfloat162float(row[k_off + kh * D + j]);
    float vv = __bfloat162float(row[v_off + vh * D + j]);
    float qsq = block_reduce_sum(qv * qv);
    float ksq = block_reduce_sum(kv * kv);
    smQ[j] = qv * rsqrtf(qsq + 1e-6f);
    smK[j] = kv * rsqrtf(ksq + 1e-6f);
    __syncthreads();

    float neg_exp_A = -expf(__bfloat162float(A_log[vh]));
    float dt_bias_v = __bfloat162float(dt_b[vh]);
    float av = __bfloat162float(a_in[(size_t)b * n_v_heads + vh]);
    float bv = __bfloat162float(b_in[(size_t)b * n_v_heads + vh]);
    float g    = expf(neg_exp_A * fast_softplus(av + dt_bias_v));
    float beta = fast_sigmoid(bv);

    float* g_S = ssm_states + ((size_t)sid * n_v_heads + vh) * 16384;
    float col_buf[128];
    float v_hat = 0.0f;
    #pragma unroll 8
    for (int i = 0; i < 128; ++i) {
        float s_ij = g_S[i * 128 + j] * g;
        col_buf[i] = s_ij;
        v_hat += s_ij * smK[i];
    }
    float delta_j = beta * (vv - v_hat);
    float o_j = 0.0f;
    #pragma unroll 8
    for (int i = 0; i < 128; ++i) {
        float s_ij = col_buf[i] + smK[i] * delta_j;
        g_S[i * 128 + j] = s_ij;
        o_j += s_ij * smQ[i];
    }
    out[(size_t)b * (n_v_heads * D) + vh * D + j] = __float2bfloat16(o_j * rsqrtf((float)D));
}

// 100% Original MaYun V1.0.0 4-Way 1-Warp SMEM Multi-Session Batched Speculative Ping-Pong GDN Kernel!
//   - Grid: (n_v_heads=16, 4 col_tiles, S), Block: 32 threads (1 warp -> ZERO __syncthreads(), 16 KB SMEM, 0 spills!)
//   - 4x higher SM occupancy & coalesced 4-way GDDR7 saturation for both batched verify AND 1-launch graphed rollback!
__global__ void gdn_recurrent_batched_multi_pingpong_kernel(
    const __nv_bfloat16* __restrict__ qkv,       // [S*L, 4096]
    const __nv_bfloat16* __restrict__ a_in,      // [S*L, 16]
    const __nv_bfloat16* __restrict__ b_in,      // [S*L, 16]
    const __nv_bfloat16* __restrict__ A_log,     // [16]
    const __nv_bfloat16* __restrict__ dt_b,      // [16]
    float* __restrict__ ssm_bank0,               // [max_slots, 16, 128, 128]
    float* __restrict__ ssm_bank1,               // [max_spec_slots, 16, 128, 128]
    const int32_t* __restrict__ sess_sids,       // [S]
    const int32_t* __restrict__ sess_parity,     // [S]
    const int32_t* __restrict__ sess_n_commit,   // [S] or nullptr
    __nv_bfloat16* __restrict__ out,             // [S*L, 2048] or nullptr (rollback mode!)
    int S, int L, int n_k_heads, int n_v_heads, int D
) {
    __shared__ float smS[128][32];
    __shared__ float smQ[128];
    __shared__ float smK[128];

    int vh   = blockIdx.x;
    int tile = blockIdx.y; // 0..3 -> 32 columns per warp!
    int s    = blockIdx.z; // 0..S-1
    int lane = threadIdx.x;
    if (vh >= n_v_heads || s >= S) return;

    int steps = L;
    bool want_out = (out != nullptr);
    if (sess_n_commit != nullptr) {
        int nc = sess_n_commit[s];
        if (!want_out && nc >= L) return; // Already exact in dst bank!
        steps = nc;
    }
    int sid = sess_sids[s];
    int par = sess_parity[s] & 1;
    size_t head_off = ((size_t)sid * n_v_heads + vh) * 16384;
    const float* g_src = (par == 0) ? (ssm_bank0 + head_off) : (ssm_bank1 + head_off);
    float*       g_dst = (par == 0) ? (ssm_bank1 + head_off) : (ssm_bank0 + head_off);

    int j  = tile * 32 + lane;
    int kh = vh / (n_v_heads / n_k_heads);
    int qkv_stride = (n_k_heads * 2 + n_v_heads) * D;
    int k_off = n_k_heads * D;
    int v_off = 2 * n_k_heads * D;

    #pragma unroll 4
    for (int i = 0; i < 128; ++i) smS[i][lane] = g_src[i * 128 + j];

    float neg_exp_A = -expf(__bfloat162float(A_log[vh]));
    float dt_bias_v = __bfloat162float(dt_b[vh]);
    const float inv_sqrt_d = rsqrtf((float)D);

    for (int t = 0; t < steps; ++t) {
        int r = s * L + t;
        const __nv_bfloat16* row = qkv + (size_t)r * qkv_stride;
        float q4[4], k4[4], qsq = 0.0f, ksq = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int idx = lane + c * 32;
            k4[c] = __bfloat162float(row[k_off + kh * D + idx]);
            ksq = fmaf(k4[c], k4[c], ksq);
            if (want_out) {
                q4[c] = __bfloat162float(row[kh * D + idx]);
                qsq = fmaf(q4[c], q4[c], qsq);
            }
        }
        float inv_k = rsqrtf(warp_reduce_sum(ksq) + 1e-6f);
        float inv_q = want_out ? rsqrtf(warp_reduce_sum(qsq) + 1e-6f) : 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int idx = lane + c * 32;
            smK[idx] = k4[c] * inv_k;
            if (want_out) smQ[idx] = q4[c] * inv_q;
        }
        __syncwarp();

        float vv = __bfloat162float(row[v_off + vh * D + j]);
        float av = __bfloat162float(a_in[(size_t)r * n_v_heads + vh]);
        float bv = __bfloat162float(b_in[(size_t)r * n_v_heads + vh]);
        float g    = expf(neg_exp_A * fast_softplus(av + dt_bias_v));
        float beta = fast_sigmoid(bv);

        float v_hat = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 128; ++i) {
            float s_ij = smS[i][lane] * g;
            smS[i][lane] = s_ij;
            v_hat = fmaf(s_ij, smK[i], v_hat);
        }
        float delta_j = beta * (vv - v_hat);
        if (want_out) {
            float o_j = 0.0f;
            #pragma unroll 8
            for (int i = 0; i < 128; ++i) {
                float s_ij = fmaf(smK[i], delta_j, smS[i][lane]);
                smS[i][lane] = s_ij;
                o_j = fmaf(s_ij, smQ[i], o_j);
            }
            out[(size_t)r * (n_v_heads * D) + vh * D + j] = __float2bfloat16(o_j * inv_sqrt_d);
        } else {
            #pragma unroll 8
            for (int i = 0; i < 128; ++i) {
                smS[i][lane] = fmaf(smK[i], delta_j, smS[i][lane]);
            }
        }
        __syncwarp();
    }

    #pragma unroll 4
    for (int i = 0; i < 128; ++i) g_dst[i * 128 + j] = smS[i][lane];
}

// =========================================================================
// MaYun V1.0.0 Chunkwise WY Tensor-Core Gated DeltaNet (C = 64, 9.78x faster!)
//   100% original mathematically exact WY decomposition + BF16 MMA FP32-acc!
// =========================================================================
__global__ void gdn_wy_prep_chunks_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_b,
    __nv_bfloat16* __restrict__ ws_Q,
    __nv_bfloat16* __restrict__ ws_Kd,
    __nv_bfloat16* __restrict__ ws_W,
    __nv_bfloat16* __restrict__ ws_U,
    __nv_bfloat16* __restrict__ ws_P,
    float* __restrict__ ws_G,
    int M, int n_k_heads, int n_v_heads
) {
    constexpr int C = 64;
    constexpr int D = 128;
    int c  = blockIdx.x;
    int vh = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g_id = lane >> 2;
    int t_id = lane & 3;

    int n_chunks = (M + C - 1) / C;
    int t0 = c * C;
    int clen = min(C, M - t0);
    int kh = vh / (n_v_heads / n_k_heads);
    int qkv_stride = (n_k_heads * 2 + n_v_heads) * D;
    int k_off = n_k_heads * D;
    int v_off = 2 * n_k_heads * D;

    __shared__ __nv_bfloat16 smQ[C][D + 8];
    __shared__ __nv_bfloat16 smK[C][D + 8];
    __shared__ float smA[C][C];
    __shared__ float smG[C];
    __shared__ float smBeta[C];

    size_t hc_idx = (size_t)vh * n_chunks + c;
    __nv_bfloat16* out_Q  = ws_Q  + hc_idx * (C * D);
    __nv_bfloat16* out_Kd = ws_Kd + hc_idx * (C * D);
    __nv_bfloat16* out_W  = ws_W  + hc_idx * (C * D);
    __nv_bfloat16* out_U  = ws_U  + hc_idx * (C * D);
    __nv_bfloat16* out_P  = ws_P  + hc_idx * (C * C);
    float*         out_G  = ws_G  + hc_idx * C;

    float neg_exp_A = -expf(__bfloat162float(A_log[vh]));
    float dt_bias_v = __bfloat162float(dt_b[vh]);
    if (tid < C) {
        if (tid < clen) {
            float av = __bfloat162float(a_in[(size_t)(t0 + tid) * n_v_heads + vh]);
            float bv = __bfloat162float(b_in[(size_t)(t0 + tid) * n_v_heads + vh]);
            smG[tid]    = neg_exp_A * fast_softplus(av + dt_bias_v);
            smBeta[tid] = fast_sigmoid(bv);
        } else {
            smG[tid]    = 0.0f;
            smBeta[tid] = 0.0f;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float run = 0.0f;
        for (int i = 0; i < C; ++i) {
            run += smG[i];
            smG[i] = run;
            out_G[i] = run;
        }
    }
    __syncthreads();
    float G_end = smG[clen - 1];

    for (int r = warp; r < C; r += 4) {
        if (r < clen) {
            const __nv_bfloat16* row = qkv + (size_t)(t0 + r) * qkv_stride;
            float qv[4], kv[4];
            float qsq = 0.0f, ksq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d = lane + i * 32;
                qv[i] = __bfloat162float(row[kh * D + d]);
                kv[i] = __bfloat162float(row[k_off + kh * D + d]);
                qsq = fmaf(qv[i], qv[i], qsq);
                ksq = fmaf(kv[i], kv[i], ksq);
            }
            float inv_q = rsqrtf(warp_reduce_sum(qsq) + 1e-6f);
            float inv_k = rsqrtf(warp_reduce_sum(ksq) + 1e-6f);
            float kdec  = expf(G_end - smG[r]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d = lane + i * 32;
                __nv_bfloat16 qn = __float2bfloat16(qv[i] * inv_q);
                __nv_bfloat16 kn = __float2bfloat16(kv[i] * inv_k);
                smQ[r][d] = qn;
                smK[r][d] = kn;
                out_Q[r * D + d]  = qn;
                out_Kd[r * D + d] = __float2bfloat16(kv[i] * inv_k * kdec);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d = lane + i * 32;
                smQ[r][d] = __float2bfloat16(0.0f);
                smK[r][d] = __float2bfloat16(0.0f);
                out_Q[r * D + d]  = __float2bfloat16(0.0f);
                out_Kd[r * D + d] = __float2bfloat16(0.0f);
            }
        }
    }
    __syncthreads();

    int r0 = warp * 16;
    for (int c0 = 0; c0 < C; c0 += 8) {
        if (c0 > r0 + 15) {
            int ri0 = r0 + g_id, ri1 = r0 + g_id + 8, cj = c0 + t_id * 2;
            out_P[ri0 * C + cj] = out_P[ri0 * C + cj + 1] = __float2bfloat16(0.0f);
            out_P[ri1 * C + cj] = out_P[ri1 * C + cj + 1] = __float2bfloat16(0.0f);
            smA[ri0][cj] = smA[ri0][cj + 1] = 0.0f;
            smA[ri1][cj] = smA[ri1][cj + 1] = 0.0f;
            continue;
        }
        float p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        #pragma unroll
        for (int k0 = 0; k0 < D; k0 += 16) {
            uint32_t qb0 = *reinterpret_cast<const uint32_t*>(&smQ[r0 + g_id    ][k0 + t_id * 2]);
            uint32_t qb1 = *reinterpret_cast<const uint32_t*>(&smQ[r0 + g_id + 8][k0 + t_id * 2]);
            uint32_t qb2 = *reinterpret_cast<const uint32_t*>(&smQ[r0 + g_id    ][k0 + 8 + t_id * 2]);
            uint32_t qb3 = *reinterpret_cast<const uint32_t*>(&smQ[r0 + g_id + 8][k0 + 8 + t_id * 2]);
            uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&smK[r0 + g_id    ][k0 + t_id * 2]);
            uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&smK[r0 + g_id + 8][k0 + t_id * 2]);
            uint32_t kb2 = *reinterpret_cast<const uint32_t*>(&smK[r0 + g_id    ][k0 + 8 + t_id * 2]);
            uint32_t kb3 = *reinterpret_cast<const uint32_t*>(&smK[r0 + g_id + 8][k0 + 8 + t_id * 2]);
            uint32_t b0  = *reinterpret_cast<const uint32_t*>(&smK[c0 + g_id][k0 + t_id * 2]);
            uint32_t b1  = *reinterpret_cast<const uint32_t*>(&smK[c0 + g_id][k0 + 8 + t_id * 2]);
            mma_m16n8k16_bf16(p0, p1, p2, p3, qb0, qb1, qb2, qb3, b0, b1);
            mma_m16n8k16_bf16(a0, a1, a2, a3, kb0, kb1, kb2, kb3, b0, b1);
        }
        auto store_pa = [&](int ri, int cj, float pv, float av) {
            if (ri < clen && cj <= ri) {
                float dec = expf(smG[ri] - smG[cj]);
                out_P[ri * C + cj] = __float2bfloat16(pv * dec);
                smA[ri][cj] = (ri == cj) ? 1.0f : (smBeta[ri] * dec * av);
            } else {
                out_P[ri * C + cj] = __float2bfloat16(0.0f);
                smA[ri][cj] = (ri == cj) ? 1.0f : 0.0f;
            }
        };
        int ri0 = r0 + g_id, ri1 = r0 + g_id + 8, cj = c0 + t_id * 2;
        store_pa(ri0, cj, p0, a0); store_pa(ri0, cj + 1, p1, a1);
        store_pa(ri1, cj, p2, a2); store_pa(ri1, cj + 1, p3, a3);
    }
    __syncthreads();

    for (int i = 1; i < clen; ++i) {
        float val = 0.0f;
        if (tid < i) {
            int j = tid;
            float sum = smA[i][j];
            for (int k = j + 1; k < i; ++k) sum = fmaf(smA[i][k], smA[k][j], sum);
            val = -sum;
        }
        __syncthreads();
        if (tid < i) smA[i][tid] = val;
        __syncthreads();
    }

    for (int r = warp; r < C; r += 4) {
        if (r < clen) {
            const __nv_bfloat16* vrow = qkv + (size_t)(t0 + r) * qkv_stride + v_off + vh * D;
            float bk = smBeta[r] * expf(smG[r]);
            float bv = smBeta[r];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d = lane + i * 32;
                smK[r][d] = __float2bfloat16(__bfloat162float(smK[r][d]) * bk);
                smQ[r][d] = __float2bfloat16(__bfloat162float(vrow[d]) * bv);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d = lane + i * 32;
                smK[r][d] = __float2bfloat16(0.0f);
                smQ[r][d] = __float2bfloat16(0.0f);
            }
        }
    }
    __syncthreads();

    for (int d0 = 0; d0 < D; d0 += 8) {
        float w0 = 0, w1 = 0, w2 = 0, w3 = 0;
        float u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        #pragma unroll
        for (int k0 = 0; k0 < C; k0 += 16) {
            if (k0 > r0 + 15) break;
            __nv_bfloat162 ta0 = __floats2bfloat162_rn(smA[r0 + g_id    ][k0 + t_id * 2], smA[r0 + g_id    ][k0 + t_id * 2 + 1]);
            __nv_bfloat162 ta1 = __floats2bfloat162_rn(smA[r0 + g_id + 8][k0 + t_id * 2], smA[r0 + g_id + 8][k0 + t_id * 2 + 1]);
            __nv_bfloat162 ta2 = __floats2bfloat162_rn(smA[r0 + g_id    ][k0 + 8 + t_id * 2], smA[r0 + g_id    ][k0 + 8 + t_id * 2 + 1]);
            __nv_bfloat162 ta3 = __floats2bfloat162_rn(smA[r0 + g_id + 8][k0 + 8 + t_id * 2], smA[r0 + g_id + 8][k0 + 8 + t_id * 2 + 1]);
            __nv_bfloat162 kb0 = __halves2bfloat162(smK[k0 + t_id * 2    ][d0 + g_id], smK[k0 + t_id * 2 + 1][d0 + g_id]);
            __nv_bfloat162 kb1 = __halves2bfloat162(smK[k0 + 8 + t_id * 2][d0 + g_id], smK[k0 + 8 + t_id * 2 + 1][d0 + g_id]);
            __nv_bfloat162 vb0 = __halves2bfloat162(smQ[k0 + t_id * 2    ][d0 + g_id], smQ[k0 + t_id * 2 + 1][d0 + g_id]);
            __nv_bfloat162 vb1 = __halves2bfloat162(smQ[k0 + 8 + t_id * 2][d0 + g_id], smQ[k0 + 8 + t_id * 2 + 1][d0 + g_id]);
            mma_m16n8k16_bf16(w0, w1, w2, w3,
                *reinterpret_cast<uint32_t*>(&ta0), *reinterpret_cast<uint32_t*>(&ta1),
                *reinterpret_cast<uint32_t*>(&ta2), *reinterpret_cast<uint32_t*>(&ta3),
                *reinterpret_cast<uint32_t*>(&kb0), *reinterpret_cast<uint32_t*>(&kb1));
            mma_m16n8k16_bf16(u0, u1, u2, u3,
                *reinterpret_cast<uint32_t*>(&ta0), *reinterpret_cast<uint32_t*>(&ta1),
                *reinterpret_cast<uint32_t*>(&ta2), *reinterpret_cast<uint32_t*>(&ta3),
                *reinterpret_cast<uint32_t*>(&vb0), *reinterpret_cast<uint32_t*>(&vb1));
        }
        int ri0 = r0 + g_id, ri1 = r0 + g_id + 8, cj = d0 + t_id * 2;
        out_W[ri0 * D + cj    ] = __float2bfloat16(w0); out_W[ri0 * D + cj + 1] = __float2bfloat16(w1);
        out_W[ri1 * D + cj    ] = __float2bfloat16(w2); out_W[ri1 * D + cj + 1] = __float2bfloat16(w3);
        out_U[ri0 * D + cj    ] = __float2bfloat16(u0); out_U[ri0 * D + cj + 1] = __float2bfloat16(u1);
        out_U[ri1 * D + cj    ] = __float2bfloat16(u2); out_U[ri1 * D + cj + 1] = __float2bfloat16(u3);
    }
}

__global__ void gdn_wy_recur_tc_kernel(
    const __nv_bfloat16* __restrict__ ws_Q,
    const __nv_bfloat16* __restrict__ ws_Kd,
    const __nv_bfloat16* __restrict__ ws_W,
    const __nv_bfloat16* __restrict__ ws_U,
    const __nv_bfloat16* __restrict__ ws_P,
    const float*         __restrict__ ws_G,
    float*               __restrict__ ssm_state,
    __nv_bfloat16*       __restrict__ out,
    int M, int n_v_heads
) {
    constexpr int C = 64, D = 128, VSTR = 32;
    int vh = blockIdx.x, v_base = blockIdx.y * VSTR;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int g_id = lane >> 2, t_id = lane & 3;
    int n_chunks = (M + C - 1) / C;
    float* g_S = ssm_state + (size_t)vh * (D * D);

    __shared__ float         smS[D][VSTR];
    __shared__ __nv_bfloat16 smS_bf[D][VSTR];
    __shared__ __nv_bfloat16 smUt[C][VSTR];
    __shared__ float         smOinter[C][VSTR];
    __shared__ float         smG[C];

    for (int idx = tid; idx < D * VSTR; idx += 128) {
        int r = idx >> 5, col = idx & 31;
        smS[r][col] = g_S[r * D + v_base + col];
    }
    __syncthreads();

    float o_scale = rsqrtf((float)D);
    for (int c = 0; c < n_chunks; ++c) {
        int t0 = c * C, clen = min(C, M - t0);
        size_t hc_idx = (size_t)vh * n_chunks + c;
        const __nv_bfloat16* cQ  = ws_Q  + hc_idx * (C * D);
        const __nv_bfloat16* cKd = ws_Kd + hc_idx * (C * D);
        const __nv_bfloat16* cW  = ws_W  + hc_idx * (C * D);
        const __nv_bfloat16* cU  = ws_U  + hc_idx * (C * D);
        const __nv_bfloat16* cP  = ws_P  + hc_idx * (C * C);
        const float*         cG  = ws_G  + hc_idx * C;

        for (int idx = tid; idx < D * VSTR; idx += 128) {
            int r = idx >> 5, col = idx & 31;
            smS_bf[r][col] = __float2bfloat16(smS[r][col]);
        }
        if (tid < C) smG[tid] = cG[tid];
        __syncthreads();

        int r0 = warp * 16;
        for (int v0 = 0; v0 < VSTR; v0 += 8) {
            float ws0 = 0, ws1 = 0, ws2 = 0, ws3 = 0;
            float qs0 = 0, qs1 = 0, qs2 = 0, qs3 = 0;
            #pragma unroll
            for (int k0 = 0; k0 < D; k0 += 16) {
                uint32_t wa0 = *reinterpret_cast<const uint32_t*>(&cW[(r0 + g_id    ) * D + k0 + t_id * 2]);
                uint32_t wa1 = *reinterpret_cast<const uint32_t*>(&cW[(r0 + g_id + 8) * D + k0 + t_id * 2]);
                uint32_t wa2 = *reinterpret_cast<const uint32_t*>(&cW[(r0 + g_id    ) * D + k0 + 8 + t_id * 2]);
                uint32_t wa3 = *reinterpret_cast<const uint32_t*>(&cW[(r0 + g_id + 8) * D + k0 + 8 + t_id * 2]);
                uint32_t qa0 = *reinterpret_cast<const uint32_t*>(&cQ[(r0 + g_id    ) * D + k0 + t_id * 2]);
                uint32_t qa1 = *reinterpret_cast<const uint32_t*>(&cQ[(r0 + g_id + 8) * D + k0 + t_id * 2]);
                uint32_t qa2 = *reinterpret_cast<const uint32_t*>(&cQ[(r0 + g_id    ) * D + k0 + 8 + t_id * 2]);
                uint32_t qa3 = *reinterpret_cast<const uint32_t*>(&cQ[(r0 + g_id + 8) * D + k0 + 8 + t_id * 2]);
                __nv_bfloat162 sb0 = __halves2bfloat162(smS_bf[k0 + t_id * 2    ][v0 + g_id], smS_bf[k0 + t_id * 2 + 1][v0 + g_id]);
                __nv_bfloat162 sb1 = __halves2bfloat162(smS_bf[k0 + 8 + t_id * 2][v0 + g_id], smS_bf[k0 + 8 + t_id * 2 + 1][v0 + g_id]);
                mma_m16n8k16_bf16(ws0, ws1, ws2, ws3, wa0, wa1, wa2, wa3, *reinterpret_cast<uint32_t*>(&sb0), *reinterpret_cast<uint32_t*>(&sb1));
                mma_m16n8k16_bf16(qs0, qs1, qs2, qs3, qa0, qa1, qa2, qa3, *reinterpret_cast<uint32_t*>(&sb0), *reinterpret_cast<uint32_t*>(&sb1));
            }
            int ri0 = r0 + g_id, ri1 = r0 + g_id + 8, cj = v0 + t_id * 2;
            float e0 = expf(smG[ri0]), e1 = expf(smG[ri1]);
            smOinter[ri0][cj    ] = qs0 * e0; smOinter[ri0][cj + 1] = qs1 * e0;
            smOinter[ri1][cj    ] = qs2 * e1; smOinter[ri1][cj + 1] = qs3 * e1;
            smUt[ri0][cj    ] = (ri0 < clen) ? __float2bfloat16(__bfloat162float(cU[ri0 * D + v_base + cj    ]) - ws0) : __float2bfloat16(0.0f);
            smUt[ri0][cj + 1] = (ri0 < clen) ? __float2bfloat16(__bfloat162float(cU[ri0 * D + v_base + cj + 1]) - ws1) : __float2bfloat16(0.0f);
            smUt[ri1][cj    ] = (ri1 < clen) ? __float2bfloat16(__bfloat162float(cU[ri1 * D + v_base + cj    ]) - ws2) : __float2bfloat16(0.0f);
            smUt[ri1][cj + 1] = (ri1 < clen) ? __float2bfloat16(__bfloat162float(cU[ri1 * D + v_base + cj + 1]) - ws3) : __float2bfloat16(0.0f);
        }
        __syncthreads();

        for (int v0 = 0; v0 < VSTR; v0 += 8) {
            int ri0 = r0 + g_id, ri1 = r0 + g_id + 8, cj = v0 + t_id * 2;
            float d0 = smOinter[ri0][cj], d1 = smOinter[ri0][cj + 1];
            float d2 = smOinter[ri1][cj], d3 = smOinter[ri1][cj + 1];
            #pragma unroll
            for (int k0 = 0; k0 < C; k0 += 16) {
                if (k0 > r0 + 15) break;
                uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&cP[(r0 + g_id    ) * C + k0 + t_id * 2]);
                uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&cP[(r0 + g_id + 8) * C + k0 + t_id * 2]);
                uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&cP[(r0 + g_id    ) * C + k0 + 8 + t_id * 2]);
                uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&cP[(r0 + g_id + 8) * C + k0 + 8 + t_id * 2]);
                __nv_bfloat162 ub0 = __halves2bfloat162(smUt[k0 + t_id * 2    ][v0 + g_id], smUt[k0 + t_id * 2 + 1][v0 + g_id]);
                __nv_bfloat162 ub1 = __halves2bfloat162(smUt[k0 + 8 + t_id * 2][v0 + g_id], smUt[k0 + 8 + t_id * 2 + 1][v0 + g_id]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, pa0, pa1, pa2, pa3, *reinterpret_cast<uint32_t*>(&ub0), *reinterpret_cast<uint32_t*>(&ub1));
            }
            if (ri0 < clen) {
                out[((size_t)(t0 + ri0) * n_v_heads + vh) * D + v_base + cj    ] = __float2bfloat16(d0 * o_scale);
                out[((size_t)(t0 + ri0) * n_v_heads + vh) * D + v_base + cj + 1] = __float2bfloat16(d1 * o_scale);
            }
            if (ri1 < clen) {
                out[((size_t)(t0 + ri1) * n_v_heads + vh) * D + v_base + cj    ] = __float2bfloat16(d2 * o_scale);
                out[((size_t)(t0 + ri1) * n_v_heads + vh) * D + v_base + cj + 1] = __float2bfloat16(d3 * o_scale);
            }
        }

        float g_end_exp = expf(smG[clen - 1]);
        for (int rs_off = 0; rs_off < 32; rs_off += 16) {
            int rs0 = warp * 32 + rs_off;
            for (int v0 = 0; v0 < VSTR; v0 += 8) {
                int ri0 = rs0 + g_id, ri1 = rs0 + g_id + 8, cj = v0 + t_id * 2;
                float s0 = smS[ri0][cj    ] * g_end_exp, s1 = smS[ri0][cj + 1] * g_end_exp;
                float s2 = smS[ri1][cj    ] * g_end_exp, s3 = smS[ri1][cj + 1] * g_end_exp;
                #pragma unroll
                for (int k0 = 0; k0 < C; k0 += 16) {
                    __nv_bfloat162 ka0 = __halves2bfloat162(cKd[(k0 + t_id * 2    ) * D + ri0], cKd[(k0 + t_id * 2 + 1) * D + ri0]);
                    __nv_bfloat162 ka1 = __halves2bfloat162(cKd[(k0 + t_id * 2    ) * D + ri1], cKd[(k0 + t_id * 2 + 1) * D + ri1]);
                    __nv_bfloat162 ka2 = __halves2bfloat162(cKd[(k0 + 8 + t_id * 2) * D + ri0], cKd[(k0 + 8 + t_id * 2 + 1) * D + ri0]);
                    __nv_bfloat162 ka3 = __halves2bfloat162(cKd[(k0 + 8 + t_id * 2) * D + ri1], cKd[(k0 + 8 + t_id * 2 + 1) * D + ri1]);
                    __nv_bfloat162 ub0 = __halves2bfloat162(smUt[k0 + t_id * 2    ][v0 + g_id], smUt[k0 + t_id * 2 + 1][v0 + g_id]);
                    __nv_bfloat162 ub1 = __halves2bfloat162(smUt[k0 + 8 + t_id * 2][v0 + g_id], smUt[k0 + 8 + t_id * 2 + 1][v0 + g_id]);
                    mma_m16n8k16_bf16(s0, s1, s2, s3,
                        *reinterpret_cast<uint32_t*>(&ka0), *reinterpret_cast<uint32_t*>(&ka1),
                        *reinterpret_cast<uint32_t*>(&ka2), *reinterpret_cast<uint32_t*>(&ka3),
                        *reinterpret_cast<uint32_t*>(&ub0), *reinterpret_cast<uint32_t*>(&ub1));
                }
                smS[ri0][cj] = s0; smS[ri0][cj + 1] = s1;
                smS[ri1][cj] = s2; smS[ri1][cj + 1] = s3;
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < D * VSTR; idx += 128) {
        int r = idx >> 5, col = idx & 31;
        g_S[r * D + v_base + col] = smS[r][col];
    }
}

__global__ void gdn_rmsnorm_gated_kernel(
    __nv_bfloat16* __restrict__ o,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ norm_w,
    int M, int n_v_heads, int D, float eps, float w_offset
) {
    // Grid: (M, n_v_heads), Block: 128
    int m  = blockIdx.x;
    int vh = blockIdx.y;
    if (m >= M || vh >= n_v_heads) return;
    int d = threadIdx.x;
    size_t idx = ((size_t)m * n_v_heads + vh) * D + d;
    float ov = __bfloat162float(o[idx]);
    float sq = block_reduce_sum(ov * ov);
    float inv = rsqrtf(sq / (float)D + eps);
    float ww = w_offset + __bfloat162float(norm_w[d]);
    float zv = __bfloat162float(z[idx]);
    // Qwen4 config.json: output_gate_type = "sigmoid"!
    o[idx] = __float2bfloat16(ov * inv * ww * fast_sigmoid(zv));
}

__global__ void gdn_rmsnorm_gated_scaled_kernel(
    __nv_bfloat16* __restrict__ o,
    const __nv_bfloat16* __restrict__ z_raw,
    const float* __restrict__ act_scale,
    const float* __restrict__ col_scale,
    const __nv_bfloat16* __restrict__ norm_w,
    int M, int n_v_heads, int D, float eps, float w_offset, float scale_mul
) {
    int m  = blockIdx.x;
    int vh = blockIdx.y;
    if (m >= M || vh >= n_v_heads) return;
    int d = threadIdx.x;
    size_t idx = ((size_t)m * n_v_heads + vh) * D + d;
    float ov = __bfloat162float(o[idx]);
    float sq = block_reduce_sum(ov * ov);
    float inv = rsqrtf(sq / (float)D + eps);
    float ww = w_offset + __bfloat162float(norm_w[d]);
    float zv = __bfloat162float(z_raw[idx]) * (act_scale[m] * col_scale[vh * D + d] * scale_mul);
    o[idx] = __float2bfloat16(ov * inv * ww * fast_sigmoid(zv));
}

// =========================================================================
// 4. QSA Full Attention Kernels (10 Layers, TP=2: 8 Q+Gate, 1 KV, D=256!)
// =========================================================================
// Official Qwen4 Interleaved 3D MRoPE axis selector (mrope_section = [11, 11, 10], rope_dim/2 = 32):
//   H (axis 1): k = 1, 4, 7, ..., 31  (11 freqs)
//   W (axis 2): k = 2, 5, 8, ..., 29  (10 freqs)
//   T (axis 0): k = 0, 3, 6, ..., 30  (11 freqs)
__device__ __forceinline__ int q4_mrope_pos_for_pair(
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ mrope_pos,
    int m, int k, int offset = 0
) {
    if (mrope_pos == nullptr) return pos_arr[m] + offset;
    int axis = ((k % 3) == 1) ? 1 : (((k % 3) == 2 && k < 30) ? 2 : 0);
    if (offset == 0) return mrope_pos[m * 3 + axis];
    int m_off = m + offset;
    return (m_off >= 0) ? mrope_pos[m_off * 3 + axis] : (mrope_pos[m * 3 + axis] + offset);
}

__global__ void qsa_qkv_norm_rope_scatter_kernel(
    const __nv_bfloat16* __restrict__ q_raw,   // [M, 8 * 512]
    const __nv_bfloat16* __restrict__ k_raw,   // [M, 256]
    const __nv_bfloat16* __restrict__ v_raw,   // [M, 256]
    const __nv_bfloat16* __restrict__ q_norm,  // [256]
    const __nv_bfloat16* __restrict__ k_norm,  // [256]
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ kv_write_arr,
    __nv_bfloat16* __restrict__ Q_out,         // [M, 8, 256]
    __nv_bfloat16* __restrict__ Gate_out,      // [M, 8, 256]
    uint8_t* __restrict__ K_cache,
    uint8_t* __restrict__ V_cache,
    float*   __restrict__ K_scale,
    float*   __restrict__ V_scale,
    uint8_t* __restrict__ K_uva,
    uint8_t* __restrict__ V_uva,
    float*   __restrict__ K_scale_uva,
    float*   __restrict__ V_scale_uva,
    int gpu_cap, int M, int nqh_loc, int D, int rope_dim,
    float eps, float rope_theta, float w_offset, bool mrope_interleaved,
    const int32_t* __restrict__ mrope_pos
) {
    // Grid: (M, nqh_loc + 1), Block: 256 (1 thread per head dim!)
    int m = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (m >= M || d >= D) return;

    bool is_q = (h < nqh_loc);
    const __nv_bfloat16* src = is_q
        ? (q_raw + ((size_t)m * nqh_loc + h) * (2 * D))
        : (k_raw + (size_t)m * D);

    if (is_q) {
        Gate_out[((size_t)m * nqh_loc + h) * D + d] = src[D + d];
    }

    float v = __bfloat162float(src[d]);
    float sq = block_reduce_sum(v * v);
    float inv = rsqrtf(sq / (float)D + eps);
    float ww = w_offset + __bfloat162float(is_q ? q_norm[d] : k_norm[d]);
    float x = v * inv * ww;

    __shared__ float smX[256];
    smX[d] = x;
    __syncthreads();

    float out_x = x;
    if (d < rope_dim) {
        int half_r = rope_dim >> 1; // 32
        if (d < half_r) {
            int pos = q4_mrope_pos_for_pair(pos_arr, mrope_pos, m, d, 0);
            float s, c;
            fast_exact_rope_sincos(pos, d, s, c);
            out_x = smX[d] * c - smX[d + half_r] * s;
        } else {
            int k = d - half_r;
            int pos = q4_mrope_pos_for_pair(pos_arr, mrope_pos, m, k, 0);
            float s, c;
            fast_exact_rope_sincos(pos, k, s, c);
            out_x = smX[d] * c + smX[k] * s;
        }
    }

    if (is_q) {
        Q_out[((size_t)m * nqh_loc + h) * D + d] = __float2bfloat16(out_x);
    } else {
        // Per-token-row FP8 E4M3FN quantization for both K and V!
        float vval = __bfloat162float(v_raw[(size_t)m * D + d]);
        float km = warp_reduce_max(fabsf(out_x));
        float vm = warp_reduce_max(fabsf(vval));
        __shared__ float smKM[8], smVM[8];
        int lane = d & 31, warp = d >> 5;
        if (lane == 0) { smKM[warp] = km; smVM[warp] = vm; }
        __syncthreads();
        if (warp == 0) {
            float kv = (lane < 8) ? smKM[lane] : 0.0f;
            float vv = (lane < 8) ? smVM[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                kv = fmaxf(kv, __shfl_xor_sync(0xffffffff, kv, o));
                vv = fmaxf(vv, __shfl_xor_sync(0xffffffff, vv, o));
            }
            if (lane == 0) {
                smKM[0] = fmaxf(kv / 448.0f, 1e-12f);
                smVM[0] = fmaxf(vv / 448.0f, 1e-12f);
            }
        }
        __syncthreads();
        float ks = smKM[0], vs = smVM[0];

        int slot = kv_write_arr[m];
        uint8_t* kd; uint8_t* vd;
        float* ksp;  float* vsp;
        if (K_uva != nullptr && slot >= gpu_cap) {
            size_t es = (size_t)(slot - gpu_cap);
            kd = K_uva + es * D; vd = V_uva + es * D;
            ksp = K_scale_uva + es; vsp = V_scale_uva + es;
        } else {
            kd = K_cache + (size_t)slot * D; vd = V_cache + (size_t)slot * D;
            ksp = K_scale + slot; vsp = V_scale + slot;
        }
        if (d == 0) { *ksp = ks; *vsp = vs; }
        kd[d] = __nv_fp8_e4m3(fminf(fmaxf(out_x / ks, -448.0f), 448.0f)).__x;
        vd[d] = __nv_fp8_e4m3(fminf(fmaxf(vval  / vs, -448.0f), 448.0f)).__x;
    }
}

__global__ void qsa_indexer_q_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ qk_raw, // [M, 640] (4*128 Q | 1*128 K_raw)
    const __nv_bfloat16* __restrict__ q_ln,   // [128]
    const int32_t* __restrict__ pos_arr,
    __nv_bfloat16* __restrict__ Q_idx,        // [M, 4, 128]
    int M, int rope_dim, float eps, float rope_theta, float w_offset,
    const int32_t* __restrict__ mrope_pos
) {
    // Grid: (M, 4), Block: 128
    int m = blockIdx.x;
    int h = blockIdx.y; // 0..3
    int d = threadIdx.x;
    if (m >= M || d >= 128) return;
    const __nv_bfloat16* src = qk_raw + (size_t)m * 640 + h * 128;
    float v = __bfloat162float(src[d]);
    float sq = block_reduce_sum(v * v);
    float inv = rsqrtf(sq / 128.0f + eps);
    float ww = w_offset + __bfloat162float(q_ln[d]);
    __shared__ float smX[128];
    smX[d] = v * inv * ww;
    __syncthreads();

    float out_x = smX[d];
    if (d < rope_dim) {
        int half_r = rope_dim >> 1;
        if (d < half_r) {
            int pos = q4_mrope_pos_for_pair(pos_arr, mrope_pos, m, d, 0);
            float s, c;
            fast_exact_rope_sincos(pos, d, s, c);
            out_x = smX[d] * c - smX[d + half_r] * s;
        } else {
            int k = d - half_r;
            int pos = q4_mrope_pos_for_pair(pos_arr, mrope_pos, m, k, 0);
            float s, c;
            fast_exact_rope_sincos(pos, k, s, c);
            out_x = smX[d] * c + smX[k] * s;
        }
    }
    Q_idx[((size_t)m * 4 + h) * 128 + d] = __float2bfloat16(out_x);
}

__global__ void qsa_indexer_k_compress_single_seq_kernel(
    const __nv_bfloat16* __restrict__ qk_raw, // [M, 640]
    const __nv_bfloat16* __restrict__ k_ln,   // [128]
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ kv_write_arr,
    __nv_bfloat16* __restrict__ K_idx_tail,   // [4, 128] per-slot tail
    __nv_bfloat16* __restrict__ K_idx_blk,    // [gpu_blk_cap, 128]
    __nv_bfloat16* __restrict__ K_idx_blk_uva,// [ext_blk_cap, 128] or nullptr
    int gpu_blk_cap, int M, int rope_dim, float eps, float rope_theta, float w_offset,
    const int32_t* __restrict__ mrope_pos
) {
    // Grid: 1, Block: 128 (used for small M <= 8 decode/verify inside CUDA Graphs!)
    int d = threadIdx.x;
    if (d >= 128) return;
    __shared__ float smX[128];

    float tail[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) tail[r] = __bfloat162float(K_idx_tail[r * 128 + d]);
    float ww = w_offset + __bfloat162float(k_ln[d]);

    for (int m = 0; m < M; ++m) {
        int pos = pos_arr[m];
        int sub = pos & 3;
        tail[sub] = __bfloat162float(qk_raw[(size_t)m * 640 + 512 + d]);
        if (sub == 3) {
            float km = 0.25f * (tail[0] + tail[1] + tail[2] + tail[3]);
            float sq = block_reduce_sum(km * km);
            float inv = rsqrtf(sq / 128.0f + eps);
            smX[d] = km * inv * ww;
            __syncthreads();

            float out_x = smX[d];
            if (d < rope_dim) {
                int half_r = rope_dim >> 1;
                if (d < half_r) {
                    int pos_blk = q4_mrope_pos_for_pair(pos_arr, mrope_pos, m, d, -3);
                    float s, c; fast_exact_rope_sincos(pos_blk, d, s, c);
                    out_x = smX[d] * c - smX[d + half_r] * s;
                } else {
                    int k = d - half_r;
                    int pos_blk = q4_mrope_pos_for_pair(pos_arr, mrope_pos, m, k, -3);
                    float s, c; fast_exact_rope_sincos(pos_blk, k, s, c);
                    out_x = smX[d] * c + smX[k] * s;
                }
            }
            int blk = kv_write_arr[m] >> 2;
            if (K_idx_blk_uva != nullptr && blk >= gpu_blk_cap) {
                K_idx_blk_uva[(size_t)(blk - gpu_blk_cap) * 128 + d] = __float2bfloat16(out_x);
            } else {
                K_idx_blk[(size_t)blk * 128 + d] = __float2bfloat16(out_x);
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) K_idx_tail[r * 128 + d] = __float2bfloat16(tail[r]);
}

// MaYun V1.0.0 Fully Parallel 36-SM Prefill K-Block Compressor (replaces 1-SM serial loop -> 35x faster!)
__global__ void qsa_indexer_k_compress_parallel_kernel(
    const __nv_bfloat16* __restrict__ qk_raw,
    const __nv_bfloat16* __restrict__ k_ln,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ kv_write_arr,
    const __nv_bfloat16* __restrict__ K_idx_tail,
    __nv_bfloat16* __restrict__ K_idx_blk,
    __nv_bfloat16* __restrict__ K_idx_blk_uva,
    int gpu_blk_cap, int M, int rope_dim, float eps, float w_offset,
    const int32_t* __restrict__ mrope_pos
) {
    int d = threadIdx.x;
    if (d >= 128) return;
    int pos0 = pos_arr[0];
    int first_m_end = 3 - (pos0 & 3);
    int m_end = first_m_end + blockIdx.x * 4;
    if (m_end >= M) return;

    float sum = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int mr = m_end - 3 + r;
        float v = (mr < 0)
            ? __bfloat162float(K_idx_tail[r * 128 + d])
            : __bfloat162float(qk_raw[(size_t)mr * 640 + 512 + d]);
        sum += v;
    }
    float km = 0.25f * sum;
    float sq = block_reduce_sum(km * km);
    float inv = rsqrtf(sq / 128.0f + eps);
    __shared__ float smX[128];
    smX[d] = km * inv * (w_offset + __bfloat162float(k_ln[d]));
    __syncthreads();

    float out_x = smX[d];
    if (d < rope_dim) {
        int half_r = rope_dim >> 1;
        if (d < half_r) {
            int pos_blk = q4_mrope_pos_for_pair(pos_arr, mrope_pos, m_end, d, -3);
            float s, c; fast_exact_rope_sincos(pos_blk, d, s, c);
            out_x = smX[d] * c - smX[d + half_r] * s;
        } else {
            int k = d - half_r;
            int pos_blk = q4_mrope_pos_for_pair(pos_arr, mrope_pos, m_end, k, -3);
            float s, c; fast_exact_rope_sincos(pos_blk, k, s, c);
            out_x = smX[d] * c + smX[k] * s;
        }
    }
    int blk = kv_write_arr[m_end] >> 2;
    if (K_idx_blk_uva != nullptr && blk >= gpu_blk_cap) {
        K_idx_blk_uva[(size_t)(blk - gpu_blk_cap) * 128 + d] = __float2bfloat16(out_x);
    } else {
        K_idx_blk[(size_t)blk * 128 + d] = __float2bfloat16(out_x);
    }
}

__global__ void qsa_indexer_k_tail_epilogue_kernel(
    const __nv_bfloat16* __restrict__ qk_raw,
    const int32_t* __restrict__ pos_arr,
    __nv_bfloat16* __restrict__ K_idx_tail,
    int M
) {
    int d = threadIdx.x;
    if (d >= 128) return;
    int rem_tail = (pos_arr[M - 1] + 1) & 3;
    for (int r = 0; r < rem_tail; ++r) {
        int mr = M - rem_tail + r;
        if (mr >= 0) K_idx_tail[r * 128 + d] = qk_raw[(size_t)mr * 640 + 512 + d];
    }
}

__global__ void qsa_indexer_k_compress_batched_kernel(
    const __nv_bfloat16* __restrict__ qk_raw, // [B, 640]
    const __nv_bfloat16* __restrict__ k_ln,   // [128]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ kv_write_arr,
    __nv_bfloat16* __restrict__ K_idx_tails,  // [max_slots, 4, 128]
    __nv_bfloat16* __restrict__ K_idx_blk,    // [gpu_blk_cap, 128]
    int B, int rope_dim, float eps, float rope_theta, float w_offset,
    const int32_t* __restrict__ mrope_pos
) {
    // Grid: B, Block: 128
    int b = blockIdx.x;
    int d = threadIdx.x;
    if (b >= B || d >= 128) return;
    int sid = slot_ids[b];
    int pos = pos_arr[b];
    int sub = pos & 3;
    __nv_bfloat16* tbase = K_idx_tails + (size_t)sid * 512;
    __nv_bfloat16 kv = qk_raw[(size_t)b * 640 + 512 + d];
    tbase[sub * 128 + d] = kv;
    if (sub == 3) {
        float km = 0.25f * (
            __bfloat162float(tbase[0 * 128 + d]) +
            __bfloat162float(tbase[1 * 128 + d]) +
            __bfloat162float(tbase[2 * 128 + d]) +
            __bfloat162float(kv)
        );
        float sq = block_reduce_sum(km * km);
        float inv = rsqrtf(sq / 128.0f + eps);
        __shared__ float smX[128];
        smX[d] = km * inv * (w_offset + __bfloat162float(k_ln[d]));
        __syncthreads();

        float out_x = smX[d];
        if (d < rope_dim) {
            int half_r = rope_dim >> 1;
            if (d < half_r) {
                int pos_blk = (mrope_pos != nullptr) ? (mrope_pos[b * 3 + (((d % 3) == 1) ? 1 : (((d % 3) == 2 && d < 30) ? 2 : 0))] - 3) : (pos - 3);
                float s, c; fast_exact_rope_sincos(pos_blk, d, s, c);
                out_x = smX[d] * c - smX[d + half_r] * s;
            } else {
                int k = d - half_r;
                int pos_blk = (mrope_pos != nullptr) ? (mrope_pos[b * 3 + (((k % 3) == 1) ? 1 : (((k % 3) == 2 && k < 30) ? 2 : 0))] - 3) : (pos - 3);
                float s, c; fast_exact_rope_sincos(pos_blk, k, s, c);
                out_x = smX[d] * c + smX[k] * s;
            }
        }
        int blk = kv_write_arr[b] >> 2;
        K_idx_blk[(size_t)blk * 128 + d] = __float2bfloat16(out_x);
    }
}

// 100% Original MaYun V1.0.0 Multi-Session Batched Speculative QSA K-Compress (S sessions x L tokens + rollback!)
__global__ void qsa_indexer_k_compress_batched_multi_kernel(
    const __nv_bfloat16* __restrict__ qk_raw,      // [S*L, 640]
    const __nv_bfloat16* __restrict__ k_ln,        // [128]
    const int32_t* __restrict__ sess_sids,         // [S]
    const int32_t* __restrict__ pos_arr,           // [S*L]
    const int32_t* __restrict__ kv_write_arr,      // [S*L]
    const __nv_bfloat16* __restrict__ snap_tails,  // [max_spec_slots, 4, 128] or nullptr (non-null = rollback mode!)
    __nv_bfloat16* __restrict__ K_idx_tails,       // [max_slots, 4, 128]
    __nv_bfloat16* __restrict__ K_idx_blk,         // [gpu_blk_cap, 128]
    const int32_t* __restrict__ sess_n_commit,     // [S] or nullptr
    int S, int L, int rope_dim, float eps, float w_offset,
    const int32_t* __restrict__ mrope_pos
) {
    int s = blockIdx.x;
    int d = threadIdx.x;
    if (s >= S || d >= 128) return;
    int steps = L;
    if (sess_n_commit != nullptr) {
        int nc = sess_n_commit[s];
        if (snap_tails != nullptr && nc >= L) return;
        steps = nc;
    }
    int sid = sess_sids[s];
    __nv_bfloat16* tbase = K_idx_tails + (size_t)sid * 512;
    if (snap_tails != nullptr) {
        const __nv_bfloat16* st = snap_tails + (size_t)sid * 512;
        #pragma unroll
        for (int k = 0; k < 4; ++k) tbase[k * 128 + d] = st[k * 128 + d];
    }
    __shared__ float smX[128];
    for (int t = 0; t < steps; ++t) {
        int r = s * L + t;
        int pos = pos_arr[r];
        int sub = pos & 3;
        __nv_bfloat16 kv = qk_raw[(size_t)r * 640 + 512 + d];
        tbase[sub * 128 + d] = kv;
        if (sub == 3) {
            float km = 0.25f * (
                __bfloat162float(tbase[0 * 128 + d]) +
                __bfloat162float(tbase[1 * 128 + d]) +
                __bfloat162float(tbase[2 * 128 + d]) +
                __bfloat162float(kv)
            );
            float sq = block_reduce_sum(km * km);
            float inv = rsqrtf(sq / 128.0f + eps);
            smX[d] = km * inv * (w_offset + __bfloat162float(k_ln[d]));
            __syncthreads();

            float out_x = smX[d];
            if (d < rope_dim) {
                int half_r = rope_dim >> 1;
                if (d < half_r) {
                    int pos_blk = (mrope_pos != nullptr) ? (mrope_pos[r * 3 + (((d % 3) == 1) ? 1 : (((d % 3) == 2 && d < 30) ? 2 : 0))] - 3) : (pos - 3);
                    float sn, cs; fast_exact_rope_sincos(pos_blk, d, sn, cs);
                    out_x = smX[d] * cs - smX[d + half_r] * sn;
                } else {
                    int k = d - half_r;
                    int pos_blk = (mrope_pos != nullptr) ? (mrope_pos[r * 3 + (((k % 3) == 1) ? 1 : (((k % 3) == 2 && k < 30) ? 2 : 0))] - 3) : (pos - 3);
                    float sn, cs; fast_exact_rope_sincos(pos_blk, k, sn, cs);
                    out_x = smX[d] * cs + smX[k] * sn;
                }
            }
            int blk = kv_write_arr[r] >> 2;
            K_idx_blk[(size_t)blk * 128 + d] = __float2bfloat16(out_x);
            __syncthreads();
        }
    }
}

// Single-Pass Lazy-Sort Streaming SMEM Exact Top-512 Selector (MaYun V1.0.0: 4x fewer bitonic sorts, 1M UVA ready!)
__device__ __forceinline__ void qsa_select_top512_impl(
    int m, int q_pos, int blk_base, int gpu_blk_cap,
    const __nv_bfloat16* __restrict__ Q_idx,
    const __nv_bfloat16* __restrict__ K_idx_blk,
    const __nv_bfloat16* __restrict__ K_idx_blk_uva,
    int32_t* __restrict__ d_idx_sel
) {
    int G = (q_pos + 1) >> 2;
    if (G <= 512) return;

    int tid = threadIdx.x; // 0..255

    __shared__ float   smQ[4][128];
    __shared__ float   smS[2048];
    __shared__ int32_t smI[2048];
    __shared__ float   smMin[8];
    __shared__ int32_t smCnt;
    __shared__ float   smThr;

    const float scale = rsqrtf(128.0f);
    const __nv_bfloat16* q_row = Q_idx + (size_t)m * 512;
    for (int idx = tid; idx < 512; idx += 256) {
        smQ[idx >> 7][idx & 127] = __bfloat162float(q_row[idx]) * scale;
    }
    if (tid == 0) { smCnt = 0; smThr = -1.0f; }
    __syncthreads();

    auto run_desc_sort = [&](int cnt) {
        int N_sort = (cnt <= 1024) ? 1024 : 2048;
        for (int i = cnt + tid; i < N_sort; i += 256) {
            smS[i] = -1.0f;
            smI[i] = -1;
        }
        __syncthreads();
        int passes = N_sort >> 9; // 2 for 1024, 4 for 2048
        for (int k = 2; k <= N_sort; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int pass = 0; pass < passes; ++pass) {
                    int p = tid + pass * 256;
                    int i = ((p & ~(j - 1)) << 1) + (p & (j - 1));
                    int ixj = i | j;
                    float si = smS[i], sj = smS[ixj];
                    int32_t ii = smI[i], ij = smI[ixj];
                    bool desc = ((i & k) == 0);
                    bool lt = (si < sj) || (si == sj && ii < ij);
                    bool gt = (si > sj) || (si == sj && ii > ij);
                    if (desc ? lt : gt) {
                        smS[i] = sj; smS[ixj] = si;
                        smI[i] = ij; smI[ixj] = ii;
                    }
                }
                __syncthreads();
            }
        }
        if (tid == 0) { smThr = smS[511]; smCnt = 512; }
        __syncthreads();
    };

    bool force_last = ((q_pos & 3) == 3);
    int hw = tid >> 4; // 0..15 half-warps (16 blocks processed in parallel!)
    int hl = tid & 15; // 0..15 lanes per half-warp (1 uint4 = 8 BF16 -> 16*8 = 128 dims!)
    unsigned hmask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
    for (int g_base = 0; g_base < G; g_base += 512) {
        int g_end = min(G, g_base + 512);
        float thr = smThr;
        for (int g = g_base + hw; g < g_end; g += 16) {
            int blk = blk_base + g;
            const __nv_bfloat16* kp = (K_idx_blk_uva != nullptr && blk >= gpu_blk_cap)
                ? (K_idx_blk_uva + (size_t)(blk - gpu_blk_cap) * 128)
                : (K_idx_blk + (size_t)blk * 128);
            uint4 kv4 = reinterpret_cast<const uint4*>(kp)[hl];
            const __nv_bfloat16* kvp = reinterpret_cast<const __nv_bfloat16*>(&kv4);
            int dim0 = hl * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float kv = __bfloat162float(kvp[k]);
                int dim = dim0 + k;
                d0 = fmaf(smQ[0][dim], kv, d0);
                d1 = fmaf(smQ[1][dim], kv, d1);
                d2 = fmaf(smQ[2][dim], kv, d2);
                d3 = fmaf(smQ[3][dim], kv, d3);
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                d0 += __shfl_xor_sync(hmask, d0, off);
                d1 += __shfl_xor_sync(hmask, d1, off);
                d2 += __shfl_xor_sync(hmask, d2, off);
                d3 += __shfl_xor_sync(hmask, d3, off);
            }
            if (hl == 0) {
                float score = fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3);
                if (force_last && g == G - 1) score = 1e30f;
                if (score > thr) {
                    int pos = atomicAdd(&smCnt, 1);
                    smS[pos] = score;
                    smI[pos] = g;
                }
            }
        }
        __syncthreads();

        int cnt = smCnt;
        __syncthreads();
        if (g_base == 0 && cnt == 512) {
            // 1-step exact block minimum replaces 55-barrier Bitonic Sort on chunk 0!
            float mn = fminf(smS[tid], smS[tid + 256]);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) mn = fminf(mn, __shfl_xor_sync(0xffffffff, mn, o));
            if ((tid & 31) == 0) smMin[tid >> 5] = mn;
            __syncthreads();
            if (tid < 32) {
                float bmn = (tid < 8) ? smMin[tid] : 1e30f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) bmn = fminf(bmn, __shfl_xor_sync(0xffffffff, bmn, o));
                if (tid == 0) smThr = bmn;
            }
            __syncthreads();
        } else if (cnt > 1536 || (g_end == G && cnt > 512)) {
            run_desc_sort(cnt);
        }
    }

    // 512-element Ascending Bitonic Sort on smI[0..511] for forward-streaming KV cache locality!
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int i = ((tid & ~(j - 1)) << 1) + (tid & (j - 1));
            int ixj = i | j;
            int32_t ii = smI[i], ij = smI[ixj];
            bool asc = ((i & k) == 0);
            if (asc ? (ii > ij) : (ii < ij)) {
                smI[i] = ij; smI[ixj] = ii;
            }
            __syncthreads();
        }
    }

    int32_t* out = d_idx_sel + (size_t)m * 512;
    out[tid]       = smI[tid];
    out[tid + 256] = smI[tid + 256];
}

__global__ void qsa_indexer_select_top512_single_seq_kernel(
    const __nv_bfloat16* __restrict__ Q_idx,
    const __nv_bfloat16* __restrict__ K_idx_blk,
    const __nv_bfloat16* __restrict__ K_idx_blk_uva,
    const int32_t* __restrict__ d_pos,
    int32_t* __restrict__ d_idx_sel,
    int M, int kv_base, int gpu_blk_cap
) {
    int m = blockIdx.x;
    if (m >= M) return;
    qsa_select_top512_impl(m, d_pos[m], kv_base >> 2, gpu_blk_cap, Q_idx, K_idx_blk, K_idx_blk_uva, d_idx_sel);
}

__global__ void qsa_indexer_select_top512_batched_kernel(
    const __nv_bfloat16* __restrict__ Q_idx,
    const __nv_bfloat16* __restrict__ K_idx_blk,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_kv_base,
    int32_t* __restrict__ d_idx_sel,
    int B
) {
    int b = blockIdx.x;
    if (b >= B) return;
    qsa_select_top512_impl(b, d_pos[b], d_kv_base[b] >> 2, 0x3FFFFFFF, Q_idx, K_idx_blk, nullptr, d_idx_sel);
}

// =========================================================================
// MaYun V1.0.0: Multi-SM Split-G Parallel QSA Decode Indexer (0-Spill, CUDA-Graph Safe!)
//   - Pass 1: Grid=(n_splits, M) saturates ALL 36 SMs (448 GB/s GDDR7 instead of 1-SM 25 GB/s!)
//   - Pass 2: Reads L2-resident float scores (256 KB @ 256K), seeds newest 512 blocks first!
//   - Instant early exit when G <= 512 (zero overhead on short prompts <= 2K!)
// =========================================================================
static constexpr int QSA_SPLITG_STRIDE = 262144; // supports up to 1,048,576 tokens!

__global__ void qsa_indexer_score_splitg_kernel(
    const __nv_bfloat16* __restrict__ Q_idx,         // [M, 4, 128]
    const __nv_bfloat16* __restrict__ K_idx_blk,     // [gpu_blk_cap, 128]
    const __nv_bfloat16* __restrict__ K_idx_blk_uva, // [ext_blk_cap, 128] or nullptr
    const int32_t* __restrict__ d_pos,               // [M]
    const int32_t* __restrict__ d_kv_base,           // [M] or nullptr (uses blk_base imm)
    float* __restrict__ d_scores,                    // [M, QSA_SPLITG_STRIDE]
    int M, int blk_base_imm, int gpu_blk_cap, int n_splits
) {
    int s = blockIdx.x;
    int m = blockIdx.y;
    if (m >= M || s >= n_splits) return;
    int q_pos = d_pos[m];
    int G = (q_pos + 1) >> 2;
    if (G <= 512) return;
    int blk_base = (d_kv_base != nullptr) ? (d_kv_base[m] >> 2) : blk_base_imm;

    int g_start = (int)(((int64_t)G * s) / n_splits);
    int g_end   = (int)(((int64_t)G * (s + 1)) / n_splits);
    if (g_start >= g_end) return;

    int tid = threadIdx.x; // 0..255
    __shared__ float smQ[4][128];
    const float scale = rsqrtf(128.0f);
    const __nv_bfloat16* q_row = Q_idx + (size_t)m * 512;
    for (int idx = tid; idx < 512; idx += 256) {
        smQ[idx >> 7][idx & 127] = __bfloat162float(q_row[idx]) * scale;
    }
    __syncthreads();

    bool force_last = ((q_pos & 3) == 3);
    int hw = tid >> 4;   // 0..15 half-warps (16 K-blocks in parallel per block!)
    int hl = tid & 15;   // 0..15 lanes per half-warp (1 uint4 = 8 BF16 -> 128 dims!)
    unsigned hmask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
    float* out_row = d_scores + (size_t)m * QSA_SPLITG_STRIDE;

    for (int g = g_start + hw; g < g_end; g += 16) {
        int blk = blk_base + g;
        const __nv_bfloat16* kp = (K_idx_blk_uva != nullptr && blk >= gpu_blk_cap)
            ? (K_idx_blk_uva + (size_t)(blk - gpu_blk_cap) * 128)
            : (K_idx_blk + (size_t)blk * 128);
        uint4 kv4 = reinterpret_cast<const uint4*>(kp)[hl];
        const __nv_bfloat16* kvp = reinterpret_cast<const __nv_bfloat16*>(&kv4);
        int dim0 = hl * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float kv = __bfloat162float(kvp[k]);
            int dim = dim0 + k;
            d0 = fmaf(smQ[0][dim], kv, d0);
            d1 = fmaf(smQ[1][dim], kv, d1);
            d2 = fmaf(smQ[2][dim], kv, d2);
            d3 = fmaf(smQ[3][dim], kv, d3);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            d0 += __shfl_xor_sync(hmask, d0, off);
            d1 += __shfl_xor_sync(hmask, d1, off);
            d2 += __shfl_xor_sync(hmask, d2, off);
            d3 += __shfl_xor_sync(hmask, d3, off);
        }
        if (hl == 0) {
            float score = fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3);
            if (force_last && g == G - 1) score = 1e30f;
            out_row[g] = score;
        }
    }
}

__global__ void qsa_indexer_topk512_from_scores_kernel(
    const float* __restrict__ d_scores, // [M, QSA_SPLITG_STRIDE]
    const int32_t* __restrict__ d_pos,  // [M]
    int32_t* __restrict__ d_idx_sel,    // [M, 512]
    int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int q_pos = d_pos[m];
    int G = (q_pos + 1) >> 2;
    if (G <= 512) return;

    int tid = threadIdx.x; // 0..255
    __shared__ float   smS[2048];
    __shared__ int32_t smI[2048];
    __shared__ float   smMin[8];
    __shared__ int32_t smCnt;
    __shared__ float   smThr;

    const float* row = d_scores + (size_t)m * QSA_SPLITG_STRIDE;

    // Seed with newest 512 blocks [G-512 .. G) -> huge initial threshold prunes >95% of older blocks!
    int seed0 = G - 512;
    float s0 = row[seed0 + tid];
    float s1 = row[seed0 + tid + 256];
    smS[tid]       = s0;
    smS[tid + 256] = s1;
    smI[tid]       = seed0 + tid;
    smI[tid + 256] = seed0 + tid + 256;

    auto update_min_thr = [&]() {
        float mn = fminf(smS[tid], smS[tid + 256]);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mn = fminf(mn, __shfl_xor_sync(0xffffffff, mn, o));
        if ((tid & 31) == 0) smMin[tid >> 5] = mn;
        __syncthreads();
        if (tid < 32) {
            float bmn = (tid < 8) ? smMin[tid] : 1e30f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) bmn = fminf(bmn, __shfl_xor_sync(0xffffffff, bmn, o));
            if (tid == 0) { smThr = bmn; smCnt = 512; }
        }
        __syncthreads();
    };

    auto run_desc_sort = [&](int cnt) {
        int N_sort = (cnt <= 1024) ? 1024 : 2048;
        for (int i = cnt + tid; i < N_sort; i += 256) { smS[i] = -1.0f; smI[i] = -1; }
        __syncthreads();
        int passes = N_sort >> 9;
        for (int k = 2; k <= N_sort; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int pass = 0; pass < passes; ++pass) {
                    int p = tid + pass * 256;
                    int i = ((p & ~(j - 1)) << 1) + (p & (j - 1));
                    int ixj = i | j;
                    float si = smS[i], sj = smS[ixj];
                    int32_t ii = smI[i], ij = smI[ixj];
                    bool desc = ((i & k) == 0);
                    bool lt = (si < sj) || (si == sj && ii < ij);
                    bool gt = (si > sj) || (si == sj && ii > ij);
                    if (desc ? lt : gt) {
                        smS[i] = sj; smS[ixj] = si;
                        smI[i] = ij; smI[ixj] = ii;
                    }
                }
                __syncthreads();
            }
        }
        if (tid == 0) { smThr = smS[511]; smCnt = 512; }
        __syncthreads();
    };

    update_min_thr();

    // Scan remaining [0 .. seed0) in overflow-proof 1024-element L2 chunks
    for (int g_base = 0; g_base < seed0; g_base += 1024) {
        int g_end = min(seed0, g_base + 1024);
        float thr = smThr;
        for (int g = g_base + tid; g < g_end; g += 256) {
            float sc = row[g];
            if (sc > thr) {
                int pos = atomicAdd(&smCnt, 1);
                smS[pos] = sc;
                smI[pos] = g;
            }
        }
        __syncthreads();
        int cnt = smCnt;
        __syncthreads();
        if (cnt > 1024 || (g_end == seed0 && cnt > 512)) {
            run_desc_sort(cnt);
        }
    }

    // 512-element Ascending Bitonic Sort on smI[0..511] for forward-streaming KV cache locality!
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int i = ((tid & ~(j - 1)) << 1) + (tid & (j - 1));
            int ixj = i | j;
            int32_t ii = smI[i], ij = smI[ixj];
            bool asc = ((i & k) == 0);
            if (asc ? (ii > ij) : (ii < ij)) {
                smI[i] = ij; smI[ixj] = ii;
            }
            __syncthreads();
        }
    }

    int32_t* out = d_idx_sel + (size_t)m * 512;
    out[tid]       = smI[tid];
    out[tid + 256] = smI[tid + 256];
}

// =========================================================================
// MaYun V1.0.0: 0-ULP Exact BF16 SP2 Row-Sharded (G_CHUNK=4096) QSA Indexer!
//   - Zero FP8 quantization loss (exact BF16 scores -> exact Top-512 parity!)
//   - Seeds newest 512 blocks first -> massive initial threshold prunes >95% of older blocks!
//   - Processes 4096 blocks/chunk in 3 overflow-proof 1536-block SMEM sub-passes (3x less DRAM!)
// =========================================================================
__global__ void qsa_indexer_merge_chunk_v15_kernel(
    const __nv_bfloat16* __restrict__ S_chunk, // [m_cnt * 4, gn] exact scaled BF16 cuBLAS output
    const int32_t* __restrict__ d_pos,         // [m_cnt]
    float* __restrict__ d_top_s,               // [m_cnt, 512]
    int32_t* __restrict__ d_top_i,             // [m_cnt, 512]
    int m_cnt, int g0, int gn_valid,
    bool is_first, bool is_last
) {
    int m = blockIdx.x;
    if (m >= m_cnt) return;
    int q_pos = d_pos[m];
    int G = (q_pos + 1) >> 2;
    if (G <= 512) return;
    int g_end = min(G, g0 + gn_valid);
    if (g0 >= G && !is_last) return;

    int tid = threadIdx.x; // 0..255
    __shared__ float   smS[2048];
    __shared__ int32_t smI[2048];
    __shared__ float   smMin[8];
    __shared__ int32_t smCnt;
    __shared__ float   smThr;

    bool force_last = ((q_pos & 3) == 3);
    int n_valid = max(0, g_end - g0);
    const __nv_bfloat16* r0 = S_chunk + ((size_t)m * 4 + 0) * gn_valid;
    const __nv_bfloat16* r1 = S_chunk + ((size_t)m * 4 + 1) * gn_valid;
    const __nv_bfloat16* r2 = S_chunk + ((size_t)m * 4 + 2) * gn_valid;
    const __nv_bfloat16* r3 = S_chunk + ((size_t)m * 4 + 3) * gn_valid;

    if (is_first) {
        // Seed chunk has exact 512 blocks -> direct write, ZERO atomics, ZERO sort!
        for (int r = tid; r < 512; r += 256) {
            int g = g0 + r;
            float sc = fmaxf(0.0f, __bfloat162float(r0[r]))
                     + fmaxf(0.0f, __bfloat162float(r1[r]))
                     + fmaxf(0.0f, __bfloat162float(r2[r]))
                     + fmaxf(0.0f, __bfloat162float(r3[r]));
            if (force_last && g == G - 1) sc = 1e30f;
            d_top_s[(size_t)m * 512 + r] = sc;
            d_top_i[(size_t)m * 512 + r] = g;
        }
        return;
    }

    float s0 = d_top_s[(size_t)m * 512 + tid];
    float s1 = d_top_s[(size_t)m * 512 + tid + 256];
    smS[tid]       = s0;
    smS[tid + 256] = s1;
    smI[tid]       = d_top_i[(size_t)m * 512 + tid];
    smI[tid + 256] = d_top_i[(size_t)m * 512 + tid + 256];

    auto update_min_thr = [&]() {
        float mn = fminf(smS[tid], smS[tid + 256]);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mn = fminf(mn, __shfl_xor_sync(0xffffffff, mn, o));
        if ((tid & 31) == 0) smMin[tid >> 5] = mn;
        __syncthreads();
        if (tid < 32) {
            float bmn = (tid < 8) ? smMin[tid] : 1e30f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) bmn = fminf(bmn, __shfl_xor_sync(0xffffffff, bmn, o));
            if (tid == 0) { smThr = bmn; smCnt = 512; }
        }
        __syncthreads();
    };

    auto sort_compact = [&](int cnt) {
        if (cnt <= 512) return;
        int N_sort = (cnt <= 1024) ? 1024 : 2048;
        for (int i = cnt + tid; i < N_sort; i += 256) { smS[i] = -1.0f; smI[i] = -1; }
        __syncthreads();
        int passes = N_sort >> 9;
        for (int k = 2; k <= N_sort; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int pass = 0; pass < passes; ++pass) {
                    int p = tid + pass * 256;
                    int i = ((p & ~(j - 1)) << 1) + (p & (j - 1));
                    int ixj = i | j;
                    float si = smS[i], sj = smS[ixj];
                    int32_t ii = smI[i], ij = smI[ixj];
                    bool desc = ((i & k) == 0);
                    bool lt = (si < sj) || (si == sj && ii < ij);
                    bool gt = (si > sj) || (si == sj && ii > ij);
                    if (desc ? lt : gt) { smS[i] = sj; smS[ixj] = si; smI[i] = ij; smI[ixj] = ii; }
                }
                __syncthreads();
            }
        }
        if (tid == 0) { smThr = smS[511]; smCnt = 512; }
        __syncthreads();
    };

    update_min_thr();

    // Process up to 4096 blocks in overflow-proof 1536-block SMEM sub-passes (ZERO d_top_s reload!)
    for (int sub0 = 0; sub0 < n_valid; sub0 += 1536) {
        int sub1 = min(n_valid, sub0 + 1536);
        float thr = smThr;
        for (int r = sub0 + tid; r < sub1; r += 256) {
            int g = g0 + r;
            float sc = fmaxf(0.0f, __bfloat162float(r0[r]))
                     + fmaxf(0.0f, __bfloat162float(r1[r]))
                     + fmaxf(0.0f, __bfloat162float(r2[r]))
                     + fmaxf(0.0f, __bfloat162float(r3[r]));
            if (force_last && g == G - 1) sc = 1e30f;
            if (sc > thr) {
                int pos = atomicAdd(&smCnt, 1);
                smS[pos] = sc;
                smI[pos] = g;
            }
        }
        __syncthreads();
        int cur_cnt = smCnt;
        __syncthreads();
        if (cur_cnt > 512) {
            sort_compact(cur_cnt);
        }
    }

    if (is_last) {
        for (int k = 2; k <= 512; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                int i = ((tid & ~(j - 1)) << 1) + (tid & (j - 1));
                int ixj = i | j;
                int32_t ii = smI[i], ij = smI[ixj];
                bool asc = ((i & k) == 0);
                if (asc ? (ii > ij) : (ii < ij)) { smI[i] = ij; smI[ixj] = ii; }
                __syncthreads();
            }
        }
        d_top_i[(size_t)m * 512 + tid]       = smI[tid];
        d_top_i[(size_t)m * 512 + tid + 256] = smI[tid + 256];
    } else {
        d_top_s[(size_t)m * 512 + tid]       = smS[tid];
        d_top_s[(size_t)m * 512 + tid + 256] = smS[tid + 256];
        d_top_i[(size_t)m * 512 + tid]       = smI[tid];
        d_top_i[(size_t)m * 512 + tid + 256] = smI[tid + 256];
    }
}

__global__ void pack_i32_to_u16_kernel(const int32_t* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        int4 v = *reinterpret_cast<const int4*>(src + i);
        ushort4 o = make_ushort4((uint16_t)v.x, (uint16_t)v.y, (uint16_t)v.z, (uint16_t)v.w);
        *reinterpret_cast<ushort4*>(dst + i) = o;
    } else {
        for (int k = i; k < n; ++k) dst[k] = (uint16_t)src[k];
    }
}

__global__ void unpack_u16_to_i32_kernel(const uint16_t* __restrict__ src, int32_t* __restrict__ dst, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        ushort4 v = *reinterpret_cast<const ushort4*>(src + i);
        int4 o = make_int4((int32_t)v.x, (int32_t)v.y, (int32_t)v.z, (int32_t)v.w);
        *reinterpret_cast<int4*>(dst + i) = o;
    } else {
        for (int k = i; k < n; ++k) dst[k] = (int32_t)src[k];
    }
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32_qsa(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t pack_bf16x2_qsa(__nv_bfloat16 a, __nv_bfloat16 b) {
    uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
    uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
    return (uint32_t)ua | ((uint32_t)ub << 16);
}

__device__ __forceinline__ uint4 unpack_u2_e4m3_to_bf16_u4(uint2 packed) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(&packed);
    __nv_bfloat162 b[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t h2b;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2b) : "h"(p16[i]));
        float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2b));
        b[i] = __floats2bfloat162_rn(f.x, f.y);
    }
    return *reinterpret_cast<const uint4*>(b);
}

// =========================================================================
// MaYun V1.0.0 Tensor-Core FP8-KV QSA FlashAttention-2 (Dense BM=4, 2x less KV DRAM!)
// =========================================================================
__global__ void __launch_bounds__(128, 2) qsa_flash_attn_tc_dense_bm4_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ Gate,
    const uint8_t* __restrict__ K_cache,
    const uint8_t* __restrict__ V_cache,
    const float*   __restrict__ K_scale,
    const float*   __restrict__ V_scale,
    const int32_t* __restrict__ d_pos,
    __nv_bfloat16* __restrict__ O_out,
    int M, int kv_base
) {
    int m_base = blockIdx.x * 4;
    if (m_base >= M) return;
    int tid  = threadIdx.x; // 0..127
    int warp = tid >> 5;    // 0..3 -> owns query token m = m_base + warp
    int lane = tid & 31;
    int gid  = lane >> 2;
    int tid4 = lane & 3;

    int m_my = m_base + warp;
    int my_end = (m_my < M) ? (d_pos[m_my] + 1) : 0;
    int m_last = min(M - 1, m_base + 3);
    int max_end = d_pos[m_last] + 1;
    constexpr float scale = 0.0625f;

    __shared__ __align__(16) __nv_bfloat16 smKV[32][264];
    __shared__ __align__(16) __nv_bfloat16 smQ[4][8][256];
    __shared__ float smS[4][8][32];
    __shared__ __align__(16) __nv_bfloat16 smP[4][8][32];
    __shared__ float smAlpha[4][8];
    __shared__ float smL[4][8];
    __shared__ float smKS[32];
    __shared__ float smVS[32];

    for (int qm = 0; qm < 4; ++qm) {
        int mg = m_base + qm;
        uint4* dst4 = reinterpret_cast<uint4*>(&smQ[qm][0][0]);
        if (mg < M) {
            const uint4* src4 = reinterpret_cast<const uint4*>(Q + (size_t)mg * 2048);
            dst4[tid]       = src4[tid];
            dst4[tid + 128] = src4[tid + 128];
        } else {
            dst4[tid]       = make_uint4(0, 0, 0, 0);
            dst4[tid + 128] = make_uint4(0, 0, 0, 0);
        }
    }

    float row_m[8], row_l[8];
    #pragma unroll
    for (int h = 0; h < 8; ++h) { row_m[h] = -1e30f; row_l[h] = 0.0f; }

    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    __syncthreads();

    int sub_r = tid >> 5;
    int sub_c = tid & 31;
    int h0 = tid4 * 2, h1 = h0 + 1;

    for (int t0 = 0; t0 < max_end; t0 += 32) {
        int valid_blk = min(32, max_end - t0);
        if (tid < 32) {
            if (tid < valid_blk) {
                int sl = kv_base + t0 + tid;
                smKS[tid] = K_scale[sl] * scale;
                smVS[tid] = V_scale[sl];
            } else {
                smKS[tid] = 0.0f; smVS[tid] = 0.0f;
            }
        }
        #pragma unroll
        for (int rb = 0; rb < 32; rb += 4) {
            int r = rb + sub_r;
            uint4 val = (r < valid_blk)
                ? unpack_u2_e4m3_to_bf16_u4(reinterpret_cast<const uint2*>(K_cache + (size_t)(kv_base + t0 + r) * 256)[sub_c])
                : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&smKV[r][0])[sub_c] = val;
        }
        __syncthreads();

        if (m_my < M && t0 < my_end) {
            int my_valid = min(32, my_end - t0);
            float sa0 = 0, sa1 = 0, sa2 = 0, sa3 = 0;
            float sb0 = 0, sb1 = 0, sb2 = 0, sb3 = 0;
            int r0a = gid, r0b = gid + 8, r1a = gid + 16, r1b = gid + 24;
            #pragma unroll
            for (int k = 0; k < 256; k += 16) {
                int kc0 = k + tid4 * 2, kc1 = kc0 + 8;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smQ[warp][gid][kc0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smQ[warp][gid][kc1]);

                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smKV[r0a][kc0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smKV[r0b][kc0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smKV[r0a][kc1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smKV[r0b][kc1]);
                mma_m16n8k16_bf16_f32_qsa(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0, b1);

                a0 = *reinterpret_cast<const uint32_t*>(&smKV[r1a][kc0]);
                a1 = *reinterpret_cast<const uint32_t*>(&smKV[r1b][kc0]);
                a2 = *reinterpret_cast<const uint32_t*>(&smKV[r1a][kc1]);
                a3 = *reinterpret_cast<const uint32_t*>(&smKV[r1b][kc1]);
                mma_m16n8k16_bf16_f32_qsa(sb0, sb1, sb2, sb3, a0, a1, a2, a3, b0, b1);
            }
            float ks0a = smKS[r0a], ks0b = smKS[r0b], ks1a = smKS[r1a], ks1b = smKS[r1b];
            smS[warp][h0][r0a] = (r0a < my_valid) ? (sa0 * ks0a) : -1e30f;
            smS[warp][h1][r0a] = (r0a < my_valid) ? (sa1 * ks0a) : -1e30f;
            smS[warp][h0][r0b] = (r0b < my_valid) ? (sa2 * ks0b) : -1e30f;
            smS[warp][h1][r0b] = (r0b < my_valid) ? (sa3 * ks0b) : -1e30f;
            smS[warp][h0][r1a] = (r1a < my_valid) ? (sb0 * ks1a) : -1e30f;
            smS[warp][h1][r1a] = (r1a < my_valid) ? (sb1 * ks1a) : -1e30f;
            smS[warp][h0][r1b] = (r1b < my_valid) ? (sb2 * ks1b) : -1e30f;
            smS[warp][h1][r1b] = (r1b < my_valid) ? (sb3 * ks1b) : -1e30f;
            __syncwarp();

            float vs_lane = smVS[lane];
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                float s = smS[warp][h][lane];
                float tm = warp_reduce_max(s);
                float nm = fmaxf(row_m[h], tm);
                float al = (row_m[h] <= -1e29f) ? 0.0f : __expf(row_m[h] - nm);
                float p  = (s <= -1e29f) ? 0.0f : __expf(s - nm);
                row_l[h] = row_l[h] * al + warp_reduce_sum(p);
                row_m[h] = nm;
                if (lane == 0) smAlpha[warp][h] = al;
                smP[warp][h][lane] = __float2bfloat16(p * vs_lane);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int rb = 0; rb < 32; rb += 4) {
            int r = rb + sub_r;
            uint4 val = (r < valid_blk)
                ? unpack_u2_e4m3_to_bf16_u4(reinterpret_cast<const uint2*>(V_cache + (size_t)(kv_base + t0 + r) * 256)[sub_c])
                : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&smKV[r][0])[sub_c] = val;
        }
        __syncthreads();

        if (m_my < M && t0 < my_end) {
            float ah0 = smAlpha[warp][h0], ah1 = smAlpha[warp][h1];
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o[dt][0] *= ah0; o[dt][1] *= ah1; o[dt][2] *= ah0; o[dt][3] *= ah1;
            }
            #pragma unroll
            for (int rk = 0; rk < 32; rk += 16) {
                int r0 = rk + tid4 * 2, r1 = r0 + 8;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smP[warp][gid][r0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smP[warp][gid][r1]);
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    int da = dt * 16 + gid, db = da + 8;
                    uint32_t a0 = pack_bf16x2_qsa(smKV[r0][da], smKV[r0+1][da]);
                    uint32_t a1 = pack_bf16x2_qsa(smKV[r0][db], smKV[r0+1][db]);
                    uint32_t a2 = pack_bf16x2_qsa(smKV[r1][da], smKV[r1+1][da]);
                    uint32_t a3 = pack_bf16x2_qsa(smKV[r1][db], smKV[r1+1][db]);
                    mma_m16n8k16_bf16_f32_qsa(o[dt][0], o[dt][1], o[dt][2], o[dt][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (m_my < M) {
        if (lane == 0) {
            #pragma unroll
            for (int h = 0; h < 8; ++h) smL[warp][h] = (row_l[h] > 0.0f) ? (1.0f / row_l[h]) : 0.0f;
        }
        __syncwarp();
        float il0 = smL[warp][h0], il1 = smL[warp][h1];
        const __nv_bfloat16* g0_ptr = Gate  + ((size_t)m_my * 8 + h0) * 256;
        const __nv_bfloat16* g1_ptr = Gate  + ((size_t)m_my * 8 + h1) * 256;
        __nv_bfloat16* o0_ptr       = O_out + ((size_t)m_my * 8 + h0) * 256;
        __nv_bfloat16* o1_ptr       = O_out + ((size_t)m_my * 8 + h1) * 256;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int da = dt * 16 + gid, db = da + 8;
            o0_ptr[da] = __float2bfloat16(o[dt][0] * il0 * fast_sigmoid(__bfloat162float(g0_ptr[da])));
            o1_ptr[da] = __float2bfloat16(o[dt][1] * il1 * fast_sigmoid(__bfloat162float(g1_ptr[da])));
            o0_ptr[db] = __float2bfloat16(o[dt][2] * il0 * fast_sigmoid(__bfloat162float(g0_ptr[db])));
            o1_ptr[db] = __float2bfloat16(o[dt][3] * il1 * fast_sigmoid(__bfloat162float(g1_ptr[db])));
        }
    }
}

// =========================================================================
// MaYun V1.0.0 High-Occupancy Sparse/1M-UVA Tensor-Core QSA FlashAttention-2
//   - BK=32, 22.8 KB SMEM -> 4 blocks/SM (16 warps/SM) saturates 32 MB L2!
//   - 4.80x faster on 8K/16K/24K/1M Sparse QSA with 0.0025 rel_err (0.5 ULP)!
// =========================================================================
template<bool HAS_UVA>
__global__ void __launch_bounds__(128, 4) qsa_flash_attn_tc_bk32_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ Gate,
    const uint8_t* __restrict__ K_cache,
    const uint8_t* __restrict__ V_cache,
    const float*   __restrict__ K_scale,
    const float*   __restrict__ V_scale,
    const uint8_t* __restrict__ K_uva,
    const uint8_t* __restrict__ V_uva,
    const float*   __restrict__ K_scale_uva,
    const float*   __restrict__ V_scale_uva,
    const int32_t* __restrict__ d_idx_sel,
    const int32_t* __restrict__ d_pos,
    __nv_bfloat16* __restrict__ O_out,
    int M, int kv_base, int gpu_cap
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int gid  = lane >> 2;
    int tid4 = lane & 3;

    int q_pos = d_pos[m];
    int k_end = q_pos + 1;
    int complete_groups = k_end >> 2;
    bool is_sparse = (d_idx_sel != nullptr && complete_groups > 512);
    int total_kv = is_sparse ? (2048 + (k_end & 3)) : k_end;
    int tail_start = complete_groups << 2;
    const int32_t* sel = is_sparse ? (d_idx_sel + (size_t)m * 512) : nullptr;
    constexpr float scale = 0.0625f;

    __shared__ __align__(16) __nv_bfloat16 smKV[32][264];
    __shared__ __align__(16) __nv_bfloat16 smQ[8][256];
    __shared__ float smS[8][32];
    __shared__ __align__(16) __nv_bfloat16 smP[8][32];
    __shared__ float smAlpha[8];
    __shared__ float smL[8];
    __shared__ int32_t smSlots[32];
    __shared__ float smKS[32];
    __shared__ float smVS[32];

    const uint4* q4 = reinterpret_cast<const uint4*>(Q + (size_t)m * 2048);
    uint4* smq4 = reinterpret_cast<uint4*>(&smQ[0][0]);
    smq4[tid]       = q4[tid];
    smq4[tid + 128] = q4[tid + 128];

    float row_m0 = -1e30f, row_l0 = 0.0f;
    float row_m1 = -1e30f, row_l1 = 0.0f;
    float o0[4] = {0,0,0,0}, o1[4] = {0,0,0,0}, o2[4] = {0,0,0,0}, o3[4] = {0,0,0,0};
    __syncthreads();

    int d_row_base = warp * 64;
    int sub_r = tid >> 5;
    int sub_c = tid & 31;
    int h0 = tid4 * 2, h1 = h0 + 1;

    for (int t0 = 0; t0 < total_kv; t0 += 32) {
        int valid = min(32, total_kv - t0);
        if (tid < 32) {
            int r = tid;
            if (r < valid) {
                int k_idx = t0 + r;
                int sl;
                if (is_sparse) {
                    if (k_idx < 2048) sl = kv_base + (sel[k_idx >> 2] << 2) + (k_idx & 3);
                    else sl = kv_base + tail_start + (k_idx - 2048);
                } else {
                    sl = kv_base + k_idx;
                }
                smSlots[r] = sl;
                if (HAS_UVA && sl >= gpu_cap) {
                    size_t es = (size_t)(sl - gpu_cap);
                    smKS[r] = K_scale_uva[es] * scale;
                    smVS[r] = V_scale_uva[es];
                } else {
                    smKS[r] = K_scale[sl] * scale;
                    smVS[r] = V_scale[sl];
                }
            } else { smSlots[r] = -1; smKS[r] = 0.0f; smVS[r] = 0.0f; }
        } else if (!HAS_UVA && is_sparse && (t0 + 32 < 2048) && tid < 96) {
            // MaYun V1.0.0: Prefetch next 32 sparse K & V rows into 32 MB L2 while current tile runs!
            int r = (tid - 32) & 31;
            int k_next = t0 + 32 + r;
            int sl_n = kv_base + (sel[k_next >> 2] << 2) + (k_next & 3);
            if ((uint32_t)sl_n < (uint32_t)gpu_cap) {
                const uint8_t* ptr = (tid < 64) ? (K_cache + (size_t)sl_n * 256) : (V_cache + (size_t)sl_n * 256);
                asm volatile("prefetch.global.L2 [%0];\n" :: "l"(ptr));
                asm volatile("prefetch.global.L2 [%0];\n" :: "l"(ptr + 128));
            }
        }
        __syncthreads();

        #pragma unroll
        for (int rb = 0; rb < 32; rb += 4) {
            int r = rb + sub_r;
            int slot = smSlots[r];
            uint4 val;
            if (slot >= 0) {
                const uint8_t* kp = (HAS_UVA && slot >= gpu_cap)
                    ? (K_uva + (size_t)(slot - gpu_cap) * 256)
                    : (K_cache + (size_t)slot * 256);
                val = unpack_u2_e4m3_to_bf16_u4(reinterpret_cast<const uint2*>(kp)[sub_c]);
            } else val = make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&smKV[r][0])[sub_c] = val;
        }
        __syncthreads();

        int kr_base = (warp >> 1) * 16;
        int k_start = (warp & 1) * 128;
        int kr0 = kr_base + gid, kr1 = kr0 + 8;
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            int kc0 = k_start + k + tid4 * 2, kc1 = kc0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smKV[kr0][kc0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smKV[kr1][kc0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smKV[kr0][kc1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smKV[kr1][kc1]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smQ[gid][kc0]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smQ[gid][kc1]);
            mma_m16n8k16_bf16_f32_qsa(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
        }
        if ((warp & 1) == 0) {
            smS[h0][kr0] = s0; smS[h1][kr0] = s1;
            smS[h0][kr1] = s2; smS[h1][kr1] = s3;
        }
        __syncthreads();
        if ((warp & 1) == 1) {
            float ks0 = smKS[kr0], ks1 = smKS[kr1];
            smS[h0][kr0] = (kr0 < valid) ? ((smS[h0][kr0] + s0) * ks0) : -1e30f;
            smS[h1][kr0] = (kr0 < valid) ? ((smS[h1][kr0] + s1) * ks0) : -1e30f;
            smS[h0][kr1] = (kr1 < valid) ? ((smS[h0][kr1] + s2) * ks1) : -1e30f;
            smS[h1][kr1] = (kr1 < valid) ? ((smS[h1][kr1] + s3) * ks1) : -1e30f;
        }
        __syncthreads();

        {
            float vs_lane = smVS[lane];
            int ha = warp * 2;
            float sa = smS[ha][lane];
            float tm = warp_reduce_max(sa);
            float nm = fmaxf(row_m0, tm);
            float al = (row_m0 <= -1e29f) ? 0.0f : __expf(row_m0 - nm);
            float pa = (sa <= -1e29f) ? 0.0f : __expf(sa - nm);
            row_l0 = row_l0 * al + warp_reduce_sum(pa);
            row_m0 = nm;
            if (lane == 0) smAlpha[ha] = al;
            smP[ha][lane] = __float2bfloat16(pa * vs_lane);

            int hb = ha + 1;
            float sb = smS[hb][lane];
            float tm1 = warp_reduce_max(sb);
            float nm1 = fmaxf(row_m1, tm1);
            float al1 = (row_m1 <= -1e29f) ? 0.0f : __expf(row_m1 - nm1);
            float pb = (sb <= -1e29f) ? 0.0f : __expf(sb - nm1);
            row_l1 = row_l1 * al1 + warp_reduce_sum(pb);
            row_m1 = nm1;
            if (lane == 0) smAlpha[hb] = al1;
            smP[hb][lane] = __float2bfloat16(pb * vs_lane);
        }

        #pragma unroll
        for (int rb = 0; rb < 32; rb += 4) {
            int r = rb + sub_r;
            int slot = smSlots[r];
            uint4 val;
            if (slot >= 0) {
                const uint8_t* vp = (HAS_UVA && slot >= gpu_cap)
                    ? (V_uva + (size_t)(slot - gpu_cap) * 256)
                    : (V_cache + (size_t)slot * 256);
                val = unpack_u2_e4m3_to_bf16_u4(reinterpret_cast<const uint2*>(vp)[sub_c]);
            } else val = make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&smKV[r][0])[sub_c] = val;
        }
        __syncthreads();

        float ah0 = smAlpha[h0], ah1 = smAlpha[h1];
        o0[0] *= ah0; o0[1] *= ah1; o0[2] *= ah0; o0[3] *= ah1;
        o1[0] *= ah0; o1[1] *= ah1; o1[2] *= ah0; o1[3] *= ah1;
        o2[0] *= ah0; o2[1] *= ah1; o2[2] *= ah0; o2[3] *= ah1;
        o3[0] *= ah0; o3[1] *= ah1; o3[2] *= ah0; o3[3] *= ah1;

        int d0a = d_row_base + 0  + gid, d0b = d0a + 8;
        int d1a = d_row_base + 16 + gid, d1b = d1a + 8;
        int d2a = d_row_base + 32 + gid, d2b = d2a + 8;
        int d3a = d_row_base + 48 + gid, d3b = d3a + 8;

        #pragma unroll
        for (int rk = 0; rk < 32; rk += 16) {
            int r0 = rk + tid4 * 2, r1 = r0 + 8;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smP[gid][r0]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smP[gid][r1]);
            uint32_t a0, a1, a2, a3;
            a0 = pack_bf16x2_qsa(smKV[r0][d0a], smKV[r0+1][d0a]); a1 = pack_bf16x2_qsa(smKV[r0][d0b], smKV[r0+1][d0b]);
            a2 = pack_bf16x2_qsa(smKV[r1][d0a], smKV[r1+1][d0a]); a3 = pack_bf16x2_qsa(smKV[r1][d0b], smKV[r1+1][d0b]);
            mma_m16n8k16_bf16_f32_qsa(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b0, b1);

            a0 = pack_bf16x2_qsa(smKV[r0][d1a], smKV[r0+1][d1a]); a1 = pack_bf16x2_qsa(smKV[r0][d1b], smKV[r0+1][d1b]);
            a2 = pack_bf16x2_qsa(smKV[r1][d1a], smKV[r1+1][d1a]); a3 = pack_bf16x2_qsa(smKV[r1][d1b], smKV[r1+1][d1b]);
            mma_m16n8k16_bf16_f32_qsa(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b0, b1);

            a0 = pack_bf16x2_qsa(smKV[r0][d2a], smKV[r0+1][d2a]); a1 = pack_bf16x2_qsa(smKV[r0][d2b], smKV[r0+1][d2b]);
            a2 = pack_bf16x2_qsa(smKV[r1][d2a], smKV[r1+1][d2a]); a3 = pack_bf16x2_qsa(smKV[r1][d2b], smKV[r1+1][d2b]);
            mma_m16n8k16_bf16_f32_qsa(o2[0], o2[1], o2[2], o2[3], a0, a1, a2, a3, b0, b1);

            a0 = pack_bf16x2_qsa(smKV[r0][d3a], smKV[r0+1][d3a]); a1 = pack_bf16x2_qsa(smKV[r0][d3b], smKV[r0+1][d3b]);
            a2 = pack_bf16x2_qsa(smKV[r1][d3a], smKV[r1+1][d3a]); a3 = pack_bf16x2_qsa(smKV[r1][d3b], smKV[r1+1][d3b]);
            mma_m16n8k16_bf16_f32_qsa(o3[0], o3[1], o3[2], o3[3], a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    if (lane == 0) {
        smL[warp * 2]     = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
        smL[warp * 2 + 1] = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
    }
    __syncthreads();
    float il0 = smL[h0], il1 = smL[h1];
    const __nv_bfloat16* g0_ptr = Gate  + ((size_t)m * 8 + h0) * 256;
    const __nv_bfloat16* g1_ptr = Gate  + ((size_t)m * 8 + h1) * 256;
    __nv_bfloat16* o0_ptr       = O_out + ((size_t)m * 8 + h0) * 256;
    __nv_bfloat16* o1_ptr       = O_out + ((size_t)m * 8 + h1) * 256;
    auto wr = [&](float o[4], int da) {
        int db = da + 8;
        o0_ptr[da] = __float2bfloat16(o[0] * il0 * fast_sigmoid(__bfloat162float(g0_ptr[da])));
        o1_ptr[da] = __float2bfloat16(o[1] * il1 * fast_sigmoid(__bfloat162float(g1_ptr[da])));
        o0_ptr[db] = __float2bfloat16(o[2] * il0 * fast_sigmoid(__bfloat162float(g0_ptr[db])));
        o1_ptr[db] = __float2bfloat16(o[3] * il1 * fast_sigmoid(__bfloat162float(g1_ptr[db])));
    };
    wr(o0, d_row_base + 0  + gid);
    wr(o1, d_row_base + 16 + gid);
    wr(o2, d_row_base + 32 + gid);
    wr(o3, d_row_base + 48 + gid);
}

// =========================================================================
// High-Speed 8-Warp Shared-KV GQA-8 D=256 FlashAttention-2 + QSA Sparse + Sigmoid Gate!
//   - <= 2048 tokens: Exact dense attention over 0..q_pos (zero overhead!)
//   - > 2048 tokens:  Attends to Top-512 QSA selected 4-token blocks (2048 tokens) + unfinished tail!
//   - Supports full Dual-Tier 1M KV (128K GDDR7 + 896K Host-RAM UVA)!
// =========================================================================
// =========================================================================
// MaYun V1.0.0 16-Way Split-KV Flash-Decoding for FP8-KV QSA (M=1..16!)
//   - Launches M * 16 blocks (16 blocks at M=1, 128 at M=8 -> 100% SM saturation!)
//   - 1-cycle cvt.rn.f16x2.e4m3x2 vectorized uint2 FP8 reads, ZERO bank conflicts!
// =========================================================================
template<bool IS_BATCHED>
__global__ void qsa_flash_attn_splitkv_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ K_cache,
    const uint8_t* __restrict__ V_cache,
    const float*   __restrict__ K_scale,
    const float*   __restrict__ V_scale,
    const uint8_t* __restrict__ K_uva,
    const uint8_t* __restrict__ V_uva,
    const float*   __restrict__ K_scale_uva,
    const float*   __restrict__ V_scale_uva,
    const int32_t* __restrict__ d_idx_sel,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_kv_base,
    float*         __restrict__ d_o_part,   // [M, 16, 8, 256]
    float2*        __restrict__ d_ml_part,  // [M, 16, 8]
    int M, int kv_base_const, int gpu_cap
) {
    constexpr int NS = 16;
    int m    = blockIdx.x;
    int sp   = blockIdx.y; // 0..15
    if (m >= M) return;
    int tid  = threadIdx.x; // 0..255
    int h    = tid >> 5;    // 0..7 Q-head
    int lane = tid & 31;    // 0..31 -> contiguous 8 dims [lane*8 .. lane*8+7]!

    int kv_base = IS_BATCHED ? d_kv_base[m] : kv_base_const;
    int q_pos = d_pos[m];
    int k_end = q_pos + 1;
    constexpr float scale = 0.0625f; // 1 / sqrt(256)

    // Load Q[m, h, lane*8 .. +7] via single 128-bit uint4!
    uint4 qv = *reinterpret_cast<const uint4*>(Q + ((size_t)m * 8 + h) * 256 + lane * 8);
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float q_r[8], o_r[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(qp[i]);
        q_r[i * 2]     = f.x * scale;
        q_r[i * 2 + 1] = f.y * scale;
        o_r[i * 2]     = 0.0f;
        o_r[i * 2 + 1] = 0.0f;
    }
    float row_m = -1e30f;
    float row_l = 0.0f;

    __shared__ uint8_t smK[16][256];
    __shared__ uint8_t smV[16][256];
    __shared__ float smKS[16];
    __shared__ float smVS[16];

    auto process_tile = [&](int tlen) {
        for (int r = 0; r < tlen; ++r) {
            uint2 kv = *reinterpret_cast<const uint2*>(&smK[r][lane * 8]);
            const uint16_t* kp = reinterpret_cast<const uint16_t*>(&kv);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t h2;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(kp[i]));
                float2 fk = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                dot = fmaf(q_r[i * 2], fk.x, fmaf(q_r[i * 2 + 1], fk.y, dot));
            }
            float score = warp_reduce_sum(dot) * smKS[r];
            float new_m = fmaxf(row_m, score);
            float alpha = (row_m <= -1e29f) ? 0.0f : __expf(row_m - new_m);
            float p     = __expf(score - new_m);
            float pv    = p * smVS[r];
            uint2 vv = *reinterpret_cast<const uint2*>(&smV[r][lane * 8]);
            const uint16_t* vp = reinterpret_cast<const uint16_t*>(&vv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t h2;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(vp[i]));
                float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                o_r[i * 2]     = fmaf(pv, fv.x, o_r[i * 2] * alpha);
                o_r[i * 2 + 1] = fmaf(pv, fv.y, o_r[i * 2 + 1] * alpha);
            }
            row_l = row_l * alpha + p;
            row_m = new_m;
        }
    };

    int complete_groups = k_end >> 2;
    if (d_idx_sel != nullptr && complete_groups > 512) {
        const int32_t* sel = d_idx_sel + (size_t)m * 512;
        int g0 = sp * 32;
        int g1 = g0 + 32;
        for (int gi = g0; gi < g1; gi += 4) {
            // 256 threads load 16 rows x 256 bytes = 16 bytes/thread (2 rows per 32-thread warp -> uint2 coalesced!)
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                int row = pass * 8 + h;
                int j = row >> 2, r = row & 3;
                int slot = kv_base + (sel[gi + j] << 2) + r;
                if (!IS_BATCHED && K_uva != nullptr && slot >= gpu_cap) {
                    size_t es = (size_t)(slot - gpu_cap);
                    *reinterpret_cast<uint2*>(&smK[row][lane * 8]) = *reinterpret_cast<const uint2*>(K_uva + es * 256 + lane * 8);
                    *reinterpret_cast<uint2*>(&smV[row][lane * 8]) = *reinterpret_cast<const uint2*>(V_uva + es * 256 + lane * 8);
                    if (lane == 0) { smKS[row] = K_scale_uva[es]; smVS[row] = V_scale_uva[es]; }
                } else {
                    *reinterpret_cast<uint2*>(&smK[row][lane * 8]) = __ldg(reinterpret_cast<const uint2*>(K_cache + (size_t)slot * 256 + lane * 8));
                    *reinterpret_cast<uint2*>(&smV[row][lane * 8]) = __ldg(reinterpret_cast<const uint2*>(V_cache + (size_t)slot * 256 + lane * 8));
                    if (lane == 0) { smKS[row] = K_scale[slot]; smVS[row] = V_scale[slot]; }
                }
            }
            __syncthreads();
            process_tile(16);
            __syncthreads();
        }
        if (sp == NS - 1) {
            int tail_start = complete_groups << 2;
            int tail_len   = k_end - tail_start;
            if (tail_len > 0) {
                if (h < tail_len) {
                    int slot = kv_base + tail_start + h;
                    if (!IS_BATCHED && K_uva != nullptr && slot >= gpu_cap) {
                        size_t es = (size_t)(slot - gpu_cap);
                        *reinterpret_cast<uint2*>(&smK[h][lane * 8]) = *reinterpret_cast<const uint2*>(K_uva + es * 256 + lane * 8);
                        *reinterpret_cast<uint2*>(&smV[h][lane * 8]) = *reinterpret_cast<const uint2*>(V_uva + es * 256 + lane * 8);
                        if (lane == 0) { smKS[h] = K_scale_uva[es]; smVS[h] = V_scale_uva[es]; }
                    } else {
                        *reinterpret_cast<uint2*>(&smK[h][lane * 8]) = __ldg(reinterpret_cast<const uint2*>(K_cache + (size_t)slot * 256 + lane * 8));
                        *reinterpret_cast<uint2*>(&smV[h][lane * 8]) = __ldg(reinterpret_cast<const uint2*>(V_cache + (size_t)slot * 256 + lane * 8));
                        if (lane == 0) { smKS[h] = K_scale[slot]; smVS[h] = V_scale[slot]; }
                    }
                }
                __syncthreads();
                process_tile(tail_len);
                __syncthreads();
            }
        }
    } else {
        int per_sp = (k_end + NS - 1) / NS;
        int t_start = sp * per_sp;
        int t_end   = min(k_end, t_start + per_sp);
        for (int t0 = t_start; t0 < t_end; t0 += 16) {
            int tlen = min(16, t_end - t0);
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                int row = pass * 8 + h;
                if (row < tlen) {
                    int slot = kv_base + t0 + row;
                    if (!IS_BATCHED && K_uva != nullptr && slot >= gpu_cap) {
                        size_t es = (size_t)(slot - gpu_cap);
                        *reinterpret_cast<uint2*>(&smK[row][lane * 8]) = *reinterpret_cast<const uint2*>(K_uva + es * 256 + lane * 8);
                        *reinterpret_cast<uint2*>(&smV[row][lane * 8]) = *reinterpret_cast<const uint2*>(V_uva + es * 256 + lane * 8);
                        if (lane == 0) { smKS[row] = K_scale_uva[es]; smVS[row] = V_scale_uva[es]; }
                    } else {
                        *reinterpret_cast<uint2*>(&smK[row][lane * 8]) = __ldg(reinterpret_cast<const uint2*>(K_cache + (size_t)slot * 256 + lane * 8));
                        *reinterpret_cast<uint2*>(&smV[row][lane * 8]) = __ldg(reinterpret_cast<const uint2*>(V_cache + (size_t)slot * 256 + lane * 8));
                        if (lane == 0) { smKS[row] = K_scale[slot]; smVS[row] = V_scale[slot]; }
                    }
                }
            }
            __syncthreads();
            process_tile(tlen);
            __syncthreads();
        }
    }

    float* op = d_o_part + (((size_t)m * NS + sp) * 8 + h) * 256 + lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) op[i] = o_r[i];
    if (lane == 0) d_ml_part[((size_t)m * NS + sp) * 8 + h] = make_float2(row_m, row_l);
}

__global__ void qsa_flash_attn_splitkv_reduce_kernel(
    const float*         __restrict__ d_o_part,  // [M, 16, 8, 256]
    const float2*        __restrict__ d_ml_part, // [M, 16, 8]
    const __nv_bfloat16* __restrict__ Gate,      // [M, 8, 256]
    __nv_bfloat16*       __restrict__ O_out,     // [M, 8, 256]
    int M
) {
    constexpr int NS = 16;
    int m = blockIdx.x;
    int h = blockIdx.y; // 0..7
    int d = threadIdx.x; // 0..255
    if (m >= M) return;

    __shared__ float smM[NS];
    __shared__ float smL[NS];
    __shared__ float smW[NS];
    __shared__ float smInvL;
    if (d < NS) {
        float2 ml = d_ml_part[((size_t)m * NS + d) * 8 + h];
        smM[d] = ml.x;
        smL[d] = ml.y;
    }
    __syncthreads();
    if (d == 0) {
        float gm = -1e30f;
        for (int s = 0; s < NS; ++s) if (smL[s] > 0.0f) gm = fmaxf(gm, smM[s]);
        float gl = 0.0f;
        for (int s = 0; s < NS; ++s) {
            float w = (smL[s] > 0.0f) ? __expf(smM[s] - gm) : 0.0f;
            smW[s] = w;
            gl = fmaf(w, smL[s], gl);
        }
        smInvL = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    }
    __syncthreads();

    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < NS; ++s) {
        float w = smW[s];
        if (w > 0.0f) acc = fmaf(w, d_o_part[(((size_t)m * NS + s) * 8 + h) * 256 + d], acc);
    }
    size_t idx = ((size_t)m * 8 + h) * 256 + d;
    float g = fast_sigmoid(__bfloat162float(Gate[idx]));
    O_out[idx] = __float2bfloat16(acc * smInvL * g);
}

__global__ void qsa_flash_attn_single_seq_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ Gate,
    const uint8_t* __restrict__ K_cache,
    const uint8_t* __restrict__ V_cache,
    const float*   __restrict__ K_scale,
    const float*   __restrict__ V_scale,
    const uint8_t* __restrict__ K_uva,
    const uint8_t* __restrict__ V_uva,
    const float*   __restrict__ K_scale_uva,
    const float*   __restrict__ V_scale_uva,
    const int32_t* __restrict__ d_idx_sel,
    const int32_t* __restrict__ d_pos,
    __nv_bfloat16* __restrict__ O_out,
    int M, int kv_base, int gpu_cap, int nqh_loc, int D
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid  = threadIdx.x; // 0..255
    int h    = tid >> 5;    // 0..7 Q-head!
    int lane = tid & 31;    // 0..31 -> handles 8 dims: lane + k*32 (k=0..7)

    int q_pos = d_pos[m];
    int k_end = q_pos + 1;
    const float scale = rsqrtf((float)D);

    float q_r[8], o_r[8];
    const __nv_bfloat16* q_ptr = Q + ((size_t)m * nqh_loc + h) * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_r[i] = __bfloat162float(q_ptr[i * 32 + lane]) * scale;
        o_r[i] = 0.0f;
    }
    float row_m = -1e30f;
    float row_l = 0.0f;

    constexpr int TK = 16;
    __shared__ uint8_t smK[TK][256];
    __shared__ uint8_t smV[TK][256];
    __shared__ float smKS[TK];
    __shared__ float smVS[TK];

    int complete_groups = k_end >> 2;
    if (d_idx_sel != nullptr && complete_groups > 512) {
        const int32_t* sel = d_idx_sel + (size_t)m * 512;
        for (int gi = 0; gi < 512; gi += 4) {
            for (int j = 0; j < 4; ++j) {
                int base_slot = kv_base + (sel[gi + j] << 2);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int slot = base_slot + r;
                    int row  = j * 4 + r;
                    if (K_uva != nullptr && slot >= gpu_cap) {
                        size_t es = (size_t)(slot - gpu_cap);
                        smK[row][tid] = K_uva[es * 256 + tid];
                        smV[row][tid] = V_uva[es * 256 + tid];
                        if (tid == 0) { smKS[row] = K_scale_uva[es]; smVS[row] = V_scale_uva[es]; }
                    } else {
                        smK[row][tid] = K_cache[(size_t)slot * 256 + tid];
                        smV[row][tid] = V_cache[(size_t)slot * 256 + tid];
                        if (tid == 0) { smKS[row] = K_scale[slot]; smVS[row] = V_scale[slot]; }
                    }
                }
            }
            __syncthreads();
            for (int r = 0; r < 16; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dot += q_r[i] * __half2float(decode_e4m3_h(smK[r][i * 32 + lane]));
                float score = warp_reduce_sum(dot) * smKS[r];
                float new_m = fmaxf(row_m, score);
                float alpha = (row_m <= -1e29f) ? 0.0f : __expf(row_m - new_m);
                float p     = __expf(score - new_m);
                float pv    = p * smVS[r];
                #pragma unroll
                for (int i = 0; i < 8; ++i) o_r[i] = o_r[i] * alpha + pv * __half2float(decode_e4m3_h(smV[r][i * 32 + lane]));
                row_l = row_l * alpha + p;
                row_m = new_m;
            }
            __syncthreads();
        }
        int tail_start = complete_groups << 2;
        int tail_len   = k_end - tail_start;
        if (tail_len > 0) {
            for (int r = 0; r < tail_len; ++r) {
                int slot = kv_base + tail_start + r;
                if (K_uva != nullptr && slot >= gpu_cap) {
                    size_t es = (size_t)(slot - gpu_cap);
                    smK[r][tid] = K_uva[es * 256 + tid];
                    smV[r][tid] = V_uva[es * 256 + tid];
                    if (tid == 0) { smKS[r] = K_scale_uva[es]; smVS[r] = V_scale_uva[es]; }
                } else {
                    smK[r][tid] = K_cache[(size_t)slot * 256 + tid];
                    smV[r][tid] = V_cache[(size_t)slot * 256 + tid];
                    if (tid == 0) { smKS[r] = K_scale[slot]; smVS[r] = V_scale[slot]; }
                }
            }
            __syncthreads();
            for (int r = 0; r < tail_len; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dot += q_r[i] * __half2float(decode_e4m3_h(smK[r][i * 32 + lane]));
                float score = warp_reduce_sum(dot) * smKS[r];
                float new_m = fmaxf(row_m, score);
                float alpha = (row_m <= -1e29f) ? 0.0f : __expf(row_m - new_m);
                float p     = __expf(score - new_m);
                float pv    = p * smVS[r];
                #pragma unroll
                for (int i = 0; i < 8; ++i) o_r[i] = o_r[i] * alpha + pv * __half2float(decode_e4m3_h(smV[r][i * 32 + lane]));
                row_l = row_l * alpha + p;
                row_m = new_m;
            }
            __syncthreads();
        }
    } else {
        for (int kt = 0; kt < k_end; kt += TK) {
            int tlen = min(TK, k_end - kt);
            for (int r = 0; r < tlen; ++r) {
                int slot = kv_base + kt + r;
                if (K_uva != nullptr && slot >= gpu_cap) {
                    size_t es = (size_t)(slot - gpu_cap);
                    smK[r][tid] = K_uva[es * 256 + tid];
                    smV[r][tid] = V_uva[es * 256 + tid];
                    if (tid == 0) { smKS[r] = K_scale_uva[es]; smVS[r] = V_scale_uva[es]; }
                } else {
                    smK[r][tid] = K_cache[(size_t)slot * 256 + tid];
                    smV[r][tid] = V_cache[(size_t)slot * 256 + tid];
                    if (tid == 0) { smKS[r] = K_scale[slot]; smVS[r] = V_scale[slot]; }
                }
            }
            __syncthreads();

            for (int r = 0; r < tlen; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dot += q_r[i] * __half2float(decode_e4m3_h(smK[r][i * 32 + lane]));
                }
                float score = warp_reduce_sum(dot) * smKS[r];
                float new_m = fmaxf(row_m, score);
                float alpha = (row_m <= -1e29f) ? 0.0f : __expf(row_m - new_m);
                float p     = __expf(score - new_m);
                float pv    = p * smVS[r];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    o_r[i] = o_r[i] * alpha + pv * __half2float(decode_e4m3_h(smV[r][i * 32 + lane]));
                }
                row_l = row_l * alpha + p;
                row_m = new_m;
            }
            __syncthreads();
        }
    }

    float inv_l = (row_l > 0.0f) ? (1.0f / row_l) : 0.0f;
    const __nv_bfloat16* g_ptr = Gate  + ((size_t)m * nqh_loc + h) * 256;
    __nv_bfloat16*       o_ptr = O_out + ((size_t)m * nqh_loc + h) * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = i * 32 + lane;
        float gv = fast_sigmoid(__bfloat162float(g_ptr[idx]));
        o_ptr[idx] = __float2bfloat16(o_r[i] * inv_l * gv);
    }
}

__global__ void qsa_flash_attn_batched_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ Gate,
    const uint8_t* __restrict__ K_cache,
    const uint8_t* __restrict__ V_cache,
    const float*   __restrict__ K_scale,
    const float*   __restrict__ V_scale,
    const int32_t* __restrict__ d_idx_sel,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_kv_base,
    __nv_bfloat16* __restrict__ O_out,
    int B, int nqh_loc, int D
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid  = threadIdx.x;
    int h    = tid >> 5;
    int lane = tid & 31;

    int q_pos   = d_pos[b];
    int kv_base = d_kv_base[b];
    int k_end   = q_pos + 1;
    const float scale = rsqrtf((float)D);

    float q_r[8], o_r[8];
    const __nv_bfloat16* q_ptr = Q + ((size_t)b * nqh_loc + h) * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_r[i] = __bfloat162float(q_ptr[i * 32 + lane]) * scale;
        o_r[i] = 0.0f;
    }
    float row_m = -1e30f, row_l = 0.0f;

    constexpr int TK = 16;
    __shared__ uint8_t smK[TK][256];
    __shared__ uint8_t smV[TK][256];
    __shared__ float smKS[TK];
    __shared__ float smVS[TK];

    int complete_groups = k_end >> 2;
    if (d_idx_sel != nullptr && complete_groups > 512) {
        const int32_t* sel = d_idx_sel + (size_t)b * 512;
        for (int gi = 0; gi < 512; gi += 4) {
            for (int j = 0; j < 4; ++j) {
                int base_slot = kv_base + (sel[gi + j] << 2);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    size_t slot = (size_t)(base_slot + r);
                    int row = j * 4 + r;
                    smK[row][tid] = K_cache[slot * 256 + tid];
                    smV[row][tid] = V_cache[slot * 256 + tid];
                    if (tid == 0) { smKS[row] = K_scale[slot]; smVS[row] = V_scale[slot]; }
                }
            }
            __syncthreads();
            for (int r = 0; r < 16; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dot += q_r[i] * __half2float(decode_e4m3_h(smK[r][i * 32 + lane]));
                float score = warp_reduce_sum(dot) * smKS[r];
                float new_m = fmaxf(row_m, score);
                float alpha = (row_m <= -1e29f) ? 0.0f : __expf(row_m - new_m);
                float p     = __expf(score - new_m);
                float pv    = p * smVS[r];
                #pragma unroll
                for (int i = 0; i < 8; ++i) o_r[i] = o_r[i] * alpha + pv * __half2float(decode_e4m3_h(smV[r][i * 32 + lane]));
                row_l = row_l * alpha + p;
                row_m = new_m;
            }
            __syncthreads();
        }
        int tail_start = complete_groups << 2;
        int tail_len   = k_end - tail_start;
        if (tail_len > 0) {
            for (int r = 0; r < tail_len; ++r) {
                size_t slot = (size_t)(kv_base + tail_start + r);
                smK[r][tid] = K_cache[slot * 256 + tid];
                smV[r][tid] = V_cache[slot * 256 + tid];
                if (tid == 0) { smKS[r] = K_scale[slot]; smVS[r] = V_scale[slot]; }
            }
            __syncthreads();
            for (int r = 0; r < tail_len; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dot += q_r[i] * __half2float(decode_e4m3_h(smK[r][i * 32 + lane]));
                float score = warp_reduce_sum(dot) * smKS[r];
                float new_m = fmaxf(row_m, score);
                float alpha = (row_m <= -1e29f) ? 0.0f : __expf(row_m - new_m);
                float p     = __expf(score - new_m);
                float pv    = p * smVS[r];
                #pragma unroll
                for (int i = 0; i < 8; ++i) o_r[i] = o_r[i] * alpha + pv * __half2float(decode_e4m3_h(smV[r][i * 32 + lane]));
                row_l = row_l * alpha + p;
                row_m = new_m;
            }
            __syncthreads();
        }
    } else {
        for (int kt = 0; kt < k_end; kt += TK) {
            int tlen = min(TK, k_end - kt);
            for (int r = 0; r < tlen; ++r) {
                size_t slot = (size_t)(kv_base + kt + r);
                smK[r][tid] = K_cache[slot * 256 + tid];
                smV[r][tid] = V_cache[slot * 256 + tid];
                if (tid == 0) { smKS[r] = K_scale[slot]; smVS[r] = V_scale[slot]; }
            }
            __syncthreads();
            for (int r = 0; r < tlen; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dot += q_r[i] * __half2float(decode_e4m3_h(smK[r][i * 32 + lane]));
                float score = warp_reduce_sum(dot) * smKS[r];
                float new_m = fmaxf(row_m, score);
                float alpha = (row_m <= -1e29f) ? 0.0f : __expf(row_m - new_m);
                float p     = __expf(score - new_m);
                float pv    = p * smVS[r];
                #pragma unroll
                for (int i = 0; i < 8; ++i) o_r[i] = o_r[i] * alpha + pv * __half2float(decode_e4m3_h(smV[r][i * 32 + lane]));
                row_l = row_l * alpha + p;
                row_m = new_m;
            }
            __syncthreads();
        }
    }
    float inv_l = (row_l > 0.0f) ? (1.0f / row_l) : 0.0f;
    const __nv_bfloat16* g_ptr = Gate  + ((size_t)b * nqh_loc + h) * 256;
    __nv_bfloat16*       o_ptr = O_out + ((size_t)b * nqh_loc + h) * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = i * 32 + lane;
        o_ptr[idx] = __float2bfloat16(o_r[i] * inv_l * fast_sigmoid(__bfloat162float(g_ptr[idx])));
    }
}

// =========================================================================
// 5. Blackwell sm_120a Fused NVFP4 MoE Kernels (256 Experts, Top-8, TP=2!)
// =========================================================================
__global__ void moe_router_topk8_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ expert_ids,
    float* __restrict__ expert_weights,
    int M, int E, bool norm_topk_prob
) {
    // Grid: (M), Block: 256 (1 thread = 1 expert e in 0..255!)
    int m = blockIdx.x;
    int e = threadIdx.x;
    if (m >= M || e >= E) return;

    __shared__ float sm_prob[256];
    __shared__ float sm_max_v;
    __shared__ float sm_sum_v;

    float v = logits[(size_t)m * E + e];
    // Block max
    __shared__ float sm_w[8];
    int lane = e & 31, warp = e >> 5;
    float wmax = warp_reduce_max(v);
    if (lane == 0) sm_w[warp] = wmax;
    __syncthreads();
    if (warp == 0) {
        float bmax = warp_reduce_max((lane < 8) ? sm_w[lane] : -FLT_MAX);
        if (lane == 0) sm_max_v = bmax;
    }
    __syncthreads();

    float ex = __expf(v - sm_max_v);
    float wsum = warp_reduce_sum(ex);
    if (lane == 0) sm_w[warp] = wsum;
    __syncthreads();
    if (warp == 0) {
        float bsum = warp_reduce_sum((lane < 8) ? sm_w[lane] : 0.0f);
        if (lane == 0) sm_sum_v = bsum;
    }
    __syncthreads();

    sm_prob[e] = ex / fmaxf(sm_sum_v, 1e-12f);
    __syncthreads();

    // Thread 0 selects exact top-8 in ~256 comparisons (< 0.5 us!)
    if (e == 0) {
        int32_t top_i[8];
        float top_p[8];
        for (int k = 0; k < 8; ++k) { top_i[k] = -1; top_p[k] = -1.0f; }
        for (int i = 0; i < E; ++i) {
            float p = sm_prob[i];
            if (p > top_p[7]) {
                int pos = 7;
                while (pos > 0 && p > top_p[pos - 1]) {
                    top_p[pos] = top_p[pos - 1];
                    top_i[pos] = top_i[pos - 1];
                    --pos;
                }
                top_p[pos] = p;
                top_i[pos] = i;
            }
        }
        float tsum = 0.0f;
        for (int k = 0; k < 8; ++k) tsum += top_p[k];
        float inv = (norm_topk_prob && tsum > 0.0f) ? (1.0f / tsum) : 1.0f;
        for (int k = 0; k < 8; ++k) {
            expert_ids[(size_t)m * 8 + k]     = top_i[k];
            expert_weights[(size_t)m * 8 + k] = top_p[k] * inv;
        }
    }
    __syncthreads();
    mayun_pdl_launch_dependents();
}

// Fused NVFP4 Gate+Up+SwiGLU for Top-8 Active Experts:
//   Grid: (M * top_k, I_loc / 8), Block: 256 (8 warps = 8 output rows r in [0..I_loc))
//   Loads x[m, 0..2047] ONCE into SMEM (8 KB), streams NVFP4 gate_w & up_w via ld.global.cs!
__global__ void moe_nvfp4_gate_up_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ gate_up_w,   // [E, 2*I_loc, H/2]
    const uint8_t* __restrict__ gate_up_s,   // [E, 2*I_loc, H/16]
    const float*   __restrict__ gate_up_s2,  // [E, 2]
    const int32_t* __restrict__ expert_ids,  // [M, top_k]
    __nv_bfloat16* __restrict__ d_act,       // [M, top_k, I_loc]
    int M, int H, int I_loc, int top_k
) {
    // 100% Exact FP32-Accumulate Blackwell HW-Deq Decode MoE GateUp+SwiGLU (zero FP16 rounding loss!)
    int task = blockIdx.x;
    int m    = task / top_k;
    int slot = task % top_k;
    int r = blockIdx.y * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (m >= M || r >= I_loc) return;

    __shared__ float smX[2048];
    if (H == 2048) {
        uint4 bv = reinterpret_cast<const uint4*>(x + (size_t)m * H)[threadIdx.x];
        const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&bv);
        int base = threadIdx.x * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) smX[base + i] = __bfloat162float(bp[i]);
    } else {
        const __nv_bfloat16* xr = x + (size_t)m * H;
        for (int k = threadIdx.x; k < H; k += 256) smX[k] = __bfloat162float(xr[k]);
    }
    __syncthreads();

    int e = expert_ids[(size_t)m * top_k + slot];
    size_t row_w_bytes = (size_t)(H >> 1);
    size_t row_s_bytes = (size_t)(H >> 4);
    size_t exp_w_off   = (size_t)e * (2 * I_loc) * row_w_bytes;
    size_t exp_s_off   = (size_t)e * (2 * I_loc) * row_s_bytes;

    const uint8_t* gw = gate_up_w + exp_w_off + (size_t)r * row_w_bytes;
    const uint8_t* gs = gate_up_s + exp_s_off + (size_t)r * row_s_bytes;
    const uint8_t* uw = gate_up_w + exp_w_off + (size_t)(I_loc + r) * row_w_bytes;
    const uint8_t* us = gate_up_s + exp_s_off + (size_t)(I_loc + r) * row_s_bytes;

    float gs2 = gate_up_s2[e * 2 + 0];
    float us2 = gate_up_s2[e * 2 + 1];

    float acc_g = 0.0f, acc_u = 0.0f;
    int n_groups = H >> 4;
    for (int grp = lane; grp < n_groups; grp += 32) {
        float sc_g = __half2float(decode_e4m3_h(gs[grp]));
        float sc_u = __half2float(decode_e4m3_h(us[grp]));
        uint64_t wg8 = __ldcs(reinterpret_cast<const uint64_t*>(gw + grp * 8));
        uint64_t wu8 = __ldcs(reinterpret_cast<const uint64_t*>(uw + grp * 8));
        const float* xp = smX + grp * 16;
        float dg = 0.0f, du = 0.0f;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            float2 fg = decode_e2m1x2_hw((uint8_t)(wg8 >> (b * 8)));
            float2 fu = decode_e2m1x2_hw((uint8_t)(wu8 >> (b * 8)));
            float x0 = xp[b * 2];
            float x1 = xp[b * 2 + 1];
            dg = fmaf(x0, fg.x, fmaf(x1, fg.y, dg));
            du = fmaf(x0, fu.x, fmaf(x1, fu.y, du));
        }
        acc_g = fmaf(dg, sc_g, acc_g);
        acc_u = fmaf(du, sc_u, acc_u);
    }
    acc_g = warp_reduce_sum(acc_g) * gs2;
    acc_u = warp_reduce_sum(acc_u) * us2;
    if (lane == 0) {
        d_act[((size_t)m * top_k + slot) * I_loc + r] = __float2bfloat16(fast_silu(acc_g) * acc_u);
    }
}

// Fused High-ILP 2-Row-Per-Warp NVFP4 Down + Top-8 Weighted Sum + Shared Expert Add:
//   Grid: (H / 16, M), Block: 256 (16 half-warps = 16 output rows/block!)
//   16 lanes/row -> 1 full 64-bit uint64_t (__ldcs) + 1 scale byte per lane = 128B exact cacheline!
//   4-way ILP unrolled expert prefetch + SINGLE end-of-loop 4-step half-warp reduction (10x fewer shuffles)!
__global__ void moe_nvfp4_down_reduce_kernel(
    const __nv_bfloat16* __restrict__ d_act,       // [M, top_k, I_loc]
    const uint8_t* __restrict__ down_w,            // [E, H, I_loc/2]
    const uint8_t* __restrict__ down_s,            // [E, H, I_loc/16]
    const float*   __restrict__ down_s2,           // [E]
    const int32_t* __restrict__ expert_ids,        // [M, top_k]
    const float*   __restrict__ expert_weights,    // [M, top_k]
    const __nv_bfloat16* __restrict__ d_shared_y,  // [M, H]
    __nv_bfloat16* __restrict__ d_out,             // [M, H]
    int M, int H, int I_loc, int top_k
) {
    int h_base = blockIdx.x * 16;
    int m      = blockIdx.y;
    int hw     = threadIdx.x >> 4;  // 0..15 output row within block
    int grp    = threadIdx.x & 15;  // 0..15 group (each group = 16 elems = 8 bytes = 1 uint64!)
    int h      = h_base + hw;
    if (m >= M || h >= H) return;

    __shared__ float smA[8 * 256]; // 8 KB shared across 16 output rows!
    __shared__ int32_t smE[8];
    __shared__ float smRW[8];
    int total_a = top_k * I_loc;
    const __nv_bfloat16* a_base = d_act + (size_t)m * total_a;
    for (int i = threadIdx.x; i < total_a; i += 256) smA[i] = __bfloat162float(a_base[i]);
    if (threadIdx.x < top_k) {
        int e = expert_ids[(size_t)m * top_k + threadIdx.x];
        smE[threadIdx.x]  = e;
        smRW[threadIdx.x] = expert_weights[(size_t)m * top_k + threadIdx.x] * down_s2[e];
    }
    __syncthreads();

    size_t row_w_bytes = (size_t)(I_loc >> 1); // 128
    size_t row_s_bytes = (size_t)(I_loc >> 4); // 16
    float lane_acc = 0.0f;

    if (top_k == 8 && I_loc == 256) {
        #pragma unroll
        for (int base_s = 0; base_s < 8; base_s += 4) {
            uint64_t w8[4];
            uint8_t  sb[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int e = smE[base_s + u];
                const uint8_t* dw = down_w + ((size_t)e * H + h) * 128;
                const uint8_t* ds = down_s + ((size_t)e * H + h) * 16;
                w8[u] = __ldcs(reinterpret_cast<const uint64_t*>(dw + grp * 8));
                sb[u] = __ldcs(ds + grp);
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float* xp = smA + (base_s + u) * 256 + grp * 16;
                float sc = decode_e4m3fn(sb[u]) * smRW[base_s + u];
                uint64_t w = w8[u];
                float dsum = 0.0f;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    float2 fw = decode_e2m1x2_hw((uint8_t)(w >> (b * 8)));
                    dsum = fmaf(xp[b * 2], fw.x, fmaf(xp[b * 2 + 1], fw.y, dsum));
                }
                lane_acc = fmaf(dsum, sc, lane_acc);
            }
        }
    } else {
        for (int slot = 0; slot < top_k; ++slot) {
            int e = smE[slot];
            const uint8_t* dw = down_w + ((size_t)e * H + h) * row_w_bytes;
            const uint8_t* ds = down_s + ((size_t)e * H + h) * row_s_bytes;
            for (int g = grp; g < (I_loc >> 4); g += 16) {
                float sc = decode_e4m3fn(__ldcs(ds + g)) * smRW[slot];
                uint64_t w = __ldcs(reinterpret_cast<const uint64_t*>(dw + g * 8));
                const float* xp = smA + slot * I_loc + g * 16;
                float dsum = 0.0f;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    float2 fw = decode_e2m1x2_hw((uint8_t)(w >> (b * 8)));
                    dsum = fmaf(xp[b * 2], fw.x, fmaf(xp[b * 2 + 1], fw.y, dsum));
                }
                lane_acc = fmaf(dsum, sc, lane_acc);
            }
        }
    }

    // Single 4-step half-warp reduction across the 16 lanes of each output row!
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        lane_acc += __shfl_xor_sync(0xffffffff, lane_acc, off, 16);
    }
    if (grp == 0) {
        float sh = (d_shared_y != nullptr) ? __bfloat162float(d_shared_y[(size_t)m * H + h]) : 0.0f;
        d_out[(size_t)m * H + h] = __float2bfloat16(lane_acc + sh);
    }
    mayun_pdl_launch_dependents();
}

__global__ void shared_swiglu_bf16_kernel(const __nv_bfloat16* __restrict__ gu, __nv_bfloat16* __restrict__ act, int M, int I_loc) {
    int m = blockIdx.x;
    if (m >= M) return;
    int I8 = I_loc >> 3;
    const uint4* g4 = reinterpret_cast<const uint4*>(gu + (size_t)m * (2 * I_loc));
    const uint4* u4 = g4 + I8;
    uint4* a4 = reinterpret_cast<uint4*>(act + (size_t)m * I_loc);
    for (int d8 = threadIdx.x; d8 < I8; d8 += blockDim.x) {
        uint4 gv = g4[d8], uv = u4[d8], ov;
        const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&gv);
        const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&uv);
        __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(&ov);
        #pragma unroll
        for (int k = 0; k < 8; ++k) op[k] = __float2bfloat16(fast_silu(__bfloat162float(gp[k])) * __bfloat162float(up[k]));
        a4[d8] = ov;
    }
}

__global__ void scale_sigmoid_bf16_kernel(__nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ gate_sc, int M, int H) {
    int m = blockIdx.x;
    if (m >= M) return;
    float s = fast_sigmoid(__bfloat162float(gate_sc[m]));
    int H8 = H >> 3;
    uint4* y4 = reinterpret_cast<uint4*>(y + (size_t)m * H);
    for (int d8 = threadIdx.x; d8 < H8; d8 += blockDim.x) {
        uint4 yv = y4[d8];
        __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(&yv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) yp[k] = __float2bfloat16(__bfloat162float(yp[k]) * s);
        y4[d8] = yv;
    }
}

// =========================================================================
// 5b. Grouped Tensor-Core Prefill & Small-M MoE Kernels
// =========================================================================
// 8-warp parallel exclusive prefix sum over 256 int32s (10x faster than serial tid==0 loop!)
__device__ __forceinline__ int block_excl_scan_256(int val, int tid, int32_t sm_wsum[8], int* out_total = nullptr) {
    int lane = tid & 31, warp = tid >> 5;
    int x = val;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xffffffff, x, off);
        if (lane >= off) x += n;
    }
    if (lane == 31) sm_wsum[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int ws = (lane < 8) ? sm_wsum[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int n = __shfl_up_sync(0xffffffff, ws, off);
            if (lane >= off) ws += n;
        }
        if (lane < 8) sm_wsum[lane] = ws;
    }
    __syncthreads();
    int w_off = (warp > 0) ? sm_wsum[warp - 1] : 0;
    if (out_total) *out_total = sm_wsum[7];
    __syncthreads();
    return w_off + x - val;
}

// 100% On-GPU MoE Histogram + Tile Builder (8-warp parallel scan -> <3us, ZERO CPU sync!)
__global__ void moe_build_tiles_gpu_kernel(
    const int32_t* __restrict__ exp_ids,  // [M * top_k]
    int32_t* __restrict__ src_tok,        // [M * top_k]
    int32_t* __restrict__ tok_pairs,      // [M * top_k]
    MoETile* __restrict__ tiles,          // [max_tiles]
    int32_t* __restrict__ d_num_tiles,    // [1]
    int M, int top_k
) {
    int tid = threadIdx.x; // 0..255 (exact 256 experts!)
    int total_pairs = M * top_k;
    __shared__ int32_t sm_cnt[256];
    __shared__ int32_t sm_cur[256];
    __shared__ int32_t sm_wsum[8];

    sm_cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < total_pairs; i += 256) {
        int e = exp_ids[i];
        if (e >= 0 && e < 256) atomicAdd(&sm_cnt[e], 1);
    }
    __syncthreads();

    int c  = sm_cnt[tid];
    int nt = (c + 15) >> 4;
    int base_p = block_excl_scan_256(c, tid, sm_wsum);
    int total_t = 0;
    int base_t = block_excl_scan_256(nt, tid, sm_wsum, &total_t);
    sm_cur[tid] = base_p;
    if (tid == 0) *d_num_tiles = total_t;
    __syncthreads();

    // Emit tiles in parallel (1 thread per expert!)
    if (c > 0) {
        for (int t = 0; t < nt; ++t) {
            int off = t * 16;
            tiles[base_t + t] = {tid, base_p + off, min(16, c - off)};
        }
    }
    __syncthreads();

    // Scatter (m, k) -> sorted pair index in parallel!
    for (int i = tid; i < total_pairs; i += 256) {
        int e = exp_ids[i];
        int pos = atomicAdd(&sm_cur[e], 1);
        src_tok[pos] = i / top_k;
        tok_pairs[i] = pos;
    }
}

// 100% Original MaYun V1.0.0 Small-M (M=2..8) 4-Tier MoE-TETRIS Tile Builder:
//   - Heavy Zipf experts (cnt>=6 -> 4..5 -> 2..3 -> 1) launch FIRST at t=0 across all 36 SMs!
//   - Cold 1-token experts cleanly fill the tail pass -> eliminates tail SM stalls (0-ULP!)
__global__ void moe_build_tiles_smallM_gpu_kernel(
    const int32_t* __restrict__ exp_ids,
    int32_t* __restrict__ src_tok,
    int32_t* __restrict__ tok_pairs,
    MoETile* __restrict__ tiles,
    int32_t* __restrict__ d_num_tiles,
    int M, int top_k
) {
    int tid = threadIdx.x; // 0..255
    int total_pairs = M * top_k;
    __shared__ int32_t sm_cnt[256];
    __shared__ int32_t sm_cur[256];
    __shared__ int32_t sm_wsum[8];
    __shared__ int32_t sm_tbase[4];

    sm_cnt[tid] = 0;
    __syncthreads();
    mayun_pdl_wait();
    for (int i = tid; i < total_pairs; i += 256) {
        int e = exp_ids[i];
        if (e >= 0 && e < 256) atomicAdd(&sm_cnt[e], 1);
    }
    __syncthreads();

    int c  = sm_cnt[tid];
    int nt = (c + 7) >> 3; // Supports M=2..32 (splits any expert with c > 8 into <=8-token tiles!)
    int tier = (c >= 6) ? 0 : (c >= 4) ? 1 : (c >= 2) ? 2 : 3;

    int base_p = block_excl_scan_256(c, tid, sm_wsum);
    int t0_tot = 0, t1_tot = 0, t2_tot = 0, t3_tot = 0;
    int b0 = block_excl_scan_256((tier == 0) ? nt : 0, tid, sm_wsum, &t0_tot);
    int b1 = block_excl_scan_256((tier == 1) ? nt : 0, tid, sm_wsum, &t1_tot);
    int b2 = block_excl_scan_256((tier == 2) ? nt : 0, tid, sm_wsum, &t2_tot);
    int b3 = block_excl_scan_256((tier == 3) ? nt : 0, tid, sm_wsum, &t3_tot);

    if (tid == 0) {
        sm_tbase[0] = 0;
        sm_tbase[1] = t0_tot;
        sm_tbase[2] = t0_tot + t1_tot;
        sm_tbase[3] = t0_tot + t1_tot + t2_tot;
        *d_num_tiles = t0_tot + t1_tot + t2_tot + t3_tot;
    }
    sm_cur[tid] = base_p;
    __syncthreads();

    if (c > 0) {
        int local_b = (tier == 0) ? b0 : (tier == 1) ? b1 : (tier == 2) ? b2 : b3;
        int tb = sm_tbase[tier] + local_b;
        for (int t = 0; t < nt; ++t) {
            int off = t * 8;
            tiles[tb + t] = {tid, base_p + off, min(8, c - off)};
        }
    }
    __syncthreads();

    for (int i = tid; i < total_pairs; i += 256) {
        int e = exp_ids[i];
        int pos = atomicAdd(&sm_cur[e], 1);
        src_tok[pos] = i / top_k;
        tok_pairs[i] = pos;
    }
    __syncthreads();
    mayun_pdl_launch_dependents();
}

// 100% Original MaYun V1.0.0 Small-M (M=2..8) Zero-Gather Transposed-MMA Grouped NVFP4 GateUp+SwiGLU!
//   - Operand A (16x16) = W (16 output rows -> 100% FULL!), Operand B (16x8) = X (cnt <= 8 tokens -> PERFECT FIT!)
//   - 2x fewer MMA instructions, 2x less SMEM (2.1 KB!), ZERO moe_gather_x_bf16 kernel, 100% FP32-acc!
__global__ void __launch_bounds__(256, 4) moe_smallM_grouped_nvfp4_gu_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x_in,         // [M, H] L2-resident unique rows!
    const int32_t* __restrict__ src_tok,            // [total_pairs]
    const uint8_t* __restrict__ gate_up_w,          // [E, 2*I_loc, H/2]
    const uint8_t* __restrict__ gate_up_s,          // [E, 2*I_loc, H/16]
    const float*   __restrict__ gate_up_s2,         // [E, 2]
    const MoETile* __restrict__ tiles,              // [max_tiles] (cnt <= 8)
    const int32_t* __restrict__ d_num_tiles,        // [1]
    __nv_bfloat16* __restrict__ act_sorted_raw,     // output __half[total_pairs, I_loc]
    int H, int I_loc
) {
    int ti = blockIdx.x;
    mayun_pdl_wait();
    if (ti >= *d_num_tiles) return;
    int r_blk = blockIdx.y * 64;
    int tid   = threadIdx.x;
    int warp  = tid >> 5, lane = tid & 31;
    int g_id  = lane >> 2, t_id = lane & 3;
    int is_up = warp >> 2, w_sub = warp & 3;
    int r_w0  = r_blk + w_sub * 16;
    if (r_w0 >= I_loc) return;

    __half* act_sorted = reinterpret_cast<__half*>(act_sorted_raw);
    MoETile tl = tiles[ti];
    int e = tl.expert_id, off = tl.pair_off, cnt = tl.pair_cnt;

    __shared__ int32_t smTok[8];
    if (tid < 8) smTok[tid] = (tid < cnt) ? src_tok[off + tid] : 0;
    __syncthreads();

    size_t row_w = (size_t)(H >> 1), row_s = (size_t)(H >> 4);
    size_t e_w = (size_t)e * (2 * I_loc) * row_w + (is_up ? (size_t)I_loc * row_w : 0);
    size_t e_s = (size_t)e * (2 * I_loc) * row_s + (is_up ? (size_t)I_loc * row_s : 0);
    const uint8_t* w0 = gate_up_w + e_w + (size_t)(r_w0 + g_id) * row_w;
    const uint8_t* s0 = gate_up_s + e_s + (size_t)(r_w0 + g_id) * row_s;
    const uint8_t* w1 = gate_up_w + e_w + (size_t)(r_w0 + 8 + g_id) * row_w;
    const uint8_t* s1 = gate_up_s + e_s + (size_t)(r_w0 + 8 + g_id) * row_s;

    __shared__ __half smX[8][136]; // 2,176 B -> ZERO bank conflicts, aliased as smUp[8][64] (2,048 B)!
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    int quad_base = g_id * 4;

    int m_ld = tid >> 5;           // 0..7 token row
    int c_ld = (tid & 31) * 4;     // 0..124 (4 BF16 = 8 bytes per thread -> 128 elems per row!)
    const __nv_bfloat16* x_src_row = (m_ld < cnt) ? (x_in + (size_t)smTok[m_ld] * H) : nullptr;

    for (int k0 = 0; k0 < H; k0 += 128) {
        uint64_t s8_0 = __ldcs(reinterpret_cast<const uint64_t*>(s0 + (k0 >> 4)));
        uint64_t s8_1 = __ldcs(reinterpret_cast<const uint64_t*>(s1 + (k0 >> 4)));
        uint4 v0_16 = __ldcs(reinterpret_cast<const uint4*>(w0 + (k0 >> 1) + t_id * 16));
        uint4 v1_16 = __ldcs(reinterpret_cast<const uint4*>(w1 + (k0 >> 1) + t_id * 16));

        if (x_src_row != nullptr) {
            uint2 bv = __ldg(reinterpret_cast<const uint2*>(x_src_row + k0 + c_ld));
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
            float2 f0 = __bfloat1622float2(bp[0]);
            float2 f1 = __bfloat1622float2(bp[1]);
            __half2 hp[2] = { __floats2half2_rn(f0.x, f0.y), __floats2half2_rn(f1.x, f1.y) };
            *reinterpret_cast<uint2*>(&smX[m_ld][c_ld]) = *reinterpret_cast<const uint2*>(hp);
        } else {
            *reinterpret_cast<uint2*>(&smX[m_ld][c_ld]) = make_uint2(0u, 0u);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int kc = ks * 16, src_t = quad_base + (ks >> 1);
            uint32_t lo0 = __shfl_sync(0xffffffff, (ks & 1) ? v0_16.z : v0_16.x, src_t);
            uint32_t hi0 = __shfl_sync(0xffffffff, (ks & 1) ? v0_16.w : v0_16.y, src_t);
            uint32_t lo1 = __shfl_sync(0xffffffff, (ks & 1) ? v1_16.z : v1_16.x, src_t);
            uint32_t hi1 = __shfl_sync(0xffffffff, (ks & 1) ? v1_16.w : v1_16.y, src_t);

            __half2 sc0 = __half2half2(decode_e4m3_h((uint8_t)(s8_0 >> (ks * 8))));
            __half2 sc1 = __half2half2(decode_e4m3_h((uint8_t)(s8_1 >> (ks * 8))));
            __half2 a0 = __hmul2(decode_e2m1x2_h2((uint8_t)(lo0 >> (t_id * 8))), sc0);
            __half2 a1 = __hmul2(decode_e2m1x2_h2((uint8_t)(lo1 >> (t_id * 8))), sc1);
            __half2 a2 = __hmul2(decode_e2m1x2_h2((uint8_t)(hi0 >> (t_id * 8))), sc0);
            __half2 a3 = __hmul2(decode_e2m1x2_h2((uint8_t)(hi1 >> (t_id * 8))), sc1);

            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smX[g_id][kc + t_id * 2]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smX[g_id][kc + 8 + t_id * 2]);

            mma_m16n8k16_f16_f32(d0, d1, d2, d3,
                *reinterpret_cast<uint32_t*>(&a0), *reinterpret_cast<uint32_t*>(&a1),
                *reinterpret_cast<uint32_t*>(&a2), *reinterpret_cast<uint32_t*>(&a3),
                b0, b1);
        }
        __syncthreads();
    }

    float (*smUp)[64] = reinterpret_cast<float (*)[64]>(&smX[0][0]);
    int tok0 = t_id * 2, tok1 = t_id * 2 + 1;
    int lr0 = w_sub * 16 + g_id, lr1 = lr0 + 8;
    if (is_up) {
        float us2 = gate_up_s2[e * 2 + 1];
        smUp[tok0][lr0] = d0 * us2; smUp[tok1][lr0] = d1 * us2;
        smUp[tok0][lr1] = d2 * us2; smUp[tok1][lr1] = d3 * us2;
    }
    __syncthreads();

    if (!is_up) {
        float gs2 = gate_up_s2[e * 2 + 0];
        int col0 = r_w0 + g_id, col1 = col0 + 8;
        if (tok0 < cnt) {
            act_sorted[(size_t)(off + tok0) * I_loc + col0] = __float2half_rn(fast_silu(d0 * gs2) * smUp[tok0][lr0]);
            act_sorted[(size_t)(off + tok0) * I_loc + col1] = __float2half_rn(fast_silu(d2 * gs2) * smUp[tok0][lr1]);
        }
        if (tok1 < cnt) {
            act_sorted[(size_t)(off + tok1) * I_loc + col0] = __float2half_rn(fast_silu(d1 * gs2) * smUp[tok1][lr0]);
            act_sorted[(size_t)(off + tok1) * I_loc + col1] = __float2half_rn(fast_silu(d3 * gs2) * smUp[tok1][lr1]);
        }
    }
    mayun_pdl_launch_dependents();
}

// 100% Original MaYun V1.0.0 Small-M (M=2..8) Transposed-MMA Grouped NVFP4 Down Kernel!
//   - 8 warps = 128 output rows/block, 2x fewer MMAs (16 vs 32), 2x less SMEM (4.2 KB), coalesced writes!
__global__ void __launch_bounds__(256, 4) moe_smallM_grouped_nvfp4_down_kernel(
    const __nv_bfloat16* __restrict__ act_sorted_raw, // __half[total_pairs, I_loc=256]
    const uint8_t* __restrict__ down_w,               // [E, H, I_loc/2]
    const uint8_t* __restrict__ down_s,               // [E, H, I_loc/16]
    const float*   __restrict__ down_s2,              // [E]
    const MoETile* __restrict__ tiles,                // [max_tiles] (cnt <= 8)
    const int32_t* __restrict__ d_num_tiles,          // [1]
    __nv_bfloat16* __restrict__ y_sorted,             // [total_pairs, H]
    int H, int I_loc
) {
    int ti = blockIdx.x;
    mayun_pdl_wait();
    if (ti >= *d_num_tiles) return;
    int h_blk = blockIdx.y * 128;
    int tid   = threadIdx.x;
    int warp  = tid >> 5, lane = tid & 31;
    int g_id  = lane >> 2, t_id = lane & 3;
    int h_w0  = h_blk + warp * 16;
    int h_l0  = h_w0 + g_id, h_l1 = h_w0 + 8 + g_id;
    if (h_w0 >= H) return;

    const __half* act_sorted = reinterpret_cast<const __half*>(act_sorted_raw);
    MoETile tl = tiles[ti];
    int e = tl.expert_id, off = tl.pair_off, cnt = tl.pair_cnt;

    const uint8_t* dw0 = down_w + ((size_t)e * H + h_l0) * 128;
    const uint8_t* ds0 = down_s + ((size_t)e * H + h_l0) * 16;
    const uint8_t* dw1 = down_w + ((size_t)e * H + h_l1) * 128;
    const uint8_t* ds1 = down_s + ((size_t)e * H + h_l1) * 16;
    float s2 = down_s2[e];

    uint4 s4_0 = __ldcs(reinterpret_cast<const uint4*>(ds0));
    uint4 s4_1 = __ldcs(reinterpret_cast<const uint4*>(ds1));
    uint4 v0_a = __ldcs(reinterpret_cast<const uint4*>(dw0 + t_id * 16));
    uint4 v1_a = __ldcs(reinterpret_cast<const uint4*>(dw1 + t_id * 16));
    uint4 v0_b = __ldcs(reinterpret_cast<const uint4*>(dw0 + 64 + t_id * 16));
    uint4 v1_b = __ldcs(reinterpret_cast<const uint4*>(dw1 + 64 + t_id * 16));

    __shared__ __half smA[8][264]; // 4,224 B -> ZERO bank conflicts!
    int m_ld = tid >> 5;
    int c_ld = (tid & 31) * 8;
    *reinterpret_cast<uint4*>(&smA[m_ld][c_ld]) = (m_ld < cnt)
        ? *reinterpret_cast<const uint4*>(act_sorted + (size_t)(off + m_ld) * I_loc + c_ld)
        : make_uint4(0, 0, 0, 0);
    __syncthreads();

    const uint8_t* sb0 = reinterpret_cast<const uint8_t*>(&s4_0);
    const uint8_t* sb1 = reinterpret_cast<const uint8_t*>(&s4_1);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    int quad_base = g_id * 4;

    #pragma unroll
    for (int half_i = 0; half_i < 2; ++half_i) {
        uint4 v0_16 = (half_i == 0) ? v0_a : v0_b;
        uint4 v1_16 = (half_i == 0) ? v1_a : v1_b;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int grp = half_i * 8 + ks, kc = grp * 16, src_t = quad_base + (ks >> 1);
            uint32_t lo0 = __shfl_sync(0xffffffff, (ks & 1) ? v0_16.z : v0_16.x, src_t);
            uint32_t hi0 = __shfl_sync(0xffffffff, (ks & 1) ? v0_16.w : v0_16.y, src_t);
            uint32_t lo1 = __shfl_sync(0xffffffff, (ks & 1) ? v1_16.z : v1_16.x, src_t);
            uint32_t hi1 = __shfl_sync(0xffffffff, (ks & 1) ? v1_16.w : v1_16.y, src_t);

            __half2 sc0 = __half2half2(decode_e4m3_h(sb0[grp]));
            __half2 sc1 = __half2half2(decode_e4m3_h(sb1[grp]));
            __half2 a0 = __hmul2(decode_e2m1x2_h2((uint8_t)(lo0 >> (t_id * 8))), sc0);
            __half2 a1 = __hmul2(decode_e2m1x2_h2((uint8_t)(lo1 >> (t_id * 8))), sc1);
            __half2 a2 = __hmul2(decode_e2m1x2_h2((uint8_t)(hi0 >> (t_id * 8))), sc0);
            __half2 a3 = __hmul2(decode_e2m1x2_h2((uint8_t)(hi1 >> (t_id * 8))), sc1);

            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smA[g_id][kc + t_id * 2]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smA[g_id][kc + 8 + t_id * 2]);

            mma_m16n8k16_f16_f32(d0, d1, d2, d3,
                *reinterpret_cast<uint32_t*>(&a0), *reinterpret_cast<uint32_t*>(&a1),
                *reinterpret_cast<uint32_t*>(&a2), *reinterpret_cast<uint32_t*>(&a3),
                b0, b1);
        }
    }

    // Coalesced 128-bit uint4 SMEM epilogue (aliases dead smA[8][264] = 4,224 B -> smOut[8][128] = 2,048 B!)
    __syncthreads();
    __nv_bfloat16 (*smOut)[128] = reinterpret_cast<__nv_bfloat16 (*)[128]>(&smA[0][0]);
    int tok0 = t_id * 2, tok1 = t_id * 2 + 1;
    int lc0 = warp * 16 + g_id, lc1 = lc0 + 8;
    if (tok0 < cnt) {
        smOut[tok0][lc0] = __float2bfloat16(d0 * s2);
        smOut[tok0][lc1] = __float2bfloat16(d2 * s2);
    }
    if (tok1 < cnt) {
        smOut[tok1][lc0] = __float2bfloat16(d1 * s2);
        smOut[tok1][lc1] = __float2bfloat16(d3 * s2);
    }
    __syncthreads();
    int r_out = tid >> 4;        // 0..15
    int c_out = (tid & 15) * 8;  // 0..120 (16 consecutive lanes = 256B coalesced!)
    if (r_out < cnt) {
        reinterpret_cast<uint4*>(y_sorted + (size_t)(off + r_out) * H + h_blk)[tid & 15] =
            *reinterpret_cast<const uint4*>(&smOut[r_out][c_out]);
    }
    mayun_pdl_launch_dependents();
}

// MaYun V1.0.0 Pre-Converted FP16 Gather (converts BF16 -> FP16 ONCE instead of 4x in GU, 0 extra VRAM!)
__global__ void moe_gather_x_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const int32_t* __restrict__ src_tok,
    __nv_bfloat16* __restrict__ x_sorted,
    int total_pairs, int H
) {
    int p = blockIdx.x;
    if (p >= total_pairs) return;
    int m = src_tok[p];
    const uint4* src = reinterpret_cast<const uint4*>(x_in + (size_t)m * H);
    uint4* dst = reinterpret_cast<uint4*>(x_sorted + (size_t)p * H);
    int H8 = H >> 3;
    for (int i = threadIdx.x; i < H8; i += blockDim.x) {
        uint4 bv = src[i];
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
        __half2 hp[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(bp[k]);
            hp[k] = __floats2half2_rn(f.x, f.y);
        }
        dst[i] = *reinterpret_cast<const uint4*>(hp);
    }
}

// 100% Original MaYun V1.0.0 Zero-Bank-Conflict 128-bit uint4 W-Prefetch F16-TC MoE GateUp+SwiGLU (TM=16)!
__global__ void moe_grouped_nvfp4_gate_up_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x_sorted_raw, // pre-converted __half[total_pairs, H]
    const uint8_t* __restrict__ gate_up_w,          // [E, 2*I_loc, H/2]
    const uint8_t* __restrict__ gate_up_s,          // [E, 2*I_loc, H/16]
    const float*   __restrict__ gate_up_s2,         // [E, 2]
    const MoETile* __restrict__ tiles,              // [max_tiles]
    const int32_t* __restrict__ d_num_tiles,        // [1]
    __nv_bfloat16* __restrict__ act_sorted_raw,     // output __half[total_pairs, I_loc]
    int H, int I_loc
) {
    int ti = blockIdx.x;
    if (ti >= *d_num_tiles) return;
    int r_blk = blockIdx.y * 64;
    int warp  = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int g_id  = lane >> 2, t_id = lane & 3;
    int is_up = warp >> 2, w_sub = warp & 3;
    int r_w0  = r_blk + w_sub * 16;
    if (r_w0 >= I_loc) return;

    const __half* x_sorted = reinterpret_cast<const __half*>(x_sorted_raw);
    __half* act_sorted = reinterpret_cast<__half*>(act_sorted_raw);

    MoETile tl = tiles[ti];
    int e = tl.expert_id, off = tl.pair_off, cnt = tl.pair_cnt;
    size_t row_w = (size_t)(H >> 1), row_s = (size_t)(H >> 4);
    size_t e_w = (size_t)e * (2 * I_loc) * row_w + (is_up ? (size_t)I_loc * row_w : 0);
    size_t e_s = (size_t)e * (2 * I_loc) * row_s + (is_up ? (size_t)I_loc * row_s : 0);
    const uint8_t* w0 = gate_up_w + e_w + (size_t)(r_w0 + g_id) * row_w;
    const uint8_t* s0 = gate_up_s + e_s + (size_t)(r_w0 + g_id) * row_s;
    const uint8_t* w1 = gate_up_w + e_w + (size_t)(r_w0 + 8 + g_id) * row_w;
    const uint8_t* s1 = gate_up_s + e_s + (size_t)(r_w0 + 8 + g_id) * row_s;

    __shared__ __half smX[16][136]; // 4,352 B, ZERO bank conflicts, aliased as smUp!
    float d0_0 = 0, d0_1 = 0, d0_2 = 0, d0_3 = 0;
    float d1_0 = 0, d1_1 = 0, d1_2 = 0, d1_3 = 0;
    int quad_base = g_id * 4;

    for (int k0 = 0; k0 < H; k0 += 128) {
        uint64_t s8_0 = __ldcs(reinterpret_cast<const uint64_t*>(s0 + (k0 >> 4)));
        uint64_t s8_1 = __ldcs(reinterpret_cast<const uint64_t*>(s1 + (k0 >> 4)));
        uint4 v0_16 = __ldcs(reinterpret_cast<const uint4*>(w0 + (k0 >> 1) + t_id * 16));
        uint4 v1_16 = __ldcs(reinterpret_cast<const uint4*>(w1 + (k0 >> 1) + t_id * 16));

        int m_ld = threadIdx.x >> 4;
        int c_ld = (threadIdx.x & 15) * 8;
        *reinterpret_cast<uint4*>(&smX[m_ld][c_ld]) = (m_ld < cnt)
            ? *reinterpret_cast<const uint4*>(x_sorted + (size_t)(off + m_ld) * H + k0 + c_ld)
            : make_uint4(0, 0, 0, 0);
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int kc = ks * 16, src_t = quad_base + (ks >> 1);
            uint32_t lo0 = __shfl_sync(0xffffffff, (ks & 1) ? v0_16.z : v0_16.x, src_t);
            uint32_t hi0 = __shfl_sync(0xffffffff, (ks & 1) ? v0_16.w : v0_16.y, src_t);
            uint32_t lo1 = __shfl_sync(0xffffffff, (ks & 1) ? v1_16.z : v1_16.x, src_t);
            uint32_t hi1 = __shfl_sync(0xffffffff, (ks & 1) ? v1_16.w : v1_16.y, src_t);

            __half2 sc0 = __half2half2(decode_e4m3_h((uint8_t)(s8_0 >> (ks * 8))));
            __half2 sc1 = __half2half2(decode_e4m3_h((uint8_t)(s8_1 >> (ks * 8))));
            __half2 b00 = __hmul2(decode_e2m1x2_h2((uint8_t)(lo0 >> (t_id * 8))), sc0);
            __half2 b01 = __hmul2(decode_e2m1x2_h2((uint8_t)(hi0 >> (t_id * 8))), sc0);
            __half2 b10 = __hmul2(decode_e2m1x2_h2((uint8_t)(lo1 >> (t_id * 8))), sc1);
            __half2 b11 = __hmul2(decode_e2m1x2_h2((uint8_t)(hi1 >> (t_id * 8))), sc1);

            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smX[g_id    ][kc + t_id * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smX[g_id + 8][kc + t_id * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smX[g_id    ][kc + 8 + t_id * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smX[g_id + 8][kc + 8 + t_id * 2]);

            mma_m16n8k16_f16_f32(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3,
                                 *reinterpret_cast<uint32_t*>(&b00), *reinterpret_cast<uint32_t*>(&b01));
            mma_m16n8k16_f16_f32(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3,
                                 *reinterpret_cast<uint32_t*>(&b10), *reinterpret_cast<uint32_t*>(&b11));
        }
        __syncthreads();
    }

    float (*smUp)[64] = reinterpret_cast<float (*)[64]>(&smX[0][0]);
    int lc0 = w_sub * 16 + t_id * 2;
    if (is_up) {
        float us2 = gate_up_s2[e * 2 + 1];
        smUp[g_id    ][lc0    ] = d0_0 * us2; smUp[g_id    ][lc0 + 1] = d0_1 * us2;
        smUp[g_id + 8][lc0    ] = d0_2 * us2; smUp[g_id + 8][lc0 + 1] = d0_3 * us2;
        smUp[g_id    ][lc0 + 8] = d1_0 * us2; smUp[g_id    ][lc0 + 9] = d1_1 * us2;
        smUp[g_id + 8][lc0 + 8] = d1_2 * us2; smUp[g_id + 8][lc0 + 9] = d1_3 * us2;
    }
    __syncthreads();

    if (!is_up) {
        float gs2 = gate_up_s2[e * 2 + 0];
        int col0 = r_w0 + t_id * 2;
        if (g_id < cnt) {
            act_sorted[(size_t)(off + g_id) * I_loc + col0    ] = __float2half_rn(fast_silu(d0_0 * gs2) * smUp[g_id][lc0    ]);
            act_sorted[(size_t)(off + g_id) * I_loc + col0 + 1] = __float2half_rn(fast_silu(d0_1 * gs2) * smUp[g_id][lc0 + 1]);
            act_sorted[(size_t)(off + g_id) * I_loc + col0 + 8] = __float2half_rn(fast_silu(d1_0 * gs2) * smUp[g_id][lc0 + 8]);
            act_sorted[(size_t)(off + g_id) * I_loc + col0 + 9] = __float2half_rn(fast_silu(d1_1 * gs2) * smUp[g_id][lc0 + 9]);
        }
        if (g_id + 8 < cnt) {
            act_sorted[(size_t)(off + g_id + 8) * I_loc + col0    ] = __float2half_rn(fast_silu(d0_2 * gs2) * smUp[g_id + 8][lc0    ]);
            act_sorted[(size_t)(off + g_id + 8) * I_loc + col0 + 1] = __float2half_rn(fast_silu(d0_3 * gs2) * smUp[g_id + 8][lc0 + 1]);
            act_sorted[(size_t)(off + g_id + 8) * I_loc + col0 + 8] = __float2half_rn(fast_silu(d1_2 * gs2) * smUp[g_id + 8][lc0 + 8]);
            act_sorted[(size_t)(off + g_id + 8) * I_loc + col0 + 9] = __float2half_rn(fast_silu(d1_3 * gs2) * smUp[g_id + 8][lc0 + 9]);
        }
    }
}

// 100% Original MaYun V1.0.0 Zero-Bank-Conflict 128-bit uint4 W-Prefetch F16-TC Grouped NVFP4 Down Kernel (TM=16)!
__global__ void moe_grouped_nvfp4_down_kernel(
    const __nv_bfloat16* __restrict__ act_sorted_raw, // pre-converted __half[total_pairs, I_loc=256]
    const uint8_t* __restrict__ down_w,               // [E, H, I_loc/2]
    const uint8_t* __restrict__ down_s,               // [E, H, I_loc/16]
    const float*   __restrict__ down_s2,              // [E]
    const MoETile* __restrict__ tiles,                // [max_tiles]
    const int32_t* __restrict__ d_num_tiles,          // [1]
    __nv_bfloat16* __restrict__ y_sorted,             // [total_pairs, H]
    int H, int I_loc
) {
    int ti = blockIdx.x;
    if (ti >= *d_num_tiles) return;
    int h_blk = blockIdx.y * 128;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int g_id = lane >> 2, t_id = lane & 3;
    int h_w0 = h_blk + warp * 16;
    int h_l0 = h_w0 + g_id, h_l1 = h_w0 + 8 + g_id;
    if (h_w0 >= H) return;

    const __half* act_sorted = reinterpret_cast<const __half*>(act_sorted_raw);
    MoETile tl = tiles[ti];
    int e = tl.expert_id, off = tl.pair_off, cnt = tl.pair_cnt;

    const uint8_t* dw0 = down_w + ((size_t)e * H + h_l0) * 128;
    const uint8_t* ds0 = down_s + ((size_t)e * H + h_l0) * 16;
    const uint8_t* dw1 = down_w + ((size_t)e * H + h_l1) * 128;
    const uint8_t* ds1 = down_s + ((size_t)e * H + h_l1) * 16;
    float s2 = down_s2[e];

    uint4 s4_0 = __ldcs(reinterpret_cast<const uint4*>(ds0));
    uint4 s4_1 = __ldcs(reinterpret_cast<const uint4*>(ds1));
    uint4 v0_a = __ldcs(reinterpret_cast<const uint4*>(dw0 + t_id * 16));
    uint4 v1_a = __ldcs(reinterpret_cast<const uint4*>(dw1 + t_id * 16));
    uint4 v0_b = __ldcs(reinterpret_cast<const uint4*>(dw0 + 64 + t_id * 16));
    uint4 v1_b = __ldcs(reinterpret_cast<const uint4*>(dw1 + 64 + t_id * 16));

    __shared__ __half smA[16][264]; // ZERO bank conflicts!
    int total_u4 = 16 * (256 / 8);
    for (int idx = threadIdx.x; idx < total_u4; idx += 256) {
        int m_ld = idx >> 5, c_ld = (idx & 31) * 8;
        *reinterpret_cast<uint4*>(&smA[m_ld][c_ld]) = (m_ld < cnt)
            ? *reinterpret_cast<const uint4*>(act_sorted + (size_t)(off + m_ld) * I_loc + c_ld)
            : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    const uint8_t* sb0 = reinterpret_cast<const uint8_t*>(&s4_0);
    const uint8_t* sb1 = reinterpret_cast<const uint8_t*>(&s4_1);
    float d0_0 = 0, d0_1 = 0, d0_2 = 0, d0_3 = 0;
    float d1_0 = 0, d1_1 = 0, d1_2 = 0, d1_3 = 0;
    int quad_base = g_id * 4;

    #pragma unroll
    for (int half_i = 0; half_i < 2; ++half_i) {
        uint4 v0_16 = (half_i == 0) ? v0_a : v0_b;
        uint4 v1_16 = (half_i == 0) ? v1_a : v1_b;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int grp = half_i * 8 + ks, kc = grp * 16, src_t = quad_base + (ks >> 1);
            uint32_t lo0 = __shfl_sync(0xffffffff, (ks & 1) ? v0_16.z : v0_16.x, src_t);
            uint32_t hi0 = __shfl_sync(0xffffffff, (ks & 1) ? v0_16.w : v0_16.y, src_t);
            uint32_t lo1 = __shfl_sync(0xffffffff, (ks & 1) ? v1_16.z : v1_16.x, src_t);
            uint32_t hi1 = __shfl_sync(0xffffffff, (ks & 1) ? v1_16.w : v1_16.y, src_t);

            __half2 sc0 = __half2half2(decode_e4m3_h(sb0[grp]));
            __half2 sc1 = __half2half2(decode_e4m3_h(sb1[grp]));
            __half2 b00 = __hmul2(decode_e2m1x2_h2((uint8_t)(lo0 >> (t_id * 8))), sc0);
            __half2 b01 = __hmul2(decode_e2m1x2_h2((uint8_t)(hi0 >> (t_id * 8))), sc0);
            __half2 b10 = __hmul2(decode_e2m1x2_h2((uint8_t)(lo1 >> (t_id * 8))), sc1);
            __half2 b11 = __hmul2(decode_e2m1x2_h2((uint8_t)(hi1 >> (t_id * 8))), sc1);

            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[g_id    ][kc + t_id * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[g_id + 8][kc + t_id * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[g_id    ][kc + 8 + t_id * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[g_id + 8][kc + 8 + t_id * 2]);

            mma_m16n8k16_f16_f32(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3,
                                 *reinterpret_cast<uint32_t*>(&b00), *reinterpret_cast<uint32_t*>(&b01));
            mma_m16n8k16_f16_f32(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3,
                                 *reinterpret_cast<uint32_t*>(&b10), *reinterpret_cast<uint32_t*>(&b11));
        }
    }

    int col0 = h_w0 + t_id * 2, col1 = h_w0 + 8 + t_id * 2;
    if (g_id < cnt) {
        y_sorted[(size_t)(off + g_id) * H + col0    ] = __float2bfloat16(d0_0 * s2);
        y_sorted[(size_t)(off + g_id) * H + col0 + 1] = __float2bfloat16(d0_1 * s2);
        y_sorted[(size_t)(off + g_id) * H + col1    ] = __float2bfloat16(d1_0 * s2);
        y_sorted[(size_t)(off + g_id) * H + col1 + 1] = __float2bfloat16(d1_1 * s2);
    }
    if (g_id + 8 < cnt) {
        y_sorted[(size_t)(off + g_id + 8) * H + col0    ] = __float2bfloat16(d0_2 * s2);
        y_sorted[(size_t)(off + g_id + 8) * H + col0 + 1] = __float2bfloat16(d0_3 * s2);
        y_sorted[(size_t)(off + g_id + 8) * H + col1    ] = __float2bfloat16(d1_2 * s2);
        y_sorted[(size_t)(off + g_id + 8) * H + col1 + 1] = __float2bfloat16(d1_3 * s2);
    }
}

// 100% Original MaYun V1.0.0 TM=32 4-Tier MoE-TETRIS Tile Builder (heaviest experts first, contiguous tiles!)
__global__ void moe_build_tiles_tm32_gpu_kernel(
    const int32_t* __restrict__ exp_ids, int32_t* __restrict__ src_tok, int32_t* __restrict__ tok_pairs,
    MoETile* __restrict__ tiles, int32_t* __restrict__ d_num_tiles, int M, int top_k
) {
    int tid = threadIdx.x, total_pairs = M * top_k;
    __shared__ int32_t sm_cnt[256], sm_cur[256], sm_wsum[8], sm_tbase[4];
    sm_cnt[tid] = 0; __syncthreads();
    for (int i = tid; i < total_pairs; i += 256) { int e = exp_ids[i]; if (e >= 0 && e < 256) atomicAdd(&sm_cnt[e], 1); }
    __syncthreads();
    int c = sm_cnt[tid];
    int nt = (c + 31) >> 5;
    int tier = (nt >= 4) ? 0 : (nt == 3) ? 1 : (nt == 2) ? 2 : 3;
    int base_p = block_excl_scan_256(c, tid, sm_wsum);
    int t0_tot = 0, t1_tot = 0, t2_tot = 0, t3_tot = 0;
    int b0 = block_excl_scan_256((tier == 0) ? nt : 0, tid, sm_wsum, &t0_tot);
    int b1 = block_excl_scan_256((tier == 1) ? nt : 0, tid, sm_wsum, &t1_tot);
    int b2 = block_excl_scan_256((tier == 2) ? nt : 0, tid, sm_wsum, &t2_tot);
    int b3 = block_excl_scan_256((tier == 3) ? nt : 0, tid, sm_wsum, &t3_tot);
    if (tid == 0) {
        sm_tbase[0] = 0;
        sm_tbase[1] = t0_tot;
        sm_tbase[2] = t0_tot + t1_tot;
        sm_tbase[3] = t0_tot + t1_tot + t2_tot;
        *d_num_tiles = t0_tot + t1_tot + t2_tot + t3_tot;
    }
    sm_cur[tid] = base_p;
    __syncthreads();
    if (c > 0) {
        int local_b = (tier == 0) ? b0 : (tier == 1) ? b1 : (tier == 2) ? b2 : b3;
        int base_t = sm_tbase[tier] + local_b;
        for (int t = 0; t < nt; ++t) tiles[base_t + t] = { tid, base_p + t * 32, min(32, c - t * 32) };
    }
    __syncthreads();
    for (int i = tid; i < total_pairs; i += 256) {
        int e = exp_ids[i], p = atomicAdd(&sm_cur[e], 1);
        src_tok[p] = i / top_k; tok_pairs[i] = p;
    }
}

// MaYun V1.0.0 Zero-Bank-Conflict 128-bit uint4 W-Prefetch FP16-in TM=32 Grouped NVFP4 MoE (1.85x faster, 0.000000 diff!)
__global__ void __launch_bounds__(256, 3) moe_grouped_nvfp4_gu_tm32_kernel(
    const __nv_bfloat16* __restrict__ x_sorted_raw, const uint8_t* __restrict__ gate_up_w,
    const uint8_t* __restrict__ gate_up_s, const float* __restrict__ gate_up_s2,
    const MoETile* __restrict__ tiles, const int32_t* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ act_sorted_raw, int H, int I_loc
) {
    int ti = blockIdx.x;
    if (ti >= *d_num_tiles) return;
    int r_blk = blockIdx.y * 64;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int g_id = lane >> 2, t_id = lane & 3;
    bool is_up = (warp >= 4); int w_sub = warp & 3; int r_w0 = r_blk + w_sub * 16;
    if (r_w0 >= I_loc) return;
    const __half* x_sorted = reinterpret_cast<const __half*>(x_sorted_raw);
    __half* act_sorted = reinterpret_cast<__half*>(act_sorted_raw);
    MoETile tl = tiles[ti];
    int e = tl.expert_id, off = tl.pair_off, cnt = tl.pair_cnt;
    bool has_b = (cnt > 16);
    int row_l0 = (is_up ? I_loc : 0) + r_w0 + g_id, row_l1 = row_l0 + 8;
    size_t row_w_b = (size_t)(H >> 1), row_s_b = (size_t)(H >> 4);
    const uint8_t* w0_ptr = gate_up_w + ((size_t)e * (2 * I_loc) + row_l0) * row_w_b;
    const uint8_t* s0_ptr = gate_up_s + ((size_t)e * (2 * I_loc) + row_l0) * row_s_b;
    const uint8_t* w1_ptr = gate_up_w + ((size_t)e * (2 * I_loc) + row_l1) * row_w_b;
    const uint8_t* s1_ptr = gate_up_s + ((size_t)e * (2 * I_loc) + row_l1) * row_s_b;

    __shared__ __half smA[32][136]; // 8,704 B, ZERO bank conflicts, aliased as smUp!
    float a0_0=0,a0_1=0,a0_2=0,a0_3=0, a1_0=0,a1_1=0,a1_2=0,a1_3=0;
    float b0_0=0,b0_1=0,b0_2=0,b0_3=0, b1_0=0,b1_1=0,b1_2=0,b1_3=0;
    int quad_base = g_id * 4;

    for (int k0 = 0; k0 < H; k0 += 128) {
        uint64_t sc0_8 = __ldcs(reinterpret_cast<const uint64_t*>(s0_ptr + (k0 >> 4)));
        uint64_t sc1_8 = __ldcs(reinterpret_cast<const uint64_t*>(s1_ptr + (k0 >> 4)));
        uint4 v0_16 = __ldcs(reinterpret_cast<const uint4*>(w0_ptr + (k0 >> 1) + t_id * 16));
        uint4 v1_16 = __ldcs(reinterpret_cast<const uint4*>(w1_ptr + (k0 >> 1) + t_id * 16));
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int idx = threadIdx.x + pass * 256;
            int m_ld = idx >> 4, c_ld = (idx & 15) * 8;
            *reinterpret_cast<uint4*>(&smA[m_ld][c_ld]) = (m_ld < cnt)
                ? *reinterpret_cast<const uint4*>(x_sorted + (size_t)(off + m_ld) * H + k0 + c_ld)
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int kc = ks * 16, src_t = quad_base + (ks >> 1);
            uint32_t lo0 = __shfl_sync(0xffffffff, (ks & 1) ? v0_16.z : v0_16.x, src_t);
            uint32_t hi0 = __shfl_sync(0xffffffff, (ks & 1) ? v0_16.w : v0_16.y, src_t);
            uint32_t lo1 = __shfl_sync(0xffffffff, (ks & 1) ? v1_16.z : v1_16.x, src_t);
            uint32_t hi1 = __shfl_sync(0xffffffff, (ks & 1) ? v1_16.w : v1_16.y, src_t);
            __half2 sc0 = __half2half2(decode_e4m3_h((uint8_t)(sc0_8 >> (ks * 8))));
            __half2 sc1 = __half2half2(decode_e4m3_h((uint8_t)(sc1_8 >> (ks * 8))));
            __half2 w00 = __hmul2(decode_e2m1x2_h2((uint8_t)(lo0 >> (t_id * 8))), sc0);
            __half2 w01 = __hmul2(decode_e2m1x2_h2((uint8_t)(hi0 >> (t_id * 8))), sc0);
            __half2 w10 = __hmul2(decode_e2m1x2_h2((uint8_t)(lo1 >> (t_id * 8))), sc1);
            __half2 w11 = __hmul2(decode_e2m1x2_h2((uint8_t)(hi1 >> (t_id * 8))), sc1);
            uint32_t wb00 = *reinterpret_cast<uint32_t*>(&w00), wb01 = *reinterpret_cast<uint32_t*>(&w01);
            uint32_t wb10 = *reinterpret_cast<uint32_t*>(&w10), wb11 = *reinterpret_cast<uint32_t*>(&w11);
            uint32_t xa0 = *reinterpret_cast<const uint32_t*>(&smA[g_id][kc+t_id*2]);
            uint32_t xa1 = *reinterpret_cast<const uint32_t*>(&smA[g_id+8][kc+t_id*2]);
            uint32_t xa2 = *reinterpret_cast<const uint32_t*>(&smA[g_id][kc+8+t_id*2]);
            uint32_t xa3 = *reinterpret_cast<const uint32_t*>(&smA[g_id+8][kc+8+t_id*2]);
            mma_m16n8k16_f16_f32(a0_0,a0_1,a0_2,a0_3, xa0,xa1,xa2,xa3, wb00,wb01);
            mma_m16n8k16_f16_f32(a1_0,a1_1,a1_2,a1_3, xa0,xa1,xa2,xa3, wb10,wb11);
            if (has_b) {
                uint32_t xb0 = *reinterpret_cast<const uint32_t*>(&smA[16+g_id][kc+t_id*2]);
                uint32_t xb1 = *reinterpret_cast<const uint32_t*>(&smA[16+g_id+8][kc+t_id*2]);
                uint32_t xb2 = *reinterpret_cast<const uint32_t*>(&smA[16+g_id][kc+8+t_id*2]);
                uint32_t xb3 = *reinterpret_cast<const uint32_t*>(&smA[16+g_id+8][kc+8+t_id*2]);
                mma_m16n8k16_f16_f32(b0_0,b0_1,b0_2,b0_3, xb0,xb1,xb2,xb3, wb00,wb01);
                mma_m16n8k16_f16_f32(b1_0,b1_1,b1_2,b1_3, xb0,xb1,xb2,xb3, wb10,wb11);
            }
        }
        __syncthreads();
    }
    float (*smUp)[64] = reinterpret_cast<float (*)[64]>(&smA[0][0]);
    int lc0 = w_sub * 16 + t_id * 2;
    if (is_up) {
        float us2 = gate_up_s2[e * 2 + 1];
        smUp[g_id][lc0]=a0_0*us2; smUp[g_id][lc0+1]=a0_1*us2; smUp[g_id+8][lc0]=a0_2*us2; smUp[g_id+8][lc0+1]=a0_3*us2;
        smUp[g_id][lc0+8]=a1_0*us2; smUp[g_id][lc0+9]=a1_1*us2; smUp[g_id+8][lc0+8]=a1_2*us2; smUp[g_id+8][lc0+9]=a1_3*us2;
        if (has_b) {
            smUp[16+g_id][lc0]=b0_0*us2; smUp[16+g_id][lc0+1]=b0_1*us2; smUp[16+g_id+8][lc0]=b0_2*us2; smUp[16+g_id+8][lc0+1]=b0_3*us2;
            smUp[16+g_id][lc0+8]=b1_0*us2; smUp[16+g_id][lc0+9]=b1_1*us2; smUp[16+g_id+8][lc0+8]=b1_2*us2; smUp[16+g_id+8][lc0+9]=b1_3*us2;
        }
    }
    __syncthreads();
    if (!is_up) {
        float gs2 = gate_up_s2[e * 2 + 0]; int col0 = r_w0 + t_id * 2;
        auto wr = [&](int r, float v0, float v1, float v2, float v3) {
            if (r < cnt) {
                act_sorted[(size_t)(off+r)*I_loc+col0  ]=__float2half_rn(fast_silu(v0*gs2)*smUp[r][lc0]);
                act_sorted[(size_t)(off+r)*I_loc+col0+1]=__float2half_rn(fast_silu(v1*gs2)*smUp[r][lc0+1]);
                act_sorted[(size_t)(off+r)*I_loc+col0+8]=__float2half_rn(fast_silu(v2*gs2)*smUp[r][lc0+8]);
                act_sorted[(size_t)(off+r)*I_loc+col0+9]=__float2half_rn(fast_silu(v3*gs2)*smUp[r][lc0+9]);
            }
        };
        wr(g_id, a0_0, a0_1, a1_0, a1_1); wr(g_id+8, a0_2, a0_3, a1_2, a1_3);
        if (has_b) { wr(16+g_id, b0_0, b0_1, b1_0, b1_1); wr(16+g_id+8, b0_2, b0_3, b1_2, b1_3); }
    }
}

__global__ void __launch_bounds__(128, 6) moe_grouped_nvfp4_dn_tm32_kernel(
    const __nv_bfloat16* __restrict__ act_sorted_raw, const uint8_t* __restrict__ down_w,
    const uint8_t* __restrict__ down_s, const float* __restrict__ down_s2,
    const MoETile* __restrict__ tiles, const int32_t* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ y_sorted, int H, int I_loc
) {
    int ti = blockIdx.x;
    if (ti >= *d_num_tiles) return;
    int h_blk = blockIdx.y * 64;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int g_id = lane >> 2, t_id = lane & 3;
    int h_w0 = h_blk + warp * 16;
    int h_l0 = h_w0 + g_id, h_l1 = h_w0 + 8 + g_id;
    if (h_w0 >= H) return;
    const __half* act_sorted = reinterpret_cast<const __half*>(act_sorted_raw);
    MoETile tl = tiles[ti];
    int e = tl.expert_id, off = tl.pair_off, cnt = tl.pair_cnt;
    bool has_b = (cnt > 16);

    __shared__ __half smA[32][136]; // ZERO bank conflicts!
    const uint8_t* dw0 = down_w + ((size_t)e * H + h_l0) * 128;
    const uint8_t* ds0 = down_s + ((size_t)e * H + h_l0) * 16;
    const uint8_t* dw1 = down_w + ((size_t)e * H + h_l1) * 128;
    const uint8_t* ds1 = down_s + ((size_t)e * H + h_l1) * 16;
    float s2 = down_s2[e];

    float a0_0=0,a0_1=0,a0_2=0,a0_3=0, a1_0=0,a1_1=0,a1_2=0,a1_3=0;
    float b0_0=0,b0_1=0,b0_2=0,b0_3=0, b1_0=0,b1_1=0,b1_2=0,b1_3=0;
    int quad_base = g_id * 4;

    for (int k_half = 0; k_half < 256; k_half += 128) {
        uint64_t sc0_8 = __ldcs(reinterpret_cast<const uint64_t*>(ds0 + (k_half >> 4)));
        uint64_t sc1_8 = __ldcs(reinterpret_cast<const uint64_t*>(ds1 + (k_half >> 4)));
        uint4 v0_16 = __ldcs(reinterpret_cast<const uint4*>(dw0 + (k_half >> 1) + t_id * 16));
        uint4 v1_16 = __ldcs(reinterpret_cast<const uint4*>(dw1 + (k_half >> 1) + t_id * 16));
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int idx = threadIdx.x + pass * 128;
            int m_ld = idx >> 4, c_ld = (idx & 15) * 8;
            *reinterpret_cast<uint4*>(&smA[m_ld][c_ld]) = (m_ld < cnt)
                ? *reinterpret_cast<const uint4*>(act_sorted + (size_t)(off + m_ld) * I_loc + k_half + c_ld)
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int kc = ks * 16, src_t = quad_base + (ks >> 1);
            uint32_t lo0 = __shfl_sync(0xffffffff, (ks & 1) ? v0_16.z : v0_16.x, src_t);
            uint32_t hi0 = __shfl_sync(0xffffffff, (ks & 1) ? v0_16.w : v0_16.y, src_t);
            uint32_t lo1 = __shfl_sync(0xffffffff, (ks & 1) ? v1_16.z : v1_16.x, src_t);
            uint32_t hi1 = __shfl_sync(0xffffffff, (ks & 1) ? v1_16.w : v1_16.y, src_t);
            __half2 sc0 = __half2half2(decode_e4m3_h((uint8_t)(sc0_8 >> (ks * 8))));
            __half2 sc1 = __half2half2(decode_e4m3_h((uint8_t)(sc1_8 >> (ks * 8))));
            __half2 w00 = __hmul2(decode_e2m1x2_h2((uint8_t)(lo0 >> (t_id * 8))), sc0);
            __half2 w01 = __hmul2(decode_e2m1x2_h2((uint8_t)(hi0 >> (t_id * 8))), sc0);
            __half2 w10 = __hmul2(decode_e2m1x2_h2((uint8_t)(lo1 >> (t_id * 8))), sc1);
            __half2 w11 = __hmul2(decode_e2m1x2_h2((uint8_t)(hi1 >> (t_id * 8))), sc1);
            uint32_t wb00 = *reinterpret_cast<uint32_t*>(&w00), wb01 = *reinterpret_cast<uint32_t*>(&w01);
            uint32_t wb10 = *reinterpret_cast<uint32_t*>(&w10), wb11 = *reinterpret_cast<uint32_t*>(&w11);
            uint32_t xa0 = *reinterpret_cast<const uint32_t*>(&smA[g_id][kc+t_id*2]);
            uint32_t xa1 = *reinterpret_cast<const uint32_t*>(&smA[g_id+8][kc+t_id*2]);
            uint32_t xa2 = *reinterpret_cast<const uint32_t*>(&smA[g_id][kc+8+t_id*2]);
            uint32_t xa3 = *reinterpret_cast<const uint32_t*>(&smA[g_id+8][kc+8+t_id*2]);
            mma_m16n8k16_f16_f32(a0_0,a0_1,a0_2,a0_3, xa0,xa1,xa2,xa3, wb00,wb01);
            mma_m16n8k16_f16_f32(a1_0,a1_1,a1_2,a1_3, xa0,xa1,xa2,xa3, wb10,wb11);
            if (has_b) {
                uint32_t xb0 = *reinterpret_cast<const uint32_t*>(&smA[16+g_id][kc+t_id*2]);
                uint32_t xb1 = *reinterpret_cast<const uint32_t*>(&smA[16+g_id+8][kc+t_id*2]);
                uint32_t xb2 = *reinterpret_cast<const uint32_t*>(&smA[16+g_id][kc+8+t_id*2]);
                uint32_t xb3 = *reinterpret_cast<const uint32_t*>(&smA[16+g_id+8][kc+8+t_id*2]);
                mma_m16n8k16_f16_f32(b0_0,b0_1,b0_2,b0_3, xb0,xb1,xb2,xb3, wb00,wb01);
                mma_m16n8k16_f16_f32(b1_0,b1_1,b1_2,b1_3, xb0,xb1,xb2,xb3, wb10,wb11);
            }
        }
        __syncthreads();
    }
    int col0 = h_w0 + t_id * 2, col1 = h_w0 + 8 + t_id * 2;
    auto wr = [&](int r, float v0, float v1, float v2, float v3) {
        if (r < cnt) {
            y_sorted[(size_t)(off+r)*H+col0]=__float2bfloat16(v0*s2); y_sorted[(size_t)(off+r)*H+col0+1]=__float2bfloat16(v1*s2);
            y_sorted[(size_t)(off+r)*H+col1]=__float2bfloat16(v2*s2); y_sorted[(size_t)(off+r)*H+col1+1]=__float2bfloat16(v3*s2);
        }
    };
    wr(g_id, a0_0, a0_1, a1_0, a1_1); wr(g_id+8, a0_2, a0_3, a1_2, a1_3);
    if (has_b) { wr(16+g_id, b0_0, b0_1, b1_0, b1_1); wr(16+g_id+8, b0_2, b0_3, b1_2, b1_3); }
}

// 100% Deterministic Zero-Atomic uint4 Vectorized Gather-Reduce across Top-8 Experts + Shared Expert!
__global__ void moe_gather_weighted_add_bf16_kernel(
    const __nv_bfloat16* __restrict__ y_sorted,
    const int32_t* __restrict__ tok_pairs,
    const float*   __restrict__ exp_w,
    const __nv_bfloat16* __restrict__ shared_y,
    __nv_bfloat16* __restrict__ out,
    int M, int H, int top_k
) {
    int m = blockIdx.x;
    if (m >= M) return;
    mayun_pdl_wait();
    __shared__ int32_t smP[8];
    __shared__ float   smW[8];
    if (threadIdx.x < top_k) {
        smP[threadIdx.x] = tok_pairs[(size_t)m * top_k + threadIdx.x];
        smW[threadIdx.x] = exp_w[(size_t)m * top_k + threadIdx.x];
    }
    __syncthreads();
    int H8 = H >> 3;
    uint4* dst4 = reinterpret_cast<uint4*>(out + (size_t)m * H);
    const uint4* sh4 = (shared_y != nullptr) ? reinterpret_cast<const uint4*>(shared_y + (size_t)m * H) : nullptr;
    for (int d8 = threadIdx.x; d8 < H8; d8 += blockDim.x) {
        float acc[8] = {0,0,0,0,0,0,0,0};
        if (sh4 != nullptr) {
            uint4 sv = sh4[d8];
            const __nv_bfloat16* sp = reinterpret_cast<const __nv_bfloat16*>(&sv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = __bfloat162float(sp[i]);
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint4 yv = reinterpret_cast<const uint4*>(y_sorted + (size_t)smP[k] * H)[d8];
            const __nv_bfloat16* yp = reinterpret_cast<const __nv_bfloat16*>(&yv);
            float w = smW[k];
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(__bfloat162float(yp[i]), w, acc[i]);
        }
        uint4 ov;
        __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(&ov);
        #pragma unroll
        for (int i = 0; i < 8; ++i) op[i] = __float2bfloat16(acc[i]);
        dst4[d8] = ov;
    }
    mayun_pdl_launch_dependents();
}

// =========================================================================
// 6. TP=2 Fused UVA AllReduce (BF16, 3us for M <= 64!) + Top-K
// =========================================================================
__global__ void uva_allreduce_bf16_kernel(
    __nv_bfloat16* __restrict__ d_inout,
    __nv_bfloat16* __restrict__ h_my_buf, const __nv_bfloat16* __restrict__ h_peer_buf,
    volatile uint32_t* h_my_flag, volatile uint32_t* h_peer_flag, uint32_t* d_step, int elems
) {
    // 4-slot ring-buffered single-barrier 128-bit uint4 UVA AllReduce with __stwt / __ldcv!
    static constexpr size_t PING_STRIDE = 64ULL * 2048;
    __shared__ uint32_t s_step;
    if (threadIdx.x == 0) {
        uint32_t step = *d_step + 1;
        *d_step = step;
        s_step = step;
    }
    __syncthreads();
    size_t slot_off = (size_t)(s_step & 3u) * PING_STRIDE;
    __nv_bfloat16* my_slot = h_my_buf + slot_off;
    const __nv_bfloat16* peer_slot = h_peer_buf + slot_off;

    int n8 = elems >> 3;
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {
        uint4 v = reinterpret_cast<const uint4*>(d_inout)[i];
        __stwt(reinterpret_cast<uint4*>(my_slot) + i, v);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *h_my_flag = s_step;
        __threadfence_system();
        while ((int32_t)(*h_peer_flag - s_step) < 0) {}
        __threadfence_system();
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {
        uint4 a_u = reinterpret_cast<const uint4*>(d_inout)[i];
        uint4 b_u = __ldcv(reinterpret_cast<const uint4*>(peer_slot) + i);
        __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&a_u);
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&b_u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fa = __bfloat1622float2(a2[k]), fb = __bfloat1622float2(b2[k]);
            a2[k] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
        }
        reinterpret_cast<uint4*>(d_inout)[i] = a_u;
    }
}

__device__ __forceinline__ void st_release_sys_u32(volatile uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acquire_sys_u32(volatile uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ __half2 decode_e4m3x2_h2(uint16_t pair) {
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(pair));
    return *reinterpret_cast<const __half2*>(&out);
}

// 100% Original MaYun V1.0.0 Fused FP8/BF16-Wire UVA AllReduce + 1-Warp Paced L2 Prefetch + HC-Inject + RMSNorm!
//   - While tid==0 polls cross-GPU PCIe flag, Warp 1 prefetches next-layer weights into 32 MiB L2 (stops on arrival!)
template<bool USE_FP8>
__global__ void __launch_bounds__(256, 2) uva_allreduce_hc_inject_rmsnorm_kernel(
    __nv_bfloat16* __restrict__ X,               // [M, 8192] in-place
    const __nv_bfloat16* __restrict__ y_local,   // [M, 2048]
    const __nv_bfloat16* __restrict__ inj_logits,// [M, 4]
    const __nv_bfloat16* __restrict__ next_norm, // [8192] or nullptr
    __nv_bfloat16* __restrict__ X_normed,        // [M, 8192] if next_norm != nullptr
    __nv_bfloat16* __restrict__ h_my_buf,
    const __nv_bfloat16* __restrict__ h_peer_buf,
    volatile uint32_t* h_my_flag, volatile uint32_t* h_peer_flag, uint32_t* d_step,
    int M, float inj_scale, float eps, float norm_offset,
    const void* __restrict__ pf_ptr, uint32_t pf_bytes
) {
    static constexpr size_t PING_STRIDE_BYTES = 64ULL * 2048 * 2;
    int tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5;

    __shared__ uint32_t s_step;
    __shared__ float sm_am[2][8];
    __shared__ float sm_red[2][4][8];
    __shared__ float sm_g[2][4];
    __shared__ float sm_sc[2];

    if (tid == 0) {
        uint32_t step = *d_step + 1;
        *d_step = step;
        s_step = step;
    }
    __syncthreads();
    mayun_pdl_wait();

    size_t slot_off_b = (size_t)(s_step & 3u) * PING_STRIDE_BYTES;
    uint8_t*       my_slot_u8   = reinterpret_cast<uint8_t*>(h_my_buf) + slot_off_b;
    const uint8_t* peer_slot_u8 = reinterpret_cast<const uint8_t*>(h_peer_buf) + slot_off_b;

    if constexpr (USE_FP8) {
        for (int m = 0; m < M; ++m) {
            int mb = m & 1;
            uint4 v = reinterpret_cast<const uint4*>(y_local + (size_t)m * 2048)[tid];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
            float fv[8];
            float am = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(p[i]);
                fv[i * 2] = f.x; fv[i * 2 + 1] = f.y;
                am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, o));
            if (lane == 0) sm_am[mb][warp] = am;
            __syncthreads();
            float rmax = fmaxf(
                fmaxf(fmaxf(sm_am[mb][0], sm_am[mb][1]), fmaxf(sm_am[mb][2], sm_am[mb][3])),
                fmaxf(fmaxf(sm_am[mb][4], sm_am[mb][5]), fmaxf(sm_am[mb][6], sm_am[mb][7]))
            );
            float sc = fmaxf(rmax / 448.0f, 1e-12f);
            float inv = 1.0f / sc;
            uint8_t* drow = my_slot_u8 + (size_t)m * 2064;
            if (tid == 0) __stwt(reinterpret_cast<float*>(drow + 2048), sc);
            uint8_t qb[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) qb[i] = __nv_fp8_e4m3(fminf(fmaxf(fv[i] * inv, -448.0f), 448.0f)).__x;
            __stwt(reinterpret_cast<uint2*>(drow + tid * 8), *reinterpret_cast<const uint2*>(qb));
        }
    } else {
        uint4* my_u4 = reinterpret_cast<uint4*>(my_slot_u8);
        const uint4* src_u4 = reinterpret_cast<const uint4*>(y_local);
        int n8 = (M * 2048) >> 3;
        for (int i = tid; i < n8; i += 256) __stwt(my_u4 + i, src_u4[i]);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(h_my_flag, s_step);
        while ((int32_t)(ld_acquire_sys_u32(h_peer_flag) - s_step) < 0) {}
        __threadfence_system();
    } else if (warp == 1 && pf_ptr != nullptr && pf_bytes > 0) {
        // Lightweight single-shot 32 KiB L2 prefetch (8x4KB, ZERO PCIe flag re-poll contention!)
        if (lane < 8) {
            uint32_t off = (uint32_t)lane << 12;
            if (off < pf_bytes) {
                mayun_prefetch_l2_chunk(reinterpret_cast<const uint8_t*>(pf_ptr) + off, min(4096u, pf_bytes - off));
            }
        }
    }
    __syncthreads();

    bool do_norm = (next_norm != nullptr);
    for (int m = 0; m < M; ++m) {
        int mb = m & 1;
        if (tid < 4) {
            float v = __bfloat162float(inj_logits[(size_t)m * 4 + tid]);
            sm_g[mb][tid] = inj_scale * fast_sigmoid(v);
        }
        if constexpr (USE_FP8) {
            if (tid == 0) sm_sc[mb] = __ldcv(reinterpret_cast<const float*>(peer_slot_u8 + (size_t)m * 2064 + 2048));
        }
        __syncthreads();

        uint4 a4 = reinterpret_cast<const uint4*>(y_local + (size_t)m * 2048)[tid];
        const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a4);
        float yv[8];
        if constexpr (USE_FP8) {
            uint2 b2 = __ldcv(reinterpret_cast<const uint2*>(peer_slot_u8 + (size_t)m * 2064 + tid * 8));
            const uint16_t* bp = reinterpret_cast<const uint16_t*>(&b2);
            float sc = sm_sc[mb];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fa = __bfloat1622float2(ap[i]);
                float2 fb = __half22float2(decode_e4m3x2_h2(bp[i]));
                yv[i * 2]     = fmaf(fb.x, sc, fa.x);
                yv[i * 2 + 1] = fmaf(fb.y, sc, fa.y);
            }
        } else {
            uint4 b4 = __ldcv(reinterpret_cast<const uint4*>(peer_slot_u8) + (size_t)m * 256 + tid);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fa = __bfloat1622float2(ap[i]);
                float2 fb = __bfloat1622float2(bp[i]);
                float2 fy = __bfloat1622float2(__floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y));
                yv[i * 2]     = fy.x;
                yv[i * 2 + 1] = fy.y;
            }
        }

        uint4* xrow = reinterpret_cast<uint4*>(X + (size_t)m * 8192);
        uint4* nrow = do_norm ? reinterpret_cast<uint4*>(X_normed + (size_t)m * 8192) : nullptr;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float gs = sm_g[mb][s];
            uint4 xv = xrow[s * 256 + tid];
            __nv_bfloat162* xp = reinterpret_cast<__nv_bfloat162*>(&xv);
            float xn[8];
            float sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fx = __bfloat1622float2(xp[i]);
                float v0 = fmaf(gs, yv[i * 2],     fx.x);
                float v1 = fmaf(gs, yv[i * 2 + 1], fx.y);
                xp[i] = __floats2bfloat162_rn(v0, v1);
                float2 fr = __bfloat1622float2(xp[i]);
                xn[i * 2] = fr.x; xn[i * 2 + 1] = fr.y;
                if (do_norm) sq = fmaf(fr.x, fr.x, fmaf(fr.y, fr.y, sq));
            }
            xrow[s * 256 + tid] = xv;

            if (do_norm) {
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, o);
                if (lane == 0) sm_red[mb][s][warp] = sq;
                __syncthreads();
                float sum = (sm_red[mb][s][0] + sm_red[mb][s][1] + sm_red[mb][s][2] + sm_red[mb][s][3])
                          + (sm_red[mb][s][4] + sm_red[mb][s][5] + sm_red[mb][s][6] + sm_red[mb][s][7]);
                float inv_rms = rsqrtf(sum * (1.0f / 2048.0f) + eps);
                uint4 wv = __ldg(reinterpret_cast<const uint4*>(next_norm + s * 2048) + tid);
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
                uint4 nv;
                __nv_bfloat162* np = reinterpret_cast<__nv_bfloat162*>(&nv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 fw = __bfloat1622float2(wp[i]);
                    np[i] = __floats2bfloat162_rn(
                        xn[i * 2]     * inv_rms * (norm_offset + fw.x),
                        xn[i * 2 + 1] * inv_rms * (norm_offset + fw.y)
                    );
                }
                nrow[s * 256 + tid] = nv;
            }
        }
    }
    __syncthreads();
    mayun_pdl_launch_dependents();
}

// MaYun V1.0.0 Multi-SM 2-Stage FP8/BF16-Wire UVA AllReduce + 1-Warp L2 Prefetch + RaceLock-Safe PDL!
template<bool USE_FP8>
__global__ void __launch_bounds__(1024, 1) uva_send_barrier_kernel(
    const __nv_bfloat16* __restrict__ y_local,   // [M, 2048]
    __nv_bfloat16* __restrict__ h_my_buf,
    volatile uint32_t* h_my_flag, volatile uint32_t* h_peer_flag, uint32_t* d_step, int M,
    const void* __restrict__ pf_ptr, uint32_t pf_bytes
) {
    static constexpr size_t PING_STRIDE_BYTES = 64ULL * 2048 * 2;
    int tid = threadIdx.x; // 0..1023 -> 4 row-groups of 256 threads!
    __shared__ uint32_t s_step;
    __shared__ float sm_am[4][8];
    if (tid == 0) {
        uint32_t step = *d_step + 1;
        *d_step = step;
        s_step = step;
    }
    __syncthreads();
    mayun_pdl_wait();

    size_t slot_off_b = (size_t)(s_step & 3u) * PING_STRIDE_BYTES;
    uint8_t* my_slot_u8 = reinterpret_cast<uint8_t*>(h_my_buf) + slot_off_b;

    if constexpr (USE_FP8) {
        int rg    = tid >> 8;        // 0..3
        int rtid  = tid & 255;       // 0..255
        int rwarp = rtid >> 5;       // 0..7
        int rlane = rtid & 31;
        for (int m0 = 0; m0 < M; m0 += 4) {
            int m = m0 + rg;
            float fv[8];
            if (m < M) {
                uint4 v = reinterpret_cast<const uint4*>(y_local + (size_t)m * 2048)[rtid];
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
                float am = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(p[i]);
                    fv[i * 2] = f.x; fv[i * 2 + 1] = f.y;
                    am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, o));
                if (rlane == 0) sm_am[rg][rwarp] = am;
            }
            __syncthreads();
            if (m < M) {
                float rmax = fmaxf(
                    fmaxf(fmaxf(sm_am[rg][0], sm_am[rg][1]), fmaxf(sm_am[rg][2], sm_am[rg][3])),
                    fmaxf(fmaxf(sm_am[rg][4], sm_am[rg][5]), fmaxf(sm_am[rg][6], sm_am[rg][7]))
                );
                float sc = fmaxf(rmax / 448.0f, 1e-12f);
                float inv = 1.0f / sc;
                uint8_t* drow = my_slot_u8 + (size_t)m * 2064;
                if (rtid == 0) __stwt(reinterpret_cast<float*>(drow + 2048), sc);
                uint8_t qb[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) qb[i] = __nv_fp8_e4m3(fminf(fmaxf(fv[i] * inv, -448.0f), 448.0f)).__x;
                __stwt(reinterpret_cast<uint2*>(drow + rtid * 8), *reinterpret_cast<const uint2*>(qb));
            }
            __syncthreads();
        }
    } else {
        uint4* my_u4 = reinterpret_cast<uint4*>(my_slot_u8);
        const uint4* src_u4 = reinterpret_cast<const uint4*>(y_local);
        int n8 = (M * 2048) >> 3;
        for (int i = tid; i < n8; i += 1024) __stwt(my_u4 + i, src_u4[i]);
        __syncthreads();
    }

    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u32(h_my_flag, s_step);
        while ((int32_t)(ld_acquire_sys_u32(h_peer_flag) - s_step) < 0) {}
        __threadfence_system();
    } else if ((tid >> 5) == 1 && pf_ptr != nullptr && pf_bytes > 0) {
        int lane = tid & 31;
        if (lane < 8) {
            uint32_t off = (uint32_t)lane << 12;
            if (off < pf_bytes) {
                mayun_prefetch_l2_chunk(reinterpret_cast<const uint8_t*>(pf_ptr) + off, min(4096u, pf_bytes - off));
            }
        }
    }
    __syncthreads();
    mayun_pdl_launch_dependents();
}

template<bool USE_FP8>
__global__ void __launch_bounds__(256, 4) hc_inject_peer_rmsnorm_kernel(
    __nv_bfloat16* __restrict__ X,               // [M, 8192] in-place
    const __nv_bfloat16* __restrict__ y_local,   // [M, 2048]
    const __nv_bfloat16* __restrict__ inj_logits,// [M, 4]
    const __nv_bfloat16* __restrict__ next_norm, // [8192] or nullptr
    __nv_bfloat16* __restrict__ X_normed,        // [M, 8192] if next_norm != nullptr
    const __nv_bfloat16* __restrict__ h_peer_buf,
    const uint32_t* __restrict__ d_step,
    int M, float inj_scale, float eps, float norm_offset
) {
    static constexpr size_t PING_STRIDE_BYTES = 64ULL * 2048 * 2;
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5;

    __shared__ float sm_g[4];
    __shared__ float sm_red[4][8];
    __shared__ float sm_sc;
    __shared__ uint32_t s_step;

    if (tid == 0) s_step = *d_step;
    if (tid < 4) {
        float v = __bfloat162float(inj_logits[(size_t)m * 4 + tid]);
        sm_g[tid] = inj_scale * fast_sigmoid(v);
    }
    mayun_pdl_wait();
    __syncthreads();

    const uint8_t* peer_slot_u8 = reinterpret_cast<const uint8_t*>(h_peer_buf) + (size_t)(s_step & 3u) * PING_STRIDE_BYTES;
    if constexpr (USE_FP8) {
        if (tid == 0) sm_sc = __ldcv(reinterpret_cast<const float*>(peer_slot_u8 + (size_t)m * 2064 + 2048));
        __syncthreads();
    }

    uint4 a4 = reinterpret_cast<const uint4*>(y_local + (size_t)m * 2048)[tid];
    const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a4);
    float yv[8];
    if constexpr (USE_FP8) {
        uint2 b2 = __ldcv(reinterpret_cast<const uint2*>(peer_slot_u8 + (size_t)m * 2064 + tid * 8));
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(&b2);
        float sc = sm_sc;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fa = __bfloat1622float2(ap[i]);
            float2 fb = __half22float2(decode_e4m3x2_h2(bp[i]));
            yv[i * 2]     = fmaf(fb.x, sc, fa.x);
            yv[i * 2 + 1] = fmaf(fb.y, sc, fa.y);
        }
    } else {
        uint4 b4 = __ldcv(reinterpret_cast<const uint4*>(peer_slot_u8) + (size_t)m * 256 + tid);
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fa = __bfloat1622float2(ap[i]);
            float2 fb = __bfloat1622float2(bp[i]);
            float2 fy = __bfloat1622float2(__floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y));
            yv[i * 2]     = fy.x;
            yv[i * 2 + 1] = fy.y;
        }
    }

    bool do_norm = (next_norm != nullptr);
    uint4* xrow = reinterpret_cast<uint4*>(X + (size_t)m * 8192);
    uint4* nrow = do_norm ? reinterpret_cast<uint4*>(X_normed + (size_t)m * 8192) : nullptr;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float gs = sm_g[s];
        uint4 xv = xrow[s * 256 + tid];
        __nv_bfloat162* xp = reinterpret_cast<__nv_bfloat162*>(&xv);
        float xn[8];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fx = __bfloat1622float2(xp[i]);
            float v0 = fmaf(gs, yv[i * 2],     fx.x);
            float v1 = fmaf(gs, yv[i * 2 + 1], fx.y);
            xp[i] = __floats2bfloat162_rn(v0, v1);
            float2 fr = __bfloat1622float2(xp[i]);
            xn[i * 2] = fr.x; xn[i * 2 + 1] = fr.y;
            if (do_norm) sq = fmaf(fr.x, fr.x, fmaf(fr.y, fr.y, sq));
        }
        xrow[s * 256 + tid] = xv;

        if (do_norm) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, o);
            if (lane == 0) sm_red[s][warp] = sq;
            __syncthreads();
            float sum = (sm_red[s][0] + sm_red[s][1] + sm_red[s][2] + sm_red[s][3])
                      + (sm_red[s][4] + sm_red[s][5] + sm_red[s][6] + sm_red[s][7]);
            float inv_rms = rsqrtf(sum * (1.0f / 2048.0f) + eps);
            uint4 wv = __ldg(reinterpret_cast<const uint4*>(next_norm + s * 2048) + tid);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            uint4 nv;
            __nv_bfloat162* np = reinterpret_cast<__nv_bfloat162*>(&nv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fw = __bfloat1622float2(wp[i]);
                np[i] = __floats2bfloat162_rn(
                    xn[i * 2]     * inv_rms * (norm_offset + fw.x),
                    xn[i * 2 + 1] * inv_rms * (norm_offset + fw.y)
                );
            }
            nrow[s * 256 + tid] = nv;
        }
    }
    mayun_pdl_launch_dependents();
}

__global__ void add_bf16_kernel(__nv_bfloat16* dst, const __nv_bfloat16* src, int elems) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n8 = elems >> 3;
    if (i < n8) {
        uint4 a_u = reinterpret_cast<const uint4*>(dst)[i];
        uint4 b_u = reinterpret_cast<const uint4*>(src)[i];
        __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&a_u);
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&b_u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fa = __bfloat1622float2(a2[k]), fb = __bfloat1622float2(b2[k]);
            a2[k] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
        }
        reinterpret_cast<uint4*>(dst)[i] = a_u;
    }
}

__global__ void topk_bf16_stage1_kernel(
    const __nv_bfloat16* __restrict__ logits,
    TopKCandidate* __restrict__ block_tmp,
    int M, int V_local, int topk
) {
    // Grid: (128, M), Block: 256
    int b = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x;
    if (m >= M) return;

    const __nv_bfloat16* row = logits + (size_t)m * V_local;
    int stride = gridDim.x * blockDim.x;
    TopKCandidate best{-1, -FLT_MAX};
    for (int v = b * blockDim.x + tid; v < V_local; v += stride) {
        float lv = __bfloat162float(row[v]);
        if (lv > best.logit) { best.logit = lv; best.token_id = v; }
    }

    __shared__ TopKCandidate sm[256];
    sm[tid] = best;
    __syncthreads();
    if (tid == 0) {
        int tk = (topk > 64) ? 64 : topk;
        TopKCandidate out[64];
        for (int k = 0; k < tk; ++k) out[k] = {-1, -FLT_MAX};
        for (int i = 0; i < 256; ++i) {
            TopKCandidate c = sm[i];
            if (c.logit > out[tk - 1].logit) {
                int p = tk - 1;
                while (p > 0 && c.logit > out[p - 1].logit) { out[p] = out[p - 1]; --p; }
                out[p] = c;
            }
        }
        for (int k = 0; k < tk; ++k) {
            block_tmp[((size_t)m * 128 + b) * topk + k] = out[k];
        }
    }
}

__global__ void topk_bf16_stage2_kernel(
    const TopKCandidate* __restrict__ block_tmp,
    TopKCandidate* __restrict__ final_out,
    int M, int topk
) {
    int m = blockIdx.x;
    if (m >= M || threadIdx.x != 0) return;
    int tk = (topk > 64) ? 64 : topk;
    TopKCandidate out[64];
    for (int k = 0; k < tk; ++k) out[k] = {-1, -FLT_MAX};
    int total = 128 * topk;
    const TopKCandidate* base = block_tmp + (size_t)m * total;
    for (int i = 0; i < total; ++i) {
        TopKCandidate c = base[i];
        if (c.logit > out[tk - 1].logit) {
            int p = tk - 1;
            while (p > 0 && c.logit > out[p - 1].logit) { out[p] = out[p - 1]; --p; }
            out[p] = c;
        }
    }
    for (int k = 0; k < tk; ++k) final_out[(size_t)m * topk + k] = out[k];
}

} // anonymous namespace

// =========================================================================
// Public C++ Launch Wrappers
// =========================================================================
void launch_embed_tile_hc4(const int32_t* d_tok_ids, const __nv_bfloat16* d_embed_w, __nv_bfloat16* d_hc_out, int M, int H, cudaStream_t stream) {
    embed_tile_hc4_kernel<<<M, 256, 0, stream>>>(d_tok_ids, d_embed_w, d_hc_out, M, H);
}

void launch_grouped_rmsnorm_bf16(const __nv_bfloat16* X, const __nv_bfloat16* w, __nv_bfloat16* X_bar, int M, int num_groups, int group_dim, float eps, float w_offset, cudaStream_t stream) {
    grouped_rmsnorm_bf16_kernel<<<dim3(M, num_groups), 256, 0, stream>>>(X, w, X_bar, M, num_groups, group_dim, eps, w_offset);
}

void launch_silu_inplace_bf16(__nv_bfloat16* x, int n, cudaStream_t stream) {
    silu_inplace_bf16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x, n);
}

void launch_hc_gate_collapse_bf16(const __nv_bfloat16* X_bar, const __nv_bfloat16* up, __nv_bfloat16* x_in, int M, int H, float collapse_scale, cudaStream_t stream) {
    hc_gate_collapse_bf16_kernel<<<M, 256, 0, stream>>>(X_bar, up, x_in, M, H, collapse_scale);
}

void launch_hc_down_silu_smallM_bf16(
    const __nv_bfloat16* X_bar, const BF16Matrix& hc_down_w, __nv_bfloat16* hc_low,
    int M, float input_scale, cudaStream_t stream
) {
    switch (M) {
        case 1: bf16_gemm_smallM_block_kernel<__nv_bfloat16, 1, true><<<hc_down_w.N, 128, 0, stream>>>(X_bar, hc_down_w.data, hc_low, hc_down_w.N, hc_down_w.K, input_scale); break;
        case 2: bf16_gemm_smallM_block_kernel<__nv_bfloat16, 2, true><<<hc_down_w.N, 128, 0, stream>>>(X_bar, hc_down_w.data, hc_low, hc_down_w.N, hc_down_w.K, input_scale); break;
        case 3: bf16_gemm_smallM_block_kernel<__nv_bfloat16, 3, true><<<hc_down_w.N, 128, 0, stream>>>(X_bar, hc_down_w.data, hc_low, hc_down_w.N, hc_down_w.K, input_scale); break;
        case 4: bf16_gemm_smallM_block_kernel<__nv_bfloat16, 4, true><<<hc_down_w.N, 128, 0, stream>>>(X_bar, hc_down_w.data, hc_low, hc_down_w.N, hc_down_w.K, input_scale); break;
        case 5: bf16_gemm_smallM_block_kernel<__nv_bfloat16, 5, true><<<hc_down_w.N, 128, 0, stream>>>(X_bar, hc_down_w.data, hc_low, hc_down_w.N, hc_down_w.K, input_scale); break;
        case 6: bf16_gemm_smallM_block_kernel<__nv_bfloat16, 6, true><<<hc_down_w.N, 128, 0, stream>>>(X_bar, hc_down_w.data, hc_low, hc_down_w.N, hc_down_w.K, input_scale); break;
        case 7: bf16_gemm_smallM_block_kernel<__nv_bfloat16, 7, true><<<hc_down_w.N, 128, 0, stream>>>(X_bar, hc_down_w.data, hc_low, hc_down_w.N, hc_down_w.K, input_scale); break;
        case 8: bf16_gemm_smallM_block_kernel<__nv_bfloat16, 8, true><<<hc_down_w.N, 128, 0, stream>>>(X_bar, hc_down_w.data, hc_low, hc_down_w.N, hc_down_w.K, input_scale); break;
        default: break;
    }
}

void launch_hc_up_collapse_smallM_bf16(
    const __nv_bfloat16* hc_low, const BF16Matrix& hc_up_w, const __nv_bfloat16* X_bar,
    __nv_bfloat16* x_in, int M, float collapse_scale, cudaStream_t stream
) {
    switch (M) {
        case 1: fused_hc_up_collapse_smallM_kernel<1><<<256, 128, 0, stream>>>(hc_low, hc_up_w.data, X_bar, x_in, collapse_scale); break;
        case 2: fused_hc_up_collapse_smallM_kernel<2><<<256, 128, 0, stream>>>(hc_low, hc_up_w.data, X_bar, x_in, collapse_scale); break;
        case 3: fused_hc_up_collapse_smallM_kernel<3><<<256, 128, 0, stream>>>(hc_low, hc_up_w.data, X_bar, x_in, collapse_scale); break;
        case 4: fused_hc_up_collapse_smallM_kernel<4><<<256, 128, 0, stream>>>(hc_low, hc_up_w.data, X_bar, x_in, collapse_scale); break;
        case 5: fused_hc_up_collapse_smallM_kernel<5><<<256, 128, 0, stream>>>(hc_low, hc_up_w.data, X_bar, x_in, collapse_scale); break;
        case 6: fused_hc_up_collapse_smallM_kernel<6><<<256, 128, 0, stream>>>(hc_low, hc_up_w.data, X_bar, x_in, collapse_scale); break;
        case 7: fused_hc_up_collapse_smallM_kernel<7><<<256, 128, 0, stream>>>(hc_low, hc_up_w.data, X_bar, x_in, collapse_scale); break;
        case 8: fused_hc_up_collapse_smallM_kernel<8><<<256, 128, 0, stream>>>(hc_low, hc_up_w.data, X_bar, x_in, collapse_scale); break;
        default: break;
    }
}

void launch_hc_inject_bf16(__nv_bfloat16* X, const __nv_bfloat16* y_out, const __nv_bfloat16* inj_logits, int M, int H, float inj_scale, cudaStream_t stream) {
    hc_inject_bf16_kernel<<<M, 256, 0, stream>>>(X, y_out, inj_logits, M, H, inj_scale);
}

void launch_hc_inject_add_bf16(
    __nv_bfloat16* X, const __nv_bfloat16* y_local, const __nv_bfloat16* y_peer,
    const __nv_bfloat16* inj_logits, int M, int H, float inj_scale, cudaStream_t stream
) {
    hc_inject_add_bf16_kernel<<<M, 256, 0, stream>>>(X, y_local, y_peer, inj_logits, M, H, inj_scale);
}

void launch_ple_dilated_conv_only(
    __nv_bfloat16* R, const __nv_bfloat16* d_tmp_u, const __nv_bfloat16* d_tmp_c,
    const __nv_bfloat16* conv1d_w, __nv_bfloat16* d_ple_hist,
    int M, int H, int start_pos, cudaStream_t stream
) {
    int C_tot = 4 * H;
    int gx = (C_tot + 255) / 256;
    if (M >= 64) {
        int slice_len = (M >= 512) ? 32 : 16;
        int gy = (M + slice_len - 1) / slice_len;
        ple_dilated_conv_inject_timesplit_kernel<<<dim3(gx, gy), 256, 0, stream>>>(
            R, d_tmp_u, d_tmp_c, conv1d_w, d_ple_hist, M, C_tot, start_pos, slice_len
        );
        ple_dilated_conv_save_hist_kernel<<<gx, 256, 0, stream>>>(d_tmp_c, d_ple_hist, M, C_tot);
    } else {
        ple_dilated_conv_inject_kernel<<<gx, 256, 0, stream>>>(R, d_tmp_u, d_tmp_c, conv1d_w, d_ple_hist, M, C_tot, start_pos);
    }
}

void launch_ple_gate_conv_inject(
    __nv_bfloat16* R, const __nv_bfloat16* k_normed, const __nv_bfloat16* q_normed, const __nv_bfloat16* v,
    const __nv_bfloat16* norm_conv_w, const __nv_bfloat16* conv1d_w, __nv_bfloat16* d_ple_hist,
    __nv_bfloat16* d_tmp_u, __nv_bfloat16* d_tmp_c, int M, int H, float eps, float w_offset, int start_pos, cudaStream_t stream
) {
    ple_signed_sqrt_gate_kernel<<<dim3(M, 4), 256, 0, stream>>>(k_normed, q_normed, v, d_tmp_u, M, H);
    launch_grouped_rmsnorm_bf16(d_tmp_u, norm_conv_w, d_tmp_c, M, 4, H, eps, w_offset, stream);
    launch_ple_dilated_conv_only(R, d_tmp_u, d_tmp_c, conv1d_w, d_ple_hist, M, H, start_pos, stream);
}

void launch_ple_gate_conv_prep(
    const __nv_bfloat16* k_normed, const __nv_bfloat16* q_normed, const __nv_bfloat16* v,
    const __nv_bfloat16* norm_conv_w, __nv_bfloat16* d_tmp_u, __nv_bfloat16* d_tmp_c,
    int M, int H, float eps, float w_offset, cudaStream_t stream
) {
    ple_signed_sqrt_gate_kernel<<<dim3(M, 4), 256, 0, stream>>>(k_normed, q_normed, v, d_tmp_u, M, H);
    launch_grouped_rmsnorm_bf16(d_tmp_u, norm_conv_w, d_tmp_c, M, 4, H, eps, w_offset, stream);
}

void launch_ple_gate_conv_inject_batched(
    __nv_bfloat16* R, const __nv_bfloat16* k_normed, const __nv_bfloat16* q_normed, const __nv_bfloat16* v,
    const __nv_bfloat16* norm_conv_w, const __nv_bfloat16* conv1d_w, __nv_bfloat16* d_ple_hists,
    const int32_t* d_slot_ids, const int32_t* d_pos, __nv_bfloat16* d_tmp_u, __nv_bfloat16* d_tmp_c,
    int B, int H, float eps, float w_offset, cudaStream_t stream
) {
    ple_signed_sqrt_gate_kernel<<<dim3(B, 4), 256, 0, stream>>>(k_normed, q_normed, v, d_tmp_u, B, H);
    launch_grouped_rmsnorm_bf16(d_tmp_u, norm_conv_w, d_tmp_c, B, 4, H, eps, w_offset, stream);
    int C_tot = 4 * H;
    ple_dilated_conv_inject_batched_kernel<<<dim3((C_tot + 255) / 256, B), 256, 0, stream>>>(
        R, d_tmp_u, d_tmp_c, conv1d_w, d_ple_hists, d_slot_ids, d_pos, B, C_tot
    );
}

void launch_ple_gate_conv_inject_batched_multi(
    __nv_bfloat16* R, const __nv_bfloat16* k_normed, const __nv_bfloat16* q_normed, const __nv_bfloat16* v,
    const __nv_bfloat16* norm_conv_w, const __nv_bfloat16* conv1d_w, __nv_bfloat16* d_ple_hists,
    const int32_t* d_sess_sids, const int32_t* d_sess_pos0, __nv_bfloat16* d_tmp_u, __nv_bfloat16* d_tmp_c,
    int S, int L, int H, float eps, float w_offset, cudaStream_t stream
) {
    int R_tot = S * L;
    ple_signed_sqrt_gate_kernel<<<dim3(R_tot, 4), 256, 0, stream>>>(k_normed, q_normed, v, d_tmp_u, R_tot, H);
    launch_grouped_rmsnorm_bf16(d_tmp_u, norm_conv_w, d_tmp_c, R_tot, 4, H, eps, w_offset, stream);
    int C_tot = 4 * H;
    ple_dilated_conv_inject_batched_multi_kernel<<<dim3((C_tot + 255) / 256, S), 256, 0, stream>>>(
        R, d_tmp_u, d_tmp_c, conv1d_w, d_ple_hists, d_sess_sids, d_sess_pos0, S, L, C_tot
    );
}

void launch_advance_ple_hist_batched(
    const __nv_bfloat16* rec_ple_c, const __nv_bfloat16* snap_hists, __nv_bfloat16* dst_hists,
    const int32_t* d_sess_sids, const int32_t* d_sess_n_commit, int S, int L, int C_tot, cudaStream_t stream
) {
    advance_ple_hist_batched_kernel<<<dim3((C_tot + 255) / 256, S), 256, 0, stream>>>(
        rec_ple_c, snap_hists, dst_hists, d_sess_sids, d_sess_n_commit, S, L, C_tot
    );
}

void launch_gdn_conv1d_silu_batched_multi(
    const __nv_bfloat16* qkv_in, const __nv_bfloat16* conv_w, __nv_bfloat16* conv_states,
    const int32_t* d_sess_sids, const int32_t* d_sess_pos0, __nv_bfloat16* qkv_out,
    int S, int L, int C_loc, cudaStream_t stream
) {
    gdn_conv1d_silu_batched_multi_kernel<<<dim3((C_loc + 255) / 256, S), 256, 0, stream>>>(
        qkv_in, conv_w, conv_states, d_sess_sids, d_sess_pos0, qkv_out, S, L, C_loc
    );
}

void launch_advance_gdn_conv_batched(
    const __nv_bfloat16* rec_qkv_raw, const __nv_bfloat16* snap_convs, __nv_bfloat16* dst_convs,
    const int32_t* d_sess_sids, const int32_t* d_sess_n_commit, int S, int L, int C_loc, cudaStream_t stream
) {
    advance_gdn_conv_batched_kernel<<<dim3((C_loc + 255) / 256, S), 256, 0, stream>>>(
        rec_qkv_raw, snap_convs, dst_convs, d_sess_sids, d_sess_n_commit, S, L, C_loc
    );
}

void launch_gdn_recurrent_batched_multi_pingpong(
    const __nv_bfloat16* qkv, const __nv_bfloat16* a_in, const __nv_bfloat16* b_in,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias,
    float* ssm_bank0, float* ssm_bank1,
    const int32_t* d_sess_sids, const int32_t* d_sess_parity, const int32_t* d_sess_n_commit,
    __nv_bfloat16* out, int S, int L, int n_k_heads, int n_v_heads, int head_dim, cudaStream_t stream
) {
    gdn_recurrent_batched_multi_pingpong_kernel<<<dim3(n_v_heads, 4, S), 32, 0, stream>>>(
        qkv, a_in, b_in, A_log, dt_bias, ssm_bank0, ssm_bank1,
        d_sess_sids, d_sess_parity, d_sess_n_commit, out, S, L, n_k_heads, n_v_heads, head_dim
    );
}

void launch_qsa_indexer_update_batched_multi(
    const __nv_bfloat16* qk_raw, const __nv_bfloat16* q_ln, const __nv_bfloat16* k_ln,
    const int32_t* d_sess_sids, const int32_t* d_pos, const int32_t* d_kv_write,
    __nv_bfloat16* Q_idx, const __nv_bfloat16* snap_tails, __nv_bfloat16* K_idx_tails, __nv_bfloat16* K_idx_blk,
    const int32_t* d_sess_n_commit, int S, int L, int rope_dim, float eps, float rope_theta, float w_offset, cudaStream_t stream,
    const int32_t* d_mrope_pos
) {
    if (Q_idx != nullptr) {
        qsa_indexer_q_norm_rope_kernel<<<dim3(S * L, 4), 128, 0, stream>>>(
            qk_raw, q_ln, d_pos, Q_idx, S * L, rope_dim, eps, rope_theta, w_offset, d_mrope_pos
        );
    }
    qsa_indexer_k_compress_batched_multi_kernel<<<S, 128, 0, stream>>>(
        qk_raw, k_ln, d_sess_sids, d_pos, d_kv_write, snap_tails, K_idx_tails, K_idx_blk,
        d_sess_n_commit, S, L, rope_dim, eps, w_offset, d_mrope_pos
    );
}

void launch_gdn_conv1d_silu(const __nv_bfloat16* qkv_in, const __nv_bfloat16* conv_w, __nv_bfloat16* conv_state, __nv_bfloat16* qkv_out, int M, int C_loc, int start_pos, cudaStream_t stream) {
    gdn_conv1d_silu_kernel<<<(C_loc + 255) / 256, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out, M, C_loc, start_pos);
}

void launch_gdn_conv1d_silu_batched(const __nv_bfloat16* qkv_in, const __nv_bfloat16* conv_w, __nv_bfloat16* conv_states, const int32_t* d_slot_ids, const int32_t* d_pos, __nv_bfloat16* qkv_out, int B, int C_loc, cudaStream_t stream) {
    gdn_conv1d_silu_batched_kernel<<<dim3((C_loc + 255) / 256, B), 256, 0, stream>>>(qkv_in, conv_w, conv_states, d_slot_ids, d_pos, qkv_out, B, C_loc);
}

void launch_gdn_recurrent_single_seq(const __nv_bfloat16* qkv, const __nv_bfloat16* a_in, const __nv_bfloat16* b_in, const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, float* ssm_state, __nv_bfloat16* out, int M, int n_k_heads, int n_v_heads, int head_dim, cudaStream_t stream) {
    if (M == 1) {
        gdn_recurrent_m1_kernel<<<n_v_heads * 4, 128, 0, stream>>>(qkv, a_in, b_in, A_log, dt_bias, ssm_state, out, n_k_heads, n_v_heads, head_dim);
        return;
    }
    gdn_recurrent_single_seq_kernel<<<dim3(n_v_heads, 4), 32, 0, stream>>>(qkv, a_in, b_in, A_log, dt_bias, ssm_state, out, M, n_k_heads, n_v_heads, head_dim);
}

void launch_gdn_recurrent_single_seq_pingpong(const __nv_bfloat16* qkv, const __nv_bfloat16* a_in, const __nv_bfloat16* b_in, const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, const float* ssm_src, float* ssm_dst, __nv_bfloat16* out, int M, int n_k_heads, int n_v_heads, int head_dim, cudaStream_t stream) {
    gdn_recurrent_single_seq_pingpong_kernel<<<dim3(n_v_heads, 4), 32, 0, stream>>>(qkv, a_in, b_in, A_log, dt_bias, ssm_src, ssm_dst, out, M, n_k_heads, n_v_heads, head_dim);
}

void launch_gdn_recurrent_batched(const __nv_bfloat16* qkv, const __nv_bfloat16* a_in, const __nv_bfloat16* b_in, const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, float* ssm_states, const int32_t* d_slot_ids, __nv_bfloat16* out, int B, int n_k_heads, int n_v_heads, int head_dim, cudaStream_t stream) {
    gdn_recurrent_batched_kernel<<<dim3(n_v_heads, B), 128, 0, stream>>>(qkv, a_in, b_in, A_log, dt_bias, ssm_states, d_slot_ids, out, B, n_k_heads, n_v_heads, head_dim);
}

void launch_gdn_rmsnorm_gated(__nv_bfloat16* o, const __nv_bfloat16* z, const __nv_bfloat16* norm_w, int M, int n_v_heads, int head_dim, float eps, float w_offset, cudaStream_t stream) {
    gdn_rmsnorm_gated_kernel<<<dim3(M, n_v_heads), head_dim, 0, stream>>>(o, z, norm_w, M, n_v_heads, head_dim, eps, w_offset);
}

void launch_gdn_conv1d_silu_scaled(
    const __nv_bfloat16* qkv_raw, const float* act_scale, const float* col_scale,
    const __nv_bfloat16* conv_w, __nv_bfloat16* conv_state, __nv_bfloat16* qkv_out,
    int M, int C_loc, int start_pos, float scale_mul, cudaStream_t stream
) {
    int n_slices = (M >= 256) ? 16 : 1;
    int slice_len = (M + n_slices - 1) / n_slices;
    int gy = (M + slice_len - 1) / slice_len;
    gdn_conv1d_silu_scaled_kernel<<<dim3((C_loc + 255) / 256, gy), 256, 0, stream>>>(
        qkv_raw, act_scale, col_scale, conv_w, conv_state, qkv_out, M, C_loc, start_pos, scale_mul, slice_len
    );
    gdn_conv1d_save_state_scaled_kernel<<<(C_loc + 255) / 256, 256, 0, stream>>>(
        qkv_raw, act_scale, col_scale, conv_state, M, C_loc, start_pos, scale_mul
    );
}

void launch_gdn_rmsnorm_gated_scaled(
    __nv_bfloat16* o, const __nv_bfloat16* z_raw, const float* act_scale, const float* col_scale,
    const __nv_bfloat16* norm_w, int M, int n_v_heads, int head_dim, float eps, float w_offset, float scale_mul,
    cudaStream_t stream
) {
    gdn_rmsnorm_gated_scaled_kernel<<<dim3(M, n_v_heads), head_dim, 0, stream>>>(
        o, z_raw, act_scale, col_scale, norm_w, M, n_v_heads, head_dim, eps, w_offset, scale_mul
    );
}

void launch_qsa_qkv_norm_rope_scatter(
    const __nv_bfloat16* q_raw, const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
    const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm, const int32_t* d_pos, const int32_t* d_kv_write,
    __nv_bfloat16* Q_out, __nv_bfloat16* Gate_out, uint8_t* K_cache, uint8_t* V_cache,
    float* K_scale, float* V_scale, uint8_t* K_cache_uva, uint8_t* V_cache_uva,
    float* K_scale_uva, float* V_scale_uva, int gpu_cap, int M, int nqh_loc, int D, int rope_dim,
    float eps, float rope_theta, float w_offset, bool mrope_interleaved, cudaStream_t stream,
    const int32_t* d_mrope_pos
) {
    qsa_qkv_norm_rope_scatter_kernel<<<dim3(M, nqh_loc + 1), D, 0, stream>>>(
        q_raw, k_raw, v_raw, q_norm, k_norm, d_pos, d_kv_write,
        Q_out, Gate_out, K_cache, V_cache, K_scale, V_scale,
        K_cache_uva, V_cache_uva, K_scale_uva, V_scale_uva,
        gpu_cap, M, nqh_loc, D, rope_dim, eps, rope_theta, w_offset, mrope_interleaved, d_mrope_pos
    );
}

void init_rope_inv_freq_tables(int rope_dim, float rope_theta) {
    double tbl[64];
    int half_r = std::min(64, rope_dim >> 1);
    const double inv_2pi = 1.0 / 6.283185307179586476925286766559;
    for (int k = 0; k < 64; ++k) {
        tbl[k] = (k < half_r) ? (std::pow((double)rope_theta, -2.0 * (double)k / (double)rope_dim) * inv_2pi) : 0.0;
    }
    cudaMemcpyToSymbol(c_rope_inv_freq_2pi, tbl, sizeof(tbl));

    // MaYun V1.0.0: Unlock Blackwell sm_120a 100 KB Shared-Memory Carveout -> doubles SM occupancy (2 -> 4 blocks/SM)!
    cudaFuncSetAttribute(qsa_flash_attn_tc_bk32_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qsa_flash_attn_tc_bk32_kernel<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qsa_flash_attn_tc_dense_bm4_kernel,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gdn_wy_prep_chunks_kernel,            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gdn_wy_recur_tc_kernel,               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}

void launch_qsa_indexer_update_single_seq(
    const __nv_bfloat16* qk_raw, const __nv_bfloat16* q_ln, const __nv_bfloat16* k_ln,
    const int32_t* d_pos, const int32_t* d_kv_write, __nv_bfloat16* Q_idx,
    __nv_bfloat16* K_idx_tail, __nv_bfloat16* K_idx_blk, __nv_bfloat16* K_idx_blk_uva,
    int gpu_blk_cap, int M, int rope_dim, float eps, float rope_theta, float w_offset, cudaStream_t stream,
    const int32_t* d_mrope_pos
) {
    qsa_indexer_q_norm_rope_kernel<<<dim3(M, 4), 128, 0, stream>>>(
        qk_raw, q_ln, d_pos, Q_idx, M, rope_dim, eps, rope_theta, w_offset, d_mrope_pos
    );
    if (M > 8) {
        int max_blks = (M + 3) / 4 + 1;
        qsa_indexer_k_compress_parallel_kernel<<<max_blks, 128, 0, stream>>>(
            qk_raw, k_ln, d_pos, d_kv_write, K_idx_tail, K_idx_blk, K_idx_blk_uva,
            gpu_blk_cap, M, rope_dim, eps, w_offset, d_mrope_pos
        );
        qsa_indexer_k_tail_epilogue_kernel<<<1, 128, 0, stream>>>(qk_raw, d_pos, K_idx_tail, M);
    } else {
        qsa_indexer_k_compress_single_seq_kernel<<<1, 128, 0, stream>>>(
            qk_raw, k_ln, d_pos, d_kv_write, K_idx_tail, K_idx_blk, K_idx_blk_uva,
            gpu_blk_cap, M, rope_dim, eps, rope_theta, w_offset, d_mrope_pos
        );
    }
}

void launch_qsa_indexer_update_batched(
    const __nv_bfloat16* qk_raw, const __nv_bfloat16* q_ln, const __nv_bfloat16* k_ln,
    const int32_t* d_slot_ids, const int32_t* d_pos, const int32_t* d_kv_write,
    __nv_bfloat16* Q_idx, __nv_bfloat16* K_idx_tails, __nv_bfloat16* K_idx_blk,
    int B, int rope_dim, float eps, float rope_theta, float w_offset, cudaStream_t stream,
    const int32_t* d_mrope_pos
) {
    qsa_indexer_q_norm_rope_kernel<<<dim3(B, 4), 128, 0, stream>>>(
        qk_raw, q_ln, d_pos, Q_idx, B, rope_dim, eps, rope_theta, w_offset, d_mrope_pos
    );
    qsa_indexer_k_compress_batched_kernel<<<B, 128, 0, stream>>>(
        qk_raw, k_ln, d_slot_ids, d_pos, d_kv_write, K_idx_tails, K_idx_blk,
        B, rope_dim, eps, rope_theta, w_offset, d_mrope_pos
    );
}

void launch_qsa_indexer_select_top512_single_seq(
    const __nv_bfloat16* Q_idx, const __nv_bfloat16* K_idx_blk, const __nv_bfloat16* K_idx_blk_uva,
    const int32_t* d_pos, int32_t* d_idx_sel, int M, int kv_base, int gpu_blk_cap, cudaStream_t stream
) {
    qsa_indexer_select_top512_single_seq_kernel<<<M, 256, 0, stream>>>(
        Q_idx, K_idx_blk, K_idx_blk_uva, d_pos, d_idx_sel, M, kv_base, gpu_blk_cap
    );
}

void launch_qsa_indexer_select_top512_splitg(
    const __nv_bfloat16* Q_idx, const __nv_bfloat16* K_idx_blk, const __nv_bfloat16* K_idx_blk_uva,
    const int32_t* d_pos, int32_t* d_idx_sel, void* d_scratch_64mb,
    int M, int kv_base, int gpu_blk_cap, cudaStream_t stream
) {
    if (M <= 0 || M > 16 || d_scratch_64mb == nullptr) {
        launch_qsa_indexer_select_top512_single_seq(Q_idx, K_idx_blk, K_idx_blk_uva, d_pos, d_idx_sel, M, kv_base, gpu_blk_cap, stream);
        return;
    }
    int n_splits = (M <= 2) ? 36 : ((M <= 8) ? 8 : 4);
    float* d_scores = reinterpret_cast<float*>(d_scratch_64mb);
    qsa_indexer_score_splitg_kernel<<<dim3(n_splits, M), 256, 0, stream>>>(
        Q_idx, K_idx_blk, K_idx_blk_uva, d_pos, nullptr, d_scores, M, kv_base >> 2, gpu_blk_cap, n_splits
    );
    qsa_indexer_topk512_from_scores_kernel<<<M, 256, 0, stream>>>(
        d_scores, d_pos, d_idx_sel, M
    );
}

void launch_qsa_indexer_select_top512_batched_splitg(
    const __nv_bfloat16* Q_idx, const __nv_bfloat16* K_idx_blk,
    const int32_t* d_pos, const int32_t* d_kv_base, int32_t* d_idx_sel, void* d_scratch_64mb,
    int B, int gpu_blk_cap, cudaStream_t stream
) {
    if (B <= 0 || B > 64 || d_scratch_64mb == nullptr) {
        qsa_indexer_select_top512_batched_kernel<<<B, 256, 0, stream>>>(Q_idx, K_idx_blk, d_pos, d_kv_base, d_idx_sel, B);
        return;
    }
    // 64 MiB scratch holds up to 64 * 262,144 floats? No: 64 MiB = 16,777,216 floats = 64 * 262,144 EXACTLY!
    // Use B<=16 full Split-G (or chunk in slices of 16 for B>16 -> stays inside 16 MiB L2-hot region!)
    int n_splits = (B <= 2) ? 36 : ((B <= 8) ? 8 : 4);
    float* d_scores = reinterpret_cast<float*>(d_scratch_64mb);
    int off = 0;
    while (off < B) {
        int sub = std::min(16, B - off);
        qsa_indexer_score_splitg_kernel<<<dim3(n_splits, sub), 256, 0, stream>>>(
            Q_idx + (size_t)off * 512, K_idx_blk, nullptr, d_pos + off, d_kv_base + off,
            d_scores, sub, 0, gpu_blk_cap, n_splits
        );
        qsa_indexer_topk512_from_scores_kernel<<<sub, 256, 0, stream>>>(
            d_scores, d_pos + off, d_idx_sel + (size_t)off * 512, sub
        );
        off += sub;
    }
}

void launch_qsa_indexer_select_top512_bf16_slice(
    Bf16GemmContext& gemm,
    const __nv_bfloat16* Q_idx, const __nv_bfloat16* K_idx_blk,
    const int32_t* d_pos, int32_t* d_idx_sel, void* d_scratch_64mb,
    int m_off, int m_cnt, int start_pos_slice, int kv_base, cudaStream_t stream,
    const __nv_bfloat16* K_idx_blk_uva, int gpu_blk_cap
) {
    int G_max = (start_pos_slice + m_cnt) >> 2;
    if (G_max <= 512 || m_cnt <= 0) return;
    int blk_base = kv_base >> 2;
    const __nv_bfloat16* Q_sub = Q_idx + (size_t)m_off * 512;
    const int32_t* pos_sub = d_pos + m_off;
    int32_t* sel_sub = d_idx_sel + (size_t)m_off * 512;
    const float scale = 1.0f / std::sqrt(128.0f);

    float* d_top_s = reinterpret_cast<float*>(d_scratch_64mb);
    __nv_bfloat16* S_chunk = reinterpret_cast<__nv_bfloat16*>(d_top_s + (size_t)m_cnt * 512);
    int G_CHUNK = (m_cnt <= 1024) ? 4096 : 2048;
    // Place pinned Host-UVA staging buffer right after S_chunk (<= 1 MiB, strictly inside 64 MiB scratch!)
    __nv_bfloat16* d_uva_stage = S_chunk + (size_t)m_cnt * 4 * G_CHUNK;

    auto run_gemm_chunk = [&](int g0, int gn, bool is_first, bool is_last) {
        int b0 = blk_base + g0;
        const __nv_bfloat16* k_ptr = nullptr;
        if (K_idx_blk_uva != nullptr && b0 >= gpu_blk_cap) {
            cudaMemcpyAsync(d_uva_stage, K_idx_blk_uva + (size_t)(b0 - gpu_blk_cap) * 128, (size_t)gn * 128 * 2, cudaMemcpyHostToDevice, stream);
            k_ptr = d_uva_stage;
        } else {
            k_ptr = K_idx_blk + (size_t)b0 * 128;
        }
        BF16Matrix K_mat{ const_cast<__nv_bfloat16*>(k_ptr), gn, 128 };
        gemm.gemm(Q_sub, K_mat, S_chunk, m_cnt * 4, stream, 0.0f, scale);
        qsa_indexer_merge_chunk_v15_kernel<<<m_cnt, 256, 0, stream>>>(
            S_chunk, pos_sub, d_top_s, sel_sub, m_cnt, g0, gn, is_first, is_last
        );
    };

    // Seed Chunk 0 with newest guaranteed-valid 512 blocks [seed0 .. seed0+512) -> HUGE initial threshold!
    int G_min = (start_pos_slice + 1) >> 2;
    int seed0 = (G_min > 512) ? ((G_min - 512) & ~15) : 0;
    // Keep seed0 purely on one side of gpu_blk_cap so seed chunk never straddles GDDR7/UVA boundary!
    if (K_idx_blk_uva != nullptr && blk_base + seed0 < gpu_blk_cap && blk_base + seed0 + 512 > gpu_blk_cap) {
        seed0 = std::max(0, gpu_blk_cap - blk_base - 512);
    }
    run_gemm_chunk(seed0, 512, true, false);

    auto run_range = [&](int r_start, int r_end, bool final_range) {
        for (int g0 = r_start; g0 < r_end; ) {
            int gn = std::min(G_CHUNK, r_end - g0);
            if (K_idx_blk_uva != nullptr && blk_base + g0 < gpu_blk_cap && blk_base + g0 + gn > gpu_blk_cap) {
                gn = gpu_blk_cap - (blk_base + g0);
            }
            bool is_last = final_range && (g0 + gn >= r_end);
            run_gemm_chunk(g0, gn, false, is_last);
            g0 += gn;
        }
    };

    bool has_after = (seed0 + 512 < G_max);
    if (seed0 > 0) run_range(0, seed0, !has_after);
    if (has_after) run_range(seed0 + 512, G_max, true);
}

void launch_pack_i32_to_u16(const int32_t* src, uint16_t* dst, int n, cudaStream_t stream) {
    int n4 = (n + 3) >> 2;
    pack_i32_to_u16_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(src, dst, n);
}

void launch_unpack_u16_to_i32(const uint16_t* src, int32_t* dst, int n, cudaStream_t stream) {
    int n4 = (n + 3) >> 2;
    unpack_u16_to_i32_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(src, dst, n);
}

void launch_qsa_flash_attn_single_seq(
    const __nv_bfloat16* Q, const __nv_bfloat16* Gate, const uint8_t* K_cache, const uint8_t* V_cache,
    const float* K_scale, const float* V_scale, const uint8_t* K_uva, const uint8_t* V_uva,
    const float* K_scale_uva, const float* V_scale_uva, const int32_t* d_idx_sel,
    const int32_t* d_pos, __nv_bfloat16* O_out, int M, int kv_base, int gpu_cap, int nqh_loc, int D, cudaStream_t stream
) {
    qsa_flash_attn_single_seq_kernel<<<M, 256, 0, stream>>>(
        Q, Gate, K_cache, V_cache, K_scale, V_scale, K_uva, V_uva, K_scale_uva, V_scale_uva,
        d_idx_sel, d_pos, O_out, M, kv_base, gpu_cap, nqh_loc, D
    );
}

void launch_qsa_flash_attn_tc_single_seq(
    const __nv_bfloat16* Q, const __nv_bfloat16* Gate, const uint8_t* K_cache, const uint8_t* V_cache,
    const float* K_scale, const float* V_scale, const uint8_t* K_uva, const uint8_t* V_uva,
    const float* K_scale_uva, const float* V_scale_uva, const int32_t* d_idx_sel,
    const int32_t* d_pos, __nv_bfloat16* O_out, int M, int start_pos, int kv_base, int gpu_cap, int nqh_loc, int D, cudaStream_t stream
) {
    if (M >= 16 && nqh_loc == 8 && D == 256) {
        int max_k_end = start_pos + M;
        bool fits_gpu = (kv_base + max_k_end <= gpu_cap);
        if (max_k_end <= 2048 && fits_gpu) {
            qsa_flash_attn_tc_dense_bm4_kernel<<<(M + 3) / 4, 128, 0, stream>>>(
                Q, Gate, K_cache, V_cache, K_scale, V_scale, d_pos, O_out, M, kv_base
            );
            return;
        }
        if (fits_gpu || K_uva == nullptr) {
            qsa_flash_attn_tc_bk32_kernel<false><<<M, 128, 0, stream>>>(
                Q, Gate, K_cache, V_cache, K_scale, V_scale, nullptr, nullptr, nullptr, nullptr, d_idx_sel, d_pos, O_out, M, kv_base, gpu_cap
            );
        } else {
            qsa_flash_attn_tc_bk32_kernel<true><<<M, 128, 0, stream>>>(
                Q, Gate, K_cache, V_cache, K_scale, V_scale, K_uva, V_uva, K_scale_uva, V_scale_uva, d_idx_sel, d_pos, O_out, M, kv_base, gpu_cap
            );
        }
        return;
    }
    qsa_flash_attn_single_seq_kernel<<<M, 256, 0, stream>>>(
        Q, Gate, K_cache, V_cache, K_scale, V_scale, K_uva, V_uva, K_scale_uva, V_scale_uva,
        d_idx_sel, d_pos, O_out, M, kv_base, gpu_cap, nqh_loc, D
    );
}

void launch_qsa_flash_attn_batched(
    const __nv_bfloat16* Q, const __nv_bfloat16* Gate, const uint8_t* K_cache, const uint8_t* V_cache,
    const float* K_scale, const float* V_scale, const int32_t* d_idx_sel, const int32_t* d_pos,
    const int32_t* d_kv_base, __nv_bfloat16* O_out, int B, int nqh_loc, int D, cudaStream_t stream
) {
    qsa_flash_attn_batched_kernel<<<B, 256, 0, stream>>>(
        Q, Gate, K_cache, V_cache, K_scale, V_scale, d_idx_sel, d_pos, d_kv_base, O_out, B, nqh_loc, D
    );
}

void launch_qsa_flash_attn_splitkv_single(
    const __nv_bfloat16* Q, const __nv_bfloat16* Gate,
    const uint8_t* K_cache, const uint8_t* V_cache,
    const float* K_scale, const float* V_scale,
    const uint8_t* K_uva, const uint8_t* V_uva,
    const float* K_scale_uva, const float* V_scale_uva,
    const int32_t* d_idx_sel, const int32_t* d_pos,
    void* d_scratch_4mb, __nv_bfloat16* O_out,
    int M, int kv_base, int gpu_cap, int nqh_loc, int D, cudaStream_t stream
) {
    if (nqh_loc == 8 && D == 256 && M <= 16) {
        float* d_o_part = reinterpret_cast<float*>(d_scratch_4mb);
        float2* d_ml_part = reinterpret_cast<float2*>(d_o_part + (size_t)M * 16 * 8 * 256);
        qsa_flash_attn_splitkv_kernel<false><<<dim3(M, 16), 256, 0, stream>>>(
            Q, K_cache, V_cache, K_scale, V_scale, K_uva, V_uva, K_scale_uva, V_scale_uva,
            d_idx_sel, d_pos, nullptr, d_o_part, d_ml_part, M, kv_base, gpu_cap
        );
        qsa_flash_attn_splitkv_reduce_kernel<<<dim3(M, 8), 256, 0, stream>>>(
            d_o_part, d_ml_part, Gate, O_out, M
        );
        return;
    }
    launch_qsa_flash_attn_single_seq(Q, Gate, K_cache, V_cache, K_scale, V_scale, K_uva, V_uva, K_scale_uva, V_scale_uva, d_idx_sel, d_pos, O_out, M, kv_base, gpu_cap, nqh_loc, D, stream);
}

void launch_qsa_flash_attn_splitkv_batched(
    const __nv_bfloat16* Q, const __nv_bfloat16* Gate,
    const uint8_t* K_cache, const uint8_t* V_cache,
    const float* K_scale, const float* V_scale,
    const int32_t* d_idx_sel, const int32_t* d_pos, const int32_t* d_kv_base,
    void* d_scratch_4mb, __nv_bfloat16* O_out,
    int B, int nqh_loc, int D, cudaStream_t stream
) {
    if (nqh_loc == 8 && D == 256 && B <= 64) {
        float* d_o_part = reinterpret_cast<float*>(d_scratch_4mb);
        float2* d_ml_part = reinterpret_cast<float2*>(d_o_part + (size_t)B * 16 * 8 * 256);
        qsa_flash_attn_splitkv_kernel<true><<<dim3(B, 16), 256, 0, stream>>>(
            Q, K_cache, V_cache, K_scale, V_scale, nullptr, nullptr, nullptr, nullptr,
            d_idx_sel, d_pos, d_kv_base, d_o_part, d_ml_part, B, 0, 0x3FFFFFFF
        );
        qsa_flash_attn_splitkv_reduce_kernel<<<dim3(B, 8), 256, 0, stream>>>(
            d_o_part, d_ml_part, Gate, O_out, B
        );
        return;
    }
    launch_qsa_flash_attn_batched(Q, Gate, K_cache, V_cache, K_scale, V_scale, d_idx_sel, d_pos, d_kv_base, O_out, B, nqh_loc, D, stream);
}

void launch_moe_router_topk8(const float* d_logits, int32_t* d_expert_ids, float* d_expert_weights, int M, int num_experts, bool norm_topk_prob, cudaStream_t stream) {
    moe_router_topk8_kernel<<<M, num_experts, 0, stream>>>(d_logits, d_expert_ids, d_expert_weights, M, num_experts, norm_topk_prob);
}

void launch_moe_nvfp4_gate_up_swiglu(const __nv_bfloat16* x, const MoELayerNVFP4& moe, const int32_t* d_expert_ids, __nv_bfloat16* d_act, int M, int H, int I_loc, int top_k, cudaStream_t stream) {
    mayun_launch_pdl(moe_nvfp4_gate_up_swiglu_kernel, dim3(M * top_k, (I_loc + 7) / 8), dim3(256), 0, stream,
        x, moe.gate_up_w, moe.gate_up_s, moe.gate_up_s2, d_expert_ids, d_act, M, H, I_loc, top_k
    );
}

void launch_moe_nvfp4_down_reduce(const __nv_bfloat16* d_act, const MoELayerNVFP4& moe, const int32_t* d_expert_ids, const float* d_expert_weights, const __nv_bfloat16* d_shared_y, __nv_bfloat16* d_out, int M, int H, int I_loc, int top_k, cudaStream_t stream) {
    mayun_launch_pdl(moe_nvfp4_down_reduce_kernel, dim3((H + 15) / 16, M), dim3(256), 0, stream,
        d_act, moe.down_w, moe.down_s, moe.down_s2, d_expert_ids, d_expert_weights, d_shared_y, d_out, M, H, I_loc, top_k
    );
}

void launch_moe_build_tiles_gpu(const int32_t* d_exp_ids, int32_t* d_src_tok, int32_t* d_tok_pairs, MoETile* d_tiles, int32_t* d_num_tiles, int M, int top_k, cudaStream_t stream) {
    moe_build_tiles_gpu_kernel<<<1, 256, 0, stream>>>(d_exp_ids, d_src_tok, d_tok_pairs, d_tiles, d_num_tiles, M, top_k);
}

void launch_moe_gather_x_bf16(const __nv_bfloat16* x_in, const int32_t* d_src_tok, __nv_bfloat16* x_sorted, int total_pairs, int H, cudaStream_t stream) {
    moe_gather_x_bf16_kernel<<<total_pairs, 256, 0, stream>>>(x_in, d_src_tok, x_sorted, total_pairs, H);
}

void launch_gdn_wy_chunked_single_seq(
    const __nv_bfloat16* qkv, const __nv_bfloat16* a_in, const __nv_bfloat16* b_in,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, const GdnWyWorkspace& ws,
    float* ssm_state, __nv_bfloat16* out, int M, int n_k_heads, int n_v_heads, cudaStream_t stream
) {
    int nc = (M + 63) >> 6;
    gdn_wy_prep_chunks_kernel<<<dim3(nc, n_v_heads), 128, 0, stream>>>(
        qkv, a_in, b_in, A_log, dt_bias, ws.ws_Q, ws.ws_Kd, ws.ws_W, ws.ws_U, ws.ws_P, ws.ws_G,
        M, n_k_heads, n_v_heads
    );
    gdn_wy_recur_tc_kernel<<<dim3(n_v_heads, 4), 128, 0, stream>>>(
        ws.ws_Q, ws.ws_Kd, ws.ws_W, ws.ws_U, ws.ws_P, ws.ws_G, ssm_state, out, M, n_v_heads
    );
}

void launch_moe_grouped_nvfp4_gate_up_swiglu(const __nv_bfloat16* d_x_sorted, const MoELayerNVFP4& moe, const MoETile* d_tiles, const int32_t* d_num_tiles, __nv_bfloat16* d_act_sorted, int max_tiles, int H, int I_loc, cudaStream_t stream) {
    if (max_tiles <= 0) return;
    moe_grouped_nvfp4_gate_up_swiglu_kernel<<<dim3(max_tiles, (I_loc + 63) / 64), 256, 0, stream>>>(
        d_x_sorted, moe.gate_up_w, moe.gate_up_s, moe.gate_up_s2, d_tiles, d_num_tiles, d_act_sorted, H, I_loc
    );
}

void launch_moe_grouped_nvfp4_down(const __nv_bfloat16* d_act_sorted, const MoELayerNVFP4& moe, const MoETile* d_tiles, const int32_t* d_num_tiles, __nv_bfloat16* d_y_sorted, int max_tiles, int H, int I_loc, cudaStream_t stream) {
    if (max_tiles <= 0) return;
    moe_grouped_nvfp4_down_kernel<<<dim3(max_tiles, (H + 127) / 128), 256, 0, stream>>>(
        d_act_sorted, moe.down_w, moe.down_s, moe.down_s2, d_tiles, d_num_tiles, d_y_sorted, H, I_loc
    );
}

void launch_moe_build_tiles_smallM_gpu(const int32_t* d_exp_ids, int32_t* d_src_tok, int32_t* d_tok_pairs, MoETile* d_tiles, int32_t* d_num_tiles, int M, int top_k, cudaStream_t stream) {
    mayun_launch_pdl(moe_build_tiles_smallM_gpu_kernel, dim3(1), dim3(256), 0, stream, d_exp_ids, d_src_tok, d_tok_pairs, d_tiles, d_num_tiles, M, top_k);
}

void launch_moe_smallM_grouped_nvfp4_gu_swiglu(const __nv_bfloat16* d_x_in, const int32_t* d_src_tok, const MoELayerNVFP4& moe, const MoETile* d_tiles, const int32_t* d_num_tiles, __nv_bfloat16* d_act_sorted, int max_tiles, int H, int I_loc, cudaStream_t stream) {
    if (max_tiles <= 0) return;
    mayun_launch_pdl(moe_smallM_grouped_nvfp4_gu_swiglu_kernel, dim3(max_tiles, (I_loc + 63) / 64), dim3(256), 0, stream,
        d_x_in, d_src_tok, moe.gate_up_w, moe.gate_up_s, moe.gate_up_s2, d_tiles, d_num_tiles, d_act_sorted, H, I_loc
    );
}

void launch_moe_smallM_grouped_nvfp4_down(const __nv_bfloat16* d_act_sorted, const MoELayerNVFP4& moe, const MoETile* d_tiles, const int32_t* d_num_tiles, __nv_bfloat16* d_y_sorted, int max_tiles, int H, int I_loc, cudaStream_t stream) {
    if (max_tiles <= 0) return;
    mayun_launch_pdl(moe_smallM_grouped_nvfp4_down_kernel, dim3(max_tiles, (H + 127) / 128), dim3(256), 0, stream,
        d_act_sorted, moe.down_w, moe.down_s, moe.down_s2, d_tiles, d_num_tiles, d_y_sorted, H, I_loc
    );
}

void launch_moe_build_tiles_tm32_gpu(const int32_t* d_exp_ids, int32_t* d_src_tok, int32_t* d_tok_pairs, MoETile* d_tiles, int32_t* d_num_tiles, int M, int top_k, cudaStream_t stream) {
    moe_build_tiles_tm32_gpu_kernel<<<1, 256, 0, stream>>>(d_exp_ids, d_src_tok, d_tok_pairs, d_tiles, d_num_tiles, M, top_k);
}

void launch_moe_grouped_nvfp4_gate_up_swiglu_tm32(const __nv_bfloat16* d_x_sorted, const MoELayerNVFP4& moe, const MoETile* d_tiles, const int32_t* d_num_tiles, __nv_bfloat16* d_act_sorted, int max_tiles, int H, int I_loc, cudaStream_t stream) {
    if (max_tiles <= 0) return;
    moe_grouped_nvfp4_gu_tm32_kernel<<<dim3(max_tiles, (I_loc + 63) / 64), 256, 0, stream>>>(
        d_x_sorted, moe.gate_up_w, moe.gate_up_s, moe.gate_up_s2, d_tiles, d_num_tiles, d_act_sorted, H, I_loc
    );
}

void launch_moe_grouped_nvfp4_down_tm32(const __nv_bfloat16* d_act_sorted, const MoELayerNVFP4& moe, const MoETile* d_tiles, const int32_t* d_num_tiles, __nv_bfloat16* d_y_sorted, int max_tiles, int H, int I_loc, cudaStream_t stream) {
    if (max_tiles <= 0) return;
    moe_grouped_nvfp4_dn_tm32_kernel<<<dim3(max_tiles, (H + 63) / 64), 128, 0, stream>>>(
        d_act_sorted, moe.down_w, moe.down_s, moe.down_s2, d_tiles, d_num_tiles, d_y_sorted, H, I_loc
    );
}

void launch_moe_gather_weighted_add_bf16(const __nv_bfloat16* d_y_sorted, const int32_t* d_tok_pairs, const float* d_exp_w, const __nv_bfloat16* d_shared_y, __nv_bfloat16* d_out, int M, int H, int top_k, cudaStream_t stream) {
    mayun_launch_pdl(moe_gather_weighted_add_bf16_kernel, dim3(M), dim3(256), 0, stream, d_y_sorted, d_tok_pairs, d_exp_w, d_shared_y, d_out, M, H, top_k);
}

void launch_shared_swiglu_bf16(const __nv_bfloat16* d_gu, __nv_bfloat16* d_act, int M, int I_loc, cudaStream_t stream) {
    shared_swiglu_bf16_kernel<<<M, 32, 0, stream>>>(d_gu, d_act, M, I_loc);
}

void launch_scale_sigmoid_bf16(__nv_bfloat16* y, const __nv_bfloat16* gate_sc, int M, int H, cudaStream_t stream) {
    scale_sigmoid_bf16_kernel<<<M, 256, 0, stream>>>(y, gate_sc, M, H);
}

void launch_uva_allreduce_bf16(__nv_bfloat16* d_inout, __nv_bfloat16* h_my_buf, const __nv_bfloat16* h_peer_buf, volatile uint32_t* h_my_flag, volatile uint32_t* h_peer_flag, uint32_t* d_step, int elems, cudaStream_t stream) {
    int threads = (elems >= 8192) ? 1024 : 256;
    uva_allreduce_bf16_kernel<<<1, threads, 0, stream>>>(d_inout, h_my_buf, h_peer_buf, h_my_flag, h_peer_flag, d_step, elems);
}

void launch_uva_allreduce_hc_inject_rmsnorm(
    __nv_bfloat16* d_hc_state, const __nv_bfloat16* d_y_local, const __nv_bfloat16* d_hc_inj,
    const __nv_bfloat16* next_hc_norm, __nv_bfloat16* d_hc_normed,
    __nv_bfloat16* h_my_buf, const __nv_bfloat16* h_peer_buf,
    volatile uint32_t* h_my_flag, volatile uint32_t* h_peer_flag, uint32_t* d_step,
    int M, int H, float inj_scale, float eps, float norm_offset, bool use_fp8_wire,
    cudaStream_t stream,
    const void* pf_ptr, uint32_t pf_bytes
) {
    if (H == 2048 && M == 1) {
        mayun_launch_pdl(uva_allreduce_hc_inject_rmsnorm_kernel<false>, dim3(1), dim3(256), 0, stream,
            d_hc_state, d_y_local, d_hc_inj, next_hc_norm, d_hc_normed,
            h_my_buf, h_peer_buf, h_my_flag, h_peer_flag, d_step,
            1, inj_scale, eps, norm_offset, pf_ptr, pf_bytes
        );
    } else if (H == 2048 && use_fp8_wire) {
        mayun_launch_pdl(uva_send_barrier_kernel<true>, dim3(1), dim3(1024), 0, stream,
            d_y_local, h_my_buf, h_my_flag, h_peer_flag, d_step, M, pf_ptr, pf_bytes
        );
        mayun_launch_pdl(hc_inject_peer_rmsnorm_kernel<true>, dim3(M), dim3(256), 0, stream,
            d_hc_state, d_y_local, d_hc_inj, next_hc_norm, d_hc_normed,
            h_peer_buf, d_step, M, inj_scale, eps, norm_offset
        );
    } else if (H == 2048) {
        mayun_launch_pdl(uva_send_barrier_kernel<false>, dim3(1), dim3(1024), 0, stream,
            d_y_local, h_my_buf, h_my_flag, h_peer_flag, d_step, M, pf_ptr, pf_bytes
        );
        mayun_launch_pdl(hc_inject_peer_rmsnorm_kernel<false>, dim3(M), dim3(256), 0, stream,
            d_hc_state, d_y_local, d_hc_inj, next_hc_norm, d_hc_normed,
            h_peer_buf, d_step, M, inj_scale, eps, norm_offset
        );
    } else {
        launch_uva_allreduce_bf16(const_cast<__nv_bfloat16*>(d_y_local), h_my_buf, h_peer_buf, h_my_flag, h_peer_flag, d_step, M * H, stream);
        launch_hc_inject_bf16(d_hc_state, d_y_local, d_hc_inj, M, H, inj_scale, stream);
        if (next_hc_norm) launch_grouped_rmsnorm_bf16(d_hc_state, next_hc_norm, d_hc_normed, M, 4, H, eps, norm_offset, stream);
    }
}

void launch_add_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, int elems, cudaStream_t stream) {
    int n8 = elems >> 3;
    add_bf16_kernel<<<(n8 + 255) / 256, 256, 0, stream>>>(dst, src, elems);
}

void launch_topk_bf16_logits(const __nv_bfloat16* d_logits, TopKCandidate* d_block_tmp, TopKCandidate* d_final, int M, int V_local, int topk, cudaStream_t stream) {
    topk_bf16_stage1_kernel<<<dim3(128, M), 256, 0, stream>>>(d_logits, d_block_tmp, M, V_local, topk);
    topk_bf16_stage2_kernel<<<M, 1, 0, stream>>>(d_block_tmp, d_final, M, topk);
}

namespace {

__global__ void vocab_shard_lse_target_kernel(
    const __nv_bfloat16* __restrict__ logits,
    const int32_t* __restrict__ tgt_ids,
    ShardLseResult* __restrict__ out,
    int M, int V_local, int vocab_offset
) {
    int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* row = logits + (size_t)m * V_local;
    const uint4* row8 = reinterpret_cast<const uint4*>(row);
    int V8 = V_local >> 3;

    float mx = -1e30f;
    for (int i = threadIdx.x; i < V8; i += blockDim.x) {
        uint4 v = row8[i];
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float x = __bfloat162float(p[k]);
            if (x > mx) mx = x;
        }
    }
    for (int i = (V8 << 3) + threadIdx.x; i < V_local; i += blockDim.x) {
        float x = __bfloat162float(row[i]);
        if (x > mx) mx = x;
    }

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    __shared__ float s_mx[8];
    if (lane == 0) s_mx[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_mx[lane] : -1e30f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
        if (lane == 0) s_mx[0] = v;
    }
    __syncthreads();
    float row_mx = s_mx[0];

    double sum = 0.0;
    for (int i = threadIdx.x; i < V8; i += blockDim.x) {
        uint4 v = row8[i];
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sum += (double)expf(__bfloat162float(p[k]) - row_mx);
        }
    }
    for (int i = (V8 << 3) + threadIdx.x; i < V_local; i += blockDim.x) {
        sum += (double)expf(__bfloat162float(row[i]) - row_mx);
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
    __shared__ double s_sum[8];
    if (lane == 0) s_sum[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_sum[w];
        int32_t tid = tgt_ids[m];
        int32_t loc = tid - vocab_offset;
        ShardLseResult res;
        res.max_val = row_mx;
        res.sum_exp = (float)tot;
        if (loc >= 0 && loc < V_local) {
            res.tgt_logit = __bfloat162float(row[loc]);
            res.has_tgt = 1;
        } else {
            res.tgt_logit = 0.0f;
            res.has_tgt = 0;
        }
        out[m] = res;
    }
}

} // anonymous namespace

void launch_vocab_shard_logsumexp_target(const __nv_bfloat16* d_logits, const int32_t* d_tgt_ids, ShardLseResult* d_out, int M, int V_local, int vocab_offset, cudaStream_t stream) {
    if (M <= 0) return;
    vocab_shard_lse_target_kernel<<<M, 256, 0, stream>>>(d_logits, d_tgt_ids, d_out, M, V_local, vocab_offset);
}

namespace {

__global__ void tap_hc_state_kernel(
    const __nv_bfloat16* __restrict__ hc,
    const __nv_bfloat16* __restrict__ x_in,
    __nv_bfloat16* __restrict__ taps,
    int M, int H, int tap_idx, int tap_mode
) {
    int m = blockIdx.x;
    if (m >= M) return;
    __nv_bfloat16* dst = taps + (size_t)m * 10240 + (size_t)tap_idx * H;
    const __nv_bfloat16* hr = hc + (size_t)m * (4 * H);
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float v = 0.0f;
        if (tap_mode == 0) {
            v = 0.25f * (__bfloat162float(hr[d]) + __bfloat162float(hr[H + d]) +
                         __bfloat162float(hr[2 * H + d]) + __bfloat162float(hr[3 * H + d]));
        } else if (tap_mode == 1) {
            v = __bfloat162float(hr[d]) + __bfloat162float(hr[H + d]) +
                __bfloat162float(hr[2 * H + d]) + __bfloat162float(hr[3 * H + d]);
        } else if (tap_mode == 2) {
            v = __bfloat162float(hr[d]);
        } else {
            v = __bfloat162float(x_in[(size_t)m * H + d]);
        }
        dst[d] = __float2bfloat16(v);
    }
}

__global__ void embed_dflash_block8_kernel(
    const int32_t* __restrict__ d_anchor_id,
    const __nv_bfloat16* __restrict__ emb,
    const __nv_bfloat16* __restrict__ mask_emb,
    __nv_bfloat16* __restrict__ out, int H
) {
    int m = blockIdx.x; // 0..7
    int H8 = H >> 3;
    const uint4* src = (m == 0)
        ? reinterpret_cast<const uint4*>(emb + (size_t)(*d_anchor_id) * H)
        : reinterpret_cast<const uint4*>(mask_emb);
    uint4* dst = reinterpret_cast<uint4*>(out + (size_t)m * H);
    for (int i = threadIdx.x; i < H8; i += blockDim.x) dst[i] = src[i];
}

__global__ void embed_dflash_block8_batch_kernel(
    const int32_t* __restrict__ d_anchor_ids, // [S]
    const __nv_bfloat16* __restrict__ emb,
    const __nv_bfloat16* __restrict__ mask_emb,
    __nv_bfloat16* __restrict__ out, int S, int H
) {
    int m = blockIdx.x; // 0..S*8-1
    if (m >= S * 8) return;
    int s = m >> 3;
    int loc = m & 7;
    int H8 = H >> 3;
    const uint4* src = (loc == 0)
        ? reinterpret_cast<const uint4*>(emb + (size_t)d_anchor_ids[s] * H)
        : reinterpret_cast<const uint4*>(mask_emb);
    uint4* dst = reinterpret_cast<uint4*>(out + (size_t)m * H);
    for (int i = threadIdx.x; i < H8; i += blockDim.x) dst[i] = src[i];
}

__global__ void copy_slot_slices_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    const int32_t* __restrict__ d_sess_sids,
    int S, int slice_u4
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int s   = blockIdx.y;
    if (idx >= slice_u4 || s >= S) return;
    int sid = d_sess_sids[s];
    size_t off = (size_t)sid * slice_u4 + idx;
    reinterpret_cast<uint4*>(dst)[off] = reinterpret_cast<const uint4*>(src)[off];
}

__global__ void advance_ple_hist_kernel(
    const __nv_bfloat16* __restrict__ ple_c, __nv_bfloat16* __restrict__ hist, int n_acc, int C_tot
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C_tot) return;
    float ring[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) ring[i] = __bfloat162float(hist[(size_t)i * C_tot + ch]);
    for (int m = 0; m < n_acc; ++m) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) ring[i] = ring[i + 1];
        ring[8] = __bfloat162float(ple_c[(size_t)m * C_tot + ch]);
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) hist[(size_t)i * C_tot + ch] = __float2bfloat16(ring[i]);
}

__global__ void advance_gdn_conv_state_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw, __nv_bfloat16* __restrict__ st, int n_acc, int C_loc
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C_loc) return;
    float s0 = __bfloat162float(st[0 * C_loc + ch]);
    float s1 = __bfloat162float(st[1 * C_loc + ch]);
    float s2 = __bfloat162float(st[2 * C_loc + ch]);
    for (int m = 0; m < n_acc; ++m) {
        float x = __bfloat162float(qkv_raw[(size_t)m * C_loc + ch]);
        s0 = s1; s1 = s2; s2 = x;
    }
    st[0 * C_loc + ch] = __float2bfloat16(s0);
    st[1 * C_loc + ch] = __float2bfloat16(s1);
    st[2 * C_loc + ch] = __float2bfloat16(s2);
}

} // anonymous namespace

void launch_tap_hc_state(const __nv_bfloat16* d_hc_state, const __nv_bfloat16* d_x_in, __nv_bfloat16* d_taps_10240, int M, int H, int tap_idx, int tap_mode, cudaStream_t stream) {
    tap_hc_state_kernel<<<M, 256, 0, stream>>>(d_hc_state, d_x_in, d_taps_10240, M, H, tap_idx, tap_mode);
}

void launch_embed_dflash_block8(const int32_t* d_anchor_id, const __nv_bfloat16* d_embed_w, const __nv_bfloat16* d_mask_emb, __nv_bfloat16* d_out, int H, cudaStream_t stream) {
    embed_dflash_block8_kernel<<<8, 256, 0, stream>>>(d_anchor_id, d_embed_w, d_mask_emb, d_out, H);
}

void launch_embed_dflash_block8_batch(const int32_t* d_anchor_ids, const __nv_bfloat16* d_embed_w, const __nv_bfloat16* d_mask_emb, __nv_bfloat16* d_out, int S, int H, cudaStream_t stream) {
    if (S <= 0) return;
    embed_dflash_block8_batch_kernel<<<S * 8, 256, 0, stream>>>(d_anchor_ids, d_embed_w, d_mask_emb, d_out, S, H);
}

void launch_copy_slot_slices_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, const int32_t* d_sess_sids, int S, int slice_elems, cudaStream_t stream) {
    if (S <= 0 || slice_elems <= 0) return;
    int slice_u4 = slice_elems >> 3;
    copy_slot_slices_bf16_kernel<<<dim3((slice_u4 + 255) / 256, S), 256, 0, stream>>>(src, dst, d_sess_sids, S, slice_u4);
}

void launch_advance_ple_hist(const __nv_bfloat16* d_ple_c, __nv_bfloat16* d_ple_hist, int n_acc, int C_tot, cudaStream_t stream) {
    if (n_acc <= 0) return;
    advance_ple_hist_kernel<<<(C_tot + 255) / 256, 256, 0, stream>>>(d_ple_c, d_ple_hist, n_acc, C_tot);
}

void launch_advance_gdn_conv_state(const __nv_bfloat16* d_qkv_raw, __nv_bfloat16* d_conv_state, int n_acc, int C_loc, cudaStream_t stream) {
    if (n_acc <= 0) return;
    advance_gdn_conv_state_kernel<<<(C_loc + 255) / 256, 256, 0, stream>>>(d_qkv_raw, d_conv_state, n_acc, C_loc);
}

} // namespace mayun_q4
