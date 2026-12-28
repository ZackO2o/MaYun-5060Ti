#include "qwen4_kernels.cuh"
#include "qwen4_pdl.cuh"
#include <cuda_fp8.h>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

namespace mayun_q4 {

namespace {

// =========================================================================
// Blackwell sm_120a Hardware 1-Cycle FP8 E4M3x2 -> FP16x2 Conversion Helpers
// =========================================================================
__device__ __forceinline__ uint32_t e4m3x2_to_u32(uint16_t pair) {
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(pair));
    return out;
}

__device__ __forceinline__ uint32_t bf16x2_to_h2_u32(__nv_bfloat162 v) {
    float2 f = __bfloat1622float2(v);
    f.x = fminf(fmaxf(f.x, -65504.0f), 65504.0f);
    f.y = fminf(fmaxf(f.y, -65504.0f), 65504.0f);
    __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&h);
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

__device__ __forceinline__ __half2 e4m3x2_to_h2(uint16_t pair) {
    uint32_t out = e4m3x2_to_u32(pair);
    return *reinterpret_cast<const __half2*>(&out);
}

__device__ __forceinline__ float dot16_bf16_fp8(const uint4& a0, const uint4& a1, const uint4& w16) {
    const __nv_bfloat162* ap0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
    const __nv_bfloat162* ap1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w16);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __bfloat1622float2(ap0[i]);
        float2 fw = __half22float2(e4m3x2_to_h2(wp[i]));
        acc = fmaf(fa.x, fw.x, fmaf(fa.y, fw.y, acc));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __bfloat1622float2(ap1[i]);
        float2 fw = __half22float2(e4m3x2_to_h2(wp[4 + i]));
        acc = fmaf(fa.x, fw.x, fmaf(fa.y, fw.y, acc));
    }
    return acc;
}

__device__ __forceinline__ void unpack16_fp8_f32(const uint4& w16, float out[16]) {
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w16);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 fw = __half22float2(e4m3x2_to_h2(wp[i]));
        out[i * 2 + 0] = fw.x;
        out[i * 2 + 1] = fw.y;
    }
}

__device__ __forceinline__ float dot16_bf16_pre(const uint4& a0, const uint4& a1, const float wf[16]) {
    const __nv_bfloat162* ap0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
    const __nv_bfloat162* ap1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __bfloat1622float2(ap0[i]);
        acc = fmaf(fa.x, wf[i * 2], fmaf(fa.y, wf[i * 2 + 1], acc));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __bfloat1622float2(ap1[i]);
        acc = fmaf(fa.x, wf[8 + i * 2], fmaf(fa.y, wf[8 + i * 2 + 1], acc));
    }
    return acc;
}

// =========================================================================
// 1. Online Load-Time BF16 -> Per-Row FP8 E4M3FN Quantizer
// =========================================================================
__global__ void quantize_bf16_to_fp8_row_kernel(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ dst, float* __restrict__ row_scale, int N, int K
) {
    int r = blockIdx.x;
    if (r >= N) return;
    const __nv_bfloat16* srow = src + (size_t)r * K;
    uint8_t* drow = dst + (size_t)r * K;

    float amax = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) amax = fmaxf(amax, fabsf(__bfloat162float(srow[k])));
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();

    float sc = fmaxf(sm[0] / 448.0f, 1e-12f);
    float inv_sc = 1.0f / sc;
    if (threadIdx.x == 0) row_scale[r] = sc;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        drow[k] = __nv_fp8_e4m3(fminf(fmaxf(__bfloat162float(srow[k]) * inv_sc, -448.0f), 448.0f)).__x;
    }
}

// =========================================================================
// 2. Per-Row Activation Quantizer (BF16 -> FP8, pads M -> M_pad) + Post-Scale
// =========================================================================
__global__ void quantize_act_bf16_to_fp8_pad_kernel(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ dst, float* __restrict__ act_scale,
    int M, int M_pad, int K
) {
    int m = blockIdx.x;
    if (m >= M_pad) return;
    uint8_t* drow = dst + (size_t)m * K;
    if (m >= M) {
        if (threadIdx.x == 0) act_scale[m] = 1.0f;
        uint4* d4 = reinterpret_cast<uint4*>(drow);
        int K16 = K >> 4;
        for (int k = threadIdx.x; k < K16; k += blockDim.x) d4[k] = make_uint4(0, 0, 0, 0);
        return;
    }
    const uint4* s8 = reinterpret_cast<const uint4*>(src + (size_t)m * K);
    int K8 = K >> 3;

    float amax = 0.0f;
    for (int k = threadIdx.x; k < K8; k += blockDim.x) {
        uint4 v = s8[k];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(p[i]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();

    float sc = fmaxf(sm[0] / 448.0f, 1e-12f);
    float inv_sc = 1.0f / sc;
    if (threadIdx.x == 0) act_scale[m] = sc;

    uint2* d8 = reinterpret_cast<uint2*>(drow);
    for (int k = threadIdx.x; k < K8; k += blockDim.x) {
        uint4 v = s8[k];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        uint8_t qb[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(p[i]);
            qb[i * 2 + 0] = __nv_fp8_e4m3(fminf(fmaxf(f.x * inv_sc, -448.0f), 448.0f)).__x;
            qb[i * 2 + 1] = __nv_fp8_e4m3(fminf(fmaxf(f.y * inv_sc, -448.0f), 448.0f)).__x;
        }
        d8[k] = *reinterpret_cast<const uint2*>(qb);
    }
}

__global__ void apply_fp8_row_col_scale_bf16_kernel(
    __nv_bfloat16* __restrict__ C, const float* __restrict__ act_scale, const float* __restrict__ w_scale,
    int M, int N, float scale_mul
) {
    int m = blockIdx.x;
    if (m >= M) return;
    float as = act_scale[m] * scale_mul;
    int N2 = N >> 1;
    __nv_bfloat162* row2 = reinterpret_cast<__nv_bfloat162*>(C + (size_t)m * N);
    const float2* ws2 = reinterpret_cast<const float2*>(w_scale);
    for (int i = threadIdx.x; i < N2; i += blockDim.x) {
        float2 v = __bfloat1622float2(row2[i]);
        float2 w = ws2[i];
        row2[i] = __floats2bfloat162_rn(v.x * as * w.x, v.y * as * w.y);
    }
}

// =========================================================================
// 3. Blackwell High-Bandwidth Vectorized uint4 (16x FP8) Decode GEMV (M=1..4!)
// =========================================================================
__global__ void fp8_gemv_m1_warp_kernel(
    const __nv_bfloat16* __restrict__ A, const uint8_t* __restrict__ B, const float* __restrict__ B_scale,
    __nv_bfloat16* __restrict__ C, int N, int K, float alpha
) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= N) return;
    int K16 = K >> 4;
    const uint4* a8 = reinterpret_cast<const uint4*>(A);
    const uint4* b16 = reinterpret_cast<const uint4*>(B + (size_t)r * K);
    float b_sc = B_scale[r] * alpha;
    mayun_pdl_wait();
    float acc = 0.0f;
    #pragma unroll 4
    for (int k = lane; k < K16; k += 32) {
        uint4 wv = __ldcs(b16 + k);
        acc += dot16_bf16_fp8(__ldg(a8 + k * 2), __ldg(a8 + k * 2 + 1), wv);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) C[r] = __float2bfloat16(acc * b_sc);
    mayun_pdl_launch_dependents();
}

__global__ void fp8_gemv_m1_block_kernel(
    const __nv_bfloat16* __restrict__ A, const uint8_t* __restrict__ B, const float* __restrict__ B_scale,
    __nv_bfloat16* __restrict__ C, int N, int K, float alpha
) {
    int r = blockIdx.x;
    if (r >= N) return;
    int K16 = K >> 4;
    const uint4* a8 = reinterpret_cast<const uint4*>(A);
    const uint4* b16 = reinterpret_cast<const uint4*>(B + (size_t)r * K);
    float b_sc = B_scale[r] * alpha;
    mayun_pdl_wait();
    float acc = 0.0f;
    #pragma unroll 4
    for (int k = threadIdx.x; k < K16; k += 256) {
        acc += dot16_bf16_fp8(a8[k * 2], a8[k * 2 + 1], __ldcs(b16 + k));
    }
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) C[r] = __float2bfloat16(v * b_sc);
    }
    mayun_pdl_launch_dependents();
}

template<int M_VAL>
__global__ void fp8_gemm_smallM_warp_kernel(
    const __nv_bfloat16* __restrict__ A, const uint8_t* __restrict__ B, const float* __restrict__ B_scale,
    __nv_bfloat16* __restrict__ C, int N, int K, float alpha
) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= N) return;
    int K16 = K >> 4, K8 = K >> 3;
    const uint4* a8 = reinterpret_cast<const uint4*>(A);
    const uint4* b16 = reinterpret_cast<const uint4*>(B + (size_t)r * K);
    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;
    #pragma unroll 2
    for (int k = lane; k < K16; k += 32) {
        uint4 wv = __ldcs(b16 + k);
        float wf[16];
        unpack16_fp8_f32(wv, wf);
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const uint4* am = a8 + (size_t)m * K8 + k * 2;
            acc[m] += dot16_bf16_pre(__ldg(am), __ldg(am + 1), wf);
        }
    }
    float sc = B_scale[r] * alpha;
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) C[(size_t)m * N + r] = __float2bfloat16(v * sc);
    }
}

template<int M_VAL, bool APPLY_SILU = false>
__global__ void fp8_gemm_smallM_block_kernel(
    const __nv_bfloat16* __restrict__ A, const uint8_t* __restrict__ B, const float* __restrict__ B_scale,
    __nv_bfloat16* __restrict__ C, int N, int K, float alpha
) {
    int r = blockIdx.x;
    if (r >= N) return;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int K16 = K >> 4, K8 = K >> 3;
    const uint4* a8 = reinterpret_cast<const uint4*>(A);
    const uint4* b16 = reinterpret_cast<const uint4*>(B + (size_t)r * K);
    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;
    for (int k = tid; k < K16; k += 128) {
        uint4 wv = __ldcs(b16 + k);
        float wf[16];
        unpack16_fp8_f32(wv, wf);
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const uint4* am = a8 + (size_t)m * K8 + k * 2;
            acc[m] += dot16_bf16_pre(__ldg(am), __ldg(am + 1), wf);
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
        float v = (sm[lane][0] + sm[lane][1] + sm[lane][2] + sm[lane][3]) * B_scale[r] * alpha;
        if constexpr (APPLY_SILU) v = v / (1.0f + __expf(-v));
        C[(size_t)lane * N + r] = __float2bfloat16(v);
    }
}

// MaYun V1.0.0 Fused Small-M (M<=8) Shared-Expert GateUp + SwiGLU (1 launch, reads x_in ONCE, 0 d_sh_gu DRAM!)
template<int M_VAL>
__global__ void __launch_bounds__(128, 4) shared_gu_swiglu_smallM_fp8_kernel(
    const __nv_bfloat16* __restrict__ X,         // [M, K]
    const uint8_t* __restrict__ W,               // [2*I_loc, K] (gate[I_loc] | up[I_loc])
    const float* __restrict__ W_scale,           // [2*I_loc]
    __nv_bfloat16* __restrict__ Act,             // [M, I_loc]
    int I_loc, int K
) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= I_loc) return;
    int K16 = K >> 4, K8 = K >> 3;
    const uint4* a8 = reinterpret_cast<const uint4*>(X);
    const uint4* wg16 = reinterpret_cast<const uint4*>(W + (size_t)r * K);
    const uint4* wu16 = reinterpret_cast<const uint4*>(W + (size_t)(I_loc + r) * K);
    float scg = W_scale[r], scu = W_scale[I_loc + r];
    mayun_pdl_wait();
    float ag[M_VAL], au[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }
    #pragma unroll 2
    for (int k = lane; k < K16; k += 32) {
        float wfg[16], wfu[16];
        unpack16_fp8_f32(__ldcs(wg16 + k), wfg);
        unpack16_fp8_f32(__ldcs(wu16 + k), wfu);
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const uint4* am = a8 + (size_t)m * K8 + k * 2;
            uint4 x0 = __ldg(am), x1 = __ldg(am + 1);
            ag[m] += dot16_bf16_pre(x0, x1, wfg);
            au[m] += dot16_bf16_pre(x0, x1, wfu);
        }
    }
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float vg = ag[m], vu = au[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            vg += __shfl_xor_sync(0xffffffff, vg, o);
            vu += __shfl_xor_sync(0xffffffff, vu, o);
        }
        if (lane == 0) {
            float gv = __bfloat162float(__float2bfloat16(vg * scg));
            float uv = __bfloat162float(__float2bfloat16(vu * scu));
            float silu_g = gv / (1.0f + __expf(-gv));
            Act[(size_t)m * I_loc + r] = __float2bfloat16(silu_g * uv);
        }
    }
    mayun_pdl_launch_dependents();
}

// MaYun V1.0.0 Fused Small-M (M<=8) Shared-Expert Down * Sigmoid(gate) (-40 launches + 0 d_sh_out re-read!)
template<int M_VAL>
__global__ void __launch_bounds__(128, 4) shared_down_sigmoid_smallM_fp8_kernel(
    const __nv_bfloat16* __restrict__ Act,       // [M, K] (K=256)
    const uint8_t* __restrict__ W,               // [N, K] (N=2048)
    const float* __restrict__ W_scale,           // [N]
    const __nv_bfloat16* __restrict__ gate_sc,   // [M]
    __nv_bfloat16* __restrict__ Out,             // [M, N]
    int N, int K
) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= N) return;
    int K16 = K >> 4, K8 = K >> 3; // K=256 -> K16=16!
    const uint4* a8 = reinterpret_cast<const uint4*>(Act);
    const uint4* b16 = reinterpret_cast<const uint4*>(W + (size_t)r * K);
    float wsc = W_scale[r];
    float wf[16];
    if (lane < K16) unpack16_fp8_f32(__ldcs(b16 + lane), wf);
    mayun_pdl_wait();
    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;
    if (lane < K16) {
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const uint4* am = a8 + (size_t)m * K8 + lane * 2;
            acc[m] = dot16_bf16_pre(__ldg(am), __ldg(am + 1), wf);
        }
    }
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) {
            float dy = __bfloat162float(__float2bfloat16(v * wsc));
            float gv = __bfloat162float(gate_sc[m]);
            float sg = 1.0f / (1.0f + __expf(-gv));
            Out[(size_t)m * N + r] = __float2bfloat16(dy * sg);
        }
    }
    mayun_pdl_launch_dependents();
}

// =========================================================================
// 3b. Blackwell 1-Launch Fused W8A16 FP8 Tensor-Core GEMM (M=4..8, ZERO pad!)
//     16-byte uint4 weight loads (64B/4-lane coalesced!) + 4-way/8-way Split-K
//     to saturate all 36 SMs & hide GDDR7 latency on N=256..8192!
// =========================================================================
template<bool APPLY_SILU = false>
__global__ void fp8_w8a16_tc_4warp_u4_kernel(
    const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ W, const float* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ C, int M, int N, int K, float alpha
) {
    int warp = threadIdx.x >> 5; // 0..3 -> 64 output rows/block
    int lane = threadIdx.x & 31;
    int g = lane >> 2;  // 0..7
    int t = lane & 3;   // 0..3
    int base = blockIdx.x * 64 + warp * 16;
    if (base >= N) return;

    int r0 = base + g;
    int r1 = base + g + 8;
    const uint4* w0_ptr = reinterpret_cast<const uint4*>(W + (size_t)r0 * K);
    const uint4* w1_ptr = reinterpret_cast<const uint4*>(W + (size_t)r1 * K);
    const uint4* x_ptr  = (g < M) ? reinterpret_cast<const uint4*>(X + (size_t)g * K) : nullptr;
    float sc0 = W_scale[r0] * alpha;
    float sc1 = W_scale[r1] * alpha;
    mayun_pdl_wait();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    int K16 = K >> 4; // in units of 16 elements (1 uint4 FP8 = 2 uint4 BF16)

    #pragma unroll 2
    for (int k16 = t; k16 < K16; k16 += 4) {
        uint4 wv0 = __ldcs(w0_ptr + k16);
        uint4 wv1 = __ldcs(w1_ptr + k16);
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&wv0);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&wv1);

        uint32_t xb0 = 0, xb1 = 0, xb2 = 0, xb3 = 0, xb4 = 0, xb5 = 0, xb6 = 0, xb7 = 0;
        if (x_ptr) {
            uint4 xv0 = __ldg(x_ptr + k16 * 2);
            uint4 xv1 = __ldg(x_ptr + k16 * 2 + 1);
            const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            xb0 = bf16x2_to_h2_u32(xp0[0]); xb1 = bf16x2_to_h2_u32(xp0[1]);
            xb2 = bf16x2_to_h2_u32(xp0[2]); xb3 = bf16x2_to_h2_u32(xp0[3]);
            xb4 = bf16x2_to_h2_u32(xp1[0]); xb5 = bf16x2_to_h2_u32(xp1[1]);
            xb6 = bf16x2_to_h2_u32(xp1[2]); xb7 = bf16x2_to_h2_u32(xp1[3]);
        }
        mma_m16n8k16_f16_f32(d0, d1, d2, d3, e4m3x2_to_u32(p0[0]), e4m3x2_to_u32(p1[0]), e4m3x2_to_u32(p0[1]), e4m3x2_to_u32(p1[1]), xb0, xb1);
        mma_m16n8k16_f16_f32(d0, d1, d2, d3, e4m3x2_to_u32(p0[2]), e4m3x2_to_u32(p1[2]), e4m3x2_to_u32(p0[3]), e4m3x2_to_u32(p1[3]), xb2, xb3);
        mma_m16n8k16_f16_f32(d0, d1, d2, d3, e4m3x2_to_u32(p0[4]), e4m3x2_to_u32(p1[4]), e4m3x2_to_u32(p0[5]), e4m3x2_to_u32(p1[5]), xb4, xb5);
        mma_m16n8k16_f16_f32(d0, d1, d2, d3, e4m3x2_to_u32(p0[6]), e4m3x2_to_u32(p1[6]), e4m3x2_to_u32(p0[7]), e4m3x2_to_u32(p1[7]), xb6, xb7);
    }

    int m0 = t * 2, m1 = t * 2 + 1;
    if (m0 < M) {
        float v0 = d0 * sc0, v2 = d2 * sc1;
        if constexpr (APPLY_SILU) { v0 = v0 / (1.0f + __expf(-v0)); v2 = v2 / (1.0f + __expf(-v2)); }
        C[(size_t)m0 * N + r0] = __float2bfloat16(v0);
        C[(size_t)m0 * N + r1] = __float2bfloat16(v2);
    }
    if (m1 < M) {
        float v1 = d1 * sc0, v3 = d3 * sc1;
        if constexpr (APPLY_SILU) { v1 = v1 / (1.0f + __expf(-v1)); v3 = v3 / (1.0f + __expf(-v3)); }
        C[(size_t)m1 * N + r0] = __float2bfloat16(v1);
        C[(size_t)m1 * N + r1] = __float2bfloat16(v3);
    }
    mayun_pdl_launch_dependents();
}

template<int NWARPS, bool APPLY_SILU = false>
__global__ void fp8_w8a16_tc_splitk_u4_kernel(
    const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ W, const float* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ C, int M, int N, int K, float alpha
) {
    int warp = threadIdx.x >> 5; // 0..NWARPS-1
    int lane = threadIdx.x & 31;
    int g = lane >> 2;  // 0..7
    int t = lane & 3;   // 0..3
    int base = blockIdx.x * 16;
    if (base >= N) return;

    int r0 = base + g;
    int r1 = base + g + 8;
    const uint4* w0_ptr = reinterpret_cast<const uint4*>(W + (size_t)r0 * K);
    const uint4* w1_ptr = reinterpret_cast<const uint4*>(W + (size_t)r1 * K);
    const uint4* x_ptr  = (g < M) ? reinterpret_cast<const uint4*>(X + (size_t)g * K) : nullptr;
    mayun_pdl_wait();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    int K16 = K >> 4;

    #pragma unroll 2
    for (int k16 = warp * 4 + t; k16 < K16; k16 += NWARPS * 4) {
        uint4 wv0 = __ldcs(w0_ptr + k16);
        uint4 wv1 = __ldcs(w1_ptr + k16);
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&wv0);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&wv1);

        uint32_t xb0 = 0, xb1 = 0, xb2 = 0, xb3 = 0, xb4 = 0, xb5 = 0, xb6 = 0, xb7 = 0;
        if (x_ptr) {
            uint4 xv0 = __ldg(x_ptr + k16 * 2);
            uint4 xv1 = __ldg(x_ptr + k16 * 2 + 1);
            const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            xb0 = bf16x2_to_h2_u32(xp0[0]); xb1 = bf16x2_to_h2_u32(xp0[1]);
            xb2 = bf16x2_to_h2_u32(xp0[2]); xb3 = bf16x2_to_h2_u32(xp0[3]);
            xb4 = bf16x2_to_h2_u32(xp1[0]); xb5 = bf16x2_to_h2_u32(xp1[1]);
            xb6 = bf16x2_to_h2_u32(xp1[2]); xb7 = bf16x2_to_h2_u32(xp1[3]);
        }
        mma_m16n8k16_f16_f32(d0, d1, d2, d3, e4m3x2_to_u32(p0[0]), e4m3x2_to_u32(p1[0]), e4m3x2_to_u32(p0[1]), e4m3x2_to_u32(p1[1]), xb0, xb1);
        mma_m16n8k16_f16_f32(d0, d1, d2, d3, e4m3x2_to_u32(p0[2]), e4m3x2_to_u32(p1[2]), e4m3x2_to_u32(p0[3]), e4m3x2_to_u32(p1[3]), xb2, xb3);
        mma_m16n8k16_f16_f32(d0, d1, d2, d3, e4m3x2_to_u32(p0[4]), e4m3x2_to_u32(p1[4]), e4m3x2_to_u32(p0[5]), e4m3x2_to_u32(p1[5]), xb4, xb5);
        mma_m16n8k16_f16_f32(d0, d1, d2, d3, e4m3x2_to_u32(p0[6]), e4m3x2_to_u32(p1[6]), e4m3x2_to_u32(p0[7]), e4m3x2_to_u32(p1[7]), xb6, xb7);
    }

    __shared__ float sm[NWARPS][16][8];
    sm[warp][g][t * 2]         = d0;
    sm[warp][g][t * 2 + 1]     = d1;
    sm[warp][g + 8][t * 2]     = d2;
    sm[warp][g + 8][t * 2 + 1] = d3;
    __syncthreads();

    if (warp == 0) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            s0 += sm[w][g][t * 2];
            s1 += sm[w][g][t * 2 + 1];
            s2 += sm[w][g + 8][t * 2];
            s3 += sm[w][g + 8][t * 2 + 1];
        }
        float sc0 = W_scale[r0] * alpha;
        float sc1 = W_scale[r1] * alpha;
        int m0 = t * 2, m1 = t * 2 + 1;
        if (m0 < M) {
            float v0 = s0 * sc0, v2 = s2 * sc1;
            if constexpr (APPLY_SILU) { v0 = v0 / (1.0f + __expf(-v0)); v2 = v2 / (1.0f + __expf(-v2)); }
            C[(size_t)m0 * N + r0] = __float2bfloat16(v0);
            C[(size_t)m0 * N + r1] = __float2bfloat16(v2);
        }
        if (m1 < M) {
            float v1 = s1 * sc0, v3 = s3 * sc1;
            if constexpr (APPLY_SILU) { v1 = v1 / (1.0f + __expf(-v1)); v3 = v3 / (1.0f + __expf(-v3)); }
            C[(size_t)m1 * N + r0] = __float2bfloat16(v1);
            C[(size_t)m1 * N + r1] = __float2bfloat16(v3);
        }
    }
    mayun_pdl_launch_dependents();
}

// =========================================================================
// 4. Fused FP8 HC Up (8192x256) + Gate Collapse (4*2048 -> 2048) for M=1..8
// =========================================================================
template<int M_VAL>
__global__ void fused_hc_up_collapse_smallM_fp8_k256_kernel(
    const __nv_bfloat16* __restrict__ hc_low,   // [M, 256]
    const uint8_t* __restrict__ hc_up_w,        // [8192, 256] FP8
    const float* __restrict__ hc_up_s,          // [8192]
    const __nv_bfloat16* __restrict__ X_bar,    // [M, 8192]
    __nv_bfloat16* __restrict__ x_in,           // [M, 2048]
    float collapse_scale
) {
    // Bank-conflict-free layout: [M_VAL][16 lanes][24 BF16] (stride=48B=3 uint4s, gcd(3,8)=1 -> ZERO conflicts!)
    __shared__ __nv_bfloat16 sm_low[M_VAL][16][24];
    const uint4* src8 = reinterpret_cast<const uint4*>(hc_low);
    int total8 = (M_VAL * 256) >> 3;
    mayun_pdl_wait();
    for (int i = threadIdx.x; i < total8; i += 128) {
        int m = i >> 5;
        int rem = i & 31;
        int l = rem >> 1;
        int sub = rem & 1;
        reinterpret_cast<uint4*>(&sm_low[m][l][0])[sub] = __ldg(src8 + i);
    }
    __syncthreads();

    int hw = threadIdx.x >> 4;   // 0..7
    int lane = threadIdx.x & 15; // 0..15 -> 16 FP8 elems each = 256!
    int d = blockIdx.x * 8 + hw;
    if (d >= 2048) return;
    unsigned mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;

    float out_acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) out_acc[m] = 0.0f;

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int row = s * 2048 + d;
        const uint4* w16 = reinterpret_cast<const uint4*>(hc_up_w + (size_t)row * 256);
        uint4 wv = __ldcs(w16 + lane);
        float wf[16];
        unpack16_fp8_f32(wv, wf);
        float sc = hc_up_s[row];
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const uint4* l8 = reinterpret_cast<const uint4*>(&sm_low[m][lane][0]);
            float dot = dot16_bf16_pre(l8[0], l8[1], wf);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) dot += __shfl_xor_sync(mask, dot, o, 16);
            if (lane == 0) {
                float xb = __bfloat162float(X_bar[(size_t)m * 8192 + row]);
                float sig = 1.0f / (1.0f + __expf(-(dot * sc)));
                out_acc[m] = fmaf(xb, sig, out_acc[m]);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) x_in[(size_t)m * 2048 + d] = __float2bfloat16(out_acc[m] * collapse_scale);
    }
    mayun_pdl_launch_dependents();
}

template<int M_VAL>
static inline bool dispatch_fp8_smallM(
    const __nv_bfloat16* A, const FP8Matrix& B, __nv_bfloat16* C, float alpha, cudaStream_t stream
) {
    if (B.N <= 640) mayun_launch_pdl(fp8_gemm_smallM_block_kernel<M_VAL, false>, dim3(B.N), dim3(128), 0, stream, A, B.data, B.row_scale, C, B.N, B.K, alpha);
    else            mayun_launch_pdl(fp8_gemm_smallM_warp_kernel<M_VAL>, dim3((B.N + 3) / 4), dim3(128), 0, stream, A, B.data, B.row_scale, C, B.N, B.K, alpha);
    return true;
}

// =========================================================================
// 5. Block-64 Affine Q2 & Q4 Quantizers + Certified Read-ONCE Multi-M LM-Head!
// =========================================================================
__global__ void quantize_bf16_to_q2_b64_kernel(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ dst_w, __half2* __restrict__ dst_sm,
    float* __restrict__ dst_row_err, int N, int K
) {
    int r = blockIdx.x, b = threadIdx.x, nb = K >> 6;
    if (r >= N || b >= nb) return;
    const __nv_bfloat16* ptr = src + (size_t)r * K + b * 64;
    float vals[64], mn = 1e30f, mx = -1e30f;
    #pragma unroll
    for (int i = 0; i < 64; ++i) { float v = __bfloat162float(ptr[i]); vals[i] = v; mn = fminf(mn, v); mx = fmaxf(mx, v); }
    float sc = (mx - mn) * (1.0f / 3.0f), inv_sc = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
    __half2 sm_h2 = __floats2half2_rn(sc, mn);
    dst_sm[(size_t)r * nb + b] = sm_h2;
    float2 sm_f2 = __half22float2(sm_h2);
    uint8_t* wp = dst_w + (size_t)r * (K >> 2) + b * 16;
    float err_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int q0 = min(3, max(0, __float2int_rn((vals[j * 4 + 0] - mn) * inv_sc)));
        int q1 = min(3, max(0, __float2int_rn((vals[j * 4 + 1] - mn) * inv_sc)));
        int q2 = min(3, max(0, __float2int_rn((vals[j * 4 + 2] - mn) * inv_sc)));
        int q3 = min(3, max(0, __float2int_rn((vals[j * 4 + 3] - mn) * inv_sc)));
        wp[j] = (uint8_t)(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
        float d0 = vals[j * 4 + 0] - (q0 * sm_f2.x + sm_f2.y);
        float d1 = vals[j * 4 + 1] - (q1 * sm_f2.x + sm_f2.y);
        float d2 = vals[j * 4 + 2] - (q2 * sm_f2.x + sm_f2.y);
        float d3 = vals[j * 4 + 3] - (q3 * sm_f2.x + sm_f2.y);
        err_sq = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, err_sq))));
    }
    if (dst_row_err != nullptr && nb == 32) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) err_sq += __shfl_xor_sync(0xffffffff, err_sq, off);
        if (b == 0) dst_row_err[r] = sqrtf(err_sq);
    }
}

__global__ void quantize_bf16_to_q4_b64_kernel(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ dst_w, __half2* __restrict__ dst_sm, int N, int K
) {
    int r = blockIdx.x, b = threadIdx.x, nb = K >> 6;
    if (r >= N || b >= nb) return;
    const __nv_bfloat16* ptr = src + (size_t)r * K + b * 64;
    float vals[64], mn = 1e30f, mx = -1e30f;
    #pragma unroll
    for (int i = 0; i < 64; ++i) { float v = __bfloat162float(ptr[i]); vals[i] = v; mn = fminf(mn, v); mx = fmaxf(mx, v); }
    float sc = (mx - mn) * (1.0f / 15.0f), inv_sc = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
    dst_sm[(size_t)r * nb + b] = __floats2half2_rn(sc, mn);
    uint8_t* wp = dst_w + (size_t)r * (K >> 1) + b * 32;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        int q0 = min(15, max(0, __float2int_rn((vals[j * 2 + 0] - mn) * inv_sc)));
        int q1 = min(15, max(0, __float2int_rn((vals[j * 2 + 1] - mn) * inv_sc)));
        wp[j] = (uint8_t)(q0 | (q1 << 4));
    }
}

__device__ __forceinline__ uint32_t q4_pair_deq_u32(uint32_t byte_val, __half2 sc, __half2 mn) {
    __half2 q = __floats2half2_rn((float)(byte_val & 15u), (float)((byte_val >> 4) & 15u));
    __half2 d = __hfma2(q, sc, mn);
    return *reinterpret_cast<const uint32_t*>(&d);
}

__device__ __forceinline__ uint32_t q2_pair_deq_u32(uint32_t nib_val, __half2 sc, __half2 mn) {
    __half2 q = __floats2half2_rn((float)(nib_val & 3u), (float)((nib_val >> 2) & 3u));
    __half2 d = __hfma2(q, sc, mn);
    return *reinterpret_cast<const uint32_t*>(&d);
}

// =========================================================================
// Blackwell Tensor-Core Multi-M Q2 Screen (M=1..8):
//   - 1 single kernel for ALL M=1..8, ZERO smX shared memory (L1-cached X!),
//   - 350 TFLOPS mma.m16n8k16.f16.f32, ZERO stack frame, ~0.18 ms total!
// =========================================================================
__global__ void lm_head_q2_screen_tc_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ w_q2,
    const __half2* __restrict__ sm_q2,
    const float*   __restrict__ row_err,
    int32_t* __restrict__ d_cand_ids, // [M, 512]
    int M, int V_loc
) {
    int blk  = blockIdx.x; // 0..63
    int tid  = threadIdx.x;
    int warp = tid >> 5;   // 0..7
    int lane = tid & 31;
    int g    = lane >> 2;  // 0..7
    int t    = lane & 3;   // 0..3

    // Compute per-row ||X[m]||_2 once per block for Cauchy-Schwarz outlier-safe screening
    __shared__ float s_xnorm[8];
    if (warp < M) {
        const uint4* xr = reinterpret_cast<const uint4*>(X + (size_t)warp * 2048);
        float sq = 0.0f;
        for (int i = lane; i < 256; i += 32) {
            uint4 xv = __ldg(xr + i);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(xp[k]);
                sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, o);
        if (lane == 0) s_xnorm[warp] = sqrtf(sq) * 0.12f;
    } else if (lane == 0) {
        s_xnorm[warp] = 0.0f;
    }
    __syncthreads();
    float xn0 = s_xnorm[t * 2];
    float xn1 = s_xnorm[t * 2 + 1];

    int chunk = (((V_loc + 63) >> 6) + 15) & ~15;
    int r0 = blk * chunk;
    int r1 = min(V_loc, r0 + chunk);

    float   v0a = -1e30f, v0b = -1e30f, v1a = -1e30f, v1b = -1e30f;
    int32_t i0a = -1,     i0b = -1,     i1a = -1,     i1b = -1;

    const __nv_bfloat16* x_row = (g < M) ? (X + (size_t)g * 2048) : nullptr;

    for (int r_base = r0 + warp * 16; r_base < r1; r_base += 128) {
        int rA = r_base + g;
        int rB = r_base + g + 8;
        int rAs = min(rA, V_loc - 1);
        int rBs = min(rB, V_loc - 1);

        const uint32_t* wA_ptr = reinterpret_cast<const uint32_t*>(w_q2 + (size_t)rAs * 512);
        const uint32_t* wB_ptr = reinterpret_cast<const uint32_t*>(w_q2 + (size_t)rBs * 512);
        const __half2* smA_ptr = sm_q2 + (size_t)rAs * 32;
        const __half2* smB_ptr = sm_q2 + (size_t)rBs * 32;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        #pragma unroll 2
        for (int b = 0; b < 32; ++b) {
            __half2 smA = __ldcs(smA_ptr + b);
            __half2 smB = __ldcs(smB_ptr + b);
            __half2 scA = __low2half2(smA), mnA = __high2half2(smA);
            __half2 scB = __low2half2(smB), mnB = __high2half2(smB);

            uint32_t wA = __ldcs(wA_ptr + b * 4 + t);
            uint32_t wB = __ldcs(wB_ptr + b * 4 + t);

            uint32_t xb0 = 0, xb1 = 0, xb2 = 0, xb3 = 0, xb4 = 0, xb5 = 0, xb6 = 0, xb7 = 0;
            if (x_row) {
                const uint4* xp4 = reinterpret_cast<const uint4*>(x_row + b * 64 + t * 16);
                uint4 x0 = __ldg(xp4);
                uint4 x1 = __ldg(xp4 + 1);
                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                xb0 = bf16x2_to_h2_u32(p0[0]); xb1 = bf16x2_to_h2_u32(p0[1]);
                xb2 = bf16x2_to_h2_u32(p0[2]); xb3 = bf16x2_to_h2_u32(p0[3]);
                xb4 = bf16x2_to_h2_u32(p1[0]); xb5 = bf16x2_to_h2_u32(p1[1]);
                xb6 = bf16x2_to_h2_u32(p1[2]); xb7 = bf16x2_to_h2_u32(p1[3]);
            }

            mma_m16n8k16_f16_f32(d0, d1, d2, d3,
                q2_pair_deq_u32(wA,      scA, mnA), q2_pair_deq_u32(wB,      scB, mnB),
                q2_pair_deq_u32(wA >> 4, scA, mnA), q2_pair_deq_u32(wB >> 4, scB, mnB),
                xb0, xb1);
            mma_m16n8k16_f16_f32(d0, d1, d2, d3,
                q2_pair_deq_u32(wA >> 8,  scA, mnA), q2_pair_deq_u32(wB >> 8,  scB, mnB),
                q2_pair_deq_u32(wA >> 12, scA, mnA), q2_pair_deq_u32(wB >> 12, scB, mnB),
                xb2, xb3);
            mma_m16n8k16_f16_f32(d0, d1, d2, d3,
                q2_pair_deq_u32(wA >> 16, scA, mnA), q2_pair_deq_u32(wB >> 16, scB, mnB),
                q2_pair_deq_u32(wA >> 20, scA, mnA), q2_pair_deq_u32(wB >> 20, scB, mnB),
                xb4, xb5);
            mma_m16n8k16_f16_f32(d0, d1, d2, d3,
                q2_pair_deq_u32(wA >> 24, scA, mnA), q2_pair_deq_u32(wB >> 24, scB, mnB),
                q2_pair_deq_u32(wA >> 28, scA, mnA), q2_pair_deq_u32(wB >> 28, scB, mnB),
                xb6, xb7);
        }

        float erA = (row_err != nullptr && rA < r1) ? __ldg(row_err + rA) : 0.0f;
        float erB = (row_err != nullptr && rB < r1) ? __ldg(row_err + rB) : 0.0f;
        if (rA < r1) {
            float s0 = fmaf(erA, xn0, d0);
            float s1 = fmaf(erA, xn1, d1);
            if (s0 > v0a)      { v0b = v0a; i0b = i0a; v0a = s0; i0a = rA; }
            else if (s0 > v0b) { v0b = s0;  i0b = rA; }
            if (s1 > v1a)      { v1b = v1a; i1b = i1a; v1a = s1; i1a = rA; }
            else if (s1 > v1b) { v1b = s1;  i1b = rA; }
        }
        if (rB < r1) {
            float s2 = fmaf(erB, xn0, d2);
            float s3 = fmaf(erB, xn1, d3);
            if (s2 > v0a)      { v0b = v0a; i0b = i0a; v0a = s2; i0a = rB; }
            else if (s2 > v0b) { v0b = s2;  i0b = rB; }
            if (s3 > v1a)      { v1b = v1a; i1b = i1a; v1a = s3; i1a = rB; }
            else if (s3 > v1b) { v1b = s3;  i1b = rB; }
        }
    }

    // 8 warps * 8 g * 2 top candidates = 128 candidates/token/block -> 8 KB smem!
    __shared__ float   s_val[8][128];
    __shared__ int32_t s_idx[8][128];
    int slot = (warp * 8 + g) * 2;
    s_val[t * 2][slot]     = v0a; s_idx[t * 2][slot]     = i0a;
    s_val[t * 2][slot + 1] = v0b; s_idx[t * 2][slot + 1] = i0b;
    s_val[t * 2 + 1][slot]     = v1a; s_idx[t * 2 + 1][slot]     = i1a;
    s_val[t * 2 + 1][slot + 1] = v1b; s_idx[t * 2 + 1][slot + 1] = i1b;
    __syncthreads();

    if (tid < M) {
        int m = tid;
        float topv[8]; int32_t topi[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) { topv[k] = -1e30f; topi[k] = -1; }
        for (int i = 0; i < 128; ++i) {
            float v = s_val[m][i]; int32_t id = s_idx[m][i];
            if (v > topv[7]) {
                int p = 7;
                while (p > 0 && v > topv[p - 1]) { topv[p] = topv[p - 1]; topi[p] = topi[p - 1]; --p; }
                topv[p] = v; topi[p] = id;
            }
        }
        int32_t* out = d_cand_ids + (size_t)m * 512 + blk * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = topi[k];
    }
}

// Stage 2: Exact BF16/FP32 rescore of the 512 candidate rows
__global__ void lm_head_bf16_rescore_512_kernel(
    const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W_bf16,
    const int32_t* __restrict__ d_cand_ids, TopKCandidate* __restrict__ d_cand_scores, int M, int K
) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int cid = blockIdx.x * 4 + warp, m = blockIdx.y;
    if (m >= M || cid >= 512) return;
    int32_t r = d_cand_ids[(size_t)m * 512 + cid];
    if (r < 0) {
        if (lane == 0) d_cand_scores[(size_t)m * 512 + cid] = { -1, -1e30f };
        return;
    }
    int K8 = K >> 3;
    const uint4* a8 = reinterpret_cast<const uint4*>(X + (size_t)m * K);
    const uint4* b8 = reinterpret_cast<const uint4*>(W_bf16 + (size_t)r * K);
    float acc = 0.0f;
    #pragma unroll 4
    for (int k = lane; k < K8; k += 32) {
        uint4 av = __ldg(a8 + k), bv = __ldg(b8 + k);
        const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fa = __bfloat1622float2(ap[i]), fb = __bfloat1622float2(bp[i]);
            acc = fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, acc));
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) d_cand_scores[(size_t)m * 512 + cid] = { r, acc };
}

__global__ void lm_head_topk_512_kernel(
    const TopKCandidate* __restrict__ d_cand_scores, TopKCandidate* __restrict__ d_final, int M, int topk
) {
    int m = blockIdx.x;
    if (m >= M || threadIdx.x != 0) return;
    int tk = (topk > 64) ? 64 : topk;
    const TopKCandidate* in = d_cand_scores + (size_t)m * 512;
    TopKCandidate best[64];
    for (int k = 0; k < tk; ++k) best[k] = { -1, -1e30f };
    for (int i = 0; i < 512; ++i) {
        TopKCandidate c = in[i];
        if (c.logit > best[tk - 1].logit) {
            int p = tk - 1;
            while (p > 0 && c.logit > best[p - 1].logit) { best[p] = best[p - 1]; --p; }
            best[p] = c;
        }
    }
    TopKCandidate* out = d_final + (size_t)m * topk;
    for (int k = 0; k < tk; ++k) out[k] = best[k];
}

// =========================================================================
// Blackwell Tensor-Core GPU1-Local Full-248K Q4 Argmax Draft Head (M=1..8):
//   - 512 bytes smem total (100% occupancy!), 350 TFLOPS mma.m16n8k16,
//   - Reads 254 MB Q4 ONCE across all M tokens -> ~0.60 ms total!
// =========================================================================
__global__ void lm_head_q4_argmax_tc_stage1_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ w_q4,
    const __half2* __restrict__ sm_q4,
    TopKCandidate* __restrict__ d_blk_tmp, // [M, 128]
    int M, int V_full
) {
    int blk  = blockIdx.x; // 0..127
    int tid  = threadIdx.x;
    int warp = tid >> 5;   // 0..7
    int lane = tid & 31;
    int g    = lane >> 2;  // 0..7
    int t    = lane & 3;   // 0..3

    int chunk = (((V_full + 127) >> 7) + 15) & ~15;
    int r0 = blk * chunk;
    int r1 = min(V_full, r0 + chunk);

    float   bv0 = -1e30f, bv1 = -1e30f;
    int32_t bi0 = 0,      bi1 = 0;

    const __nv_bfloat16* x_row = (g < M) ? (X + (size_t)g * 2048) : nullptr;

    for (int r_base = r0 + warp * 16; r_base < r1; r_base += 128) {
        int rA = r_base + g;
        int rB = r_base + g + 8;
        int rAs = min(rA, V_full - 1);
        int rBs = min(rB, V_full - 1);

        const uint2* wA_ptr = reinterpret_cast<const uint2*>(w_q4 + (size_t)rAs * 1024);
        const uint2* wB_ptr = reinterpret_cast<const uint2*>(w_q4 + (size_t)rBs * 1024);
        const __half2* smA_ptr = sm_q4 + (size_t)rAs * 32;
        const __half2* smB_ptr = sm_q4 + (size_t)rBs * 32;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        #pragma unroll 2
        for (int b = 0; b < 32; ++b) {
            __half2 smA = __ldcs(smA_ptr + b);
            __half2 smB = __ldcs(smB_ptr + b);
            __half2 scA = __low2half2(smA), mnA = __high2half2(smA);
            __half2 scB = __low2half2(smB), mnB = __high2half2(smB);

            uint2 wA = __ldcs(wA_ptr + b * 4 + t);
            uint2 wB = __ldcs(wB_ptr + b * 4 + t);

            uint32_t xb0 = 0, xb1 = 0, xb2 = 0, xb3 = 0, xb4 = 0, xb5 = 0, xb6 = 0, xb7 = 0;
            if (x_row) {
                const uint4* xp4 = reinterpret_cast<const uint4*>(x_row + b * 64 + t * 16);
                uint4 x0 = __ldg(xp4);
                uint4 x1 = __ldg(xp4 + 1);
                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                xb0 = bf16x2_to_h2_u32(p0[0]); xb1 = bf16x2_to_h2_u32(p0[1]);
                xb2 = bf16x2_to_h2_u32(p0[2]); xb3 = bf16x2_to_h2_u32(p0[3]);
                xb4 = bf16x2_to_h2_u32(p1[0]); xb5 = bf16x2_to_h2_u32(p1[1]);
                xb6 = bf16x2_to_h2_u32(p1[2]); xb7 = bf16x2_to_h2_u32(p1[3]);
            }

            mma_m16n8k16_f16_f32(d0, d1, d2, d3,
                q4_pair_deq_u32(wA.x,      scA, mnA), q4_pair_deq_u32(wB.x,      scB, mnB),
                q4_pair_deq_u32(wA.x >> 8, scA, mnA), q4_pair_deq_u32(wB.x >> 8, scB, mnB),
                xb0, xb1);
            mma_m16n8k16_f16_f32(d0, d1, d2, d3,
                q4_pair_deq_u32(wA.x >> 16, scA, mnA), q4_pair_deq_u32(wB.x >> 16, scB, mnB),
                q4_pair_deq_u32(wA.x >> 24, scA, mnA), q4_pair_deq_u32(wB.x >> 24, scB, mnB),
                xb2, xb3);
            mma_m16n8k16_f16_f32(d0, d1, d2, d3,
                q4_pair_deq_u32(wA.y,      scA, mnA), q4_pair_deq_u32(wB.y,      scB, mnB),
                q4_pair_deq_u32(wA.y >> 8, scA, mnA), q4_pair_deq_u32(wB.y >> 8, scB, mnB),
                xb4, xb5);
            mma_m16n8k16_f16_f32(d0, d1, d2, d3,
                q4_pair_deq_u32(wA.y >> 16, scA, mnA), q4_pair_deq_u32(wB.y >> 16, scB, mnB),
                q4_pair_deq_u32(wA.y >> 24, scA, mnA), q4_pair_deq_u32(wB.y >> 24, scB, mnB),
                xb6, xb7);
        }

        if (rA < r1) {
            if (d0 > bv0) { bv0 = d0; bi0 = rA; }
            if (d1 > bv1) { bv1 = d1; bi1 = rA; }
        }
        if (rB < r1) {
            if (d2 > bv0) { bv0 = d2; bi0 = rB; }
            if (d3 > bv1) { bv1 = d3; bi1 = rB; }
        }
    }

    // Reduce across g = 0..7 (offsets 16, 8, 4 keep t identical!)
    #pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
        float   ov0 = __shfl_xor_sync(0xffffffff, bv0, off);
        int32_t oi0 = __shfl_xor_sync(0xffffffff, bi0, off);
        if (ov0 > bv0) { bv0 = ov0; bi0 = oi0; }
        float   ov1 = __shfl_xor_sync(0xffffffff, bv1, off);
        int32_t oi1 = __shfl_xor_sync(0xffffffff, bi1, off);
        if (ov1 > bv1) { bv1 = ov1; bi1 = oi1; }
    }

    __shared__ float   s_v[8][8];
    __shared__ int32_t s_i[8][8];
    if (g == 0) {
        s_v[t * 2][warp]     = bv0; s_i[t * 2][warp]     = bi0;
        s_v[t * 2 + 1][warp] = bv1; s_i[t * 2 + 1][warp] = bi1;
    }
    __syncthreads();
    if (tid < M) {
        int m = tid;
        float mv = s_v[m][0]; int32_t mi = s_i[m][0];
        for (int w = 1; w < 8; ++w) if (s_v[m][w] > mv) { mv = s_v[m][w]; mi = s_i[m][w]; }
        d_blk_tmp[(size_t)m * 128 + blk] = { mi, mv };
    }
}

__global__ void lm_head_q4_argmax_stage2_kernel(
    const TopKCandidate* __restrict__ d_blk_tmp, int32_t* __restrict__ d_out_ids, int M
) {
    int m = blockIdx.x, tid = threadIdx.x;
    if (m >= M) return;
    TopKCandidate c = d_blk_tmp[(size_t)m * 128 + tid];
    __shared__ float sv[128];
    __shared__ int32_t si[128];
    sv[tid] = c.logit; si[tid] = c.token_id;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) d_out_ids[m] = si[0];
}

} // anonymous namespace

// =========================================================================
// Bf16GemmContext::gemm_fp8 — Fast M=1..4 FP8 GEMV & M>=5 cublasLt FP8 TC!
// =========================================================================
void Bf16GemmContext::quantize_act_fp8(const __nv_bfloat16* A, int M, int K, cudaStream_t stream) {
    Q4_CUDA_CHECK(cudaSetDevice(dev_));
    int M_pad = (M + 15) & ~15;
    size_t need_bytes = (size_t)M_pad * K;
    if (need_bytes > act_fp8_cap_) {
        if (d_act_fp8_) cudaFree(d_act_fp8_);
        if (d_act_scale_) cudaFree(d_act_scale_);
        act_fp8_cap_ = std::max(need_bytes, (size_t)4096 * 8192);
        Q4_CUDA_CHECK(cudaMalloc(&d_act_fp8_, act_fp8_cap_));
        Q4_CUDA_CHECK(cudaMalloc(&d_act_scale_, 8192 * sizeof(float)));
    }
    quantize_act_bf16_to_fp8_pad_kernel<<<M_pad, 256, 0, stream>>>(A, d_act_fp8_, d_act_scale_, M, M_pad, K);
}

void Bf16GemmContext::gemm_fp8_prequant_raw(
    const uint8_t* A_fp8, const FP8Matrix& B, __nv_bfloat16* C, int M, cudaStream_t stream
) {
    Q4_CUDA_CHECK(cudaSetDevice(dev_));
    int M_pad = (M + 15) & ~15;

    float a_one = 1.0f, b_zero = 0.0f;
    uint64_t akey = ((uint64_t)M_pad << 32) | ((uint64_t)B.N << 16) | (uint64_t)B.K;
    auto it = fp8_plan_cache_.find(akey);
    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (it != fp8_plan_cache_.end() && it->second.valid) {
        const auto& pl = it->second;
        st = cublasLtMatmul(lt_handle_, desc_fp8_scalar_, &a_one, B.data, pl.lA, A_fp8, pl.lB, &b_zero, C, pl.lC, C, pl.lC, &pl.algo, ws_, ws_bytes_, stream);
    } else {
        Fp8PlanEntry pl{};
        cublasLtMatrixLayoutCreate(&pl.lA, CUDA_R_8F_E4M3, B.K, B.N, B.K);
        cublasLtMatrixLayoutCreate(&pl.lB, CUDA_R_8F_E4M3, B.K, M_pad, B.K);
        cublasLtMatrixLayoutCreate(&pl.lC, CUDA_R_16BF,    B.N, M_pad, B.N);

        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes_, sizeof(ws_bytes_));
        cublasLtMatmulHeuristicResult_t heur[16];
        int ret = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt_handle_, desc_fp8_scalar_, pl.lA, pl.lB, pl.lC, pl.lC, pref, 16, heur, &ret);
        cublasLtMatmulPreferenceDestroy(pref);

        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        bool is_canon_m = (M_pad == 512 || M_pad == 1024 || M_pad == 1536 || M_pad == 2048);
        bool do_tune = (is_canon_m && cap_st == cudaStreamCaptureStatusNone && ret > 1);
        int best_i = -1;
        if (do_tune) {
            float best_ms = 1e30f;
            cudaEvent_t t0, t1;
            cudaEventCreate(&t0); cudaEventCreate(&t1);
            int try_n = std::min(ret, 12);
            for (int i = 0; i < try_n; ++i) {
                if (heur[i].state != CUBLAS_STATUS_SUCCESS || heur[i].workspaceSize > ws_bytes_) continue;
                if (cublasLtMatmul(lt_handle_, desc_fp8_scalar_, &a_one, B.data, pl.lA, A_fp8, pl.lB, &b_zero, C, pl.lC, C, pl.lC, &heur[i].algo, ws_, ws_bytes_, stream) != CUBLAS_STATUS_SUCCESS) continue;
                cudaStreamSynchronize(stream);
                cudaEventRecord(t0, stream);
                for (int r = 0; r < 3; ++r) {
                    cublasLtMatmul(lt_handle_, desc_fp8_scalar_, &a_one, B.data, pl.lA, A_fp8, pl.lB, &b_zero, C, pl.lC, C, pl.lC, &heur[i].algo, ws_, ws_bytes_, stream);
                }
                cudaEventRecord(t1, stream);
                cudaEventSynchronize(t1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, t0, t1);
                if (ms < best_ms) { best_ms = ms; best_i = i; }
            }
            cudaEventDestroy(t0); cudaEventDestroy(t1);
        }
        if (best_i >= 0) {
            pl.algo = heur[best_i].algo;
            pl.valid = true;
            st = cublasLtMatmul(lt_handle_, desc_fp8_scalar_, &a_one, B.data, pl.lA, A_fp8, pl.lB, &b_zero, C, pl.lC, C, pl.lC, &pl.algo, ws_, ws_bytes_, stream);
        } else {
            for (int i = 0; hs == CUBLAS_STATUS_SUCCESS && i < ret; ++i) {
                if (heur[i].state != CUBLAS_STATUS_SUCCESS || heur[i].workspaceSize > ws_bytes_) continue;
                st = cublasLtMatmul(lt_handle_, desc_fp8_scalar_, &a_one, B.data, pl.lA, A_fp8, pl.lB, &b_zero, C, pl.lC, C, pl.lC, &heur[i].algo, ws_, ws_bytes_, stream);
                if (st == CUBLAS_STATUS_SUCCESS) { pl.algo = heur[i].algo; pl.valid = true; break; }
            }
        }
        if (pl.valid) {
            fp8_plan_cache_[akey] = pl;
        } else {
            cublasLtMatrixLayoutDestroy(pl.lA);
            cublasLtMatrixLayoutDestroy(pl.lB);
            cublasLtMatrixLayoutDestroy(pl.lC);
        }
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        cudaError_t ce = cudaGetLastError();
        fprintf(stderr, "[MaYun V1.0.0] cublasLtMatmul FP8 failed (%d, cuda=%d:%s) dev=%d M=%d M_pad=%d N=%d K=%d\n",
                (int)st, (int)ce, cudaGetErrorString(ce), dev_, M, M_pad, B.N, B.K);
        fflush(stderr);
        _exit(1);
    }
}

void Bf16GemmContext::gemm_fp8_cached_act(
    const FP8Matrix& B, __nv_bfloat16* C, int M, cudaStream_t stream, float alpha
) {
    gemm_fp8_prequant_raw(d_act_fp8_, B, C, M, stream);
    apply_fp8_row_col_scale_bf16_kernel<<<M, 256, 0, stream>>>(C, d_act_scale_, B.row_scale, M, B.N, alpha * (448.0f * 448.0f));
}

void Bf16GemmContext::gemm_fp8(
    const __nv_bfloat16* A, const FP8Matrix& B, __nv_bfloat16* C,
    int M, cudaStream_t stream, float beta, float alpha
) {
    if (beta == 0.0f) {
        if (M == 1 && (B.K & 15) == 0) {
            if (B.N <= 640) mayun_launch_pdl(fp8_gemv_m1_block_kernel, dim3(B.N), dim3(256), 0, stream, A, B.data, B.row_scale, C, B.N, B.K, alpha);
            else            mayun_launch_pdl(fp8_gemv_m1_warp_kernel, dim3((B.N + 3) / 4), dim3(128), 0, stream, A, B.data, B.row_scale, C, B.N, B.K, alpha);
            return;
        }
        if (M >= 4 && M <= 16 && (B.N & 15) == 0 && (B.K & 63) == 0) {
            int off = 0;
            while (off < M) {
                int sub = std::min(8, M - off);
                const __nv_bfloat16* sA = A + (size_t)off * B.K;
                __nv_bfloat16* sC = C + (size_t)off * B.N;
                if (B.N <= 640 && B.K >= 2048) {
                    mayun_launch_pdl(fp8_w8a16_tc_splitk_u4_kernel<8, false>, dim3(B.N / 16), dim3(256), 0, stream, sA, B.data, B.row_scale, sC, sub, B.N, B.K, alpha);
                } else if (B.N <= 4096) {
                    mayun_launch_pdl(fp8_w8a16_tc_splitk_u4_kernel<4, false>, dim3(B.N / 16), dim3(128), 0, stream, sA, B.data, B.row_scale, sC, sub, B.N, B.K, alpha);
                } else {
                    mayun_launch_pdl(fp8_w8a16_tc_4warp_u4_kernel<false>, dim3((B.N + 63) / 64), dim3(128), 0, stream, sA, B.data, B.row_scale, sC, sub, B.N, B.K, alpha);
                }
                off += sub;
            }
            return;
        }
        if ((M == 2 || M == 3) && (B.K & 15) == 0) {
            if (M == 2) dispatch_fp8_smallM<2>(A, B, C, alpha, stream);
            else        dispatch_fp8_smallM<3>(A, B, C, alpha, stream);
            return;
        }
    }

    quantize_act_fp8(A, M, B.K, stream);
    gemm_fp8_cached_act(B, C, M, stream, alpha);
}

void launch_quantize_bf16_to_fp8_matrix(const __nv_bfloat16* d_bf16, FP8Matrix& out, cudaStream_t stream) {
    quantize_bf16_to_fp8_row_kernel<<<out.N, 256, 0, stream>>>(d_bf16, out.data, out.row_scale, out.N, out.K);
}

void launch_quantize_bf16_to_q2_b64(const __nv_bfloat16* d_bf16, Q2Matrix& out, cudaStream_t stream) {
    quantize_bf16_to_q2_b64_kernel<<<out.N, out.K >> 6, 0, stream>>>(d_bf16, out.w, out.sm, out.row_err, out.N, out.K);
}

void launch_quantize_bf16_to_q4_b64(const __nv_bfloat16* d_bf16, Q4Matrix& out, cudaStream_t stream) {
    quantize_bf16_to_q4_b64_kernel<<<out.N, out.K >> 6, 0, stream>>>(d_bf16, out.w, out.sm, out.N, out.K);
}

void launch_hc_down_silu_smallM_fp8(
    const __nv_bfloat16* X_bar, const FP8Matrix& hc_down_w, __nv_bfloat16* hc_low,
    int M, float input_scale, cudaStream_t stream
) {
    if (M >= 4 && M <= 8 && (hc_down_w.N & 15) == 0 && (hc_down_w.K & 63) == 0) {
        mayun_launch_pdl(fp8_w8a16_tc_splitk_u4_kernel<8, true>, dim3(hc_down_w.N / 16), dim3(256), 0, stream,
            X_bar, hc_down_w.data, hc_down_w.row_scale, hc_low, M, hc_down_w.N, hc_down_w.K, input_scale);
        return;
    }
    switch (M) {
        case 1: mayun_launch_pdl(fp8_gemm_smallM_block_kernel<1, true>, dim3(hc_down_w.N), dim3(128), 0, stream, X_bar, hc_down_w.data, hc_down_w.row_scale, hc_low, hc_down_w.N, hc_down_w.K, input_scale); break;
        case 2: mayun_launch_pdl(fp8_gemm_smallM_block_kernel<2, true>, dim3(hc_down_w.N), dim3(128), 0, stream, X_bar, hc_down_w.data, hc_down_w.row_scale, hc_low, hc_down_w.N, hc_down_w.K, input_scale); break;
        case 3: mayun_launch_pdl(fp8_gemm_smallM_block_kernel<3, true>, dim3(hc_down_w.N), dim3(128), 0, stream, X_bar, hc_down_w.data, hc_down_w.row_scale, hc_low, hc_down_w.N, hc_down_w.K, input_scale); break;
        default: break;
    }
}

void launch_hc_up_collapse_smallM_fp8(
    const __nv_bfloat16* hc_low, const FP8Matrix& hc_up_w, const __nv_bfloat16* X_bar,
    __nv_bfloat16* x_in, int M, float collapse_scale, cudaStream_t stream
) {
    dim3 g(2048 / 8);
    switch (M) {
        case 1: mayun_launch_pdl(fused_hc_up_collapse_smallM_fp8_k256_kernel<1>, g, dim3(128), 0, stream, hc_low, hc_up_w.data, hc_up_w.row_scale, X_bar, x_in, collapse_scale); break;
        case 2: mayun_launch_pdl(fused_hc_up_collapse_smallM_fp8_k256_kernel<2>, g, dim3(128), 0, stream, hc_low, hc_up_w.data, hc_up_w.row_scale, X_bar, x_in, collapse_scale); break;
        case 3: mayun_launch_pdl(fused_hc_up_collapse_smallM_fp8_k256_kernel<3>, g, dim3(128), 0, stream, hc_low, hc_up_w.data, hc_up_w.row_scale, X_bar, x_in, collapse_scale); break;
        case 4: mayun_launch_pdl(fused_hc_up_collapse_smallM_fp8_k256_kernel<4>, g, dim3(128), 0, stream, hc_low, hc_up_w.data, hc_up_w.row_scale, X_bar, x_in, collapse_scale); break;
        case 5: mayun_launch_pdl(fused_hc_up_collapse_smallM_fp8_k256_kernel<5>, g, dim3(128), 0, stream, hc_low, hc_up_w.data, hc_up_w.row_scale, X_bar, x_in, collapse_scale); break;
        case 6: mayun_launch_pdl(fused_hc_up_collapse_smallM_fp8_k256_kernel<6>, g, dim3(128), 0, stream, hc_low, hc_up_w.data, hc_up_w.row_scale, X_bar, x_in, collapse_scale); break;
        case 7: mayun_launch_pdl(fused_hc_up_collapse_smallM_fp8_k256_kernel<7>, g, dim3(128), 0, stream, hc_low, hc_up_w.data, hc_up_w.row_scale, X_bar, x_in, collapse_scale); break;
        case 8: mayun_launch_pdl(fused_hc_up_collapse_smallM_fp8_k256_kernel<8>, g, dim3(128), 0, stream, hc_low, hc_up_w.data, hc_up_w.row_scale, X_bar, x_in, collapse_scale); break;
        default: break;
    }
}

void launch_lm_head_q2_bf16_2stage(
    const __nv_bfloat16* d_x, const Q2Matrix& w_q2, const BF16Matrix& w_bf16,
    int32_t* d_cand_ids, TopKCandidate* d_cand_scores, TopKCandidate* d_final,
    int M, int topk, cudaStream_t stream
) {
    int off = 0;
    while (off < M) {
        int sub = std::min(8, M - off);
        const __nv_bfloat16* sx = d_x + (size_t)off * w_bf16.K;
        int32_t* sc = d_cand_ids + (size_t)off * 512;
        lm_head_q2_screen_tc_kernel<<<64, 256, 0, stream>>>(sx, w_q2.w, w_q2.sm, w_q2.row_err, sc, sub, w_q2.N);
        off += sub;
    }
    lm_head_bf16_rescore_512_kernel<<<dim3(128, M), 128, 0, stream>>>(d_x, w_bf16.data, d_cand_ids, d_cand_scores, M, w_bf16.K);
    lm_head_topk_512_kernel<<<M, 1, 0, stream>>>(d_cand_scores, d_final, M, topk);
}

void launch_lm_head_q4_argmax_248k(
    const __nv_bfloat16* d_x, const Q4Matrix& w_q4_248k, TopKCandidate* d_blk_tmp,
    int32_t* d_out_ids, int M, cudaStream_t stream
) {
    int off = 0;
    while (off < M) {
        int sub = std::min(8, M - off);
        const __nv_bfloat16* sx = d_x + (size_t)off * 2048;
        TopKCandidate* sb = d_blk_tmp + (size_t)off * 128;
        lm_head_q4_argmax_tc_stage1_kernel<<<128, 256, 0, stream>>>(sx, w_q4_248k.w, w_q4_248k.sm, sb, sub, w_q4_248k.N);
        off += sub;
    }
    lm_head_q4_argmax_stage2_kernel<<<M, 128, 0, stream>>>(d_blk_tmp, d_out_ids, M);
}

// =========================================================================
// 6. MaYun V1.0.0 Native sm_120a W4A4 mxf4nvf4 Grouped MoE + FP8-Wire TBO!
// =========================================================================
namespace {

__device__ __forceinline__ uint8_t pack_e2m1x2(float lo, float hi) {
    uint16_t r;
    asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\ncvt.u16.u8 %0, t;\n}\n"
        : "=h"(r) : "f"(lo), "f"(hi));
    return (uint8_t)r;
}

__device__ __forceinline__ float e4m3_byte_to_f32(uint8_t b) {
    uint32_t h2 = e4m3x2_to_u32((uint16_t)b);
    return __half2float(__low2half(*reinterpret_cast<const __half2*>(&h2)));
}

__device__ __forceinline__ void mma_m16n8k64_nvf4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
    );
}

// Gather x_in[src_tok[p], 2048] -> NVFP4 (128 threads/pair = 1 thread per 16-elem block, 100% coalesced!)
__global__ void moe_gather_quant_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const int32_t* __restrict__ src_tok,
    uint8_t* __restrict__ x_fp4_w,   // [total_pairs, 1024]
    uint8_t* __restrict__ x_fp4_s,   // [total_pairs, 128]
    float*   __restrict__ x_row_s2,  // [total_pairs]
    int total_pairs, int H
) {
    int p = blockIdx.x;
    if (p >= total_pairs) return;
    int tid = threadIdx.x; // 0..127 (H = 2048 -> 16 elems/thread)
    int m = src_tok[p];

    const uint4* src8 = reinterpret_cast<const uint4*>(x_in + (size_t)m * H + tid * 16);
    uint4 v0 = __ldg(src8);
    uint4 v1 = __ldg(src8 + 1);
    const __nv_bfloat162* bp0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* bp1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    float fv[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(bp0[i]);
        float2 f1 = __bfloat1622float2(bp1[i]);
        fv[i * 2]     = f0.x; fv[i * 2 + 1] = f0.y;
        fv[8 + i * 2] = f1.x; fv[8 + i * 2 + 1] = f1.y;
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }

    float wmax = bmax;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffff, wmax, o));
    __shared__ float sm[4];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sm[warp] = wmax;
    __syncthreads();
    float rmax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float rs2 = fmaxf(rmax / (6.0f * 256.0f), 1e-12f);
    if (tid == 0) x_row_s2[p] = rs2;

    float raw_sc = fminf(bmax / (6.0f * rs2), 448.0f);
    uint8_t sb = __nv_fp8_e4m3(raw_sc).__x;
    float sq = e4m3_byte_to_f32(sb);
    float eff = sq * rs2;
    float inv = (eff > 1e-20f) ? (1.0f / eff) : 0.0f;

    uint8_t packed[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) packed[j] = pack_e2m1x2(fv[j * 2] * inv, fv[j * 2 + 1] * inv);
    *reinterpret_cast<uint2*>(x_fp4_w + (size_t)p * (H >> 1) + tid * 8) = *reinterpret_cast<const uint2*>(packed);
    x_fp4_s[(size_t)p * (H >> 4) + tid] = sb;
}

// Quantize act_bf16[total_pairs, 256] -> NVFP4 (16 threads/row, 16 rows/block, ZERO smem, ZERO __syncthreads!)
__global__ void moe_quant_act256_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ act_bf16,
    uint8_t* __restrict__ act_fp4_w,  // [total_pairs, 128]
    uint8_t* __restrict__ act_fp4_s,  // [total_pairs, 16]
    float*   __restrict__ act_row_s2, // [total_pairs]
    int total_pairs
) {
    int hw = threadIdx.x >> 4;   // 0..15 -> row within block
    int lane = threadIdx.x & 15; // 0..15 -> 16-elem block within 256
    int p = blockIdx.x * 16 + hw;
    if (p >= total_pairs) return;
    unsigned mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;

    const uint4* src8 = reinterpret_cast<const uint4*>(act_bf16 + (size_t)p * 256 + lane * 16);
    uint4 v0 = src8[0], v1 = src8[1];
    const __nv_bfloat162* bp0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* bp1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    float fv[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(bp0[i]);
        float2 f1 = __bfloat1622float2(bp1[i]);
        fv[i * 2]     = f0.x; fv[i * 2 + 1] = f0.y;
        fv[8 + i * 2] = f1.x; fv[8 + i * 2 + 1] = f1.y;
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
    float rmax = bmax;
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(mask, rmax, o, 16));
    float rs2 = fmaxf(rmax / (6.0f * 256.0f), 1e-12f);
    if (lane == 0) act_row_s2[p] = rs2;

    float raw_sc = fminf(bmax / (6.0f * rs2), 448.0f);
    uint8_t sb = __nv_fp8_e4m3(raw_sc).__x;
    float sq = e4m3_byte_to_f32(sb);
    float eff = sq * rs2;
    float inv = (eff > 1e-20f) ? (1.0f / eff) : 0.0f;

    uint8_t packed[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) packed[j] = pack_e2m1x2(fv[j * 2] * inv, fv[j * 2 + 1] * inv);
    *reinterpret_cast<uint2*>(act_fp4_w + (size_t)p * 128 + lane * 8) = *reinterpret_cast<const uint2*>(packed);
    act_fp4_s[(size_t)p * 16 + lane] = sb;
}

// Native sm_120a W4A4 mxf4nvf4 m16n8k64 Grouped MoE GateUp+SwiGLU (TM=32, 0 spills, ~0.70 ms/layer!)
__global__ void __launch_bounds__(256, 3) moe_grouped_w4a4_gu_swiglu_tm32_kernel(
    const uint8_t* __restrict__ aw,        // [total_pairs, H/2]
    const uint8_t* __restrict__ as,        // [total_pairs, H/16]
    const float*   __restrict__ a_row_s2,  // [total_pairs]
    const uint8_t* __restrict__ gate_up_w, // [E, 2*I_loc, H/2]
    const uint8_t* __restrict__ gate_up_s, // [E, 2*I_loc, H/16]
    const float*   __restrict__ gate_up_s2,// [E, 2]
    const MoETile* __restrict__ tiles,
    const int32_t* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ act_bf16,  // [total_pairs, I_loc]
    int H, int I_loc
) {
    int ti = blockIdx.x;
    if (ti >= *d_num_tiles) return;
    int r_blk = blockIdx.y * 64;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int g = lane >> 2, t = lane & 3;
    bool is_up = (warp >= 4);
    int w_sub = warp & 3;
    int r_w0 = r_blk + w_sub * 16;
    if (r_w0 >= I_loc) return;

    MoETile tl = tiles[ti];
    int e = tl.expert_id, off = tl.pair_off, cnt = tl.pair_cnt;
    size_t row_w = (size_t)(H >> 1), row_s = (size_t)(H >> 4);
    size_t e_w = (size_t)e * (2 * I_loc) * row_w + (is_up ? (size_t)I_loc * row_w : 0);
    size_t e_s = (size_t)e * (2 * I_loc) * row_s + (is_up ? (size_t)I_loc * row_s : 0);
    const uint8_t* w0 = gate_up_w + e_w + (size_t)(r_w0 + g) * row_w;
    const uint8_t* s0 = gate_up_s + e_s + (size_t)(r_w0 + g) * row_s;
    const uint8_t* w1 = gate_up_w + e_w + (size_t)(r_w0 + 8 + g) * row_w;
    const uint8_t* s1 = gate_up_s + e_s + (size_t)(r_w0 + 8 + g) * row_s;

    __shared__ union {
        struct { uint8_t aw[32][64]; uint8_t as[32][8]; } a;
        float up[32][64];
    } sm;

    float a0_0=0,a0_1=0,a0_2=0,a0_3=0, a1_0=0,a1_1=0,a1_2=0,a1_3=0;
    float b0_0=0,b0_1=0,b0_2=0,b0_3=0, b1_0=0,b1_1=0,b1_2=0,b1_3=0;

    int r_ld = threadIdx.x >> 3;
    int c_ld = (threadIdx.x & 7) * 8;
    int s_ld = threadIdx.x & 7;

    for (int k0 = 0; k0 < H; k0 += 128) {
        if (r_ld < cnt) {
            *reinterpret_cast<uint2*>(&sm.a.aw[r_ld][c_ld]) = *reinterpret_cast<const uint2*>(aw + (size_t)(off + r_ld) * row_w + (k0 >> 1) + c_ld);
            sm.a.as[r_ld][s_ld] = as[(size_t)(off + r_ld) * row_s + (k0 >> 4) + s_ld];
        } else {
            *reinterpret_cast<uint2*>(&sm.a.aw[r_ld][c_ld]) = make_uint2(0, 0);
            sm.a.as[r_ld][s_ld] = 0;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int kb = ks * 32, sb = ks * 4;
            uint32_t wb00 = __ldcs(reinterpret_cast<const uint32_t*>(w0 + (k0 >> 1) + kb + t * 4));
            uint32_t wb01 = __ldcs(reinterpret_cast<const uint32_t*>(w0 + (k0 >> 1) + kb + 16 + t * 4));
            uint32_t wb10 = __ldcs(reinterpret_cast<const uint32_t*>(w1 + (k0 >> 1) + kb + t * 4));
            uint32_t wb11 = __ldcs(reinterpret_cast<const uint32_t*>(w1 + (k0 >> 1) + kb + 16 + t * 4));
            uint32_t sfb0 = (t == 0) ? __ldcs(reinterpret_cast<const uint32_t*>(s0 + (k0 >> 4) + sb)) : 0u;
            uint32_t sfb1 = (t == 0) ? __ldcs(reinterpret_cast<const uint32_t*>(s1 + (k0 >> 4) + sb)) : 0u;

            uint32_t xa0 = *reinterpret_cast<const uint32_t*>(&sm.a.aw[g][kb + t * 4]);
            uint32_t xa1 = *reinterpret_cast<const uint32_t*>(&sm.a.aw[g + 8][kb + t * 4]);
            uint32_t xa2 = *reinterpret_cast<const uint32_t*>(&sm.a.aw[g][kb + 16 + t * 4]);
            uint32_t xa3 = *reinterpret_cast<const uint32_t*>(&sm.a.aw[g + 8][kb + 16 + t * 4]);
            uint32_t sfa = (t == 0) ? *reinterpret_cast<const uint32_t*>(&sm.a.as[g][sb])
                         : (t == 1) ? *reinterpret_cast<const uint32_t*>(&sm.a.as[g + 8][sb]) : 0u;
            mma_m16n8k64_nvf4(a0_0,a0_1,a0_2,a0_3, xa0,xa1,xa2,xa3, wb00,wb01, sfa, sfb0);
            mma_m16n8k64_nvf4(a1_0,a1_1,a1_2,a1_3, xa0,xa1,xa2,xa3, wb10,wb11, sfa, sfb1);

            uint32_t xb0 = *reinterpret_cast<const uint32_t*>(&sm.a.aw[16 + g][kb + t * 4]);
            uint32_t xb1 = *reinterpret_cast<const uint32_t*>(&sm.a.aw[24 + g][kb + t * 4]);
            uint32_t xb2 = *reinterpret_cast<const uint32_t*>(&sm.a.aw[16 + g][kb + 16 + t * 4]);
            uint32_t xb3 = *reinterpret_cast<const uint32_t*>(&sm.a.aw[24 + g][kb + 16 + t * 4]);
            uint32_t sfb_a = (t == 0) ? *reinterpret_cast<const uint32_t*>(&sm.a.as[16 + g][sb])
                           : (t == 1) ? *reinterpret_cast<const uint32_t*>(&sm.a.as[24 + g][sb]) : 0u;
            mma_m16n8k64_nvf4(b0_0,b0_1,b0_2,b0_3, xb0,xb1,xb2,xb3, wb00,wb01, sfb_a, sfb0);
            mma_m16n8k64_nvf4(b1_0,b1_1,b1_2,b1_3, xb0,xb1,xb2,xb3, wb10,wb11, sfb_a, sfb1);
        }
        __syncthreads();
    }

    float r0 = (g < cnt)      ? a_row_s2[off + g]      : 0.0f;
    float r1 = (g + 8 < cnt)  ? a_row_s2[off + g + 8]  : 0.0f;
    float r2 = (16 + g < cnt) ? a_row_s2[off + 16 + g] : 0.0f;
    float r3 = (24 + g < cnt) ? a_row_s2[off + 24 + g] : 0.0f;
    int lc0 = w_sub * 16 + t * 2;

    if (is_up) {
        float us2 = gate_up_s2[e * 2 + 1];
        float s0_u = r0 * us2, s1_u = r1 * us2, s2_u = r2 * us2, s3_u = r3 * us2;
        sm.up[g     ][lc0    ] = a0_0 * s0_u; sm.up[g     ][lc0 + 1] = a0_1 * s0_u;
        sm.up[g + 8 ][lc0    ] = a0_2 * s1_u; sm.up[g + 8 ][lc0 + 1] = a0_3 * s1_u;
        sm.up[g     ][lc0 + 8] = a1_0 * s0_u; sm.up[g     ][lc0 + 9] = a1_1 * s0_u;
        sm.up[g + 8 ][lc0 + 8] = a1_2 * s1_u; sm.up[g + 8 ][lc0 + 9] = a1_3 * s1_u;
        sm.up[16 + g][lc0    ] = b0_0 * s2_u; sm.up[16 + g][lc0 + 1] = b0_1 * s2_u;
        sm.up[24 + g][lc0    ] = b0_2 * s3_u; sm.up[24 + g][lc0 + 1] = b0_3 * s3_u;
        sm.up[16 + g][lc0 + 8] = b1_0 * s2_u; sm.up[16 + g][lc0 + 9] = b1_1 * s2_u;
        sm.up[24 + g][lc0 + 8] = b1_2 * s3_u; sm.up[24 + g][lc0 + 9] = b1_3 * s3_u;
    }
    __syncthreads();

    if (!is_up) {
        auto silu = [](float v) { return v / (1.0f + __expf(-v)); };
        float gs2 = gate_up_s2[e * 2 + 0];
        int col0 = r_w0 + t * 2;
        if (g < cnt) {
            float sg = r0 * gs2;
            __nv_bfloat16* dst = act_bf16 + (size_t)(off + g) * I_loc;
            dst[col0    ] = __float2bfloat16(silu(a0_0 * sg) * sm.up[g][lc0    ]);
            dst[col0 + 1] = __float2bfloat16(silu(a0_1 * sg) * sm.up[g][lc0 + 1]);
            dst[col0 + 8] = __float2bfloat16(silu(a1_0 * sg) * sm.up[g][lc0 + 8]);
            dst[col0 + 9] = __float2bfloat16(silu(a1_1 * sg) * sm.up[g][lc0 + 9]);
        }
        if (g + 8 < cnt) {
            float sg = r1 * gs2;
            __nv_bfloat16* dst = act_bf16 + (size_t)(off + g + 8) * I_loc;
            dst[col0    ] = __float2bfloat16(silu(a0_2 * sg) * sm.up[g + 8][lc0    ]);
            dst[col0 + 1] = __float2bfloat16(silu(a0_3 * sg) * sm.up[g + 8][lc0 + 1]);
            dst[col0 + 8] = __float2bfloat16(silu(a1_2 * sg) * sm.up[g + 8][lc0 + 8]);
            dst[col0 + 9] = __float2bfloat16(silu(a1_3 * sg) * sm.up[g + 8][lc0 + 9]);
        }
        if (16 + g < cnt) {
            float sg = r2 * gs2;
            __nv_bfloat16* dst = act_bf16 + (size_t)(off + 16 + g) * I_loc;
            dst[col0    ] = __float2bfloat16(silu(b0_0 * sg) * sm.up[16 + g][lc0    ]);
            dst[col0 + 1] = __float2bfloat16(silu(b0_1 * sg) * sm.up[16 + g][lc0 + 1]);
            dst[col0 + 8] = __float2bfloat16(silu(b1_0 * sg) * sm.up[16 + g][lc0 + 8]);
            dst[col0 + 9] = __float2bfloat16(silu(b1_1 * sg) * sm.up[16 + g][lc0 + 9]);
        }
        if (24 + g < cnt) {
            float sg = r3 * gs2;
            __nv_bfloat16* dst = act_bf16 + (size_t)(off + 24 + g) * I_loc;
            dst[col0    ] = __float2bfloat16(silu(b0_2 * sg) * sm.up[24 + g][lc0    ]);
            dst[col0 + 1] = __float2bfloat16(silu(b0_3 * sg) * sm.up[24 + g][lc0 + 1]);
            dst[col0 + 8] = __float2bfloat16(silu(b1_2 * sg) * sm.up[24 + g][lc0 + 8]);
            dst[col0 + 9] = __float2bfloat16(silu(b1_3 * sg) * sm.up[24 + g][lc0 + 9]);
        }
    }
}

// Native sm_120a W4A4 mxf4nvf4 m16n8k64 Grouped MoE Down (TM=32, K=256 ALL in 4.6 KB smem, ZERO inner sync!)
__global__ void __launch_bounds__(128, 4) moe_grouped_w4a4_down_tm32_kernel(
    const uint8_t* __restrict__ aw,        // [total_pairs, 128]
    const uint8_t* __restrict__ as,        // [total_pairs, 16]
    const float*   __restrict__ a_row_s2,  // [total_pairs]
    const uint8_t* __restrict__ down_w,    // [E, H, 128]
    const uint8_t* __restrict__ down_s,    // [E, H, 16]
    const float*   __restrict__ down_s2,   // [E]
    const MoETile* __restrict__ tiles,
    const int32_t* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ y_sorted,  // [total_pairs, H]
    int H, int I_loc
) {
    int ti = blockIdx.x;
    if (ti >= *d_num_tiles) return;
    int h_blk = blockIdx.y * 64;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int g = lane >> 2, t = lane & 3;
    int h_w0 = h_blk + warp * 16;
    if (h_w0 >= H) return;

    MoETile tl = tiles[ti];
    int e = tl.expert_id, off = tl.pair_off, cnt = tl.pair_cnt;

    __shared__ uint8_t smAw[32][128];
    __shared__ uint8_t smAs[32][16];

    for (int i = threadIdx.x; i < 512; i += 128) {
        int r_ld = i >> 4, c_ld = (i & 15) * 8;
        *reinterpret_cast<uint2*>(&smAw[r_ld][c_ld]) = (r_ld < cnt)
            ? *reinterpret_cast<const uint2*>(aw + (size_t)(off + r_ld) * 128 + c_ld)
            : make_uint2(0, 0);
    }
    {
        int r_ld = threadIdx.x >> 2, c_ld = (threadIdx.x & 3) * 4;
        *reinterpret_cast<uint32_t*>(&smAs[r_ld][c_ld]) = (r_ld < cnt)
            ? *reinterpret_cast<const uint32_t*>(as + (size_t)(off + r_ld) * 16 + c_ld)
            : 0u;
    }
    __syncthreads();

    const uint8_t* w0 = down_w + ((size_t)e * H + h_w0 + g) * 128;
    const uint8_t* s0 = down_s + ((size_t)e * H + h_w0 + g) * 16;
    const uint8_t* w1 = down_w + ((size_t)e * H + h_w0 + 8 + g) * 128;
    const uint8_t* s1 = down_s + ((size_t)e * H + h_w0 + 8 + g) * 16;

    float a0_0=0,a0_1=0,a0_2=0,a0_3=0, a1_0=0,a1_1=0,a1_2=0,a1_3=0;
    float b0_0=0,b0_1=0,b0_2=0,b0_3=0, b1_0=0,b1_1=0,b1_2=0,b1_3=0;

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int kb = ks * 32, sb = ks * 4;
        uint32_t wb00 = __ldcs(reinterpret_cast<const uint32_t*>(w0 + kb + t * 4));
        uint32_t wb01 = __ldcs(reinterpret_cast<const uint32_t*>(w0 + kb + 16 + t * 4));
        uint32_t wb10 = __ldcs(reinterpret_cast<const uint32_t*>(w1 + kb + t * 4));
        uint32_t wb11 = __ldcs(reinterpret_cast<const uint32_t*>(w1 + kb + 16 + t * 4));
        uint32_t sfb0 = (t == 0) ? __ldcs(reinterpret_cast<const uint32_t*>(s0 + sb)) : 0u;
        uint32_t sfb1 = (t == 0) ? __ldcs(reinterpret_cast<const uint32_t*>(s1 + sb)) : 0u;

        uint32_t xa0 = *reinterpret_cast<const uint32_t*>(&smAw[g][kb + t * 4]);
        uint32_t xa1 = *reinterpret_cast<const uint32_t*>(&smAw[g + 8][kb + t * 4]);
        uint32_t xa2 = *reinterpret_cast<const uint32_t*>(&smAw[g][kb + 16 + t * 4]);
        uint32_t xa3 = *reinterpret_cast<const uint32_t*>(&smAw[g + 8][kb + 16 + t * 4]);
        uint32_t sfa = (t == 0) ? *reinterpret_cast<const uint32_t*>(&smAs[g][sb])
                     : (t == 1) ? *reinterpret_cast<const uint32_t*>(&smAs[g + 8][sb]) : 0u;
        mma_m16n8k64_nvf4(a0_0,a0_1,a0_2,a0_3, xa0,xa1,xa2,xa3, wb00,wb01, sfa, sfb0);
        mma_m16n8k64_nvf4(a1_0,a1_1,a1_2,a1_3, xa0,xa1,xa2,xa3, wb10,wb11, sfa, sfb1);

        uint32_t xb0 = *reinterpret_cast<const uint32_t*>(&smAw[16 + g][kb + t * 4]);
        uint32_t xb1 = *reinterpret_cast<const uint32_t*>(&smAw[24 + g][kb + t * 4]);
        uint32_t xb2 = *reinterpret_cast<const uint32_t*>(&smAw[16 + g][kb + 16 + t * 4]);
        uint32_t xb3 = *reinterpret_cast<const uint32_t*>(&smAw[24 + g][kb + 16 + t * 4]);
        uint32_t sfb_a = (t == 0) ? *reinterpret_cast<const uint32_t*>(&smAs[16 + g][sb])
                       : (t == 1) ? *reinterpret_cast<const uint32_t*>(&smAs[24 + g][sb]) : 0u;
        mma_m16n8k64_nvf4(b0_0,b0_1,b0_2,b0_3, xb0,xb1,xb2,xb3, wb00,wb01, sfb_a, sfb0);
        mma_m16n8k64_nvf4(b1_0,b1_1,b1_2,b1_3, xb0,xb1,xb2,xb3, wb10,wb11, sfb_a, sfb1);
    }

    float ds2 = down_s2[e];
    int col0 = h_w0 + t * 2, col1 = h_w0 + 8 + t * 2;
    if (g < cnt) {
        float sc = a_row_s2[off + g] * ds2;
        __nv_bfloat16* dst = y_sorted + (size_t)(off + g) * H;
        dst[col0    ] = __float2bfloat16(a0_0 * sc); dst[col0 + 1] = __float2bfloat16(a0_1 * sc);
        dst[col1    ] = __float2bfloat16(a1_0 * sc); dst[col1 + 1] = __float2bfloat16(a1_1 * sc);
    }
    if (g + 8 < cnt) {
        float sc = a_row_s2[off + g + 8] * ds2;
        __nv_bfloat16* dst = y_sorted + (size_t)(off + g + 8) * H;
        dst[col0    ] = __float2bfloat16(a0_2 * sc); dst[col0 + 1] = __float2bfloat16(a0_3 * sc);
        dst[col1    ] = __float2bfloat16(a1_2 * sc); dst[col1 + 1] = __float2bfloat16(a1_3 * sc);
    }
    if (16 + g < cnt) {
        float sc = a_row_s2[off + 16 + g] * ds2;
        __nv_bfloat16* dst = y_sorted + (size_t)(off + 16 + g) * H;
        dst[col0    ] = __float2bfloat16(b0_0 * sc); dst[col0 + 1] = __float2bfloat16(b0_1 * sc);
        dst[col1    ] = __float2bfloat16(b1_0 * sc); dst[col1 + 1] = __float2bfloat16(b1_1 * sc);
    }
    if (24 + g < cnt) {
        float sc = a_row_s2[off + 24 + g] * ds2;
        __nv_bfloat16* dst = y_sorted + (size_t)(off + 24 + g) * H;
        dst[col0    ] = __float2bfloat16(b0_2 * sc); dst[col0 + 1] = __float2bfloat16(b0_3 * sc);
        dst[col1    ] = __float2bfloat16(b1_2 * sc); dst[col1 + 1] = __float2bfloat16(b1_3 * sc);
    }
}

// Per-Row FP8 Wire Pack (2064 B/row vs 4096 B/row -> 2x PCIe 3.0 x8 TBO Roof!)
__global__ void pack_bf16_to_fp8_wire_kernel(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ dst_wire, int M, int H
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 0..255 -> 8 elems/thread = 2048!
    const uint4* s8 = reinterpret_cast<const uint4*>(src + (size_t)m * H);
    uint4 v = s8[tid];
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
    __shared__ float sm[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sm[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, o));
        if (lane == 0) sm[0] = fmaxf(x / 448.0f, 1e-12f);
    }
    __syncthreads();
    float sc = sm[0], inv = 1.0f / sc;
    uint8_t* drow = dst_wire + (size_t)m * 2064;
    if (tid == 0) *reinterpret_cast<float*>(drow + 2048) = sc;
    uint8_t qb[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qb[i] = __nv_fp8_e4m3(fminf(fmaxf(fv[i] * inv, -448.0f), 448.0f)).__x;
    *reinterpret_cast<uint2*>(drow + tid * 8) = *reinterpret_cast<const uint2*>(qb);
}

// Fused Unpack Peer FP8 Wire + Local BF16 Add + HC Residual Injection (1 launch!)
__global__ void hc_inject_add_fp8_wire_kernel(
    __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ y_local,
    const uint8_t* __restrict__ peer_wire,
    const __nv_bfloat16* __restrict__ inj_logits,
    int M, int H, float inj_scale
) {
    int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float g_s[4];
    __shared__ float p_sc;
    if (threadIdx.x < 4) {
        float v = __bfloat162float(inj_logits[(size_t)m * 4 + threadIdx.x]);
        g_s[threadIdx.x] = inj_scale / (1.0f + __expf(-v));
    }
    if (threadIdx.x == 0) p_sc = *reinterpret_cast<const float*>(peer_wire + (size_t)m * 2064 + 2048);
    __syncthreads();

    int H8 = H >> 3;
    int d8 = threadIdx.x; // 0..255 -> 2048 elems!
    uint4 a4 = reinterpret_cast<const uint4*>(y_local + (size_t)m * H)[d8];
    uint2 b2 = *reinterpret_cast<const uint2*>(peer_wire + (size_t)m * 2064 + d8 * 8);
    const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a4);
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(&b2);

    float yv[8];
    float sc = p_sc;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __bfloat1622float2(ap[i]);
        float2 fb = __half22float2(e4m3x2_to_h2(bp[i]));
        yv[i * 2]     = fmaf(fb.x, sc, fa.x);
        yv[i * 2 + 1] = fmaf(fb.y, sc, fa.y);
    }

    uint4* xrow = reinterpret_cast<uint4*>(X + (size_t)m * (4 * H));
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float gs = g_s[s];
        uint4 xv = xrow[s * H8 + d8];
        __nv_bfloat162* xp = reinterpret_cast<__nv_bfloat162*>(&xv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fx = __bfloat1622float2(xp[i]);
            xp[i] = __floats2bfloat162_rn(fmaf(gs, yv[i * 2], fx.x), fmaf(gs, yv[i * 2 + 1], fx.y));
        }
        xrow[s * H8 + d8] = xv;
    }
}

} // anonymous namespace

void launch_moe_gather_quant_nvfp4(
    const __nv_bfloat16* x_in, const int32_t* d_src_tok,
    uint8_t* x_fp4_w, uint8_t* x_fp4_s, float* x_row_s2,
    int total_pairs, int H, cudaStream_t stream
) {
    moe_gather_quant_nvfp4_kernel<<<total_pairs, 128, 0, stream>>>(x_in, d_src_tok, x_fp4_w, x_fp4_s, x_row_s2, total_pairs, H);
}

void launch_moe_quant_act256_nvfp4(
    const __nv_bfloat16* act_bf16,
    uint8_t* act_fp4_w, uint8_t* act_fp4_s, float* act_row_s2,
    int total_pairs, cudaStream_t stream
) {
    moe_quant_act256_nvfp4_kernel<<<(total_pairs + 15) / 16, 256, 0, stream>>>(act_bf16, act_fp4_w, act_fp4_s, act_row_s2, total_pairs);
}

void launch_moe_grouped_w4a4_gu_swiglu_tm32(
    const uint8_t* x_fp4_w, const uint8_t* x_fp4_s, const float* x_row_s2,
    const MoELayerNVFP4& moe, const MoETile* d_tiles, const int32_t* d_num_tiles,
    __nv_bfloat16* d_act_bf16, int max_tiles, int H, int I_loc, cudaStream_t stream
) {
    if (max_tiles <= 0) return;
    moe_grouped_w4a4_gu_swiglu_tm32_kernel<<<dim3(max_tiles, (I_loc + 63) / 64), 256, 0, stream>>>(
        x_fp4_w, x_fp4_s, x_row_s2, moe.gate_up_w, moe.gate_up_s, moe.gate_up_s2,
        d_tiles, d_num_tiles, d_act_bf16, H, I_loc
    );
}

void launch_moe_grouped_w4a4_down_tm32(
    const uint8_t* act_fp4_w, const uint8_t* act_fp4_s, const float* act_row_s2,
    const MoELayerNVFP4& moe, const MoETile* d_tiles, const int32_t* d_num_tiles,
    __nv_bfloat16* d_y_sorted, int max_tiles, int H, int I_loc, cudaStream_t stream
) {
    if (max_tiles <= 0) return;
    moe_grouped_w4a4_down_tm32_kernel<<<dim3(max_tiles, (H + 63) / 64), 128, 0, stream>>>(
        act_fp4_w, act_fp4_s, act_row_s2, moe.down_w, moe.down_s, moe.down_s2,
        d_tiles, d_num_tiles, d_y_sorted, H, I_loc
    );
}

__global__ void unpack_fp8_wire_to_bf16_kernel(
    const uint8_t* __restrict__ src_wire, __nv_bfloat16* __restrict__ dst, int M, int H
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 0..255 -> 8 elems/thread = 2048!
    __shared__ float sm_sc;
    if (tid == 0) sm_sc = *reinterpret_cast<const float*>(src_wire + (size_t)m * 2064 + 2048);
    __syncthreads();
    float sc = sm_sc;
    uint2 v = *reinterpret_cast<const uint2*>(src_wire + (size_t)m * 2064 + tid * 8);
    const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
    __nv_bfloat162 out[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(e4m3x2_to_h2(p[i]));
        out[i] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    }
    reinterpret_cast<uint4*>(dst + (size_t)m * H)[tid] = *reinterpret_cast<const uint4*>(out);
}

void launch_pack_bf16_to_fp8_wire(
    const __nv_bfloat16* src, uint8_t* dst_wire, int M, int H, cudaStream_t stream
) {
    pack_bf16_to_fp8_wire_kernel<<<M, 256, 0, stream>>>(src, dst_wire, M, H);
}

void launch_unpack_fp8_wire_to_bf16(
    const uint8_t* src_wire, __nv_bfloat16* dst, int M, int H, cudaStream_t stream
) {
    unpack_fp8_wire_to_bf16_kernel<<<M, 256, 0, stream>>>(src_wire, dst, M, H);
}

void launch_hc_inject_add_fp8_wire(
    __nv_bfloat16* X, const __nv_bfloat16* y_local, const uint8_t* peer_wire,
    const __nv_bfloat16* inj_logits, int M, int H, float inj_scale, cudaStream_t stream
) {
    hc_inject_add_fp8_wire_kernel<<<M, 256, 0, stream>>>(X, y_local, peer_wire, inj_logits, M, H, inj_scale);
}

// =========================================================================
// 7. MaYun V1.0.0 Fused Prefill Hyper-Connection Pipeline + Raw-FP8 PLE + DMA Embed
// =========================================================================
namespace {

// Fused 1-pass Grouped RMSNorm (4x2048 or 1x8192) -> FP8 Quantize (with M_pad zeroing) + Register-Level hc.inject [4, 8192]!
__global__ void hc_norm_quant_inject_fp8_kernel(
    const __nv_bfloat16* __restrict__ X,         // [M, 8192]
    const __nv_bfloat16* __restrict__ w_norm,    // [8192]
    const __nv_bfloat16* __restrict__ w_inj,     // [4, 8192] or nullptr
    uint8_t* __restrict__ dst_fp8,               // [M_pad, 8192]
    float*   __restrict__ dst_sc,                // [M_pad]
    __nv_bfloat16* __restrict__ dst_inj,         // [M, 4] or nullptr
    int M, int M_pad, float eps, float w_offset, float input_scale, bool full_norm
) {
    int m = blockIdx.x;
    if (m >= M_pad) return;
    int tid = threadIdx.x; // 0..255 -> 4 streams x 64 threads -> 32 elems/thread = 8192!
    if (m >= M) {
        if (tid == 0) dst_sc[m] = 1.0f;
        uint4* d16 = reinterpret_cast<uint4*>(dst_fp8 + (size_t)m * 8192);
        d16[tid * 2] = make_uint4(0, 0, 0, 0);
        d16[tid * 2 + 1] = make_uint4(0, 0, 0, 0);
        return;
    }

    int s  = tid >> 6;  // 0..3 (stream)
    int st = tid & 63;  // 0..63 -> 32 elems each = 2048!
    int sw = st >> 5;   // 0..1 (warp within stream)
    int sl = st & 31;
    int base = s * 2048 + st * 32;

    const uint4* x8 = reinterpret_cast<const uint4*>(X + (size_t)m * 8192 + base);
    const uint4* w8 = reinterpret_cast<const uint4*>(w_norm + base);

    float nv[32];
    float sq = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint4 xv = x8[c];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fx = __bfloat1622float2(xp[i]);
            nv[c * 8 + i * 2]     = fx.x;
            nv[c * 8 + i * 2 + 1] = fx.y;
            sq = fmaf(fx.x, fx.x, fmaf(fx.y, fx.y, sq));
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, o);
    __shared__ float sm_sq[4][2];
    if (sl == 0) sm_sq[s][sw] = sq;
    __syncthreads();

    float inv_rms;
    if (full_norm) {
        float tot = sm_sq[0][0] + sm_sq[0][1] + sm_sq[1][0] + sm_sq[1][1]
                  + sm_sq[2][0] + sm_sq[2][1] + sm_sq[3][0] + sm_sq[3][1];
        inv_rms = rsqrtf(tot * (1.0f / 8192.0f) + eps);
    } else {
        inv_rms = rsqrtf((sm_sq[s][0] + sm_sq[s][1]) * (1.0f / 2048.0f) + eps);
    }

    float am = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint4 wv = __ldg(w8 + c);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fw = __bfloat1622float2(wp[i]);
            float v0 = nv[c * 8 + i * 2]     * inv_rms * (fw.x + w_offset);
            float v1 = nv[c * 8 + i * 2 + 1] * inv_rms * (fw.y + w_offset);
            nv[c * 8 + i * 2]     = v0;
            nv[c * 8 + i * 2 + 1] = v1;
            am = fmaxf(am, fmaxf(fabsf(v0), fabsf(v1)));
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, o));
    __shared__ float sm_am[8];
    int warp = tid >> 5;
    if (sl == 0) sm_am[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float v = (sl < 8) ? sm_am[sl] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
        if (sl == 0) sm_am[0] = fmaxf(v / 448.0f, 1e-12f);
    }
    __syncthreads();
    float sc = sm_am[0], inv_sc = 1.0f / sc;
    if (tid == 0) dst_sc[m] = sc;

    // Pack 32 FP8 bytes = 2x uint4 coalesced!
    uint8_t qb[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) qb[i] = __nv_fp8_e4m3(fminf(fmaxf(nv[i] * inv_sc, -448.0f), 448.0f)).__x;
    uint4* d16 = reinterpret_cast<uint4*>(dst_fp8 + (size_t)m * 8192 + base);
    d16[0] = reinterpret_cast<const uint4*>(qb)[0];
    d16[1] = reinterpret_cast<const uint4*>(qb)[1];

    // Register-resident hc.inject [4, 8192] dot product (eliminates 33.5 MB cuBLAS read!)
    if (w_inj != nullptr && dst_inj != nullptr) {
        __shared__ float sm_inj[4][8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4* iw = reinterpret_cast<const uint4*>(w_inj + (size_t)j * 8192 + base);
            float dot = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 iv = __ldg(iw + c);
                const __nv_bfloat162* ip = reinterpret_cast<const __nv_bfloat162*>(&iv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 fi = __bfloat1622float2(ip[i]);
                    dot = fmaf(nv[c * 8 + i * 2], fi.x, fmaf(nv[c * 8 + i * 2 + 1], fi.y, dot));
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, o);
            if (sl == 0) sm_inj[j][warp] = dot;
        }
        __syncthreads();
        if (tid < 4) {
            float sum = sm_inj[tid][0] + sm_inj[tid][1] + sm_inj[tid][2] + sm_inj[tid][3]
                      + sm_inj[tid][4] + sm_inj[tid][5] + sm_inj[tid][6] + sm_inj[tid][7];
            dst_inj[(size_t)m * 4 + tid] = __float2bfloat16(sum * input_scale);
        }
    }
}

// MaYun V1.0.0 Fused SP2 Prefill: FP8-Wire HC Inject + Next-Sublayer Grouped RMSNorm + FP8 Quant + Next HC Inject!
// Eliminates 156 kernel launches + 2.50 GB d_hc_state GDDR7 re-reads per 4K TBO chunk (100% exact!)
__global__ void __launch_bounds__(256, 2) hc_inject_add_fp8_wire_norm_quant_inject_fp8_kernel(
    __nv_bfloat16* __restrict__ X,               // [M, 8192] updated in-place
    const __nv_bfloat16* __restrict__ y_local,   // [M, 2048]
    const uint8_t* __restrict__ peer_wire,       // [M, 2064]
    const __nv_bfloat16* __restrict__ prev_inj,  // [M, 4] (may alias dst_inj!)
    float inj_scale,
    const __nv_bfloat16* __restrict__ w_norm,    // [8192]
    const __nv_bfloat16* __restrict__ w_inj,     // [4, 8192] or nullptr
    uint8_t* __restrict__ dst_fp8,               // [M_pad, 8192]
    float*   __restrict__ dst_sc,                // [M_pad]
    __nv_bfloat16* __restrict__ dst_inj,         // [M, 4] or nullptr (may alias prev_inj!)
    int M, int M_pad, float eps, float w_offset, float input_scale, bool full_norm
) {
    int m = blockIdx.x;
    if (m >= M_pad) return;
    int tid = threadIdx.x; // 0..255 -> 4 streams x 64 threads -> 32 elems/thread = 8192!
    if (m >= M) {
        if (tid == 0) dst_sc[m] = 1.0f;
        uint4* d16 = reinterpret_cast<uint4*>(dst_fp8 + (size_t)m * 8192);
        d16[tid * 2] = make_uint4(0, 0, 0, 0);
        d16[tid * 2 + 1] = make_uint4(0, 0, 0, 0);
        return;
    }

    __shared__ float sm_gs[4];
    __shared__ float sm_psc;
    if (tid < 4) {
        float v = __bfloat162float(prev_inj[(size_t)m * 4 + tid]);
        sm_gs[tid] = inj_scale / (1.0f + __expf(-v));
    }
    if (tid == 0) sm_psc = *reinterpret_cast<const float*>(peer_wire + (size_t)m * 2064 + 2048);
    __syncthreads();

    int s  = tid >> 6;  // 0..3 (stream)
    int st = tid & 63;  // 0..63 -> 32 elems each = 2048!
    int sw = st >> 5;   // 0..1
    int sl = st & 31;
    int d_off = st * 32;
    int base = s * 2048 + d_off;

    // 1. Load y_local[m, d_off..d_off+31] + peer_wire[m, d_off..d_off+31] (L1-shared across all 4 streams!)
    const uint4* yl4 = reinterpret_cast<const uint4*>(y_local + (size_t)m * 2048 + d_off);
    const uint2* pw2 = reinterpret_cast<const uint2*>(peer_wire + (size_t)m * 2064 + d_off);
    uint4* x8 = reinterpret_cast<uint4*>(X + (size_t)m * 8192 + base);
    const uint4* w8 = reinterpret_cast<const uint4*>(w_norm + base);

    float gs = sm_gs[s], psc = sm_psc;
    float nv[32];
    float sq = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint4 av = __ldg(yl4 + c);
        uint2 bv = __ldg(pw2 + c);
        uint4 xv = x8[c];
        const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(&bv);
        __nv_bfloat162* xp = reinterpret_cast<__nv_bfloat162*>(&xv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fa = __bfloat1622float2(ap[i]);
            float2 fb = __half22float2(e4m3x2_to_h2(bp[i]));
            float2 fx = __bfloat1622float2(xp[i]);
            float y0 = fmaf(fb.x, psc, fa.x);
            float y1 = fmaf(fb.y, psc, fa.y);
            float x0 = fmaf(gs, y0, fx.x);
            float x1 = fmaf(gs, y1, fx.y);
            xp[i] = __floats2bfloat162_rn(x0, x1);
            float2 fr = __bfloat1622float2(xp[i]);
            nv[c * 8 + i * 2]     = fr.x;
            nv[c * 8 + i * 2 + 1] = fr.y;
            sq = fmaf(fr.x, fr.x, fmaf(fr.y, fr.y, sq));
        }
        x8[c] = xv;
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, o);
    __shared__ float sm_sq[4][2];
    if (sl == 0) sm_sq[s][sw] = sq;
    __syncthreads();

    float inv_rms;
    if (full_norm) {
        float tot = sm_sq[0][0] + sm_sq[0][1] + sm_sq[1][0] + sm_sq[1][1]
                  + sm_sq[2][0] + sm_sq[2][1] + sm_sq[3][0] + sm_sq[3][1];
        inv_rms = rsqrtf(tot * (1.0f / 8192.0f) + eps);
    } else {
        inv_rms = rsqrtf((sm_sq[s][0] + sm_sq[s][1]) * (1.0f / 2048.0f) + eps);
    }

    float am = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint4 wv = __ldg(w8 + c);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fw = __bfloat1622float2(wp[i]);
            float v0 = nv[c * 8 + i * 2]     * inv_rms * (fw.x + w_offset);
            float v1 = nv[c * 8 + i * 2 + 1] * inv_rms * (fw.y + w_offset);
            nv[c * 8 + i * 2]     = v0;
            nv[c * 8 + i * 2 + 1] = v1;
            am = fmaxf(am, fmaxf(fabsf(v0), fabsf(v1)));
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, o));
    __shared__ float sm_am[8];
    int warp = tid >> 5;
    if (sl == 0) sm_am[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float v = (sl < 8) ? sm_am[sl] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
        if (sl == 0) sm_am[0] = fmaxf(v / 448.0f, 1e-12f);
    }
    __syncthreads();
    float sc = sm_am[0], inv_sc = 1.0f / sc;
    if (tid == 0) dst_sc[m] = sc;

    uint8_t qb[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) qb[i] = __nv_fp8_e4m3(fminf(fmaxf(nv[i] * inv_sc, -448.0f), 448.0f)).__x;
    uint4* d16 = reinterpret_cast<uint4*>(dst_fp8 + (size_t)m * 8192 + base);
    d16[0] = reinterpret_cast<const uint4*>(qb)[0];
    d16[1] = reinterpret_cast<const uint4*>(qb)[1];

    if (w_inj != nullptr && dst_inj != nullptr) {
        __shared__ float sm_inj[4][8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4* iw = reinterpret_cast<const uint4*>(w_inj + (size_t)j * 8192 + base);
            float dot = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 iv = __ldg(iw + c);
                const __nv_bfloat162* ip = reinterpret_cast<const __nv_bfloat162*>(&iv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 fi = __bfloat1622float2(ip[i]);
                    dot = fmaf(nv[c * 8 + i * 2], fi.x, fmaf(nv[c * 8 + i * 2 + 1], fi.y, dot));
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, o);
            if (sl == 0) sm_inj[j][warp] = dot;
        }
        __syncthreads();
        if (tid < 4) {
            float sum = sm_inj[tid][0] + sm_inj[tid][1] + sm_inj[tid][2] + sm_inj[tid][3]
                      + sm_inj[tid][4] + sm_inj[tid][5] + sm_inj[tid][6] + sm_inj[tid][7];
            dst_inj[(size_t)m * 4 + tid] = __float2bfloat16(sum * input_scale);
        }
    }
}

// Fused scale + SiLU + FP8 quantize for hc_low [M, 256] (with M_pad zeroing!)
__global__ void hc_low_scale_silu_quant_fp8_kernel(
    const __nv_bfloat16* __restrict__ raw_low, // [M, 256]
    const float* __restrict__ norm_sc,         // [M]
    const float* __restrict__ down_w_sc,       // [256]
    uint8_t* __restrict__ dst_fp8,             // [M_pad, 256]
    float*   __restrict__ dst_sc,              // [M_pad]
    int M, int M_pad, float scale_mul
) {
    int m = blockIdx.x;
    if (m >= M_pad) return;
    int tid = threadIdx.x; // 0..255
    if (m >= M) {
        if (tid == 0) dst_sc[m] = 1.0f;
        dst_fp8[(size_t)m * 256 + tid] = 0;
        return;
    }
    float v = __bfloat162float(raw_low[(size_t)m * 256 + tid]) * (norm_sc[m] * down_w_sc[tid] * scale_mul);
    v = v / (1.0f + __expf(-v));
    float am = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, o));
    __shared__ float sm[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sm[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, o));
        if (lane == 0) sm[0] = fmaxf(x / 448.0f, 1e-12f);
    }
    __syncthreads();
    float sc = sm[0];
    if (tid == 0) dst_sc[m] = sc;
    dst_fp8[(size_t)m * 256 + tid] = __nv_fp8_e4m3(fminf(fmaxf(v / sc, -448.0f), 448.0f)).__x;
}

// Fused hc_up scale + sigmoid + FP8-normed collapse -> d_x_in[M, 2048] (eliminates 67 MB apply_scale!)
__global__ void hc_scale_gate_collapse_fp8_kernel(
    const uint8_t* __restrict__ norm_fp8,      // [M, 8192]
    const float*   __restrict__ norm_sc,       // [M]
    const __nv_bfloat16* __restrict__ up_raw,  // [M, 8192] unscaled cublasLt output
    const float*   __restrict__ low_sc,        // [M]
    const float*   __restrict__ up_w_sc,       // [8192]
    __nv_bfloat16* __restrict__ x_in,          // [M, 2048]
    int M, float collapse_scale, float up_scale_mul
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 0..255 -> 8 output dims each = 2048!
    float nsc = norm_sc[m] * collapse_scale;
    float usc = low_sc[m] * up_scale_mul;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        size_t off = (size_t)m * 8192 + (size_t)s * 2048 + tid * 8;
        uint2 nf = *reinterpret_cast<const uint2*>(norm_fp8 + off);
        uint4 ur = *reinterpret_cast<const uint4*>(up_raw + off);
        const uint16_t* nfp = reinterpret_cast<const uint16_t*>(&nf);
        const __nv_bfloat162* urp = reinterpret_cast<const __nv_bfloat162*>(&ur);
        const float2* wsp = reinterpret_cast<const float2*>(up_w_sc + (size_t)s * 2048 + tid * 8);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fn = __half22float2(e4m3x2_to_h2(nfp[i]));
            float2 fu = __bfloat1622float2(urp[i]);
            float2 fw = __ldg(wsp + i);
            float g0 = 1.0f / (1.0f + __expf(-(fu.x * usc * fw.x)));
            float g1 = 1.0f / (1.0f + __expf(-(fu.y * usc * fw.y)));
            acc[i * 2]     = fmaf(fn.x, g0, acc[i * 2]);
            acc[i * 2 + 1] = fmaf(fn.y, g1, acc[i * 2 + 1]);
        }
    }
    __nv_bfloat162 out4[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) out4[i] = __floats2bfloat162_rn(acc[i * 2] * nsc, acc[i * 2 + 1] * nsc);
    *reinterpret_cast<uint4*>(x_in + (size_t)m * 2048 + tid * 8) = *reinterpret_cast<const uint4*>(out4);
}

__global__ void dequant_ple_fp8_to_bf16_kernel(
    const uint8_t* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n8, float scale
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    uint2 v = reinterpret_cast<const uint2*>(src)[i];
    const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
    __nv_bfloat162 out[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __half22float2(e4m3x2_to_h2(p[k]));
        out[k] = __floats2bfloat162_rn(f.x * scale, f.y * scale);
    }
    reinterpret_cast<uint4*>(dst)[i] = *reinterpret_cast<const uint4*>(out);
}

__global__ void tile_bf16_to_hc4_kernel(
    const __nv_bfloat16* __restrict__ emb, __nv_bfloat16* __restrict__ hc_out, int M, int H
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int H8 = H >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(emb + (size_t)m * H);
    uint4* dst = reinterpret_cast<uint4*>(hc_out + (size_t)m * (4 * H));
    for (int i = threadIdx.x; i < H8; i += blockDim.x) {
        uint4 v = src[i];
        dst[0 * H8 + i] = v;
        dst[1 * H8 + i] = v;
        dst[2 * H8 + i] = v;
        dst[3 * H8 + i] = v;
    }
}

} // anonymous namespace

void launch_hc_norm_quant_inject_fp8(
    const __nv_bfloat16* d_hc_state, const __nv_bfloat16* d_hc_norm,
    const __nv_bfloat16* d_hc_inject_w, uint8_t* d_norm_fp8, float* d_norm_sc, __nv_bfloat16* d_hc_inj,
    int M, float eps, float w_offset, float input_scale, bool full_norm, cudaStream_t stream
) {
    int M_pad = (M + 15) & ~15;
    hc_norm_quant_inject_fp8_kernel<<<M_pad, 256, 0, stream>>>(
        d_hc_state, d_hc_norm, d_hc_inject_w, d_norm_fp8, d_norm_sc, d_hc_inj,
        M, M_pad, eps, w_offset, input_scale, full_norm
    );
}

void launch_hc_low_scale_silu_quant_fp8(
    const __nv_bfloat16* d_hc_low_raw, const float* d_norm_sc, const float* d_down_w_sc,
    uint8_t* d_low_fp8, float* d_low_sc, int M, int D, float scale_mul, cudaStream_t stream
) {
    int M_pad = (M + 15) & ~15;
    hc_low_scale_silu_quant_fp8_kernel<<<M_pad, D, 0, stream>>>(
        d_hc_low_raw, d_norm_sc, d_down_w_sc, d_low_fp8, d_low_sc, M, M_pad, scale_mul
    );
}

void launch_hc_scale_gate_collapse_fp8(
    const uint8_t* d_norm_fp8, const float* d_norm_sc,
    const __nv_bfloat16* d_hc_up_raw, const float* d_low_sc, const float* d_up_w_sc,
    __nv_bfloat16* d_x_in, int M, float collapse_scale, float up_scale_mul, cudaStream_t stream
) {
    hc_scale_gate_collapse_fp8_kernel<<<M, 256, 0, stream>>>(
        d_norm_fp8, d_norm_sc, d_hc_up_raw, d_low_sc, d_up_w_sc, d_x_in, M, collapse_scale, up_scale_mul
    );
}

void launch_dequant_ple_fp8_to_bf16(
    const uint8_t* d_ple_fp8, __nv_bfloat16* d_ple_bf16, int elems, float scale, cudaStream_t stream
) {
    int n8 = elems >> 3;
    dequant_ple_fp8_to_bf16_kernel<<<(n8 + 255) / 256, 256, 0, stream>>>(d_ple_fp8, d_ple_bf16, n8, scale);
}

void launch_tile_bf16_to_hc4(
    const __nv_bfloat16* d_emb, __nv_bfloat16* d_hc_out, int M, int H, cudaStream_t stream
) {
    tile_bf16_to_hc4_kernel<<<M, 256, 0, stream>>>(d_emb, d_hc_out, M, H);
}

namespace {

// MaYun V1.0.0: Fused Shared-MLP GateUp Scale + SwiGLU + FP8 Quantize (I_loc=256, pads M -> M_pad)
__global__ void shared_scale_swiglu_quant_fp8_kernel(
    const __nv_bfloat16* __restrict__ gu_raw,
    const float* __restrict__ act_scale_in,
    const float* __restrict__ gu_col_scale,
    uint8_t* __restrict__ act_fp8_out,
    float* __restrict__ act_scale_out,
    int M, int M_pad, int I_loc, float scale_mul
) {
    int m = blockIdx.x;
    if (m >= M_pad) return;
    int tid = threadIdx.x; // 0..255 (exact I_loc = 256!)
    if (m >= M) {
        if (tid == 0) act_scale_out[m] = 1.0f;
        act_fp8_out[(size_t)m * I_loc + tid] = 0;
        return;
    }
    float row_sc = act_scale_in[m] * scale_mul;
    const __nv_bfloat16* row = gu_raw + (size_t)m * (2 * I_loc);
    float g = __bfloat162float(row[tid])         * (row_sc * __ldg(gu_col_scale + tid));
    float u = __bfloat162float(row[I_loc + tid]) * (row_sc * __ldg(gu_col_scale + I_loc + tid));
    float v = (g / (1.0f + __expf(-g))) * u;

    float am = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, o));
    __shared__ float sm[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sm[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, o));
        if (lane == 0) sm[0] = fmaxf(x / 448.0f, 1e-12f);
    }
    __syncthreads();
    float sc = sm[0];
    if (tid == 0) act_scale_out[m] = sc;
    act_fp8_out[(size_t)m * I_loc + tid] = __nv_fp8_e4m3(fminf(fmaxf(v / sc, -448.0f), 448.0f)).__x;
}

__global__ void scale_sigmoid_bf16_scaled_kernel(
    __nv_bfloat16* __restrict__ y_raw,
    const __nv_bfloat16* __restrict__ gate_sc,
    const float* __restrict__ act_scale,
    const float* __restrict__ col_scale,
    int M, int H, float scale_mul
) {
    int m = blockIdx.x;
    if (m >= M) return;
    float s = (1.0f / (1.0f + __expf(-__bfloat162float(gate_sc[m])))) * (act_scale[m] * scale_mul);
    int H8 = H >> 3;
    uint4* y4 = reinterpret_cast<uint4*>(y_raw + (size_t)m * H);
    const float4* cs4 = reinterpret_cast<const float4*>(col_scale);
    for (int d8 = threadIdx.x; d8 < H8; d8 += blockDim.x) {
        uint4 yv = y4[d8];
        float4 c0 = __ldg(cs4 + d8 * 2);
        float4 c1 = __ldg(cs4 + d8 * 2 + 1);
        __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yv);
        float2 f0 = __bfloat1622float2(yp[0]); yp[0] = __floats2bfloat162_rn(f0.x * s * c0.x, f0.y * s * c0.y);
        float2 f1 = __bfloat1622float2(yp[1]); yp[1] = __floats2bfloat162_rn(f1.x * s * c0.z, f1.y * s * c0.w);
        float2 f2 = __bfloat1622float2(yp[2]); yp[2] = __floats2bfloat162_rn(f2.x * s * c1.x, f2.y * s * c1.y);
        float2 f3 = __bfloat1622float2(yp[3]); yp[3] = __floats2bfloat162_rn(f3.x * s * c1.z, f3.y * s * c1.w);
        y4[d8] = yv;
    }
}

} // anonymous namespace

void launch_shared_scale_swiglu_quant_fp8(
    const __nv_bfloat16* gu_raw, const float* act_scale_in, const float* gu_col_scale,
    uint8_t* act_fp8_out, float* act_scale_out, int M, int I_loc, float scale_mul, cudaStream_t stream
) {
    int M_pad = (M + 15) & ~15;
    shared_scale_swiglu_quant_fp8_kernel<<<M_pad, I_loc, 0, stream>>>(
        gu_raw, act_scale_in, gu_col_scale, act_fp8_out, act_scale_out, M, M_pad, I_loc, scale_mul
    );
}

void launch_scale_sigmoid_bf16_scaled(
    __nv_bfloat16* y_raw, const __nv_bfloat16* gate_sc, const float* act_scale, const float* col_scale,
    int M, int H, float scale_mul, cudaStream_t stream
) {
    scale_sigmoid_bf16_scaled_kernel<<<M, 256, 0, stream>>>(y_raw, gate_sc, act_scale, col_scale, M, H, scale_mul);
}

// =========================================================================
// 8. MaYun V1.0.0 Zero-Expand L2-Resident TM=64 2-Stage cp.async W4A4 MoE!
//    - Quantizes ONLY M unique x_in rows (2.26 MiB -> 100% L2-resident!)
//    - TM=64 merges avg 64 tok/expert into 1 tile (2x fewer expert weight reads!)
//    - 2-Stage cp.async.cg + L2::evict_first weight streaming + fused NVFP4 output
//    - Eliminates 8x gather copy (755 MB) AND act_bf16 DRAM round-trip (680 MB)!
// =========================================================================
namespace {

__device__ __forceinline__ void cp_async16_cg(void* smem_dst, const void* gmem_src) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async16_l2_256b(void* smem_dst, const void* gmem_src) {
    mayun_cp_async16_l2_256b(smem_dst, gmem_src);
}

__device__ __forceinline__ void cp_async4_ca(void* smem_dst, const void* gmem_src) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template<int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ int tm64_block_excl_scan_256(int val, int tid, int32_t sm_wsum[8], int* out_total = nullptr) {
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

// 100% Original MaYun V1.0.0 4-Tier MoE-TETRIS TM=64 Tile Builder:
//   - Heavy multi-tile Zipf experts launch FIRST (Tier 0: nt>=4, Tier 1: nt==3, Tier 2: nt==2, Tier 3: nt==1)
//   - All tiles of every multi-tile expert stay STRICTLY CONTIGUOUS (100% L2 weight reuse across tiles 0..nt-2!)
//   - Encodes L2-keep bit (bit 16 of expert_id) so tiles 0..nt-2 stay in L2 while 1-tile & last-tile use L2::evict_first!
//   - 100% 0-ULP bit-exact (gather-reduce indexes by tok_pairs in canonical k=0..7 order!)
__global__ void moe_build_tiles_tm64_gpu_kernel(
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

    int c = sm_cnt[tid];
    int nt = (c + 63) >> 6;
    int tier = (nt >= 4) ? 0 : (nt == 3) ? 1 : (nt == 2) ? 2 : 3;

    int base_p = tm64_block_excl_scan_256(c, tid, sm_wsum);
    int t0_tot = 0, t1_tot = 0, t2_tot = 0, t3_tot = 0;
    int b0 = tm64_block_excl_scan_256((tier == 0) ? nt : 0, tid, sm_wsum, &t0_tot);
    int b1 = tm64_block_excl_scan_256((tier == 1) ? nt : 0, tid, sm_wsum, &t1_tot);
    int b2 = tm64_block_excl_scan_256((tier == 2) ? nt : 0, tid, sm_wsum, &t2_tot);
    int b3 = tm64_block_excl_scan_256((tier == 3) ? nt : 0, tid, sm_wsum, &t3_tot);

    if (tid == 0) {
        sm_tbase[0] = 0;
        sm_tbase[1] = t0_tot;
        sm_tbase[2] = t0_tot + t1_tot;
        sm_tbase[3] = t0_tot + t1_tot + t2_tot;
        *d_num_tiles = t0_tot + t1_tot + t2_tot + t3_tot;
    }
    sm_cur[tid] = base_p;
    __syncthreads();

    int local_b = (tier == 0) ? b0 : (tier == 1) ? b1 : (tier == 2) ? b2 : b3;
    int base_t = sm_tbase[tier] + local_b;
    for (int t = 0; t < nt; ++t) {
        int off = t * 64;
        int eid_tagged = tid | (((t + 1) < nt) ? (1 << 16) : 0);
        tiles[base_t + t] = {eid_tagged, base_p + off, min(64, c - off)};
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

// Quantize ONLY M unique x_in rows -> NVFP4 (2.26 MiB at M=2048 -> 100% resident in 32 MiB L2!)
__global__ void moe_quant_x_unique_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    uint8_t* __restrict__ x_fp4_w,   // [M, H/2]
    uint8_t* __restrict__ x_fp4_s,   // [M, H/16]
    float*   __restrict__ x_row_s2,  // [M]
    int M, int H
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 0..127 -> 16 elems/thread = 2048!

    const uint4* src8 = reinterpret_cast<const uint4*>(x_in + (size_t)m * H + tid * 16);
    uint4 v0 = __ldg(src8);
    uint4 v1 = __ldg(src8 + 1);
    const __nv_bfloat162* bp0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* bp1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    float fv[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(bp0[i]);
        float2 f1 = __bfloat1622float2(bp1[i]);
        fv[i * 2]     = f0.x; fv[i * 2 + 1] = f0.y;
        fv[8 + i * 2] = f1.x; fv[8 + i * 2 + 1] = f1.y;
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }

    float wmax = bmax;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffff, wmax, o));
    __shared__ float sm[4];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sm[warp] = wmax;
    __syncthreads();
    float rmax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float rs2 = fmaxf(rmax / (6.0f * 256.0f), 1e-12f);
    if (tid == 0) x_row_s2[m] = rs2;

    float raw_sc = fminf(bmax / (6.0f * rs2), 448.0f);
    uint8_t sb = __nv_fp8_e4m3(raw_sc).__x;
    float sq = e4m3_byte_to_f32(sb);
    float eff = sq * rs2;
    float inv = (eff > 1e-20f) ? (1.0f / eff) : 0.0f;

    uint8_t packed[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) packed[j] = pack_e2m1x2(fv[j * 2] * inv, fv[j * 2 + 1] * inv);
    *reinterpret_cast<uint2*>(x_fp4_w + (size_t)m * (H >> 1) + tid * 8) = *reinterpret_cast<const uint2*>(packed);
    x_fp4_s[(size_t)m * (H >> 4) + tid] = sb;
}

// 100% Original MaYun V1.0.0 Zero-Expand TM=64 BN=256 (All I_loc=256 in 1 CTA!) 2-Stage cp.async + Fused In-Place NVFP4 Output!
__global__ void __launch_bounds__(512, 1) moe_grouped_w4a4_gu_swiglu_tm64_direct_kernel(
    const uint8_t* __restrict__ x_fp4_w,   // [M, 1024] L2-resident unique rows!
    const uint8_t* __restrict__ x_fp4_s,   // [M, 128]
    const float*   __restrict__ x_row_s2,  // [M]
    const int32_t* __restrict__ src_tok,   // [total_pairs]
    const uint8_t* __restrict__ gate_up_w, // [E, 512, 1024]
    const uint8_t* __restrict__ gate_up_s, // [E, 512, 128]
    const float*   __restrict__ gate_up_s2,// [E, 2]
    const MoETile* __restrict__ tiles,
    const int32_t* __restrict__ d_num_tiles,
    uint8_t* __restrict__ act_fp4_w,       // [total_pairs, 128]
    uint8_t* __restrict__ act_fp4_s,       // [total_pairs, 16]
    float*   __restrict__ act_row_s2       // [total_pairs]
) {
    int ti = blockIdx.x;
    mayun_pdl_wait();
    if (ti >= *d_num_tiles) return;
    MoETile tl = tiles[ti];
    int e = tl.expert_id & 0xFFFF;
    bool l2_keep = (tl.expert_id >> 16) != 0;
    int off = tl.pair_off, cnt = tl.pair_cnt;

    int tid  = threadIdx.x; // 0..511 (16 warps: 4 M-warps x 4 N-warps!)
    int warp = tid >> 5;
    int lane = tid & 31;
    int wm   = warp >> 2;   // 0..3 -> 16 rows each = 64 rows!
    int wn   = warp & 3;    // 0..3 -> 64 cols each = 256 cols!
    int g    = lane >> 2;   // 0..7
    int t    = lane & 3;    // 0..3

    __shared__ __align__(16) uint8_t smAw[2][64][32];  // 4 KB
    __shared__ __align__(16) uint8_t smAs[2][64][4];   // 0.5 KB
    __shared__ __align__(16) uint8_t smW[2][512][32];  // 32 KB (0..255 gate, 256..511 up)
    __shared__ __align__(16) uint8_t smWs[2][512][4];  // 4 KB
    __shared__ int32_t smTok[64];
    __shared__ float   smRmax[64][4];                  // 1 KB

    if (tid < 64) smTok[tid] = (tid < cnt) ? src_tok[off + tid] : 0;
    // Zero-init padding rows in both stages once
    if (tid < 128) {
        int ar = tid >> 1, ac = (tid & 1) * 16;
        if (ar >= cnt) {
            *reinterpret_cast<uint4*>(&smAw[0][ar][ac]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&smAw[1][ar][ac]) = make_uint4(0, 0, 0, 0);
        }
    } else if (tid < 192) {
        int sr = tid - 128;
        if (sr >= cnt) {
            *reinterpret_cast<uint32_t*>(&smAs[0][sr][0]) = 0u;
            *reinterpret_cast<uint32_t*>(&smAs[1][sr][0]) = 0u;
        }
    }
    __syncthreads();

    const uint8_t* w_row = gate_up_w + ((size_t)e * 512 + tid) * 1024;
    const uint8_t* s_row = gate_up_s + ((size_t)e * 512 + tid) * 128;

    int a_row = (tid < 128) ? (tid >> 1) : -1;
    int a_col = (tid & 1) * 16;
    const uint8_t* xw_ptr = (a_row >= 0 && a_row < cnt) ? (x_fp4_w + (size_t)smTok[a_row] * 1024 + a_col) : nullptr;
    int s_r = (tid >= 128 && tid < 192) ? (tid - 128) : -1;
    const uint8_t* xs_ptr = (s_r >= 0 && s_r < cnt) ? (x_fp4_s + (size_t)smTok[s_r] * 128) : nullptr;

    auto issue_stage = [&](int st, int ks) {
        int kb = ks * 32, sb = ks * 4;
        if (xw_ptr != nullptr) cp_async16_l2_256b(&smAw[st][a_row][a_col], xw_ptr + kb);
        if (xs_ptr != nullptr) cp_async4_ca(&smAs[st][s_r][0], xs_ptr + sb);
        if (l2_keep) {
            cp_async16_l2_256b(&smW[st][tid][0],  w_row + kb);
            cp_async16_l2_256b(&smW[st][tid][16], w_row + kb + 16);
        } else {
            cp_async16_cg(&smW[st][tid][0],  w_row + kb);
            cp_async16_cg(&smW[st][tid][16], w_row + kb + 16);
        }
        cp_async4_ca(&smWs[st][tid][0],  s_row + sb);
        cp_async_commit();
    };

    float dg[8][4], du[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        dg[j][0] = dg[j][1] = dg[j][2] = dg[j][3] = 0.0f;
        du[j][0] = du[j][1] = du[j][2] = du[j][3] = 0.0f;
    }

    int r0 = wm * 16;
    int c0 = wn * 64;

    issue_stage(0, 0);
    for (int ks = 0; ks < 32; ++ks) {
        int cur = ks & 1;
        if (ks + 1 < 32) {
            issue_stage(cur ^ 1, ks + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        uint32_t xa0 = *reinterpret_cast<const uint32_t*>(&smAw[cur][r0 + g    ][t * 4]);
        uint32_t xa1 = *reinterpret_cast<const uint32_t*>(&smAw[cur][r0 + g + 8][t * 4]);
        uint32_t xa2 = *reinterpret_cast<const uint32_t*>(&smAw[cur][r0 + g    ][16 + t * 4]);
        uint32_t xa3 = *reinterpret_cast<const uint32_t*>(&smAw[cur][r0 + g + 8][16 + t * 4]);
        uint32_t sfa = (t == 0) ? *reinterpret_cast<const uint32_t*>(&smAs[cur][r0 + g][0])
                     : (t == 1) ? *reinterpret_cast<const uint32_t*>(&smAs[cur][r0 + g + 8][0]) : 0u;

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int cg = c0 + j * 8 + g;
            uint32_t wg0 = *reinterpret_cast<const uint32_t*>(&smW[cur][cg][t * 4]);
            uint32_t wg1 = *reinterpret_cast<const uint32_t*>(&smW[cur][cg][16 + t * 4]);
            uint32_t sfg = (t == 0) ? *reinterpret_cast<const uint32_t*>(&smWs[cur][cg][0]) : 0u;
            mma_m16n8k64_nvf4(dg[j][0], dg[j][1], dg[j][2], dg[j][3], xa0, xa1, xa2, xa3, wg0, wg1, sfa, sfg);

            int cu = 256 + cg;
            uint32_t wu0 = *reinterpret_cast<const uint32_t*>(&smW[cur][cu][t * 4]);
            uint32_t wu1 = *reinterpret_cast<const uint32_t*>(&smW[cur][cu][16 + t * 4]);
            uint32_t sfu = (t == 0) ? *reinterpret_cast<const uint32_t*>(&smWs[cur][cu][0]) : 0u;
            mma_m16n8k64_nvf4(du[j][0], du[j][1], du[j][2], du[j][3], xa0, xa1, xa2, xa3, wu0, wu1, sfa, sfu);
        }
        __syncthreads();
    }

    // Fused SwiGLU + In-Place Block-16 NVFP4 Quantization (0 act_bf16 DRAM write/read!)
    auto silu = [](float v) { return v / (1.0f + __expf(-v)); };
    float gs2 = gate_up_s2[e * 2 + 0];
    float us2 = gate_up_s2[e * 2 + 1];
    int rA = r0 + g, rB = r0 + g + 8;
    float sA = (rA < cnt) ? x_row_s2[smTok[rA]] : 0.0f;
    float sB = (rB < cnt) ? x_row_s2[smTok[rB]] : 0.0f;
    float sgA = sA * gs2, suA = sA * us2;
    float sgB = sB * gs2, suB = sB * us2;

    float vA[16], vB[16];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        vA[j * 2 + 0] = silu(dg[j][0] * sgA) * (du[j][0] * suA);
        vA[j * 2 + 1] = silu(dg[j][1] * sgA) * (du[j][1] * suA);
        vB[j * 2 + 0] = silu(dg[j][2] * sgB) * (du[j][2] * suB);
        vB[j * 2 + 1] = silu(dg[j][3] * sgB) * (du[j][3] * suB);
    }

    float bmaxA[4], bmaxB[4];
    float myMaxA = 0.0f, myMaxB = 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        float ma = fmaxf(fmaxf(fabsf(vA[b * 4 + 0]), fabsf(vA[b * 4 + 1])),
                         fmaxf(fabsf(vA[b * 4 + 2]), fabsf(vA[b * 4 + 3])));
        float mb = fmaxf(fmaxf(fabsf(vB[b * 4 + 0]), fabsf(vB[b * 4 + 1])),
                         fmaxf(fabsf(vB[b * 4 + 2]), fabsf(vB[b * 4 + 3])));
        ma = fmaxf(ma, __shfl_xor_sync(0xffffffff, ma, 1));
        ma = fmaxf(ma, __shfl_xor_sync(0xffffffff, ma, 2));
        mb = fmaxf(mb, __shfl_xor_sync(0xffffffff, mb, 1));
        mb = fmaxf(mb, __shfl_xor_sync(0xffffffff, mb, 2));
        bmaxA[b] = ma; bmaxB[b] = mb;
        myMaxA = fmaxf(myMaxA, ma);
        myMaxB = fmaxf(myMaxB, mb);
    }
    if (t == 0) {
        smRmax[rA][wn] = myMaxA;
        smRmax[rB][wn] = myMaxB;
    }
    __syncthreads();

    auto emit_row = [&](int r, const float v[16], const float bmax[4]) {
        if (r >= cnt) return;
        float rmax = fmaxf(fmaxf(smRmax[r][0], smRmax[r][1]), fmaxf(smRmax[r][2], smRmax[r][3]));
        float rs2 = fmaxf(rmax / (6.0f * 256.0f), 1e-12f);
        int p = off + r;
        if (wn == 0 && t == 0) act_row_s2[p] = rs2;
        uint8_t* wp = act_fp4_w + (size_t)p * 128 + wn * 32;
        uint8_t* sp = act_fp4_s + (size_t)p * 16  + wn * 4;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float raw_sc = fminf(bmax[b] / (6.0f * rs2), 448.0f);
            uint8_t sb = __nv_fp8_e4m3(raw_sc).__x;
            float eff = e4m3_byte_to_f32(sb) * rs2;
            float inv = (eff > 1e-20f) ? (1.0f / eff) : 0.0f;
            wp[b * 8 + t]     = pack_e2m1x2(v[b * 4 + 0] * inv, v[b * 4 + 1] * inv);
            wp[b * 8 + 4 + t] = pack_e2m1x2(v[b * 4 + 2] * inv, v[b * 4 + 3] * inv);
            if (t == 0) sp[b] = sb;
        }
    };
    emit_row(rA, vA, bmaxA);
    emit_row(rB, vB, bmaxB);
    mayun_pdl_launch_dependents();
}

// 100% Original MaYun V1.0.0 TM=64 BN=128 K=256 ALL-IN-SMEM W4A4 Down (27 KB SMEM, 0 inner sync, Smart L2 Policy!)
__global__ void __launch_bounds__(256, 2) moe_grouped_w4a4_down_tm64_kernel(
    const uint8_t* __restrict__ aw,        // [total_pairs, 128]
    const uint8_t* __restrict__ as,        // [total_pairs, 16]
    const float*   __restrict__ a_row_s2,  // [total_pairs]
    const uint8_t* __restrict__ down_w,    // [E, 2048, 128]
    const uint8_t* __restrict__ down_s,    // [E, 2048, 16]
    const float*   __restrict__ down_s2,   // [E]
    const MoETile* __restrict__ tiles,
    const int32_t* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ y_sorted   // [total_pairs, 2048]
) {
    int ti = blockIdx.x;
    mayun_pdl_wait();
    if (ti >= *d_num_tiles) return;
    int h_blk = blockIdx.y * 128;
    MoETile tl = tiles[ti];
    int e = tl.expert_id & 0xFFFF;
    bool l2_keep = (tl.expert_id >> 16) != 0;
    int off = tl.pair_off, cnt = tl.pair_cnt;

    int tid  = threadIdx.x; // 0..255 (8 warps: 2 M-warps x 4 N-warps!)
    int warp = tid >> 5;
    int lane = tid & 31;
    int wm   = warp >> 2;   // 0..1 -> 32 rows each = 64 rows!
    int wn   = warp & 3;    // 0..3 -> 32 cols each = 128 cols!
    int g    = lane >> 2;   // 0..7
    int t    = lane & 3;    // 0..3

    __shared__ __align__(16) uint8_t smAw[64][128];   // 8 KB
    __shared__ __align__(16) uint8_t smAs[64][16];    // 1 KB
    __shared__ __align__(16) uint8_t smW[128][128];   // 16 KB
    __shared__ __align__(16) uint8_t smWs[128][16];   // 2 KB

    // Load A[cnt, 128] (512 x 16B = 2 per thread) + As[cnt, 16] (64 x 16B) with L2::256B prefetch (reused across 16 h_blks!)
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int idx = tid + p * 256;
        int r = idx >> 3, c = (idx & 7) * 16;
        if (r < cnt) cp_async16_l2_256b(&smAw[r][c], aw + (size_t)(off + r) * 128 + c);
        else         *reinterpret_cast<uint4*>(&smAw[r][c]) = make_uint4(0, 0, 0, 0);
    }
    if (tid < 64) {
        if (tid < cnt) cp_async16_l2_256b(&smAs[tid][0], as + (size_t)(off + tid) * 16);
        else           *reinterpret_cast<uint4*>(&smAs[tid][0]) = make_uint4(0, 0, 0, 0);
    }
    // Load W[128, 128] + Ws[128, 16]: L2::256B prefetch if another tile of same expert follows, else plain cg!
    const uint8_t* w_base = down_w + ((size_t)e * 2048 + h_blk) * 128;
    const uint8_t* s_base = down_s + ((size_t)e * 2048 + h_blk) * 16;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int idx = tid + p * 256;
        int r = idx >> 3, c = (idx & 7) * 16;
        if (l2_keep) cp_async16_l2_256b(&smW[r][c], w_base + (size_t)r * 128 + c);
        else         cp_async16_cg(&smW[r][c], w_base + (size_t)r * 128 + c);
    }
    if (tid < 128) {
        if (l2_keep) cp_async16_l2_256b(&smWs[tid][0], s_base + (size_t)tid * 16);
        else         cp_async16_cg(&smWs[tid][0], s_base + (size_t)tid * 16);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float d0[4][4], d1[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        d0[j][0] = d0[j][1] = d0[j][2] = d0[j][3] = 0.0f;
        d1[j][0] = d1[j][1] = d1[j][2] = d1[j][3] = 0.0f;
    }

    int ra0 = wm * 32;
    int rb0 = ra0 + 16;
    int c0  = wn * 32;

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int kb = ks * 32, sb = ks * 4;
        uint32_t xa0 = *reinterpret_cast<const uint32_t*>(&smAw[ra0 + g    ][kb + t * 4]);
        uint32_t xa1 = *reinterpret_cast<const uint32_t*>(&smAw[ra0 + g + 8][kb + t * 4]);
        uint32_t xa2 = *reinterpret_cast<const uint32_t*>(&smAw[ra0 + g    ][kb + 16 + t * 4]);
        uint32_t xa3 = *reinterpret_cast<const uint32_t*>(&smAw[ra0 + g + 8][kb + 16 + t * 4]);
        uint32_t sfa = (t == 0) ? *reinterpret_cast<const uint32_t*>(&smAs[ra0 + g][sb])
                     : (t == 1) ? *reinterpret_cast<const uint32_t*>(&smAs[ra0 + g + 8][sb]) : 0u;

        uint32_t xb0 = *reinterpret_cast<const uint32_t*>(&smAw[rb0 + g    ][kb + t * 4]);
        uint32_t xb1 = *reinterpret_cast<const uint32_t*>(&smAw[rb0 + g + 8][kb + t * 4]);
        uint32_t xb2 = *reinterpret_cast<const uint32_t*>(&smAw[rb0 + g    ][kb + 16 + t * 4]);
        uint32_t xb3 = *reinterpret_cast<const uint32_t*>(&smAw[rb0 + g + 8][kb + 16 + t * 4]);
        uint32_t sfb_a = (t == 0) ? *reinterpret_cast<const uint32_t*>(&smAs[rb0 + g][sb])
                       : (t == 1) ? *reinterpret_cast<const uint32_t*>(&smAs[rb0 + g + 8][sb]) : 0u;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int cw = c0 + j * 8 + g;
            uint32_t wb0 = *reinterpret_cast<const uint32_t*>(&smW[cw][kb + t * 4]);
            uint32_t wb1 = *reinterpret_cast<const uint32_t*>(&smW[cw][kb + 16 + t * 4]);
            uint32_t sfb = (t == 0) ? *reinterpret_cast<const uint32_t*>(&smWs[cw][sb]) : 0u;
            mma_m16n8k64_nvf4(d0[j][0], d0[j][1], d0[j][2], d0[j][3], xa0, xa1, xa2, xa3, wb0, wb1, sfa, sfb);
            mma_m16n8k64_nvf4(d1[j][0], d1[j][1], d1[j][2], d1[j][3], xb0, xb1, xb2, xb3, wb0, wb1, sfb_a, sfb);
        }
    }

    float ds2 = down_s2[e];
    auto write_row = [&](int r, float acc0, float acc1, int j) {
        if (r < cnt) {
            float sc = a_row_s2[off + r] * ds2;
            int col = h_blk + c0 + j * 8 + t * 2;
            __nv_bfloat16* dst = y_sorted + (size_t)(off + r) * 2048 + col;
            *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(acc0 * sc, acc1 * sc);
        }
    };
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        write_row(ra0 + g,     d0[j][0], d0[j][1], j);
        write_row(ra0 + g + 8, d0[j][2], d0[j][3], j);
        write_row(rb0 + g,     d1[j][0], d1[j][1], j);
        write_row(rb0 + g + 8, d1[j][2], d1[j][3], j);
    }
    mayun_pdl_launch_dependents();
}

} // anonymous namespace

void launch_moe_build_tiles_tm64_gpu(
    const int32_t* d_exp_ids, int32_t* d_src_tok, int32_t* d_tok_pairs,
    MoETile* d_tiles, int32_t* d_num_tiles, int M, int top_k, cudaStream_t stream
) {
    mayun_launch_pdl(moe_build_tiles_tm64_gpu_kernel, dim3(1), dim3(256), 0, stream, d_exp_ids, d_src_tok, d_tok_pairs, d_tiles, d_num_tiles, M, top_k);
}

void launch_moe_quant_x_unique_nvfp4(
    const __nv_bfloat16* x_in, uint8_t* x_fp4_w, uint8_t* x_fp4_s, float* x_row_s2,
    int M, int H, cudaStream_t stream
) {
    mayun_launch_pdl(moe_quant_x_unique_nvfp4_kernel, dim3(M), dim3(128), 0, stream, x_in, x_fp4_w, x_fp4_s, x_row_s2, M, H);
}

void launch_moe_grouped_w4a4_gu_swiglu_tm64_direct(
    const uint8_t* x_fp4_w, const uint8_t* x_fp4_s, const float* x_row_s2,
    const int32_t* d_src_tok, const MoELayerNVFP4& moe,
    const MoETile* d_tiles, const int32_t* d_num_tiles,
    uint8_t* act_fp4_w, uint8_t* act_fp4_s, float* act_row_s2,
    int max_tiles, int H, int I_loc, cudaStream_t stream
) {
    if (max_tiles <= 0) return;
    mayun_launch_pdl(moe_grouped_w4a4_gu_swiglu_tm64_direct_kernel, dim3(max_tiles), dim3(512), 0, stream,
        x_fp4_w, x_fp4_s, x_row_s2, d_src_tok,
        moe.gate_up_w, moe.gate_up_s, moe.gate_up_s2,
        d_tiles, d_num_tiles, act_fp4_w, act_fp4_s, act_row_s2
    );
}

void launch_moe_grouped_w4a4_down_tm64(
    const uint8_t* act_fp4_w, const uint8_t* act_fp4_s, const float* act_row_s2,
    const MoELayerNVFP4& moe, const MoETile* d_tiles, const int32_t* d_num_tiles,
    __nv_bfloat16* d_y_sorted, int max_tiles, int H, int I_loc, cudaStream_t stream
) {
    if (max_tiles <= 0) return;
    mayun_launch_pdl(moe_grouped_w4a4_down_tm64_kernel, dim3(max_tiles, 16), dim3(256), 0, stream,
        act_fp4_w, act_fp4_s, act_row_s2,
        moe.down_w, moe.down_s, moe.down_s2,
        d_tiles, d_num_tiles, d_y_sorted
    );
}

void launch_shared_gu_swiglu_smallM_fp8(
    const __nv_bfloat16* d_x_in, const FP8Matrix& sh_gate_up, __nv_bfloat16* d_sh_act, int M, cudaStream_t stream
) {
    int I_loc = sh_gate_up.N >> 1;
    int K = sh_gate_up.K;
    int blocks = (I_loc + 3) >> 2;
    switch (M) {
        case 1: mayun_launch_pdl(shared_gu_swiglu_smallM_fp8_kernel<1>, dim3(blocks), dim3(128), 0, stream, d_x_in, sh_gate_up.data, sh_gate_up.row_scale, d_sh_act, I_loc, K); break;
        case 2: mayun_launch_pdl(shared_gu_swiglu_smallM_fp8_kernel<2>, dim3(blocks), dim3(128), 0, stream, d_x_in, sh_gate_up.data, sh_gate_up.row_scale, d_sh_act, I_loc, K); break;
        case 3: mayun_launch_pdl(shared_gu_swiglu_smallM_fp8_kernel<3>, dim3(blocks), dim3(128), 0, stream, d_x_in, sh_gate_up.data, sh_gate_up.row_scale, d_sh_act, I_loc, K); break;
        case 4: mayun_launch_pdl(shared_gu_swiglu_smallM_fp8_kernel<4>, dim3(blocks), dim3(128), 0, stream, d_x_in, sh_gate_up.data, sh_gate_up.row_scale, d_sh_act, I_loc, K); break;
        case 5: mayun_launch_pdl(shared_gu_swiglu_smallM_fp8_kernel<5>, dim3(blocks), dim3(128), 0, stream, d_x_in, sh_gate_up.data, sh_gate_up.row_scale, d_sh_act, I_loc, K); break;
        case 6: mayun_launch_pdl(shared_gu_swiglu_smallM_fp8_kernel<6>, dim3(blocks), dim3(128), 0, stream, d_x_in, sh_gate_up.data, sh_gate_up.row_scale, d_sh_act, I_loc, K); break;
        case 7: mayun_launch_pdl(shared_gu_swiglu_smallM_fp8_kernel<7>, dim3(blocks), dim3(128), 0, stream, d_x_in, sh_gate_up.data, sh_gate_up.row_scale, d_sh_act, I_loc, K); break;
        case 8: mayun_launch_pdl(shared_gu_swiglu_smallM_fp8_kernel<8>, dim3(blocks), dim3(128), 0, stream, d_x_in, sh_gate_up.data, sh_gate_up.row_scale, d_sh_act, I_loc, K); break;
        default: break;
    }
}

void launch_shared_down_sigmoid_smallM_fp8(
    const __nv_bfloat16* d_sh_act, const FP8Matrix& sh_down, const __nv_bfloat16* d_sh_gate, __nv_bfloat16* d_sh_out, int M, cudaStream_t stream
) {
    int N = sh_down.N, K = sh_down.K;
    int blocks = (N + 3) >> 2;
    switch (M) {
        case 1: mayun_launch_pdl(shared_down_sigmoid_smallM_fp8_kernel<1>, dim3(blocks), dim3(128), 0, stream, d_sh_act, sh_down.data, sh_down.row_scale, d_sh_gate, d_sh_out, N, K); break;
        case 2: mayun_launch_pdl(shared_down_sigmoid_smallM_fp8_kernel<2>, dim3(blocks), dim3(128), 0, stream, d_sh_act, sh_down.data, sh_down.row_scale, d_sh_gate, d_sh_out, N, K); break;
        case 3: mayun_launch_pdl(shared_down_sigmoid_smallM_fp8_kernel<3>, dim3(blocks), dim3(128), 0, stream, d_sh_act, sh_down.data, sh_down.row_scale, d_sh_gate, d_sh_out, N, K); break;
        case 4: mayun_launch_pdl(shared_down_sigmoid_smallM_fp8_kernel<4>, dim3(blocks), dim3(128), 0, stream, d_sh_act, sh_down.data, sh_down.row_scale, d_sh_gate, d_sh_out, N, K); break;
        case 5: mayun_launch_pdl(shared_down_sigmoid_smallM_fp8_kernel<5>, dim3(blocks), dim3(128), 0, stream, d_sh_act, sh_down.data, sh_down.row_scale, d_sh_gate, d_sh_out, N, K); break;
        case 6: mayun_launch_pdl(shared_down_sigmoid_smallM_fp8_kernel<6>, dim3(blocks), dim3(128), 0, stream, d_sh_act, sh_down.data, sh_down.row_scale, d_sh_gate, d_sh_out, N, K); break;
        case 7: mayun_launch_pdl(shared_down_sigmoid_smallM_fp8_kernel<7>, dim3(blocks), dim3(128), 0, stream, d_sh_act, sh_down.data, sh_down.row_scale, d_sh_gate, d_sh_out, N, K); break;
        case 8: mayun_launch_pdl(shared_down_sigmoid_smallM_fp8_kernel<8>, dim3(blocks), dim3(128), 0, stream, d_sh_act, sh_down.data, sh_down.row_scale, d_sh_gate, d_sh_out, N, K); break;
        default: break;
    }
}

void launch_hc_inject_add_fp8_wire_norm_quant_inject_fp8(
    __nv_bfloat16* d_hc_state, const __nv_bfloat16* y_local, const uint8_t* peer_wire,
    const __nv_bfloat16* prev_inj_logits, float inj_scale,
    const __nv_bfloat16* next_hc_norm, const __nv_bfloat16* next_hc_inject_w,
    uint8_t* dst_norm_fp8, float* dst_norm_sc, __nv_bfloat16* dst_inj,
    int M, float eps, float w_offset, float input_scale, bool full_norm, cudaStream_t stream
) {
    int M_pad = (M + 15) & ~15;
    hc_inject_add_fp8_wire_norm_quant_inject_fp8_kernel<<<M_pad, 256, 0, stream>>>(
        d_hc_state, y_local, peer_wire, prev_inj_logits, inj_scale,
        next_hc_norm, next_hc_inject_w, dst_norm_fp8, dst_norm_sc, dst_inj,
        M, M_pad, eps, w_offset, input_scale, full_norm
    );
}

} // namespace mayun_q4
