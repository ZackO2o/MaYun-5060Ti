#include "qwen4_dflash2.h"
#include <cmath>
#include <cfloat>
#include <cstring>
#include <algorithm>

namespace mayun_q4 {

namespace {

__device__ __forceinline__ float df2_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float df2_block_sum(float v) {
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int nw = (blockDim.x + 31) >> 5;
    v = df2_warp_sum(v);
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    float out = (lane < nw) ? sm[lane] : 0.0f;
    if (warp == 0) out = df2_warp_sum(out);
    if (threadIdx.x == 0) sm[0] = out;
    __syncthreads();
    return sm[0];
}

// Standard RMSNorm (w without +1, eps=1e-6)
__global__ void df2_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int M, int D, float eps
) {
    int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* x = X + (size_t)m * D;
    __nv_bfloat16* y = Y + (size_t)m * D;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(x[d]);
        sq = fmaf(v, v, sq);
    }
    float inv = rsqrtf(df2_block_sum(sq) / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        y[d] = __float2bfloat16(__bfloat162float(x[d]) * inv * __bfloat162float(W[d]));
    }
}

__constant__ double c_df2_inv_freq[64];

// DFlash2 Grouped Dynamic 2-Tap Causal Conv (side=0 input, side=1 fused residual add!)
//   base_kernel: [2, 2, 2048], dyn_k: [M, 512] viewed as [M, 2, 2, 128] (group_size=16)
__global__ void df2_grouped_dyn_conv_kernel(
    const __nv_bfloat16* __restrict__ in,          // [M, 2048]
    const __nv_bfloat16* __restrict__ base_kernel, // [2, 2, 2048]
    const __nv_bfloat16* __restrict__ dyn_k,       // [M, 512]
    __nv_bfloat16* __restrict__ out,               // [M, 2048]
    int M, int H, int side
) {
    int m = blockIdx.x;
    int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (m >= M || d >= H) return;
    int grp = d >> 4; // group_size = 16 -> 0..127
    const __nv_bfloat16* dk  = dyn_k + (size_t)m * 512 + side * 256;
    const __nv_bfloat16* bk0 = base_kernel + (side * 2 + 0) * H;
    const __nv_bfloat16* bk1 = base_kernel + (side * 2 + 1) * H;

    float k0 = __bfloat162float(bk0[d]) + __bfloat162float(dk[0 * 128 + grp]);
    float v  = k0 * __bfloat162float(in[(size_t)m * H + d]);
    if ((m & 7) > 0) {
        float k1 = __bfloat162float(bk1[d]) + __bfloat162float(dk[1 * 128 + grp]);
        v = fmaf(k1, __bfloat162float(in[(size_t)(m - 1) * H + d]), v);
    }
    out[(size_t)m * H + d] = __float2bfloat16(v);
}

// Fused side=1 Output Conv + Residual Add In-Place (eliminates 10 kernel launches + 10 intermediate buffers!)
__global__ void df2_grouped_dyn_conv_add_kernel(
    const __nv_bfloat16* __restrict__ in,          // [M, 2048]
    const __nv_bfloat16* __restrict__ base_kernel, // [2, 2, 2048]
    const __nv_bfloat16* __restrict__ dyn_k,       // [M, 512]
    __nv_bfloat16* __restrict__ res_inout,         // [M, 2048] in-place residual
    int M, int H
) {
    int m = blockIdx.x;
    int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (m >= M || d >= H) return;
    int grp = d >> 4;
    const __nv_bfloat16* dk  = dyn_k + (size_t)m * 512 + 256;
    const __nv_bfloat16* bk0 = base_kernel + 2 * H;
    const __nv_bfloat16* bk1 = base_kernel + 3 * H;

    float k0 = __bfloat162float(bk0[d]) + __bfloat162float(dk[0 * 128 + grp]);
    float v  = k0 * __bfloat162float(in[(size_t)m * H + d]);
    if ((m & 7) > 0) {
        float k1 = __bfloat162float(bk1[d]) + __bfloat162float(dk[1 * 128 + grp]);
        v = fmaf(k1, __bfloat162float(in[(size_t)(m - 1) * H + d]), v);
    }
    size_t idx = (size_t)m * H + d;
    res_inout[idx] = __float2bfloat16(__bfloat162float(res_inout[idx]) + v);
}

// Per-head RMSNorm (D=128) + Full NeoX FP64 RoPE (rope_dim=128, theta=10M) for K_ctx scatter into sliding ring!
__global__ void df2_k_ctx_norm_rope_scatter_kernel(
    const __nv_bfloat16* __restrict__ k_raw, // [K, 256] (2 KV heads * 128)
    const __nv_bfloat16* __restrict__ v_raw, // [K, 256]
    const __nv_bfloat16* __restrict__ k_norm,// [128]
    __nv_bfloat16* __restrict__ k_cache,     // [2048, 256]
    __nv_bfloat16* __restrict__ v_cache,     // [2048, 256]
    int K, const int32_t* __restrict__ d_start_pos, int start_pos_imm, float eps
) {
    int m = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (m >= K || d >= 128) return;
    int start_pos = (d_start_pos != nullptr) ? *d_start_pos : start_pos_imm;
    int pos = start_pos + m;
    int slot = pos & 2047;

    const __nv_bfloat16* src = k_raw + (size_t)m * 256 + h * 128;
    float v = __bfloat162float(src[d]);
    float sq = df2_block_sum(v * v);
    float inv = rsqrtf(sq / 128.0f + eps);
    __shared__ float smX[128];
    smX[d] = v * inv * __bfloat162float(k_norm[d]);
    __syncthreads();

    int half_d = 64;
    double dp = (double)pos;
    float out_x;
    if (d < half_d) {
        double sd, cd; sincos(dp * c_df2_inv_freq[d], &sd, &cd);
        out_x = smX[d] * (float)cd - smX[d + half_d] * (float)sd;
    } else {
        int k = d - half_d;
        double sd, cd; sincos(dp * c_df2_inv_freq[k], &sd, &cd);
        out_x = smX[d] * (float)cd + smX[k] * (float)sd;
    }
    k_cache[(size_t)slot * 256 + h * 128 + d] = __float2bfloat16(out_x);
    v_cache[(size_t)slot * 256 + h * 128 + d] = v_raw[(size_t)m * 256 + h * 128 + d];
}

// Per-head RMSNorm + Full NeoX FP64 RoPE for Block-8 Q (16 heads) and K (2 heads) in-place (CUDA-Graph safe via d_ctx_len)!
__global__ void df2_blk_qk_norm_rope_kernel(
    __nv_bfloat16* __restrict__ Q,           // [8, 16, 128]
    __nv_bfloat16* __restrict__ K,           // [8, 2, 128]
    const __nv_bfloat16* __restrict__ q_norm,// [128]
    const __nv_bfloat16* __restrict__ k_norm,// [128]
    const int32_t* __restrict__ d_ctx_len, float eps
) {
    int m = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (m >= 8 || d >= 128) return;
    int start_pos = *d_ctx_len;
    bool is_q = (h < 16);
    __nv_bfloat16* ptr = is_q ? (Q + ((size_t)m * 16 + h) * 128) : (K + ((size_t)m * 2 + (h - 16)) * 128);
    const __nv_bfloat16* nw = is_q ? q_norm : k_norm;

    float v = __bfloat162float(ptr[d]);
    float sq = df2_block_sum(v * v);
    float inv = rsqrtf(sq / 128.0f + eps);
    __shared__ float smX[128];
    smX[d] = v * inv * __bfloat162float(nw[d]);
    __syncthreads();

    int half_d = 64;
    double dp = (double)(start_pos + m);
    float out_x;
    if (d < half_d) {
        double sd, cd; sincos(dp * c_df2_inv_freq[d], &sd, &cd);
        out_x = smX[d] * (float)cd - smX[d + half_d] * (float)sd;
    } else {
        int k = d - half_d;
        double sd, cd; sincos(dp * c_df2_inv_freq[k], &sd, &cd);
        out_x = smX[d] * (float)cd + smX[k] * (float)sd;
    }
    ptr[d] = __float2bfloat16(out_x);
}

// DFlash2 GQA-8 (16 Q / 2 KV, D=128) Sliding-Window (2048) Context + Bidirectional Block-8 Attention (CUDA-Graph safe)!
// Grid: (8 tokens, 4 Q-groups = 32 blocks -> 2x SM occupancy on 36-SM RTX 5060 Ti!), Block: 128 (4 warps = 4 Q heads!)
__global__ void df2_attn_block8_kernel(
    const __nv_bfloat16* __restrict__ Q,        // [8, 16, 128]
    const __nv_bfloat16* __restrict__ K_cache,  // [2048, 2, 128]
    const __nv_bfloat16* __restrict__ V_cache,  // [2048, 2, 128]
    const __nv_bfloat16* __restrict__ K_blk,    // [8, 2, 128]
    const __nv_bfloat16* __restrict__ V_blk,    // [8, 2, 128]
    __nv_bfloat16* __restrict__ O_out,          // [8, 16, 128]
    const int32_t* __restrict__ d_ctx_len
) {
    int m    = blockIdx.x;
    int qgrp = blockIdx.y;       // 0..3 -> 2 groups per KV head
    int kvh  = qgrp >> 1;        // 0..1
    int tid  = threadIdx.x;      // 0..127
    int w    = tid >> 5;         // 0..3
    int lane = tid & 31;
    int qh   = qgrp * 4 + w;     // 0..15
    int ctx_len = *d_ctx_len;

    const float scale = rsqrtf(128.0f);
    float q_r[4], o_r[4];
    const __nv_bfloat16* qp = Q + ((size_t)m * 16 + qh) * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_r[i] = __bfloat162float(qp[i * 32 + lane]) * scale;
        o_r[i] = 0.0f;
    }
    float row_m = -1e30f, row_l = 0.0f;

    int win_start = max(0, ctx_len - 2048);
    int win_len   = ctx_len - win_start;

    constexpr int TK = 16;
    __shared__ __nv_bfloat16 smK[TK][128];
    __shared__ __nv_bfloat16 smV[TK][128];

    // 1. Attend over cached target_hidden KV in sliding window [win_start .. ctx_len - 1]
    // Vectorized 128-bit uint4 staging (16 bytes = 8 BF16/thread -> 8x fewer global load ops!)
    for (int kt = 0; kt < win_len; kt += TK) {
        int tlen = min(TK, win_len - kt);
        int n_u4 = tlen * 16; // 128 BF16 = 16 uint4 per row
        for (int idx = tid; idx < n_u4; idx += 128) {
            int r = idx >> 4;
            int u = idx & 15;
            int slot = (win_start + kt + r) & 2047;
            reinterpret_cast<uint4*>(smK[r])[u] = reinterpret_cast<const uint4*>(K_cache + (size_t)slot * 256 + kvh * 128)[u];
            reinterpret_cast<uint4*>(smV[r])[u] = reinterpret_cast<const uint4*>(V_cache + (size_t)slot * 256 + kvh * 128)[u];
        }
        __syncthreads();
        for (int r = 0; r < tlen; ++r) {
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(q_r[i], __bfloat162float(smK[r][i * 32 + lane]), dot);
            float score = df2_warp_sum(dot);
            float new_m = fmaxf(row_m, score);
            float alpha = (row_m <= -1e29f) ? 0.0f : __expf(row_m - new_m);
            float p     = __expf(score - new_m);
            #pragma unroll
            for (int i = 0; i < 4; ++i) o_r[i] = fmaf(p, __bfloat162float(smV[r][i * 32 + lane]), o_r[i] * alpha);
            row_l = row_l * alpha + p;
            row_m = new_m;
        }
        __syncthreads();
    }

    // 2. Attend bidirectionally (is_causal=False) over all 8 block tokens [0..7]!
    for (int idx = tid; idx < 8 * 16; idx += 128) {
        int r = idx >> 4;
        int u = idx & 15;
        reinterpret_cast<uint4*>(smK[r])[u] = reinterpret_cast<const uint4*>(K_blk + (size_t)r * 256 + kvh * 128)[u];
        reinterpret_cast<uint4*>(smV[r])[u] = reinterpret_cast<const uint4*>(V_blk + (size_t)r * 256 + kvh * 128)[u];
    }
    __syncthreads();
    for (int r = 0; r < 8; ++r) {
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot = fmaf(q_r[i], __bfloat162float(smK[r][i * 32 + lane]), dot);
        float score = df2_warp_sum(dot);
        float new_m = fmaxf(row_m, score);
        float alpha = (row_m <= -1e29f) ? 0.0f : __expf(row_m - new_m);
        float p     = __expf(score - new_m);
        #pragma unroll
        for (int i = 0; i < 4; ++i) o_r[i] = o_r[i] * alpha + p * __bfloat162float(smV[r][i * 32 + lane]);
        row_l = row_l * alpha + p;
        row_m = new_m;
    }

    float inv_l = (row_l > 0.0f) ? (1.0f / row_l) : 0.0f;
    __nv_bfloat16* op = O_out + ((size_t)m * 16 + qh) * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) op[i * 32 + lane] = __float2bfloat16(o_r[i] * inv_l);
}

// MaYun V1.0.0 Batched Block-8 QK Norm + RoPE across S sessions (M = S * 8)!
__global__ void df2_blk_qk_norm_rope_batch_kernel(
    __nv_bfloat16* __restrict__ Q,           // [S*8, 16, 128]
    __nv_bfloat16* __restrict__ K,           // [S*8, 2, 128]
    const __nv_bfloat16* __restrict__ q_norm,// [128]
    const __nv_bfloat16* __restrict__ k_norm,// [128]
    const int32_t* __restrict__ d_ctx_lens,  // [S]
    int S, float eps
) {
    int m = blockIdx.x; // 0..S*8-1
    int h = blockIdx.y; // 0..17
    int d = threadIdx.x;
    if (m >= S * 8 || d >= 128) return;
    int s = m >> 3;
    int loc_m = m & 7;
    int start_pos = d_ctx_lens[s];
    bool is_q = (h < 16);
    __nv_bfloat16* ptr = is_q ? (Q + ((size_t)m * 16 + h) * 128) : (K + ((size_t)m * 2 + (h - 16)) * 128);
    const __nv_bfloat16* nw = is_q ? q_norm : k_norm;

    float v = __bfloat162float(ptr[d]);
    float sq = df2_block_sum(v * v);
    float inv = rsqrtf(sq / 128.0f + eps);
    __shared__ float smX[128];
    smX[d] = v * inv * __bfloat162float(nw[d]);
    __syncthreads();

    int half_d = 64;
    double dp = (double)(start_pos + loc_m);
    float out_x;
    if (d < half_d) {
        double sd, cd; sincos(dp * c_df2_inv_freq[d], &sd, &cd);
        out_x = smX[d] * (float)cd - smX[d + half_d] * (float)sd;
    } else {
        int k = d - half_d;
        double sd, cd; sincos(dp * c_df2_inv_freq[k], &sd, &cd);
        out_x = smX[d] * (float)cd + smX[k] * (float)sd;
    }
    ptr[d] = __float2bfloat16(out_x);
}

// MaYun V1.0.0 Batched Block-8 Sliding-Window Attention across S sessions (M = S * 8)!
__global__ void df2_attn_block8_batch_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [S*8, 16, 128]
    const __nv_bfloat16* __restrict__ K_cache_all,// [MAX_DF2_SLOTS, 2048, 2, 128]
    const __nv_bfloat16* __restrict__ V_cache_all,// [MAX_DF2_SLOTS, 2048, 2, 128]
    const __nv_bfloat16* __restrict__ K_blk,      // [S*8, 2, 128]
    const __nv_bfloat16* __restrict__ V_blk,      // [S*8, 2, 128]
    __nv_bfloat16* __restrict__ O_out,            // [S*8, 16, 128]
    const int32_t* __restrict__ d_sids,           // [S]
    const int32_t* __restrict__ d_ctx_lens,       // [S]
    int S
) {
    int m    = blockIdx.x; // 0..S*8-1
    int qgrp = blockIdx.y; // 0..3
    if (m >= S * 8) return;
    int s    = m >> 3;
    int sid  = d_sids[s];
    int ctx_len = d_ctx_lens[s];
    const __nv_bfloat16* K_cache = K_cache_all + (size_t)sid * 2048 * 256;
    const __nv_bfloat16* V_cache = V_cache_all + (size_t)sid * 2048 * 256;
    const __nv_bfloat16* K_blk_s = K_blk + (size_t)s * 8 * 256;
    const __nv_bfloat16* V_blk_s = V_blk + (size_t)s * 8 * 256;

    int kvh  = qgrp >> 1;
    int tid  = threadIdx.x;
    int w    = tid >> 5;
    int lane = tid & 31;
    int qh   = qgrp * 4 + w;

    const float scale = rsqrtf(128.0f);
    float q_r[4], o_r[4];
    const __nv_bfloat16* qp = Q + ((size_t)m * 16 + qh) * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_r[i] = __bfloat162float(qp[i * 32 + lane]) * scale;
        o_r[i] = 0.0f;
    }
    float row_m = -1e30f, row_l = 0.0f;
    int win_start = max(0, ctx_len - 2048);
    int win_len   = ctx_len - win_start;

    constexpr int TK = 16;
    __shared__ __nv_bfloat16 smK[TK][128];
    __shared__ __nv_bfloat16 smV[TK][128];

    for (int kt = 0; kt < win_len; kt += TK) {
        int tlen = min(TK, win_len - kt);
        int n_u4 = tlen * 16;
        for (int idx = tid; idx < n_u4; idx += 128) {
            int r = idx >> 4;
            int u = idx & 15;
            int slot = (win_start + kt + r) & 2047;
            reinterpret_cast<uint4*>(smK[r])[u] = reinterpret_cast<const uint4*>(K_cache + (size_t)slot * 256 + kvh * 128)[u];
            reinterpret_cast<uint4*>(smV[r])[u] = reinterpret_cast<const uint4*>(V_cache + (size_t)slot * 256 + kvh * 128)[u];
        }
        __syncthreads();
        for (int r = 0; r < tlen; ++r) {
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(q_r[i], __bfloat162float(smK[r][i * 32 + lane]), dot);
            float score = df2_warp_sum(dot);
            float new_m = fmaxf(row_m, score);
            float alpha = (row_m <= -1e29f) ? 0.0f : __expf(row_m - new_m);
            float p     = __expf(score - new_m);
            #pragma unroll
            for (int i = 0; i < 4; ++i) o_r[i] = fmaf(p, __bfloat162float(smV[r][i * 32 + lane]), o_r[i] * alpha);
            row_l = row_l * alpha + p;
            row_m = new_m;
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 8 * 16; idx += 128) {
        int r = idx >> 4;
        int u = idx & 15;
        reinterpret_cast<uint4*>(smK[r])[u] = reinterpret_cast<const uint4*>(K_blk_s + (size_t)r * 256 + kvh * 128)[u];
        reinterpret_cast<uint4*>(smV[r])[u] = reinterpret_cast<const uint4*>(V_blk_s + (size_t)r * 256 + kvh * 128)[u];
    }
    __syncthreads();
    for (int r = 0; r < 8; ++r) {
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot = fmaf(q_r[i], __bfloat162float(smK[r][i * 32 + lane]), dot);
        float score = df2_warp_sum(dot);
        float new_m = fmaxf(row_m, score);
        float alpha = (row_m <= -1e29f) ? 0.0f : __expf(row_m - new_m);
        float p     = __expf(score - new_m);
        #pragma unroll
        for (int i = 0; i < 4; ++i) o_r[i] = o_r[i] * alpha + p * __bfloat162float(smV[r][i * 32 + lane]);
        row_l = row_l * alpha + p;
        row_m = new_m;
    }

    float inv_l = (row_l > 0.0f) ? (1.0f / row_l) : 0.0f;
    __nv_bfloat16* op = O_out + ((size_t)m * 16 + qh) * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) op[i * 32 + lane] = __float2bfloat16(o_r[i] * inv_l);
}

// MaYun V1.0.0 Batched K/V Context Scatter across S sessions (R = S * L rows, skips t >= d_nc[s])!
__global__ void df2_k_ctx_norm_rope_scatter_batched_kernel(
    const __nv_bfloat16* __restrict__ k_raw,      // [S*L, 256]
    const __nv_bfloat16* __restrict__ v_raw,      // [S*L, 256]
    const __nv_bfloat16* __restrict__ k_norm,     // [128]
    __nv_bfloat16* __restrict__ k_cache_all,      // [MAX_DF2_SLOTS, 2048, 256]
    __nv_bfloat16* __restrict__ v_cache_all,      // [MAX_DF2_SLOTS, 2048, 256]
    const int32_t* __restrict__ d_sids,           // [S]
    const int32_t* __restrict__ d_pos0,           // [S]
    const int32_t* __restrict__ d_nc,             // [S]
    int S, int L, float eps
) {
    int m = blockIdx.x; // 0..S*L-1
    int h = blockIdx.y; // 0..1
    int d = threadIdx.x;
    if (m >= S * L || d >= 128) return;
    int s = m / L;
    int t = m - s * L;
    if (t >= d_nc[s]) return;
    int sid  = d_sids[s];
    int pos  = d_pos0[s] + t;
    int slot = pos & 2047;

    const __nv_bfloat16* src = k_raw + (size_t)m * 256 + h * 128;
    float v = __bfloat162float(src[d]);
    float sq = df2_block_sum(v * v);
    float inv = rsqrtf(sq / 128.0f + eps);
    __shared__ float smX[128];
    smX[d] = v * inv * __bfloat162float(k_norm[d]);
    __syncthreads();

    int half_d = 64;
    double dp = (double)pos;
    float out_x;
    if (d < half_d) {
        double sd, cd; sincos(dp * c_df2_inv_freq[d], &sd, &cd);
        out_x = smX[d] * (float)cd - smX[d + half_d] * (float)sd;
    } else {
        int k = d - half_d;
        double sd, cd; sincos(dp * c_df2_inv_freq[k], &sd, &cd);
        out_x = smX[d] * (float)cd + smX[k] * (float)sd;
    }
    size_t kv_off = ((size_t)sid * 2048 + slot) * 256 + h * 128 + d;
    k_cache_all[kv_off] = __float2bfloat16(out_x);
    v_cache_all[kv_off] = v_raw[(size_t)m * 256 + h * 128 + d];
}

__global__ void df2_swiglu_mul_kernel(__nv_bfloat16* g, const __nv_bfloat16* u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = __bfloat162float(g[i]);
    float uv = __bfloat162float(u[i]);
    g[i] = __float2bfloat16((gv / (1.0f + __expf(-gv))) * uv);
}

__global__ void df2_add_inplace_kernel(__nv_bfloat16* a, const __nv_bfloat16* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    a[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

// Exact DFlash2 Bilinear CandidateSelector Viterbi DP over 7 draft positions (top-16 candidates each)!
// S_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>  (1 block, 256 threads = 1 thread per rank dim!)
__global__ void df2_candidate_selector_viterbi_kernel(
    int32_t anchor_token,
    const __nv_bfloat16* __restrict__ H_proj,  // [7, 256]
    const __nv_bfloat16* __restrict__ A_cb,    // [V, 256] predecessor_codebook
    const __nv_bfloat16* __restrict__ B_cb,    // [V, 256] successor_codebook
    const int32_t* __restrict__ cand_ids,      // [7, 16]
    const float*   __restrict__ cand_logits,   // [7, 16]
    int32_t* __restrict__ out_draft_7          // [7]
) {
    int d = threadIdx.x; // 0..255
    __shared__ float dp_prev[16];
    __shared__ float dp_cur[16];
    __shared__ int32_t backptr[7][16];

    // Step t = 0 (draft position 1, predecessor = anchor_token)
    float h0 = __bfloat162float(H_proj[0 * 256 + d]);
    float a0 = __bfloat162float(A_cb[(size_t)anchor_token * 256 + d]) * h0;
    for (int jb = 0; jb < 16; ++jb) {
        int32_t bid = cand_ids[0 * 16 + jb];
        float prod = (bid >= 0) ? (a0 * __bfloat162float(B_cb[(size_t)bid * 256 + d])) : 0.0f;
        float dot = df2_block_sum(prod);
        if (d == 0) {
            dp_prev[jb] = (bid >= 0) ? (cand_logits[0 * 16 + jb] + dot) : -1e30f;
            backptr[0][jb] = 0;
        }
    }
    __syncthreads();

    // Steps t = 1..6 (draft positions 2..7)
    for (int t = 1; t < 7; ++t) {
        float ht = __bfloat162float(H_proj[t * 256 + d]);
        // Load all 16 B_cb vectors into registers? 16 floats/thread = tiny!
        float b_r[16];
        #pragma unroll
        for (int jb = 0; jb < 16; ++jb) {
            int32_t bid = cand_ids[t * 16 + jb];
            b_r[jb] = (bid >= 0) ? __bfloat162float(B_cb[(size_t)bid * 256 + d]) : 0.0f;
        }
        if (d < 16) { dp_cur[d] = -1e30f; backptr[t][d] = 0; }
        __syncthreads();

        for (int ia = 0; ia < 16; ++ia) {
            int32_t aid = cand_ids[(t - 1) * 16 + ia];
            if (aid < 0) continue;
            float ah = __bfloat162float(A_cb[(size_t)aid * 256 + d]) * ht;
            for (int jb = 0; jb < 16; ++jb) {
                int32_t bid = cand_ids[t * 16 + jb];
                if (bid < 0) continue;
                float dot = df2_block_sum(ah * b_r[jb]);
                if (d == 0) {
                    float sc = dp_prev[ia] + cand_logits[t * 16 + jb] + dot;
                    if (sc > dp_cur[jb]) {
                        dp_cur[jb] = sc;
                        backptr[t][jb] = ia;
                    }
                }
            }
        }
        __syncthreads();
        if (d < 16) dp_prev[d] = dp_cur[d];
        __syncthreads();
    }

    if (d == 0) {
        int best = 0;
        for (int jb = 1; jb < 16; ++jb) if (dp_prev[jb] > dp_prev[best]) best = jb;
        int idx = best;
        for (int t = 6; t >= 0; --t) {
            out_draft_7[t] = cand_ids[t * 16 + idx];
            idx = backptr[t][idx];
        }
    }
}

} // anonymous namespace

DFlash2Drafter::~DFlash2Drafter() {
    if (!loaded_) return;
    cudaSetDevice(gpu_);
    clear_graph();
    auto dfree = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto dfree_fp8 = [&](FP8Matrix& m) { dfree(m.data); dfree(m.row_scale); };
    dfree_fp8(fc_); dfree(hidden_norm_); dfree(final_norm_);
    dfree(sel_h_proj_.data); dfree(sel_pred_cb_); dfree(sel_succ_cb_);
    for (int l = 0; l < NUM_LAYERS; ++l) {
        auto& dl = layers_[l];
        dfree(dl.input_ln); dfree(dl.post_ln);
        dfree_fp8(dl.q_proj); dfree_fp8(dl.k_proj); dfree_fp8(dl.v_proj); dfree_fp8(dl.o_proj);
        dfree(dl.q_norm); dfree(dl.k_norm);
        dfree_fp8(dl.gate_proj); dfree_fp8(dl.up_proj); dfree_fp8(dl.down_proj);
        dfree(dl.attn_conv_base); dfree_fp8(dl.attn_conv_proj);
        dfree(dl.mlp_conv_base);  dfree_fp8(dl.mlp_conv_proj);
        dfree(k_cache_[l]); dfree(v_cache_[l]);
    }
    dfree(d_tgt_proj_); dfree(d_tgt_norm_); dfree(d_tgt_k_); dfree(d_tgt_v_);
    dfree(d_h_); dfree(d_h_norm_); dfree(d_h_in_); dfree(d_h_sub_); dfree(d_h_out_);
    dfree(d_conv_k_); dfree(d_q_); dfree(d_k_blk_); dfree(d_v_blk_); dfree(d_attn_o_);
    dfree(d_mlp_g_); dfree(d_mlp_u_); dfree(d_sel_h_);
    dfree(d_cand_ids_); dfree(d_cand_log_); dfree(d_draft_out_); dfree(d_ctx_len_);
    if (h_draft_pin_)   cudaFreeHost(h_draft_pin_);
    if (h_cids_pin_)    cudaFreeHost(h_cids_pin_);
    if (h_clog_pin_)    cudaFreeHost(h_clog_pin_);
    if (h_ctx_len_pin_) cudaFreeHost(h_ctx_len_pin_);
    if (d_append_pos_)  cudaFree(d_append_pos_);
    if (h_append_pos_pin_) cudaFreeHost(h_append_pos_pin_);
    dfree(d_b_sids_); dfree(d_b_ctx_); dfree(d_b_pos0_); dfree(d_b_nc_);
    if (h_b_sids_) cudaFreeHost(h_b_sids_);
    if (h_b_ctx_)  cudaFreeHost(h_b_ctx_);
    if (h_b_pos0_) cudaFreeHost(h_b_pos0_);
    if (h_b_nc_)   cudaFreeHost(h_b_nc_);
}

void DFlash2Drafter::clear_graph() {
    cudaSetDevice(gpu_);
    cudaDeviceSynchronize();
    for (int s = 0; s < MAX_DF2_SLOTS; ++s) {
        if (draft_graph_[s]) {
            cudaGraphExecDestroy(draft_graph_[s]);
            draft_graph_[s] = nullptr;
            draft_graph_src_[s] = nullptr;
        }
        for (int k = 0; k <= 16; ++k) {
            if (append_graph_[s][k]) {
                cudaGraphExecDestroy(append_graph_[s][k]);
                append_graph_[s][k] = nullptr;
                append_graph_src_[s][k] = nullptr;
            }
        }
    }
    for (int s = 0; s <= MAX_DF2_SLOTS; ++s) {
        if (draft_batch_graph_[s]) { cudaGraphExecDestroy(draft_batch_graph_[s]); draft_batch_graph_[s] = nullptr; draft_batch_src_[s] = nullptr; }
        for (int l = 0; l <= 8; ++l) {
            if (append_batch_graph_[s][l]) { cudaGraphExecDestroy(append_batch_graph_[s][l]); append_batch_graph_[s][l] = nullptr; append_batch_src_[s][l] = nullptr; }
        }
    }
}

bool DFlash2Drafter::load(const std::string& dir, int gpu_id, Bf16GemmContext* gemm, cudaStream_t stream) {
    gpu_ = gpu_id;
    gemm_ = gemm;
    Q4_CUDA_CHECK(cudaSetDevice(gpu_));

    mayun::SafetensorsDir st;
    if (!st.open(dir)) {
        fprintf(stderr, "[MaYun V1.0.0 DFlash2] Could not open %s (DFlash2 disabled)\n", dir.c_str());
        return false;
    }

    if (const char* s = getenv("MAYUN_DFLASH_CONV")) conv_mode_ = atoi(s);
    if (const char* s = getenv("MAYUN_DFLASH_SEL"))  sel_mode_  = atoi(s);

    auto load_mat_bf16 = [&](const std::string& name, BF16Matrix& out) {
        const auto& tv = st.get(name);
        out.N = (int)tv.shape[0]; out.K = (int)tv.shape[1];
        Q4_CUDA_CHECK(cudaMalloc(&out.data, tv.nbytes));
        Q4_CUDA_CHECK(cudaMemcpyAsync(out.data, tv.data, tv.nbytes, cudaMemcpyHostToDevice, stream));
    };
    __nv_bfloat16* d_tmp_q = nullptr;
    size_t d_tmp_cap = 0;
    auto load_mat_fp8 = [&](const std::string& name, FP8Matrix& out) {
        const auto& tv = st.get(name);
        out.N = (int)tv.shape[0]; out.K = (int)tv.shape[1];
        if (tv.nbytes > d_tmp_cap) {
            if (d_tmp_q) cudaFree(d_tmp_q);
            d_tmp_cap = tv.nbytes;
            Q4_CUDA_CHECK(cudaMalloc(&d_tmp_q, d_tmp_cap));
        }
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_tmp_q, tv.data, tv.nbytes, cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMalloc(&out.data, (size_t)out.N * out.K));
        Q4_CUDA_CHECK(cudaMalloc(&out.row_scale, (size_t)out.N * sizeof(float)));
        launch_quantize_bf16_to_fp8_matrix(d_tmp_q, out, stream);
    };
    auto load_vec = [&](const std::string& name) -> __nv_bfloat16* {
        const auto& tv = st.get(name);
        __nv_bfloat16* p = nullptr;
        Q4_CUDA_CHECK(cudaMalloc(&p, tv.nbytes));
        Q4_CUDA_CHECK(cudaMemcpyAsync(p, tv.data, tv.nbytes, cudaMemcpyHostToDevice, stream));
        return p;
    };

    load_mat_fp8("fc.weight", fc_);
    hidden_norm_ = load_vec("hidden_norm.weight");
    final_norm_  = load_vec("norm.weight");
    if (sel_mode_ != 0) {
        load_mat_bf16("candidate_selector.hidden_projection.weight", sel_h_proj_);
        sel_pred_cb_ = load_vec("candidate_selector.predecessor_codebook");
        sel_succ_cb_ = load_vec("candidate_selector.successor_codebook");
    }

    for (int l = 0; l < NUM_LAYERS; ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        auto& dl = layers_[l];
        dl.input_ln = load_vec(p + "input_layernorm.weight");
        dl.post_ln  = load_vec(p + "post_attention_layernorm.weight");
        load_mat_fp8(p + "self_attn.q_proj.weight", dl.q_proj);
        load_mat_fp8(p + "self_attn.k_proj.weight", dl.k_proj);
        load_mat_fp8(p + "self_attn.v_proj.weight", dl.v_proj);
        load_mat_fp8(p + "self_attn.o_proj.weight", dl.o_proj);
        dl.q_norm = load_vec(p + "self_attn.q_norm.weight");
        dl.k_norm = load_vec(p + "self_attn.k_norm.weight");
        load_mat_fp8(p + "mlp.gate_proj.weight", dl.gate_proj);
        load_mat_fp8(p + "mlp.up_proj.weight",   dl.up_proj);
        load_mat_fp8(p + "mlp.down_proj.weight", dl.down_proj);
        dl.attn_conv_base = load_vec(p + "attention_conv.base_kernel");
        load_mat_fp8(p + "attention_conv.kernel_projection.weight", dl.attn_conv_proj);
        dl.mlp_conv_base  = load_vec(p + "mlp_conv.base_kernel");
        load_mat_fp8(p + "mlp_conv.kernel_projection.weight", dl.mlp_conv_proj);

        Q4_CUDA_CHECK(cudaMalloc(&k_cache_[l], (size_t)MAX_DF2_SLOTS * SLIDING_WIN * NKVH * HEAD_DIM * 2));
        Q4_CUDA_CHECK(cudaMalloc(&v_cache_[l], (size_t)MAX_DF2_SLOTS * SLIDING_WIN * NKVH * HEAD_DIM * 2));
    }
    if (d_tmp_q) { Q4_CUDA_CHECK(cudaStreamSynchronize(stream)); cudaFree(d_tmp_q); }

    Q4_CUDA_CHECK(cudaMalloc(&d_tgt_proj_,  (size_t)MAX_APPEND_K * HIDDEN * 2));
    Q4_CUDA_CHECK(cudaMalloc(&d_tgt_norm_,  (size_t)MAX_APPEND_K * HIDDEN * 2));
    Q4_CUDA_CHECK(cudaMalloc(&d_tgt_k_,     (size_t)MAX_APPEND_K * 256 * 2));
    Q4_CUDA_CHECK(cudaMalloc(&d_tgt_v_,     (size_t)MAX_APPEND_K * 256 * 2));

    constexpr int MAX_B_ROWS = MAX_DF2_SLOTS * BLOCK_SIZE; // 64 rows -> ~3.8 MiB total for 1-pass batched C=8 drafting!
    Q4_CUDA_CHECK(cudaMalloc(&d_h_,         (size_t)MAX_B_ROWS * HIDDEN * 2));
    Q4_CUDA_CHECK(cudaMalloc(&d_h_norm_,    (size_t)MAX_B_ROWS * HIDDEN * 2));
    Q4_CUDA_CHECK(cudaMalloc(&d_h_in_,      (size_t)MAX_B_ROWS * HIDDEN * 2));
    Q4_CUDA_CHECK(cudaMalloc(&d_h_sub_,     (size_t)MAX_B_ROWS * HIDDEN * 2));
    Q4_CUDA_CHECK(cudaMalloc(&d_h_out_,     (size_t)MAX_B_ROWS * HIDDEN * 2));
    Q4_CUDA_CHECK(cudaMalloc(&d_conv_k_,    (size_t)MAX_B_ROWS * 512 * 2));
    Q4_CUDA_CHECK(cudaMalloc(&d_q_,         (size_t)MAX_B_ROWS * HIDDEN * 2));
    Q4_CUDA_CHECK(cudaMalloc(&d_k_blk_,     (size_t)MAX_B_ROWS * 256 * 2));
    Q4_CUDA_CHECK(cudaMalloc(&d_v_blk_,     (size_t)MAX_B_ROWS * 256 * 2));
    Q4_CUDA_CHECK(cudaMalloc(&d_attn_o_,    (size_t)MAX_B_ROWS * HIDDEN * 2));
    Q4_CUDA_CHECK(cudaMalloc(&d_mlp_g_,     (size_t)MAX_B_ROWS * INTER * 2));
    Q4_CUDA_CHECK(cudaMalloc(&d_mlp_u_,     (size_t)MAX_B_ROWS * INTER * 2));
    Q4_CUDA_CHECK(cudaMalloc(&d_sel_h_,     (size_t)7 * SEL_RANK * 2));
    Q4_CUDA_CHECK(cudaMalloc(&d_cand_ids_,  7 * SEL_TOPK * sizeof(int32_t)));
    Q4_CUDA_CHECK(cudaMalloc(&d_cand_log_,  7 * SEL_TOPK * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&d_draft_out_, 7 * sizeof(int32_t)));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_draft_pin_,   7 * sizeof(int32_t), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_cids_pin_,    7 * SEL_TOPK * sizeof(int32_t), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_clog_pin_,    7 * SEL_TOPK * sizeof(float), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaMalloc(&d_ctx_len_,        sizeof(int32_t)));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_ctx_len_pin_, (size_t)MAX_DF2_SLOTS * sizeof(int32_t), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaMalloc(&d_append_pos_,     sizeof(int32_t)));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_append_pos_pin_, (size_t)MAX_DF2_SLOTS * sizeof(int32_t), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaMalloc(&d_b_sids_, (size_t)MAX_DF2_SLOTS * sizeof(int32_t)));
    Q4_CUDA_CHECK(cudaMalloc(&d_b_ctx_,  (size_t)MAX_DF2_SLOTS * sizeof(int32_t)));
    Q4_CUDA_CHECK(cudaMalloc(&d_b_pos0_, (size_t)MAX_DF2_SLOTS * sizeof(int32_t)));
    Q4_CUDA_CHECK(cudaMalloc(&d_b_nc_,   (size_t)MAX_DF2_SLOTS * sizeof(int32_t)));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_b_sids_, (size_t)(2 * MAX_DF2_SLOTS) * sizeof(int32_t), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_b_ctx_,  (size_t)MAX_DF2_SLOTS * sizeof(int32_t), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_b_pos0_, (size_t)MAX_DF2_SLOTS * sizeof(int32_t), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_b_nc_,   (size_t)MAX_DF2_SLOTS * sizeof(int32_t), cudaHostAllocPortable));

    double h_inv_freq[64];
    for (int d = 0; d < 64; ++d) h_inv_freq[d] = pow(10000000.0, -2.0 * (double)d / 128.0);
    Q4_CUDA_CHECK(cudaMemcpyToSymbol(c_df2_inv_freq, h_inv_freq, sizeof(h_inv_freq)));

    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    loaded_ = true;
    printf("[MaYun V1.0.0 FP8 DFlash2] Loaded 5-layer Block-8 Parallel FP8 Drafter on GPU %d (~250 MiB, SlidingWin=2048, CUDA-Graphed, sel_mode=%d)\n",
           gpu_, sel_mode_);
    fflush(stdout);
    return true;
}

void DFlash2Drafter::reset(int slot_id) {
    if (slot_id >= 0 && slot_id < MAX_DF2_SLOTS) ctx_len_[slot_id] = 0;
}

void DFlash2Drafter::clear_slot_kv(int slot_id, cudaStream_t stream) {
    if (!loaded_ || slot_id < 0 || slot_id >= MAX_DF2_SLOTS) return;
    Q4_CUDA_CHECK(cudaSetDevice(gpu_));
    size_t layer_bytes = (size_t)SLIDING_WIN * NKVH * HEAD_DIM * 2ULL;
    size_t kv_off = (size_t)slot_id * SLIDING_WIN * NKVH * HEAD_DIM;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        Q4_CUDA_CHECK(cudaMemsetAsync(k_cache_[l] + kv_off, 0, layer_bytes, stream));
        Q4_CUDA_CHECK(cudaMemsetAsync(v_cache_[l] + kv_off, 0, layer_bytes, stream));
    }
    ctx_len_[slot_id] = 0;
}

void DFlash2Drafter::save_slot_kv(int slot_id, int prefix_len, uint8_t* h_dst_pin, cudaStream_t stream) const {
    if (!loaded_ || slot_id < 0 || slot_id >= MAX_DF2_SLOTS || prefix_len <= 0 || !h_dst_pin) return;
    Q4_CUDA_CHECK(cudaSetDevice(gpu_));
    int win = std::min(prefix_len, SLIDING_WIN);
    size_t row_bytes = (size_t)NKVH * HEAD_DIM * 2ULL;
    size_t layer_bytes = (size_t)win * row_bytes;
    size_t kv_off = (size_t)slot_id * SLIDING_WIN * NKVH * HEAD_DIM;
    // Copy contiguous [0..win) directly (exact ring positions when prefix_len >= SLIDING_WIN, or [0..prefix_len) when < SLIDING_WIN!)
    size_t off = 0;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_dst_pin + off, k_cache_[l] + kv_off, layer_bytes, cudaMemcpyDeviceToHost, stream));
        off += layer_bytes;
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_dst_pin + off, v_cache_[l] + kv_off, layer_bytes, cudaMemcpyDeviceToHost, stream));
        off += layer_bytes;
    }
}

void DFlash2Drafter::restore_slot_kv(int slot_id, int prefix_len, const uint8_t* h_src_pin, cudaStream_t stream) {
    if (!loaded_ || slot_id < 0 || slot_id >= MAX_DF2_SLOTS || prefix_len <= 0 || !h_src_pin) return;
    Q4_CUDA_CHECK(cudaSetDevice(gpu_));
    int win = std::min(prefix_len, SLIDING_WIN);
    size_t row_bytes = (size_t)NKVH * HEAD_DIM * 2ULL;
    size_t layer_bytes = (size_t)win * row_bytes;
    size_t kv_off = (size_t)slot_id * SLIDING_WIN * NKVH * HEAD_DIM;
    size_t off = 0;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        Q4_CUDA_CHECK(cudaMemcpyAsync(k_cache_[l] + kv_off, h_src_pin + off, layer_bytes, cudaMemcpyHostToDevice, stream));
        off += layer_bytes;
        Q4_CUDA_CHECK(cudaMemcpyAsync(v_cache_[l] + kv_off, h_src_pin + off, layer_bytes, cudaMemcpyHostToDevice, stream));
        off += layer_bytes;
    }
    ctx_len_[slot_id] = prefix_len;
}

void DFlash2Drafter::run_append_chunk(const __nv_bfloat16* d_taps_10240, int chunk, const int32_t* d_start_pos, int slot_id, cudaStream_t stream) {
    size_t kv_off = (size_t)slot_id * SLIDING_WIN * 256;
    gemm_->gemm_fp8(d_taps_10240, fc_, d_tgt_proj_, chunk, stream);
    df2_rmsnorm_kernel<<<chunk, 256, 0, stream>>>(d_tgt_proj_, hidden_norm_, d_tgt_norm_, chunk, HIDDEN, 1e-6f);
    for (int l = 0; l < NUM_LAYERS; ++l) {
        gemm_->gemm_fp8(d_tgt_norm_, layers_[l].k_proj, d_tgt_k_, chunk, stream);
        gemm_->gemm_fp8(d_tgt_norm_, layers_[l].v_proj, d_tgt_v_, chunk, stream);
        df2_k_ctx_norm_rope_scatter_kernel<<<dim3(chunk, NKVH), 128, 0, stream>>>(
            d_tgt_k_, d_tgt_v_, layers_[l].k_norm, k_cache_[l] + kv_off, v_cache_[l] + kv_off,
            chunk, d_start_pos, 0, 1e-6f
        );
    }
}

void DFlash2Drafter::append_target_hidden(const __nv_bfloat16* d_taps_10240, int K, int start_pos, cudaStream_t stream, int slot_id) {
    if (!loaded_ || K <= 0 || slot_id < 0 || slot_id >= MAX_DF2_SLOTS) return;
    Q4_CUDA_CHECK(cudaSetDevice(gpu_));
    if (K <= 16) {
        h_append_pos_pin_[slot_id] = start_pos;
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_append_pos_, &h_append_pos_pin_[slot_id], sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (append_graph_[slot_id][K] && append_graph_src_[slot_id][K] == d_taps_10240) {
            Q4_CUDA_CHECK(cudaGraphLaunch(append_graph_[slot_id][K], stream));
            ctx_len_[slot_id] = start_pos + K;
            return;
        }
        run_append_chunk(d_taps_10240, K, d_append_pos_, slot_id, stream);
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (append_graph_[slot_id][K]) { cudaGraphExecDestroy(append_graph_[slot_id][K]); append_graph_[slot_id][K] = nullptr; }
        cudaGraph_t gr;
        Q4_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        run_append_chunk(d_taps_10240, K, d_append_pos_, slot_id, stream);
        Q4_CUDA_CHECK(cudaStreamEndCapture(stream, &gr));
        Q4_CUDA_CHECK(cudaGraphInstantiate(&append_graph_[slot_id][K], gr, nullptr, nullptr, 0));
        cudaGraphDestroy(gr);
        append_graph_src_[slot_id][K] = d_taps_10240;
        ctx_len_[slot_id] = start_pos + K;
        return;
    }
    size_t kv_off = (size_t)slot_id * SLIDING_WIN * 256;
    int off = 0;
    while (off < K) {
        int chunk = std::min(MAX_APPEND_K, K - off);
        gemm_->gemm_fp8(d_taps_10240 + (size_t)off * 10240, fc_, d_tgt_proj_, chunk, stream);
        df2_rmsnorm_kernel<<<chunk, 256, 0, stream>>>(d_tgt_proj_, hidden_norm_, d_tgt_norm_, chunk, HIDDEN, 1e-6f);
        for (int l = 0; l < NUM_LAYERS; ++l) {
            gemm_->gemm_fp8(d_tgt_norm_, layers_[l].k_proj, d_tgt_k_, chunk, stream);
            gemm_->gemm_fp8(d_tgt_norm_, layers_[l].v_proj, d_tgt_v_, chunk, stream);
            df2_k_ctx_norm_rope_scatter_kernel<<<dim3(chunk, NKVH), 128, 0, stream>>>(
                d_tgt_k_, d_tgt_v_, layers_[l].k_norm, k_cache_[l] + kv_off, v_cache_[l] + kv_off,
                chunk, nullptr, start_pos + off, 1e-6f
            );
        }
        off += chunk;
    }
    ctx_len_[slot_id] = start_pos + K;
}

void DFlash2Drafter::run_draft_layers(const __nv_bfloat16* d_block_emb, int slot_id, cudaStream_t stream) {
    size_t kv_off = (size_t)slot_id * SLIDING_WIN * 256;
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_h_, d_block_emb, (size_t)BLOCK_SIZE * HIDDEN * 2, cudaMemcpyDeviceToDevice, stream));

    for (int l = 0; l < NUM_LAYERS; ++l) {
        const auto& dl = layers_[l];
        df2_rmsnorm_kernel<<<BLOCK_SIZE, 256, 0, stream>>>(d_h_, dl.input_ln, d_h_norm_, BLOCK_SIZE, HIDDEN, 1e-6f);
        const __nv_bfloat16* attn_in = d_h_norm_;
        if (conv_mode_ == 0) {
            gemm_->gemm_fp8(d_h_norm_, dl.attn_conv_proj, d_conv_k_, BLOCK_SIZE, stream);
            df2_grouped_dyn_conv_kernel<<<dim3(BLOCK_SIZE, HIDDEN / 256), 256, 0, stream>>>(
                d_h_norm_, dl.attn_conv_base, d_conv_k_, d_h_in_, BLOCK_SIZE, HIDDEN, 0
            );
            attn_in = d_h_in_;
        }
        gemm_->gemm_fp8(attn_in, dl.q_proj, d_q_,     BLOCK_SIZE, stream);
        gemm_->gemm_fp8(attn_in, dl.k_proj, d_k_blk_, BLOCK_SIZE, stream);
        gemm_->gemm_fp8(attn_in, dl.v_proj, d_v_blk_, BLOCK_SIZE, stream);
        df2_blk_qk_norm_rope_kernel<<<dim3(BLOCK_SIZE, NQH + NKVH), 128, 0, stream>>>(
            d_q_, d_k_blk_, dl.q_norm, dl.k_norm, d_ctx_len_, 1e-6f
        );
        df2_attn_block8_kernel<<<dim3(BLOCK_SIZE, NKVH * 2), 128, 0, stream>>>(
            d_q_, k_cache_[l] + kv_off, v_cache_[l] + kv_off, d_k_blk_, d_v_blk_, d_attn_o_, d_ctx_len_
        );
        gemm_->gemm_fp8(d_attn_o_, dl.o_proj, d_h_sub_, BLOCK_SIZE, stream);
        if (conv_mode_ == 0) {
            df2_grouped_dyn_conv_add_kernel<<<dim3(BLOCK_SIZE, HIDDEN / 256), 256, 0, stream>>>(
                d_h_sub_, dl.attn_conv_base, d_conv_k_, d_h_, BLOCK_SIZE, HIDDEN
            );
        } else {
            df2_add_inplace_kernel<<<(BLOCK_SIZE * HIDDEN) / 256, 256, 0, stream>>>(d_h_, d_h_sub_, BLOCK_SIZE * HIDDEN);
        }

        df2_rmsnorm_kernel<<<BLOCK_SIZE, 256, 0, stream>>>(d_h_, dl.post_ln, d_h_norm_, BLOCK_SIZE, HIDDEN, 1e-6f);
        const __nv_bfloat16* mlp_in = d_h_norm_;
        if (conv_mode_ == 0) {
            gemm_->gemm_fp8(d_h_norm_, dl.mlp_conv_proj, d_conv_k_, BLOCK_SIZE, stream);
            df2_grouped_dyn_conv_kernel<<<dim3(BLOCK_SIZE, HIDDEN / 256), 256, 0, stream>>>(
                d_h_norm_, dl.mlp_conv_base, d_conv_k_, d_h_in_, BLOCK_SIZE, HIDDEN, 0
            );
            mlp_in = d_h_in_;
        }
        gemm_->gemm_fp8(mlp_in, dl.gate_proj, d_mlp_g_, BLOCK_SIZE, stream);
        gemm_->gemm_fp8(mlp_in, dl.up_proj,   d_mlp_u_, BLOCK_SIZE, stream);
        df2_swiglu_mul_kernel<<<(BLOCK_SIZE * INTER) / 256, 256, 0, stream>>>(d_mlp_g_, d_mlp_u_, BLOCK_SIZE * INTER);
        gemm_->gemm_fp8(d_mlp_g_, dl.down_proj, d_h_sub_, BLOCK_SIZE, stream);
        if (conv_mode_ == 0) {
            df2_grouped_dyn_conv_add_kernel<<<dim3(BLOCK_SIZE, HIDDEN / 256), 256, 0, stream>>>(
                d_h_sub_, dl.mlp_conv_base, d_conv_k_, d_h_, BLOCK_SIZE, HIDDEN
            );
        } else {
            df2_add_inplace_kernel<<<(BLOCK_SIZE * HIDDEN) / 256, 256, 0, stream>>>(d_h_, d_h_sub_, BLOCK_SIZE * HIDDEN);
        }
    }

    df2_rmsnorm_kernel<<<BLOCK_SIZE, 256, 0, stream>>>(d_h_, final_norm_, d_h_out_, BLOCK_SIZE, HIDDEN, 1e-6f);
}

void DFlash2Drafter::draft_forward(const __nv_bfloat16* d_block_emb, int ctx_len, cudaStream_t stream, int slot_id) {
    if (!loaded_ || slot_id < 0 || slot_id >= MAX_DF2_SLOTS) return;
    Q4_CUDA_CHECK(cudaSetDevice(gpu_));
    h_ctx_len_pin_[slot_id] = ctx_len;
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_ctx_len_, &h_ctx_len_pin_[slot_id], sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (draft_graph_[slot_id] && draft_graph_src_[slot_id] == d_block_emb) {
        Q4_CUDA_CHECK(cudaGraphLaunch(draft_graph_[slot_id], stream));
        return;
    }
    run_draft_layers(d_block_emb, slot_id, stream);
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (draft_graph_[slot_id]) { cudaGraphExecDestroy(draft_graph_[slot_id]); draft_graph_[slot_id] = nullptr; }
    cudaGraph_t gr;
    Q4_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    run_draft_layers(d_block_emb, slot_id, stream);
    Q4_CUDA_CHECK(cudaStreamEndCapture(stream, &gr));
    Q4_CUDA_CHECK(cudaGraphInstantiate(&draft_graph_[slot_id], gr, nullptr, nullptr, 0));
    cudaGraphDestroy(gr);
    draft_graph_src_[slot_id] = d_block_emb;
}

void DFlash2Drafter::run_draft_layers_batch(const __nv_bfloat16* d_block_embs_S8, int S, cudaStream_t stream) {
    int M = S * BLOCK_SIZE;
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_h_, d_block_embs_S8, (size_t)M * HIDDEN * 2, cudaMemcpyDeviceToDevice, stream));

    for (int l = 0; l < NUM_LAYERS; ++l) {
        const auto& dl = layers_[l];
        df2_rmsnorm_kernel<<<M, 256, 0, stream>>>(d_h_, dl.input_ln, d_h_norm_, M, HIDDEN, 1e-6f);
        const __nv_bfloat16* attn_in = d_h_norm_;
        if (conv_mode_ == 0) {
            gemm_->gemm_fp8(d_h_norm_, dl.attn_conv_proj, d_conv_k_, M, stream);
            df2_grouped_dyn_conv_kernel<<<dim3(M, HIDDEN / 256), 256, 0, stream>>>(
                d_h_norm_, dl.attn_conv_base, d_conv_k_, d_h_in_, M, HIDDEN, 0
            );
            attn_in = d_h_in_;
        }
        gemm_->quantize_act_fp8(attn_in, M, HIDDEN, stream);
        gemm_->gemm_fp8_cached_act(dl.q_proj, d_q_,     M, stream);
        gemm_->gemm_fp8_cached_act(dl.k_proj, d_k_blk_, M, stream);
        gemm_->gemm_fp8_cached_act(dl.v_proj, d_v_blk_, M, stream);
        df2_blk_qk_norm_rope_batch_kernel<<<dim3(M, NQH + NKVH), 128, 0, stream>>>(
            d_q_, d_k_blk_, dl.q_norm, dl.k_norm, d_b_ctx_, S, 1e-6f
        );
        df2_attn_block8_batch_kernel<<<dim3(M, NKVH * 2), 128, 0, stream>>>(
            d_q_, k_cache_[l], v_cache_[l], d_k_blk_, d_v_blk_, d_attn_o_, d_b_sids_, d_b_ctx_, S
        );
        gemm_->gemm_fp8(d_attn_o_, dl.o_proj, d_h_sub_, M, stream);
        if (conv_mode_ == 0) {
            df2_grouped_dyn_conv_add_kernel<<<dim3(M, HIDDEN / 256), 256, 0, stream>>>(
                d_h_sub_, dl.attn_conv_base, d_conv_k_, d_h_, M, HIDDEN
            );
        } else {
            df2_add_inplace_kernel<<<(M * HIDDEN) / 256, 256, 0, stream>>>(d_h_, d_h_sub_, M * HIDDEN);
        }

        df2_rmsnorm_kernel<<<M, 256, 0, stream>>>(d_h_, dl.post_ln, d_h_norm_, M, HIDDEN, 1e-6f);
        const __nv_bfloat16* mlp_in = d_h_norm_;
        if (conv_mode_ == 0) {
            gemm_->gemm_fp8(d_h_norm_, dl.mlp_conv_proj, d_conv_k_, M, stream);
            df2_grouped_dyn_conv_kernel<<<dim3(M, HIDDEN / 256), 256, 0, stream>>>(
                d_h_norm_, dl.mlp_conv_base, d_conv_k_, d_h_in_, M, HIDDEN, 0
            );
            mlp_in = d_h_in_;
        }
        gemm_->quantize_act_fp8(mlp_in, M, HIDDEN, stream);
        gemm_->gemm_fp8_cached_act(dl.gate_proj, d_mlp_g_, M, stream);
        gemm_->gemm_fp8_cached_act(dl.up_proj,   d_mlp_u_, M, stream);
        df2_swiglu_mul_kernel<<<(M * INTER) / 256, 256, 0, stream>>>(d_mlp_g_, d_mlp_u_, M * INTER);
        gemm_->gemm_fp8(d_mlp_g_, dl.down_proj, d_h_sub_, M, stream);
        if (conv_mode_ == 0) {
            df2_grouped_dyn_conv_add_kernel<<<dim3(M, HIDDEN / 256), 256, 0, stream>>>(
                d_h_sub_, dl.mlp_conv_base, d_conv_k_, d_h_, M, HIDDEN
            );
        } else {
            df2_add_inplace_kernel<<<(M * HIDDEN) / 256, 256, 0, stream>>>(d_h_, d_h_sub_, M * HIDDEN);
        }
    }

    df2_rmsnorm_kernel<<<M, 256, 0, stream>>>(d_h_, final_norm_, d_h_out_, M, HIDDEN, 1e-6f);
}

void DFlash2Drafter::draft_forward_batch(
    const __nv_bfloat16* d_block_embs_S8, int S,
    const int32_t* h_sids, const int32_t* h_ctx_lens, cudaStream_t stream
) {
    if (!loaded_ || S <= 0 || S > MAX_DF2_SLOTS) return;
    Q4_CUDA_CHECK(cudaSetDevice(gpu_));
    memcpy(h_b_sids_, h_sids,     (size_t)S * sizeof(int32_t));
    memcpy(h_b_ctx_,  h_ctx_lens, (size_t)S * sizeof(int32_t));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_b_sids_, h_b_sids_, (size_t)S * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_b_ctx_,  h_b_ctx_,  (size_t)S * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (draft_batch_graph_[S] && draft_batch_src_[S] == d_block_embs_S8) {
        Q4_CUDA_CHECK(cudaGraphLaunch(draft_batch_graph_[S], stream));
        return;
    }
    run_draft_layers_batch(d_block_embs_S8, S, stream);
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (draft_batch_graph_[S]) { cudaGraphExecDestroy(draft_batch_graph_[S]); draft_batch_graph_[S] = nullptr; }
    cudaGraph_t gr;
    Q4_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    run_draft_layers_batch(d_block_embs_S8, S, stream);
    Q4_CUDA_CHECK(cudaStreamEndCapture(stream, &gr));
    Q4_CUDA_CHECK(cudaGraphInstantiate(&draft_batch_graph_[S], gr, nullptr, nullptr, 0));
    cudaGraphDestroy(gr);
    draft_batch_src_[S] = d_block_embs_S8;
}

void DFlash2Drafter::run_append_batch(const __nv_bfloat16* d_taps_SL, int S, int L, cudaStream_t stream) {
    int R = S * L;
    gemm_->gemm_fp8(d_taps_SL, fc_, d_tgt_proj_, R, stream);
    df2_rmsnorm_kernel<<<R, 256, 0, stream>>>(d_tgt_proj_, hidden_norm_, d_tgt_norm_, R, HIDDEN, 1e-6f);
    gemm_->quantize_act_fp8(d_tgt_norm_, R, HIDDEN, stream);
    for (int l = 0; l < NUM_LAYERS; ++l) {
        gemm_->gemm_fp8_cached_act(layers_[l].k_proj, d_tgt_k_, R, stream);
        gemm_->gemm_fp8_cached_act(layers_[l].v_proj, d_tgt_v_, R, stream);
        df2_k_ctx_norm_rope_scatter_batched_kernel<<<dim3(R, NKVH), 128, 0, stream>>>(
            d_tgt_k_, d_tgt_v_, layers_[l].k_norm, k_cache_[l], v_cache_[l],
            d_b_sids_, d_b_pos0_, d_b_nc_, S, L, 1e-6f
        );
    }
}

void DFlash2Drafter::append_target_hidden_batch(
    const __nv_bfloat16* d_taps_SL, int S, int L,
    const int32_t* h_sids, const int32_t* h_pos0, const int32_t* h_nc, cudaStream_t stream
) {
    if (!loaded_ || S <= 0 || S > MAX_DF2_SLOTS || L <= 0 || L > 8) return;
    Q4_CUDA_CHECK(cudaSetDevice(gpu_));
    int32_t* h_app_sids = h_b_sids_ + MAX_DF2_SLOTS;
    memcpy(h_app_sids, h_sids, (size_t)S * sizeof(int32_t));
    memcpy(h_b_pos0_,  h_pos0, (size_t)S * sizeof(int32_t));
    memcpy(h_b_nc_,    h_nc,   (size_t)S * sizeof(int32_t));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_b_sids_, h_app_sids, (size_t)S * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_b_pos0_, h_b_pos0_, (size_t)S * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_b_nc_,   h_b_nc_,   (size_t)S * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    for (int s = 0; s < S; ++s) ctx_len_[h_sids[s]] = h_pos0[s] + h_nc[s];
    if (append_batch_graph_[S][L] && append_batch_src_[S][L] == d_taps_SL) {
        Q4_CUDA_CHECK(cudaGraphLaunch(append_batch_graph_[S][L], stream));
        return;
    }
    run_append_batch(d_taps_SL, S, L, stream);
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (append_batch_graph_[S][L]) { cudaGraphExecDestroy(append_batch_graph_[S][L]); append_batch_graph_[S][L] = nullptr; }
    cudaGraph_t gr;
    Q4_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    run_append_batch(d_taps_SL, S, L, stream);
    Q4_CUDA_CHECK(cudaStreamEndCapture(stream, &gr));
    Q4_CUDA_CHECK(cudaGraphInstantiate(&append_batch_graph_[S][L], gr, nullptr, nullptr, 0));
    cudaGraphDestroy(gr);
    append_batch_src_[S][L] = d_taps_SL;
}

void DFlash2Drafter::select_candidates(
    int32_t anchor_token, const TopKCandidate* top16_merged, int32_t* out_draft_7, cudaStream_t stream
) {
    if (!loaded_ || sel_mode_ == 0) {
        for (int t = 0; t < 7; ++t) out_draft_7[t] = top16_merged[t * SEL_TOPK].token_id;
        return;
    }
    Q4_CUDA_CHECK(cudaSetDevice(gpu_));
    // Project post-norm draft hidden states of positions 1..7 ([7, 2048]) -> [7, 256] with 1/sqrt(rank) scale!
    float alpha = (sel_mode_ == 1) ? 0.0625f : 1.0f;
    gemm_->gemm(d_h_out_ + HIDDEN, sel_h_proj_, d_sel_h_, 7, stream, 0.0f, alpha);
    for (int t = 0; t < 7; ++t) {
        float mx = top16_merged[t * SEL_TOPK].logit;
        float sum_e = 0.0f;
        if (sel_mode_ == 2) {
            for (int k = 0; k < SEL_TOPK; ++k) {
                if (top16_merged[t * SEL_TOPK + k].token_id >= 0) sum_e += expf(top16_merged[t * SEL_TOPK + k].logit - mx);
            }
        }
        float log_z = (sel_mode_ == 2 && sum_e > 0.0f) ? (mx + logf(sum_e)) : 0.0f;
        for (int k = 0; k < SEL_TOPK; ++k) {
            h_cids_pin_[t * SEL_TOPK + k] = top16_merged[t * SEL_TOPK + k].token_id;
            float lv = top16_merged[t * SEL_TOPK + k].logit;
            h_clog_pin_[t * SEL_TOPK + k] = (sel_mode_ == 2) ? (lv - log_z) : lv;
        }
    }
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_cand_ids_, h_cids_pin_, 7 * SEL_TOPK * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_cand_log_, h_clog_pin_, 7 * SEL_TOPK * sizeof(float),   cudaMemcpyHostToDevice, stream));
    df2_candidate_selector_viterbi_kernel<<<1, 256, 0, stream>>>(
        anchor_token, d_sel_h_, sel_pred_cb_, sel_succ_cb_, d_cand_ids_, d_cand_log_, d_draft_out_
    );
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_draft_pin_, d_draft_out_, 7 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int t = 0; t < 7; ++t) out_draft_7[t] = h_draft_pin_[t];
}

} // namespace mayun_q4
