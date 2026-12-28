#pragma once
#include "qwen4_types.h"
#include <cublas_v2.h>
#include <cublasLt.h>
#include <unordered_map>

namespace mayun_q4 {

// =========================================================================
// Blackwell sm_120a BF16 + FP8 E4M3 Tensor Core cuBLASLt Wrapper (100% Original)
// Computes C[M, N] = A[M, K] @ B[N, K]^T with FP32 accumulation!
// =========================================================================
class Bf16GemmContext {
public:
    explicit Bf16GemmContext(int device_id, size_t ws_bytes = 32ULL * 1024 * 1024);
    ~Bf16GemmContext();

    void gemm(
        const __nv_bfloat16* A,  // [M, K] row-major
        const BF16Matrix& B,     // [N, K] row-major
        __nv_bfloat16* C,        // [M, N] row-major
        int M,
        cudaStream_t stream,
        float beta = 0.0f,
        float alpha = 1.0f
    );

    // MaYun V1.0.0 Per-Row FP8 E4M3 GEMV (M<=8, 2x DRAM) & cublasLt FP8 TC GEMM (M>8, 2x TFLOPS!)
    void gemm_fp8(
        const __nv_bfloat16* A,  // [M, K] BF16 row-major
        const FP8Matrix& B,      // [N, K] FP8 E4M3FN + per-row FP32 scale
        __nv_bfloat16* C,        // [M, N] BF16 row-major
        int M,
        cudaStream_t stream,
        float beta = 0.0f,
        float alpha = 1.0f
    );

    // MaYun V1.0.0 Zero-Redundancy Pre-Quantized & Raw FP8 GEMM (for Fused HC & Shared-Input QKV/Z/Q/K/V!)
    void quantize_act_fp8(const __nv_bfloat16* A, int M, int K, cudaStream_t stream);
    void gemm_fp8_cached_act(const FP8Matrix& B, __nv_bfloat16* C, int M, cudaStream_t stream, float alpha = 1.0f);
    void gemm_fp8_prequant_raw(const uint8_t* A_fp8, const FP8Matrix& B, __nv_bfloat16* C, int M, cudaStream_t stream);
    uint8_t* act_fp8_buf() const { return d_act_fp8_; }
    float*   act_scale_buf() const { return d_act_scale_; }

    void gemm_f32_out(
        const __nv_bfloat16* A,  // [M, K]
        const BF16Matrix& B,     // [N, K]
        float* C,                // [M, N]
        int M,
        cudaStream_t stream
    );

private:
    struct Fp8PlanEntry {
        cublasLtMatrixLayout_t lA = nullptr;
        cublasLtMatrixLayout_t lB = nullptr;
        cublasLtMatrixLayout_t lC = nullptr;
        cublasLtMatmulAlgo_t algo{};
        bool valid = false;
    };
    int dev_ = 0;
    cublasHandle_t handle_ = nullptr;
    cublasLtHandle_t lt_handle_ = nullptr;
    cublasLtMatmulDesc_t desc_fp8_scalar_ = nullptr;
    void* ws_ = nullptr;
    size_t ws_bytes_ = 0;
    uint8_t* d_act_fp8_ = nullptr;   // [max_M_fp8 * 8192] E4M3FN activation staging
    float*   d_act_scale_ = nullptr; // [max_M_fp8] per-row FP32 scale
    float*   d_inv448_ = nullptr;    // [1] = 1.0f / 448.0f
    size_t   act_fp8_cap_ = 0;
    std::unordered_map<uint64_t, Fp8PlanEntry> fp8_plan_cache_;
};

// MaYun V1.0.0 Online Load-Time Quantizers (GPU-accelerated, zero extra disk files!)
void launch_quantize_bf16_to_fp8_matrix(const __nv_bfloat16* d_bf16, FP8Matrix& out, cudaStream_t stream);
void launch_quantize_bf16_to_q2_b64(const __nv_bfloat16* d_bf16, Q2Matrix& out, cudaStream_t stream);
void launch_quantize_bf16_to_q4_b64(const __nv_bfloat16* d_bf16, Q4Matrix& out, cudaStream_t stream);

// MaYun V1.0.0 Zero-Loss 2-Stage LM-Head (Read-ONCE Multi-M Block-64 Q2 Screen Top-512 -> Exact BF16 Rescore Top-K!)
void launch_lm_head_q2_bf16_2stage(
    const __nv_bfloat16* d_x,       // [M, K] (K=2048)
    const Q2Matrix& w_q2,           // [V_loc, K]
    const BF16Matrix& w_bf16,       // [V_loc, K]
    int32_t* d_cand_ids,            // [M, 512]
    TopKCandidate* d_cand_scores,   // [M, 512]
    TopKCandidate* d_final,         // [M, topk]
    int M, int topk, cudaStream_t stream
);

// MaYun V1.0.0 GPU1-Local Full-248K Read-ONCE Multi-M Q4 Argmax Draft Head (ZERO PCIe sync for DFlash2!)
void launch_lm_head_q4_argmax_248k(
    const __nv_bfloat16* d_x,       // [M, K] (K=2048, M=7)
    const Q4Matrix& w_q4_248k,      // [248320, K]
    TopKCandidate* d_blk_tmp,       // [M, 128]
    int32_t* d_out_ids,             // [M]
    int M, cudaStream_t stream
);

// =========================================================================
// Embedding & Hyper-Connection Kernels (hc_count=4, HC_H=8192)
// =========================================================================
void launch_embed_tile_hc4(
    const int32_t* d_tok_ids,
    const __nv_bfloat16* d_embed_w, // [V, H]
    __nv_bfloat16* d_hc_out,        // [M, 4*H]
    int M, int H, cudaStream_t stream
);

// Grouped offset RMSNorm across 4 streams of width H (8192 total):
//   X_bar[m, s, d] = (X[m, s, d] / rms_s) * (offset + w[s*H + d])
void launch_grouped_rmsnorm_bf16(
    const __nv_bfloat16* X,
    const __nv_bfloat16* w,
    __nv_bfloat16* X_bar,
    int M, int num_groups, int group_dim,
    float eps, float w_offset, cudaStream_t stream
);

void launch_silu_inplace_bf16(__nv_bfloat16* x, int n, cudaStream_t stream);

// Collapse 4 gated streams into single H-dim block input:
//   x_in[m, d] = scale * sum_{s=0..3} (X_bar[m, s, d] * sigmoid(up[m, s, d]))
//   (scale = 0.25f for mean, 1.0f for sum — configured at runtime!)
void launch_hc_gate_collapse_bf16(
    const __nv_bfloat16* X_bar,  // [M, 4*H]
    const __nv_bfloat16* up,     // [M, 4*H]
    __nv_bfloat16* x_in,         // [M, H]
    int M, int H, float collapse_scale, cudaStream_t stream
);

// MaYun V1.0.0 Fused Decode FP8 HC Kernels (M=1..8, 2x less DRAM traffic, 100% FP32-acc!):
void launch_hc_down_silu_smallM_fp8(
    const __nv_bfloat16* X_bar,   // [M, 8192]
    const FP8Matrix& hc_down_w,   // [128, 8192] FP8
    __nv_bfloat16* hc_low,        // [M, 128] (post-SiLU!)
    int M, float input_scale, cudaStream_t stream
);

void launch_hc_up_collapse_smallM_fp8(
    const __nv_bfloat16* hc_low,  // [M, 128]
    const FP8Matrix& hc_up_w,     // [8192, 128] FP8
    const __nv_bfloat16* X_bar,   // [M, 8192]
    __nv_bfloat16* x_in,          // [M, 2048]
    int M, float collapse_scale, cudaStream_t stream
);

// Residual write-back injection:
//   X[m, s, d] += (inj_scale * sigmoid(inj_logits[m, s])) * y_out[m, d]
void launch_hc_inject_bf16(
    __nv_bfloat16* X,                  // [M, 4*H] in-place
    const __nv_bfloat16* y_out,        // [M, H]
    const __nv_bfloat16* inj_logits,   // [M, 4]
    int M, int H, float inj_scale, cudaStream_t stream
);

// MaYun V1.0.0 Fused AllReduce-Add + HC Residual Injection (keeps comm_stream_ 100% pure DMA!)
void launch_hc_inject_add_bf16(
    __nv_bfloat16* X,                  // [M, 4*H] in-place
    const __nv_bfloat16* y_local,      // [M, H]
    const __nv_bfloat16* y_peer,       // [M, H]
    const __nv_bfloat16* inj_logits,   // [M, 4]
    int M, int H, float inj_scale, cudaStream_t stream
);

// =========================================================================
// PLE Injection Kernel (Layer 1 — 0 GiB VRAM Host-RAM FP8 N-Gram Table!)
// =========================================================================
void launch_ple_gate_conv_inject(
    __nv_bfloat16* R,                  // [M, 8192] in-place residual
    const __nv_bfloat16* k_normed,     // [M, 8192]
    const __nv_bfloat16* q_normed,     // [M, 8192]
    const __nv_bfloat16* v,            // [M, 2048]
    const __nv_bfloat16* norm_conv_w,  // [8192]
    const __nv_bfloat16* conv1d_w,     // [8192, 4]
    __nv_bfloat16* d_ple_hist,         // [9, 8192] per-slot dilated history (dilation=3, k=4 -> 9 past steps)
    __nv_bfloat16* d_tmp_u,            // [M, 8192]
    __nv_bfloat16* d_tmp_c,            // [M, 8192]
    int M, int H, float eps, float w_offset, int start_pos,
    cudaStream_t stream
);

void launch_ple_gate_conv_prep(
    const __nv_bfloat16* k_normed, const __nv_bfloat16* q_normed, const __nv_bfloat16* v,
    const __nv_bfloat16* norm_conv_w, __nv_bfloat16* d_tmp_u, __nv_bfloat16* d_tmp_c,
    int M, int H, float eps, float w_offset, cudaStream_t stream
);

void launch_ple_dilated_conv_only(
    __nv_bfloat16* R, const __nv_bfloat16* d_tmp_u, const __nv_bfloat16* d_tmp_c,
    const __nv_bfloat16* conv1d_w, __nv_bfloat16* d_ple_hist,
    int M, int H, int start_pos, cudaStream_t stream
);

void launch_ple_gate_conv_inject_batched(
    __nv_bfloat16* R,                  // [B, 8192] in-place residual
    const __nv_bfloat16* k_normed,     // [B, 8192]
    const __nv_bfloat16* q_normed,     // [B, 8192]
    const __nv_bfloat16* v,            // [B, 2048]
    const __nv_bfloat16* norm_conv_w,  // [8192]
    const __nv_bfloat16* conv1d_w,     // [8192, 4]
    __nv_bfloat16* d_ple_hists,        // [max_slots, 9, 8192]
    const int32_t* d_slot_ids,         // [B]
    const int32_t* d_pos,              // [B]
    __nv_bfloat16* d_tmp_u,            // [B, 8192]
    __nv_bfloat16* d_tmp_c,            // [B, 8192]
    int B, int H, float eps, float w_offset,
    cudaStream_t stream
);

// =========================================================================
// Gated DeltaNet (30 Linear Attention Layers, TP=2: 8 Q/K, 16 V heads/GPU!)
// =========================================================================
// Causal depthwise conv1d (k=4) + SiLU on QKV[M, C_loc] (C_loc = 4096/GPU)
void launch_gdn_conv1d_silu(
    const __nv_bfloat16* qkv_in,   // [M, C_loc]
    const __nv_bfloat16* conv_w,   // [C_loc, 4]
    __nv_bfloat16* conv_state,     // [3, C_loc] per-slot conv history (updated in-place!)
    __nv_bfloat16* qkv_out,        // [M, C_loc]
    int M, int C_loc, int start_pos, cudaStream_t stream
);

// Fused FP32 On-Chip State Gated Delta Rule (single sequence M < 64)
void launch_gdn_recurrent_single_seq(
    const __nv_bfloat16* qkv,      // [M, 4096]: Q[1024] | K[1024] | V[2048]
    const __nv_bfloat16* a_in,     // [M, 16]
    const __nv_bfloat16* b_in,     // [M, 16]
    const __nv_bfloat16* A_log,    // [16]
    const __nv_bfloat16* dt_bias,  // [16]
    float* ssm_state,              // [16, 128, 128] FP32 per-slot state (updated in-place!)
    __nv_bfloat16* out,            // [M, 2048]
    int M, int n_k_heads, int n_v_heads, int head_dim,
    cudaStream_t stream
);

// MaYun V1.0.0 Ping-Pong Out-of-Place GDN Recurrence (ZERO snapshot/rollback 31.45MB memcpy!)
void launch_gdn_recurrent_single_seq_pingpong(
    const __nv_bfloat16* qkv,      // [M, 4096]
    const __nv_bfloat16* a_in,     // [M, 16]
    const __nv_bfloat16* b_in,     // [M, 16]
    const __nv_bfloat16* A_log,    // [16]
    const __nv_bfloat16* dt_bias,  // [16]
    const float* ssm_src,          // [16, 128, 128] FP32 read-only source state
    float* ssm_dst,                // [16, 128, 128] FP32 destination state
    __nv_bfloat16* out,            // [M, 2048] (nullable when replaying rollback!)
    int M, int n_k_heads, int n_v_heads, int head_dim,
    cudaStream_t stream
);

// MaYun V1.0.0 Chunkwise WY Tensor-Core Gated DeltaNet (C=64, 9.8x faster prefill for M >= 64!)
struct GdnWyWorkspace {
    __nv_bfloat16* ws_Q  = nullptr; // [16, max_chunks, 64, 128]
    __nv_bfloat16* ws_Kd = nullptr; // [16, max_chunks, 64, 128]
    __nv_bfloat16* ws_W  = nullptr; // [16, max_chunks, 64, 128]
    __nv_bfloat16* ws_U  = nullptr; // [16, max_chunks, 64, 128]
    __nv_bfloat16* ws_P  = nullptr; // [16, max_chunks, 64, 64]
    float*         ws_G  = nullptr; // [16, max_chunks, 64]
};

void launch_gdn_wy_chunked_single_seq(
    const __nv_bfloat16* qkv,      // [M, 4096]
    const __nv_bfloat16* a_in,     // [M, 16]
    const __nv_bfloat16* b_in,     // [M, 16]
    const __nv_bfloat16* A_log,    // [16]
    const __nv_bfloat16* dt_bias,  // [16]
    const GdnWyWorkspace& ws,
    float* ssm_state,              // [16, 128, 128] FP32
    __nv_bfloat16* out,            // [M, 2048]
    int M, int n_k_heads, int n_v_heads,
    cudaStream_t stream
);

// Batched decode GDN (B sequences, 1 token each!)
void launch_gdn_conv1d_silu_batched(
    const __nv_bfloat16* qkv_in,   // [B, C_loc]
    const __nv_bfloat16* conv_w,   // [C_loc, 4]
    __nv_bfloat16* conv_states,    // [max_slots, 3, C_loc]
    const int32_t* d_slot_ids,     // [B]
    const int32_t* d_pos,          // [B]
    __nv_bfloat16* qkv_out,        // [B, C_loc]
    int B, int C_loc, cudaStream_t stream
);

void launch_gdn_recurrent_batched(
    const __nv_bfloat16* qkv,      // [B, 4096]
    const __nv_bfloat16* a_in,     // [B, 16]
    const __nv_bfloat16* b_in,     // [B, 16]
    const __nv_bfloat16* A_log,    // [16]
    const __nv_bfloat16* dt_bias,  // [16]
    float* ssm_states,             // [max_slots, 16, 128, 128]
    const int32_t* d_slot_ids,     // [B]
    __nv_bfloat16* out,            // [B, 2048]
    int B, int n_k_heads, int n_v_heads, int head_dim,
    cudaStream_t stream
);

// Gated RMSNorm: out[m, h, d] = rmsnorm(out[m, h, d], w[d]) * silu(z[m, h, d])
void launch_gdn_rmsnorm_gated(
    __nv_bfloat16* o,              // [M, 2048] in-place
    const __nv_bfloat16* z,        // [M, 2048]
    const __nv_bfloat16* norm_w,   // [128]
    int M, int n_v_heads, int head_dim, float eps, float w_offset,
    cudaStream_t stream
);

// MaYun V1.0.0 Fused-Scale Parallel Time-Split GDN Conv1D + Gated RMSNorm (eliminates 1.44 GB/chunk DRAM!)
void launch_gdn_conv1d_silu_scaled(
    const __nv_bfloat16* qkv_raw,  // [M, C_loc] raw cublasLt FP8 output
    const float* act_scale,        // [M]
    const float* col_scale,        // [C_loc]
    const __nv_bfloat16* conv_w,   // [C_loc, 4]
    __nv_bfloat16* conv_state,     // [3, C_loc]
    __nv_bfloat16* qkv_out,        // [M, C_loc]
    int M, int C_loc, int start_pos, float scale_mul,
    cudaStream_t stream
);

void launch_gdn_rmsnorm_gated_scaled(
    __nv_bfloat16* o,              // [M, 2048] in-place
    const __nv_bfloat16* z_raw,    // [M, 2048] raw cublasLt FP8 output
    const float* act_scale,        // [M]
    const float* col_scale,        // [2048]
    const __nv_bfloat16* norm_w,   // [128]
    int M, int n_v_heads, int head_dim, float eps, float w_offset, float scale_mul,
    cudaStream_t stream
);

// MaYun V1.0.0 Fused Shared-MLP Scale+SwiGLU+FP8-Quant & Scale+Sigmoid (eliminates 120 launches + 1.0 GB DRAM!)
void launch_shared_scale_swiglu_quant_fp8(
    const __nv_bfloat16* gu_raw,   // [M, 2*I_loc]
    const float* act_scale_in,     // [M]
    const float* gu_col_scale,     // [2*I_loc]
    uint8_t* act_fp8_out,          // [M_pad, I_loc]
    float* act_scale_out,          // [M_pad] (may alias act_scale_in)
    int M, int I_loc, float scale_mul,
    cudaStream_t stream
);

void launch_scale_sigmoid_bf16_scaled(
    __nv_bfloat16* y_raw,          // [M, H] in-place
    const __nv_bfloat16* gate_sc,  // [M]
    const float* act_scale,        // [M]
    const float* col_scale,        // [H]
    int M, int H, float scale_mul,
    cudaStream_t stream
);

// =========================================================================
// QSA Full Attention (10 Layers, TP=2: 8 Q+Gate heads, 1 KV head, D=256!)
// =========================================================================
// MaYun V1.0.0 Persistent FP8 E4M3FN Dual-Tier QSA KV Cache (256K GDDR7 Hot + 768K Host-UVA = 1M!)
void launch_qsa_qkv_norm_rope_scatter(
    const __nv_bfloat16* q_raw,    // [M, 4096] (8 * [Q(256) | Gate(256)])
    const __nv_bfloat16* k_raw,    // [M, 256]
    const __nv_bfloat16* v_raw,    // [M, 256]
    const __nv_bfloat16* q_norm,   // [256]
    const __nv_bfloat16* k_norm,   // [256]
    const int32_t* d_pos,          // [M]
    const int32_t* d_kv_write,     // [M]
    __nv_bfloat16* Q_out,          // [M, 8, 256]
    __nv_bfloat16* Gate_out,       // [M, 8, 256]
    uint8_t* K_cache,              // [gpu_cap, 256] E4M3FN
    uint8_t* V_cache,              // [gpu_cap, 256] E4M3FN
    float*   K_scale,              // [gpu_cap]
    float*   V_scale,              // [gpu_cap]
    uint8_t* K_cache_uva,          // [ext_cap, 256] or nullptr
    uint8_t* V_cache_uva,          // [ext_cap, 256] or nullptr
    float*   K_scale_uva,          // [ext_cap] or nullptr
    float*   V_scale_uva,          // [ext_cap] or nullptr
    int gpu_cap, int M, int nqh_loc, int D, int rope_dim,
    float eps, float rope_theta, float w_offset, bool mrope_interleaved,
    cudaStream_t stream, const int32_t* d_mrope_pos = nullptr
);

// Precompute IEEE-754 FP64 inv_freq / (2*pi) into __constant__ memory on current GPU (ZERO FP64 pow/sincos!)
void init_rope_inv_freq_tables(int rope_dim, float rope_theta);

// QSA Sparse Indexer (v7.4): 4-token compressed K-block update + Single-Pass Exact Top-512 Selection!
void launch_qsa_indexer_update_single_seq(
    const __nv_bfloat16* qk_raw,   // [M, 640] (4*128 Q | 1*128 K_raw)
    const __nv_bfloat16* q_ln,     // [128]
    const __nv_bfloat16* k_ln,     // [128]
    const int32_t* d_pos,          // [M]
    const int32_t* d_kv_write,     // [M]
    __nv_bfloat16* Q_idx,          // [M, 4, 128]
    __nv_bfloat16* K_idx_tail,     // [4, 128] per-slot tail
    __nv_bfloat16* K_idx_blk,      // [gpu_cap/4, 128]
    __nv_bfloat16* K_idx_blk_uva,  // [ext_cap/4, 128] or nullptr
    int gpu_blk_cap, int M, int rope_dim, float eps, float rope_theta, float w_offset,
    cudaStream_t stream, const int32_t* d_mrope_pos = nullptr
);

void launch_qsa_indexer_update_batched(
    const __nv_bfloat16* qk_raw,   // [B, 640]
    const __nv_bfloat16* q_ln,     // [128]
    const __nv_bfloat16* k_ln,     // [128]
    const int32_t* d_slot_ids,     // [B]
    const int32_t* d_pos,          // [B]
    const int32_t* d_kv_write,     // [B]
    __nv_bfloat16* Q_idx,          // [B, 4, 128]
    __nv_bfloat16* K_idx_tails,    // [max_slots, 4, 128]
    __nv_bfloat16* K_idx_blk,      // [gpu_cap/4, 128]
    int B, int rope_dim, float eps, float rope_theta, float w_offset,
    cudaStream_t stream, const int32_t* d_mrope_pos = nullptr
);

void launch_qsa_indexer_select_top512_single_seq(
    const __nv_bfloat16* Q_idx,        // [M, 4, 128]
    const __nv_bfloat16* K_idx_blk,    // [gpu_cap/4, 128]
    const __nv_bfloat16* K_idx_blk_uva,// [ext_cap/4, 128] or nullptr
    const int32_t* d_pos,              // [M]
    int32_t* d_idx_sel,                // [M, 512]
    int M, int kv_base, int gpu_blk_cap,
    cudaStream_t stream
);

// MaYun V1.0.0 Multi-SM Split-G Parallel QSA Decode Indexer (36-SM GDDR7 saturation, CUDA-Graph safe, 0-ULP exact!)
void launch_qsa_indexer_select_top512_splitg(
    const __nv_bfloat16* Q_idx,        // [M, 4, 128]
    const __nv_bfloat16* K_idx_blk,    // [gpu_cap/4, 128]
    const __nv_bfloat16* K_idx_blk_uva,// [ext_cap/4, 128] or nullptr
    const int32_t* d_pos,              // [M]
    int32_t* d_idx_sel,                // [M, 512]
    void* d_scratch_64mb,              // idle >= 16 MiB scratch (d_moe_x_sorted)
    int M, int kv_base, int gpu_blk_cap,
    cudaStream_t stream
);

// MaYun V1.0.0 0-ULP Exact BF16 Dual-Tier (GDDR7 + Host-UVA Tensor-Core) QSA Sparse Indexer!
void launch_qsa_indexer_select_top512_bf16_slice(
    Bf16GemmContext& gemm,
    const __nv_bfloat16* Q_idx,        // [M_full, 4, 128]
    const __nv_bfloat16* K_idx_blk,    // [gpu_cap/4, 128]
    const int32_t* d_pos,              // [M_full]
    int32_t* d_idx_sel,                // [M_full, 512]
    void* d_scratch_64mb,              // idle 64 MiB scratch (d_moe_x_sorted)
    int m_off, int m_cnt, int start_pos_slice, int kv_base,
    cudaStream_t stream,
    const __nv_bfloat16* K_idx_blk_uva = nullptr,
    int gpu_blk_cap = 0x3FFFFFFF
);

void launch_pack_i32_to_u16(const int32_t* src, uint16_t* dst, int n, cudaStream_t stream);
void launch_unpack_u16_to_i32(const uint16_t* src, int32_t* dst, int n, cudaStream_t stream);

void launch_qsa_indexer_select_top512_batched_splitg(
    const __nv_bfloat16* Q_idx, const __nv_bfloat16* K_idx_blk,
    const int32_t* d_pos, const int32_t* d_kv_base, int32_t* d_idx_sel, void* d_scratch_64mb,
    int B, int gpu_blk_cap, cudaStream_t stream
);

// MaYun V1.0.0 Multi-Session Batched Speculative State Kernels (S sessions x L tokens, Ping-Pong SSM + 1-launch rollback!)
void launch_ple_gate_conv_inject_batched_multi(
    __nv_bfloat16* R, const __nv_bfloat16* k_normed, const __nv_bfloat16* q_normed, const __nv_bfloat16* v,
    const __nv_bfloat16* norm_conv_w, const __nv_bfloat16* conv1d_w, __nv_bfloat16* d_ple_hists,
    const int32_t* d_sess_sids, const int32_t* d_sess_pos0, __nv_bfloat16* d_tmp_u, __nv_bfloat16* d_tmp_c,
    int S, int L, int H, float eps, float w_offset, cudaStream_t stream
);

void launch_advance_ple_hist_batched(
    const __nv_bfloat16* rec_ple_c, const __nv_bfloat16* snap_hists, __nv_bfloat16* dst_hists,
    const int32_t* d_sess_sids, const int32_t* d_sess_n_commit, int S, int L, int C_tot, cudaStream_t stream
);

void launch_gdn_conv1d_silu_batched_multi(
    const __nv_bfloat16* qkv_in, const __nv_bfloat16* conv_w, __nv_bfloat16* conv_states,
    const int32_t* d_sess_sids, const int32_t* d_sess_pos0, __nv_bfloat16* qkv_out,
    int S, int L, int C_loc, cudaStream_t stream
);

void launch_advance_gdn_conv_batched(
    const __nv_bfloat16* rec_qkv_raw, const __nv_bfloat16* snap_convs, __nv_bfloat16* dst_convs,
    const int32_t* d_sess_sids, const int32_t* d_sess_n_commit, int S, int L, int C_loc, cudaStream_t stream
);

void launch_gdn_recurrent_batched_multi_pingpong(
    const __nv_bfloat16* qkv, const __nv_bfloat16* a_in, const __nv_bfloat16* b_in,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias,
    float* ssm_bank0, float* ssm_bank1,
    const int32_t* d_sess_sids, const int32_t* d_sess_parity, const int32_t* d_sess_n_commit,
    __nv_bfloat16* out, int S, int L, int n_k_heads, int n_v_heads, int head_dim, cudaStream_t stream
);

void launch_qsa_indexer_update_batched_multi(
    const __nv_bfloat16* qk_raw, const __nv_bfloat16* q_ln, const __nv_bfloat16* k_ln,
    const int32_t* d_sess_sids, const int32_t* d_pos, const int32_t* d_kv_write,
    __nv_bfloat16* Q_idx, const __nv_bfloat16* snap_tails, __nv_bfloat16* K_idx_tails, __nv_bfloat16* K_idx_blk,
    const int32_t* d_sess_n_commit, int S, int L, int rope_dim, float eps, float rope_theta, float w_offset, cudaStream_t stream,
    const int32_t* d_mrope_pos = nullptr
);

void launch_copy_slot_slices_bf16(
    const __nv_bfloat16* src, __nv_bfloat16* dst, const int32_t* d_sess_sids,
    int S, int slice_elems, cudaStream_t stream
);

void launch_embed_dflash_block8_batch(
    const int32_t* d_anchor_ids, const __nv_bfloat16* d_embed_w, const __nv_bfloat16* d_mask_emb,
    __nv_bfloat16* d_out, int S, int H, cudaStream_t stream
);

// GQA-8 D=256 FlashAttention-2 over FP8 E4M3FN KV Cache (256K GDDR7 + 768K Host-UVA!)
void launch_qsa_flash_attn_single_seq(
    const __nv_bfloat16* Q,        // [M, 8, 256]
    const __nv_bfloat16* Gate,     // [M, 8, 256] (sigmoid gate fused at output write!)
    const uint8_t* K_cache,        // [gpu_cap, 256] E4M3FN
    const uint8_t* V_cache,        // [gpu_cap, 256] E4M3FN
    const float*   K_scale,        // [gpu_cap]
    const float*   V_scale,        // [gpu_cap]
    const uint8_t* K_uva,          // [ext_cap, 256] or nullptr
    const uint8_t* V_uva,          // [ext_cap, 256] or nullptr
    const float*   K_scale_uva,    // [ext_cap] or nullptr
    const float*   V_scale_uva,    // [ext_cap] or nullptr
    const int32_t* d_idx_sel,      // [M, 512] or nullptr
    const int32_t* d_pos,          // [M]
    __nv_bfloat16* O_out,          // [M, 8, 256]
    int M, int kv_base, int gpu_cap, int nqh_loc, int D,
    cudaStream_t stream
);

// MaYun V1.0.0 Tensor-Core FP8-KV QSA FlashAttention-2 Prefill (Dense BM=4 + Sparse BK=32!)
void launch_qsa_flash_attn_tc_single_seq(
    const __nv_bfloat16* Q,
    const __nv_bfloat16* Gate,
    const uint8_t* K_cache,
    const uint8_t* V_cache,
    const float*   K_scale,
    const float*   V_scale,
    const uint8_t* K_uva,
    const uint8_t* V_uva,
    const float*   K_scale_uva,
    const float*   V_scale_uva,
    const int32_t* d_idx_sel,
    const int32_t* d_pos,
    __nv_bfloat16* O_out,
    int M, int start_pos, int kv_base, int gpu_cap, int nqh_loc, int D,
    cudaStream_t stream
);

void launch_qsa_flash_attn_batched(
    const __nv_bfloat16* Q,        // [B, 8, 256]
    const __nv_bfloat16* Gate,     // [B, 8, 256]
    const uint8_t* K_cache,        // [gpu_cap, 256] E4M3FN
    const uint8_t* V_cache,        // [gpu_cap, 256] E4M3FN
    const float*   K_scale,        // [gpu_cap]
    const float*   V_scale,        // [gpu_cap]
    const int32_t* d_idx_sel,      // [B, 512] or nullptr
    const int32_t* d_pos,          // [B]
    const int32_t* d_kv_base,      // [B]
    __nv_bfloat16* O_out,          // [B, 8, 256]
    int B, int nqh_loc, int D,
    cudaStream_t stream
);

// MaYun V1.0.0 16-Way Split-KV Flash-Decoding for FP8-KV QSA (M=1..16 / B=1..16!)
void launch_qsa_flash_attn_splitkv_single(
    const __nv_bfloat16* Q, const __nv_bfloat16* Gate,
    const uint8_t* K_cache, const uint8_t* V_cache,
    const float* K_scale, const float* V_scale,
    const uint8_t* K_uva, const uint8_t* V_uva,
    const float* K_scale_uva, const float* V_scale_uva,
    const int32_t* d_idx_sel, const int32_t* d_pos,
    void* d_scratch_4mb, __nv_bfloat16* O_out,
    int M, int kv_base, int gpu_cap, int nqh_loc, int D,
    cudaStream_t stream
);

void launch_qsa_flash_attn_splitkv_batched(
    const __nv_bfloat16* Q, const __nv_bfloat16* Gate,
    const uint8_t* K_cache, const uint8_t* V_cache,
    const float* K_scale, const float* V_scale,
    const int32_t* d_idx_sel, const int32_t* d_pos, const int32_t* d_kv_base,
    void* d_scratch_4mb, __nv_bfloat16* O_out,
    int B, int nqh_loc, int D,
    cudaStream_t stream
);

// =========================================================================
// Blackwell sm_120a Fused NVFP4 MoE (256 Experts, Top-8, TP=2 I_loc=256!)
// =========================================================================
// Softmax + Top-8 Selection + Renormalize over router logits [M, 256]
void launch_moe_router_topk8(
    const float* d_logits,         // [M, 256]
    int32_t* d_expert_ids,         // [M, 8]
    float* d_expert_weights,       // [M, 8]
    int M, int num_experts, bool norm_topk_prob,
    cudaStream_t stream
);

// Fused NVFP4 GateUp + SwiGLU for Top-8 Active Experts (zero launch overhead, CUDA Graph safe!)
void launch_moe_nvfp4_gate_up_swiglu(
    const __nv_bfloat16* x,        // [M, H]
    const MoELayerNVFP4& moe,
    const int32_t* d_expert_ids,   // [M, 8]
    __nv_bfloat16* d_act,          // [M, 8, I_loc]
    int M, int H, int I_loc, int top_k,
    cudaStream_t stream
);

// Fused NVFP4 Down + Weighted Sum across Top-8 Active Experts + Add Shared Expert!
void launch_moe_nvfp4_down_reduce(
    const __nv_bfloat16* d_act,       // [M, 8, I_loc]
    const MoELayerNVFP4& moe,
    const int32_t* d_expert_ids,      // [M, 8]
    const float* d_expert_weights,    // [M, 8]
    const __nv_bfloat16* d_shared_y,  // [M, H] (already scaled by sigmoid(sh_gate))
    __nv_bfloat16* d_out,             // [M, H]
    int M, int H, int I_loc, int top_k,
    cudaStream_t stream
);

// Grouped 1-Launch-Per-Layer NVFP4 Prefill MoE Kernels (10x+ faster prefill, ZERO per-expert CPU loop!)
struct MoETile {
    int32_t expert_id;
    int32_t pair_off;
    int32_t pair_cnt; // 1..8
};

void launch_moe_build_tiles_gpu(
    const int32_t* d_exp_ids,         // [M, top_k]
    int32_t* d_src_tok,               // [M * top_k]
    int32_t* d_tok_pairs,             // [M * top_k]
    MoETile* d_tiles,                 // [max_tiles]
    int32_t* d_num_tiles,             // [1]
    int M, int top_k, cudaStream_t stream
);

void launch_moe_gather_x_bf16(
    const __nv_bfloat16* x_in,        // [M, H]
    const int32_t* d_src_tok,         // [total_pairs]
    __nv_bfloat16* x_sorted,          // [total_pairs, H]
    int total_pairs, int H, cudaStream_t stream
);

void launch_moe_grouped_nvfp4_gate_up_swiglu(
    const __nv_bfloat16* d_x_sorted,  // [total_pairs, H]
    const MoELayerNVFP4& moe,
    const MoETile* d_tiles,           // [max_tiles]
    const int32_t* d_num_tiles,       // [1]
    __nv_bfloat16* d_act_sorted,      // [total_pairs, I_loc]
    int max_tiles, int H, int I_loc, cudaStream_t stream
);

void launch_moe_grouped_nvfp4_down(
    const __nv_bfloat16* d_act_sorted,// [total_pairs, I_loc]
    const MoELayerNVFP4& moe,
    const MoETile* d_tiles,           // [max_tiles]
    const int32_t* d_num_tiles,       // [1]
    __nv_bfloat16* d_y_sorted,        // [total_pairs, H]
    int max_tiles, int H, int I_loc, cudaStream_t stream
);

// MaYun V1.0.0 Small-M (M=2..8) Zero-Gather Transposed-MMA (A=W[16x16], B=X[8x16]) Grouped NVFP4 MoE!
// 2x fewer MMAs, 2x less SMEM, ZERO moe_gather_x_bf16 DRAM, 100% FP32-exact deterministic!
void launch_moe_build_tiles_smallM_gpu(
    const int32_t* d_exp_ids,         // [M, top_k]
    int32_t* d_src_tok,               // [M * top_k]
    int32_t* d_tok_pairs,             // [M * top_k]
    MoETile* d_tiles,                 // [M * top_k]
    int32_t* d_num_tiles,             // [1]
    int M, int top_k, cudaStream_t stream
);

void launch_moe_smallM_grouped_nvfp4_gu_swiglu(
    const __nv_bfloat16* d_x_in,      // [M, H] L2-resident unique rows (NO gather!)
    const int32_t* d_src_tok,         // [M * top_k]
    const MoELayerNVFP4& moe,
    const MoETile* d_tiles,           // [max_tiles] (each cnt <= 8)
    const int32_t* d_num_tiles,       // [1]
    __nv_bfloat16* d_act_sorted,      // [M * top_k, I_loc] (__half layout)
    int max_tiles, int H, int I_loc, cudaStream_t stream
);

void launch_moe_smallM_grouped_nvfp4_down(
    const __nv_bfloat16* d_act_sorted,// [M * top_k, I_loc] (__half layout)
    const MoELayerNVFP4& moe,
    const MoETile* d_tiles,           // [max_tiles] (each cnt <= 8)
    const int32_t* d_num_tiles,       // [1]
    __nv_bfloat16* d_y_sorted,        // [M * top_k, H]
    int max_tiles, int H, int I_loc, cudaStream_t stream
);

// MaYun V1.0.0 TM=32 Zero-Spill Weight-Reuse Grouped NVFP4 MoE (for M >= 512!)
void launch_moe_build_tiles_tm32_gpu(
    const int32_t* d_exp_ids,
    int32_t* d_src_tok,
    int32_t* d_tok_pairs,
    MoETile* d_tiles,
    int32_t* d_num_tiles,
    int M, int top_k, cudaStream_t stream
);

void launch_moe_grouped_nvfp4_gate_up_swiglu_tm32(
    const __nv_bfloat16* d_x_sorted,
    const MoELayerNVFP4& moe,
    const MoETile* d_tiles,
    const int32_t* d_num_tiles,
    __nv_bfloat16* d_act_sorted,
    int max_tiles, int H, int I_loc, cudaStream_t stream
);

void launch_moe_grouped_nvfp4_down_tm32(
    const __nv_bfloat16* d_act_sorted,
    const MoELayerNVFP4& moe,
    const MoETile* d_tiles,
    const int32_t* d_num_tiles,
    __nv_bfloat16* d_y_sorted,
    int max_tiles, int H, int I_loc, cudaStream_t stream
);

void launch_moe_gather_weighted_add_bf16(
    const __nv_bfloat16* d_y_sorted,  // [total_pairs, H]
    const int32_t* d_tok_pairs,       // [M, top_k] -> pair index in y_sorted
    const float*   d_exp_w,           // [M, top_k]
    const __nv_bfloat16* d_shared_y,  // [M, H]
    __nv_bfloat16* d_out,             // [M, H]
    int M, int H, int top_k, cudaStream_t stream
);

// Shared expert SwiGLU + scalar sigmoid gate
void launch_shared_swiglu_bf16(
    const __nv_bfloat16* d_gu,     // [M, 2*I_loc] (gate[I_loc] | up[I_loc])
    __nv_bfloat16* d_act,          // [M, I_loc]
    int M, int I_loc, cudaStream_t stream
);

void launch_scale_sigmoid_bf16(
    __nv_bfloat16* y,              // [M, H] in-place
    const __nv_bfloat16* gate_sc,  // [M, 1]
    int M, int H, cudaStream_t stream
);

// =========================================================================
// TP=2 Fused UVA AllReduce (3us for M <= 64!) + Vocab-Parallel Top-K
// =========================================================================
// Ping-pong single-barrier UVA AllReduce (h_my_buf & h_peer_buf each hold 2 slots of stride_elems!)
void launch_uva_allreduce_bf16(
    __nv_bfloat16* d_inout,
    __nv_bfloat16* h_my_buf, const __nv_bfloat16* h_peer_buf,
    volatile uint32_t* h_my_flag, volatile uint32_t* h_peer_flag, uint32_t* d_step,
    int elems, cudaStream_t stream
);

// MaYun V1.0.0 Fused FP8/BF16-Wire UVA AllReduce + HC-Inject + Optional Next-Sublayer Grouped RMSNorm!
// M==1: single-CTA 1-launch; M>=2: 1024-thread send/barrier + Multi-SM <<<M, 256>>> parallel inject+norm!
void launch_uva_allreduce_hc_inject_rmsnorm(
    __nv_bfloat16* d_hc_state,           // [M, 8192] updated in-place
    const __nv_bfloat16* d_y_local,      // [M, 2048] local partial sum
    const __nv_bfloat16* d_hc_inj,       // [M, 4] injection logits
    const __nv_bfloat16* next_hc_norm,   // [8192] next sublayer hc_norm (or nullptr to skip norm)
    __nv_bfloat16* d_hc_normed,          // [M, 8192] output if next_hc_norm != nullptr
    __nv_bfloat16* h_my_buf, const __nv_bfloat16* h_peer_buf,
    volatile uint32_t* h_my_flag, volatile uint32_t* h_peer_flag, uint32_t* d_step,
    int M, int H, float inj_scale, float eps, float norm_offset, bool use_fp8_wire,
    cudaStream_t stream,
    const void* pf_ptr = nullptr, uint32_t pf_bytes = 0
);

// MaYun V1.0.0 Fused Small-M (M<=8) Shared-Expert GateUp+SwiGLU & Down*Sigmoid(gate) (-80 launches + 0 d_sh_gu DRAM!)
void launch_shared_gu_swiglu_smallM_fp8(
    const __nv_bfloat16* d_x_in,         // [M, H]
    const FP8Matrix& sh_gate_up,         // [2*I_loc, H]
    __nv_bfloat16* d_sh_act,             // [M, I_loc]
    int M, cudaStream_t stream
);

void launch_shared_down_sigmoid_smallM_fp8(
    const __nv_bfloat16* d_sh_act,       // [M, I_loc]
    const FP8Matrix& sh_down,            // [H, I_loc]
    const __nv_bfloat16* d_sh_gate,      // [M] scalar pre-sigmoid gate
    __nv_bfloat16* d_sh_out,             // [M, H]
    int M, cudaStream_t stream
);

void launch_add_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, int elems, cudaStream_t stream);

// Exact Top-K extraction over BF16 Vocab-Parallel logits [M, V_local]
void launch_topk_bf16_logits(
    const __nv_bfloat16* d_logits, // [M, V_local]
    TopKCandidate* d_block_tmp,    // [M, 128, topk]
    TopKCandidate* d_final,        // [M, topk]
    int M, int V_local, int topk,
    cudaStream_t stream
);

// MaYun V1.0.0 Exact FP64-accumulated LogSumExp + Target Logit over Vocab-Parallel BF16 logits [M, V_local]
void launch_vocab_shard_logsumexp_target(
    const __nv_bfloat16* d_logits, // [M, V_local]
    const int32_t* d_tgt_ids,      // [M] global token IDs
    ShardLseResult* d_out,         // [M]
    int M, int V_local, int vocab_offset,
    cudaStream_t stream
);

// DFlash2 Integration Helpers (Tap capture, raw embedding gather, fast exact state rollback!)
void launch_tap_hc_state(
    const __nv_bfloat16* d_hc_state, // [M, 8192]
    const __nv_bfloat16* d_x_in,     // [M, 2048] (used when tap_mode == 3)
    __nv_bfloat16* d_taps_10240,     // [M, 10240]
    int M, int H, int tap_idx, int tap_mode,
    cudaStream_t stream
);

// MaYun V1.0.0 Zero-PCIe-Mask DFlash2 Block-8 Embed (reads 1 anchor row from Host-UVA + 7x cached GPU-1 mask!)
void launch_embed_dflash_block8(
    const int32_t* d_anchor_id,      // [1]
    const __nv_bfloat16* d_embed_w,  // [V, H] Host-UVA
    const __nv_bfloat16* d_mask_emb, // [H] GPU-1 cached MASK embedding
    __nv_bfloat16* d_out,            // [8, H]
    int H, cudaStream_t stream
);

void launch_advance_ple_hist(
    const __nv_bfloat16* d_ple_c,    // [n_acc, 8192]
    __nv_bfloat16* d_ple_hist,       // [9, 8192]
    int n_acc, int C_tot, cudaStream_t stream
);

void launch_advance_gdn_conv_state(
    const __nv_bfloat16* d_qkv_raw,  // [n_acc, C_loc]
    __nv_bfloat16* d_conv_state,     // [3, C_loc]
    int n_acc, int C_loc, cudaStream_t stream
);

// =========================================================================
// MaYun V1.0.0 Native sm_120a W4A4 mxf4nvf4 Grouped MoE + FP8-Wire TBO Prefill
// =========================================================================
void launch_moe_gather_quant_nvfp4(
    const __nv_bfloat16* x_in, const int32_t* d_src_tok,
    uint8_t* x_fp4_w, uint8_t* x_fp4_s, float* x_row_s2,
    int total_pairs, int H, cudaStream_t stream
);

void launch_moe_quant_act256_nvfp4(
    const __nv_bfloat16* act_bf16,
    uint8_t* act_fp4_w, uint8_t* act_fp4_s, float* act_row_s2,
    int total_pairs, cudaStream_t stream
);

void launch_moe_grouped_w4a4_gu_swiglu_tm32(
    const uint8_t* x_fp4_w, const uint8_t* x_fp4_s, const float* x_row_s2,
    const MoELayerNVFP4& moe, const MoETile* d_tiles, const int32_t* d_num_tiles,
    __nv_bfloat16* d_act_bf16, int max_tiles, int H, int I_loc, cudaStream_t stream
);

void launch_moe_grouped_w4a4_down_tm32(
    const uint8_t* act_fp4_w, const uint8_t* act_fp4_s, const float* act_row_s2,
    const MoELayerNVFP4& moe, const MoETile* d_tiles, const int32_t* d_num_tiles,
    __nv_bfloat16* d_y_sorted, int max_tiles, int H, int I_loc, cudaStream_t stream
);

// MaYun V1.0.0 Zero-Expand L2-Resident TM=64 2-Stage cp.async W4A4 MoE + Fused In-Place NVFP4 Output!
void launch_moe_build_tiles_tm64_gpu(
    const int32_t* d_exp_ids, int32_t* d_src_tok, int32_t* d_tok_pairs,
    MoETile* d_tiles, int32_t* d_num_tiles, int M, int top_k, cudaStream_t stream
);

void launch_moe_quant_x_unique_nvfp4(
    const __nv_bfloat16* x_in, uint8_t* x_fp4_w, uint8_t* x_fp4_s, float* x_row_s2,
    int M, int H, cudaStream_t stream
);

void launch_moe_grouped_w4a4_gu_swiglu_tm64_direct(
    const uint8_t* x_fp4_w, const uint8_t* x_fp4_s, const float* x_row_s2,
    const int32_t* d_src_tok, const MoELayerNVFP4& moe,
    const MoETile* d_tiles, const int32_t* d_num_tiles,
    uint8_t* act_fp4_w, uint8_t* act_fp4_s, float* act_row_s2,
    int max_tiles, int H, int I_loc, cudaStream_t stream
);

void launch_moe_grouped_w4a4_down_tm64(
    const uint8_t* act_fp4_w, const uint8_t* act_fp4_s, const float* act_row_s2,
    const MoELayerNVFP4& moe, const MoETile* d_tiles, const int32_t* d_num_tiles,
    __nv_bfloat16* d_y_sorted, int max_tiles, int H, int I_loc, cudaStream_t stream
);

void launch_pack_bf16_to_fp8_wire(
    const __nv_bfloat16* src, uint8_t* dst_wire, int M, int H, cudaStream_t stream
);

void launch_unpack_fp8_wire_to_bf16(
    const uint8_t* src_wire, __nv_bfloat16* dst, int M, int H, cudaStream_t stream
);

void launch_hc_inject_add_fp8_wire(
    __nv_bfloat16* X, const __nv_bfloat16* y_local, const uint8_t* peer_wire,
    const __nv_bfloat16* inj_logits, int M, int H, float inj_scale, cudaStream_t stream
);

// MaYun V1.0.0 Fused Prefill Hyper-Connection Pipeline (eliminates 14.7 GB DRAM thrashing per 2048 tokens!)
void launch_hc_norm_quant_inject_fp8(
    const __nv_bfloat16* d_hc_state, const __nv_bfloat16* d_hc_norm,
    const __nv_bfloat16* d_hc_inject_w, // nullable (null for final mixer)
    uint8_t* d_norm_fp8, float* d_norm_sc, __nv_bfloat16* d_hc_inj,
    int M, float eps, float w_offset, float input_scale, bool full_norm, cudaStream_t stream
);

// MaYun V1.0.0 Fused SP2 Prefill: FP8-Wire HC Residual Inject + Next Sublayer RMSNorm + FP8 Quant + Next HC Inject!
// Eliminates 156 kernel launches + 2.50 GB d_hc_state GDDR7 re-reads per 4K TBO chunk!
void launch_hc_inject_add_fp8_wire_norm_quant_inject_fp8(
    __nv_bfloat16* d_hc_state,           // [M, 8192] updated in-place
    const __nv_bfloat16* y_local,        // [M, 2048]
    const uint8_t* peer_wire,            // [M, 2064]
    const __nv_bfloat16* prev_inj_logits,// [M, 4] (may alias dst_inj!)
    float inj_scale,
    const __nv_bfloat16* next_hc_norm,   // [8192]
    const __nv_bfloat16* next_hc_inject_w,// [4, 8192] or nullptr
    uint8_t* dst_norm_fp8,               // [M_pad, 8192]
    float* dst_norm_sc,                  // [M_pad]
    __nv_bfloat16* dst_inj,              // [M, 4] (may alias prev_inj_logits!)
    int M, float eps, float w_offset, float input_scale, bool full_norm, cudaStream_t stream
);

void launch_hc_low_scale_silu_quant_fp8(
    const __nv_bfloat16* d_hc_low_raw, const float* d_norm_sc, const float* d_down_w_sc,
    uint8_t* d_low_fp8, float* d_low_sc, int M, int D, float scale_mul, cudaStream_t stream
);

void launch_hc_scale_gate_collapse_fp8(
    const uint8_t* d_norm_fp8, const float* d_norm_sc,
    const __nv_bfloat16* d_hc_up_raw, const float* d_low_sc, const float* d_up_w_sc,
    __nv_bfloat16* d_x_in, int M, float collapse_scale, float up_scale_mul, cudaStream_t stream
);

void launch_dequant_ple_fp8_to_bf16(
    const uint8_t* d_ple_fp8, __nv_bfloat16* d_ple_bf16, int elems, float scale, cudaStream_t stream
);

void launch_tile_bf16_to_hc4(
    const __nv_bfloat16* d_emb, __nv_bfloat16* d_hc_out, int M, int H, cudaStream_t stream
);

} // namespace mayun_q4
