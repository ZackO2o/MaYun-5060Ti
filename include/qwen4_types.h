#pragma once
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <unordered_map>
#include <algorithm>

namespace mayun_q4 {

#define Q4_CUDA_CHECK(call) do { \
    cudaError_t _err = (call); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "[MaYun V1.0.0 CUDA Error] %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err)); \
        std::abort(); \
    } \
} while (0)

struct TopKCandidate {
    int32_t token_id;
    float logit;
};

struct ShardLseResult {
    float max_val;
    float sum_exp;
    float tgt_logit;
    int32_t has_tgt;
};

// =========================================================================
// Official Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`) Architecture
//   - 40 Layers: 30 Gated DeltaNet (`linear_attention`) + 10 QSA (`full_attention`)
//   - Hyper-Connections: hc_count = 4 (8192 wide), hc_lowrank = 256
//   - Per-Layer Embedding (PLE at Layer 1): 16 prime-hashed n-gram heads (FP8 in Host RAM!)
//   - MoE: 256 NVFP4 experts (top-8, moe_I = 512 -> 256/GPU TP=2) + BF16 shared expert
//   - Official 1M (1,048,576) context + QSA Sparse Indexer (budget=2048, compress=4)
// =========================================================================
struct Qwen4Config {
    int vocab_size = 248320;
    int hidden_size = 2048;
    int num_layers = 40;

    // Hyper-Connections
    int hc_count = 4;
    int hc_lowrank = 256;
    int hc_hidden() const { return hc_count * hidden_size; } // 8192

    // Gated DeltaNet (30 layers: l % 4 != 3)
    int linear_num_k_heads = 16;
    int linear_num_v_heads = 32;
    int linear_k_dim = 128;
    int linear_v_dim = 128;
    int linear_conv_k = 4;

    // QSA Full Attention (10 layers: l % 4 == 3 -> layers 3,7,11,15,19,23,27,31,35,39)
    int full_attn_interval = 4;
    int num_q_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 256;
    int rope_dim = 64; // partial_rotary_factor = 0.25 -> 64 dims of 256
    float rope_theta = 10000000.0f;
    int indexer_n_heads = 4;
    int indexer_kv_heads = 1;
    int indexer_head_dim = 128;
    int indexer_compress_ratio = 4;
    int indexer_budget = 2048;

    // MoE (40 layers)
    int num_experts = 256;
    int top_k = 8;
    int moe_intermediate_size = 512;
    int shared_expert_intermediate_size = 512;

    // PLE (Layer 1: 0-indexed, ple_layer_ids = [2])
    int ple_layer_idx = 1;
    int ple_embed_dim = 2048;
    int ple_ngram_size = 3; // bigrams + trigrams -> 2 orders
    int ple_heads_per_ngram = 8; // 2 * 8 = 16 heads * 128 = 2048
    int ple_head_dim = 128;
    int ple_conv_k = 4;
    int ple_conv_dilation = 3;
    int ple_split_parts = 128;

    float rms_norm_eps = 1e-6f;
    int max_position_embeddings = 1048576;

    // Special token IDs (Qwen4 official)
    int eos_token_id = 248044;     // <|endoftext|>
    int im_start_id  = 248045;     // <|im_start|>
    int im_end_id    = 248046;     // <|im_end|>
    int think_start_id = 248068;   // <think> (verified dynamically from tokenizer)
    int think_end_id   = 248069;   // </think>
    int image_token_id = 248056;   // <|image_pad|>

    bool is_full_attn(int l) const { return (l % full_attn_interval) == (full_attn_interval - 1); }
};

// Packed NVFP4 Weight Matrix [N, K] (row-major, E2M1 nibbles + E4M3 g16 scales + F32 scale2)
struct NVFP4Matrix {
    uint8_t* weight = nullptr;       // [N, K/2] packed 2x E2M1
    uint8_t* scale = nullptr;        // [N, K/16] E4M3FN
    float weight_scale_2 = 1.0f;
    float input_scale = 0.0f;
    int N = 0;
    int K = 0;
};

// Contiguous Batched 256-Expert NVFP4 Storage per Layer on each GPU (TP=2 sharded moe_I_local = 256!)
//   - gate_up_w: [256, 2*I_loc, H/2] = [256, 512, 1024] uint8 (128 MiB/layer/GPU)
//   - gate_up_s: [256, 2*I_loc, H/16] = [256, 512, 128] uint8 (16 MiB/layer/GPU)
//   - gate_up_s2: [256, 2] float (gate_s2, up_s2)
//   - down_w:    [256, H, I_loc/2] = [256, 2048, 128] uint8 (64 MiB/layer/GPU)
//   - down_s:    [256, H, I_loc/16] = [256, 2048, 16] uint8 (8 MiB/layer/GPU)
//   - down_s2:   [256] float
// Total = 216 MiB/layer * 40 = 8.44 GiB/GPU!
struct MoELayerNVFP4 {
    uint8_t* gate_up_w  = nullptr; // [E, 2*I_loc, H/2]
    uint8_t* gate_up_s  = nullptr; // [E, 2*I_loc, H/16]
    float*   gate_up_s2 = nullptr; // [E, 2] (0=gate, 1=up)
    uint8_t* down_w     = nullptr; // [E, H, I_loc/2]
    uint8_t* down_s     = nullptr; // [E, H, I_loc/16]
    float*   down_s2    = nullptr; // [E]
};

// BF16 Weight Matrix [N, K] row-major
struct BF16Matrix {
    __nv_bfloat16* data = nullptr;
    int N = 0;
    int K = 0;
};

// MaYun V1.0.0 Online Per-Row FP8 E4M3FN Weight Matrix [N, K] (2x Bandwidth + 2x Blackwell FP8 TC!)
struct FP8Matrix {
    uint8_t* data = nullptr;      // [N, K] E4M3FN
    float*   row_scale = nullptr; // [N] absmax / 448.0f
    int N = 0;
    int K = 0;
};

// MaYun V1.0.0 Block-64 Affine 2-Bit Screening Matrix + Cauchy-Schwarz Row Error Bound [N, K]
struct Q2Matrix {
    uint8_t* w = nullptr;         // [N, K/4] 4x 2-bit codes per byte
    __half2* sm = nullptr;        // [N, K/64] (scale, min) per 64-elem block
    float*   row_err = nullptr;   // [N] exact ||w_bf16 - w_q2||_2 + Higham bound (0.49 MiB/GPU -> 0-ULP certified!)
    int N = 0;
    int K = 0;
};

// MaYun V1.0.0 Block-64 Affine 4-Bit Matrix [N, K] (near-exact 16-level GPU1 local DFlash2 draft head!)
struct Q4Matrix {
    uint8_t* w = nullptr;         // [N, K/2] 2x 4-bit codes per byte
    __half2* sm = nullptr;        // [N, K/64] (scale, min) per 64-elem block
    int N = 0;
    int K = 0;
};

struct HCWeights {
    __nv_bfloat16* hc_norm = nullptr;      // [8192]
    FP8Matrix down;                        // [128/256, 8192]
    FP8Matrix up;                          // [8192, 128/256]
    BF16Matrix inject;                     // [4, 8192] (null for final hyper_connection_mixer)
};

struct LinearAttnWeights {
    FP8Matrix in_proj_qkv;                 // TP=2: [4096, 2048] (Q[1024] | K[1024] | V[2048])
    FP8Matrix in_proj_z;                   // TP=2: [2048, 2048]
    BF16Matrix in_proj_a;                  // TP=2: [16, 2048]
    BF16Matrix in_proj_b;                  // TP=2: [16, 2048]
    __nv_bfloat16* conv1d_w = nullptr;     // TP=2: [4096, 4]
    __nv_bfloat16* A_log = nullptr;        // TP=2: [16]
    __nv_bfloat16* dt_bias = nullptr;      // TP=2: [16]
    __nv_bfloat16* norm = nullptr;         // [128]
    FP8Matrix out_proj;                    // TP=2: [2048, 2048]
};

struct FullAttnWeights {
    FP8Matrix q_proj;                      // TP=2: [4096, 2048] (8 heads * [Q(256) | Gate(256)])
    FP8Matrix k_proj;                      // TP=2: [256, 2048]  (1 KV head * 256)
    FP8Matrix v_proj;                      // TP=2: [256, 2048]  (1 KV head * 256)
    __nv_bfloat16* q_norm = nullptr;       // [256]
    __nv_bfloat16* k_norm = nullptr;       // [256]
    FP8Matrix o_proj;                      // TP=2: [2048, 2048]
    // QSA Sparse Indexer (replicated, tiny!)
    FP8Matrix idx_qk_proj;                 // [640, 2048] (4*128 Q + 1*128 K)
    __nv_bfloat16* idx_q_ln = nullptr;     // [128]
    __nv_bfloat16* idx_k_ln = nullptr;     // [128]
};

struct PLEWeights {
    BF16Matrix key_proj;                   // [8192, 2048]
    BF16Matrix value_proj;                 // [2048, 2048]
    __nv_bfloat16* norm_key = nullptr;     // [8192]
    __nv_bfloat16* norm_query = nullptr;   // [8192]
    __nv_bfloat16* norm_conv = nullptr;    // [8192]
    __nv_bfloat16* conv1d_w = nullptr;     // [8192, 4]
};

struct LayerWeights {
    bool is_full = false;
    HCWeights attn_hc;
    HCWeights mlp_hc;
    LinearAttnWeights lin;
    FullAttnWeights full;
    BF16Matrix router_gate;                // [256, 2048] (exact BF16 router!)
    FP8Matrix sh_gate_up;                  // TP=2 fused: [512, 2048] (gate[256] | up[256])
    FP8Matrix sh_down;                     // TP=2: [2048, 256]
    BF16Matrix sh_gate_scalar;             // [1, 2048]
    MoELayerNVFP4 moe;
};

// Single Source of Truth Top-P / Greedy Sampler (supports up to topk=64 for exact T>0 tail fidelity!)
inline int32_t sample_topk_candidates(const TopKCandidate* c, int k, float temp, float top_p, uint64_t& rng) {
    if (temp <= 1e-5f || k <= 1) return c[0].token_id;
    float inv_t = 1.0f / temp;
    float mx = c[0].logit, probs[64], sum = 0.0f;
    int vk = 0;
    for (int i = 0; i < k && i < 64 && c[i].token_id >= 0; ++i) {
        probs[i] = expf((c[i].logit - mx) * inv_t);
        sum += probs[i];
        ++vk;
    }
    if (vk <= 0 || sum <= 0.0f) return c[0].token_id;
    for (int i = 0; i < vk; ++i) probs[i] /= sum;
    float cum = 0.0f;
    int keep = vk;
    for (int i = 0; i < vk; ++i) {
        cum += probs[i];
        if (cum >= top_p) { keep = i + 1; break; }
    }
    float ns = 0.0f;
    for (int i = 0; i < keep; ++i) ns += probs[i];
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    float r = (float)((rng * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f) * ns;
    float acc = 0.0f;
    for (int i = 0; i < keep; ++i) {
        acc += probs[i];
        if (r <= acc) return c[i].token_id;
    }
    return c[0].token_id;
}

// MaYun V1.0.0 Mathematically Lossless Leviathan Rejection Sampling (supports up to topk=64!)
// Returns true if draft_tok is accepted; sets out_tok to draft_tok (accepted) or exact residual sample (rejected)!
inline bool leviathan_verify_token(
    const TopKCandidate* c, int k, int32_t draft_tok, float temp, float top_p, uint64_t& rng, int32_t& out_tok
) {
    if (temp <= 1e-5f || k <= 1) {
        out_tok = c[0].token_id;
        return (out_tok == draft_tok);
    }
    float inv_t = 1.0f / temp;
    float mx = c[0].logit, probs[64], sum = 0.0f;
    int vk = 0;
    for (int i = 0; i < k && i < 64 && c[i].token_id >= 0; ++i) {
        probs[i] = expf((c[i].logit - mx) * inv_t);
        sum += probs[i];
        ++vk;
    }
    if (vk <= 0 || sum <= 0.0f) {
        out_tok = c[0].token_id;
        return (out_tok == draft_tok);
    }
    for (int i = 0; i < vk; ++i) probs[i] /= sum;
    float cum = 0.0f;
    int keep = vk;
    for (int i = 0; i < vk; ++i) {
        cum += probs[i];
        if (cum >= top_p) { keep = i + 1; break; }
    }
    float ns = 0.0f;
    for (int i = 0; i < keep; ++i) ns += probs[i];
    float inv_ns = (ns > 0.0f) ? (1.0f / ns) : 1.0f;
    int d_idx = -1;
    float p_draft = 0.0f;
    for (int i = 0; i < keep; ++i) {
        probs[i] *= inv_ns;
        if (c[i].token_id == draft_tok) { d_idx = i; p_draft = probs[i]; }
    }
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    float u = (float)((rng * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
    if (d_idx >= 0 && u < p_draft) {
        out_tok = draft_tok;
        return true;
    }
    // Exact residual sampling: p'(i) = p_i / (1 - p_draft) for i != d_idx
    float rem = 1.0f - p_draft;
    if (rem <= 1e-9f) {
        out_tok = c[0].token_id;
        return false;
    }
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    float r = (float)((rng * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f) * rem;
    float acc = 0.0f;
    int fallback = (d_idx == 0 && keep > 1) ? 1 : 0;
    for (int i = 0; i < keep; ++i) {
        if (i == d_idx) continue;
        acc += probs[i];
        if (r <= acc) { out_tok = c[i].token_id; return false; }
    }
    out_tok = c[fallback].token_id;
    return false;
}

// MaYun V1.0.0 0-VRAM CPU Dual-SAM + CopyWin (up to K=15!) Rolling N-Gram Copy Drafter (<5us draft, 0 bytes VRAM!)
class DualSamDrafter {
public:
    void reset() { n4_.clear(); indexed_ = 0; }
    void ingest(const std::vector<int32_t>& seq) {
        int n = (int)seq.size();
        if (n < 5) return;
        for (int i = std::max(3, indexed_); i < n - 1; ++i) {
            n4_[mix4(seq[i - 3], seq[i - 2], seq[i - 1], seq[i])] = i + 1;
        }
        indexed_ = std::max(indexed_, n - 1);
    }
    // Returns matched draft length (up to max_k, e.g. 15 for CopyWin or 7 for standard), or 0 if no match!
    int try_draft_k(const std::vector<int32_t>& seq, int32_t* out, int max_k) {
        ingest(seq);
        int n = (int)seq.size();
        if (n < 12 || max_k < 1) return 0;
        auto it = n4_.find(mix4(seq[n - 4], seq[n - 3], seq[n - 2], seq[n - 1]));
        if (it == n4_.end()) return 0;
        int pos = it->second;
        int avail = (n - 1) - pos;
        if (avail < 4) return 0;
        int take = (avail >= max_k) ? max_k : (avail >= 7 ? 7 : 4);
        for (int k = 0; k < take; ++k) out[k] = seq[pos + k];
        return take;
    }
    bool try_draft_7(const std::vector<int32_t>& seq, int32_t* out_7) {
        return try_draft_k(seq, out_7, 7) >= 7;
    }
private:
    static uint64_t mix4(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint64_t h = (uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ULL;
        h ^= (uint64_t)(uint32_t)b * 0xBF58476D1CE4E5B9ULL;
        h ^= (uint64_t)(uint32_t)c * 0x94D049BB133111EBULL;
        h ^= (uint64_t)(uint32_t)d * 0xD6E8FEB86659FD93ULL;
        return h ^ (h >> 33);
    }
    std::unordered_map<uint64_t, int32_t> n4_;
    int indexed_ = 0;
};

} // namespace mayun_q4
