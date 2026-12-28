#pragma once
#include "qwen4_types.h"
#include "qwen4_kernels.cuh"
#include "mayun_safetensors.h"
#include <string>
#include <vector>

namespace mayun_q4 {

// =========================================================================
// MaYun V1.0.0 — 100% Original DFlash2 Parallel Block-Diffusion Drafter
//   - Loads RadixArk/Qwen4-35B-A3B-Dflash2 (5 layers, 754 MiB) on GPU 1
//   - Zero PCIe AllReduce during drafting (~1.1 ms for 5 layers, M=8!)
//   - Reuses target model's embed_tokens + TP=2 Vocab-Parallel lm_head
//   - Exact DFlashGroupedConv (2-tap dynamic conv) + Bidirectional Block-8
//     Sliding-Window (2048) GQA + Bilinear CandidateSelector Viterbi DP!
// =========================================================================
class DFlash2Drafter {
public:
    static constexpr int NUM_LAYERS = 5;
    static constexpr int BLOCK_SIZE = 8;
    static constexpr int HIDDEN = 2048;
    static constexpr int INTER = 6144;
    static constexpr int NQH = 16;
    static constexpr int NKVH = 2;
    static constexpr int HEAD_DIM = 128;
    static constexpr int SLIDING_WIN = 2048;
    static constexpr int MAX_DF2_SLOTS = 8;
    static constexpr int SEL_RANK = 256;
    static constexpr int SEL_TOPK = 16;
    static constexpr int MASK_TOKEN_ID = 248077;
    static constexpr int TARGET_LAYERS[5] = {19, 23, 27, 31, 35};

    DFlash2Drafter() = default;
    ~DFlash2Drafter();

    bool load(const std::string& dir, int gpu_id, Bf16GemmContext* gemm, cudaStream_t stream);
    bool is_loaded() const { return loaded_; }

    // Reset sliding-window KV cache for a slot
    void reset(int slot_id = 0);
    void clear_slot_kv(int slot_id, cudaStream_t stream);

    // MaYun V1.0.0 Save/Restore 5-Layer Sliding-Window KV Ring for Prefix Cache (<= 10 MiB on GPU 1, 0 blind drafts!)
    static size_t slot_kv_bytes(int prefix_len) {
        int win = std::min(prefix_len, SLIDING_WIN);
        return (size_t)NUM_LAYERS * 2ULL * (size_t)win * NKVH * HEAD_DIM * 2ULL;
    }
    void save_slot_kv(int slot_id, int prefix_len, uint8_t* h_dst_pin, cudaStream_t stream) const;
    void restore_slot_kv(int slot_id, int prefix_len, const uint8_t* h_src_pin, cudaStream_t stream);

    // Append K new target hidden states (tapped from layers [19,23,27,31,35], shape [K, 10240] BF16 on gpu_id)
    // starting at token position `start_pos` into slot `slot_id`'s 5-layer sliding-window Draft KV cache!
    void append_target_hidden(const __nv_bfloat16* d_taps_10240, int K, int start_pos, cudaStream_t stream, int slot_id = 0);

    // Run 5-layer parallel block-diffusion forward on `d_block_emb` ([8, 2048] BF16 on gpu_id)
    // at RoPE positions `[ctx_len .. ctx_len + 7]` using slot `slot_id`'s KV cache.
    // Output: `d_final_h` ([8, 2048] BF16 on gpu_id, post-norm -> ready for lm_head!).
    void draft_forward(const __nv_bfloat16* d_block_emb, int ctx_len, cudaStream_t stream, int slot_id = 0);

    // MaYun V1.0.0 1-Pass Batched Block-Diffusion Forward across S sessions (1x weight read instead of Sx -> 7x faster!)
    // Input: d_block_embs_S8 ([S*8, 2048] BF16 on gpu_id). Output: final_hidden() ([S*8, 2048] BF16)!
    void draft_forward_batch(
        const __nv_bfloat16* d_block_embs_S8, int S,
        const int32_t* h_sids, const int32_t* h_ctx_lens, cudaStream_t stream
    );

    // MaYun V1.0.0 1-Pass Batched Target-Hidden Append across S sessions (1x weight read, 0 tap copies -> 7x faster!)
    // Input: d_taps_SL ([S*L, 10240] BF16 on gpu_id). Scatters t < h_nc[s] for each session s!
    void append_target_hidden_batch(
        const __nv_bfloat16* d_taps_SL, int S, int L,
        const int32_t* h_sids, const int32_t* h_pos0, const int32_t* h_nc, cudaStream_t stream
    );

    const __nv_bfloat16* final_hidden() const { return d_h_out_; }

    // Run Bilinear CandidateSelector Viterbi DP over top-16 candidates of positions 1..7 -> 7 draft token IDs!
    // `top16_merged`: [7 * 16] TopKCandidate on host (from TP=2 lm_head for block positions 1..7)
    void select_candidates(
        int32_t anchor_token,
        const TopKCandidate* top16_merged,
        int32_t* out_draft_7,
        cudaStream_t stream
    );

    int conv_mode_ = 0; // 0=DFlash2 exact inner grouped dynamic conv
    int sel_mode_  = 0; // 0=fast argmax (default), 1=bilinear CandidateSelector (1/sqrt(rank) scaled)

    void clear_graph();

private:
    struct DraftLayer {
        __nv_bfloat16* input_ln = nullptr;
        __nv_bfloat16* post_ln  = nullptr;
        FP8Matrix q_proj, k_proj, v_proj, o_proj;
        __nv_bfloat16* q_norm = nullptr;
        __nv_bfloat16* k_norm = nullptr;
        FP8Matrix gate_proj, up_proj, down_proj;
        __nv_bfloat16* attn_conv_base = nullptr; // [2, 2, 2048]
        FP8Matrix      attn_conv_proj;           // [512, 2048]
        __nv_bfloat16* mlp_conv_base  = nullptr; // [2, 2, 2048]
        FP8Matrix      mlp_conv_proj;            // [512, 2048]
    };

    bool loaded_ = false;
    int gpu_ = 1;
    int ctx_len_[MAX_DF2_SLOTS] = {};
    Bf16GemmContext* gemm_ = nullptr;
    cudaGraphExec_t draft_graph_[MAX_DF2_SLOTS] = {};
    const __nv_bfloat16* draft_graph_src_[MAX_DF2_SLOTS] = {};
    cudaGraphExec_t append_graph_[MAX_DF2_SLOTS][17] = {};
    const __nv_bfloat16* append_graph_src_[MAX_DF2_SLOTS][17] = {};
    cudaGraphExec_t draft_batch_graph_[MAX_DF2_SLOTS + 1] = {};
    const __nv_bfloat16* draft_batch_src_[MAX_DF2_SLOTS + 1] = {};
    cudaGraphExec_t append_batch_graph_[MAX_DF2_SLOTS + 1][9] = {};
    const __nv_bfloat16* append_batch_src_[MAX_DF2_SLOTS + 1][9] = {};
    int32_t* d_ctx_len_ = nullptr;
    int32_t* h_ctx_len_pin_ = nullptr;
    int32_t* d_append_pos_ = nullptr;
    int32_t* h_append_pos_pin_ = nullptr;
    int32_t* d_b_sids_ = nullptr;
    int32_t* d_b_ctx_  = nullptr;
    int32_t* d_b_pos0_ = nullptr;
    int32_t* d_b_nc_   = nullptr;
    int32_t* h_b_sids_ = nullptr;
    int32_t* h_b_ctx_  = nullptr;
    int32_t* h_b_pos0_ = nullptr;
    int32_t* h_b_nc_   = nullptr;

    void run_draft_layers(const __nv_bfloat16* d_block_emb, int slot_id, cudaStream_t stream);
    void run_draft_layers_batch(const __nv_bfloat16* d_block_embs_S8, int S, cudaStream_t stream);
    void run_append_chunk(const __nv_bfloat16* d_taps_10240, int chunk, const int32_t* d_start_pos, int slot_id, cudaStream_t stream);
    void run_append_batch(const __nv_bfloat16* d_taps_SL, int S, int L, cudaStream_t stream);

    FP8Matrix fc_;                          // [2048, 10240] FP8!
    __nv_bfloat16* hidden_norm_ = nullptr;  // [2048]
    __nv_bfloat16* final_norm_  = nullptr;  // [2048]
    DraftLayer layers_[NUM_LAYERS];

    // CandidateSelector weights
    BF16Matrix sel_h_proj_;                 // [256, 2048]
    __nv_bfloat16* sel_pred_cb_ = nullptr;  // [248320, 256]
    __nv_bfloat16* sel_succ_cb_ = nullptr;  // [248320, 256]

    // 5-Layer Sliding-Window (2048) KV Cache (10 MiB total!)
    __nv_bfloat16* k_cache_[NUM_LAYERS] = {};
    __nv_bfloat16* v_cache_[NUM_LAYERS] = {};

    // Scratch buffers (all tiny, < 8 MiB total!)
    static constexpr int MAX_APPEND_K = 512;
    __nv_bfloat16* d_tgt_proj_  = nullptr;  // [MAX_APPEND_K, 2048]
    __nv_bfloat16* d_tgt_norm_  = nullptr;  // [MAX_APPEND_K, 2048]
    __nv_bfloat16* d_tgt_k_     = nullptr;  // [MAX_APPEND_K, 256]
    __nv_bfloat16* d_tgt_v_     = nullptr;  // [MAX_APPEND_K, 256]

    __nv_bfloat16* d_h_         = nullptr;  // [8, 2048]
    __nv_bfloat16* d_h_norm_    = nullptr;  // [8, 2048]
    __nv_bfloat16* d_h_in_      = nullptr;  // [8, 2048]
    __nv_bfloat16* d_h_sub_     = nullptr;  // [8, 2048]
    __nv_bfloat16* d_h_out_     = nullptr;  // [8, 2048] (post final_norm)
    __nv_bfloat16* d_conv_k_    = nullptr;  // [8, 512]
    __nv_bfloat16* d_q_         = nullptr;  // [8, 2048]
    __nv_bfloat16* d_k_blk_     = nullptr;  // [8, 256]
    __nv_bfloat16* d_v_blk_     = nullptr;  // [8, 256]
    __nv_bfloat16* d_attn_o_    = nullptr;  // [8, 2048]
    __nv_bfloat16* d_mlp_g_     = nullptr;  // [8, 6144]
    __nv_bfloat16* d_mlp_u_     = nullptr;  // [8, 6144]
    __nv_bfloat16* d_sel_h_     = nullptr;  // [7, 256]
    int32_t*       d_cand_ids_  = nullptr;  // [7, 16]
    float*         d_cand_log_  = nullptr;  // [7, 16]
    int32_t*       d_draft_out_ = nullptr;  // [7]
    int32_t*       h_draft_pin_ = nullptr;  // [7] pinned
    int32_t*       h_cids_pin_  = nullptr;  // [7, 16] pinned
    float*         h_clog_pin_  = nullptr;  // [7, 16] pinned
};

} // namespace mayun_q4
