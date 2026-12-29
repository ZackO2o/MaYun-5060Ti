#pragma once
#include "qwen4_types.h"
#include "qwen4_kernels.cuh"
#include "qwen4_dflash2.h"
#include "mayun_safetensors.h"
#include <vector>
#include <string>
#include <memory>
#include <unordered_map>
#include <functional>
#include <thread>
#include <mutex>
#include <condition_variable>

namespace mayun_q4 {

// =========================================================================
// MaYun V1.0.0 — 100% Original TP=2 Qwen4-35B-A3B Blackwell NVFP4/BF16 Engine
//   - 2 x RTX 5060 Ti 16GB (TP=2): ~11.8 GiB GPU0 / ~10.9 GiB GPU1 weights!
//   - 20.5B FP8 PLE N-Gram Table: 100% Host-RAM Pinned UVA (0.00 GiB VRAM!)
//   - 30 Gated DeltaNet Layers (On-Chip FP32 State) + 10 QSA Full Attn Layers
//   - 40 MoE Layers: 256 NVFP4 Experts (Top-8, Fused sm_120a) + BF16 Shared Expert
//   - 1M Official Context (128K GDDR7 Hot + 896K Host-UVA) + 128K SAM + SpecMem
// =========================================================================
class Qwen4Engine {
public:
    Qwen4Engine();
    ~Qwen4Engine();

    bool load_model(const std::string& model_dir, int max_slots = 16, int max_context = 1048576);
    const Qwen4Config& config() const { return cfg_; }
    int gpu_kv_cap() const { return kv_[0].gpu_cap; }
    int max_slots() const { return max_slots_; }
    int max_chunk_M() const { return max_chunk_M_; }

    void configure_slot(int slot_id, int kv_base, int kv_cap);
    void reset_slot_state(int slot_id); // Zeroes GDN SSM + Conv + PLE history for a new prompt!

    struct VisualSplice {
        int start_token_idx = 0;
        int num_tokens = 0;
        int merged_h = 0;
        int merged_w = 0;
        const __nv_bfloat16* embeds = nullptr; // [num_tokens * 2048] BF16
    };

    // MaYun V1.0.0 Chunked-Prefill Interleaving Step: processes full_tokens[chunk_off .. chunk_off + chunk_len)
    // with exact cross-chunk PLE 3-gram context, optional smart yield on new arrivals, visual splicing + 3D MRoPE, and optional last-token logits!
    std::vector<TopKCandidate> prefill_chunk_seq(
        int slot_id, const std::vector<int32_t>& full_tokens, int chunk_off, int chunk_len,
        int topk = 8, bool compute_last_logits = true,
        std::vector<float>* out_prompt_logprobs = nullptr,
        std::function<bool()> should_yield = nullptr,
        int* out_done = nullptr,
        const std::vector<VisualSplice>* visual_splices = nullptr
    );

    // 100% Original MaYun P0: Multi-Sequence Packed TBO Prefill (packs K concurrent prompts into 2 FP8-wire TBO micro-batches!)
    struct PackedPrefillSeg {
        int slot_id = 0;
        const std::vector<int32_t>* tokens = nullptr;
        int off = 0;       // start offset inside *tokens
        int len = 0;       // number of tokens packed in this batch
        int tok_off = 0;   // internal row offset inside its micro-batch (filled by engine)
        bool want_lm = false; // true iff this segment reaches the end of its prompt and needs first-token logits
    };
    // Returns concatenated top-K candidates [W * topk] for all segments with want_lm==true (segs0 in order, then segs1 in order).
    std::vector<TopKCandidate> prefill_packed_batch(
        std::vector<PackedPrefillSeg>& segs0,
        std::vector<PackedPrefillSeg>& segs1,
        int topk = 8
    );

    // MaYun V1.0.0 Single-Step Hybrid CopyWin(K<=15) + Survival-K DFlash2 Speculative Round
    bool dflash2_ready() const { return dflash_enabled_ && dflash2_.is_loaded(); }
    bool dflash_stats_enabled() const { return dflash_stats_; }
    static constexpr int MAX_SPEC_SLOTS = 8;
    static constexpr int MAX_SPEC_M     = 16;
    static constexpr int MAX_BATCH_R    = 64;

    int step_dflash2_single(
        int slot_id, std::vector<int32_t>& full_seq, int32_t cur_tok, int pos,
        float temperature, float top_p, uint64_t& rng,
        DualSamDrafter* sam_drafter,
        int32_t* out_committed_16, double* ema_acc_inout = nullptr,
        double* out_ms_draft = nullptr, double* out_ms_verify = nullptr, double* out_ms_rb = nullptr,
        int* out_verify_M = nullptr, int max_draft_rem = 15
    );

    // MaYun V1.0.0 All-Slot Multi-User Batched Speculative Decoding (S=1..8 simultaneous users!)
    struct BatchSpecItem {
        int slot_id = 0;
        std::vector<int32_t>* full_seq = nullptr;
        int32_t cur_tok = 0;
        int pos = 0;
        float temperature = 0.0f;
        float top_p = 0.95f;
        uint64_t* rng = nullptr;
        DualSamDrafter* sam = nullptr;
        int32_t out_committed[8] = {};
        int n_commit = 0;
    };
    void step_dflash2_batch(std::vector<BatchSpecItem*>& items);

    // MaYun V1.0.0 Hybrid Radix Prefix Cache (10L FP8 QSA KV + 30L GDN FP32 SSM/Conv + 1L PLE + Vision Stamps in Host RAM!)
    int  prefix_cache_restore(
        int slot_id, const std::string& cache_salt, const std::vector<int32_t>& tokens,
        const std::vector<std::pair<int, uint64_t>>* img_stamps = nullptr
    );
    void prefix_cache_store(
        int slot_id, const std::string& cache_salt, const std::vector<int32_t>& tokens, int prefix_len,
        const std::vector<std::pair<int, uint64_t>>* img_stamps = nullptr
    );
    size_t evict_prefix_cache_to_bytes(size_t target_bytes);

    // Single-sequence forward for M <= 32 (CUDA-Graphed for M=1 decode & SAM verify!)
    std::vector<TopKCandidate> forward_single_seq(
        int slot_id, const std::vector<int32_t>& tokens, int start_pos, int topk = 8,
        const std::vector<int32_t>* full_history_for_ple = nullptr
    );

    // Batched decode (C=2..16 simultaneous users!)
    std::vector<TopKCandidate> decode_batch(
        const std::vector<int>& slot_ids,
        const std::vector<int32_t>& tokens,
        const std::vector<int32_t>& positions,
        const std::vector<std::pair<int32_t, int32_t>>& prev2_tokens, // (tok[t-2], tok[t-1]) for PLE 3-gram!
        int topk = 8
    );

    struct GenStats {
        int tokens_generated = 0;
        double total_ms = 0.0;
        double tok_per_sec = 0.0;
    };

    std::vector<int32_t> generate_single(
        int slot_id,
        const std::vector<int32_t>& prompt,
        int32_t first_token,
        int max_new_tokens,
        float temperature,
        float top_p,
        GenStats* stats = nullptr,
        std::function<bool(int32_t)> on_token = nullptr,
        bool ignore_eos = false
    );

    void set_ple_enabled(bool e) { ple_loaded_ = (e && h_ple_fp8_table_ != nullptr); }
    bool ple_enabled() const { return ple_loaded_; }
    void set_dflash_cfg(int tap, int conv, int sel, bool en) {
        dflash_tap_mode_ = tap; dflash2_.conv_mode_ = conv; dflash2_.sel_mode_ = sel; dflash_enabled_ = en;
        dflash2_.clear_graph();
        clear_graph_cache();
    }
    void clear_graph_cache() {
        for (int g = 0; g < 2; ++g) {
            cudaSetDevice(g);
            cudaDeviceSynchronize();
            for (auto& kv : graph_cache_[g]) if (kv.second) cudaGraphExecDestroy(kv.second);
            graph_cache_[g].clear();
        }
    }

    // Calibrated architecture constants (verified dynamically from loaded weight distributions!)
    float hc_norm_offset_ = 1.0f;
    float qk_norm_offset_ = 1.0f;
    float gdn_norm_offset_ = 0.0f;
    float ple_norm_offset_ = 1.0f;
    float hc_input_scale_ = 0.25f;   // norm(x) / hc_count before W_down & W_inject
    float hc_collapse_scale_ = 0.25f; // .mean(dim=-2) across 4 streams
    float hc_inject_scale_ = 2.0f;    // 2 * sigmoid(W_inject @ norm(x) / n)
    bool  hc_full_norm_ = false;      // false=4x2048 grouped RMSNorm, true=1x8192 full RMSNorm
    float ple_weight_scale_ = 1.0f;

private:
    Qwen4Config cfg_;
    int max_slots_ = 16;
    int max_ctx_ = 1048576;
    int max_chunk_M_ = 512;

    // TP=2 sharded dims
    int n_k_loc_ = 8;
    int n_v_loc_ = 16;
    int qkv_lin_loc_ = 4096;   // 8*128 + 8*128 + 16*128
    int nqh_full_loc_ = 8;
    int moe_I_loc_ = 256;      // 512 / 2
    int sh_I_loc_ = 256;       // 512 / 2
    static constexpr int VOCAB_SPLIT = 124160; // 248320 / 2 exact!

    cudaStream_t comp_stream_[2] = {nullptr, nullptr};
    cudaStream_t comm_stream_[2] = {nullptr, nullptr}; // Dedicated D2H DMA Copy-Engine stream
    cudaStream_t h2d_stream_[2]  = {nullptr, nullptr}; // Dedicated H2D DMA Copy-Engine stream (Full-Duplex PCIe!)
    std::unique_ptr<Bf16GemmContext> gemm_[2];
    GdnWyWorkspace gdn_wy_[2];                         // MaYun V1.0.0 WY-TC GDN scratch (~9.4 MiB/GPU)

    // Weights
    __nv_bfloat16* h_embed_w_uva_ = nullptr; // [248320, 2048] Pinned Host-UVA (0.00 GiB VRAM! Direct read by GPU0 & GPU1!)
    std::vector<LayerWeights> layers_[2];    // 40 layers per GPU
    PLEWeights ple_w_[2];                    // Layer 1 PLE weights
    HCWeights final_hc_mixer_[2];            // Final hyper_connection_mixer
    BF16Matrix lm_head_w_[2];                // Vocab-parallel [124160, 2048] exact BF16 per GPU
    Q2Matrix   lm_head_q2_[2];               // Block-64 Q2 screening table (75.7 MiB/GPU -> 6.4x faster 0-miss!)
    Q4Matrix   df2_lm_q4_gpu1_;              // GPU1-local full 248K Q4 draft head (273 MiB, near-exact, ZERO PCIe sync!)
    bool       exact_lm_head_only_ = false;  // Set MAYUN_EXACT_LM_HEAD=1 to bypass Q2 screen for A/B testing

    // Host-RAM Pinned 20.5B FP8 PLE N-Gram Table (19.07 GiB in System RAM, 0.00 GiB VRAM!)
    uint8_t* h_ple_fp8_table_ = nullptr;    // [160003584, 128] E4M3FN
    int64_t ple_multipliers_[3] = {0, 0, 0};
    int64_t ple_head_primes_[16] = {};
    int64_t ple_head_offsets_[16] = {};
    bool ple_loaded_ = false;

    // Host-side PLE lookup staging buffer -> H2D to both GPUs (double-buffered [mb][gpu] for TBO!)
    __nv_bfloat16* h_ple_gather_pin_[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}}; // [mb][gpu] -> [max_chunk_M_, 2048]

    // Per-GPU KV Cache (10 Full-Attn Layers, FP8 E4M3FN + Per-Row Scale = 256K GDDR7 Hot + 768K Host-UVA!)
    struct GpuState {
        int gpu_cap = 0;
        int ext_cap = 0;
        std::vector<uint8_t*> k_cache;           // 10 * [gpu_cap, 256] E4M3FN
        std::vector<uint8_t*> v_cache;           // 10 * [gpu_cap, 256] E4M3FN
        std::vector<float*>   k_scale;           // 10 * [gpu_cap] FP32
        std::vector<float*>   v_scale;           // 10 * [gpu_cap] FP32
        std::vector<uint8_t*> k_uva;             // 10 * [ext_cap, 256] (Host-RAM UVA up to 1M!)
        std::vector<uint8_t*> v_uva;             // 10 * [ext_cap, 256]
        std::vector<float*>   k_scale_uva;       // 10 * [ext_cap] FP32
        std::vector<float*>   v_scale_uva;       // 10 * [ext_cap] FP32
        std::vector<__nv_bfloat16*> k_idx_blk;     // 10 * [gpu_cap/4, 128] QSA compressed K blocks
        std::vector<__nv_bfloat16*> k_idx_blk_uva; // 10 * [ext_cap/4, 128] Host-UVA QSA K blocks
        std::vector<__nv_bfloat16*> k_idx_tail;    // 10 * [max_slots, 4, 128] raw 4-token accumulator tail
        std::vector<float*> gdn_ssm;             // 30 * [max_slots, 16, 128, 128] FP32
        std::vector<__nv_bfloat16*> gdn_conv;    // 30 * [max_slots, 3, 4096] BF16
        __nv_bfloat16* ple_hist = nullptr;       // [max_slots, 9, 8192] BF16
    } kv_[2];

    struct SlotInfo {
        int kv_base = 0;
        int kv_cap = 0;
        int seq_len = 0;
        int rope_delta = 0; // Multimodal 3D MRoPE offset for post-prompt decode (0 for text-only!)
    };
    std::vector<SlotInfo> slots_;

    // Per-GPU Scratch Buffers
    struct GpuScratch {
        __nv_bfloat16* d_hc_state = nullptr;   // [max_M, 8192]
        __nv_bfloat16* d_hc_normed = nullptr;  // [max_M, 8192]
        __nv_bfloat16* d_hc_low = nullptr;     // [max_M, 256]
        __nv_bfloat16* d_hc_up = nullptr;      // [max_M, 8192]
        __nv_bfloat16* d_hc_inj = nullptr;     // [max_M, 4]
        __nv_bfloat16* d_x_in = nullptr;       // [max_M, 2048]
        __nv_bfloat16* d_y_out = nullptr;      // [max_M, 2048]
        __nv_bfloat16* d_dma_tmp = nullptr;    // [max_M, 2048]

        // PLE scratch
        __nv_bfloat16* d_ple_emb = nullptr;    // [max_M, 2048]
        __nv_bfloat16* d_ple_k = nullptr;      // [max_M, 8192]
        __nv_bfloat16* d_ple_kn = nullptr;     // [max_M, 8192]
        __nv_bfloat16* d_ple_qn = nullptr;     // [max_M, 8192]
        __nv_bfloat16* d_ple_v = nullptr;      // [max_M, 2048]
        __nv_bfloat16* d_ple_u = nullptr;      // [max_M, 8192]
        __nv_bfloat16* d_ple_c = nullptr;      // [max_M, 8192]

        // GDN / QSA scratch
        __nv_bfloat16* d_qkv_raw = nullptr;    // [max_M, 4096]
        __nv_bfloat16* d_qkv_conv = nullptr;   // [max_M, 4096]
        __nv_bfloat16* d_z = nullptr;          // [max_M, 2048]
        __nv_bfloat16* d_a = nullptr;          // [max_M, 16]
        __nv_bfloat16* d_b = nullptr;          // [max_M, 16]
        __nv_bfloat16* d_attn_o = nullptr;     // [max_M, 2048]
        __nv_bfloat16* d_q_full = nullptr;     // [max_M, 2048]
        __nv_bfloat16* d_gate_full = nullptr;  // [max_M, 2048]
        __nv_bfloat16* d_k_full = nullptr;     // [max_M, 256]
        __nv_bfloat16* d_v_full = nullptr;     // [max_M, 256]
        __nv_bfloat16* d_idx_qk = nullptr;     // [max_M, 640] (4*128 Q_idx | 1*128 K_idx_raw)
        __nv_bfloat16* d_idx_q = nullptr;      // [max_M, 4, 128]
        int32_t*       d_idx_sel = nullptr;    // [max_M, 512] selected top-512 block IDs

        // MoE scratch
        float*         d_router_logits = nullptr; // [max_M, 256]
        int32_t*       d_exp_ids = nullptr;       // [max_M, 8]
        float*         d_exp_w = nullptr;         // [max_M, 8]
        __nv_bfloat16* d_moe_act = nullptr;       // [max_M, 8, 256]
        __nv_bfloat16* d_sh_gu = nullptr;         // [max_M, 512]
        __nv_bfloat16* d_sh_act = nullptr;        // [max_M, 256]
        __nv_bfloat16* d_sh_gate = nullptr;       // [max_M, 1]
        __nv_bfloat16* d_sh_out = nullptr;        // [max_M, 2048]

        // Grouped 1-Launch-Per-Layer NVFP4 Prefill MoE scratch (~38 MiB/GPU total!)
        __nv_bfloat16* d_moe_x_sorted = nullptr;  // [max_M * 8, 2048] (16 MiB)
        __nv_bfloat16* d_moe_act_sorted = nullptr;// [max_M * 8, 256]  (2 MiB)
        __nv_bfloat16* d_moe_y_sorted = nullptr;  // [max_M * 8, 2048] (16 MiB)
        int32_t*       d_moe_src_tok = nullptr;   // [max_M * 8]
        int32_t*       d_moe_tok_pairs = nullptr; // [max_M * 8] deterministic inverse map (m,k)->pair_idx
        MoETile*       d_moe_tiles = nullptr;     // [max_M * 8]
        int32_t*       d_moe_num_tiles = nullptr; // [1] on-GPU tile count (ZERO CPU sync!)

        // LM-Head & Metadata
        __nv_bfloat16* d_lm_logits = nullptr;     // [max_M_lm, 124160]
        TopKCandidate* d_lm_block = nullptr;      // [max_M_lm, 128, 16]
        TopKCandidate* d_lm_final = nullptr;      // [max_M_lm, 16]
        int32_t*       d_lm_cand_ids = nullptr;   // [max_M_lm, 512] 2-stage Q2 screen candidates
        TopKCandidate* d_lm_cand_sc  = nullptr;   // [max_M_lm, 512] 2-stage exact BF16 rescores
        int32_t*       d_pos = nullptr;           // [max_M]
        int32_t*       d_mrope_pos = nullptr;     // [max_M * 3] Interleaved 3D MRoPE (t, h, w)
        int32_t*       d_kv_write = nullptr;      // [max_M]
        int32_t*       d_kv_base = nullptr;       // [max_M]
        int32_t*       d_slot_ids = nullptr;      // [max_M]
    } sc_[2];

    // Pinned host buffers for UVA AllReduce / Metadata / LM TopK (zero hot-path malloc!)
    int32_t* d_tok_ids_[2] = {nullptr, nullptr}; // Per-GPU token IDs for parallel Host-UVA embed!
    int32_t* d_df2_ids_gpu1_ = nullptr;          // [8] on GPU 1
    int32_t* d_df2_out_gpu1_ = nullptr;          // [7] argmax draft tokens on GPU 1
    int32_t* h_df2_out_pin_  = nullptr;          // [7] pinned host
    TopKCandidate* d_df2_blk_gpu1_ = nullptr;    // [7, 128] on GPU 1
    __nv_bfloat16* h_bcast_buf_ = nullptr;     // [64, 8192] UVA small-M broadcast
    __nv_bfloat16* h_bcast_dma_pin_ = nullptr; // [max_chunk_M_, 8192] pinned prefill broadcast (zero WA!)
    cudaEvent_t    ev_bcast_d2h_ = nullptr;
    cudaEvent_t    ev_bcast_h2d_ = nullptr;
    int32_t*       h_meta_toks_ = nullptr;     // [max_chunk_M_ * 2] pinned
    int32_t*       h_meta_pos_  = nullptr;     // [max_chunk_M_ * 2] pinned
    int32_t*       h_meta_mrope_ = nullptr;    // [max_chunk_M_ * 2 * 3] pinned 3D MRoPE (t, h, w)
    int32_t*       h_meta_kvw_  = nullptr;     // [max_chunk_M_ * 2] pinned
    int32_t*       h_meta_kvb_  = nullptr;     // [max_chunk_M_] pinned
    int32_t*       h_meta_sids_ = nullptr;     // [max_chunk_M_] pinned
    __nv_bfloat16* h_ar_buf_[2] = {nullptr, nullptr}; // [64, 2048]
    __nv_bfloat16* h_dma_buf_[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}}; // double-buffered [mb/parity][gpu]
    cudaEvent_t    ev_d2h_[4][2] = {};
    cudaEvent_t    ev_h2d_[4][2] = {};
    cudaEvent_t    ev_comp_ready_[4][2] = {};
    cudaEvent_t    ev_ar_done_[4][2]    = {};
    cudaEvent_t    ev_idx_done_[2][2]   = {};
    cudaEvent_t    ev_idx_read_[2][2]   = {};
    cudaEvent_t    ev_ple_h2d_[2]       = {nullptr, nullptr};
    cudaEvent_t    ev_emb_h2d_[2]       = {nullptr, nullptr};
    int            dma_ar_step_ = 0;

    // TBO Second Micro-Batch Slot (~14 MiB/GPU!) for 100% PCIe AllReduce Overlap in Prefill!
    struct TboSlot {
        __nv_bfloat16* hc_state[2] = {nullptr, nullptr};
        __nv_bfloat16* hc_inj[2]   = {nullptr, nullptr};
        __nv_bfloat16* y_out[2]    = {nullptr, nullptr};
        __nv_bfloat16* dma_tmp[2]  = {nullptr, nullptr};
        uint8_t*       wire_out[2] = {nullptr, nullptr}; // [max_M, 2064] Per-Row FP8 wire!
        uint8_t*       wire_in[2]  = {nullptr, nullptr}; // [max_M, 2064] Per-Row FP8 wire!
        __nv_bfloat16* ple_emb[2]  = {nullptr, nullptr};
        int32_t*       pos[2]      = {nullptr, nullptr};
        int32_t*       mrope_pos[2]= {nullptr, nullptr};
        int32_t*       kv_write[2] = {nullptr, nullptr};
    } tbo_[2];
    bool           active_mrope_[2] = {false, false};
    __nv_bfloat16* d_dflash_taps_mb_[2] = {nullptr, nullptr};
    volatile uint32_t* h_ar_flag_[2] = {nullptr, nullptr};
    uint32_t* d_ar_step_[2] = {nullptr, nullptr};
    TopKCandidate* h_lm_final_[2] = {nullptr, nullptr};
    ShardLseResult* d_lse_out_[2] = {nullptr, nullptr};
    ShardLseResult* h_lse_out_[2] = {nullptr, nullptr};
    int32_t*        d_lse_tgt_[2] = {nullptr, nullptr};
    int32_t*        h_lse_tgt_[2] = {nullptr, nullptr};

    // CUDA Graph cache (for M=1 single-seq decode, M=8 DFlash2 verify & B=2..16 batched decode!)
    std::unordered_map<uint64_t, cudaGraphExec_t> graph_cache_[2];

    // MaYun V1.0.0 DFlash2 Parallel Block-Diffusion Speculative Drafter (GPU 1, 754 MiB, ZERO-LOSS!)
    DFlash2Drafter dflash2_;
    bool dflash_enabled_ = true;
    int dflash_tap_mode_ = 3; // 0=hc_mean, 1=hc_sum, 2=stream0, 3=next_x_in (best!), 4=cur_x_in
    bool dflash_stats_ = false;
    __nv_bfloat16* d_dflash_taps_gpu1_ = nullptr; // [max_M, 10240] on GPU 1
    __nv_bfloat16* d_df2_emb_gpu1_ = nullptr;     // [MAX_SPEC_SLOTS * 8, 2048] on GPU 1
    __nv_bfloat16* d_df2_mask_emb_gpu1_ = nullptr;// [2048] GPU-1 cached MASK embedding (eliminates 7x Host-UVA PCIe reads!)
    __nv_bfloat16* h_df2_xfer_pin_ = nullptr;     // [MAX_BATCH_R, 2048] pinned host for fast GPU0<->GPU1 xfer
    bool           use_uva_fp8_ar_ = false;       // Exact BF16 wire default (0-ULP bit-exact & faster on M=1..8!)
    bool           use_adaptive_k_ = true;        // MaYun V1.0.0 Survival-Probability Dynamic M=3/5/8 + CopyWin M=16
    bool           use_local_df2_q4_ = false;     // Optional GPU-1 local Q4 draft head (TP2 2-Stage Q2+BF16 is 2x faster & exact!)
    bool           smart_precision_ = true;       // MaYun V1.0.0 SmartPrecision: W4A16 BF16-act protection on L0,L1,L38,L39
    int            slot_ssm_parity_[16] = {};     // Per-slot Ping-Pong GDN SSM parity (0=kv, 1=bank1)

    // Unified All-Slot (0..7) Ping-Pong State Snapshot & Fast Exact Rollback Buffers
    // Slot 0 slice aliases directly for single-seq M<=16; slots 0..7 serve batched spec R<=32!
    struct Slot0Snap {
        std::vector<float*>         gdn_ssm;      // 30 * [MAX_SPEC_SLOTS, 16, 128, 128] FP32 (Ping-Pong bank 1!)
        std::vector<__nv_bfloat16*> gdn_conv;     // 30 * [MAX_SPEC_SLOTS, 3, 4096] BF16
        __nv_bfloat16*              ple_hist = nullptr; // [MAX_SPEC_SLOTS, 9, 8192]
        std::vector<__nv_bfloat16*> k_idx_tail;   // 10 * [MAX_SPEC_SLOTS, 4, 128]
        std::vector<__nv_bfloat16*> rec_qkv_raw;  // 30 * [MAX_BATCH_R, 4096]
        std::vector<__nv_bfloat16*> rec_qkv_conv; // 30 * [MAX_BATCH_R, 4096]
        std::vector<__nv_bfloat16*> rec_a;        // 30 * [MAX_BATCH_R, 16]
        std::vector<__nv_bfloat16*> rec_b;        // 30 * [MAX_BATCH_R, 16]
        __nv_bfloat16*              rec_ple_c = nullptr; // [MAX_BATCH_R, 8192]
        std::vector<__nv_bfloat16*> rec_idx_qk;   // 10 * [MAX_BATCH_R, 640]
    } snap_[2];

    // Batched-spec device/pinned session metadata
    int32_t* d_bs_sids_[2] = {nullptr, nullptr};
    int32_t* d_bs_pos0_[2] = {nullptr, nullptr};
    int32_t* d_bs_par_[2]  = {nullptr, nullptr};
    int32_t* d_bs_nc_[2]   = {nullptr, nullptr};
    int32_t* h_bs_sids_ = nullptr;
    int32_t* h_bs_pos0_ = nullptr;
    int32_t* h_bs_par_  = nullptr;
    int32_t* h_bs_nc_   = nullptr;

    cudaGraphExec_t snap_graph_[2] = {nullptr, nullptr};
    cudaGraphExec_t rb_graph_[2][2][16] = {}; // [gpu][parity][n_commit 1..15]
    cudaGraphExec_t bs_rb_graph_[2][MAX_SPEC_SLOTS + 1][9] = {}; // [gpu][S][L] batched rollback graph!

    // MaYun V1.0.0 Pinned-Slab Hybrid Prefix Cache + In-VRAM Zero-Copy KV Tracker!
    struct PrefixGpuSnap {
        uint8_t* slab = nullptr; // Contiguous cudaHostAlloc Portable Pinned Slab!
        size_t   slab_bytes = 0;
        uint8_t*  k_cache = nullptr;    // 10 * L * 256
        uint8_t*  v_cache = nullptr;    // 10 * L * 256
        float*    k_scale = nullptr;    // 10 * L
        float*    v_scale = nullptr;    // 10 * L
        uint16_t* k_idx_blk = nullptr;  // 10 * (L/4) * 128
        uint16_t* k_idx_tail = nullptr; // 10 * 4 * 128
        float*    gdn_ssm = nullptr;    // 30 * 16 * 16384
        uint16_t* gdn_conv = nullptr;   // 30 * 3 * 4096
        uint16_t* ple_hist = nullptr;   // 9 * 8192
        uint8_t*  df2_kv = nullptr;     // GPU 1 only: 5 * 2 * min(L,2048) * 256 * 2 (<= 10 MiB, 0 blind warm drafts!)
        ~PrefixGpuSnap() { if (slab) { cudaFreeHost(slab); slab = nullptr; } }
    };
    struct PrefixEntry {
        std::string salt;
        std::vector<int32_t> tokens;
        std::vector<std::pair<int, uint64_t>> img_stamps;
        int rope_delta = 0;
        size_t bytes = 0;
        uint64_t last_use = 0;
        PrefixGpuSnap gpu[2];
    };
    struct VramKvTrack {
        int kv_base = 0;
        int valid_len = 0;
        std::string salt;
        std::vector<int32_t> tokens;
        std::vector<std::pair<int, uint64_t>> img_stamps;
    };
    std::vector<VramKvTrack> vram_kv_tracks_;
    std::vector<std::unique_ptr<PrefixEntry>> prefix_cache_;
    size_t   prefix_cache_bytes_ = 0;
    size_t   prefix_cache_max_bytes_ = 12ULL << 30; // 12 GiB Host RAM LRU
    uint64_t prefix_cache_clock_ = 0;
    bool     prefix_cache_enabled_ = true;

    void invalidate_vram_kv_range(int kv_base, int start_pos, int len);
    void alloc_dflash2_buffers();
    void sync_slot_ssm_to_primary(int slot_id);
    void snapshot_slot0_state(int slot_id = 0);
    void rollback_slot0_state(int n_commit, int src_parity, int slot_id = 0);
    void dflash2_draft_7(int32_t anchor_tok, int ctx_len, int32_t* out_draft_7, int draft_k = 7, int slot_id = 0, int* out_rec_k = nullptr, float temperature = 0.0f);
    std::vector<TopKCandidate> verify_k_single_seq(
        int slot_id, const std::vector<int32_t>& tokens, int M, int start_pos, int topk,
        const std::vector<int32_t>* full_history_for_ple, int ssm_parity
    );

    // Helpers
    void load_bf16_matrix(const mayun::SafetensorsDir& st, const std::string& name, int gpu, BF16Matrix& out);
    void load_bf16_row_shard(const mayun::SafetensorsDir& st, const std::string& name, int gpu, int r0, int rcnt, BF16Matrix& out);
    void load_bf16_col_shard(const mayun::SafetensorsDir& st, const std::string& name, int gpu, int c0, int ccnt, BF16Matrix& out);
    void load_fp8_from_host_bf16(const void* h_bf16, int N, int K, int gpu, FP8Matrix& out);
    void load_fp8_matrix(const mayun::SafetensorsDir& st, const std::string& name, int gpu, FP8Matrix& out);
    void load_fp8_row_shard(const mayun::SafetensorsDir& st, const std::string& name, int gpu, int r0, int rcnt, FP8Matrix& out);
    void load_fp8_col_shard(const mayun::SafetensorsDir& st, const std::string& name, int gpu, int c0, int ccnt, FP8Matrix& out);
    __nv_bfloat16* load_bf16_vec(const mayun::SafetensorsDir& st, const std::string& name, int gpu, int off = 0, int cnt = -1);
    void load_moe_layer_nvfp4(const mayun::SafetensorsDir& st, int l, int gpu, MoELayerNVFP4& out);
    void load_ple_host_table(const mayun::SafetensorsDir& st);
    struct HostGatherPool {
        static constexpr int N_WORKERS = 15;
        std::vector<std::thread> workers;
        std::mutex mtx;
        std::condition_variable cv_start, cv_done;
        std::function<void(int, int)> fn;
        int total = 0, active_w = 0, pending = 0;
        uint64_t gen = 0;
        bool stop = false;
        HostGatherPool() {
            workers.reserve(N_WORKERS);
            for (int w = 0; w < N_WORKERS; ++w) {
                workers.emplace_back([this, w]() {
                    uint64_t my_gen = 0;
                    while (true) {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv_start.wait(lk, [&]{ return stop || gen != my_gen; });
                        if (stop) return;
                        my_gen = gen;
                        int aw = active_w, tot = total;
                        auto f = fn;
                        lk.unlock();
                        if (w < aw) {
                            int nt = aw + 1;
                            int step = (tot + nt - 1) / nt;
                            int s = std::min(tot, (w + 1) * step);
                            int e = std::min(tot, (w + 2) * step);
                            if (s < e) f(s, e);
                        }
                        std::lock_guard<std::mutex> dlk(mtx);
                        if (--pending == 0) cv_done.notify_one();
                    }
                });
            }
        }
        ~HostGatherPool() {
            { std::lock_guard<std::mutex> lk(mtx); stop = true; }
            cv_start.notify_all();
            for (auto& t : workers) if (t.joinable()) t.join();
        }
        void run(int n_items, int max_threads, std::function<void(int, int)> task) {
            if (n_items <= 0) return;
            int nt = std::min(std::max(max_threads, 1), N_WORKERS + 1);
            if (nt <= 1 || n_items < 64) { task(0, n_items); return; }
            int aw = nt - 1;
            int step = (n_items + nt - 1) / nt;
            {
                std::lock_guard<std::mutex> lk(mtx);
                fn = task; total = n_items; active_w = aw; pending = N_WORKERS; ++gen;
            }
            cv_start.notify_all();
            task(0, std::min(n_items, step));
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [&]{ return pending == 0; });
            fn = nullptr;
        }
    };
    HostGatherPool host_pool_;

    void gather_ple_embeddings_host(const std::vector<int32_t>& seq_toks, int off, int M, int mb = 0);
    void gather_ple_embeddings_packed(const std::vector<PackedPrefillSeg>& segs, int M_tot, int mb);
    void gather_ple_embeddings_batched(const std::vector<int32_t>& cur_toks, const std::vector<std::pair<int32_t, int32_t>>& prev2);

    void allreduce_dma_bf16(int M);
    void allreduce_tbo_mb(int mb, int M, bool wait_prev_peer);
    void comm_tbo_half_mb(int mb, int M_half, bool is_ag, bool wait_prev_peer);
    void bind_mb(int gpu, int mb);
    void run_hc_read_gpu(int gpu, const HCWeights& hc, int M, cudaStream_t stream, __nv_bfloat16* x_in_out = nullptr, bool hc_already_normed = false, bool prefill_norm_done = false);
    void run_mlp_moe_gpu(int gpu, const LayerWeights& lw, int M, bool use_grouped_tc, bool use_uva, cudaStream_t stream, bool skip_hc = false, bool hc_already_normed = false, const __nv_bfloat16* next_hc_norm = nullptr, bool exact_act_bf16 = false);
    void run_layer_single_seq_gpu(int gpu, int l, int lin_i, int full_i, int slot_id, int M, int start_pos, bool use_uva, bool record_verify, bool capture_taps, cudaStream_t stream, bool skip_hc_and_ple = false, int qsa_sp2_phase = 0, bool hc_already_normed = false, int pingpong_parity = -1);
    void run_layer_packed_gpu(int gpu, int l, int lin_i, int full_i, const std::vector<PackedPrefillSeg>& segs, int M, bool capture_taps, cudaStream_t stream);
    void run_moe_prefill_tc_gpu(int gpu, const LayerWeights& lw, int M, cudaStream_t stream, bool exact_act_bf16 = false);
    void run_forward_single_seq_uva_gpu(int gpu, int slot_id, int M, int start_pos, int topk, bool record_verify, bool capture_taps, cudaStream_t stream, int pingpong_parity = -1);
    void run_lm_head_gpu(int gpu, int M, int row_off, int topk, cudaStream_t stream, bool hc_already_normed = false);
    void compute_chunk_prompt_logprobs(int mb, int M, const std::vector<int32_t>& tokens, int chunk_off, std::vector<float>& out_lps);
    std::vector<TopKCandidate> merge_tp2_topk(int M, int topk) const;

    template<typename F0, typename F1>
    void run_tp2(F0&& f0, F1&& f1);
};

} // namespace mayun_q4
