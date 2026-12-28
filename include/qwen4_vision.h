#pragma once
#include "qwen4_types.h"
#include "mayun_safetensors.h"
#include <cublas_v2.h>
#include <string>
#include <vector>
#include <unordered_map>
#include <list>
#include <mutex>

namespace mayun_q4 {

struct Q4ImageData {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb; // [height * width * 3]
};

struct Q4VisionCacheEntry {
    int num_visual_tokens = 0; // merged_h * merged_w
    int grid_t = 1;
    int merged_h = 0;          // resized_h / 32
    int merged_w = 0;          // resized_w / 32
    std::vector<__nv_bfloat16> embeds; // [num_visual_tokens * 2048] BF16 in Host RAM
    size_t bytes() const { return embeds.size() * sizeof(__nv_bfloat16); }
};

// =========================================================================
// Original MaYun V1.0.0 27-Layer Qwen4-VL Native BF16 Vision Encoder
//   - 100% Bit-Exact Official `qwen4_moe_vision`:
//       patch_size=16, temporal_patch_size=2, spatial_merge_size=2 (factor=32)
//       2x2 merge-block patch order -> Conv3D[1152, 3, 2, 16, 16] + bias
//       48x48 learned pos_embed bilinear interpolation
//       2D Vision RoPE (row=y, col=x, head_dim=72, theta=10000)
//       27x BF16 Transformer Blocks (LN1 -> QKV[3,16,72] -> Full Attn -> Proj
//                                    -> LN2 -> FC1[4304] -> GELU-tanh -> FC2[1152])
//       Spatial Merger: LN(1152) -> reshape[N/4, 4608] -> FC1[4608] -> GELU -> FC2[2048]
//   - 0 Bytes idle GPU VRAM (lazy transient scratch, freed immediately after encode!)
//   - 512 MiB Content-Addressed FNV-128 LRU Cache (< 0.05 ms on repeat images!)
// =========================================================================
class Qwen4VisionEncoder {
public:
    Qwen4VisionEncoder();
    ~Qwen4VisionEncoder();

    bool init(const std::string& model_dir, int device_id = 1, size_t lru_budget_bytes = 512ULL * 1024 * 1024);

    static bool decode_base64(const std::string& b64, std::vector<uint8_t>& out);
    static bool decode_image_bytes(const std::vector<uint8_t>& raw_bytes, Q4ImageData& out);
    static std::pair<uint64_t, uint64_t> hash_bytes_128(const uint8_t* data, size_t len);

    bool encode_image(
        const std::vector<uint8_t>& raw_bytes,
        Q4VisionCacheEntry& out_entry,
        bool* out_cache_hit = nullptr,
        uint64_t* out_hash64 = nullptr
    );

    bool is_ready() const { return ready_; }

private:
    static constexpr int DEPTH = 27;
    static constexpr int HIDDEN = 1152;
    static constexpr int NUM_HEADS = 16;
    static constexpr int HEAD_DIM = 72;       // 1152 / 16
    static constexpr int INTERMEDIATE = 4304;
    static constexpr int MERGE_HIDDEN = 4608; // 4 * 1152
    static constexpr int OUT_HIDDEN = 2048;
    static constexpr int PATCH_SIZE = 16;
    static constexpr int TEMPORAL_PATCH = 2;
    static constexpr int MERGE_SIZE = 2;
    static constexpr int POS_GRID_SIDE = 48;  // sqrt(2304)

    bool ready_ = false;
    int gpu_ = 1;
    mayun::SafetensorsDir st_;
    cublasHandle_t cublas_ = nullptr;
    cudaStream_t stream_ = nullptr;
    cudaStream_t xfer_stream_ = nullptr;
    cudaEvent_t ev_xfer_[2] = {nullptr, nullptr};
    cudaEvent_t ev_comp_[2] = {nullptr, nullptr};

    // Pinned Host RAM Vision Weight Slab (~890 MiB Host RAM, 0 B idle VRAM, eliminates SSD page faults!)
    uint8_t* h_vis_pin_ = nullptr;
    size_t h_vis_pin_bytes_ = 0;
    struct PinSlice { size_t offset; size_t nbytes; };
    std::unordered_map<std::string, PinSlice> vis_pin_map_;

    size_t lru_budget_ = 512ULL * 1024 * 1024;
    size_t lru_used_ = 0;
    std::mutex cache_mtx_;
    std::mutex gpu_mtx_;
    std::list<std::pair<std::string, Q4VisionCacheEntry>> lru_list_;
    std::unordered_map<std::string, decltype(lru_list_)::iterator> lru_map_;

    bool run_vit_forward(const Q4ImageData& img, Q4VisionCacheEntry& out);
};

} // namespace mayun_q4
