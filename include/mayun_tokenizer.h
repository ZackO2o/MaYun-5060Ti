#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>

namespace mayun {

struct ChatMessage {
    std::string role;    // "system", "user", "assistant"
    std::string content; // text (with optional "<|image|>" markers replaced by N_vis placeholders)
};

// =========================================================================
// Original MaYun V1.0.0 Native C++20 Byte-Level BPE Tokenizer
// Directly parses HuggingFace `tokenizer.json` (200,000 BPE + 2,048 special tokens)
// ZERO Python runtime dependency! Fast UTF-8 + GPT-2 byte-level BPE + Muse chat template!
// =========================================================================
class MaYunTokenizer {
public:
    bool load(const std::string& tokenizer_json_path);

    // Encode UTF-8 string (recognizing special tokens like <|begin_of_text|>, <|start|>, <|message|>, <|eot|>, <|image|>)
    std::vector<int32_t> encode(const std::string& text, bool parse_specials = true) const;

    // Decode token IDs back to UTF-8 string
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = true) const;
    std::string decode_one(int32_t id, bool skip_special_tokens = true) const;

    // Format official Muse-Glimmer-1.5 chat prompt (supports reasoning_effort = "none", "low", "medium", "high", "xhigh")
    // When reasoning_effort == "none", ends with "<|start|>assistant to=user<|message|>" for instant direct answers!
    std::vector<int32_t> build_chat_prompt(
        const std::vector<ChatMessage>& messages,
        const std::string& reasoning_effort = "none"
    ) const;

    int32_t special_id(const std::string& tok) const;
    bool is_special(int32_t id) const {
        return (id >= 0 && (size_t)id < is_special_id_.size()) ? (is_special_id_[id] != 0) : false;
    }
    int vocab_size() const { return (int)id_to_piece_.size(); }

private:
    std::vector<std::string> id_to_piece_;
    std::vector<std::string> id_to_bytes_;
    std::vector<uint8_t> is_special_id_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<std::string, int32_t> special_to_id_;
    std::vector<std::pair<std::string, int32_t>> specials_sorted_; // longest-first for greedy match
    // Merge table: key = (id_a << 32) | id_b -> (rank << 32) | merged_id (zero string ops during BPE!)
    std::unordered_map<uint64_t, uint64_t> merge_table_;
    int32_t byte_to_id_[256];

    // GPT-2 Byte-Level tables
    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;

    void init_byte_tables();
    void encode_bpe_chunk(const char* data, size_t len, std::vector<int32_t>& out) const;
    void pretokenize_and_encode(const std::string& plain, std::vector<int32_t>& out) const;
};

} // namespace mayun
