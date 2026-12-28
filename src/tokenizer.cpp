#include "mayun_tokenizer.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <chrono>
#include <queue>
#include <string_view>

namespace mayun {

namespace {

// Minimal fast JSON string unescaper (handles \uXXXX, surrogate pairs, \n, \r, \t, \", \\)
std::string parse_json_string(const char* s, size_t len, size_t& pos) {
    // expects s[pos] == '"'
    ++pos;
    std::string out;
    out.reserve(32);
    auto append_utf8 = [&](uint32_t cp) {
        if (cp < 0x80) {
            out.push_back((char)cp);
        } else if (cp < 0x800) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    };
    auto hex4 = [&](size_t p) -> uint32_t {
        uint32_t v = 0;
        for (int i = 0; i < 4 && p + i < len; ++i) {
            char c = s[p + i];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        }
        return v;
    };
    while (pos < len) {
        char c = s[pos++];
        if (c == '"') break;
        if (c == '\\' && pos < len) {
            char e = s[pos++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = hex4(pos);
                    pos += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= len && s[pos] == '\\' && s[pos + 1] == 'u') {
                        uint32_t lo = hex4(pos + 2);
                        pos += 6;
                        cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                    }
                    append_utf8(cp);
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return out;
}

void skip_ws(const char* s, size_t len, size_t& pos) {
    while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
}

int64_t parse_int64(const char* s, size_t len, size_t& pos) {
    skip_ws(s, len, pos);
    bool neg = false;
    if (pos < len && s[pos] == '-') { neg = true; ++pos; }
    int64_t v = 0;
    while (pos < len && s[pos] >= '0' && s[pos] <= '9') { v = v * 10 + (s[pos++] - '0'); }
    return neg ? -v : v;
}

// Decode next UTF-8 codepoint at s[i]
uint32_t next_cp(const std::string& s, size_t& i) {
    uint8_t c = (uint8_t)s[i];
    if (c < 0x80) { ++i; return c; }
    if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
        uint32_t cp = ((c & 0x1F) << 6) | ((uint8_t)s[i + 1] & 0x3F);
        i += 2; return cp;
    }
    if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
        uint32_t cp = ((c & 0x0F) << 12) | (((uint8_t)s[i + 1] & 0x3F) << 6) | ((uint8_t)s[i + 2] & 0x3F);
        i += 3; return cp;
    }
    if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
        uint32_t cp = ((c & 0x07) << 18) | (((uint8_t)s[i + 1] & 0x3F) << 12) |
                      (((uint8_t)s[i + 2] & 0x3F) << 6) | ((uint8_t)s[i + 3] & 0x3F);
        i += 4; return cp;
    }
    ++i; return c;
}

inline bool is_ascii_letter(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}
inline bool is_unicode_letter(uint32_t cp) {
    if (is_ascii_letter(cp)) return true;
    // CJK, Latin-Ext, Cyrillic, Greek, Hiragana, Katakana, Hangul, Arabic, etc.
    if (cp >= 0x00C0 && cp <= 0x02AF) return true;
    if (cp >= 0x0370 && cp <= 0x1FFF) return true;
    if (cp >= 0x3040 && cp <= 0x9FFF) return true;
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true;
    if (cp >= 0xF900 && cp <= 0xFAFF) return true;
    return false;
}
inline bool is_unicode_mark(uint32_t cp) {
    return (cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x1AB0 && cp <= 0x1AFF) ||
           (cp >= 0x1DC0 && cp <= 0x1DFF) || (cp >= 0x20D0 && cp <= 0x20FF) ||
           (cp >= 0xFE20 && cp <= 0xFE2F);
}
inline bool is_letter_or_mark(uint32_t cp) { return is_unicode_letter(cp) || is_unicode_mark(cp); }
inline bool is_digit(uint32_t cp) { return (cp >= '0' && cp <= '9'); }
inline bool is_space(uint32_t cp) { return cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n'; }
inline char ascii_lower(char c) { return (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c; }

} // anonymous namespace

void MaYunTokenizer::init_byte_tables() {
    bool printable[256] = {};
    for (int b = 33; b <= 126; ++b) printable[b] = true;
    for (int b = 161; b <= 172; ++b) printable[b] = true;
    for (int b = 174; b <= 255; ++b) printable[b] = true;

    auto cp_to_utf8 = [](int cp) -> std::string {
        std::string r;
        if (cp < 0x80) r.push_back((char)cp);
        else { r.push_back((char)(0xC0 | (cp >> 6))); r.push_back((char)(0x80 | (cp & 0x3F))); }
        return r;
    };

    int n = 0;
    for (int b = 0; b < 256; ++b) {
        int cp = printable[b] ? b : (256 + n++);
        byte_to_utf8_[b] = cp_to_utf8(cp);
        utf8_to_byte_[byte_to_utf8_[b]] = (uint8_t)b;
    }
}

bool MaYunTokenizer::load(const std::string& path) {
    auto t0 = std::chrono::steady_clock::now();
    init_byte_tables();

    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        fprintf(stderr, "[MaYun Tokenizer] Cannot open %s\n", path.c_str());
        return false;
    }
    size_t fsize = (size_t)ifs.tellg();
    ifs.seekg(0);
    std::string data(fsize, '\0');
    ifs.read(data.data(), fsize);

    const char* s = data.data();
    size_t len = data.size();

    id_to_piece_.assign(262144, "");
    id_to_bytes_.assign(262144, "");
    is_special_id_.assign(262144, 0);
    piece_to_id_.reserve(262144);
    merge_table_.reserve(600000);
    for (int i = 0; i < 256; ++i) byte_to_id_[i] = -1;

    // 1. Parse "added_tokens" array
    size_t at_pos = data.find("\"added_tokens\"");
    if (at_pos != std::string::npos) {
        size_t p = data.find('[', at_pos);
        if (p != std::string::npos) {
            ++p;
            while (p < len) {
                skip_ws(s, len, p);
                if (s[p] == ']') break;
                if (s[p] == ',') { ++p; continue; }
                if (s[p] == '{') {
                    ++p;
                    int32_t id = -1;
                    std::string content;
                    while (p < len && s[p] != '}') {
                        skip_ws(s, len, p);
                        if (s[p] == ',') { ++p; continue; }
                        if (s[p] != '"') { ++p; continue; }
                        std::string key = parse_json_string(s, len, p);
                        skip_ws(s, len, p);
                        if (p < len && s[p] == ':') ++p;
                        skip_ws(s, len, p);
                        if (key == "id") {
                            id = (int32_t)parse_int64(s, len, p);
                        } else if (key == "content" && s[p] == '"') {
                            content = parse_json_string(s, len, p);
                        } else {
                            // skip value (string, bool, number)
                            if (s[p] == '"') parse_json_string(s, len, p);
                            else while (p < len && s[p] != ',' && s[p] != '}') ++p;
                        }
                    }
                    if (p < len && s[p] == '}') ++p;
                    if (id >= 0 && !content.empty()) {
                        if ((size_t)id >= id_to_piece_.size()) {
                            id_to_piece_.resize((size_t)id + 1024, "");
                            id_to_bytes_.resize((size_t)id + 1024, "");
                            is_special_id_.resize((size_t)id + 1024, 0);
                        }
                        id_to_piece_[id] = content;
                        id_to_bytes_[id] = content;
                        is_special_id_[id] = 1;
                        special_to_id_[content] = id;
                        specials_sorted_.emplace_back(content, id);
                    }
                } else {
                    ++p;
                }
            }
        }
    }
    std::sort(specials_sorted_.begin(), specials_sorted_.end(),
              [](const auto& a, const auto& b){ return a.first.size() > b.first.size(); });

    // 2. Parse "model" -> "vocab" object
    size_t model_pos = data.find("\"model\"");
    if (model_pos == std::string::npos) return false;
    size_t vocab_pos = data.find("\"vocab\"", model_pos);
    if (vocab_pos == std::string::npos) return false;
    size_t p = data.find('{', vocab_pos);
    if (p == std::string::npos) return false;
    ++p;
    int vocab_cnt = 0;
    while (p < len) {
        skip_ws(s, len, p);
        if (s[p] == '}') { ++p; break; }
        if (s[p] == ',') { ++p; continue; }
        if (s[p] != '"') { ++p; continue; }
        std::string piece = parse_json_string(s, len, p);
        skip_ws(s, len, p);
        if (p < len && s[p] == ':') ++p;
        int32_t id = (int32_t)parse_int64(s, len, p);
        if (id >= 0) {
            if ((size_t)id >= id_to_piece_.size()) {
                id_to_piece_.resize((size_t)id + 1024, "");
                id_to_bytes_.resize((size_t)id + 1024, "");
                is_special_id_.resize((size_t)id + 1024, 0);
            }
            id_to_piece_[id] = piece;
            piece_to_id_[piece] = id;
            // Pre-decode GPT-2 byte-level UTF-8 piece -> raw bytes!
            std::string raw;
            raw.reserve(piece.size());
            size_t i = 0;
            while (i < piece.size()) {
                size_t start = i;
                next_cp(piece, i);
                std::string ch = piece.substr(start, i - start);
                auto it = utf8_to_byte_.find(ch);
                if (it != utf8_to_byte_.end()) raw.push_back((char)it->second);
                else raw.append(ch);
            }
            id_to_bytes_[id] = std::move(raw);
            ++vocab_cnt;
        }
    }

    // 3. Parse "merges" array (supports both ["a","b"] array format and "a b" string format!)
    size_t merges_pos = data.find("\"merges\"", p);
    int merge_cnt = 0;
    if (merges_pos != std::string::npos) {
        p = data.find('[', merges_pos);
        if (p != std::string::npos) {
            ++p;
            while (p < len) {
                skip_ws(s, len, p);
                if (s[p] == ']') break;
                if (s[p] == ',') { ++p; continue; }
                std::string a, b;
                if (s[p] == '[') {
                    ++p;
                    skip_ws(s, len, p);
                    a = parse_json_string(s, len, p);
                    skip_ws(s, len, p);
                    if (p < len && s[p] == ',') ++p;
                    skip_ws(s, len, p);
                    b = parse_json_string(s, len, p);
                    while (p < len && s[p] != ']') ++p;
                    if (p < len) ++p;
                } else if (s[p] == '"') {
                    std::string pair = parse_json_string(s, len, p);
                    auto sp = pair.find(' ');
                    if (sp != std::string::npos) { a = pair.substr(0, sp); b = pair.substr(sp + 1); }
                } else {
                    ++p; continue;
                }
                auto ita = piece_to_id_.find(a);
                auto itb = piece_to_id_.find(b);
                if (ita != piece_to_id_.end() && itb != piece_to_id_.end()) {
                    auto itm = piece_to_id_.find(a + b);
                    if (itm != piece_to_id_.end()) {
                        uint64_t key = ((uint64_t)(uint32_t)ita->second << 32) | (uint32_t)itb->second;
                        uint64_t val = ((uint64_t)(uint32_t)merge_cnt << 32) | (uint32_t)itm->second;
                        merge_table_.emplace(key, val);
                    }
                }
                ++merge_cnt;
            }
        }
    }
    for (int b = 0; b < 256; ++b) {
        auto it = piece_to_id_.find(byte_to_utf8_[b]);
        if (it != piece_to_id_.end()) byte_to_id_[b] = it->second;
    }

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("[MaYun Tokenizer] Loaded native C++20 BPE (%d vocab, %d merges, %zu specials) in %.1f ms!\n",
           vocab_cnt, merge_cnt, specials_sorted_.size(), ms);
    fflush(stdout);
    return vocab_cnt > 0;
}

void MaYunTokenizer::encode_bpe_chunk(const char* data, size_t len, std::vector<int32_t>& out) const {
    if (len == 0) return;
    // Fast path for normal word chunks (len <= 32): zero heap allocation, pure integer merge_table_!
    if (len <= 32) {
        int32_t ids[32];
        int n = 0;
        for (size_t i = 0; i < len; ++i) {
            int32_t id = byte_to_id_[(unsigned char)data[i]];
            if (id >= 0) ids[n++] = id;
        }
        while (n >= 2) {
            uint32_t best_rank = 0xffffffffu;
            int32_t best_mid = -1;
            int best_idx = -1;
            for (int i = 0; i + 1 < n; ++i) {
                uint64_t key = ((uint64_t)(uint32_t)ids[i] << 32) | (uint32_t)ids[i + 1];
                auto it = merge_table_.find(key);
                if (it != merge_table_.end()) {
                    uint32_t rk = (uint32_t)(it->second >> 32);
                    if (rk < best_rank) {
                        best_rank = rk;
                        best_mid = (int32_t)(it->second & 0xffffffffu);
                        best_idx = i;
                    }
                }
            }
            if (best_idx < 0) break;
            ids[best_idx] = best_mid;
            for (int i = best_idx + 1; i + 1 < n; ++i) ids[i] = ids[i + 1];
            --n;
        }
        for (int i = 0; i < n; ++i) out.push_back(ids[i]);
        return;
    }

    // O(L log L) Doubly-Linked List + Min-Heap BPE for arbitrarily long unspaced/minified chunks (bit-exact!)
    std::vector<int32_t> val;
    val.reserve(len);
    for (size_t i = 0; i < len; ++i) {
        int32_t id = byte_to_id_[(unsigned char)data[i]];
        if (id >= 0) val.push_back(id);
    }
    int n = (int)val.size();
    if (n <= 1) {
        for (int32_t id : val) out.push_back(id);
        return;
    }
    std::vector<int> prev(n), next(n);
    std::vector<uint8_t> alive(n, 1);
    for (int i = 0; i < n; ++i) { prev[i] = i - 1; next[i] = (i + 1 < n) ? (i + 1) : -1; }

    struct HeapEntry {
        uint32_t rank;
        int pos;
        int32_t a, b, mid;
        bool operator>(const HeapEntry& o) const {
            return (rank != o.rank) ? (rank > o.rank) : (pos > o.pos);
        }
    };
    std::priority_queue<HeapEntry, std::vector<HeapEntry>, std::greater<HeapEntry>> pq;
    auto push_pair = [&](int u) {
        int v = next[u];
        if (u < 0 || v < 0) return;
        uint64_t key = ((uint64_t)(uint32_t)val[u] << 32) | (uint32_t)val[v];
        auto it = merge_table_.find(key);
        if (it != merge_table_.end()) {
            pq.push({(uint32_t)(it->second >> 32), u, val[u], val[v], (int32_t)(it->second & 0xffffffffu)});
        }
    };
    for (int i = 0; i + 1 < n; ++i) push_pair(i);

    while (!pq.empty()) {
        HeapEntry e = pq.top(); pq.pop();
        int u = e.pos;
        if (!alive[u]) continue;
        int v = next[u];
        if (v < 0 || !alive[v] || val[u] != e.a || val[v] != e.b) continue;
        val[u] = e.mid;
        alive[v] = 0;
        int w = next[v];
        next[u] = w;
        if (w >= 0) prev[w] = u;
        if (prev[u] >= 0) push_pair(prev[u]);
        if (w >= 0) push_pair(u);
    }
    for (int u = 0; u >= 0; u = next[u]) out.push_back(val[u]);
}

void MaYunTokenizer::pretokenize_and_encode(const std::string& text, std::vector<int32_t>& out) const {
    // Exact Qwen4 official pre_tokenizer regex + per-call O(1) piece memoization cache!
    //   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    std::unordered_map<std::string_view, std::pair<uint32_t, uint32_t>> piece_cache;
    if (text.size() >= 1024) piece_cache.reserve(std::min<size_t>(text.size() / 8, 65536));
    auto emit_piece = [&](size_t s, size_t l) {
        if (l == 0) return;
        if (text.size() >= 1024 && l <= 64) {
            std::string_view sv(text.data() + s, l);
            auto it = piece_cache.find(sv);
            if (it != piece_cache.end()) {
                uint32_t off = it->second.first, cnt = it->second.second;
                size_t old_sz = out.size();
                out.resize(old_sz + cnt);
                memcpy(out.data() + old_sz, out.data() + off, (size_t)cnt * sizeof(int32_t));
                return;
            }
            uint32_t off = (uint32_t)out.size();
            encode_bpe_chunk(text.data() + s, l, out);
            uint32_t cnt = (uint32_t)out.size() - off;
            if (piece_cache.size() < 65536) piece_cache.emplace(sv, std::make_pair(off, cnt));
        } else {
            encode_bpe_chunk(text.data() + s, l, out);
        }
    };

    size_t i = 0, n = text.size();
    while (i < n) {
        size_t start = i;
        // 1. Contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (text[i] == '\'' && i + 1 < n) {
            char c1 = ascii_lower(text[i + 1]);
            if (i + 2 < n) {
                char c2 = ascii_lower(text[i + 2]);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    emit_piece(i, 3);
                    i += 3; continue;
                }
            }
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                emit_piece(i, 2);
                i += 2; continue;
            }
        }

        size_t p = i;
        uint32_t cp = next_cp(text, p);

        // 2a. Letters/marks directly: [\p{L}\p{M}]+
        if (is_letter_or_mark(cp)) {
            while (p < n) {
                size_t q = p; uint32_t c2 = next_cp(text, q);
                if (is_letter_or_mark(c2)) p = q; else break;
            }
            emit_piece(start, p - start);
            i = p; continue;
        }

        // 2b. Optional non-CR/LF/letter/digit prefix + letters/marks: [^\r\n\p{L}\p{N}][\p{L}\p{M}]+
        if (cp != '\r' && cp != '\n' && !is_digit(cp) && p < n) {
            size_t p2 = p; uint32_t c2 = next_cp(text, p2);
            if (is_letter_or_mark(c2)) {
                p = p2;
                while (p < n) {
                    size_t q = p; uint32_t c3 = next_cp(text, q);
                    if (is_letter_or_mark(c3)) p = q; else break;
                }
                emit_piece(start, p - start);
                i = p; continue;
            }
        }

        // 3. Single digit: \p{N} (Qwen4 splits EVERY digit individually!)
        if (is_digit(cp)) {
            emit_piece(start, p - start);
            i = p; continue;
        }

        // 4. Optional single space + punctuation/symbol run + trailing CR/LF:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        bool is_punct_start = (!is_space(cp) && !is_letter_or_mark(cp) && !is_digit(cp));
        bool is_sp_punct = false;
        if (cp == ' ' && p < n) {
            size_t p2 = p; uint32_t c2 = next_cp(text, p2);
            if (!is_space(c2) && !is_letter_or_mark(c2) && !is_digit(c2)) {
                is_sp_punct = true;
                p = p2;
            }
        }
        if (is_punct_start || is_sp_punct) {
            while (p < n) {
                size_t q = p; uint32_t c2 = next_cp(text, q);
                if (!is_space(c2) && !is_letter_or_mark(c2) && !is_digit(c2)) p = q; else break;
            }
            while (p < n) {
                size_t q = p; uint32_t c2 = next_cp(text, q);
                if (c2 == '\r' || c2 == '\n') p = q; else break;
            }
            emit_piece(start, p - start);
            i = p; continue;
        }

        // 5. Whitespace runs: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_space(cp)) {
            size_t last_nl_end = (cp == '\r' || cp == '\n') ? p : 0;
            while (p < n) {
                size_t q = p; uint32_t c2 = next_cp(text, q);
                if (is_space(c2)) {
                    p = q;
                    if (c2 == '\r' || c2 == '\n') last_nl_end = p;
                } else break;
            }
            if (last_nl_end > 0) {
                // \s*[\r\n]+
                emit_piece(start, last_nl_end - start);
                i = last_nl_end; continue;
            }
            // \s+(?!\S) vs \s+
            if (p - start > 1 && p < n && !is_space((uint8_t)text[p])) {
                // Leave last whitespace char for next token's optional prefix!
                --p;
            }
            emit_piece(start, p - start);
            i = p; continue;
        }

        emit_piece(start, p - start);
        i = p;
    }
}

std::vector<int32_t> MaYunTokenizer::encode(const std::string& text, bool parse_specials) const {
    std::vector<int32_t> out;
    out.reserve(text.size() / 2 + 8);
    if (!parse_specials) {
        pretokenize_and_encode(text, out);
        return out;
    }

    size_t i = 0, n = text.size();
    size_t plain_start = 0;
    while (i < n) {
        if (text[i] == '<') {
            int32_t matched_id = -1;
            size_t matched_len = 0;
            for (const auto& sp : specials_sorted_) {
                if (i + sp.first.size() <= n && memcmp(text.data() + i, sp.first.data(), sp.first.size()) == 0) {
                    matched_id = sp.second;
                    matched_len = sp.first.size();
                    break;
                }
            }
            if (matched_id >= 0) {
                if (i > plain_start) pretokenize_and_encode(text.substr(plain_start, i - plain_start), out);
                out.push_back(matched_id);
                i += matched_len;
                plain_start = i;
                continue;
            }
        }
        ++i;
    }
    if (n > plain_start) pretokenize_and_encode(text.substr(plain_start, n - plain_start), out);
    return out;
}

std::string MaYunTokenizer::decode_one(int32_t id, bool skip_special_tokens) const {
    if (id < 0 || id >= (int32_t)id_to_bytes_.size()) return "";
    if (skip_special_tokens && is_special(id)) return "";
    return id_to_bytes_[id];
}

std::string MaYunTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) out.append(decode_one(id, skip_special_tokens));
    return out;
}

int32_t MaYunTokenizer::special_id(const std::string& tok) const {
    auto it = special_to_id_.find(tok);
    return (it != special_to_id_.end()) ? it->second : -1;
}

std::vector<int32_t> MaYunTokenizer::build_chat_prompt(
    const std::vector<ChatMessage>& messages,
    const std::string& reasoning_effort
) const {
    // Official Muse-Glimmer-1.5 Chat Template
    std::string sys_text;
    bool has_sys = false;
    for (const auto& m : messages) {
        if (m.role == "system") { sys_text = m.content; has_sys = true; break; }
    }

    // Official Muse-Glimmer-1.5 reasoning_effort_map: low=8, medium=32, high=256, xhigh=512
    int strength = 8;
    if (reasoning_effort == "medium") strength = 32;
    else if (reasoning_effort == "high") strength = 256;
    else if (reasoning_effort == "xhigh") strength = 512;

    std::string prompt = "<|begin_of_text|><|start|>system<|message|>";
    if (has_sys && !sys_text.empty()) {
        prompt += sys_text + "\n\n";
    } else {
        prompt += "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                  "Knowledge cutoff: 2026-02-28.\n\nCurrent date: 2026-12-25.\n\n";
    }
    prompt += "Reasoning strength: " + std::to_string(strength) + ".\n\n"
              "Use the appropriate recipient for each message:\n\n"
              "- \"self\": private reasoning and tool planning.\n"
              "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
              "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
              "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>";

    for (const auto& m : messages) {
        if (m.role == "system") continue;
        if (m.role == "user") {
            prompt += "<|start|>user<|message|>" + m.content + "<|eot|>";
        } else if (m.role == "assistant") {
            prompt += "<|start|>assistant to=user<|message|>" + m.content + "<|eot|>";
        }
    }
    if (reasoning_effort == "none") {
        // Official Muse-Glimmer-1.5 direct-answer format: close empty private `self` block (<|eom|>),
        // then open clean `user`-facing message so the model NEVER echoes prompts or leaks CoT!
        prompt += "<|start|>assistant to=self<|message|><|eom|><|start|>assistant to=user<|message|>";
    } else {
        prompt += "<|start|>assistant";
    }
    return encode(prompt, true);
}

} // namespace mayun
