#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>

namespace mayun_q4 {

// =========================================================================
// Self-Contained JSON Parser & Serializer (100% Original C++20)
// =========================================================================
struct JsonVal {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::vector<std::pair<std::string, JsonVal>> obj;

    const JsonVal* get(const std::string& k) const {
        if (type != Object) return nullptr;
        for (const auto& kv : obj) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    std::string as_str(const std::string& def = "") const { return (type == String) ? str : def; }
    double as_num(double def = 0.0) const { return (type == Number) ? num : def; }
    bool as_bool(bool def = false) const { return (type == Bool) ? b : def; }
};

class MiniJson {
public:
    static bool parse(const std::string& s, JsonVal& out) {
        size_t pos = 0;
        if (!parse_val(s.data(), s.size(), pos, out)) return false;
        skip_ws(s.data(), s.size(), pos);
        return pos == s.size();
    }

    static std::string escape(const std::string& s) {
        std::string r;
        r.reserve(s.size() + 16);
        for (unsigned char c : s) {
            switch (c) {
                case '"':  r += "\\\""; break;
                case '\\': r += "\\\\"; break;
                case '\b': r += "\\b"; break;
                case '\f': r += "\\f"; break;
                case '\n': r += "\\n"; break;
                case '\r': r += "\\r"; break;
                case '\t': r += "\\t"; break;
                default:
                    if (c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); r += b; }
                    else r.push_back((char)c);
            }
        }
        return r;
    }

    static std::string stringify(const JsonVal& v) {
        switch (v.type) {
            case JsonVal::Null: return "null";
            case JsonVal::Bool: return v.b ? "true" : "false";
            case JsonVal::Number: {
                char buf[64];
                if (std::isfinite(v.num) && std::floor(v.num) == v.num && std::fabs(v.num) < 9e15) {
                    snprintf(buf, sizeof(buf), "%.0f", v.num);
                } else {
                    snprintf(buf, sizeof(buf), "%.12g", v.num);
                }
                return buf;
            }
            case JsonVal::String: return "\"" + escape(v.str) + "\"";
            case JsonVal::Array: {
                std::string r = "[";
                for (size_t i = 0; i < v.arr.size(); ++i) { if (i) r += ","; r += stringify(v.arr[i]); }
                r += "]"; return r;
            }
            case JsonVal::Object: {
                std::string r = "{";
                for (size_t i = 0; i < v.obj.size(); ++i) {
                    if (i) r += ",";
                    r += "\"" + escape(v.obj[i].first) + "\":" + stringify(v.obj[i].second);
                }
                r += "}"; return r;
            }
        }
        return "null";
    }

private:
    static void skip_ws(const char* s, size_t n, size_t& p) {
        while (p < n && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
    }
    static bool parse_str(const char* s, size_t n, size_t& p, std::string& out) {
        if (p >= n || s[p] != '"') return false;
        ++p; out.clear();
        auto hex4 = [&](size_t q) -> uint32_t {
            uint32_t v = 0;
            for (int i = 0; i < 4 && q + i < n; ++i) {
                char c = s[q + i]; v <<= 4;
                if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
                else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            }
            return v;
        };
        auto put_utf8 = [&](uint32_t cp) {
            if (cp < 0x80) out.push_back((char)cp);
            else if (cp < 0x800) { out.push_back((char)(0xC0|(cp>>6))); out.push_back((char)(0x80|(cp&0x3F))); }
            else if (cp < 0x10000) { out.push_back((char)(0xE0|(cp>>12))); out.push_back((char)(0x80|((cp>>6)&0x3F))); out.push_back((char)(0x80|(cp&0x3F))); }
            else { out.push_back((char)(0xF0|(cp>>18))); out.push_back((char)(0x80|((cp>>12)&0x3F))); out.push_back((char)(0x80|((cp>>6)&0x3F))); out.push_back((char)(0x80|(cp&0x3F))); }
        };
        while (p < n) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\' && p < n) {
                char e = s[p++];
                switch (e) {
                    case '"': out.push_back('"'); break; case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break; case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break; case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break; case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = hex4(p); p += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= n && s[p] == '\\' && s[p + 1] == 'u') {
                            uint32_t lo = hex4(p + 2); p += 6;
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                        put_utf8(cp); break;
                    }
                    default: out.push_back(e); break;
                }
            } else out.push_back(c);
        }
        return false;
    }
    static bool parse_val(const char* s, size_t n, size_t& p, JsonVal& out) {
        skip_ws(s, n, p);
        if (p >= n) return false;
        char c = s[p];
        if (c == '"') { out.type = JsonVal::String; return parse_str(s, n, p, out.str); }
        if (c == '{') {
            out.type = JsonVal::Object; out.obj.clear(); ++p;
            skip_ws(s, n, p);
            if (p < n && s[p] == '}') { ++p; return true; }
            while (p < n) {
                skip_ws(s, n, p);
                std::string k; if (!parse_str(s, n, p, k)) return false;
                skip_ws(s, n, p); if (p >= n || s[p] != ':') return false; ++p;
                JsonVal v; if (!parse_val(s, n, p, v)) return false;
                out.obj.emplace_back(std::move(k), std::move(v));
                skip_ws(s, n, p);
                if (p < n && s[p] == ',') { ++p; continue; }
                if (p < n && s[p] == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            out.type = JsonVal::Array; out.arr.clear(); ++p;
            skip_ws(s, n, p);
            if (p < n && s[p] == ']') { ++p; return true; }
            while (p < n) {
                JsonVal v; if (!parse_val(s, n, p, v)) return false;
                out.arr.push_back(std::move(v));
                skip_ws(s, n, p);
                if (p < n && s[p] == ',') { ++p; continue; }
                if (p < n && s[p] == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && p + 4 <= n && memcmp(s + p, "true", 4) == 0) { out.type = JsonVal::Bool; out.b = true; p += 4; return true; }
        if (c == 'f' && p + 5 <= n && memcmp(s + p, "false", 5) == 0) { out.type = JsonVal::Bool; out.b = false; p += 5; return true; }
        if (c == 'n' && p + 4 <= n && memcmp(s + p, "null", 4) == 0) { out.type = JsonVal::Null; p += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            char* endp = nullptr;
            out.num = strtod(s + p, &endp);
            if (endp == s + p) return false;
            out.type = JsonVal::Number; p = (size_t)(endp - s); return true;
        }
        return false;
    }
};

// =========================================================================
// Official Qwen4-35B-A3B ChatML, `<think>`, and `<tool_call>` Protocol
// =========================================================================
struct ToolDef {
    std::string name;
    std::string description;
    std::string raw_json; // Full OpenAI function tool JSON
    std::unordered_map<std::string, std::string> param_types;
    bool is_zero_arg = false;
};

struct ToolCallItem {
    std::string id;
    std::string name;
    std::string args_json;
};

struct ContentPiece {
    bool is_image = false;
    int image_index = -1;   // index into InferRequest::vis_entries
    int num_vis_tokens = 0; // merged_h * merged_w
    std::string text;
};

struct RichMessage {
    std::string role;
    std::string content;
    std::string reasoning;
    std::string tool_name;
    std::string tool_call_id;
    std::vector<ToolCallItem> tool_calls;
    std::vector<ContentPiece> pieces; // Non-empty when message contains multimodal image(s)
};

// MaYun V1.0.0 Span-Isolated Prompt Builder:
//   - Only template framing spans allow special tokens (`allow_specials = true`);
//   - All untrusted user/system/tool/assistant text spans are BPE-encoded literally (`allow_specials = false`),
//     blocking `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `<|image_pad|>` injection!
//   - Image spans (`image_index >= 0`) emit exact token IDs `<|vision_start|> + N*<|image_pad|> + <|vision_end|>` directly!
//   - Adjacent text spans with the same `allow_specials` flag are coalesced to preserve exact official BPE boundary merges!
struct PromptSpan {
    std::string text;
    bool allow_specials = false;
    int image_index = -1;
    int num_vis_tokens = 0;
};

inline void q4_push_span(std::vector<PromptSpan>& spans, const std::string& text, bool allow_specials) {
    if (text.empty()) return;
    if (!spans.empty() && spans.back().image_index < 0 && spans.back().allow_specials == allow_specials) {
        spans.back().text += text;
    } else {
        spans.push_back({text, allow_specials, -1, 0});
    }
}

// Helper: parse tool arguments with 1-layer double-encoded JSON string unwrapping (PR #10 R4 parity!)
inline bool q4_parse_tool_args(const std::string& raw, JsonVal& out) {
    if (!MiniJson::parse(raw, out)) return false;
    if (out.type == JsonVal::String) {
        JsonVal inner;
        if (MiniJson::parse(out.str, inner)) {
            out = std::move(inner);
        }
    }
    return true;
}

struct ToolLoopDiag {
    int level = 0; // 0=normal, 1=soft break (nudge+diversify), 2=hard break (pause tools for 1 recovery turn)
    std::string repeated_names;
};

// Detect cross-turn agent tool-call cycles (Period-1 A->A, Period-2 A->B->A->B, Period-3 A->B->C->A->B->C,
// or stale identical consecutive tool responses) without false-triggering on progressing multi-step chains!
inline ToolLoopDiag q4_detect_tool_loop(const std::vector<RichMessage>& messages) {
    ToolLoopDiag res;
    struct TurnSig { std::string call_sig, names, resp_sig; };
    auto norm_ws = [](const std::string& s) {
        std::string o; o.reserve(s.size());
        for (char c : s) if (c != ' ' && c != '\t' && c != '\r' && c != '\n') o.push_back(c);
        return o;
    };
    std::vector<TurnSig> turns;
    for (size_t i = 0; i < messages.size(); ++i) {
        const auto& m = messages[i];
        if (m.role == "user") {
            // Short continuation prompts ("继续", "continue", "retry") keep tracking the active cycle!
            if (m.content.size() > 64) turns.clear();
        } else if (m.role == "assistant" && !m.tool_calls.empty()) {
            TurnSig ts;
            for (size_t j = 0; j < m.tool_calls.size(); ++j) {
                if (j > 0) { ts.call_sig += "|"; ts.names += ","; }
                ts.call_sig += m.tool_calls[j].name + ":" + norm_ws(m.tool_calls[j].args_json);
                ts.names += m.tool_calls[j].name;
            }
            size_t k = i + 1;
            while (k < messages.size() && messages[k].role == "tool") {
                if (!ts.resp_sig.empty()) ts.resp_sig += "\x1f";
                ts.resp_sig += messages[k].content;
                ++k;
            }
            turns.push_back(std::move(ts));
        }
    }
    size_t n = turns.size();
    if (n < 2) return res;

    for (size_t p = 1; p <= 3; ++p) {
        if (n < 2 * p) continue;
        int reps = 1;
        bool same_resp = true;
        while (n >= (size_t)(reps + 1) * p) {
            bool ok = true;
            for (size_t j = 0; j < p; ++j) {
                const auto& cur = turns[n - p + j];
                const auto& prv = turns[n - (reps + 1) * p + j];
                if (cur.call_sig != prv.call_sig) { ok = false; break; }
                if (cur.resp_sig != prv.resp_sig) same_resp = false;
            }
            if (!ok) break;
            ++reps;
        }
        if ((p == 1 && ((reps >= 2 && same_resp) || reps >= 3)) ||
            (p >= 2 && reps >= 2)) {
            int lv = (reps >= 3) ? 2 : 1;
            if (lv > res.level) {
                res.level = lv;
                res.repeated_names.clear();
                for (size_t j = 0; j < p; ++j) {
                    if (j > 0) res.repeated_names += " -> ";
                    res.repeated_names += turns[n - p + j].names;
                }
            }
        }
    }

    if (n >= 4 && !turns.back().resp_sig.empty()) {
        int stale = 1;
        for (size_t i = n - 1; i > 0; --i) {
            if (turns[i - 1].resp_sig == turns.back().resp_sig) ++stale;
            else break;
        }
        if (stale >= 6 && res.level < 2) {
            res.level = 2;
            res.repeated_names = turns.back().names + " (identical output x" + std::to_string(stale) + ")";
        } else if (stale >= 4 && res.level < 1) {
            res.level = 1;
            res.repeated_names = turns.back().names + " (identical output x" + std::to_string(stale) + ")";
        }
    }
    return res;
}

inline std::vector<PromptSpan> build_qwen4_prompt_spans(
    const std::vector<RichMessage>& messages,
    const std::vector<ToolDef>& tools,
    const std::string& reasoning_effort,
    const std::string& forced_tool_name,
    const std::string& response_format_schema,
    bool tool_required = false,
    const std::string& loop_notice = ""
) {
    std::string sys_text;
    for (const auto& m : messages) {
        if (m.role == "system" || m.role == "developer") {
            if (!m.content.empty()) {
                if (!sys_text.empty()) sys_text += "\n\n";
                sys_text += m.content;
            }
        }
    }
    if (!response_format_schema.empty()) {
        if (!sys_text.empty()) sys_text += "\n\n";
        if (response_format_schema == "{\"type\":\"object\"}") {
            sys_text += "You MUST output ONLY a single raw valid JSON object starting with '{' and ending with '}'. "
                        "Do NOT wrap it in markdown code fences (no ```json), and do NOT include any prose, comments, or extra text before or after the JSON object.";
        } else {
            sys_text += "You MUST output ONLY raw valid JSON (no markdown code fences, no prose before or after) strictly adhering to this JSON Schema: " + response_format_schema;
        }
    }

    std::string r_instr;
    if (reasoning_effort == "low") {
        r_instr = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
    } else if (reasoning_effort == "medium" || reasoning_effort == "enabled") {
        r_instr = "Reasoning effort is set to medium. Think clearly and concisely before giving a direct, accurate answer.";
    } else if (reasoning_effort == "high" || reasoning_effort == "xhigh") {
        r_instr = "Reasoning effort is set to high. Think carefully and verify calculations and facts, then give a concise, accurate final answer without fabricating unverified information. "
                  "When you cannot verify a requested fact or future event, state that briefly and stop without adding unverified background facts or prior-year examples.";
    }

    std::vector<PromptSpan> spans;
    spans.reserve(messages.size() * 4 + 16);

    if (!tools.empty()) {
        q4_push_span(spans, "<|im_start|>", true);
        q4_push_span(spans, "system\n", false);
        if (!r_instr.empty()) q4_push_span(spans, r_instr + "\n\n", false);
        q4_push_span(spans, "# Tools\n\nYou have access to the following functions:\n\n<tools>", false);
        for (const auto& t : tools) {
            q4_push_span(spans, "\n" + t.raw_json, false);
        }
        q4_push_span(spans, "\n</tools>\n\n"
                     "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n", false);
        q4_push_span(spans, "<tool_call>", true);
        q4_push_span(spans, "\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
                     "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
                     "</function>\n", false);
        q4_push_span(spans, "</tool_call>", true);
        q4_push_span(spans, "\n\nWhen multiple function calls are needed in parallel, emit multiple consecutive ", false);
        q4_push_span(spans, "<tool_call>", true);
        q4_push_span(spans, " blocks:\n\n", false);
        q4_push_span(spans, "<tool_call>", true);
        q4_push_span(spans, "\n<function=fn_a>\n<parameter=arg>\nval_a\n</parameter>\n</function>\n", false);
        q4_push_span(spans, "</tool_call>", true);
        q4_push_span(spans, "\n", false);
        q4_push_span(spans, "<tool_call>", true);
        q4_push_span(spans, "\n<function=fn_b>\n<parameter=arg>\nval_b\n</parameter>\n</function>\n", false);
        q4_push_span(spans, "</tool_call>", true);
        q4_push_span(spans, "\n\n<IMPORTANT>\nReminder:\n"
                     "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within ", false);
        q4_push_span(spans, "<tool_call></tool_call>", true);
        q4_push_span(spans, " XML tags\n"
                     "- Required parameters MUST be specified\n"
                     "- When the user asks about multiple items/cities/tasks, emit ALL required ", false);
        q4_push_span(spans, "<tool_call></tool_call>", true);
        q4_push_span(spans, " blocks in one response\n"
                     "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
                     "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
                     "</IMPORTANT>", false);
        if (tool_required) {
            q4_push_span(spans, "\n\nYou MUST call at least one of the available tools in your response.", false);
        }
        if (!loop_notice.empty()) {
            q4_push_span(spans, "\n\n" + loop_notice, false);
        }
        if (!sys_text.empty()) q4_push_span(spans, "\n\n" + sys_text, false);
        q4_push_span(spans, "<|im_end|>", true);
        q4_push_span(spans, "\n", false);
    } else {
        static const char* kNoToolsBoundary =
            "No external tools, shell, web search, or file access are available in this session. "
            "Never emit tool-call markup, simulate web searches or command outputs, or fabricate live data; "
            "if live or external access is needed, explicitly state you do not have access.";
        bool custom_tool_sys = !sys_text.empty() && (
            sys_text.find("DSML") != std::string::npos ||
            sys_text.find("<tools>") != std::string::npos ||
            sys_text.find("function_calls") != std::string::npos);
        q4_push_span(spans, "<|im_start|>", true);
        q4_push_span(spans, "system\n", false);
        bool wrote_sys = false;
        if (!r_instr.empty()) {
            q4_push_span(spans, r_instr, false);
            wrote_sys = true;
        }
        if (!custom_tool_sys) {
            if (wrote_sys) q4_push_span(spans, "\n\n", false);
            q4_push_span(spans, kNoToolsBoundary, false);
            wrote_sys = true;
        }
        if (!sys_text.empty()) {
            if (wrote_sys) q4_push_span(spans, "\n\n", false);
            q4_push_span(spans, sys_text, false);
            wrote_sys = true;
        }
        if (!loop_notice.empty()) {
            if (wrote_sys) q4_push_span(spans, "\n\n", false);
            q4_push_span(spans, loop_notice, false);
        }
        q4_push_span(spans, "<|im_end|>", true);
        q4_push_span(spans, "\n", false);
    }

    for (size_t i = 0; i < messages.size(); ++i) {
        const auto& m = messages[i];
        if (m.role == "system" || m.role == "developer") continue;
        if (m.role == "user") {
            q4_push_span(spans, "<|im_start|>", true);
            if (m.pieces.empty()) {
                q4_push_span(spans, "user\n" + m.content, false);
            } else {
                q4_push_span(spans, "user\n", false);
                for (const auto& cp : m.pieces) {
                    if (cp.is_image) {
                        spans.push_back({"", true, cp.image_index, cp.num_vis_tokens});
                    } else if (!cp.text.empty()) {
                        q4_push_span(spans, cp.text, false);
                    }
                }
            }
            q4_push_span(spans, "<|im_end|>", true);
            q4_push_span(spans, "\n", false);
        } else if (m.role == "tool") {
            bool prev_tool = (i > 0 && messages[i - 1].role == "tool");
            bool next_tool = (i + 1 < messages.size() && messages[i + 1].role == "tool");
            if (!prev_tool) {
                q4_push_span(spans, "<|im_start|>", true);
                q4_push_span(spans, "user", false);
            }
            q4_push_span(spans, "\n", false);
            q4_push_span(spans, "<tool_response>", true);
            if (m.pieces.empty()) {
                q4_push_span(spans, "\n" + m.content + "\n", false);
            } else {
                q4_push_span(spans, "\n", false);
                for (const auto& cp : m.pieces) {
                    if (cp.is_image) {
                        spans.push_back({"", true, cp.image_index, cp.num_vis_tokens});
                    } else if (!cp.text.empty()) {
                        q4_push_span(spans, cp.text, false);
                    }
                }
                q4_push_span(spans, "\n", false);
            }
            q4_push_span(spans, "</tool_response>", true);
            if (!next_tool) {
                q4_push_span(spans, "<|im_end|>", true);
                q4_push_span(spans, "\n", false);
            }
        } else if (m.role == "assistant") {
            // Skip orphan empty assistant messages left behind by interrupted/restarted streams
            if (m.content.empty() && m.reasoning.empty() && m.tool_calls.empty()) continue;
            q4_push_span(spans, "<|im_start|>", true);
            q4_push_span(spans, "assistant\n", false);
            if (!m.reasoning.empty()) {
                q4_push_span(spans, "<think>", true);
                q4_push_span(spans, "\n" + m.reasoning + "\n", false);
                q4_push_span(spans, "</think>", true);
                q4_push_span(spans, "\n\n", false);
            }
            q4_push_span(spans, m.content, false);
            for (size_t j = 0; j < m.tool_calls.size(); ++j) {
                const auto& tc = m.tool_calls[j];
                if (j == 0) {
                    if (!m.content.empty()) q4_push_span(spans, "\n\n", false); // coalesces with m.content for exact BPE merge!
                } else {
                    q4_push_span(spans, "\n", false);
                }
                q4_push_span(spans, "<tool_call>", true);
                q4_push_span(spans, "\n<function=" + tc.name + ">\n", false);
                JsonVal args;
                if (q4_parse_tool_args(tc.args_json, args)) {
                    if (args.type == JsonVal::Object) {
                        for (const auto& kv : args.obj) {
                            std::string val_s = (kv.second.type == JsonVal::String) ? kv.second.str : MiniJson::stringify(kv.second);
                            q4_push_span(spans, "<parameter=" + kv.first + ">\n" + val_s + "\n</parameter>\n", false);
                        }
                    } else if (args.type != JsonVal::Null) {
                        std::string val_s = (args.type == JsonVal::String) ? args.str : MiniJson::stringify(args);
                        if (!val_s.empty()) {
                            q4_push_span(spans, "<parameter=value>\n" + val_s + "\n</parameter>\n", false);
                        }
                    }
                }
                q4_push_span(spans, "</function>\n", false);
                q4_push_span(spans, "</tool_call>", true);
            }
            q4_push_span(spans, "<|im_end|>", true);
            q4_push_span(spans, "\n", false);
        }
    }

    q4_push_span(spans, "<|im_start|>", true);
    q4_push_span(spans, "assistant\n", false);
    if (!forced_tool_name.empty()) {
        q4_push_span(spans, "<think>", true);
        q4_push_span(spans, "\n\n", false);
        q4_push_span(spans, "</think>", true);
        q4_push_span(spans, "\n\n", false);
        q4_push_span(spans, "<tool_call>", true);
        q4_push_span(spans, "\n<function=" + forced_tool_name + ">\n", false);
    } else if (reasoning_effort == "none") {
        q4_push_span(spans, "<think>", true);
        q4_push_span(spans, "\n\n", false);
        q4_push_span(spans, "</think>", true);
        q4_push_span(spans, "\n\n", false);
    } else {
        q4_push_span(spans, "<think>", true);
        q4_push_span(spans, "\n", false);
    }
    return spans;
}

struct ParsedQwen4Output {
    std::string content;
    std::string reasoning;
    std::vector<ToolCallItem> tool_calls;
};

// Best-effort Python literal (single-quoted strings, True/False/None) -> strict JSON normalizer
// Only invoked as a fallback when strict JSON parsing fails on array/object tool parameters.
inline bool q4_try_python_literal_to_json(const std::string& s, JsonVal& out) {
    std::string norm;
    norm.reserve(s.size() + 16);
    size_t i = 0, n = s.size();
    bool in_dq = false, in_sq = false;
    while (i < n) {
        char c = s[i];
        if (in_dq) {
            norm.push_back(c);
            if (c == '\\' && i + 1 < n) { norm.push_back(s[++i]); }
            else if (c == '"') { in_dq = false; }
            ++i;
            continue;
        }
        if (in_sq) {
            if (c == '\\' && i + 1 < n) {
                char nx = s[++i];
                if (nx == '\'') norm.push_back('\'');
                else if (nx == '"') { norm.push_back('\\'); norm.push_back('"'); }
                else { norm.push_back('\\'); norm.push_back(nx); }
            } else if (c == '\'') {
                norm.push_back('"');
                in_sq = false;
            } else if (c == '"') {
                norm.push_back('\\');
                norm.push_back('"');
            } else {
                norm.push_back(c);
            }
            ++i;
            continue;
        }
        if (c == '"') { in_dq = true; norm.push_back('"'); ++i; continue; }
        if (c == '\'') { in_sq = true; norm.push_back('"'); ++i; continue; }
        auto is_id = [](char ch) { return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_'; };
        bool prev_ok = (i == 0 || !is_id(s[i - 1]));
        if (prev_ok && i + 4 <= n && s.compare(i, 4, "True") == 0 && (i + 4 == n || !is_id(s[i + 4]))) {
            norm += "true"; i += 4; continue;
        }
        if (prev_ok && i + 5 <= n && s.compare(i, 5, "False") == 0 && (i + 5 == n || !is_id(s[i + 5]))) {
            norm += "false"; i += 5; continue;
        }
        if (prev_ok && i + 4 <= n && s.compare(i, 4, "None") == 0 && (i + 4 == n || !is_id(s[i + 4]))) {
            norm += "null"; i += 4; continue;
        }
        norm.push_back(c);
        ++i;
    }
    return MiniJson::parse(norm, out);
}

inline std::string q4_format_param_val(const std::string& raw_val, const std::string& schema_type) {
    // Trim leading/trailing single newline added by `<parameter=k>\nVAL\n</parameter>`
    std::string v = raw_val;
    if (!v.empty() && v.front() == '\n') v.erase(0, 1);
    if (!v.empty() && v.back() == '\n') v.pop_back();
    if (schema_type == "string") return "\"" + MiniJson::escape(v) + "\"";
    size_t s = 0, e = v.size();
    while (s < e && (v[s] == ' ' || v[s] == '\t' || v[s] == '\r' || v[s] == '\n')) ++s;
    while (e > s && (v[e - 1] == ' ' || v[e - 1] == '\t' || v[e - 1] == '\r' || v[e - 1] == '\n')) --e;
    std::string tr = v.substr(s, e - s);
    std::string tr_low = tr;
    for (char& ch : tr_low) if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
    if (schema_type == "boolean") {
        if (tr_low == "true") return "true";
        if (tr_low == "false") return "false";
    }
    if (schema_type == "boolean" || schema_type == "integer" || schema_type == "number" ||
        schema_type == "object" || schema_type == "array") {
        JsonVal parsed;
        if (!tr.empty() && MiniJson::parse(tr, parsed)) return MiniJson::stringify(parsed);
        if ((schema_type == "object" || schema_type == "array") && !tr.empty() && q4_try_python_literal_to_json(tr, parsed)) {
            return MiniJson::stringify(parsed);
        }
    } else if (schema_type.empty() && !tr.empty()) {
        if (tr_low == "true") return "true";
        if (tr_low == "false") return "false";
        if (tr_low == "null" || tr_low == "none") return "null";
        if (tr[0] == '{' || tr[0] == '[') {
            JsonVal parsed;
            if (MiniJson::parse(tr, parsed)) return MiniJson::stringify(parsed);
            if (q4_try_python_literal_to_json(tr, parsed)) return MiniJson::stringify(parsed);
        } else if ((tr[0] == '-' || (tr[0] >= '0' && tr[0] <= '9')) && !(tr.size() > 1 && tr[0] == '0' && tr[1] != '.')) {
            JsonVal parsed;
            if (MiniJson::parse(tr, parsed) && parsed.type == JsonVal::Number) return MiniJson::stringify(parsed);
        }
    }
    return "\"" + MiniJson::escape(v) + "\"";
}

inline size_t q4_find_think_close(const std::string& text, size_t& out_len) {
    size_t te = text.find("</think>");
    if (te != std::string::npos) { out_len = 8; return te; }
    size_t tn = text.find("</noop>");
    size_t tt = text.find("</thought>");
    if (tn != std::string::npos && (tt == std::string::npos || tn < tt)) { out_len = 7; return tn; }
    if (tt != std::string::npos) { out_len = 10; return tt; }
    out_len = 0;
    return std::string::npos;
}

inline std::string q4_parse_xml_params(const std::string& fbody, const ToolDef* tdef) {
    std::string args = "{";
    bool first = true;
    if (!(tdef && tdef->is_zero_arg)) {
        size_t pp = 0;
        while (pp < fbody.size()) {
            size_t ps = fbody.find("<parameter=", pp);
            if (ps == std::string::npos) break;
            size_t pgt = fbody.find('>', ps + 11);
            if (pgt == std::string::npos) break;
            std::string pname = fbody.substr(ps + 11, pgt - (ps + 11));
            size_t pe = fbody.find("</parameter>", pgt + 1);
            if (pe == std::string::npos) pe = fbody.size();
            std::string pval = fbody.substr(pgt + 1, pe - (pgt + 1));
            std::string stype;
            if (tdef) {
                auto it = tdef->param_types.find(pname);
                if (it != tdef->param_types.end()) stype = it->second;
            }
            if (!first) args += ",";
            first = false;
            args += "\"" + MiniJson::escape(pname) + "\":" + q4_format_param_val(pval, stype);
            pp = (pe < fbody.size()) ? (pe + 12) : fbody.size();
        }
    }
    args += "}";
    return args;
}

inline ParsedQwen4Output parse_qwen4_output(
    const std::string& raw,
    const std::vector<ToolDef>& tools,
    const std::string& req_id,
    const std::string& forced_tool_name,
    bool started_in_think
) {
    ParsedQwen4Output res;
    std::string text = raw;
    if (!forced_tool_name.empty()) {
        text = "<tool_call>\n<function=" + forced_tool_name + ">\n" + text;
    } else if (started_in_think) {
        size_t te_len = 0;
        size_t te = q4_find_think_close(text, te_len);
        if (te != std::string::npos) {
            res.reasoning = text.substr(0, te);
            text = text.substr(te + te_len);
            while (!text.empty() && (text.front() == '\n' || text.front() == '\r')) text.erase(0, 1);
        } else if (!tools.empty()) {
            size_t tc_in = text.find("<tool_call>");
            if (tc_in != std::string::npos) {
                res.reasoning = text.substr(0, tc_in);
                text = text.substr(tc_in);
            } else {
                res.reasoning = text;
                text.clear();
            }
        } else {
            res.reasoning = text;
            text.clear();
        }
    } else {
        // Guard against unexpected `<think>...</think>` emitted when thinking was disabled
        size_t ts = text.find("<think>");
        size_t te = (ts != std::string::npos) ? text.find("</think>", ts + 7) : std::string::npos;
        if (ts != std::string::npos && te != std::string::npos && ts < 8) {
            res.reasoning = text.substr(ts + 7, te - (ts + 7));
            text = text.substr(0, ts) + text.substr(te + 8);
            while (!text.empty() && (text.front() == '\n' || text.front() == '\r')) text.erase(0, 1);
        }
    }

    if (tools.empty() && forced_tool_name.empty()) {
        res.content = std::move(text);
        return res;
    }

    auto find_tdef = [&](const std::string& name) -> const ToolDef* {
        for (const auto& t : tools) if (t.name == name) return &t;
        return nullptr;
    };

    size_t pos = 0;
    while (pos < text.size()) {
        size_t tc_s = text.find("<tool_call>", pos);
        if (tc_s == std::string::npos) {
            res.content += text.substr(pos);
            break;
        }
        res.content += text.substr(pos, tc_s - pos);
        size_t tc_e = text.find("</tool_call>", tc_s + 11);
        size_t end_p = (tc_e != std::string::npos) ? tc_e : text.size();
        std::string blk = text.substr(tc_s + 11, end_p - (tc_s + 11));
        pos = (tc_e != std::string::npos) ? (tc_e + 12) : text.size();

        // Format 1: Official Qwen4 `<function=NAME><parameter=K>V</parameter></function>`
        size_t fpos = 0;
        bool parsed_f1 = false;
        while (fpos < blk.size()) {
            size_t fn_s = blk.find("<function=", fpos);
            if (fn_s == std::string::npos) break;
            size_t fn_gt = blk.find('>', fn_s + 10);
            if (fn_gt == std::string::npos) break;
            std::string fn_name = blk.substr(fn_s + 10, fn_gt - (fn_s + 10));
            size_t fn_e = blk.find("</function>", fn_gt + 1);
            std::string fbody = blk.substr(fn_gt + 1, (fn_e != std::string::npos ? fn_e : blk.size()) - (fn_gt + 1));
            res.tool_calls.push_back({"call_" + req_id + "_" + std::to_string(res.tool_calls.size()), fn_name, q4_parse_xml_params(fbody, find_tdef(fn_name))});
            parsed_f1 = true;
            fpos = (fn_e != std::string::npos) ? (fn_e + 11) : blk.size();
        }
        if (parsed_f1) continue;
        // Format 2: JSON fallback `{"name": ..., "arguments": {...}}`
        size_t js_s = blk.find('{');
        size_t js_e = blk.rfind('}');
        if (js_s != std::string::npos && js_e != std::string::npos && js_e > js_s) {
            JsonVal jtc;
            if (MiniJson::parse(blk.substr(js_s, js_e - js_s + 1), jtc) && jtc.get("name")) {
                std::string fn_name = jtc.get("name")->as_str();
                std::string args = "{}";
                if (const JsonVal* a = jtc.get("arguments")) {
                    if (a->type == JsonVal::String) {
                        JsonVal inner;
                        args = (MiniJson::parse(a->str, inner) && inner.type == JsonVal::Object) ? MiniJson::stringify(inner) : a->str;
                    } else {
                        args = MiniJson::stringify(*a);
                    }
                }
                res.tool_calls.push_back({"call_" + req_id + "_" + std::to_string(res.tool_calls.size()), fn_name, args});
                continue;
            }
        }
        // Unrecognized `<tool_call>` block (e.g. literal example in tutorial/prose): preserve raw text instead of dropping!
        res.content += text.substr(tc_s, pos - tc_s);
    }
    // Format 3 Fallback: `<function_calls><TOOL_NAME><PARAM>VAL</PARAM></TOOL_NAME></function_calls>`
    if (res.tool_calls.empty() && !tools.empty()) {
        size_t fc_s = res.content.find("<function_calls>");
        if (fc_s != std::string::npos) {
            size_t fc_e = res.content.find("</function_calls>", fc_s + 16);
            size_t end_p = (fc_e != std::string::npos) ? fc_e : res.content.size();
            std::string body = res.content.substr(fc_s + 16, end_p - (fc_s + 16));
            std::vector<ToolCallItem> parsed_fc;
            for (const auto& t : tools) {
                std::string open_t = "<" + t.name + ">";
                std::string close_t = "</" + t.name + ">";
                size_t p = 0;
                while ((p = body.find(open_t, p)) != std::string::npos) {
                    size_t pe = body.find(close_t, p + open_t.size());
                    if (pe == std::string::npos) pe = body.size();
                    std::string inner = body.substr(p + open_t.size(), pe - (p + open_t.size()));
                    std::string args = "{";
                    bool first = true;
                    if (!t.is_zero_arg) {
                        size_t ip = 0;
                        while (ip < inner.size()) {
                            size_t lt = inner.find('<', ip);
                            if (lt == std::string::npos) break;
                            size_t gt = inner.find('>', lt + 1);
                            if (gt == std::string::npos) break;
                            std::string tag = inner.substr(lt + 1, gt - (lt + 1));
                            if (tag.empty() || tag[0] == '/') { ip = gt + 1; continue; }
                            std::string ctag = "</" + tag + ">";
                            size_t ce = inner.find(ctag, gt + 1);
                            if (ce == std::string::npos) { ip = gt + 1; continue; }
                            std::string val = inner.substr(gt + 1, ce - (gt + 1));
                            std::string stype;
                            auto it = t.param_types.find(tag);
                            if (it != t.param_types.end()) stype = it->second;
                            if (!first) args += ",";
                            first = false;
                            args += "\"" + MiniJson::escape(tag) + "\":" + q4_format_param_val(val, stype);
                            ip = ce + ctag.size();
                        }
                    }
                    args += "}";
                    parsed_fc.push_back({"call_" + req_id + "_" + std::to_string(parsed_fc.size()), t.name, args});
                    p = (pe < body.size()) ? (pe + close_t.size()) : body.size();
                }
            }
            if (!parsed_fc.empty()) {
                res.tool_calls = std::move(parsed_fc);
                std::string before = res.content.substr(0, fc_s);
                std::string after = (fc_e != std::string::npos) ? res.content.substr(fc_e + 17) : "";
                res.content = before + after;
            }
        }
    }
    // Format 4 Fallback: Bare `<function=NAME>...</function>` without `<tool_call>` wrapper
    if (res.tool_calls.empty() && !tools.empty()) {
        size_t bf_s = res.content.find("<function=");
        if (bf_s != std::string::npos) {
            std::string rebuilt;
            size_t p = 0;
            while (p < res.content.size()) {
                size_t fs = res.content.find("<function=", p);
                if (fs == std::string::npos) { rebuilt += res.content.substr(p); break; }
                size_t fgt = res.content.find('>', fs + 10);
                if (fgt == std::string::npos) { rebuilt += res.content.substr(p); break; }
                std::string fn_name = res.content.substr(fs + 10, fgt - (fs + 10));
                const ToolDef* tdef = find_tdef(fn_name);
                if (!tdef) { rebuilt += res.content.substr(p, fgt + 1 - p); p = fgt + 1; continue; }
                rebuilt += res.content.substr(p, fs - p);
                size_t fe = res.content.find("</function>", fgt + 1);
                std::string fbody = res.content.substr(fgt + 1, (fe != std::string::npos ? fe : res.content.size()) - (fgt + 1));
                res.tool_calls.push_back({"call_" + req_id + "_" + std::to_string(res.tool_calls.size()), fn_name, q4_parse_xml_params(fbody, tdef)});
                p = (fe != std::string::npos) ? (fe + 11) : res.content.size();
            }
            if (!res.tool_calls.empty()) res.content = std::move(rebuilt);
        }
    }
    // Format 5 Fallback: DeepSeek DSML (`<｜DSML｜function_calls>` / `<|DSML|function_calls>`) zero-leak guard
    if (res.tool_calls.empty() && !tools.empty()) {
        for (const std::string& pfx : {std::string("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C"), std::string("<|DSML|")}) {
            std::string fc_open = pfx + "function_calls>";
            std::string fc_close = "</" + pfx.substr(1) + "function_calls>";
            size_t ds = res.content.find(fc_open);
            if (ds == std::string::npos) continue;
            size_t de = res.content.find(fc_close, ds + fc_open.size());
            size_t end_p = (de != std::string::npos) ? de : res.content.size();
            std::string body = res.content.substr(ds + fc_open.size(), end_p - (ds + fc_open.size()));
            std::string inv_open = pfx + "invoke ";
            std::string inv_close = "</" + pfx.substr(1) + "invoke>";
            std::string par_open = pfx + "parameter ";
            std::string par_close = "</" + pfx.substr(1) + "parameter>";
            auto extract_attr = [](const std::string& tag, const std::string& attr) -> std::string {
                size_t k = tag.find(attr + "=\"");
                if (k == std::string::npos) return "";
                k += attr.size() + 2;
                size_t ke = tag.find('"', k);
                return (ke != std::string::npos) ? tag.substr(k, ke - k) : "";
            };
            size_t ip = 0;
            while (ip < body.size()) {
                size_t is = body.find(inv_open, ip);
                if (is == std::string::npos) break;
                size_t igt = body.find('>', is + inv_open.size());
                if (igt == std::string::npos) break;
                std::string fn_name = extract_attr(body.substr(is, igt - is), "name");
                size_t ie = body.find(inv_close, igt + 1);
                std::string ibody = body.substr(igt + 1, (ie != std::string::npos ? ie : body.size()) - (igt + 1));
                const ToolDef* tdef = find_tdef(fn_name);
                if (!fn_name.empty()) {
                    std::string args = "{";
                    bool first = true;
                    size_t pp = 0;
                    while (pp < ibody.size()) {
                        size_t ps = ibody.find(par_open, pp);
                        if (ps == std::string::npos) break;
                        size_t pgt = ibody.find('>', ps + par_open.size());
                        if (pgt == std::string::npos) break;
                        std::string pname = extract_attr(ibody.substr(ps, pgt - ps), "name");
                        size_t pe = ibody.find(par_close, pgt + 1);
                        if (pe == std::string::npos) pe = ibody.size();
                        std::string pval = ibody.substr(pgt + 1, pe - (pgt + 1));
                        std::string stype;
                        if (tdef) { auto it = tdef->param_types.find(pname); if (it != tdef->param_types.end()) stype = it->second; }
                        if (!pname.empty()) {
                            if (!first) args += ",";
                            first = false;
                            args += "\"" + MiniJson::escape(pname) + "\":" + q4_format_param_val(pval, stype);
                        }
                        pp = (pe < ibody.size()) ? (pe + par_close.size()) : ibody.size();
                    }
                    args += "}";
                    res.tool_calls.push_back({"call_" + req_id + "_" + std::to_string(res.tool_calls.size()), fn_name, args});
                }
                ip = (ie != std::string::npos) ? (ie + inv_close.size()) : body.size();
            }
            if (!res.tool_calls.empty()) {
                res.content = res.content.substr(0, ds) + ((de != std::string::npos) ? res.content.substr(de + fc_close.size()) : "");
                break;
            }
        }
    }
    // Format 6 Fallback: Bare/fenced JSON array `[{"name":..., "arguments":...}, ...]` matching declared tools
    if (res.tool_calls.empty() && !tools.empty()) {
        size_t a_s = res.content.find('['), a_e = res.content.rfind(']');
        if (a_s != std::string::npos && a_e != std::string::npos && a_e > a_s) {
            JsonVal arr;
            if (MiniJson::parse(res.content.substr(a_s, a_e - a_s + 1), arr) && arr.type == JsonVal::Array && !arr.arr.empty()) {
                std::vector<ToolCallItem> parsed_arr;
                bool all_valid = true;
                for (const auto& el : arr.arr) {
                    if (el.type != JsonVal::Object || !el.get("name") || !find_tdef(el.get("name")->as_str())) { all_valid = false; break; }
                    std::string fn_name = el.get("name")->as_str();
                    std::string args = "{}";
                    if (const JsonVal* a = el.get("arguments")) {
                        if (a->type == JsonVal::String) {
                            JsonVal inner;
                            args = (MiniJson::parse(a->str, inner) && inner.type == JsonVal::Object) ? MiniJson::stringify(inner) : a->str;
                        } else {
                            args = MiniJson::stringify(*a);
                        }
                    }
                    parsed_arr.push_back({"call_" + req_id + "_" + std::to_string(parsed_arr.size()), fn_name, args});
                }
                if (all_valid && !parsed_arr.empty()) {
                    res.tool_calls = std::move(parsed_arr);
                    res.content.clear();
                }
            }
        }
    }
    // Trim surrounding whitespace on content if tool_calls are present
    if (!res.tool_calls.empty()) {
        size_t a = res.content.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) res.content.clear();
        else {
            size_t b = res.content.find_last_not_of(" \t\r\n");
            res.content = res.content.substr(a, b - a + 1);
        }
    }
    return res;
}

// Strip accidental markdown fences or surrounding prose when `response_format` requests strict JSON (`json_object` / `json_schema`).
inline void q4_normalize_json_response(std::string& content, bool require_object) {
    auto trim_ws = [](std::string s) -> std::string {
        size_t a = s.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) return "";
        size_t b = s.find_last_not_of(" \t\r\n");
        return s.substr(a, b - a + 1);
    };
    std::string cur = trim_ws(content);
    if (cur.empty()) return;

    auto ok_json = [&](const std::string& cand) -> bool {
        JsonVal v;
        if (!MiniJson::parse(cand, v)) return false;
        return !require_object || v.type == JsonVal::Object;
    };
    if (ok_json(cur)) { content = std::move(cur); return; }

    // 1. Unwrap outer markdown code fence: ```json\n...\n``` or ```\n...\n```
    if (cur.rfind("```", 0) == 0) {
        size_t nl = cur.find('\n');
        size_t end_f = cur.rfind("```");
        if (nl != std::string::npos && end_f != std::string::npos && end_f > nl) {
            std::string inner = trim_ws(cur.substr(nl + 1, end_f - (nl + 1)));
            if (ok_json(inner)) { content = std::move(inner); return; }
            cur = std::move(inner);
        }
    }

    // 2. Scan for the first balanced JSON object (or array when !require_object) that parses cleanly
    for (size_t i = 0; i < cur.size(); ++i) {
        char open_c = cur[i];
        if (open_c != '{' && (require_object || open_c != '[')) continue;
        char close_c = (open_c == '{') ? '}' : ']';
        int depth = 0;
        bool in_str = false, esc = false;
        for (size_t j = i; j < cur.size(); ++j) {
            char ch = cur[j];
            if (in_str) {
                if (esc) { esc = false; }
                else if (ch == '\\') { esc = true; }
                else if (ch == '"') { in_str = false; }
            } else {
                if (ch == '"') in_str = true;
                else if (ch == open_c) ++depth;
                else if (ch == close_c) {
                    if (--depth == 0) {
                        std::string sub = cur.substr(i, j - i + 1);
                        if (ok_json(sub)) { content = std::move(sub); return; }
                        break;
                    }
                }
            }
        }
    }
}

} // namespace mayun_q4
