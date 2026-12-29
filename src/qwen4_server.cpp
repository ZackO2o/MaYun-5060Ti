#include "qwen4_engine.h"
#include "qwen4_protocol.h"
#include "qwen4_vision.h"
#include "mayun_tokenizer.h"

#include <sys/socket.h>
#include <sys/stat.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <csignal>
#include <ctime>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <chrono>
#include <memory>
#include <algorithm>

namespace mayun_q4 {

static std::string sanitize_utf8_lossy(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80) { out.push_back((char)c); ++i; continue; }
        size_t need = 0;
        if ((c & 0xE0) == 0xC0 && c >= 0xC2) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0 && c <= 0xF4) need = 4;
        bool ok = (need > 0 && i + need <= n);
        for (size_t k = 1; ok && k < need; ++k) {
            if (((unsigned char)s[i + k] & 0xC0) != 0x80) ok = false;
        }
        if (ok) { out.append(s, i, need); i += need; }
        else { out.append("\xEF\xBF\xBD"); ++i; }
    }
    return out;
}

static size_t valid_utf8_prefix_len(const std::string& buf) {
    size_t i = 0, n = buf.size();
    while (i < n) {
        unsigned char c = (unsigned char)buf[i];
        size_t need = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : ((c & 0xF8) == 0xF0 ? 4 : 1)));
        if (i + need > n) break;
        i += need;
    }
    return i;
}

static bool find_earliest_stop(const std::string& text, const std::vector<std::string>& stops, size_t& out_pos, std::string* matched = nullptr) {
    if (stops.empty() || text.empty()) return false;
    bool found = false;
    size_t best = std::string::npos;
    std::string bseq;
    for (const auto& s : stops) {
        if (s.empty()) continue;
        size_t p = text.find(s);
        if (p != std::string::npos && (!found || p < best)) { found = true; best = p; bseq = s; }
    }
    if (found) { out_pos = best; if (matched) *matched = bseq; }
    return found;
}

struct InferRequest {
    std::string req_id;
    std::string model_name;
    int64_t created_ts = 0;
    bool is_anthropic = false;
    bool is_completions = false;
    bool echo_prompt = false;
    bool want_prompt_logprobs = false;
    bool ignore_eos = false;
    std::string cache_salt;
    int cached_prompt_tokens = 0;
    bool stream = false;
    bool include_usage = false;
    int max_tokens = 8192;
    float temperature = 0.0f;
    float top_p = 0.95f;
    std::string reasoning_effort = "none";
    int thinking_budget = 0; // 0 = auto anti-overthinking safety net; >0 = explicit user budget
    std::string response_format_type; // "", "json_object", "json_schema"

    std::vector<ToolDef> tools;
    std::string forced_tool_name;
    bool tool_required = false;
    bool started_in_think = false;
    std::vector<std::string> stop_seqs;
    size_t max_stop_len = 0;

    std::vector<int32_t> prompt_ids;
    std::vector<float> prompt_logprobs;

    // Native 27-layer Qwen4-VL BF16 Vision embeddings & prefix-cache image identity stamps
    std::vector<Q4VisionCacheEntry> vis_entries;
    std::vector<uint64_t> vis_hashes;
    std::vector<Qwen4Engine::VisualSplice> vis_splices;
    std::vector<std::pair<int, uint64_t>> img_stamps;

    std::mutex mtx;
    std::condition_variable cv;
    std::vector<int32_t> out_tokens;
    size_t read_cursor = 0;
    bool finished = false;
    std::atomic<bool> cancelled{false};
    bool stopped_by_seq = false;
    std::string matched_stop_seq;
    std::string finish_reason = "stop";
    std::atomic<int>  reasoning_tokens{0};
    std::atomic<bool> thinking_forced_close{false};
    std::atomic<bool> loop_broken{false};
    std::chrono::steady_clock::time_point t_enqueued{std::chrono::steady_clock::now()};
    std::chrono::steady_clock::time_point t_first_tok{};
    bool has_first_tok = false;
    bool used_exclusive = false;
    const char* loop_reason = "none";
};

// 100% Original MaYun V1.0.0 5-State Hysteresis Host-Memory Pressure Guard (0-fork /proc/meminfo, 250ms cache!)
class PressureMonitor {
public:
    enum Level : int { Normal = 0, Elevated = 1, Protect = 2, Drain = 3, Emergency = 4 };

    Level sample(int64_t* out_avail_mib = nullptr) {
        auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        int64_t prev_ms = last_ms_.load(std::memory_order_relaxed);
        if (now_ms - prev_ms < 250 && prev_ms != 0) {
            if (out_avail_mib) *out_avail_mib = avail_mib_.load(std::memory_order_relaxed);
            return (Level)level_.load(std::memory_order_relaxed);
        }
        std::lock_guard<std::mutex> lk(mtx_);
        prev_ms = last_ms_.load(std::memory_order_relaxed);
        if (now_ms - prev_ms < 250 && prev_ms != 0) {
            if (out_avail_mib) *out_avail_mib = avail_mib_.load(std::memory_order_relaxed);
            return (Level)level_.load(std::memory_order_relaxed);
        }
        int64_t avail_kb = -1;
        std::ifstream ifs("/proc/meminfo");
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.rfind("MemAvailable:", 0) == 0) {
                const char* p = line.c_str() + 13;
                while (*p == ' ' || *p == '\t') ++p;
                avail_kb = strtoll(p, nullptr, 10);
                break;
            }
        }
        if (avail_kb > 0) {
            int64_t mib = avail_kb / 1024;
            avail_mib_.store(mib, std::memory_order_relaxed);
            int cur = level_.load(std::memory_order_relaxed);
            // Hysteresis thresholds (+512 MiB recovery margin prevents flapping!)
            int nxt = cur;
            if (mib < 1024) nxt = Emergency;
            else if (mib < 2048) nxt = (cur == Emergency && mib < 1536) ? Emergency : Drain;
            else if (mib < 3072) nxt = (cur >= Drain && mib < 2560) ? Drain : Protect;
            else if (mib < 4096) nxt = (cur >= Protect && mib < 3584) ? Protect : Elevated;
            else nxt = (cur >= Elevated && mib < 4608) ? Elevated : Normal;
            level_.store(nxt, std::memory_order_relaxed);
        }
        last_ms_.store(now_ms, std::memory_order_relaxed);
        if (out_avail_mib) *out_avail_mib = avail_mib_.load(std::memory_order_relaxed);
        return (Level)level_.load(std::memory_order_relaxed);
    }

    static const char* level_name(Level lv) {
        switch (lv) {
            case Normal:    return "Normal";
            case Elevated:  return "Elevated";
            case Protect:   return "Protect";
            case Drain:     return "Drain";
            case Emergency: return "Emergency";
        }
        return "Normal";
    }

private:
    std::mutex mtx_;
    std::atomic<int64_t> last_ms_{0};
    std::atomic<int64_t> avail_mib_{16384};
    std::atomic<int>     level_{Normal};
};

static bool detect_trigram_soft_loop(const std::string& win) {
    // Unified EN word + CJK glyph 3-gram repetition detector (>=180 trigrams & >=0.55 duplicate ratio)
    std::vector<uint64_t> units;
    units.reserve(512);
    size_t i = 0, n = win.size();
    while (i < n) {
        unsigned char c = (unsigned char)win[i];
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_') {
            uint64_t h = 14695981039346656037ULL;
            while (i < n) {
                unsigned char ch = (unsigned char)win[i];
                if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_')) break;
                if (ch >= 'A' && ch <= 'Z') ch = (unsigned char)(ch + 32);
                h ^= ch; h *= 1099511628211ULL;
                ++i;
            }
            units.push_back(h);
        } else if (c >= 0xE4 && c <= 0xE9 && i + 2 < n) {
            // 3-byte UTF-8 CJK Unified Ideograph
            uint64_t g = ((uint64_t)c << 16) | ((uint64_t)(unsigned char)win[i + 1] << 8) | (uint64_t)(unsigned char)win[i + 2];
            units.push_back(g ^ 0x9E3779B97F4A7C15ULL);
            i += 3;
        } else {
            ++i;
        }
    }
    if (units.size() < 202) return false;
    size_t total_tri = units.size() - 2;
    std::unordered_set<uint64_t> seen;
    seen.reserve(total_tri);
    size_t dup = 0;
    for (size_t k = 0; k < total_tri; ++k) {
        uint64_t th = units[k] ^ (units[k + 1] * 0xBF58476D1CE4E5B9ULL) ^ (units[k + 2] * 0x94D049BB133111EBULL);
        if (!seen.insert(th).second) ++dup;
    }
    return ((double)dup / (double)total_tri) >= 0.60;
}

class Qwen4HttpServer {
public:
    Qwen4HttpServer(Qwen4Engine* eng, mayun::MaYunTokenizer* tok, Qwen4VisionEncoder* vis, const std::string& model_id, int max_slots, int max_ctx)
        : eng_(eng), tok_(tok), vis_(vis), model_id_(model_id), max_slots_(max_slots), max_ctx_(max_ctx) {}

    void run(const std::string& host, int port) {
        running_ = true;
        sched_thread_ = std::thread(&Qwen4HttpServer::scheduler_loop, this);

        int sfd = socket(AF_INET, SOCK_STREAM, 0);
        int opt = 1;
        setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
        if (bind(sfd, (sockaddr*)&addr, sizeof(addr)) < 0) { perror("[MaYun V1.0.0] bind failed"); return; }
        listen(sfd, 256);
        printf("[MaYun V1.0.0 Qwen4-35B Server] Listening on http://%s:%d (1M Context + 27L-BF16-Vision + 3D-MRoPE + MoE-TETRIS-L2 + SmartPrecision + Certified-Q2-LM(M<=64,K<=64) + AllSlot-Batched-DFlash2-SurvivalK + CopyWin16 + Pinned-VRAM-Prefix + 5-State-Pressure + C=%d)\n",
               host.c_str(), port, max_slots_);
        fflush(stdout);

        listen_fd_.store(sfd, std::memory_order_relaxed);
        static constexpr int MAX_ACTIVE_CONNS = 128;
        while (running_ && !draining_.load(std::memory_order_relaxed)) {
            sockaddr_in cli{}; socklen_t clen = sizeof(cli);
            int cfd = accept(sfd, (sockaddr*)&cli, &clen);
            if (cfd < 0) continue;
            if (draining_.load(std::memory_order_relaxed)) {
                send_json(cfd, 503, "Service Unavailable", "{\"error\":{\"message\":\"Server restarting, please retry shortly\"}}");
                close(cfd);
                break;
            }
            if (active_conns_.load(std::memory_order_relaxed) >= MAX_ACTIVE_CONNS) {
                send_json(cfd, 503, "Service Unavailable", "{\"error\":{\"message\":\"Server busy (max concurrent connections reached)\"}}");
                close(cfd);
                continue;
            }
            int one = 1; setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            timeval rtv{30, 0}, stv{30, 0};
            setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
            setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
            active_conns_.fetch_add(1, std::memory_order_relaxed);
            std::thread([this, cfd]() {
                handle_client(cfd);
                active_conns_.fetch_sub(1, std::memory_order_relaxed);
            }).detach();
        }
        close(sfd);
        listen_fd_.store(-1, std::memory_order_relaxed);
        // Graceful shutdown drain: wait up to 8s for in-flight requests to finish cleanly before stopping scheduler!
        for (int w = 0; w < 80 && active_conns_.load(std::memory_order_relaxed) > 0; ++w) {
            usleep(100000);
        }
        running_ = false;
        sched_cv_.notify_all();
        if (sched_thread_.joinable()) sched_thread_.join();
    }

    void request_graceful_shutdown() {
        draining_.store(true, std::memory_order_relaxed);
        int fd = listen_fd_.load(std::memory_order_relaxed);
        if (fd >= 0) shutdown(fd, SHUT_RDWR);
    }

private:
    Qwen4Engine* eng_;
    mayun::MaYunTokenizer* tok_;
    Qwen4VisionEncoder* vis_;
    std::string model_id_;
    int max_slots_;
    int max_ctx_;

    std::atomic<bool> running_{false};
    std::atomic<bool> draining_{false};
    std::atomic<int>  listen_fd_{-1};
    std::atomic<uint64_t> req_counter_{0};
    std::atomic<uint64_t> thinking_forced_closes_{0};
    std::atomic<uint64_t> loop_breaks_{0};
    std::atomic<int> in_flight_parse_{0};
    std::atomic<int> active_conns_{0};
    std::mutex queue_mtx_;
    std::condition_variable sched_cv_;
    std::vector<std::shared_ptr<InferRequest>> pending_;
    std::atomic<int> pending_count_{0};
    std::thread sched_thread_;
    PressureMonitor pressure_;

    // Hot-reloadable API Key Auth (MAYUN_API_KEYS env + /etc/mayun/api_keys.txt mtime check every 3s, 0-downtime!)
    std::mutex auth_mtx_;
    std::vector<std::string> api_keys_;
    std::string keys_file_path_;
    time_t keys_file_mtime_ = 0;
    bool keys_file_exists_ = false;
    std::chrono::steady_clock::time_point last_auth_check_{};

    static bool ct_eq(const std::string& a, const std::string& b) {
        if (a.size() != b.size()) return false;
        unsigned char diff = 0;
        for (size_t i = 0; i < a.size(); ++i) diff |= (unsigned char)(a[i] ^ b[i]);
        return diff == 0;
    }

    static std::string trim_ascii(const std::string& s) {
        size_t a = 0, b = s.size();
        while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
        return s.substr(a, b - a);
    }

    void reload_api_keys_locked() {
        api_keys_.clear();
        if (const char* env_k = getenv("MAYUN_API_KEYS"); env_k && *env_k) {
            std::string s(env_k);
            size_t p = 0;
            while (p <= s.size()) {
                size_t c = s.find(',', p);
                std::string tok = trim_ascii(c == std::string::npos ? s.substr(p) : s.substr(p, c - p));
                if (!tok.empty()) api_keys_.push_back(std::move(tok));
                if (c == std::string::npos) break;
                p = c + 1;
            }
        }
        if (keys_file_path_.empty()) {
            const char* kf = getenv("MAYUN_API_KEYS_FILE");
            keys_file_path_ = (kf && *kf) ? std::string(kf) : std::string("/etc/mayun/api_keys.txt");
        }
        struct stat st{};
        if (stat(keys_file_path_.c_str(), &st) == 0) {
            keys_file_exists_ = true;
            keys_file_mtime_ = st.st_mtime;
            std::ifstream ifs(keys_file_path_);
            std::string line;
            while (std::getline(ifs, line)) {
                size_t hash = line.find('#');
                if (hash != std::string::npos) line.resize(hash);
                std::string k = trim_ascii(line);
                if (!k.empty()) api_keys_.push_back(std::move(k));
            }
        } else {
            keys_file_exists_ = false;
            keys_file_mtime_ = 0;
        }
    }

    void maybe_reload_api_keys_locked() {
        auto now = std::chrono::steady_clock::now();
        if (last_auth_check_.time_since_epoch().count() == 0 ||
            std::chrono::duration_cast<std::chrono::seconds>(now - last_auth_check_).count() >= 3) {
            last_auth_check_ = now;
            if (keys_file_path_.empty()) {
                reload_api_keys_locked();
            } else {
                struct stat st{};
                bool ex = (stat(keys_file_path_.c_str(), &st) == 0);
                if (ex != keys_file_exists_ || (ex && st.st_mtime != keys_file_mtime_)) {
                    reload_api_keys_locked();
                }
            }
        }
    }

    bool verify_api_key(const std::string& provided) {
        std::lock_guard<std::mutex> lk(auth_mtx_);
        maybe_reload_api_keys_locked();
        if (api_keys_.empty()) return true; // Open mode when no keys configured
        if (provided.empty()) return false;
        for (const auto& k : api_keys_) {
            if (ct_eq(provided, k)) return true;
        }
        return false;
    }

    bool auth_enabled() {
        std::lock_guard<std::mutex> lk(auth_mtx_);
        maybe_reload_api_keys_locked();
        return !api_keys_.empty();
    }

    bool send_all(int fd, const char* data, size_t len) {
        size_t sent = 0;
        while (sent < len) {
            ssize_t w = send(fd, data + sent, len - sent, MSG_NOSIGNAL);
            if (w <= 0) return false;
            sent += (size_t)w;
        }
        return true;
    }

    void send_json(int fd, int code, const std::string& stxt, const std::string& body, const std::string& req_id = "", const std::string& extra_hdrs = "") {
        std::string hdr = "HTTP/1.1 " + std::to_string(code) + " " + stxt + "\r\n"
                          "Content-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\n" +
                          (!req_id.empty() ? ("X-Request-Id: " + req_id + "\r\n") : "") +
                          extra_hdrs +
                          "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n";
        send_all(fd, hdr.data(), hdr.size());
        send_all(fd, body.data(), body.size());
    }

    static bool is_http_tchar(unsigned char c) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) return true;
        switch (c) {
            case '!': case '#': case '$': case '%': case '&': case '\'': case '*':
            case '+': case '-': case '.': case '^': case '_': case '`': case '|': case '~':
                return true;
            default: return false;
        }
    }

    static bool validate_header_line_syntax(const std::string& line, std::string& name_lo, std::string& val_trim) {
        if (line.empty()) return false;
        // Reject obs-fold (leading SP or HTAB) per RFC 9112 §5.2
        if (line[0] == ' ' || line[0] == '\t') return false;
        size_t col = line.find(':');
        if (col == std::string::npos || col == 0) return false;
        // Require RFC 9112 token field-name immediately followed by ':' (rejects "Content-Length : 5")
        name_lo.resize(col);
        for (size_t i = 0; i < col; ++i) {
            unsigned char c = (unsigned char)line[i];
            if (!is_http_tchar(c)) return false;
            name_lo[i] = (c >= 'A' && c <= 'Z') ? (char)(c + 32) : (char)c;
        }
        size_t vs = col + 1, ve = line.size();
        while (vs < ve && (line[vs] == ' ' || line[vs] == '\t')) ++vs;
        while (ve > vs && (line[ve - 1] == ' ' || line[ve - 1] == '\t')) --ve;
        for (size_t i = vs; i < ve; ++i) {
            unsigned char c = (unsigned char)line[i];
            if ((c < 0x20 && c != '\t') || c == 0x7F) return false;
        }
        val_trim = line.substr(vs, ve - vs);
        return true;
    }

    bool read_http(int fd, std::string& method, std::string& path, std::string& body, std::string& auth_key, int& err_st) {
        auth_key.clear();
        static constexpr size_t MAX_BODY = 64ULL * 1024 * 1024;
        static constexpr size_t MAX_HDR_BYTES = 128 * 1024;
        static constexpr int    MAX_HDR_LINES = 128;
        err_st = 400;
        std::string raw; raw.reserve(8192); char buf[16384];
        size_t hdr_end = std::string::npos;
        while (hdr_end == std::string::npos) {
            ssize_t r = recv(fd, buf, sizeof(buf), 0);
            if (r <= 0) { if (raw.empty()) err_st = 0; return false; }
            raw.append(buf, (size_t)r);
            hdr_end = raw.find("\r\n\r\n");
            if (raw.size() > MAX_HDR_BYTES && hdr_end == std::string::npos) { err_st = 431; return false; }
        }
        if (hdr_end > MAX_HDR_BYTES) { err_st = 431; return false; }

        // Parse request line strictly
        size_t rl_end = raw.find("\r\n");
        if (rl_end == std::string::npos || rl_end > hdr_end) return false;
        std::string req_line = raw.substr(0, rl_end);
        size_t sp1 = req_line.find(' '), sp2 = (sp1 != std::string::npos) ? req_line.find(' ', sp1 + 1) : std::string::npos;
        if (sp1 == std::string::npos || sp2 == std::string::npos || sp1 == 0 || sp2 <= sp1 + 1) return false;
        method = req_line.substr(0, sp1);
        path   = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
        std::string ver = req_line.substr(sp2 + 1);
        if (ver.rfind("HTTP/1.", 0) != 0) return false;
        size_t qp = path.find('?'); if (qp != std::string::npos) path.resize(qp);

        // Parse header lines strictly per RFC 9112 (rejects CL+TE, dup CL/TE, obs-fold, colon-space)
        bool has_cl = false, has_te = false, te_chunked = false, expect_100 = false;
        size_t cl = 0;
        int n_hdrs = 0;
        size_t pos = rl_end + 2;
        while (pos < hdr_end) {
            if (++n_hdrs > MAX_HDR_LINES) { err_st = 431; return false; }
            size_t eol = raw.find("\r\n", pos);
            if (eol == std::string::npos || eol > hdr_end) eol = hdr_end;
            std::string line = raw.substr(pos, eol - pos);
            pos = (eol < hdr_end) ? (eol + 2) : hdr_end;
            std::string hname, hval;
            if (!validate_header_line_syntax(line, hname, hval)) { err_st = 400; return false; }
            if (hname == "content-length") {
                if (has_cl || hval.empty()) { err_st = 400; return false; }
                size_t parsed_cl = 0;
                for (char ch : hval) {
                    if (ch < '0' || ch > '9') { err_st = 400; return false; }
                    size_t d = (size_t)(ch - '0');
                    if (parsed_cl > (MAX_BODY - d) / 10) { err_st = 413; return false; }
                    parsed_cl = parsed_cl * 10 + d;
                }
                has_cl = true;
                cl = parsed_cl;
            } else if (hname == "transfer-encoding") {
                if (has_te) { err_st = 400; return false; }
                has_te = true;
                std::string lv = hval;
                std::transform(lv.begin(), lv.end(), lv.begin(), ::tolower);
                if (lv == "chunked") te_chunked = true;
                else { err_st = 400; return false; }
            } else if (hname == "expect") {
                std::string lv = hval;
                std::transform(lv.begin(), lv.end(), lv.begin(), ::tolower);
                if (lv == "100-continue") expect_100 = true;
            } else if (hname == "authorization") {
                if (hval.size() > 7) {
                    std::string pfx = hval.substr(0, 7);
                    std::transform(pfx.begin(), pfx.end(), pfx.begin(), ::tolower);
                    if (pfx == "bearer ") auth_key = trim_ascii(hval.substr(7));
                }
            } else if (hname == "x-api-key") {
                if (auth_key.empty()) auth_key = trim_ascii(hval);
            }
        }
        if (has_cl && has_te) { err_st = 400; return false; }
        if (expect_100) {
            const char* c = "HTTP/1.1 100 Continue\r\n\r\n"; send_all(fd, c, strlen(c));
        }

        if (te_chunked) {
            std::string rem = raw.substr(hdr_end + 4); body.clear();
            auto need_b = [&](size_t n) {
                while (rem.size() < n) { ssize_t r = recv(fd, buf, sizeof(buf), 0); if (r <= 0) return false; rem.append(buf, (size_t)r); }
                return true;
            };
            while (true) {
                size_t cr = std::string::npos;
                while ((cr = rem.find("\r\n")) == std::string::npos) {
                    if (rem.size() > 256) { err_st = 400; return false; }
                    ssize_t r = recv(fd, buf, sizeof(buf), 0); if (r <= 0) return false; rem.append(buf, (size_t)r);
                }
                std::string sz_line = rem.substr(0, cr);
                rem.erase(0, cr + 2);
                size_t semi = sz_line.find(';');
                if (semi != std::string::npos) sz_line.resize(semi);
                while (!sz_line.empty() && (sz_line.back() == ' ' || sz_line.back() == '\t')) sz_line.pop_back();
                if (sz_line.empty()) { err_st = 400; return false; }
                size_t csz = 0;
                for (char ch : sz_line) {
                    size_t d = 0;
                    if (ch >= '0' && ch <= '9') d = (size_t)(ch - '0');
                    else if (ch >= 'a' && ch <= 'f') d = (size_t)(ch - 'a' + 10);
                    else if (ch >= 'A' && ch <= 'F') d = (size_t)(ch - 'A' + 10);
                    else { err_st = 400; return false; }
                    if (csz > (MAX_BODY - d) / 16) { err_st = 413; return false; }
                    csz = csz * 16 + d;
                }
                if (csz == 0) {
                    // Validate optional chunked trailers per RFC 9112 §7.1.2
                    int n_tr = 0;
                    while (true) {
                        size_t tcr = std::string::npos;
                        while ((tcr = rem.find("\r\n")) == std::string::npos) {
                            if (rem.size() > 8192) { err_st = 400; return false; }
                            ssize_t r = recv(fd, buf, sizeof(buf), 0); if (r <= 0) return false; rem.append(buf, (size_t)r);
                        }
                        std::string tline = rem.substr(0, tcr);
                        rem.erase(0, tcr + 2);
                        if (tline.empty()) break;
                        if (++n_tr > MAX_HDR_LINES) { err_st = 431; return false; }
                        std::string tn, tv;
                        if (!validate_header_line_syntax(tline, tn, tv)) { err_st = 400; return false; }
                    }
                    break;
                }
                if (body.size() + csz > MAX_BODY) { err_st = 413; return false; }
                if (!need_b(csz + 2)) return false;
                if (rem[csz] != '\r' || rem[csz + 1] != '\n') { err_st = 400; return false; }
                body.append(rem.data(), csz); rem.erase(0, csz + 2);
            }
            return true;
        }
        body = raw.substr(hdr_end + 4);
        if (cl > body.size()) body.reserve(cl);
        while (body.size() < cl) {
            ssize_t r = recv(fd, buf, std::min(sizeof(buf), cl - body.size()), 0);
            if (r <= 0) return false;
            body.append(buf, (size_t)r);
        }
        if (body.size() > cl) body.resize(cl);
        return true;
    }

    static bool extract_image_bytes(const std::string& url, std::vector<uint8_t>& out, std::string& err) {
        if (url.empty()) { err = "Empty image URL"; return false; }
        if (url.rfind("data:", 0) == 0) {
            size_t comma = url.find(',');
            if (comma == std::string::npos) { err = "Malformed data: URI"; return false; }
            std::string b64 = url.substr(comma + 1);
            if (!Qwen4VisionEncoder::decode_base64(b64, out) || out.empty()) {
                err = "Invalid base64 image payload";
                return false;
            }
            return true;
        }
        static bool allow_local_files = (getenv("MAYUN_ALLOW_LOCAL_FILES") != nullptr && atoi(getenv("MAYUN_ALLOW_LOCAL_FILES")) != 0);
        if (allow_local_files && (url.rfind("file://", 0) == 0 || url[0] == '/')) {
            std::string fpath = (url.rfind("file://", 0) == 0) ? url.substr(7) : url;
            std::ifstream ifs(fpath, std::ios::binary | std::ios::ate);
            if (!ifs) { err = "Cannot open local image file"; return false; }
            std::streamsize sz = ifs.tellg();
            if (sz <= 0 || sz > 32 * 1024 * 1024) { err = "Local image size invalid (>32 MiB)"; return false; }
            ifs.seekg(0);
            out.resize((size_t)sz);
            if (!ifs.read(reinterpret_cast<char*>(out.data()), sz)) { err = "Failed reading local image"; return false; }
            return true;
        }
        err = "Unsupported image URL scheme (use data:image/...;base64,...)";
        return false;
    }

    static void extract_param_types(const JsonVal* params, std::unordered_map<std::string, std::string>& out) {
        if (!params || params->type != JsonVal::Object) return;
        const JsonVal* props = params->get("properties");
        if (!props || props->type != JsonVal::Object) return;
        for (const auto& kv : props->obj) {
            if (kv.second.type == JsonVal::Object && kv.second.get("type")) out[kv.first] = kv.second.get("type")->as_str();
        }
    }

    bool parse_max_tokens_field(const JsonVal& j, std::initializer_list<const char*> keys, int def_mt, int& out_mt, bool& explicit_mt, std::string& err) const {
        explicit_mt = false;
        out_mt = def_mt;
        static const int max_out_cap = []() {
            const char* v = getenv("MAYUN_MAX_OUTPUT_TOKENS");
            return (v && atoi(v) > 0) ? atoi(v) : 200000;
        }();
        const int hard_cap = std::min(max_ctx_, max_out_cap);
        for (const char* k : keys) {
            const JsonVal* v = j.get(k);
            if (!v || v->type == JsonVal::Null) continue;
            if (v->type != JsonVal::Number || !std::isfinite(v->num) || std::floor(v->num) != v->num) {
                err = std::string(k) + " must be an integer"; return false;
            }
            if (v->num < 1.0) { err = std::string(k) + " must be at least 1"; return false; }
            if (v->num > (double)hard_cap) {
                err = std::string(k) + " exceeds maximum allowed output tokens (" + std::to_string(hard_cap) + ")"; return false;
            }
            if (!explicit_mt) { out_mt = (int)v->num; explicit_mt = true; }
        }
        return true;
    }

    bool append_image_part(const JsonVal& part, const std::string& ptype, std::shared_ptr<InferRequest>& req, RichMessage& dst, std::string& err) {
        if (pressure_.sample() >= PressureMonitor::Protect) { err = "503:Server memory pressure (Protect): multimodal temporarily paused"; return false; }
        if (!vis_ || !vis_->is_ready()) { err = "Vision encoder is not initialized"; return false; }
        std::vector<uint8_t> raw_img;
        if (ptype == "image" && part.get("source") && part.get("source")->type == JsonVal::Object) {
            const JsonVal* src = part.get("source");
            std::string st = src->get("type") ? src->get("type")->as_str() : "";
            if (st == "base64" && src->get("data")) {
                if (!Qwen4VisionEncoder::decode_base64(src->get("data")->as_str(), raw_img) || raw_img.empty()) {
                    err = "Invalid Anthropic base64 image data"; return false;
                }
            } else if (st == "url" && src->get("url")) {
                if (!extract_image_bytes(src->get("url")->as_str(), raw_img, err)) return false;
            } else { err = "Unsupported Anthropic image source type"; return false; }
        } else {
            std::string url;
            const JsonVal* iu = part.get("image_url");
            if (iu && iu->type == JsonVal::String) url = iu->str;
            else if (iu && iu->type == JsonVal::Object && iu->get("url")) url = iu->get("url")->as_str();
            else if (part.get("url") && part.get("url")->type == JsonVal::String) url = part.get("url")->str;
            if (!extract_image_bytes(url, raw_img, err)) return false;
        }
        Q4VisionCacheEntry ve;
        bool hit = false; uint64_t h64 = 0;
        if (!vis_->encode_image(raw_img, ve, &hit, &h64)) { err = "Failed to decode or encode image"; return false; }
        int img_idx = (int)req->vis_entries.size();
        int n_vis = ve.num_visual_tokens;
        req->vis_entries.push_back(std::move(ve));
        req->vis_hashes.push_back(h64);
        dst.pieces.push_back({true, img_idx, n_vis, ""});
        return true;
    }

    bool build_req(const JsonVal& j, bool is_anth, std::shared_ptr<InferRequest>& req, std::string& err) {
        req = std::make_shared<InferRequest>();
        req->req_id = "mayun-q4-" + std::to_string(++req_counter_);
        req->created_ts = (int64_t)std::time(nullptr);
        req->model_name = j.get("model") ? j.get("model")->as_str(model_id_) : model_id_;
        req->is_anthropic = is_anth;
        req->stream = j.get("stream") ? j.get("stream")->as_bool(false) : false;
        req->ignore_eos = j.get("ignore_eos") ? j.get("ignore_eos")->as_bool(false) : false;
        if (const JsonVal* cs = j.get("cache_salt")) {
            if (cs->type == JsonVal::String) req->cache_salt = cs->str;
        }
        if (const JsonVal* so = j.get("stream_options")) {
            if (so->type == JsonVal::Object && so->get("include_usage")) req->include_usage = so->get("include_usage")->as_bool(false);
        }
        auto first_num = [&](std::initializer_list<const char*> keys, double defv) -> double {
            for (const char* k : keys) {
                const JsonVal* v = j.get(k);
                if (v && v->type == JsonVal::Number) return v->num;
            }
            return defv;
        };
        bool explicit_mt = false;
        if (!parse_max_tokens_field(j, {"max_tokens", "max_completion_tokens", "max_output_tokens"}, 8192, req->max_tokens, explicit_mt, err)) return false;
        req->temperature = std::max(0.0f, (float)first_num({"temperature"}, 0.0));
        req->top_p = std::clamp((float)first_num({"top_p"}, 0.95), 1e-4f, 1.0f);
        req->reasoning_effort = "none";
        req->thinking_budget = 0;
        bool explicit_think_off = false;
        // Full OpenAI / vLLM / SGLang / Anthropic / KTV thinking toggle & budget compatibility:
        //   chat_template_kwargs.{enable_thinking,thinking}, enable_thinking, thinking_mode,
        //   thinking (bool or {type,budget_tokens}), reasoning_effort (off/none/low/medium/high/xhigh),
        //   thinking_budget, max_thinking_tokens
        auto norm_effort = [](std::string s) -> std::string {
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c){ return (char)std::tolower(c); });
            if (s == "off" || s == "none" || s == "disabled" || s == "false" || s == "0") return "none";
            if (s == "on" || s == "enabled" || s == "true" || s == "1") return "medium";
            return s;
        };
        if (const JsonVal* ctk = j.get("chat_template_kwargs")) {
            if (ctk->type == JsonVal::Object) {
                const JsonVal* et = ctk->get("enable_thinking") ? ctk->get("enable_thinking") : ctk->get("thinking");
                if (et && et->type == JsonVal::Bool) {
                    req->reasoning_effort = et->b ? "medium" : "none";
                    if (!et->b) explicit_think_off = true;
                }
            }
        }
        if (const JsonVal* et = j.get("enable_thinking")) {
            if (et->type == JsonVal::Bool) {
                req->reasoning_effort = et->b ? "medium" : "none";
                explicit_think_off = !et->b;
            }
        }
        if (const JsonVal* tm = j.get("thinking_mode")) {
            if (tm->type == JsonVal::String && !tm->str.empty()) {
                std::string m = norm_effort(tm->str);
                req->reasoning_effort = m;
                explicit_think_off = (m == "none");
            }
        }
        if (const JsonVal* th = j.get("thinking")) {
            if (th->type == JsonVal::Bool) {
                req->reasoning_effort = th->b ? "medium" : "none";
                explicit_think_off = !th->b;
            } else if (th->type == JsonVal::Object) {
                if (th->get("type")) {
                    std::string tt = norm_effort(th->get("type")->as_str());
                    req->reasoning_effort = tt;
                    explicit_think_off = (tt == "none");
                }
                if (th->get("budget_tokens") && th->get("budget_tokens")->type == JsonVal::Number && th->get("budget_tokens")->num > 0) {
                    req->thinking_budget = std::max(16, (int)th->get("budget_tokens")->num);
                }
            }
        }
        if (const JsonVal* reff = j.get("reasoning_effort")) {
            if (reff->type == JsonVal::String && !reff->str.empty()) {
                std::string m = norm_effort(reff->str);
                req->reasoning_effort = m;
                explicit_think_off = (m == "none");
            }
        }
        if (const JsonVal* tb = j.get("thinking_budget")) {
            if (tb->type == JsonVal::Number && tb->num > 0) req->thinking_budget = std::max(16, (int)tb->num);
        }
        if (const JsonVal* mtt = j.get("max_thinking_tokens")) {
            if (mtt->type == JsonVal::Number && mtt->num > 0) req->thinking_budget = std::max(16, (int)mtt->num);
        }
        if (req->thinking_budget > 0 && req->reasoning_effort == "none" && !explicit_think_off) {
            req->reasoning_effort = "medium";
        }

        const JsonVal* js = j.get("stop") ? j.get("stop") : j.get("stop_sequences");
        if (js) {
            if (js->type == JsonVal::String && !js->str.empty()) req->stop_seqs.push_back(js->str);
            else if (js->type == JsonVal::Array) for (const auto& s : js->arr) if (s.type == JsonVal::String && !s.str.empty()) req->stop_seqs.push_back(s.str);
            for (const auto& s : req->stop_seqs) req->max_stop_len = std::max(req->max_stop_len, s.size());
        }

        bool tools_off = false;
        if (const JsonVal* tc = j.get("tool_choice")) {
            if (tc->type == JsonVal::String) {
                if (tc->str == "none") tools_off = true;
                else if (tc->str == "required" || tc->str == "any") req->tool_required = true;
            } else if (tc->type == JsonVal::Object) {
                std::string tct = tc->get("type") ? tc->get("type")->as_str() : "";
                if (tct == "none") tools_off = true;
                else if (tct == "any" || tct == "required") req->tool_required = true;
                else if (tct == "function" && tc->get("function") && tc->get("function")->get("name")) req->forced_tool_name = tc->get("function")->get("name")->as_str();
                else if (tct == "tool" && tc->get("name")) req->forced_tool_name = tc->get("name")->as_str();
            }
        }
        auto is_zero_arg = [](const JsonVal* p) {
            if (!p || p->type != JsonVal::Object || p->obj.empty()) return true;
            const JsonVal* pr = p->get("properties");
            return (!pr || (pr->type == JsonVal::Object && pr->obj.empty()));
        };
        if (!tools_off && j.get("tools") && j.get("tools")->type == JsonVal::Array) {
            for (const auto& jt : j.get("tools")->arr) {
                if (jt.type != JsonVal::Object) continue;
                ToolDef td;
                if (jt.get("function") && jt.get("function")->type == JsonVal::Object) {
                    const JsonVal* fn = jt.get("function");
                    td.name = fn->get("name") ? fn->get("name")->as_str() : "";
                    td.description = fn->get("description") ? fn->get("description")->as_str() : "";
                    td.raw_json = MiniJson::stringify(jt);
                    td.is_zero_arg = is_zero_arg(fn->get("parameters"));
                    extract_param_types(fn->get("parameters"), td.param_types);
                } else if (jt.get("name")) {
                    td.name = jt.get("name")->as_str();
                    td.description = jt.get("description") ? jt.get("description")->as_str() : "";
                    const JsonVal* prm = jt.get("input_schema") ? jt.get("input_schema") : jt.get("parameters");
                    td.is_zero_arg = is_zero_arg(prm);
                    extract_param_types(prm, td.param_types);
                    td.raw_json = "{\"type\":\"function\",\"function\":{\"name\":\"" + MiniJson::escape(td.name) +
                                  "\",\"description\":\"" + MiniJson::escape(td.description) + "\",\"parameters\":" +
                                  (prm ? MiniJson::stringify(*prm) : "{\"type\":\"object\",\"properties\":{}}") + "}}";
                }
                if (!td.name.empty()) req->tools.push_back(std::move(td));
            }
        }
        if (req->tool_required && req->forced_tool_name.empty() && req->tools.size() == 1) req->forced_tool_name = req->tools[0].name;

        std::string rf_schema;
        if (const JsonVal* rf = j.get("response_format")) {
            if (rf->type != JsonVal::Null) {
                if (rf->type != JsonVal::Object || !rf->get("type") || rf->get("type")->type != JsonVal::String) {
                    err = "Invalid response_format: expected object with string field 'type'";
                    return false;
                }
                std::string t = rf->get("type")->as_str();
                if (t == "text") {
                    req->response_format_type.clear();
                } else if (t == "json_object") {
                    req->response_format_type = "json_object";
                    rf_schema = "{\"type\":\"object\"}";
                } else if (t == "json_schema") {
                    const JsonVal* js_obj = rf->get("json_schema");
                    const JsonVal* sch = (js_obj && js_obj->type == JsonVal::Object) ? js_obj->get("schema") : nullptr;
                    if (!sch || sch->type != JsonVal::Object) {
                        err = "Invalid response_format: json_schema.schema must be an object";
                        return false;
                    }
                    req->response_format_type = "json_schema";
                    rf_schema = MiniJson::stringify(*sch);
                } else {
                    err = "Invalid response_format.type: must be 'text', 'json_object', or 'json_schema'";
                    return false;
                }
            }
        }

        std::vector<RichMessage> msgs;
        if (is_anth && j.get("system")) {
            const JsonVal* s = j.get("system");
            if (s->type == JsonVal::String && !s->str.empty()) {
                msgs.push_back({"system", s->str, "", "", "", {}});
            } else if (s->type == JsonVal::Array) {
                std::string sys_acc;
                for (const auto& blk : s->arr) {
                    if (blk.type == JsonVal::Object && blk.get("text")) {
                        if (!sys_acc.empty()) sys_acc += "\n\n";
                        sys_acc += blk.get("text")->as_str();
                    } else if (blk.type == JsonVal::String) {
                        if (!sys_acc.empty()) sys_acc += "\n\n";
                        sys_acc += blk.str;
                    }
                }
                if (!sys_acc.empty()) msgs.push_back({"system", sys_acc, "", "", "", {}});
            }
        }
        const JsonVal* jmsgs = j.get("messages");
        if (!jmsgs || jmsgs->type != JsonVal::Array || jmsgs->arr.empty()) { err = "messages must be non-empty array"; return false; }

        for (const auto& jm : jmsgs->arr) {
            if (jm.type != JsonVal::Object) continue;
            RichMessage rm;
            rm.role = jm.get("role") ? jm.get("role")->as_str("user") : "user";
            if (jm.get("name")) rm.tool_name = jm.get("name")->as_str();
            if (jm.get("tool_call_id")) rm.tool_call_id = jm.get("tool_call_id")->as_str();
            if (jm.get("reasoning_content")) rm.reasoning = jm.get("reasoning_content")->as_str();
            if (const JsonVal* jtcs = jm.get("tool_calls")) {
                if (jtcs->type == JsonVal::Array) {
                    for (const auto& jtc : jtcs->arr) {
                        if (jtc.type != JsonVal::Object || !jtc.get("function")) continue;
                        ToolCallItem item;
                        item.id = jtc.get("id") ? jtc.get("id")->as_str() : "";
                        item.name = jtc.get("function")->get("name") ? jtc.get("function")->get("name")->as_str() : "";
                        if (const JsonVal* a = jtc.get("function")->get("arguments")) item.args_json = (a->type == JsonVal::String) ? a->str : MiniJson::stringify(*a);
                        if (!item.name.empty()) rm.tool_calls.push_back(std::move(item));
                    }
                }
            }
            std::vector<RichMessage> extra_tools;
            bool msg_has_img = false;
            const JsonVal* jc = jm.get("content");
            if (jc && jc->type == JsonVal::String) rm.content = jc->str;
            else if (jc && jc->type == JsonVal::Array) {
                for (const auto& p : jc->arr) {
                    if (p.type != JsonVal::Object) continue;
                    std::string pt = p.get("type") ? p.get("type")->as_str() : "";
                    if ((pt == "text" || pt == "input_text" || pt == "output_text") && p.get("text")) {
                        std::string t = p.get("text")->as_str();
                        rm.content += t;
                        if (!t.empty()) rm.pieces.push_back({false, -1, 0, std::move(t)});
                    } else if (pt == "image_url" || pt == "input_image" || pt == "image") {
                        if (!append_image_part(p, pt, req, rm, err)) return false;
                        msg_has_img = true;
                    } else if (pt == "thinking" && p.get("thinking")) rm.reasoning += p.get("thinking")->as_str();
                    else if (pt == "tool_use") {
                        ToolCallItem it;
                        it.id = p.get("id") ? p.get("id")->as_str() : "";
                        it.name = p.get("name") ? p.get("name")->as_str() : "";
                        it.args_json = p.get("input") ? MiniJson::stringify(*p.get("input")) : "{}";
                        if (!it.name.empty()) rm.tool_calls.push_back(std::move(it));
                    } else if (pt == "tool_result") {
                        RichMessage tr; tr.role = "tool";
                        tr.tool_call_id = p.get("tool_use_id") ? p.get("tool_use_id")->as_str() : "";
                        bool tr_has_img = false;
                        if (const JsonVal* trc = p.get("content")) {
                            if (trc->type == JsonVal::String) {
                                tr.content = trc->str;
                            } else if (trc->type == JsonVal::Array) {
                                for (const auto& tp : trc->arr) {
                                    if (tp.type == JsonVal::String) {
                                        if (!tr.content.empty()) tr.content += "\n";
                                        tr.content += tp.str;
                                        tr.pieces.push_back({false, -1, 0, tp.str});
                                        continue;
                                    }
                                    if (tp.type != JsonVal::Object) continue;
                                    std::string tpt = tp.get("type") ? tp.get("type")->as_str() : "";
                                    if ((tpt == "text" || tpt == "input_text" || tpt == "output_text") && tp.get("text")) {
                                        std::string t = tp.get("text")->as_str();
                                        if (!tr.content.empty()) tr.content += "\n";
                                        tr.content += t;
                                        if (!t.empty()) tr.pieces.push_back({false, -1, 0, std::move(t)});
                                    } else if (tpt == "image" || tpt == "image_url" || tpt == "input_image") {
                                        if (!append_image_part(tp, tpt, req, tr, err)) return false;
                                        tr_has_img = true;
                                    }
                                }
                                if (!tr_has_img) tr.pieces.clear();
                            } else {
                                tr.content = MiniJson::stringify(*trc);
                            }
                        }
                        extra_tools.push_back(std::move(tr));
                    }
                }
            }
            if (!msg_has_img) rm.pieces.clear();
            for (auto& tm : extra_tools) msgs.push_back(std::move(tm));
            if (!(rm.role == "user" && rm.content.empty() && rm.pieces.empty() && !extra_tools.empty())) msgs.push_back(std::move(rm));
        }

        // Cross-turn agent tool-loop protection (breaks post-interruption A->A / A->B->A->B & stale-output loops!)
        std::string loop_notice;
        if (!req->tools.empty() && req->forced_tool_name.empty()) {
            ToolLoopDiag ldiag = q4_detect_tool_loop(msgs);
            if (ldiag.level == 1) {
                loop_notice = "[LOOP-BREAK NOTICE]: Recent tool calls (" + ldiag.repeated_names +
                              ") repeated without making progress. Do NOT repeat those same commands/arguments again; "
                              "take a genuinely different step, or stop calling tools and report the current status/blocker clearly to the user.";
                req->temperature = std::max(req->temperature, 0.35f);
            } else if (ldiag.level >= 2 && !req->tool_required) {
                // Hard circuit-breaker: pause tool emission for this 1 recovery turn so the agent cannot pile up context forever!
                req->tools.clear();
                loop_notice = "[LOOP-BREAK HALT]: Repeated identical tool calls (" + ldiag.repeated_names +
                              ") were paused on this turn to prevent an infinite loop. Do NOT emit tool-call markup; "
                              "briefly summarize what has already been tried, what results were observed, and ask the user how to proceed.";
                req->temperature = std::max(req->temperature, 0.35f);
                req->loop_broken.store(true, std::memory_order_relaxed);
                req->loop_reason = "tool_cycle_hard";
                loop_breaks_.fetch_add(1, std::memory_order_relaxed);
            }
        }

        auto prompt_spans = build_qwen4_prompt_spans(msgs, req->tools, req->reasoning_effort, req->forced_tool_name, rf_schema, req->tool_required, loop_notice);
        req->started_in_think = (req->forced_tool_name.empty() && req->reasoning_effort != "none");

        int32_t vis_start_id = tok_->special_id("<|vision_start|>"); if (vis_start_id < 0) vis_start_id = 248053;
        int32_t vis_end_id   = tok_->special_id("<|vision_end|>");   if (vis_end_id   < 0) vis_end_id   = 248054;
        int32_t img_pad_id   = tok_->special_id("<|image_pad|>");    if (img_pad_id   < 0) img_pad_id   = 248056;

        req->prompt_ids.clear();
        req->vis_splices.clear();
        req->img_stamps.clear();
        for (const auto& sp : prompt_spans) {
            if (sp.image_index >= 0) {
                req->prompt_ids.push_back(vis_start_id);
                int start_idx = (int)req->prompt_ids.size();
                req->prompt_ids.insert(req->prompt_ids.end(), (size_t)sp.num_vis_tokens, img_pad_id);
                req->prompt_ids.push_back(vis_end_id);
                const auto& ve = req->vis_entries[(size_t)sp.image_index];
                req->vis_splices.push_back({
                    start_idx,
                    ve.num_visual_tokens,
                    ve.merged_h,
                    ve.merged_w,
                    ve.embeds.data()
                });
                req->img_stamps.push_back({start_idx, req->vis_hashes[(size_t)sp.image_index]});
            } else {
                auto part = tok_->encode(sp.text, sp.allow_specials);
                req->prompt_ids.insert(req->prompt_ids.end(), part.begin(), part.end());
            }
        }
        if (req->prompt_ids.empty()) { err = "Empty prompt"; return false; }
        if ((int)req->prompt_ids.size() >= max_ctx_ - 4) { err = "Prompt exceeds max_ctx"; return false; }
        if (explicit_mt && (int64_t)req->prompt_ids.size() + (int64_t)req->max_tokens > (int64_t)max_ctx_) {
            err = "This model's maximum context length is " + std::to_string(max_ctx_) +
                  " tokens, however you requested " + std::to_string((int64_t)req->prompt_ids.size() + (int64_t)req->max_tokens) +
                  " tokens (" + std::to_string(req->prompt_ids.size()) + " in prompt; " + std::to_string(req->max_tokens) + " for completion)";
            return false;
        }
        req->max_tokens = std::min(req->max_tokens, std::max(1, max_ctx_ - (int)req->prompt_ids.size() - 2));
        return true;
    }

    bool build_completions_req(const JsonVal& j, std::shared_ptr<InferRequest>& req, std::string& err) {
        req = std::make_shared<InferRequest>();
        req->req_id = "cmpl-mayun-" + std::to_string(++req_counter_);
        req->created_ts = (int64_t)std::time(nullptr);
        req->model_name = j.get("model") ? j.get("model")->as_str(model_id_) : model_id_;
        req->is_completions = true;
        req->stream = j.get("stream") ? j.get("stream")->as_bool(false) : false;
        req->echo_prompt = j.get("echo") ? j.get("echo")->as_bool(false) : false;
        req->ignore_eos = j.get("ignore_eos") ? j.get("ignore_eos")->as_bool(false) : false;
        if (const JsonVal* cs = j.get("cache_salt")) {
            if (cs->type == JsonVal::String) req->cache_salt = cs->str;
        }
        bool has_lp = false;
        if (const JsonVal* lp = j.get("logprobs")) {
            if (lp->type == JsonVal::Number && lp->num >= 0) has_lp = true;
            else if (lp->type == JsonVal::Bool && lp->b) has_lp = true;
        }
        if (const JsonVal* plp = j.get("prompt_logprobs")) {
            if (plp->type == JsonVal::Number && plp->num >= 0) req->want_prompt_logprobs = true;
            else if (plp->type == JsonVal::Bool && plp->b) req->want_prompt_logprobs = true;
        }
        if (req->echo_prompt && has_lp) req->want_prompt_logprobs = true;
        if (const JsonVal* so = j.get("stream_options")) {
            if (so->type == JsonVal::Object && so->get("include_usage")) req->include_usage = so->get("include_usage")->as_bool(false);
        }
        auto first_num = [&](std::initializer_list<const char*> keys, double defv) -> double {
            for (const char* k : keys) {
                const JsonVal* v = j.get(k);
                if (v && v->type == JsonVal::Number) return v->num;
            }
            return defv;
        };
        bool explicit_mt = false;
        if (!parse_max_tokens_field(j, {"max_tokens", "max_completion_tokens"}, 16, req->max_tokens, explicit_mt, err)) return false;
        req->temperature = std::max(0.0f, (float)first_num({"temperature"}, 0.0));
        req->top_p = std::clamp((float)first_num({"top_p"}, 0.95), 1e-4f, 1.0f);

        const JsonVal* js = j.get("stop");
        if (js) {
            if (js->type == JsonVal::String && !js->str.empty()) req->stop_seqs.push_back(js->str);
            else if (js->type == JsonVal::Array) for (const auto& s : js->arr) if (s.type == JsonVal::String && !s.str.empty()) req->stop_seqs.push_back(s.str);
            for (const auto& s : req->stop_seqs) req->max_stop_len = std::max(req->max_stop_len, s.size());
        }

        const JsonVal* jp = j.get("prompt");
        if (!jp) { err = "Missing prompt"; return false; }
        bool add_spec = j.get("add_special_tokens") ? j.get("add_special_tokens")->as_bool(false) : false;
        if (jp->type == JsonVal::String) {
            req->prompt_ids = tok_->encode(jp->str, add_spec);
        } else if (jp->type == JsonVal::Array && !jp->arr.empty()) {
            if (jp->arr[0].type == JsonVal::Number) {
                req->prompt_ids.reserve(jp->arr.size());
                int V = eng_->config().vocab_size;
                for (const auto& el : jp->arr) {
                    if (el.type != JsonVal::Number) { err = "prompt token array must contain integers"; return false; }
                    int32_t tid = (int32_t)el.num;
                    if (tid < 0 || tid >= V) { err = "token id out of vocab range"; return false; }
                    req->prompt_ids.push_back(tid);
                }
            } else if (jp->arr[0].type == JsonVal::String) {
                req->prompt_ids = tok_->encode(jp->arr[0].str, add_spec);
            } else {
                err = "Unsupported prompt array type"; return false;
            }
        } else {
            err = "prompt must be non-empty string or token ID array"; return false;
        }
        if (req->prompt_ids.empty()) { err = "Empty prompt"; return false; }
        if ((int)req->prompt_ids.size() >= max_ctx_ - 4) { err = "Prompt exceeds max_ctx"; return false; }
        if (explicit_mt && (int64_t)req->prompt_ids.size() + (int64_t)req->max_tokens > (int64_t)max_ctx_) {
            err = "This model's maximum context length is " + std::to_string(max_ctx_) +
                  " tokens, however you requested " + std::to_string((int64_t)req->prompt_ids.size() + (int64_t)req->max_tokens) + " tokens";
            return false;
        }
        req->max_tokens = std::min(req->max_tokens, std::max(1, max_ctx_ - (int)req->prompt_ids.size() - 2));
        return true;
    }

    static std::string format_usage_json(const std::shared_ptr<InferRequest>& req) {
        size_t pt = req->prompt_ids.size();
        size_t ct = req->out_tokens.size();
        int rt = req->reasoning_tokens.load(std::memory_order_relaxed);
        bool tfc = req->thinking_forced_close.load(std::memory_order_relaxed);
        bool lb  = req->loop_broken.load(std::memory_order_relaxed);
        return "{\"prompt_tokens\":" + std::to_string(pt) +
               ",\"completion_tokens\":" + std::to_string(ct) +
               ",\"total_tokens\":" + std::to_string(pt + ct) +
               ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(req->cached_prompt_tokens) + "}" +
               ",\"completion_tokens_details\":{\"reasoning_tokens\":" + std::to_string(rt) +
               ",\"thinking_forced_close\":" + (tfc ? "true" : "false") +
               ",\"loop_broken\":" + (lb ? "true" : "false") + "}}";
    }

    static std::string format_sse_usage_chunk(const std::shared_ptr<InferRequest>& req, const std::string& cts) {
        return "data: {\"id\":\"" + req->req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + cts +
               ",\"model\":\"" + MiniJson::escape(req->model_name) + "\",\"choices\":[],\"usage\":" +
               format_usage_json(req) + "}\n\n";
    }

    bool push_token(const std::shared_ptr<InferRequest>& req, int32_t tid, std::string& stop_acc, bool in_think = false) {
        if (req->cancelled.load(std::memory_order_relaxed)) return false;
        static const int32_t tool_resp_id = tok_->special_id("<tool_response>");
        if (!req->ignore_eos && !req->is_completions && tool_resp_id >= 0 && tid == tool_resp_id) {
            return false;
        }
        const bool need_acc = !req->stop_seqs.empty() || (!req->ignore_eos && !req->is_completions);
        if (need_acc) {
            stop_acc += tok_->decode_one(tid, true);
            if (!req->stop_seqs.empty()) {
                size_t cut = 0; std::string mseq;
                if (find_earliest_stop(stop_acc, req->stop_seqs, cut, &mseq)) {
                    { std::lock_guard<std::mutex> lk(req->mtx); req->out_tokens.push_back(tid); req->stopped_by_seq = true; req->matched_stop_seq = mseq; }
                    req->cv.notify_one();
                    return false;
                }
            } else if (stop_acc.size() > 64) {
                stop_acc.erase(0, stop_acc.size() - 64);
            }
            if (!in_think && !req->ignore_eos && !req->is_completions) {
                static const std::string kDsmlFull = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>";
                static const std::string kDsmlAsc  = "</|DSML|function_calls>";
                if (stop_acc.find(kDsmlFull) != std::string::npos || stop_acc.find(kDsmlAsc) != std::string::npos) {
                    { std::lock_guard<std::mutex> lk(req->mtx); req->out_tokens.push_back(tid); req->stopped_by_seq = true; }
                    req->cv.notify_one();
                    return false;
                }
            }
        }
        {
            std::lock_guard<std::mutex> lk(req->mtx);
            if (!req->has_first_tok) { req->t_first_tok = std::chrono::steady_clock::now(); req->has_first_tok = true; }
            req->out_tokens.push_back(tid);
        }
        req->cv.notify_one();
        return true;
    }

    void handle_client(int fd) {
        in_flight_parse_.fetch_add(1);
        bool counted = true;
        auto release_parse = [&]() { if (counted) { in_flight_parse_.fetch_sub(1); counted = false; } };

        std::string method, path, body, auth_key;
        int err_st = 400;
        if (!read_http(fd, method, path, body, auth_key, err_st)) {
            release_parse();
            if (err_st == 413) send_json(fd, 413, "Payload Too Large", "{\"error\":{\"message\":\"Exceeds 64 MiB\",\"type\":\"invalid_request_error\"}}");
            else if (err_st == 431) send_json(fd, 431, "Request Header Fields Too Large", "{\"error\":{\"message\":\"Headers too large\",\"type\":\"invalid_request_error\"}}");
            else if (err_st == 400) send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"Malformed HTTP request\",\"type\":\"invalid_request_error\"}}");
            close(fd); return;
        }
        if (method == "OPTIONS") {
            release_parse();
            const char* r = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, HEAD, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta, x-stainless-os, x-stainless-lang, x-stainless-arch, x-stainless-runtime, x-stainless-runtime-version, x-stainless-package-version\r\nAccess-Control-Max-Age: 86400\r\n\r\n";
            send_all(fd, r, strlen(r)); close(fd); return;
        }
        if (method == "HEAD" && (path == "/health" || path == "/")) {
            release_parse();
            const char* r = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            send_all(fd, r, strlen(r)); close(fd); return;
        }
        if (method == "GET" && (path == "/health" || path == "/")) {
            release_parse();
            bool vis_ok = (vis_ != nullptr && vis_->is_ready());
            bool auth_on = auth_enabled();
            int64_t avail_mib = 0;
            auto plv = pressure_.sample(&avail_mib);
            send_json(fd, 200, "OK", "{\"status\":\"ok\",\"engine\":\"MaYun V1.0.0 (Qwen4-35B-A3B + 27L-BF16-Vision + 3D-MRoPE + MoE-TETRIS-L2 + SmartPrecision + Certified-Q2-LM(K<=64) + AllSlot-Batched-DFlash2-SurvivalK + CopyWin16 + Pinned-VRAM-Prefix + 5-State-Pressure)\",\"model\":\"" + model_id_ +
                      "\",\"max_ctx\":" + std::to_string(max_ctx_) + ",\"vision\":" + std::string(vis_ok ? "true" : "false") +
                      ",\"tools\":true,\"auth\":" + std::string(auth_on ? "true" : "false") +
                      ",\"pressure\":\"" + PressureMonitor::level_name(plv) + "\",\"mem_avail_mib\":" + std::to_string(avail_mib) +
                      ",\"total_requests\":" + std::to_string(req_counter_.load(std::memory_order_relaxed)) +
                      ",\"thinking_forced_closes\":" + std::to_string(thinking_forced_closes_.load(std::memory_order_relaxed)) +
                      ",\"loop_breaks\":" + std::to_string(loop_breaks_.load(std::memory_order_relaxed)) + "}");
            close(fd); return;
        }
        if (!verify_api_key(auth_key)) {
            release_parse();
            send_json(fd, 401, "Unauthorized", "{\"error\":{\"message\":\"Invalid or missing API key\",\"type\":\"authentication_error\",\"code\":\"invalid_api_key\"}}");
            close(fd); return;
        }
        if (method == "GET" && (path == "/v1/models" || path.rfind("/v1/models/", 0) == 0)) {
            release_parse();
            bool vis_ok = (vis_ != nullptr && vis_->is_ready());
            if (path == "/v1/models") {
                send_json(fd, 200, "OK", "{\"object\":\"list\",\"data\":[{\"id\":\"" + model_id_ +
                          "\",\"object\":\"model\",\"created\":1735689600,\"owned_by\":\"mayun-v16.0\",\"max_model_len\":" + std::to_string(max_ctx_) +
                          ",\"vision\":" + std::string(vis_ok ? "true" : "false") + "}]}");
            } else {
                send_json(fd, 200, "OK", "{\"id\":\"" + MiniJson::escape(path.substr(11)) +
                          "\",\"object\":\"model\",\"created\":1735689600,\"owned_by\":\"mayun-v16.0\",\"max_model_len\":" + std::to_string(max_ctx_) +
                          ",\"vision\":" + std::string(vis_ok ? "true" : "false") + "}");
            }
            close(fd); return;
        }
        if (method == "POST" && path == "/tokenize") {
            release_parse();
            JsonVal jt;
            if (!MiniJson::parse(body, jt)) {
                send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON\"}}");
                close(fd); return;
            }
            std::string ptxt;
            if (jt.get("prompt") && jt.get("prompt")->type == JsonVal::String) ptxt = jt.get("prompt")->str;
            else if (jt.get("content") && jt.get("content")->type == JsonVal::String) ptxt = jt.get("content")->str;
            bool add_spec = jt.get("add_special_tokens") ? jt.get("add_special_tokens")->as_bool(false) : false;
            auto ids = tok_->encode(ptxt, add_spec);
            std::string resp;
            resp.reserve(ids.size() * 7 + 64);
            resp += "{\"tokens\":[";
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i) resp += ',';
                resp += std::to_string(ids[i]);
            }
            resp += "],\"count\":" + std::to_string(ids.size()) + "}";
            send_json(fd, 200, "OK", resp);
            close(fd); return;
        }
        bool is_oai  = (method == "POST" && path == "/v1/chat/completions");
        bool is_cmpl = (method == "POST" && path == "/v1/completions");
        bool is_anth = (method == "POST" && path == "/v1/messages");
        if (!is_oai && !is_cmpl && !is_anth) { release_parse(); send_json(fd, 404, "Not Found", "{\"error\":{\"message\":\"Not Found\"}}"); close(fd); return; }

        // MaYun V1.0.0 5-State Memory Pressure Guard BEFORE JSON parse / image expansion!
        {
            auto plv = pressure_.sample();
            if (plv >= PressureMonitor::Drain) {
                release_parse();
                std::string ra = (plv >= PressureMonitor::Emergency) ? "Retry-After: 10\r\n" : "Retry-After: 5\r\n";
                send_json(fd, 503, "Service Unavailable",
                          "{\"error\":{\"message\":\"Server under host memory pressure; please retry shortly\",\"type\":\"server_error\"}}",
                          "", ra);
                close(fd); return;
            }
        }

        JsonVal j;
        if (!MiniJson::parse(body, j)) {
            release_parse();
            send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON\"}}");
            close(fd); return;
        }

        std::shared_ptr<InferRequest> req; std::string err;
        bool ok_req = is_cmpl ? build_completions_req(j, req, err) : build_req(j, is_anth, req, err);
        if (!ok_req) {
            release_parse();
            if (err.rfind("503:", 0) == 0) {
                send_json(fd, 503, "Service Unavailable", "{\"error\":{\"message\":\"" + MiniJson::escape(err.substr(4)) + "\",\"type\":\"server_error\"}}", "", "Retry-After: 5\r\n");
            } else {
                send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"" + MiniJson::escape(err) + "\"}}");
            }
            close(fd); return;
        }
        { std::lock_guard<std::mutex> lk(queue_mtx_); pending_.push_back(req); pending_count_.store((int)pending_.size(), std::memory_order_relaxed); release_parse(); }
        sched_cv_.notify_one();

        if (is_cmpl) {
            std::string cts = std::to_string(req->created_ts);
            if (req->stream) {
                std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nX-Request-Id: " + req->req_id + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                if (!send_all(fd, hdr.data(), hdr.size())) { req->cancelled.store(true); close(fd); return; }
                std::string pend;
                size_t hb = (req->max_stop_len > 1) ? (req->max_stop_len - 1) : 0;
                while (true) {
                    std::vector<int32_t> ch; bool done = false;
                    {
                        std::unique_lock<std::mutex> lk(req->mtx);
                        while (req->read_cursor >= req->out_tokens.size() && !req->finished) {
                            if (req->cv.wait_for(lk, std::chrono::seconds(10)) == std::cv_status::timeout &&
                                req->read_cursor >= req->out_tokens.size() && !req->finished) {
                                lk.unlock();
                                if (!send_all(fd, ": keep-alive\n\n", 14)) { req->cancelled.store(true); close(fd); return; }
                                lk.lock();
                            }
                        }
                        while (req->read_cursor < req->out_tokens.size()) ch.push_back(req->out_tokens[req->read_cursor++]);
                        done = req->finished;
                    }
                    for (int32_t tid : ch) pend += tok_->decode_one(tid, !req->ignore_eos);
                    bool hit_s = false;
                    if (!req->stop_seqs.empty()) { size_t c = 0; if (find_earliest_stop(pend, req->stop_seqs, c)) { pend.resize(c); hit_s = true; done = true; } }
                    size_t vn = valid_utf8_prefix_len(pend);
                    size_t el = done ? vn : (vn > hb ? valid_utf8_prefix_len(pend.substr(0, vn - hb)) : 0);
                    if (el > 0 || (!ch.empty() && !done)) {
                        std::string d = (el > 0) ? pend.substr(0, el) : "";
                        if (el > 0) pend.erase(0, el);
                        std::string sse = "data: {\"id\":\"" + req->req_id + "\",\"object\":\"text_completion\",\"created\":" + cts + ",\"model\":\"" + MiniJson::escape(req->model_name) +
                                          "\",\"choices\":[{\"index\":0,\"text\":\"" + MiniJson::escape(d) + "\",\"logprobs\":null,\"finish_reason\":null}]}\n\n";
                        if (!send_all(fd, sse.data(), sse.size())) { req->cancelled.store(true); break; }
                    }
                    if (done) {
                        std::string fr = (hit_s || req->stopped_by_seq) ? "stop" : req->finish_reason;
                        std::string fin = "data: {\"id\":\"" + req->req_id + "\",\"object\":\"text_completion\",\"created\":" + cts + ",\"model\":\"" + MiniJson::escape(req->model_name) +
                                          "\",\"choices\":[{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":\"" + fr + "\"}]}\n\n";
                        send_all(fd, fin.data(), fin.size());
                        if (req->include_usage) {
                            char ub[384];
                            snprintf(ub, sizeof(ub),
                                "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,\"model\":\"%s\",\"choices\":[],\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%zu,\"total_tokens\":%zu,\"prompt_tokens_details\":{\"cached_tokens\":%d}}}\n\n",
                                req->req_id.c_str(), (long long)req->created_ts, MiniJson::escape(req->model_name).c_str(),
                                req->prompt_ids.size(), req->out_tokens.size(), req->prompt_ids.size() + req->out_tokens.size(),
                                req->cached_prompt_tokens);
                            send_all(fd, ub, strlen(ub));
                        }
                        const char* dn = "data: [DONE]\n\n"; send_all(fd, dn, strlen(dn));
                        break;
                    }
                }
            } else {
                { std::unique_lock<std::mutex> lk(req->mtx); req->cv.wait(lk, [&]{ return req->finished; }); }
                std::string gen_txt = tok_->decode(req->out_tokens, !req->ignore_eos);
                if (!req->stop_seqs.empty()) { size_t c = 0; if (find_earliest_stop(gen_txt, req->stop_seqs, c)) gen_txt.resize(c); }
                gen_txt.resize(valid_utf8_prefix_len(gen_txt));
                std::string full_txt = req->echo_prompt ? sanitize_utf8_lossy(tok_->decode(req->prompt_ids, false) + gen_txt) : sanitize_utf8_lossy(gen_txt);
                std::string fr = req->stopped_by_seq ? "stop" : req->finish_reason;

                std::string lp_json = "null";
                if (req->want_prompt_logprobs && !req->prompt_logprobs.empty()) {
                    lp_json.clear();
                    lp_json.reserve(req->prompt_logprobs.size() * 14 + 64);
                    lp_json += "{\"token_logprobs\":[";
                    for (size_t i = 0; i < req->prompt_logprobs.size(); ++i) {
                        if (i) lp_json += ',';
                        float v = req->prompt_logprobs[i];
                        if (std::isnan(v) || std::isinf(v)) lp_json += "null";
                        else {
                            char nb[32]; snprintf(nb, sizeof(nb), "%.6f", v);
                            lp_json += nb;
                        }
                    }
                    lp_json += "],\"tokens\":[";
                    for (size_t i = 0; i < req->prompt_ids.size(); ++i) {
                        if (i) lp_json += ',';
                        lp_json += "\"" + MiniJson::escape(sanitize_utf8_lossy(tok_->decode_one(req->prompt_ids[i], false))) + "\"";
                    }
                    lp_json += "]}";
                }
                char ub[320];
                snprintf(ub, sizeof(ub),
                    "{\"prompt_tokens\":%zu,\"completion_tokens\":%zu,\"total_tokens\":%zu,\"prompt_tokens_details\":{\"cached_tokens\":%d}}",
                    req->prompt_ids.size(), req->out_tokens.size(), req->prompt_ids.size() + req->out_tokens.size(), req->cached_prompt_tokens);
                std::string resp = "{\"id\":\"" + req->req_id + "\",\"object\":\"text_completion\",\"created\":" + cts + ",\"model\":\"" + MiniJson::escape(req->model_name) +
                                   "\",\"choices\":[{\"index\":0,\"text\":\"" + MiniJson::escape(full_txt) + "\",\"logprobs\":" + lp_json +
                                   ",\"finish_reason\":\"" + fr + "\"}],\"usage\":" + ub + "}";
                send_json(fd, 200, "OK", resp, req->req_id);
            }
            close(fd); return;
        }

        bool json_mode = (req->response_format_type == "json_object" || req->response_format_type == "json_schema");
        bool structured = (!req->tools.empty() || req->started_in_think || !req->forced_tool_name.empty() || json_mode);
        std::string cts = std::to_string(req->created_ts);

        if (req->stream) {
            std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nX-Request-Id: " + req->req_id + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
            if (!send_all(fd, hdr.data(), hdr.size())) { req->cancelled.store(true); close(fd); return; }
            if (is_anth) {
                std::string ms = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" + req->req_id +
                                 "\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"" + MiniJson::escape(req->model_name) +
                                 "\",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":" + std::to_string(req->prompt_ids.size()) + ",\"output_tokens\":0}}}\n\n";
                if (!send_all(fd, ms.data(), ms.size())) { req->cancelled.store(true); close(fd); return; }
            }
            if (!structured) {
                std::string pend; bool sent_role = false, anth_open = false;
                size_t hb = (req->max_stop_len > 1) ? (req->max_stop_len - 1) : 0;
                while (true) {
                    std::vector<int32_t> ch; bool done = false;
                    {
                        std::unique_lock<std::mutex> lk(req->mtx);
                        while (req->read_cursor >= req->out_tokens.size() && !req->finished) {
                            if (req->cv.wait_for(lk, std::chrono::seconds(10)) == std::cv_status::timeout &&
                                req->read_cursor >= req->out_tokens.size() && !req->finished) {
                                lk.unlock();
                                if (!send_all(fd, ": keep-alive\n\n", 14)) { req->cancelled.store(true); close(fd); return; }
                                lk.lock();
                            }
                        }
                        while (req->read_cursor < req->out_tokens.size()) ch.push_back(req->out_tokens[req->read_cursor++]);
                        done = req->finished;
                    }
                    for (int32_t tid : ch) pend += tok_->decode_one(tid, true);
                    bool hit_s = false;
                    if (!req->stop_seqs.empty()) { size_t c = 0; if (find_earliest_stop(pend, req->stop_seqs, c)) { pend.resize(c); hit_s = true; done = true; } }
                    size_t vn = valid_utf8_prefix_len(pend);
                    size_t el = done ? vn : (vn > hb ? valid_utf8_prefix_len(pend.substr(0, vn - hb)) : 0);
                    if (el > 0) {
                        std::string d = pend.substr(0, el); pend.erase(0, el);
                        if (!is_anth) {
                            std::string sse = "data: {\"id\":\"" + req->req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + cts + ",\"model\":\"" + MiniJson::escape(req->model_name) +
                                              "\",\"choices\":[{\"index\":0,\"delta\":{" + (!sent_role ? "\"role\":\"assistant\"," : "") + "\"content\":\"" + MiniJson::escape(d) + "\"},\"finish_reason\":null}]}\n\n";
                            sent_role = true;
                            if (!send_all(fd, sse.data(), sse.size())) { req->cancelled.store(true); break; }
                        } else {
                            if (!anth_open) {
                                const char* bs = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
                                if (!send_all(fd, bs, strlen(bs))) { req->cancelled.store(true); break; }
                                anth_open = true;
                            }
                            std::string sse = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"" + MiniJson::escape(d) + "\"}}\n\n";
                            if (!send_all(fd, sse.data(), sse.size())) { req->cancelled.store(true); break; }
                        }
                    }
                    if (done) {
                        std::string fr = (hit_s || req->stopped_by_seq) ? "stop" : req->finish_reason;
                        if (!is_anth) {
                            std::string fin = "data: {\"id\":\"" + req->req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + cts + ",\"model\":\"" + MiniJson::escape(req->model_name) +
                                              "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + fr + "\"}]}\n\n";
                            send_all(fd, fin.data(), fin.size());
                            if (req->include_usage) {
                                std::string ub = format_sse_usage_chunk(req, cts);
                                send_all(fd, ub.data(), ub.size());
                            }
                            const char* dn = "data: [DONE]\n\n"; send_all(fd, dn, strlen(dn));
                        } else {
                            if (anth_open) { const char* s = "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n"; send_all(fd, s, strlen(s)); }
                            std::string sr = (hit_s || req->stopped_by_seq) ? "stop_sequence" : (fr == "length" ? "max_tokens" : "end_turn");
                            std::string md = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" + sr + "\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":" + std::to_string(req->out_tokens.size()) + "}}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
                            send_all(fd, md.data(), md.size());
                        }
                        break;
                    }
                }
            } else if (req->forced_tool_name.empty() && !json_mode) {
                // Live incremental tag-aware SSE streamer for thinking + tools + plain text (TTFT ~0.08s!)
                enum StreamState { S_THINK, S_TEXT, S_TOOLBUF };
                StreamState st_mode = req->started_in_think ? S_THINK : S_TEXT;
                std::string pend, tool_buf;
                bool sent_role = false, hit_s = false, trim_post_think = false;
                int anth_bi = 0;
                bool anth_think_open = false, anth_text_open = false;
                size_t stop_hb = (req->max_stop_len > 1) ? (req->max_stop_len - 1) : 0;
                size_t text_hb = std::max<size_t>(stop_hb, req->tools.empty() ? 0 : 24);
                bool checked_spurious_think = req->started_in_think;

                auto emit_delta = [&](bool is_think, const std::string& d) -> bool {
                    if (d.empty()) return true;
                    if (!is_anth) {
                        std::string fld = is_think ? "\"reasoning_content\"" : "\"content\"";
                        std::string sse = "data: {\"id\":\"" + req->req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + cts + ",\"model\":\"" + MiniJson::escape(req->model_name) +
                                          "\",\"choices\":[{\"index\":0,\"delta\":{" + (!sent_role ? "\"role\":\"assistant\"," : "") + fld + ":\"" + MiniJson::escape(d) + "\"},\"finish_reason\":null}]}\n\n";
                        sent_role = true;
                        return send_all(fd, sse.data(), sse.size());
                    } else {
                        if (is_think) {
                            if (!anth_think_open) {
                                std::string s = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" + std::to_string(anth_bi) + ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n";
                                if (!send_all(fd, s.data(), s.size())) return false;
                                anth_think_open = true;
                            }
                            std::string s = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" + std::to_string(anth_bi) + ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"" + MiniJson::escape(d) + "\"}}\n\n";
                            return send_all(fd, s.data(), s.size());
                        } else {
                            if (anth_think_open) {
                                std::string s = "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" + std::to_string(anth_bi) + "}\n\n";
                                if (!send_all(fd, s.data(), s.size())) return false;
                                anth_think_open = false; ++anth_bi;
                            }
                            if (!anth_text_open) {
                                std::string s = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" + std::to_string(anth_bi) + ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
                                if (!send_all(fd, s.data(), s.size())) return false;
                                anth_text_open = true;
                            }
                            std::string s = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" + std::to_string(anth_bi) + ",\"delta\":{\"type\":\"text_delta\",\"text\":\"" + MiniJson::escape(d) + "\"}}\n\n";
                            return send_all(fd, s.data(), s.size());
                        }
                    }
                };

                bool conn_ok = true;
                while (conn_ok) {
                    std::vector<int32_t> ch; bool done = false;
                    {
                        std::unique_lock<std::mutex> lk(req->mtx);
                        while (req->read_cursor >= req->out_tokens.size() && !req->finished) {
                            if (req->cv.wait_for(lk, std::chrono::seconds(10)) == std::cv_status::timeout &&
                                req->read_cursor >= req->out_tokens.size() && !req->finished) {
                                lk.unlock();
                                if (!send_all(fd, ": keep-alive\n\n", 14)) { conn_ok = false; break; }
                                lk.lock();
                            }
                        }
                        if (!conn_ok) { req->cancelled.store(true); break; }
                        while (req->read_cursor < req->out_tokens.size()) ch.push_back(req->out_tokens[req->read_cursor++]);
                        done = req->finished;
                    }
                    for (int32_t tid : ch) {
                        if (tid == eng_->config().im_end_id || tid == eng_->config().eos_token_id) continue;
                        std::string piece = tok_->decode_one(tid, false);
                        if (st_mode == S_TOOLBUF) tool_buf += piece;
                        else pend += piece;
                    }

                    // Process state transitions & emit live deltas
                    bool progress = true;
                    while (progress && conn_ok) {
                        progress = false;
                        if (st_mode == S_THINK) {
                            size_t te_len = 0;
                            size_t te = q4_find_think_close(pend, te_len);
                            size_t tc_in = (!req->tools.empty()) ? pend.find("<tool_call>") : std::string::npos;
                            if (te != std::string::npos && (tc_in == std::string::npos || te < tc_in)) {
                                std::string rpart = pend.substr(0, te);
                                pend.erase(0, te + te_len);
                                size_t vn = valid_utf8_prefix_len(rpart);
                                if (vn > 0 && !emit_delta(true, rpart.substr(0, vn))) { conn_ok = false; break; }
                                st_mode = S_TEXT;
                                trim_post_think = true;
                                progress = true;
                            } else if (tc_in != std::string::npos) {
                                std::string rpart = pend.substr(0, tc_in);
                                tool_buf = pend.substr(tc_in);
                                pend.clear();
                                size_t vn = valid_utf8_prefix_len(rpart);
                                if (vn > 0 && !emit_delta(true, rpart.substr(0, vn))) { conn_ok = false; break; }
                                st_mode = S_TOOLBUF;
                            } else {
                                size_t hold_len = (!req->tools.empty()) ? 11 : 10;
                                size_t vn = valid_utf8_prefix_len(pend);
                                size_t el = done ? vn : (vn > hold_len ? valid_utf8_prefix_len(pend.substr(0, vn - hold_len)) : 0);
                                if (el > 0) {
                                    std::string d = pend.substr(0, el); pend.erase(0, el);
                                    if (!emit_delta(true, d)) { conn_ok = false; break; }
                                }
                            }
                        } else if (st_mode == S_TEXT) {
                            if (!checked_spurious_think) {
                                if (pend.rfind("<think>", 0) == 0) {
                                    pend.erase(0, 7);
                                    st_mode = S_THINK;
                                    checked_spurious_think = true;
                                    progress = true;
                                    continue;
                                } else if (pend.size() >= 7 || done) {
                                    checked_spurious_think = true;
                                }
                            }
                            if (trim_post_think) {
                                while (!pend.empty() && (pend.front() == '\n' || pend.front() == '\r')) pend.erase(0, 1);
                                if (!pend.empty()) trim_post_think = false;
                            }
                            if (!req->stop_seqs.empty()) {
                                size_t c = 0;
                                if (find_earliest_stop(pend, req->stop_seqs, c)) { pend.resize(c); hit_s = true; done = true; }
                            }
                            size_t tc_p = std::string::npos;
                            if (!req->tools.empty()) {
                                size_t p1 = pend.find("<tool_call>");
                                size_t p2 = pend.find("<function_calls>");
                                size_t p3 = pend.find("<function=");
                                size_t p4 = pend.find("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C");
                                size_t p5 = pend.find("<|DSML|");
                                tc_p = std::min({p1, p2, p3, p4, p5});
                            }
                            if (tc_p != std::string::npos) {
                                std::string before = pend.substr(0, tc_p);
                                tool_buf = pend.substr(tc_p);
                                pend.clear();
                                // Trim trailing whitespace right before <tool_call>
                                while (!before.empty() && (before.back() == '\n' || before.back() == '\r' || before.back() == ' ')) before.pop_back();
                                size_t vn = valid_utf8_prefix_len(before);
                                if (vn > 0 && !emit_delta(false, before.substr(0, vn))) { conn_ok = false; break; }
                                st_mode = S_TOOLBUF;
                            } else {
                                size_t eff_hb = checked_spurious_think ? text_hb : std::max<size_t>(text_hb, 7);
                                size_t vn = valid_utf8_prefix_len(pend);
                                size_t el = done ? vn : (vn > eff_hb ? valid_utf8_prefix_len(pend.substr(0, vn - eff_hb)) : 0);
                                if (el > 0) {
                                    std::string d = pend.substr(0, el); pend.erase(0, el);
                                    if (!emit_delta(false, d)) { conn_ok = false; break; }
                                }
                            }
                        }
                    }

                    if (!conn_ok) { req->cancelled.store(true); break; }
                    if (done) {
                        std::vector<ToolCallItem> tcs;
                        if (st_mode == S_TOOLBUF && !tool_buf.empty()) {
                            auto p = parse_qwen4_output(tool_buf, req->tools, req->req_id, "", false);
                            // MaYun V1.0.0: Never drop literal `<tool_call>` prose when no valid tool call was parsed!
                            if (!p.content.empty()) {
                                size_t vn = valid_utf8_prefix_len(p.content);
                                if (vn > 0) emit_delta(false, p.content.substr(0, vn));
                            }
                            tcs = std::move(p.tool_calls);
                        }
                        bool has_tc = !tcs.empty();
                        if (!is_anth) {
                            for (size_t i = 0; i < tcs.size(); ++i) {
                                const auto& tc = tcs[i];
                                std::string s = "data: {\"id\":\"" + req->req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + cts + ",\"model\":\"" + MiniJson::escape(req->model_name) +
                                                "\",\"choices\":[{\"index\":0,\"delta\":{" + (!sent_role ? "\"role\":\"assistant\"," : "") + "\"tool_calls\":[{\"index\":" + std::to_string(i) +
                                                ",\"id\":\"" + MiniJson::escape(tc.id) + "\",\"type\":\"function\",\"function\":{\"name\":\"" + MiniJson::escape(tc.name) +
                                                "\",\"arguments\":\"" + MiniJson::escape(tc.args_json) + "\"}}]},\"finish_reason\":null}]}\n\n";
                                send_all(fd, s.data(), s.size()); sent_role = true;
                            }
                            std::string fr = has_tc ? "tool_calls" : ((hit_s || req->stopped_by_seq) ? "stop" : req->finish_reason);
                            std::string fin = "data: {\"id\":\"" + req->req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + cts + ",\"model\":\"" + MiniJson::escape(req->model_name) +
                                              "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + fr + "\"}]}\n\n";
                            send_all(fd, fin.data(), fin.size());
                            if (req->include_usage) {
                                std::string ub = format_sse_usage_chunk(req, cts);
                                send_all(fd, ub.data(), ub.size());
                            }
                            const char* dn = "data: [DONE]\n\n"; send_all(fd, dn, strlen(dn));
                        } else {
                            if (anth_think_open) { std::string s = "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" + std::to_string(anth_bi++) + "}\n\n"; send_all(fd, s.data(), s.size()); }
                            if (anth_text_open)  { std::string s = "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" + std::to_string(anth_bi++) + "}\n\n"; send_all(fd, s.data(), s.size()); }
                            for (const auto& tc : tcs) {
                                std::string s = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" + std::to_string(anth_bi) + ",\"content_block\":{\"type\":\"tool_use\",\"id\":\"" + MiniJson::escape(tc.id) + "\",\"name\":\"" + MiniJson::escape(tc.name) + "\",\"input\":{}}}\n\n"
                                                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" + std::to_string(anth_bi) + ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"" + MiniJson::escape(tc.args_json) + "\"}}\n\n"
                                                "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" + std::to_string(anth_bi) + "}\n\n";
                                send_all(fd, s.data(), s.size()); ++anth_bi;
                            }
                            std::string sr = has_tc ? "tool_use" : ((hit_s || req->stopped_by_seq) ? "stop_sequence" : (req->finish_reason == "length" ? "max_tokens" : "end_turn"));
                            std::string md = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" + sr + "\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":" + std::to_string(req->out_tokens.size()) + "}}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
                            send_all(fd, md.data(), md.size());
                        }
                        break;
                    }
                }
            } else {
                // Forced tool call streaming (short XML tool call)
                { std::unique_lock<std::mutex> lk(req->mtx); req->cv.wait(lk, [&]{ return req->finished; }); }
                std::string raw = tok_->decode(req->out_tokens, false);
                auto strip_end = [](std::string& s) {
                    for (const char* tag : {"<|im_end|>", "<|endoftext|>"}) {
                        size_t p = 0; size_t tl = strlen(tag);
                        while ((p = s.find(tag, p)) != std::string::npos) s.erase(p, tl);
                    }
                };
                strip_end(raw);
                auto p = parse_qwen4_output(raw, req->tools, req->req_id, req->forced_tool_name, req->started_in_think);
                if (json_mode) q4_normalize_json_response(p.content, req->response_format_type == "json_object");
                bool has_tc = !p.tool_calls.empty();
                if (!is_anth) {
                    bool sr = false;
                    if (!p.reasoning.empty()) {
                        std::string s = "data: {\"id\":\"" + req->req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + cts + ",\"model\":\"" + MiniJson::escape(req->model_name) +
                                        "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"" + MiniJson::escape(p.reasoning) + "\"},\"finish_reason\":null}]}\n\n";
                        send_all(fd, s.data(), s.size()); sr = true;
                    }
                    if (!p.content.empty()) {
                        std::string s = "data: {\"id\":\"" + req->req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + cts + ",\"model\":\"" + MiniJson::escape(req->model_name) +
                                        "\",\"choices\":[{\"index\":0,\"delta\":{" + (!sr ? "\"role\":\"assistant\"," : "") + "\"content\":\"" + MiniJson::escape(p.content) + "\"},\"finish_reason\":null}]}\n\n";
                        send_all(fd, s.data(), s.size()); sr = true;
                    }
                    for (size_t i = 0; i < p.tool_calls.size(); ++i) {
                        const auto& tc = p.tool_calls[i];
                        std::string s = "data: {\"id\":\"" + req->req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + cts + ",\"model\":\"" + MiniJson::escape(req->model_name) +
                                        "\",\"choices\":[{\"index\":0,\"delta\":{" + (!sr ? "\"role\":\"assistant\"," : "") + "\"tool_calls\":[{\"index\":" + std::to_string(i) +
                                        ",\"id\":\"" + MiniJson::escape(tc.id) + "\",\"type\":\"function\",\"function\":{\"name\":\"" + MiniJson::escape(tc.name) +
                                        "\",\"arguments\":\"" + MiniJson::escape(tc.args_json) + "\"}}]},\"finish_reason\":null}]}\n\n";
                        send_all(fd, s.data(), s.size()); sr = true;
                    }
                    std::string fr = has_tc ? "tool_calls" : req->finish_reason;
                    std::string fin = "data: {\"id\":\"" + req->req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + cts + ",\"model\":\"" + MiniJson::escape(req->model_name) +
                                      "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + fr + "\"}]}\n\n";
                    send_all(fd, fin.data(), fin.size());
                    if (req->include_usage) {
                        std::string ub = format_sse_usage_chunk(req, cts);
                        send_all(fd, ub.data(), ub.size());
                    }
                    const char* dn = "data: [DONE]\n\n"; send_all(fd, dn, strlen(dn));
                } else {
                    int bi = 0;
                    if (!p.reasoning.empty()) {
                        std::string s = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" + std::to_string(bi) + ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n"
                                        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" + std::to_string(bi) + ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"" + MiniJson::escape(p.reasoning) + "\"}}\n\n"
                                        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" + std::to_string(bi) + "}\n\n";
                        send_all(fd, s.data(), s.size()); ++bi;
                    }
                    if (!p.content.empty()) {
                        std::string s = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" + std::to_string(bi) + ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"
                                        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" + std::to_string(bi) + ",\"delta\":{\"type\":\"text_delta\",\"text\":\"" + MiniJson::escape(p.content) + "\"}}\n\n"
                                        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" + std::to_string(bi) + "}\n\n";
                        send_all(fd, s.data(), s.size()); ++bi;
                    }
                    for (const auto& tc : p.tool_calls) {
                        std::string s = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" + std::to_string(bi) + ",\"content_block\":{\"type\":\"tool_use\",\"id\":\"" + MiniJson::escape(tc.id) + "\",\"name\":\"" + MiniJson::escape(tc.name) + "\",\"input\":{}}}\n\n"
                                        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" + std::to_string(bi) + ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"" + MiniJson::escape(tc.args_json) + "\"}}\n\n"
                                        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" + std::to_string(bi) + "}\n\n";
                        send_all(fd, s.data(), s.size()); ++bi;
                    }
                    std::string sr = has_tc ? "tool_use" : (req->finish_reason == "length" ? "max_tokens" : "end_turn");
                    std::string md = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" + sr + "\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":" + std::to_string(req->out_tokens.size()) + "}}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
                    send_all(fd, md.data(), md.size());
                }
            }
        } else {
            { std::unique_lock<std::mutex> lk(req->mtx); req->cv.wait(lk, [&]{ return req->finished; }); }
            std::string raw = tok_->decode(req->out_tokens, !structured);
            if (structured) {
                for (const char* tag : {"<|im_end|>", "<|endoftext|>"}) {
                    size_t p = 0; size_t tl = strlen(tag);
                    while ((p = raw.find(tag, p)) != std::string::npos) raw.erase(p, tl);
                }
            }
            ParsedQwen4Output p = structured ? parse_qwen4_output(raw, req->tools, req->req_id, req->forced_tool_name, req->started_in_think) : ParsedQwen4Output{raw, "", {}};
            if (!req->stop_seqs.empty()) { size_t c = 0; if (find_earliest_stop(p.content, req->stop_seqs, c)) p.content.resize(c); }
            if (json_mode) q4_normalize_json_response(p.content, req->response_format_type == "json_object");
            p.content.resize(valid_utf8_prefix_len(p.content));
            p.reasoning.resize(valid_utf8_prefix_len(p.reasoning));
            bool has_tc = !p.tool_calls.empty();
            if (!is_anth) {
                std::string m = "{\"role\":\"assistant\",\"content\":" + ((has_tc && p.content.empty()) ? "null" : ("\"" + MiniJson::escape(p.content) + "\""));
                if (!p.reasoning.empty()) m += ",\"reasoning_content\":\"" + MiniJson::escape(p.reasoning) + "\"";
                if (has_tc) {
                    m += ",\"tool_calls\":[";
                    for (size_t i = 0; i < p.tool_calls.size(); ++i) {
                        if (i) m += ",";
                        m += "{\"id\":\"" + MiniJson::escape(p.tool_calls[i].id) + "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                             MiniJson::escape(p.tool_calls[i].name) + "\",\"arguments\":\"" + MiniJson::escape(p.tool_calls[i].args_json) + "\"}}";
                    }
                    m += "]";
                }
                m += "}";
                std::string fr = has_tc ? "tool_calls" : (req->stopped_by_seq ? "stop" : req->finish_reason);
                std::string resp = "{\"id\":\"" + req->req_id + "\",\"object\":\"chat.completion\",\"created\":" + cts + ",\"model\":\"" + MiniJson::escape(req->model_name) +
                                   "\",\"choices\":[{\"index\":0,\"message\":" + m + ",\"finish_reason\":\"" + fr + "\"}],\"usage\":" + format_usage_json(req) + "}";
                send_json(fd, 200, "OK", resp, req->req_id);
            } else {
                std::string cb = "["; bool f = true;
                if (!p.reasoning.empty()) { cb += "{\"type\":\"thinking\",\"thinking\":\"" + MiniJson::escape(p.reasoning) + "\"}"; f = false; }
                if (!p.content.empty() || (!has_tc && p.reasoning.empty())) { if (!f) cb += ","; cb += "{\"type\":\"text\",\"text\":\"" + MiniJson::escape(p.content) + "\"}"; f = false; }
                for (const auto& tc : p.tool_calls) {
                    if (!f) cb += ",";
                    cb += "{\"type\":\"tool_use\",\"id\":\"" + MiniJson::escape(tc.id) + "\",\"name\":\"" + MiniJson::escape(tc.name) + "\",\"input\":" + tc.args_json + "}";
                    f = false;
                }
                cb += "]";
                std::string sr = has_tc ? "tool_use" : (req->stopped_by_seq ? "stop_sequence" : (req->finish_reason == "length" ? "max_tokens" : "end_turn"));
                send_json(fd, 200, "OK", "{\"id\":\"" + req->req_id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + MiniJson::escape(req->model_name) +
                          "\",\"content\":" + cb + ",\"stop_reason\":\"" + sr + "\",\"usage\":{\"input_tokens\":" + std::to_string(req->prompt_ids.size()) +
                          ",\"output_tokens\":" + std::to_string(req->out_tokens.size()) + "}}", req->req_id);
            }
        }
        close(fd);
    }

    void scheduler_loop() {
        int eos1 = eng_->config().eos_token_id;
        int eos2 = eng_->config().im_end_id;
        int32_t think_end_id = tok_->special_id("</think>");
        std::vector<int32_t> close_think_seq = tok_->encode(
            "\n\nI have enough reasoning; I will now give a brief, direct, and honest final answer.\n</think>\n\n", true
        );
        std::vector<int32_t> short_close_think_seq = tok_->encode("\n</think>\n\n", true);
        if (close_think_seq.empty() && think_end_id >= 0) close_think_seq.push_back(think_end_id);
        if (short_close_think_seq.empty() && think_end_id >= 0) short_close_think_seq.push_back(think_end_id);
        // Dynamic 18-block contiguous GDDR7 Hot FP8 KV pool: 18 x 16,384 = 294,912 tokens (288K -> full 256K+32K in GDDR7!)
        static constexpr int N_KV_BLKS = 18;
        int blk_toks = (eng_->gpu_kv_cap() / N_KV_BLKS) & ~3; // 16,384 tokens/block

        auto blocks_needed = [&](const std::shared_ptr<InferRequest>& r) -> int {
            int need = (int)r->prompt_ids.size() + r->max_tokens + 16;
            return (need + blk_toks - 1) / blk_toks;
        };
        auto is_exclusive = [&](const std::shared_ptr<InferRequest>& r) {
            return r->want_prompt_logprobs || blocks_needed(r) > N_KV_BLKS;
        };

        auto finish_req = [&](std::shared_ptr<InferRequest>& r, int generated) {
            auto t_end = std::chrono::steady_clock::now();
            std::string fr;
            bool has_ft = false;
            std::chrono::steady_clock::time_point t_ft;
            {
                std::lock_guard<std::mutex> lk(r->mtx);
                r->finish_reason = r->stopped_by_seq ? "stop" : ((generated >= r->max_tokens) ? "length" : "stop");
                fr = r->finish_reason;
                has_ft = r->has_first_tok;
                t_ft = r->t_first_tok;
                r->finished = true;
                r->cv.notify_all();
            }
            // Desensitized single-line request telemetry (ZERO user prompt/response content logged!)
            double tot_s  = std::chrono::duration<double>(t_end - r->t_enqueued).count();
            double ttft_ms = has_ft ? std::chrono::duration<double, std::milli>(t_ft - r->t_enqueued).count() : (tot_s * 1000.0);
            double dec_s  = has_ft ? std::chrono::duration<double>(t_end - t_ft).count() : tot_s;
            double dec_tps = (generated > 1 && dec_s > 1e-4) ? ((generated - 1) / dec_s) : 0.0;
            time_t now_t = std::time(nullptr);
            struct tm tm_loc{};
            localtime_r(&now_t, &tm_loc);
            char ts[24];
            strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", &tm_loc);
            const char* ep = r->is_completions ? "cmpl" : (r->is_anthropic ? "anth" : "chat");
            printf("[REQ] %s id=%s ep=%s excl=%d eff=%s T=%.2f pt=%zu cached=%d mt=%d rt=%d ct=%d fr=%s ttft=%.1fms tot=%.2fs dec=%.1ft/s tfc=%d lb=%s cancel=%d\n",
                   ts, r->req_id.c_str(), ep, r->used_exclusive ? 1 : 0, r->reasoning_effort.c_str(), r->temperature,
                   r->prompt_ids.size(), r->cached_prompt_tokens, r->max_tokens,
                   r->reasoning_tokens.load(std::memory_order_relaxed), generated, fr.c_str(),
                   ttft_ms, tot_s, dec_tps,
                   r->thinking_forced_close.load(std::memory_order_relaxed) ? 1 : 0,
                   r->loop_reason, r->cancelled.load(std::memory_order_relaxed) ? 1 : 0);
            fflush(stdout);
        };

        // Effort-calibrated default thinking ceilings (prevent "雷霆大思考" when clients send max_tokens=8192/32768!)
        auto env_int = [](const char* k, int defv) {
            const char* v = getenv(k);
            return (v && atoi(v) > 0) ? atoi(v) : defv;
        };
        const int cap_think_low   = env_int("MAYUN_THINK_CAP_LOW",    512);
        const int cap_think_med   = env_int("MAYUN_THINK_CAP_MEDIUM", 768);
        const int cap_think_high  = env_int("MAYUN_THINK_CAP_HIGH",   2048);
        const int cap_think_xhigh = env_int("MAYUN_THINK_CAP_XHIGH",  3072);

        auto compute_store_L = [&](const std::shared_ptr<InferRequest>& r) -> int {
            int n = (int)r->prompt_ids.size();
            if (n < 260) return 0;
            if (!r->is_completions) {
                for (int i = n - 1; i >= 256; --i) {
                    if (r->prompt_ids[i] == eos2) {
                        int cand = i & ~3;
                        if (cand >= 256 && cand < n) return cand;
                        break;
                    }
                }
            }
            return (n - 1) & ~3;
        };

        struct PrefillJob {
            int sid = 0;
            int blk0 = 0, nblks = 1, kv_cap = 0;
            std::shared_ptr<InferRequest> req;
            int off = 0;
            bool stored_prefix = false;
            bool stored_sys_prefix = false;
        };
        struct ActiveJob {
            int sid = 0;
            int blk0 = 0, nblks = 1, kv_cap = 0;
            std::shared_ptr<InferRequest> req;
            int32_t cur = 0, prev1 = 0, prev2 = 0;
            int pos = 0, generated = 0;
            uint64_t rng = 0;
            std::string sacc;
            std::vector<int32_t> full_seq;
            DualSamDrafter sam;
            double ema_acc = 3.5;
            int df_steps = 0, df_m5_steps = 0, df_m8_steps = 0, df_acc_sum = 0;
            double df_ms_draft = 0.0, df_ms_verify = 0.0, df_ms_rb = 0.0;
            // Lightweight Anti-Overthinking Guard: scale-invariant budget + exact/trigram loop breaker
            bool in_think = false;
            bool df_disabled = false;
            bool cb_tripped = false;
            int think_toks = 0;
            int think_budget = 0;
            std::string think_window;
            std::unordered_map<uint64_t, int> think_ngrams;
            std::unordered_map<uint64_t, int> ans_ngrams;
            std::vector<int32_t> force_queue;
        };

        auto update_think_guard = [&](ActiveJob& a, int32_t tok, size_t seq_len) -> bool {
            if (!a.in_think) {
                // Mid-block speculative race guard: if model naturally emitted `</think>` later in the same verified block
                // where think_budget triggered, cancel the pending forced bridge so we never inject a duplicate `</think>`!
                if (!a.force_queue.empty() && think_end_id >= 0 && tok == think_end_id) {
                    a.force_queue.clear();
                    if (a.req->thinking_forced_close.exchange(false, std::memory_order_relaxed)) {
                        thinking_forced_closes_.fetch_sub(1, std::memory_order_relaxed);
                    }
                    if (a.req->loop_broken.exchange(false, std::memory_order_relaxed)) {
                        a.req->loop_reason = "none";
                        loop_breaks_.fetch_sub(1, std::memory_order_relaxed);
                    }
                    return true;
                }
                // Duplicate </think> restart guard: after forced-close, if model emits a full answer (>=64 post-think toks)
                // and then tries to emit a spurious second `</think>` to repeat the entire answer, stop cleanly BEFORE pushing it!
                if (!a.req->ignore_eos && a.req->started_in_think && think_end_id >= 0 && tok == think_end_id &&
                    a.generated >= a.think_toks + 64) {
                    return false;
                }
                // Layer 3: Post-think verbatim 64-token loop breaker (>= 6 exact repeats -> clean stop; never trips on SVG spokes or tables!)
                if (!a.req->ignore_eos && a.generated >= 512 && seq_len >= 64 && seq_len <= a.full_seq.size()) {
                    uint64_t h = 14695981039346656037ULL;
                    size_t base = seq_len - 64;
                    for (size_t k = 0; k < 64; ++k) {
                        h ^= (uint64_t)(uint32_t)a.full_seq[base + k];
                        h *= 1099511628211ULL;
                    }
                    if (++a.ans_ngrams[h] >= 6) {
                        a.req->loop_broken.store(true, std::memory_order_relaxed);
                        a.req->loop_reason = "ans_64tok";
                        loop_breaks_.fetch_add(1, std::memory_order_relaxed);
                        return false;
                    }
                }
                return true;
            }
            if (think_end_id >= 0 && tok == think_end_id) {
                a.in_think = false;
                a.think_ngrams.clear();
                a.think_window.clear();
                return true;
            }
            a.think_toks++;
            a.req->reasoning_tokens.store(a.think_toks, std::memory_order_relaxed);
            bool loop_hit = false;
            const char* hit_reason = nullptr;
            // Exact 20-token n-gram loop detector inside <think>
            if (a.think_toks >= 96 && seq_len >= 20 && seq_len <= a.full_seq.size()) {
                uint64_t h = 14695981039346656037ULL;
                size_t base = seq_len - 20;
                for (size_t k = 0; k < 20; ++k) {
                    h ^= (uint64_t)(uint32_t)a.full_seq[base + k];
                    h *= 1099511628211ULL;
                }
                if (++a.think_ngrams[h] >= 3) { loop_hit = true; hit_reason = "think_ngram"; }
            }
            // Unified EN/CJK 3-gram soft-loop detector inside <think>
            if (!loop_hit) {
                std::string piece = tok_->decode_one(tok, false);
                if (!piece.empty()) {
                    a.think_window += piece;
                    if (a.think_window.size() > 1600) {
                        size_t cut = a.think_window.size() - 1600;
                        while (cut < a.think_window.size() && (((unsigned char)a.think_window[cut] & 0xC0) == 0x80)) ++cut;
                        a.think_window.erase(0, cut);
                    }
                }
                if (a.think_toks >= 320 && (a.think_toks & 31) == 0 && detect_trigram_soft_loop(a.think_window)) {
                    loop_hit = true; hit_reason = "think_trigram";
                }
            }
            if (a.force_queue.empty() && !close_think_seq.empty() &&
                (loop_hit || (a.think_budget > 0 && a.think_toks >= a.think_budget))) {
                int rem_toks = a.req->max_tokens - a.generated;
                int rem_kv   = a.kv_cap - a.pos - 4;
                a.force_queue = (rem_toks > (int)close_think_seq.size() + 10 && rem_kv > (int)close_think_seq.size() + 4)
                                ? close_think_seq : short_close_think_seq;
                a.req->thinking_forced_close.store(true, std::memory_order_relaxed);
                thinking_forced_closes_.fetch_add(1, std::memory_order_relaxed);
                if (loop_hit) {
                    a.req->loop_broken.store(true, std::memory_order_relaxed);
                    if (hit_reason) a.req->loop_reason = hit_reason;
                    loop_breaks_.fetch_add(1, std::memory_order_relaxed);
                }
                a.in_think = false;
                a.think_ngrams.clear();
                a.think_window.clear();
            }
            return true;
        };

        std::vector<bool> slot_used(max_slots_, false);
        int blk_owner[N_KV_BLKS];
        for (int b = 0; b < N_KV_BLKS; ++b) blk_owner[b] = -1;
        std::vector<PrefillJob> prefilling;
        std::vector<ActiveJob> active;

        auto try_alloc = [&](int nblks, int& out_sid, int& out_blk0) -> bool {
            int sid = -1;
            for (int i = 0; i < max_slots_; ++i) if (!slot_used[i]) { sid = i; break; }
            if (sid < 0) return false;
            int run = 0;
            for (int b = 0; b < N_KV_BLKS; ++b) {
                if (blk_owner[b] < 0) {
                    if (++run == nblks) {
                        int b0 = b - nblks + 1;
                        slot_used[sid] = true;
                        for (int k = b0; k < b0 + nblks; ++k) blk_owner[k] = sid;
                        out_sid = sid; out_blk0 = b0;
                        return true;
                    }
                } else {
                    run = 0;
                }
            }
            return false;
        };
        auto release_slot = [&](int sid, int blk0, int nblks) {
            slot_used[sid] = false;
            for (int k = blk0; k < blk0 + nblks && k < N_KV_BLKS; ++k) {
                if (blk_owner[k] == sid) blk_owner[k] = -1;
            }
        };

        // Shared first-token promotion (used by BOTH regular concurrent prefill AND exclusive 1M-context prefill!)
        auto promote_prefill_to_active = [&](PrefillJob& pj, const TopKCandidate* top_ptr, int fk) {
            if (pj.req->max_tokens <= 0 || pj.req->cancelled.load()) {
                finish_req(pj.req, 0);
                release_slot(pj.sid, pj.blk0, pj.nblks);
                return;
            }
            int plen = (int)pj.req->prompt_ids.size();
            uint64_t rng = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() + (uint64_t)pj.sid * 0xBF58476D1CE4E5B9ULL);
            int32_t first = sample_topk_candidates(top_ptr, fk, pj.req->temperature, pj.req->top_p, rng);
            std::string sacc;
            bool keep = push_token(pj.req, first, sacc);
            bool hit_eos = (!pj.req->ignore_eos && (first == eos1 || first == eos2));
            if (!keep || hit_eos || pj.req->max_tokens <= 1 || pj.req->cancelled.load()) {
                finish_req(pj.req, 1);
                release_slot(pj.sid, pj.blk0, pj.nblks);
                return;
            }
            int32_t p1 = (plen >= 1) ? pj.req->prompt_ids[plen - 1] : eos1;
            int32_t p2 = (plen >= 2) ? pj.req->prompt_ids[plen - 2] : eos1;
            ActiveJob aj;
            aj.sid = pj.sid; aj.blk0 = pj.blk0; aj.nblks = pj.nblks; aj.kv_cap = pj.kv_cap;
            aj.req = pj.req;
            aj.cur = first; aj.prev1 = p1; aj.prev2 = p2;
            aj.pos = plen; aj.generated = 1; aj.rng = rng;
            aj.sacc = std::move(sacc);
            aj.full_seq = pj.req->prompt_ids;
            aj.full_seq.push_back(first);
            aj.in_think = pj.req->started_in_think && (think_end_id >= 0);
            if (aj.in_think) {
                if (pj.req->thinking_budget > 0) {
                    int rsv = std::clamp(pj.req->max_tokens / 4, 64, 1024);
                    aj.think_budget = std::min(pj.req->thinking_budget, std::max(16, pj.req->max_tokens - rsv));
                } else {
                    const std::string& reff = pj.req->reasoning_effort;
                    int effort_cap = (reff == "low") ? cap_think_low : ((reff == "high") ? cap_think_high : ((reff == "xhigh") ? cap_think_xhigh : cap_think_med));
                    int effort_pct = (reff == "low") ? 30 : ((reff == "high") ? 55 : ((reff == "xhigh") ? 65 : 40));
                    int avail = pj.req->max_tokens - std::min(312, (pj.req->max_tokens * 4) / 5);
                    aj.think_budget = std::min(effort_cap, std::max(12, (avail * effort_pct) / 100));
                }
                update_think_guard(aj, first, aj.full_seq.size());
            }
            active.push_back(std::move(aj));
        };

        while (running_) {
            // 0. Proactive Host-RAM Pressure Reclaim: release non-swappable pinned prefix slabs BEFORE hitting Drain/503!
            {
                auto plv = pressure_.sample();
                if (plv >= PressureMonitor::Drain) {
                    size_t freed = eng_->evict_prefix_cache_to_bytes(0);
                    if (freed > 0) {
                        fprintf(stderr, "[MaYun V1.0.0 Pressure=%s] Evicted %.1f MiB pinned prefix slabs\n",
                                PressureMonitor::level_name(plv), freed / (1024.0 * 1024.0));
                    }
                } else if (plv >= PressureMonitor::Protect) {
                    size_t freed = eng_->evict_prefix_cache_to_bytes(2ULL << 30);
                    if (freed > 0) {
                        fprintf(stderr, "[MaYun V1.0.0 Pressure=Protect] Trimmed %.1f MiB pinned prefix slabs to 2 GiB\n",
                                freed / (1024.0 * 1024.0));
                    }
                }
            }

            // 1. Wait if completely idle
            if (active.empty() && prefilling.empty()) {
                std::unique_lock<std::mutex> lk(queue_mtx_);
                sched_cv_.wait(lk, [&]{ return !pending_.empty() || !running_; });
                if (!running_) break;

                // Exclusive Long-Context (>256K) or Exact-Logprobs Request runs cleanly on slot 0 (full 1M context!)
                // AND flows into unified `active` loop so it receives 100% of think_budget + 3-layer loop breakers (0 runaway loops!)
                if (is_exclusive(pending_.front())) {
                    auto req = pending_.front();
                    pending_.erase(pending_.begin());
                    pending_count_.store((int)pending_.size(), std::memory_order_relaxed);
                    lk.unlock();

                    req->used_exclusive = true;
                    slot_used[0] = true;
                    for (int b = 0; b < N_KV_BLKS; ++b) blk_owner[b] = 0;
                    eng_->configure_slot(0, 0, max_ctx_);
                    int fk = (req->temperature <= 1e-5f) ? 4 : 64;
                    int plen = (int)req->prompt_ids.size();
                    const auto* vsplices = req->vis_splices.empty() ? nullptr : &req->vis_splices;
                    const auto* vstamps  = req->img_stamps.empty()  ? nullptr : &req->img_stamps;
                    int cached = (!req->want_prompt_logprobs) ? eng_->prefix_cache_restore(0, req->cache_salt, req->prompt_ids, vstamps) : 0;
                    req->cached_prompt_tokens = cached;

                    std::vector<TopKCandidate> top;
                    int store_L = (!req->want_prompt_logprobs && cached == 0 && plen <= eng_->gpu_kv_cap())
                                  ? compute_store_L(req) : 0;
                    if (store_L > 0) {
                        eng_->prefill_chunk_seq(0, req->prompt_ids, 0, store_L, fk, false, nullptr, nullptr, nullptr, vsplices);
                        eng_->prefix_cache_store(0, req->cache_salt, req->prompt_ids, store_L, vstamps);
                        top = eng_->prefill_chunk_seq(0, req->prompt_ids, store_L, plen - store_L, fk, true, nullptr, nullptr, nullptr, vsplices);
                    } else {
                        top = eng_->prefill_chunk_seq(0, req->prompt_ids, cached, plen - cached, fk, true,
                                                      req->want_prompt_logprobs ? &req->prompt_logprobs : nullptr,
                                                      nullptr, nullptr, vsplices);
                    }
                    PrefillJob excl_pj{0, 0, N_KV_BLKS, max_ctx_, req, plen, true, true};
                    promote_prefill_to_active(excl_pj, top.data(), fk);
                    continue;
                }
            }

            // 2. Instant Iteration-Level Admission into Free Contiguous KV Blocks (ZERO head-of-line blocking!)
            {
                std::lock_guard<std::mutex> lk(queue_mtx_);
                while (!pending_.empty()) {
                    if (is_exclusive(pending_.front())) break;
                    int nb = blocks_needed(pending_.front());
                    int sid = -1, blk0 = 0;
                    if (!try_alloc(nb, sid, blk0)) break;
                    auto req = pending_.front();
                    pending_.erase(pending_.begin());
                    pending_count_.store((int)pending_.size(), std::memory_order_relaxed);
                    int scap = nb * blk_toks;
                    eng_->configure_slot(sid, blk0 * blk_toks, scap);
                    const auto* vstamps = req->img_stamps.empty() ? nullptr : &req->img_stamps;
                    int cached = eng_->prefix_cache_restore(sid, req->cache_salt, req->prompt_ids, vstamps);
                    req->cached_prompt_tokens = cached;
                    prefilling.push_back({sid, blk0, nb, scap, req, cached, cached > 0, cached > 0});
                }
            }

            // 3. Shortest-Remaining-Prefill-First (SRPF) Packed Multi-Seq TBO Prefill + Single-Seq Chunked-Prefill
            if (!prefilling.empty()) {
                auto find_sys_store_L = [&](const PrefillJob& pj, int store_L) -> int {
                    if (pj.stored_sys_prefix || pj.req->is_completions || store_L <= 256) return 0;
                    for (int i = 256; i < store_L; ++i) {
                        if (pj.req->prompt_ids[i] == eos2) {
                            int cand = i & ~3;
                            if (cand >= 256 && cand < store_L) return cand;
                            break;
                        }
                    }
                    return 0;
                };

                // Reap any cancelled prefilling jobs first
                for (size_t i = 0; i < prefilling.size(); ) {
                    if (prefilling[i].req->cancelled.load()) {
                        finish_req(prefilling[i].req, 0);
                        release_slot(prefilling[i].sid, prefilling[i].blk0, prefilling[i].nblks);
                        prefilling.erase(prefilling.begin() + (ptrdiff_t)i);
                    } else {
                        ++i;
                    }
                }

                // P0: Pack >=2 concurrent text-only prefill jobs into 2 balanced FP8-wire TBO micro-batches!
                static bool no_packed_pf = (getenv("MAYUN_NO_PACKED_PREFILL") != nullptr && atoi(getenv("MAYUN_NO_PACKED_PREFILL")) != 0);
                bool did_packed = false;
                if (!no_packed_pf && prefilling.size() >= 2) {
                    std::vector<size_t> elig;
                    elig.reserve(prefilling.size());
                    for (size_t i = 0; i < prefilling.size(); ++i) {
                        const auto& pj = prefilling[i];
                        if (pj.req->vis_splices.empty() && !pj.req->want_prompt_logprobs &&
                            (int)pj.req->prompt_ids.size() > pj.off) {
                            elig.push_back(i);
                        }
                    }
                    if (elig.size() >= 2) {
                        std::sort(elig.begin(), elig.end(), [&](size_t a, size_t b) {
                            return ((int)prefilling[a].req->prompt_ids.size() - prefilling[a].off) <
                                   ((int)prefilling[b].req->prompt_ids.size() - prefilling[b].off);
                        });
                        int mb_cap = active.empty() ? eng_->max_chunk_M() : std::min(eng_->max_chunk_M(), 1024);
                        std::vector<Qwen4Engine::PackedPrefillSeg> segs[2];
                        struct PackedMeta { size_t pj_idx; int store_L; int sys_store_L; };
                        std::vector<PackedMeta> metas[2];
                        int M_mb[2] = {0, 0};
                        int batch_fk = 4;

                        for (size_t idx : elig) {
                            const auto& pj = prefilling[idx];
                            int mb = (M_mb[0] <= M_mb[1]) ? 0 : 1;
                            int room = mb_cap - M_mb[mb];
                            if (room <= 0) {
                                mb = 1 - mb;
                                room = mb_cap - M_mb[mb];
                                if (room <= 0) break;
                            }
                            int plen = (int)pj.req->prompt_ids.size();
                            // Preserve system prefix cache and long-prompt (>=4K) prefix cache; skip redundant 4-tok tail split on concurrent short prompts!
                            int store_L = (!pj.stored_prefix && plen >= 4096) ? compute_store_L(pj.req) : 0;
                            int sys_store_L = find_sys_store_L(pj, pj.stored_prefix ? 0 : compute_store_L(pj.req));
                            int target = plen;
                            if (sys_store_L > pj.off && sys_store_L < plen) target = sys_store_L;
                            else if (store_L > pj.off && store_L < plen)    target = store_L;
                            int rem_seg = target - pj.off;
                            if (rem_seg <= 0) continue;
                            // Avoid slicing a whole prompt into a tiny fragment when micro-batch is already >=70% full (cuts avg TTFT!)
                            if (M_mb[mb] >= (mb_cap * 7) / 10 && rem_seg > room && rem_seg <= mb_cap) continue;
                            int take = std::min(room, rem_seg);
                            bool want_lm = (pj.off + take >= plen);
                            if (want_lm && pj.req->temperature > 1e-5f) batch_fk = 64;
                            segs[mb].push_back({pj.sid, &pj.req->prompt_ids, pj.off, take, 0, want_lm});
                            metas[mb].push_back({idx, store_L, sys_store_L});
                            M_mb[mb] += take;
                        }

                        if (!segs[0].empty() && !segs[1].empty()) {
                            auto packed_top = eng_->prefill_packed_batch(segs[0], segs[1], batch_fk);
                            std::vector<size_t> done_indices;
                            int lm_cursor = 0;
                            for (int mb = 0; mb < 2; ++mb) {
                                for (size_t k = 0; k < segs[mb].size(); ++k) {
                                    auto& pj = prefilling[metas[mb][k].pj_idx];
                                    const auto& s = segs[mb][k];
                                    pj.off += s.len;
                                    int sys_L = metas[mb][k].sys_store_L;
                                    int st_L  = metas[mb][k].store_L;
                                    if (sys_L > 0 && !pj.stored_sys_prefix && pj.off == sys_L) {
                                        eng_->prefix_cache_store(pj.sid, pj.req->cache_salt, pj.req->prompt_ids, sys_L, nullptr);
                                        pj.stored_sys_prefix = true;
                                    }
                                    if (st_L > 0 && !pj.stored_prefix && pj.off == st_L && st_L < (int)pj.req->prompt_ids.size()) {
                                        eng_->prefix_cache_store(pj.sid, pj.req->cache_salt, pj.req->prompt_ids, st_L, nullptr);
                                        pj.stored_prefix = true;
                                    }
                                    if (s.want_lm) {
                                        promote_prefill_to_active(pj, packed_top.data() + (size_t)lm_cursor * batch_fk, batch_fk);
                                        ++lm_cursor;
                                        done_indices.push_back(metas[mb][k].pj_idx);
                                    }
                                }
                            }
                            std::sort(done_indices.rbegin(), done_indices.rend());
                            for (size_t di : done_indices) prefilling.erase(prefilling.begin() + (ptrdiff_t)di);
                            did_packed = true;
                        }
                    }
                }

                if (!did_packed && !prefilling.empty()) {
                    size_t best_i = 0;
                    int best_rem = (int)prefilling[0].req->prompt_ids.size() - prefilling[0].off;
                    for (size_t i = 1; i < prefilling.size(); ++i) {
                        int r = (int)prefilling[i].req->prompt_ids.size() - prefilling[i].off;
                        if (r < best_rem) { best_rem = r; best_i = i; }
                    }
                    auto& pj = prefilling[best_i];
                    int plen = (int)pj.req->prompt_ids.size();
                    int store_L = pj.stored_prefix ? 0 : compute_store_L(pj.req);
                    int sys_store_L = find_sys_store_L(pj, store_L);
                    int fk = (pj.req->temperature <= 1e-5f) ? 4 : 64;
                    const auto* vsplices = pj.req->vis_splices.empty() ? nullptr : &pj.req->vis_splices;
                    const auto* vstamps  = pj.req->img_stamps.empty()  ? nullptr : &pj.req->img_stamps;

                    std::vector<TopKCandidate> top;
                    bool is_final = false;
                    if (active.empty()) {
                        // Zero-Drain Continuous Prefill when solo, yielding within 1 chunk if another request arrives!
                        auto should_yield = [&]() { return pending_count_.load(std::memory_order_relaxed) > 0 || prefilling.size() > 1; };
                        int target = plen;
                        if (sys_store_L > pj.off && sys_store_L < plen) target = sys_store_L;
                        else if (store_L > pj.off && store_L < plen)    target = store_L;
                        int done = 0;
                        bool want_lm = (target >= plen);
                        top = eng_->prefill_chunk_seq(pj.sid, pj.req->prompt_ids, pj.off, target - pj.off, fk, want_lm, nullptr, should_yield, &done, vsplices);
                        pj.off += done;
                        if (sys_store_L > 0 && !pj.stored_sys_prefix && pj.off == sys_store_L) {
                            eng_->prefix_cache_store(pj.sid, pj.req->cache_salt, pj.req->prompt_ids, sys_store_L, vstamps);
                            pj.stored_sys_prefix = true;
                            if (!should_yield()) {
                                int next_t = (store_L > pj.off && store_L < plen) ? store_L : plen;
                                int d2 = 0;
                                top = eng_->prefill_chunk_seq(pj.sid, pj.req->prompt_ids, pj.off, next_t - pj.off, fk, next_t >= plen, nullptr, should_yield, &d2, vsplices);
                                pj.off += d2;
                            }
                        }
                        if (store_L > 0 && !pj.stored_prefix && pj.off == store_L && store_L < plen) {
                            eng_->prefix_cache_store(pj.sid, pj.req->cache_salt, pj.req->prompt_ids, store_L, vstamps);
                            pj.stored_prefix = true;
                            if (!should_yield()) {
                                int rem_done = 0;
                                top = eng_->prefill_chunk_seq(pj.sid, pj.req->prompt_ids, store_L, plen - store_L, fk, true, nullptr, nullptr, &rem_done, vsplices);
                                pj.off += rem_done;
                            }
                        }
                        is_final = (pj.off >= plen);
                    } else {
                        int clen = std::min(1536, plen - pj.off);
                        if (sys_store_L > pj.off && pj.off + clen >= sys_store_L) {
                            int s_len = sys_store_L - pj.off;
                            eng_->prefill_chunk_seq(pj.sid, pj.req->prompt_ids, pj.off, s_len, fk, false, nullptr, nullptr, nullptr, vsplices);
                            eng_->prefix_cache_store(pj.sid, pj.req->cache_salt, pj.req->prompt_ids, sys_store_L, vstamps);
                            pj.stored_sys_prefix = true;
                            pj.off = sys_store_L;
                            is_final = false;
                        } else {
                            is_final = (pj.off + clen >= plen);
                            if (is_final && store_L > pj.off && store_L < plen) {
                                eng_->prefill_chunk_seq(pj.sid, pj.req->prompt_ids, pj.off, store_L - pj.off, fk, false, nullptr, nullptr, nullptr, vsplices);
                                eng_->prefix_cache_store(pj.sid, pj.req->cache_salt, pj.req->prompt_ids, store_L, vstamps);
                                pj.stored_prefix = true;
                                top = eng_->prefill_chunk_seq(pj.sid, pj.req->prompt_ids, store_L, plen - store_L, fk, true, nullptr, nullptr, nullptr, vsplices);
                            } else {
                                top = eng_->prefill_chunk_seq(pj.sid, pj.req->prompt_ids, pj.off, clen, fk, is_final, nullptr, nullptr, nullptr, vsplices);
                            }
                            pj.off += clen;
                        }
                    }

                    if (is_final) {
                        promote_prefill_to_active(pj, top.data(), fk);
                        prefilling.erase(prefilling.begin() + (ptrdiff_t)best_i);
                    }
                }
            }

            // 4. Interleaved Decode Step (Hybrid Dual-SAM + Adaptive M=5/M=8 Ping-Pong DFlash2!)
            // 4a. Fast Batch-Bridge Injection for any active request triggering Anti-Overthinking soft-close:
            //     Feeds [cur, ...bridge, </think>\n\n] in ONE ~18ms prefill_chunk_seq call AND keeps DFlash2 100% synced!
            if (!active.empty()) {
                for (size_t bi = 0; bi < active.size(); ) {
                    auto& a = active[bi];
                    if (a.force_queue.empty()) { ++bi; continue; }
                    std::vector<int32_t> fq = std::move(a.force_queue);
                    a.force_queue.clear();
                    int avail_add = std::max(0, std::min(a.req->max_tokens - a.generated - 1, a.kv_cap - a.pos - 3));
                    if (avail_add <= 0) { ++bi; continue; }
                    // Never truncate `</think>` off the end of the long bridge if remaining token budget is tight!
                    if (avail_add < (int)fq.size() && !short_close_think_seq.empty()) {
                        fq = short_close_think_seq;
                    }
                    int max_add = std::min((int)fq.size(), avail_add);
                    fq.resize((size_t)max_add);
                    bool keep_all = true;
                    int pushed = 0;
                    for (int32_t bt : fq) {
                        a.full_seq.push_back(bt);
                        a.generated++;
                        pushed++;
                        if (!push_token(a.req, bt, a.sacc)) { keep_all = false; break; }
                    }
                    if (!keep_all || a.generated >= a.req->max_tokens || a.req->cancelled.load()) {
                        finish_req(a.req, a.generated);
                        release_slot(a.sid, a.blk0, a.nblks);
                        active.erase(active.begin() + (ptrdiff_t)bi);
                        continue;
                    }
                    int batch_topk = (a.req->temperature > 1e-5f) ? 64 : 4;
                    int feed_len = 1 + pushed; // [a.cur, fq[0..pushed-1]]
                    auto top = eng_->prefill_chunk_seq(a.sid, a.full_seq, a.pos, feed_len, batch_topk, true);
                    int32_t nxt = sample_topk_candidates(top.data(), batch_topk, a.req->temperature, a.req->top_p, a.rng);
                    a.pos += feed_len;
                    a.prev2 = (a.full_seq.size() >= 2) ? a.full_seq[a.full_seq.size() - 2] : a.prev1;
                    a.prev1 = a.full_seq.back();
                    a.cur = nxt;
                    a.generated++;
                    a.full_seq.push_back(nxt);
                    bool keep = push_token(a.req, nxt, a.sacc);
                    bool hit_eos = (!a.req->ignore_eos && (nxt == eos1 || nxt == eos2));
                    if (!keep || hit_eos || a.generated >= a.req->max_tokens || a.pos >= a.kv_cap - 2 || a.req->cancelled.load()) {
                        finish_req(a.req, a.generated);
                        release_slot(a.sid, a.blk0, a.nblks);
                        active.erase(active.begin() + (ptrdiff_t)bi);
                    } else {
                        ++bi;
                    }
                }
            }
            if (!active.empty()) {
                auto is_cb_tripped = [](ActiveJob& a) {
                    if (a.cb_tripped) return true;
                    double min_acc = (a.req->temperature > 1e-5f) ? 1.45 : 1.40;
                    double avg_acc = (a.df_steps > 0) ? ((double)a.df_acc_sum / a.df_steps) : 4.0;
                    if (a.df_steps >= 10 && a.ema_acc < min_acc && avg_acc < min_acc + 0.15) {
                        a.cb_tripped = true;
                        return true;
                    }
                    return false;
                };
                if (active.size() == 1 && prefilling.empty() && active[0].sid < Qwen4Engine::MAX_SPEC_SLOTS &&
                    eng_->dflash2_ready() && !active[0].df_disabled && active[0].force_queue.empty() &&
                    active[0].pos > 0 && active[0].pos + 8 < active[0].kv_cap &&
                    active[0].generated + 3 <= active[0].req->max_tokens &&
                    !is_cb_tripped(active[0])) {
                    auto& a = active[0];
                    int32_t committed[16];
                    double d_ms = 0.0, v_ms = 0.0, r_ms = 0.0;
                    int vM = 8;
                    int rem_draft = std::max(1, a.req->max_tokens - a.generated - 1);
                    int n_emit = eng_->step_dflash2_single(
                        a.sid, a.full_seq, a.cur, a.pos,
                        a.req->temperature, a.req->top_p, a.rng, &a.sam,
                        committed, &a.ema_acc, &d_ms, &v_ms, &r_ms, &vM, rem_draft
                    );
                    a.df_steps++;
                    if (vM <= 5) a.df_m5_steps++; else a.df_m8_steps++;
                    a.df_acc_sum += n_emit;
                    a.df_ms_draft += d_ms; a.df_ms_verify += v_ms; a.df_ms_rb += r_ms;
                    a.pos += n_emit;
                    bool done = false;
                    size_t seq_base = (a.full_seq.size() >= (size_t)n_emit) ? (a.full_seq.size() - (size_t)n_emit) : 0;
                    for (int i = 0; i < n_emit; ++i) {
                        int32_t tok = committed[i];
                        a.prev2 = a.prev1; a.prev1 = a.cur; a.cur = tok;
                        a.generated++;
                        bool guard_ok = update_think_guard(a, tok, seq_base + (size_t)i + 1);
                        bool keep = guard_ok && push_token(a.req, tok, a.sacc, a.in_think);
                        bool hit_eos = (!a.req->ignore_eos && (tok == eos1 || tok == eos2));
                        if (!keep || hit_eos || a.generated >= a.req->max_tokens || a.req->cancelled.load()) {
                            done = true; break;
                        }
                    }
                    if (done || a.pos >= a.kv_cap - 2) {
                        if (eng_->dflash_stats_enabled() && a.df_steps > 0) {
                            double tot_ms = a.df_ms_draft + a.df_ms_verify + a.df_ms_rb;
                            printf("[DFlash2+SAM v16.0] slot=%d T=%.2f steps=%d (M<=5:%d M>=8:%d) avg_acc=%.2f ema=%.2f | draft=%.2fms ver=%.2fms rb=%.2fms | gen=%d (%.1f tok/s)\n",
                                   a.sid, a.req->temperature, a.df_steps, a.df_m5_steps, a.df_m8_steps,
                                   (double)a.df_acc_sum / a.df_steps, a.ema_acc,
                                   a.df_ms_draft / a.df_steps, a.df_ms_verify / a.df_steps, a.df_ms_rb / a.df_steps,
                                   a.generated, a.df_acc_sum / std::max(tot_ms / 1000.0, 1e-6));
                            fflush(stdout);
                        }
                        finish_req(a.req, a.generated);
                        release_slot(a.sid, a.blk0, a.nblks);
                        active.clear();
                    }
                } else {
                    static bool enable_batch_spec = !(getenv("MAYUN_DISABLE_BATCH_SPEC") != nullptr && atoi(getenv("MAYUN_DISABLE_BATCH_SPEC")) != 0);
                    static int  batch_spec_max_s  = getenv("MAYUN_BATCH_SPEC_MAX_S") ? std::clamp(atoi(getenv("MAYUN_BATCH_SPEC_MAX_S")), 1, Qwen4Engine::MAX_SPEC_SLOTS) : 4;
                    int cur_B = (int)active.size();
                    bool can_batch_spec = enable_batch_spec && prefilling.empty() && eng_->dflash2_ready()
                                       && cur_B >= 2 && cur_B <= batch_spec_max_s;
                    if (can_batch_spec) {
                        for (int i = 0; i < cur_B; ++i) {
                            const auto& a = active[i];
                            double b_avg = (a.df_steps > 0) ? ((double)a.df_acc_sum / a.df_steps) : 2.0;
                            bool b_cb = (a.df_steps >= 12 && a.ema_acc < 1.35 && b_avg < 1.40);
                            if (a.sid >= Qwen4Engine::MAX_SPEC_SLOTS || a.df_disabled || !a.force_queue.empty() ||
                                a.pos <= 0 || a.pos + 5 >= a.kv_cap || (a.blk0 * blk_toks + a.pos + 8) > eng_->gpu_kv_cap() ||
                                a.generated + 4 > a.req->max_tokens || b_cb) {
                                can_batch_spec = false;
                                break;
                            }
                        }
                    }

                    if (can_batch_spec) {
                        std::vector<Qwen4Engine::BatchSpecItem> bitems((size_t)cur_B);
                        std::vector<Qwen4Engine::BatchSpecItem*> bptrs((size_t)cur_B);
                        for (int i = 0; i < cur_B; ++i) {
                            auto& a = active[i];
                            auto& bi = bitems[i];
                            bi.slot_id     = a.sid;
                            bi.full_seq    = &a.full_seq;
                            bi.cur_tok     = a.cur;
                            bi.pos         = a.pos;
                            bi.temperature = a.req->temperature;
                            bi.top_p       = a.req->top_p;
                            bi.rng         = &a.rng;
                            bi.sam         = &a.sam;
                            bptrs[i]       = &bi;
                        }
                        eng_->step_dflash2_batch(bptrs);

                        std::vector<ActiveJob> next_a;
                        next_a.reserve((size_t)cur_B);
                        for (int i = 0; i < cur_B; ++i) {
                            auto& a = active[i];
                            int n_emit = bitems[i].n_commit;
                            a.df_steps++;
                            a.df_acc_sum += n_emit;
                            a.ema_acc = 0.88 * a.ema_acc + 0.12 * (double)n_emit;
                            a.pos += n_emit;
                            bool done = false;
                            size_t seq_base = (a.full_seq.size() >= (size_t)n_emit) ? (a.full_seq.size() - (size_t)n_emit) : 0;
                            for (int k = 0; k < n_emit; ++k) {
                                int32_t tok = bitems[i].out_committed[k];
                                a.prev2 = a.prev1; a.prev1 = a.cur; a.cur = tok;
                                a.generated++;
                                bool guard_ok = update_think_guard(a, tok, seq_base + (size_t)k + 1);
                                bool keep = guard_ok && push_token(a.req, tok, a.sacc, a.in_think);
                                bool hit_eos = (!a.req->ignore_eos && (tok == eos1 || tok == eos2));
                                if (!keep || hit_eos || a.generated >= a.req->max_tokens || a.req->cancelled.load()) {
                                    done = true; break;
                                }
                            }
                            if (done || a.pos >= a.kv_cap - 2) {
                                finish_req(a.req, a.generated);
                                release_slot(a.sid, a.blk0, a.nblks);
                            } else {
                                next_a.push_back(std::move(a));
                            }
                        }
                        active = std::move(next_a);
                    } else {
                        int n_decode_steps = prefilling.empty() ? 1 : 2;
                        for (int ds = 0; ds < n_decode_steps && !active.empty(); ++ds) {
                            int bsz = (int)active.size();
                            bool any_temp = false;
                            for (int i = 0; i < bsz; ++i) if (active[i].req->temperature > 1e-5f) any_temp = true;
                            int batch_topk = any_temp ? 64 : 4;

                            std::vector<TopKCandidate> out;
                            if (bsz == 1) {
                                auto& a = active[0];
                                out = eng_->forward_single_seq(a.sid, {a.cur}, a.pos, batch_topk, &a.full_seq);
                            } else {
                                std::vector<int> sids(bsz);
                                std::vector<int32_t> toks(bsz), poss(bsz);
                                std::vector<std::pair<int32_t, int32_t>> p2s(bsz);
                                for (int i = 0; i < bsz; ++i) {
                                    sids[i] = active[i].sid; toks[i] = active[i].cur; poss[i] = active[i].pos;
                                    p2s[i] = {active[i].prev2, active[i].prev1};
                                }
                                out = eng_->decode_batch(sids, toks, poss, p2s, batch_topk);
                            }

                            std::vector<ActiveJob> next_a;
                            next_a.reserve((size_t)bsz);
                            bool need_bridge = false;
                            for (int i = 0; i < bsz; ++i) {
                                auto& a = active[i];
                                int32_t nxt = sample_topk_candidates(out.data() + (size_t)i * batch_topk, batch_topk, a.req->temperature, a.req->top_p, a.rng);
                                a.prev2 = a.prev1; a.prev1 = a.cur; a.cur = nxt;
                                a.pos++; a.generated++;
                                a.full_seq.push_back(nxt);
                                bool guard_ok = update_think_guard(a, nxt, a.full_seq.size());
                                bool keep = guard_ok && push_token(a.req, nxt, a.sacc, a.in_think);
                                bool hit_eos = (!a.req->ignore_eos && (nxt == eos1 || nxt == eos2));
                                if (!keep || hit_eos || a.generated >= a.req->max_tokens || a.pos >= a.kv_cap - 2 || a.req->cancelled.load()) {
                                    if (eng_->dflash_stats_enabled() && a.df_steps > 0) {
                                        const char* tag = a.cb_tripped ? "DFlash2+SAM v16.0 CB-FALLBACK" : "DFlash2+SAM v16.0 TAIL";
                                        printf("[%s] slot=%d T=%.2f steps=%d (M<=5:%d M>=8:%d) avg_acc=%.2f ema=%.2f | draft=%.2fms ver=%.2fms rb=%.2fms | gen=%d\n",
                                               tag, a.sid, a.req->temperature, a.df_steps, a.df_m5_steps, a.df_m8_steps,
                                               (double)a.df_acc_sum / a.df_steps, a.ema_acc,
                                               a.df_ms_draft / a.df_steps, a.df_ms_verify / a.df_steps, a.df_ms_rb / a.df_steps,
                                               a.generated);
                                        fflush(stdout);
                                    }
                                    finish_req(a.req, a.generated);
                                    release_slot(a.sid, a.blk0, a.nblks);
                                } else {
                                    if (!a.force_queue.empty()) need_bridge = true;
                                    next_a.push_back(std::move(a));
                                }
                            }
                            active = std::move(next_a);
                            if (need_bridge) break; // Yield immediately to Step 4a Fast Batch-Bridge Injection!
                        }
                    }
                }
            }
        }
    }
};

static Qwen4HttpServer* g_active_srv = nullptr;
static void handle_shutdown_sig(int) {
    if (g_active_srv) g_active_srv->request_graceful_shutdown();
}

} // namespace mayun_q4

int run_qwen4_server(const std::string& model_dir, const std::string& model_id, const std::string& host, int port, int max_slots, int max_ctx) {
    using namespace mayun_q4;
    signal(SIGPIPE, SIG_IGN);

    mayun::MaYunTokenizer tok;
    if (!tok.load(model_dir + "/tokenizer.json")) return 1;

    Qwen4Engine eng;
    if (!eng.load_model(model_dir, max_slots, max_ctx)) return 1;

    Qwen4VisionEncoder vis;
    if (!vis.init(model_dir, 1, 512ULL * 1024 * 1024)) {
        fprintf(stderr, "[MaYun V1.0.0] Warning: Vision encoder init failed; running text-only.\n");
    }

    Qwen4HttpServer srv(&eng, &tok, &vis, model_id, max_slots, max_ctx);
    g_active_srv = &srv;
    signal(SIGTERM, handle_shutdown_sig);
    signal(SIGINT,  handle_shutdown_sig);
    srv.run(host, port);
    g_active_srv = nullptr;
    return 0;
}
