#include "mayun_safetensors.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <dirent.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace mayun {

namespace {
// Minimal self-contained JSON scanner tailored for safetensors headers
struct JsonScanner {
    const char* s;
    size_t len;
    size_t pos = 0;

    void skip_ws() {
        while (pos < len && (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\r' || s[pos] == '\t')) ++pos;
    }
    bool consume(char c) {
        skip_ws();
        if (pos < len && s[pos] == c) { ++pos; return true; }
        return false;
    }
    std::string parse_string() {
        skip_ws();
        if (pos >= len || s[pos] != '"') throw std::runtime_error("JSON expected '\"'");
        ++pos;
        std::string out;
        while (pos < len && s[pos] != '"') {
            if (s[pos] == '\\' && pos + 1 < len) { ++pos; }
            out.push_back(s[pos++]);
        }
        if (pos < len) ++pos;
        return out;
    }
    int64_t parse_int() {
        skip_ws();
        bool neg = false;
        if (pos < len && s[pos] == '-') { neg = true; ++pos; }
        int64_t v = 0;
        while (pos < len && s[pos] >= '0' && s[pos] <= '9') {
            v = v * 10 + (s[pos++] - '0');
        }
        return neg ? -v : v;
    }
    void skip_value() {
        skip_ws();
        if (pos >= len) return;
        char c = s[pos];
        if (c == '"') { parse_string(); return; }
        if (c == '{') {
            ++pos;
            while (pos < len) {
                skip_ws();
                if (s[pos] == '}') { ++pos; return; }
                parse_string();
                consume(':');
                skip_value();
                consume(',');
            }
            return;
        }
        if (c == '[') {
            ++pos;
            while (pos < len) {
                skip_ws();
                if (s[pos] == ']') { ++pos; return; }
                skip_value();
                consume(',');
            }
            return;
        }
        while (pos < len && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' && s[pos] != ' ' && s[pos] != '\n') ++pos;
    }
};
} // namespace

SafetensorsDir::~SafetensorsDir() {
    for (auto& mf : files_) {
        if (mf.ptr && mf.ptr != MAP_FAILED) munmap(mf.ptr, mf.size);
        if (mf.fd >= 0) close(mf.fd);
    }
}

bool SafetensorsDir::map_single_file(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[MaYun] Failed to open %s\n", path.c_str());
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 8) {
        close(fd);
        return false;
    }
    size_t fsize = (size_t)st.st_size;
    uint8_t* ptr = (uint8_t*)mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
        close(fd);
        return false;
    }
    madvise(ptr, fsize, MADV_SEQUENTIAL);
    files_.push_back({fd, ptr, fsize});

    uint64_t hdr_len = 0;
    memcpy(&hdr_len, ptr, 8);
    if (8 + hdr_len > fsize) return false;
    const uint8_t* base = ptr + 8 + hdr_len;

    JsonScanner js{(const char*)(ptr + 8), (size_t)hdr_len, 0};
    if (!js.consume('{')) return false;
    while (js.pos < js.len) {
        js.skip_ws();
        if (js.pos < js.len && js.s[js.pos] == '}') break;
        std::string key = js.parse_string();
        js.consume(':');
        if (key == "__metadata__") {
            js.skip_value();
            js.consume(',');
            continue;
        }
        TensorView tv;
        tv.name = key;
        int64_t off0 = 0, off1 = 0;
        if (!js.consume('{')) return false;
        while (js.pos < js.len) {
            js.skip_ws();
            if (js.s[js.pos] == '}') { js.pos++; break; }
            std::string fk = js.parse_string();
            js.consume(':');
            if (fk == "dtype") {
                tv.dtype = js.parse_string();
            } else if (fk == "shape") {
                js.consume('[');
                while (js.pos < js.len) {
                    js.skip_ws();
                    if (js.s[js.pos] == ']') { js.pos++; break; }
                    tv.shape.push_back(js.parse_int());
                    js.consume(',');
                }
            } else if (fk == "data_offsets") {
                js.consume('[');
                off0 = js.parse_int();
                js.consume(',');
                off1 = js.parse_int();
                js.consume(']');
            } else {
                js.skip_value();
            }
            js.consume(',');
        }
        tv.data = base + off0;
        tv.nbytes = (size_t)(off1 - off0);
        tensors_[key] = std::move(tv);
        js.consume(',');
    }
    return true;
}

bool SafetensorsDir::open(const std::string& dir_or_file) {
    struct stat st{};
    if (stat(dir_or_file.c_str(), &st) != 0) return false;
    if (S_ISREG(st.st_mode)) return map_single_file(dir_or_file);

    DIR* d = opendir(dir_or_file.c_str());
    if (!d) return false;
    std::vector<std::string> shard_paths;
    while (struct dirent* e = readdir(d)) {
        std::string fn = e->d_name;
        if (fn.size() > 12 && fn.substr(fn.size() - 12) == ".safetensors") {
            if (fn.find("abliteration_edit") != std::string::npos) continue;
            shard_paths.push_back(dir_or_file + "/" + fn);
        }
    }
    closedir(d);
    std::sort(shard_paths.begin(), shard_paths.end());
    for (const auto& p : shard_paths) {
        if (!map_single_file(p)) return false;
    }
    return !tensors_.empty();
}

bool SafetensorsDir::has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const TensorView& SafetensorsDir::get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("Safetensors missing key: " + name);
    }
    return it->second;
}

float SafetensorsDir::get_scalar_f32(const std::string& name, float default_val) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) return default_val;
    const auto& tv = it->second;
    if (tv.dtype == "F32" && tv.nbytes >= 4) {
        float v; memcpy(&v, tv.data, 4); return v;
    }
    if (tv.dtype == "BF16" && tv.nbytes >= 2) {
        uint16_t b; memcpy(&b, tv.data, 2);
        uint32_t u = ((uint32_t)b) << 16;
        float v; memcpy(&v, &u, 4); return v;
    }
    return default_val;
}

std::vector<std::string> SafetensorsDir::keys() const {
    std::vector<std::string> out;
    out.reserve(tensors_.size());
    for (const auto& kv : tensors_) out.push_back(kv.first);
    return out;
}

} // namespace mayun
