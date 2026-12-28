#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace mayun {

struct TensorView {
    std::string name;
    std::string dtype; // "U8", "F8_E4M3", "BF16", "F16", "F32"
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
};

class SafetensorsDir {
public:
    SafetensorsDir() = default;
    ~SafetensorsDir();
    SafetensorsDir(const SafetensorsDir&) = delete;
    SafetensorsDir& operator=(const SafetensorsDir&) = delete;

    bool open(const std::string& dir_or_file);
    bool has(const std::string& name) const;
    const TensorView& get(const std::string& name) const;
    float get_scalar_f32(const std::string& name, float default_val = 1.0f) const;
    std::vector<std::string> keys() const;

private:
    struct MappedFile {
        int fd = -1;
        uint8_t* ptr = nullptr;
        size_t size = 0;
    };
    std::vector<MappedFile> files_;
    std::unordered_map<std::string, TensorView> tensors_;
    bool map_single_file(const std::string& path);
};

} // namespace mayun
