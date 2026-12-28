#include "qwen4_vision.h"
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cfloat>
#include <algorithm>
#include <chrono>
#include <unistd.h>

namespace mayun_q4 {

namespace {

// =========================================================================
// Original MaYun V1.0.0 Qwen4-VL 27-Layer Native BF16 CUDA Kernels (0-Spill!)
// =========================================================================

__global__ void q4v_add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ bias, int M, int N
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * N;
    if (idx >= total) return;
    int c = (int)(idx % N);
    X[idx] = __float2bfloat16(__bfloat162float(X[idx]) + __bfloat162float(bias[c]));
}

__global__ void q4v_residual_add_bf16_kernel(
    __nv_bfloat16* __restrict__ R, const __nv_bfloat16* __restrict__ X, size_t n
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    R[i] = __float2bfloat16(__bfloat162float(R[i]) + __bfloat162float(X[i]));
}

__global__ void q4v_layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ Y,
    int M, int D, float eps
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    const __nv_bfloat16* xr = X + (size_t)m * D;
    __nv_bfloat16* yr = Y + (size_t)m * D;

    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) sum += __bfloat162float(xr[i]);
    __shared__ float sm[8];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if ((tid & 31) == 0) sm[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) ts += sm[w];
        sm[0] = ts / (float)D;
    }
    __syncthreads();
    float mean = sm[0];
    __syncthreads(); // WAR barrier before reusing sm[]

    float vsum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float d = __bfloat162float(xr[i]) - mean;
        vsum += d * d;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) vsum += __shfl_down_sync(0xffffffff, vsum, off);
    if ((tid & 31) == 0) sm[tid >> 5] = vsum;
    __syncthreads();
    if (tid == 0) {
        float tv = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tv += sm[w];
        sm[0] = rsqrtf(tv / (float)D + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int i = tid; i < D; i += blockDim.x) {
        float nv = (__bfloat162float(xr[i]) - mean) * inv;
        yr[i] = __float2bfloat16(nv * __bfloat162float(W[i]) + __bfloat162float(B[i]));
    }
}

// Qwen4-VL Transformer MLP uses gelu_pytorch_tanh!
__global__ void q4v_gelu_tanh_bf16_kernel(__nv_bfloat16* __restrict__ X, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __bfloat162float(X[i]);
    float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    X[i] = __float2bfloat16(0.5f * v * (1.0f + tanhf(inner)));
}

// Qwen4-VL Merger MLP uses exact nn.GELU()!
__global__ void q4v_gelu_exact_bf16_kernel(__nv_bfloat16* __restrict__ X, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __bfloat162float(X[i]);
    X[i] = __float2bfloat16(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
}

// Bilinearly interpolate 48x48 learned pos_embed[2304, 1152] at each patch's (y, x) and add to X[N, 1152]!
__global__ void q4v_add_pos_embed_bilinear_kernel(
    __nv_bfloat16* __restrict__ X,              // [N, D]
    const __nv_bfloat16* __restrict__ pos_emb,  // [48*48, D]
    const int32_t* __restrict__ pos_yx,         // [N, 2] = (y, x)
    int N, int D, int grid_h, int grid_w, int side
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int y = pos_yx[n * 2 + 0];
    int x = pos_yx[n * 2 + 1];

    float hy = (grid_h > 1) ? ((float)y * (float)(side - 1) / (float)(grid_h - 1)) : 0.0f;
    float wx = (grid_w > 1) ? ((float)x * (float)(side - 1) / (float)(grid_w - 1)) : 0.0f;
    int y0 = (int)floorf(hy);
    int x0 = (int)floorf(wx);
    int y1 = min(y0 + 1, side - 1);
    int x1 = min(x0 + 1, side - 1);
    float dy = hy - (float)y0;
    float dx = wx - (float)x0;

    float w00 = (1.0f - dy) * (1.0f - dx);
    float w01 = (1.0f - dy) * dx;
    float w10 = dy * (1.0f - dx);
    float w11 = dy * dx;

    const __nv_bfloat16* p00 = pos_emb + (size_t)(y0 * side + x0) * D;
    const __nv_bfloat16* p01 = pos_emb + (size_t)(y0 * side + x1) * D;
    const __nv_bfloat16* p10 = pos_emb + (size_t)(y1 * side + x0) * D;
    const __nv_bfloat16* p11 = pos_emb + (size_t)(y1 * side + x1) * D;
    __nv_bfloat16* dst = X + (size_t)n * D;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float interp = w00 * __bfloat162float(p00[d]) + w01 * __bfloat162float(p01[d])
                     + w10 * __bfloat162float(p10[d]) + w11 * __bfloat162float(p11[d]);
        dst[d] = __float2bfloat16(__bfloat162float(dst[d]) + interp);
    }
}

// Split QKV [N, 3, 16, 72] into Q, K, V [N, 16, 72] AND apply 2D Vision RoPE (row=y, col=x, theta=10000) to Q & K!
// Grid = (N, 16), Block = 64 (threads 0..35 handle pairs (d, d+36)!)
__global__ void q4v_split_qkv_rope_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,   // [N, 3 * 1152]
    const int32_t* __restrict__ pos_yx,      // [N, 2] = (y, x)
    __nv_bfloat16* __restrict__ Q,           // [N, 16, 72]
    __nv_bfloat16* __restrict__ K,           // [N, 16, 72]
    __nv_bfloat16* __restrict__ V,           // [N, 16, 72]
    int N, int nheads, int D
) {
    int n = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x; // 0..35 (D/2 = 36)
    int halfD = D >> 1;    // 36
    if (n >= N || h >= nheads || tid >= halfD) return;

    int qtrD = halfD >> 1; // 18
    int axis = (tid < qtrD) ? 0 : 1; // 0=row(y), 1=col(x)
    int fidx = (tid < qtrD) ? tid : (tid - qtrD);
    float pos = (float)pos_yx[n * 2 + axis];
    float freq = powf(10000.0f, -2.0f * (float)fidx / (float)halfD);
    float s, c;
    __sincosf(pos * freq, &s, &c);

    int H = nheads * D; // 1152
    const __nv_bfloat16* q_in = qkv + (size_t)n * (3 * H) + 0 * H + h * D;
    const __nv_bfloat16* k_in = qkv + (size_t)n * (3 * H) + 1 * H + h * D;
    const __nv_bfloat16* v_in = qkv + (size_t)n * (3 * H) + 2 * H + h * D;

    size_t out_off = ((size_t)n * nheads + h) * D;
    float q0 = __bfloat162float(q_in[tid]);
    float q1 = __bfloat162float(q_in[tid + halfD]);
    Q[out_off + tid]         = __float2bfloat16(q0 * c - q1 * s);
    Q[out_off + tid + halfD] = __float2bfloat16(q1 * c + q0 * s);

    float k0 = __bfloat162float(k_in[tid]);
    float k1 = __bfloat162float(k_in[tid + halfD]);
    K[out_off + tid]         = __float2bfloat16(k0 * c - k1 * s);
    K[out_off + tid + halfD] = __float2bfloat16(k1 * c + k0 * s);

    V[out_off + tid]         = v_in[tid];
    V[out_off + tid + halfD] = v_in[tid + halfD];
}

// Full Bidirectional Flash-Style Vision Attention for D=72 (16 heads, 0-spill, online softmax!)
// Grid = (N, 16), Block = 128 (4 warps; lanes 0..71 active!)
__global__ void q4v_full_attn_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q, // [N, 16, 72]
    const __nv_bfloat16* __restrict__ K, // [N, 16, 72]
    const __nv_bfloat16* __restrict__ V, // [N, 16, 72]
    __nv_bfloat16* __restrict__ O,       // [N, 16, 72]
    int N, int nheads, int D
) {
    int n = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    if (n >= N || h >= nheads) return;

    bool active = (tid < D);
    float scale = rsqrtf((float)D);
    float qv = active ? (__bfloat162float(Q[((size_t)n * nheads + h) * D + tid]) * scale) : 0.0f;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o_acc = 0.0f;
    __shared__ float ws[4];

    for (int j = 0; j < N; ++j) {
        size_t kv_base = ((size_t)j * nheads + h) * D;
        float kv = active ? __bfloat162float(K[kv_base + tid]) : 0.0f;
        float prod = qv * kv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xffffffff, prod, off);
        if ((tid & 31) == 0) ws[tid >> 5] = prod;
        __syncthreads();
        float score = ws[0] + ws[1] + ws[2]; // D=72 spans warps 0, 1, 2
        __syncthreads();

        float nm = fmaxf(m_max, score);
        float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - nm);
        float p = expf(score - nm);
        float vv = active ? __bfloat162float(V[kv_base + tid]) : 0.0f;
        o_acc = o_acc * alpha + p * vv;
        l_sum = l_sum * alpha + p;
        m_max = nm;
    }

    if (active) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        O[((size_t)n * nheads + h) * D + tid] = __float2bfloat16(o_acc * inv_l);
    }
}

// =========================================================================
// Native Image Decoders (BMP / PPM + Python PIL fallback for PNG/JPEG/WEBP)
// =========================================================================
bool decode_bmp(const std::vector<uint8_t>& buf, Q4ImageData& out) {
    if (buf.size() < 54 || buf[0] != 'B' || buf[1] != 'M') return false;
    uint32_t data_off = *(const uint32_t*)&buf[10];
    int32_t w = *(const int32_t*)&buf[18];
    int32_t h = *(const int32_t*)&buf[22];
    uint16_t bpp = *(const uint16_t*)&buf[28];
    if (w <= 0 || h == 0 || (bpp != 24 && bpp != 32)) return false;
    bool top_down = (h < 0);
    int ah = std::abs(h);
    int ch = bpp / 8;
    int row_stride = ((w * ch + 3) / 4) * 4;
    if (data_off + (size_t)row_stride * ah > buf.size()) return false;
    out.width = w; out.height = ah;
    out.rgb.resize((size_t)w * ah * 3);
    for (int y = 0; y < ah; ++y) {
        int sy = top_down ? y : (ah - 1 - y);
        const uint8_t* src = &buf[data_off + (size_t)sy * row_stride];
        uint8_t* dst = &out.rgb[(size_t)y * w * 3];
        for (int x = 0; x < w; ++x) {
            dst[x * 3 + 0] = src[x * ch + 2];
            dst[x * 3 + 1] = src[x * ch + 1];
            dst[x * 3 + 2] = src[x * ch + 0];
        }
    }
    return true;
}

bool decode_ppm(const std::vector<uint8_t>& buf, Q4ImageData& out) {
    if (buf.size() < 12 || buf[0] != 'P' || buf[1] != '6') return false;
    size_t i = 2;
    auto skip_ws = [&]() {
        while (i < buf.size()) {
            if (buf[i] == '#') { while (i < buf.size() && buf[i] != '\n') ++i; }
            else if (buf[i] <= ' ') ++i;
            else break;
        }
    };
    auto read_int = [&]() -> int {
        skip_ws();
        int v = 0;
        while (i < buf.size() && buf[i] >= '0' && buf[i] <= '9') { v = v * 10 + (buf[i++] - '0'); }
        return v;
    };
    int w = read_int(), h = read_int(), mv = read_int();
    if (w <= 0 || h <= 0 || mv != 255 || i >= buf.size()) return false;
    ++i;
    if (i + (size_t)w * h * 3 > buf.size()) return false;
    out.width = w; out.height = h;
    out.rgb.assign(buf.begin() + i, buf.begin() + i + (size_t)w * h * 3);
    return true;
}

bool decode_via_pil(const std::vector<uint8_t>& buf, Q4ImageData& out) {
    char tmp_in[] = "/tmp/mayun_q4img_XXXXXX";
    int fd = mkstemp(tmp_in);
    if (fd < 0) return false;
    FILE* fp = fdopen(fd, "wb");
    if (!fp) { close(fd); remove(tmp_in); return false; }
    fwrite(buf.data(), 1, buf.size(), fp);
    fclose(fp);

    std::string tmp_ppm = std::string(tmp_in) + ".ppm";
    std::string cmd = "python3 -c 'from PIL import Image; Image.open(\""
                      + std::string(tmp_in) + "\").convert(\"RGB\").save(\"" + tmp_ppm + "\")' 2>/dev/null";
    int rc = system(cmd.c_str());
    if (rc != 0) {
        std::string cmd2 = "/opt/sglang/.venv/bin/python3 -c 'from PIL import Image; Image.open(\""
                           + std::string(tmp_in) + "\").convert(\"RGB\").save(\"" + tmp_ppm + "\")' 2>/dev/null";
        rc = system(cmd2.c_str());
    }
    remove(tmp_in);
    if (rc != 0) { remove(tmp_ppm.c_str()); return false; }

    FILE* fp2 = fopen(tmp_ppm.c_str(), "rb");
    if (!fp2) { remove(tmp_ppm.c_str()); return false; }
    fseek(fp2, 0, SEEK_END);
    size_t sz = (size_t)ftell(fp2);
    fseek(fp2, 0, SEEK_SET);
    std::vector<uint8_t> ppm(sz);
    size_t nr = fread(ppm.data(), 1, sz, fp2);
    fclose(fp2);
    remove(tmp_ppm.c_str());
    if (nr != sz) return false;
    return decode_ppm(ppm, out);
}

// Official Qwen2-VL / Qwen4-VL smart_resize aligned to factor = patch_size * merge_size = 32
void smart_resize_q4(int h, int w, int& out_h, int& out_w, int factor = 32, int min_pixels = 65536, int max_pixels = 1638400) {
    double dh = std::max(h, 1), dw = std::max(w, 1);
    int h_bar = std::max(factor, (int)std::round(dh / factor) * factor);
    int w_bar = std::max(factor, (int)std::round(dw / factor) * factor);
    if ((double)h_bar * w_bar > max_pixels) {
        double beta = std::sqrt((dh * dw) / (double)max_pixels);
        h_bar = std::max(factor, (int)std::floor(dh / beta / factor) * factor);
        w_bar = std::max(factor, (int)std::floor(dw / beta / factor) * factor);
    } else if ((double)h_bar * w_bar < min_pixels) {
        double beta = std::sqrt((double)min_pixels / (dh * dw));
        h_bar = std::max(factor, (int)std::ceil(dh * beta / factor) * factor);
        w_bar = std::max(factor, (int)std::ceil(dw * beta / factor) * factor);
    }
    out_h = h_bar;
    out_w = w_bar;
}

// Bilinear resize + official Qwen4-VL normalization: (x / 255.0 - 0.5) / 0.5 = x * (2/255) - 1
void resize_rgb_norm(const Q4ImageData& src, int th, int tw, std::vector<float>& dst) {
    dst.resize((size_t)th * tw * 3);
    float sy_step = (float)src.height / (float)th;
    float sx_step = (float)src.width / (float)tw;
    for (int y = 0; y < th; ++y) {
        float sy = (y + 0.5f) * sy_step - 0.5f;
        int y0 = std::clamp((int)floorf(sy), 0, src.height - 1);
        int y1 = std::clamp(y0 + 1, 0, src.height - 1);
        float wy = std::clamp(sy - (float)y0, 0.0f, 1.0f);
        for (int x = 0; x < tw; ++x) {
            float sx = (x + 0.5f) * sx_step - 0.5f;
            int x0 = std::clamp((int)floorf(sx), 0, src.width - 1);
            int x1 = std::clamp(x0 + 1, 0, src.width - 1);
            float wx = std::clamp(sx - (float)x0, 0.0f, 1.0f);
            for (int c = 0; c < 3; ++c) {
                float p00 = src.rgb[((size_t)y0 * src.width + x0) * 3 + c];
                float p01 = src.rgb[((size_t)y0 * src.width + x1) * 3 + c];
                float p10 = src.rgb[((size_t)y1 * src.width + x0) * 3 + c];
                float p11 = src.rgb[((size_t)y1 * src.width + x1) * 3 + c];
                float v = (p00 * (1.0f - wx) + p01 * wx) * (1.0f - wy)
                        + (p10 * (1.0f - wx) + p11 * wx) * wy;
                dst[((size_t)y * tw + x) * 3 + c] = (v / 255.0f) * 2.0f - 1.0f;
            }
        }
    }
}

void cublas_bf16_gemm(
    cublasHandle_t h,
    const __nv_bfloat16* A, // [M, K] row-major
    const __nv_bfloat16* B, // [N, K] row-major
    __nv_bfloat16* C,       // [M, N] row-major
    int M, int N, int K
) {
    // Row-major C = A @ B^T  <==>  Col-major C^T[N,M] = B^T^T[N,K] @ A^T[K,M] = B[K,N]^T @ A[K,M]
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[MaYun Qwen4 Vision] cublasGemmEx failed (%d) M=%d N=%d K=%d\n", (int)st, M, N, K);
    }
}

} // anonymous namespace

Qwen4VisionEncoder::Qwen4VisionEncoder() = default;

Qwen4VisionEncoder::~Qwen4VisionEncoder() {
    if (ready_) {
        cudaSetDevice(gpu_);
        if (cublas_) cublasDestroy(cublas_);
        if (stream_) cudaStreamDestroy(stream_);
        if (xfer_stream_) cudaStreamDestroy(xfer_stream_);
        for (int i = 0; i < 2; ++i) {
            if (ev_xfer_[i]) cudaEventDestroy(ev_xfer_[i]);
            if (ev_comp_[i]) cudaEventDestroy(ev_comp_[i]);
        }
    }
    if (h_vis_pin_) { cudaFreeHost(h_vis_pin_); h_vis_pin_ = nullptr; }
}

bool Qwen4VisionEncoder::init(const std::string& model_dir, int device_id, size_t lru_budget_bytes) {
    gpu_ = device_id;
    lru_budget_ = lru_budget_bytes;
    if (!st_.open(model_dir)) return false;
    if (!st_.has("model.visual.patch_embed.proj.weight") || !st_.has("model.visual.merger.linear_fc2.weight")) {
        fprintf(stderr, "[MaYun Qwen4 Vision] Vision tensors not found in %s\n", model_dir.c_str());
        return false;
    }
    Q4_CUDA_CHECK(cudaSetDevice(gpu_));
    Q4_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    Q4_CUDA_CHECK(cudaStreamCreateWithFlags(&xfer_stream_, cudaStreamNonBlocking));
    for (int i = 0; i < 2; ++i) {
        Q4_CUDA_CHECK(cudaEventCreateWithFlags(&ev_xfer_[i], cudaEventDisableTiming));
        Q4_CUDA_CHECK(cudaEventCreateWithFlags(&ev_comp_[i], cudaEventDisableTiming));
    }
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) return false;
    cublasSetStream(cublas_, stream_);

    // Pre-stage all 27L BF16 Vision weights (~890 MiB) into ONE pinned Host RAM slab (0 B idle VRAM, 40x faster cold ViT!)
    std::vector<std::string> vnames = {
        "model.visual.patch_embed.proj.weight", "model.visual.patch_embed.proj.bias",
        "model.visual.pos_embed.weight",
        "model.visual.merger.norm.weight", "model.visual.merger.norm.bias",
        "model.visual.merger.linear_fc1.weight", "model.visual.merger.linear_fc1.bias",
        "model.visual.merger.linear_fc2.weight", "model.visual.merger.linear_fc2.bias"
    };
    for (int l = 0; l < DEPTH; ++l) {
        std::string p = "model.visual.blocks." + std::to_string(l);
        for (const char* s : {
            ".norm1.weight", ".norm1.bias", ".attn.qkv.weight", ".attn.qkv.bias",
            ".attn.proj.weight", ".attn.proj.bias", ".norm2.weight", ".norm2.bias",
            ".mlp.linear_fc1.weight", ".mlp.linear_fc1.bias", ".mlp.linear_fc2.weight", ".mlp.linear_fc2.bias"
        }) {
            vnames.push_back(p + s);
        }
    }
    size_t total_pin = 0;
    for (const auto& nm : vnames) {
        if (!st_.has(nm)) continue;
        size_t nb = st_.get(nm).nbytes;
        total_pin = (total_pin + 63ULL) & ~63ULL;
        vis_pin_map_[nm] = {total_pin, nb};
        total_pin += nb;
    }
    if (total_pin > 0 && cudaHostAlloc(&h_vis_pin_, total_pin, cudaHostAllocPortable) == cudaSuccess) {
        h_vis_pin_bytes_ = total_pin;
        for (const auto& kv : vis_pin_map_) {
            const auto& tv = st_.get(kv.first);
            memcpy(h_vis_pin_ + kv.second.offset, tv.data, kv.second.nbytes);
        }
    } else {
        h_vis_pin_ = nullptr;
        vis_pin_map_.clear();
    }

    ready_ = true;
    printf("[MaYun Qwen4 Vision] 27-Layer Qwen4-VL (Native BF16, GPU %d) initialized (%.1f MiB Pinned Host Slab, 0 B idle VRAM, %.0f MiB LRU Cache)!\n",
           gpu_, h_vis_pin_bytes_ / 1048576.0, lru_budget_ / 1048576.0);
    fflush(stdout);
    return true;
}

std::pair<uint64_t, uint64_t> Qwen4VisionEncoder::hash_bytes_128(const uint8_t* data, size_t len) {
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < len; ++i) {
        h1 ^= data[i]; h1 *= 1099511628211ULL;
        h2 ^= (uint64_t)data[i] + 0x517cc1b727220a95ULL + (h2 << 6) + (h2 >> 2);
    }
    return {h1, h2};
}

bool Qwen4VisionEncoder::decode_base64(const std::string& b64, std::vector<uint8_t>& out) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    size_t start = 0;
    auto comma = b64.find(',');
    if (comma != std::string::npos && b64.substr(0, 5) == "data:") start = comma + 1;
    out.clear();
    out.reserve((b64.size() - start) * 3 / 4);
    int val = 0, valb = -8;
    for (size_t i = start; i < b64.size(); ++i) {
        int8_t c = T[(uint8_t)b64[i]];
        if (c == -1) continue;
        val = (val << 6) + c;
        valb += 6;
        if (valb >= 0) {
            out.push_back((uint8_t)((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return !out.empty();
}

bool Qwen4VisionEncoder::decode_image_bytes(const std::vector<uint8_t>& raw, Q4ImageData& out) {
    if (decode_bmp(raw, out)) return true;
    if (decode_ppm(raw, out)) return true;
    return decode_via_pil(raw, out);
}

bool Qwen4VisionEncoder::encode_image(
    const std::vector<uint8_t>& raw_bytes,
    Q4VisionCacheEntry& out_entry,
    bool* out_cache_hit,
    uint64_t* out_hash64
) {
    if (!ready_ || raw_bytes.empty()) return false;
    auto h128 = hash_bytes_128(raw_bytes.data(), raw_bytes.size());
    if (out_hash64) *out_hash64 = h128.first ^ (h128.second * 0x9e3779b97f4a7c15ULL);

    char kbuf[48];
    snprintf(kbuf, sizeof(kbuf), "%016llx:%016llx", (unsigned long long)h128.first, (unsigned long long)h128.second);
    std::string key(kbuf);

    {
        std::lock_guard<std::mutex> lk(cache_mtx_);
        auto it = lru_map_.find(key);
        if (it != lru_map_.end()) {
            lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
            out_entry = it->second->second;
            if (out_cache_hit) *out_cache_hit = true;
            return true;
        }
    }

    Q4ImageData img;
    if (!decode_image_bytes(raw_bytes, img)) {
        fprintf(stderr, "[MaYun Qwen4 Vision] Failed to decode image (%zu bytes)\n", raw_bytes.size());
        return false;
    }

    Q4VisionCacheEntry entry;
    {
        std::lock_guard<std::mutex> glk(gpu_mtx_);
        if (!run_vit_forward(img, entry)) return false;
    }

    out_entry = entry;
    if (out_cache_hit) *out_cache_hit = false;

    size_t ebytes = entry.bytes();
    if (ebytes <= lru_budget_) {
        std::lock_guard<std::mutex> lk(cache_mtx_);
        while (lru_used_ + ebytes > lru_budget_ && !lru_list_.empty()) {
            lru_used_ -= lru_list_.back().second.bytes();
            lru_map_.erase(lru_list_.back().first);
            lru_list_.pop_back();
        }
        lru_list_.emplace_front(key, std::move(entry));
        lru_map_[key] = lru_list_.begin();
        lru_used_ += ebytes;
    }
    return true;
}

bool Qwen4VisionEncoder::run_vit_forward(const Q4ImageData& img, Q4VisionCacheEntry& out) {
    auto t0 = std::chrono::steady_clock::now();

    int rh = 0, rw = 0;
    smart_resize_q4(img.height, img.width, rh, rw, PATCH_SIZE * MERGE_SIZE, 65536, 1638400);
    int gh = rh / PATCH_SIZE;
    int gw = rw / PATCH_SIZE;
    int mh = gh / MERGE_SIZE;
    int mw = gw / MERGE_SIZE;
    int N  = gh * gw;
    int N_vis = mh * mw;
    constexpr int PATCH_DIM = 3 * TEMPORAL_PATCH * PATCH_SIZE * PATCH_SIZE; // 1536

    // 1. Resize + normalize to [-1, 1] on CPU, pack in 2x2 merge-block order!
    std::vector<float> rgb_f;
    resize_rgb_norm(img, rh, rw, rgb_f);

    std::vector<__nv_bfloat16> h_patches((size_t)N * PATCH_DIM);
    std::vector<int32_t> h_pos_yx((size_t)N * 2);
    int p_idx = 0;
    for (int bh = 0; bh < mh; ++bh) {
        for (int bw = 0; bw < mw; ++bw) {
            for (int sh = 0; sh < MERGE_SIZE; ++sh) {
                for (int sw = 0; sw < MERGE_SIZE; ++sw) {
                    int gy = bh * MERGE_SIZE + sh;
                    int gx = bw * MERGE_SIZE + sw;
                    h_pos_yx[p_idx * 2 + 0] = gy;
                    h_pos_yx[p_idx * 2 + 1] = gx;
                    __nv_bfloat16* dst = h_patches.data() + (size_t)p_idx * PATCH_DIM;
                    // Official Conv3d weight layout: [out=1152, C=3, T=2, kH=16, kW=16]
                    for (int c = 0; c < 3; ++c) {
                        for (int py = 0; py < PATCH_SIZE; ++py) {
                            int iy = gy * PATCH_SIZE + py;
                            for (int px = 0; px < PATCH_SIZE; ++px) {
                                int ix = gx * PATCH_SIZE + px;
                                __nv_bfloat16 v = __float2bfloat16(rgb_f[((size_t)iy * rw + ix) * 3 + c]);
                                // t=0 and t=1 are identical frames for a still image
                                dst[((c * 2 + 0) * PATCH_SIZE + py) * PATCH_SIZE + px] = v;
                                dst[((c * 2 + 1) * PATCH_SIZE + py) * PATCH_SIZE + px] = v;
                            }
                        }
                    }
                    ++p_idx;
                }
            }
        }
    }

    Q4_CUDA_CHECK(cudaSetDevice(gpu_));

    // Transient GPU allocations (freed at end of function -> 0 B idle VRAM!)
    __nv_bfloat16* d_patch_in = nullptr;
    __nv_bfloat16* d_x        = nullptr; // [N, 1152]
    __nv_bfloat16* d_norm     = nullptr; // [N, 1152]
    __nv_bfloat16* d_qkv      = nullptr; // [N, 3456]
    __nv_bfloat16* d_Q        = nullptr; // [N, 1152]
    __nv_bfloat16* d_K        = nullptr; // [N, 1152]
    __nv_bfloat16* d_V        = nullptr; // [N, 1152]
    __nv_bfloat16* d_attn_o   = nullptr; // [N, 1152]
    __nv_bfloat16* d_mlp      = nullptr; // [N, 4304]
    __nv_bfloat16* d_m_fc1    = nullptr; // [N_vis, 4608]
    __nv_bfloat16* d_m_out    = nullptr; // [N_vis, 2048]
    int32_t*       d_pos_yx   = nullptr; // [N, 2]

    // Single reusable weight staging buffer (max tensor = merger.fc1 [4608, 4608] = 42.5 MiB!)
    __nv_bfloat16* d_w_buf    = nullptr;
    __nv_bfloat16* d_b_buf    = nullptr;
    __nv_bfloat16* d_ln_w     = nullptr;
    __nv_bfloat16* d_ln_b     = nullptr;

    constexpr size_t MAX_W_ELEMS = (size_t)MERGE_HIDDEN * MERGE_HIDDEN; // 4608 * 4608
    Q4_CUDA_CHECK(cudaMalloc(&d_patch_in, (size_t)N * PATCH_DIM * sizeof(__nv_bfloat16)));
    Q4_CUDA_CHECK(cudaMalloc(&d_x,        (size_t)N * HIDDEN * sizeof(__nv_bfloat16)));
    Q4_CUDA_CHECK(cudaMalloc(&d_norm,     (size_t)N * HIDDEN * sizeof(__nv_bfloat16)));
    Q4_CUDA_CHECK(cudaMalloc(&d_qkv,      (size_t)N * (3 * HIDDEN) * sizeof(__nv_bfloat16)));
    Q4_CUDA_CHECK(cudaMalloc(&d_Q,        (size_t)N * HIDDEN * sizeof(__nv_bfloat16)));
    Q4_CUDA_CHECK(cudaMalloc(&d_K,        (size_t)N * HIDDEN * sizeof(__nv_bfloat16)));
    Q4_CUDA_CHECK(cudaMalloc(&d_V,        (size_t)N * HIDDEN * sizeof(__nv_bfloat16)));
    Q4_CUDA_CHECK(cudaMalloc(&d_attn_o,   (size_t)N * HIDDEN * sizeof(__nv_bfloat16)));
    Q4_CUDA_CHECK(cudaMalloc(&d_mlp,      (size_t)N * INTERMEDIATE * sizeof(__nv_bfloat16)));
    Q4_CUDA_CHECK(cudaMalloc(&d_m_fc1,    (size_t)N_vis * MERGE_HIDDEN * sizeof(__nv_bfloat16)));
    Q4_CUDA_CHECK(cudaMalloc(&d_m_out,    (size_t)N_vis * OUT_HIDDEN * sizeof(__nv_bfloat16)));
    Q4_CUDA_CHECK(cudaMalloc(&d_pos_yx,   (size_t)N * 2 * sizeof(int32_t)));
    Q4_CUDA_CHECK(cudaMalloc(&d_w_buf,    MAX_W_ELEMS * sizeof(__nv_bfloat16)));
    Q4_CUDA_CHECK(cudaMalloc(&d_b_buf,    MERGE_HIDDEN * sizeof(__nv_bfloat16)));
    Q4_CUDA_CHECK(cudaMalloc(&d_ln_w,     HIDDEN * sizeof(__nv_bfloat16)));
    Q4_CUDA_CHECK(cudaMalloc(&d_ln_b,     HIDDEN * sizeof(__nv_bfloat16)));

    auto upload_t = [&](const std::string& name, __nv_bfloat16* dst) {
        auto it = vis_pin_map_.find(name);
        if (h_vis_pin_ && it != vis_pin_map_.end()) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(dst, h_vis_pin_ + it->second.offset, it->second.nbytes, cudaMemcpyHostToDevice, stream_));
        } else {
            const auto& tv = st_.get(name);
            Q4_CUDA_CHECK(cudaMemcpyAsync(dst, tv.data, tv.nbytes, cudaMemcpyHostToDevice, stream_));
        }
    };

    // Upload patches + grid coordinates
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_patch_in, h_patches.data(), h_patches.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream_));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_pos_yx,   h_pos_yx.data(),  h_pos_yx.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    // 2. Patch Embedding: [N, 1536] @ [1152, 1536]^T + bias
    upload_t("model.visual.patch_embed.proj.weight", d_w_buf);
    upload_t("model.visual.patch_embed.proj.bias",   d_b_buf);
    cublas_bf16_gemm(cublas_, d_patch_in, d_w_buf, d_x, N, HIDDEN, PATCH_DIM);
    q4v_add_bias_bf16_kernel<<<((size_t)N * HIDDEN + 255) / 256, 256, 0, stream_>>>(d_x, d_b_buf, N, HIDDEN);

    // 3. Learned 48x48 pos_embed bilinear interpolation + add
    upload_t("model.visual.pos_embed.weight", d_w_buf);
    q4v_add_pos_embed_bilinear_kernel<<<N, 256, 0, stream_>>>(d_x, d_w_buf, d_pos_yx, N, HIDDEN, gh, gw, POS_GRID_SIDE);

    // 4. 27 BF16 Vision Transformer Blocks (streaming 1 block at a time -> minimal VRAM!)
    for (int l = 0; l < DEPTH; ++l) {
        std::string pfx = "model.visual.blocks." + std::to_string(l);

        // 4a. LayerNorm1 -> QKV -> Split + 2D Vision RoPE -> Full Bidirectional Attn -> Proj + Residual
        upload_t(pfx + ".norm1.weight", d_ln_w);
        upload_t(pfx + ".norm1.bias",   d_ln_b);
        q4v_layernorm_bf16_kernel<<<N, 256, 0, stream_>>>(d_x, d_ln_w, d_ln_b, d_norm, N, HIDDEN, 1e-6f);

        upload_t(pfx + ".attn.qkv.weight", d_w_buf);
        upload_t(pfx + ".attn.qkv.bias",   d_b_buf);
        cublas_bf16_gemm(cublas_, d_norm, d_w_buf, d_qkv, N, 3 * HIDDEN, HIDDEN);
        q4v_add_bias_bf16_kernel<<<((size_t)N * 3 * HIDDEN + 255) / 256, 256, 0, stream_>>>(d_qkv, d_b_buf, N, 3 * HIDDEN);

        q4v_split_qkv_rope_bf16_kernel<<<dim3(N, NUM_HEADS), 64, 0, stream_>>>(d_qkv, d_pos_yx, d_Q, d_K, d_V, N, NUM_HEADS, HEAD_DIM);
        q4v_full_attn_bf16_kernel<<<dim3(N, NUM_HEADS), 128, 0, stream_>>>(d_Q, d_K, d_V, d_attn_o, N, NUM_HEADS, HEAD_DIM);

        upload_t(pfx + ".attn.proj.weight", d_w_buf);
        upload_t(pfx + ".attn.proj.bias",   d_b_buf);
        cublas_bf16_gemm(cublas_, d_attn_o, d_w_buf, d_norm, N, HIDDEN, HIDDEN);
        q4v_add_bias_bf16_kernel<<<((size_t)N * HIDDEN + 255) / 256, 256, 0, stream_>>>(d_norm, d_b_buf, N, HIDDEN);
        q4v_residual_add_bf16_kernel<<<((size_t)N * HIDDEN + 255) / 256, 256, 0, stream_>>>(d_x, d_norm, (size_t)N * HIDDEN);

        // 4b. LayerNorm2 -> MLP FC1 (4304) -> GELU-tanh -> MLP FC2 (1152) + Residual
        upload_t(pfx + ".norm2.weight", d_ln_w);
        upload_t(pfx + ".norm2.bias",   d_ln_b);
        q4v_layernorm_bf16_kernel<<<N, 256, 0, stream_>>>(d_x, d_ln_w, d_ln_b, d_norm, N, HIDDEN, 1e-6f);

        upload_t(pfx + ".mlp.linear_fc1.weight", d_w_buf);
        upload_t(pfx + ".mlp.linear_fc1.bias",   d_b_buf);
        cublas_bf16_gemm(cublas_, d_norm, d_w_buf, d_mlp, N, INTERMEDIATE, HIDDEN);
        q4v_add_bias_bf16_kernel<<<((size_t)N * INTERMEDIATE + 255) / 256, 256, 0, stream_>>>(d_mlp, d_b_buf, N, INTERMEDIATE);
        q4v_gelu_tanh_bf16_kernel<<<((size_t)N * INTERMEDIATE + 255) / 256, 256, 0, stream_>>>(d_mlp, (size_t)N * INTERMEDIATE);

        upload_t(pfx + ".mlp.linear_fc2.weight", d_w_buf);
        upload_t(pfx + ".mlp.linear_fc2.bias",   d_b_buf);
        cublas_bf16_gemm(cublas_, d_mlp, d_w_buf, d_norm, N, HIDDEN, INTERMEDIATE);
        q4v_add_bias_bf16_kernel<<<((size_t)N * HIDDEN + 255) / 256, 256, 0, stream_>>>(d_norm, d_b_buf, N, HIDDEN);
        q4v_residual_add_bf16_kernel<<<((size_t)N * HIDDEN + 255) / 256, 256, 0, stream_>>>(d_x, d_norm, (size_t)N * HIDDEN);
    }

    // 5. Spatial Merger: LayerNorm(1152) -> view[N/4, 4608] -> FC1(4608) -> GELU -> FC2(2048)
    upload_t("model.visual.merger.norm.weight", d_ln_w);
    upload_t("model.visual.merger.norm.bias",   d_ln_b);
    q4v_layernorm_bf16_kernel<<<N, 256, 0, stream_>>>(d_x, d_ln_w, d_ln_b, d_norm, N, HIDDEN, 1e-6f);

    upload_t("model.visual.merger.linear_fc1.weight", d_w_buf);
    upload_t("model.visual.merger.linear_fc1.bias",   d_b_buf);
    cublas_bf16_gemm(cublas_, d_norm, d_w_buf, d_m_fc1, N_vis, MERGE_HIDDEN, MERGE_HIDDEN);
    q4v_add_bias_bf16_kernel<<<((size_t)N_vis * MERGE_HIDDEN + 255) / 256, 256, 0, stream_>>>(d_m_fc1, d_b_buf, N_vis, MERGE_HIDDEN);
    q4v_gelu_exact_bf16_kernel<<<((size_t)N_vis * MERGE_HIDDEN + 255) / 256, 256, 0, stream_>>>(d_m_fc1, (size_t)N_vis * MERGE_HIDDEN);

    upload_t("model.visual.merger.linear_fc2.weight", d_w_buf);
    upload_t("model.visual.merger.linear_fc2.bias",   d_b_buf);
    cublas_bf16_gemm(cublas_, d_m_fc1, d_w_buf, d_m_out, N_vis, OUT_HIDDEN, MERGE_HIDDEN);
    q4v_add_bias_bf16_kernel<<<((size_t)N_vis * OUT_HIDDEN + 255) / 256, 256, 0, stream_>>>(d_m_out, d_b_buf, N_vis, OUT_HIDDEN);

    // Copy final visual embeddings [N_vis, 2048] BF16 to Host RAM
    out.num_visual_tokens = N_vis;
    out.grid_t = 1;
    out.merged_h = mh;
    out.merged_w = mw;
    out.embeds.resize((size_t)N_vis * OUT_HIDDEN);
    Q4_CUDA_CHECK(cudaMemcpyAsync(out.embeds.data(), d_m_out, out.embeds.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream_));
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream_));

    // Free ALL transient GPU scratch (0 B idle VRAM!)
    cudaFree(d_patch_in);
    cudaFree(d_x);
    cudaFree(d_norm);
    cudaFree(d_qkv);
    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_attn_o);
    cudaFree(d_mlp);
    cudaFree(d_m_fc1);
    cudaFree(d_m_out);
    cudaFree(d_pos_yx);
    cudaFree(d_w_buf);
    cudaFree(d_b_buf);
    cudaFree(d_ln_w);
    cudaFree(d_ln_b);

    float vmin = 1e30f, vmax = -1e30f;
    int nans = 0;
    for (size_t i = 0; i < out.embeds.size(); ++i) {
        float v = __bfloat162float(out.embeds[i]);
        if (!std::isfinite(v)) ++nans;
        else { vmin = std::min(vmin, v); vmax = std::max(vmax, v); }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("[MaYun Qwen4 Vision] Encoded %dx%d -> %dx%d (%dx%d = %d visual tokens) in %.1f ms | emb=[%.3f, %.3f] nans=%d (0 B idle VRAM)\n",
           img.width, img.height, rw, rh, mw, mh, N_vis, ms, vmin, vmax, nans);
    fflush(stdout);
    return (nans == 0);
}

} // namespace mayun_q4
