#include "qwen4_engine.h"
#include <omp.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <thread>
#include <random>

namespace mayun_q4 {

namespace {

static uint16_t fp8_e4m3fn_to_bf16_bits(uint8_t b, float scale = 1.0f) {
    uint32_t sign = (b >> 7) & 1u;
    uint32_t exp  = (b >> 3) & 0xFu;
    uint32_t man  = b & 0x7u;
    float f = 0.0f;
    if (exp == 0) {
        f = ldexpf((float)man / 8.0f, -6);
    } else if (exp == 15 && man == 7) {
        f = 0.0f; // NaN guard
    } else {
        f = ldexpf(1.0f + (float)man / 8.0f, (int)exp - 7);
    }
    if (sign) f = -f;
    f *= scale;
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    // Round-to-nearest-even FP32 -> BF16
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static uint16_t g_fp8_to_bf16_lut[256];
static void init_fp8_lut(float scale = 1.0f) {
    for (int i = 0; i < 256; ++i) g_fp8_to_bf16_lut[i] = fp8_e4m3fn_to_bf16_bits((uint8_t)i, scale);
}

static float bf16_buf_mean(const uint8_t* data, size_t nbytes) {
    size_t n = nbytes / 2;
    if (n == 0) return 0.0f;
    const uint16_t* p = reinterpret_cast<const uint16_t*>(data);
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = (uint32_t)p[i] << 16;
        float f = 0.0f; memcpy(&f, &u, 4);
        sum += f;
    }
    return (float)(sum / (double)n);
}

static bool is_prime_i64(int64_t n) {
    if (n < 2) return false;
    if ((n & 1) == 0) return n == 2;
    for (int64_t d = 3; d * d <= n; d += 2) if (n % d == 0) return false;
    return true;
}

} // namespace

Qwen4Engine::Qwen4Engine() {
    init_fp8_lut();
    // Exact 16 consecutive primes >= 10,000,000 (verified sum=160,003,086, pad512=160,003,584 == 128*1,250,028!)
    int64_t x = 10000000;
    int64_t off = 0;
    for (int h = 0; h < 16; ) {
        if (is_prime_i64(x)) {
            ple_head_primes_[h] = x;
            ple_head_offsets_[h] = off;
            off += x;
            ++h;
        }
        ++x;
    }
}

Qwen4Engine::~Qwen4Engine() {
    for (int g = 0; g < 2; ++g) {
        cudaSetDevice(g);
        cudaDeviceSynchronize();
        for (auto& kv : graph_cache_[g]) if (kv.second) cudaGraphExecDestroy(kv.second);
        if (snap_graph_[g]) cudaGraphExecDestroy(snap_graph_[g]);
        for (int p = 0; p < 2; ++p)
            for (int k = 0; k < 16; ++k)
                if (rb_graph_[g][p][k]) cudaGraphExecDestroy(rb_graph_[g][p][k]);
        for (int s = 0; s <= MAX_SPEC_SLOTS; ++s)
            for (int l = 0; l <= 8; ++l)
                if (bs_rb_graph_[g][s][l]) cudaGraphExecDestroy(bs_rb_graph_[g][s][l]);
        for (int p = 0; p < 4; ++p) {
            if (ev_d2h_[p][g]) cudaEventDestroy(ev_d2h_[p][g]);
            if (ev_h2d_[p][g]) cudaEventDestroy(ev_h2d_[p][g]);
            if (ev_comp_ready_[p][g]) cudaEventDestroy(ev_comp_ready_[p][g]);
            if (ev_ar_done_[p][g]) cudaEventDestroy(ev_ar_done_[p][g]);
        }
        for (int p = 0; p < 2; ++p) {
            if (ev_idx_done_[p][g]) cudaEventDestroy(ev_idx_done_[p][g]);
            if (ev_idx_read_[p][g]) cudaEventDestroy(ev_idx_read_[p][g]);
            if (h_dma_buf_[p][g]) cudaFreeHost(h_dma_buf_[p][g]);
            if (h_ple_gather_pin_[p][g]) cudaFreeHost(h_ple_gather_pin_[p][g]);
        }
        if (ev_ple_h2d_[g]) cudaEventDestroy(ev_ple_h2d_[g]);
        if (ev_emb_h2d_[g]) cudaEventDestroy(ev_emb_h2d_[g]);
        if (h_ar_buf_[g]) cudaFreeHost(h_ar_buf_[g]);
        if (h_ar_flag_[g]) cudaFreeHost((void*)h_ar_flag_[g]);
        if (d_ar_step_[g]) cudaFree(d_ar_step_[g]);
        if (h_lm_final_[g]) cudaFreeHost(h_lm_final_[g]);
        if (lm_head_q2_[g].row_err) cudaFree(lm_head_q2_[g].row_err);
        if (d_bs_sids_[g]) cudaFree(d_bs_sids_[g]);
        if (d_bs_pos0_[g]) cudaFree(d_bs_pos0_[g]);
        if (d_bs_par_[g])  cudaFree(d_bs_par_[g]);
        if (d_bs_nc_[g])   cudaFree(d_bs_nc_[g]);
        if (d_lse_out_[g]) cudaFree(d_lse_out_[g]);
        if (h_lse_out_[g]) cudaFreeHost(h_lse_out_[g]);
        if (d_lse_tgt_[g]) cudaFree(d_lse_tgt_[g]);
        if (h_lse_tgt_[g]) cudaFreeHost(h_lse_tgt_[g]);
        if (comp_stream_[g]) cudaStreamDestroy(comp_stream_[g]);
        if (comm_stream_[g]) cudaStreamDestroy(comm_stream_[g]);
        if (h2d_stream_[g])  cudaStreamDestroy(h2d_stream_[g]);
    }
    if (ev_bcast_d2h_) cudaEventDestroy(ev_bcast_d2h_);
    if (ev_bcast_h2d_) cudaEventDestroy(ev_bcast_h2d_);
    if (h_bcast_buf_) cudaFreeHost(h_bcast_buf_);
    if (h_bcast_dma_pin_) cudaFreeHost(h_bcast_dma_pin_);
    if (h_meta_toks_)  cudaFreeHost(h_meta_toks_);
    if (h_meta_pos_)   cudaFreeHost(h_meta_pos_);
    if (h_meta_mrope_) cudaFreeHost(h_meta_mrope_);
    if (h_meta_kvw_)   cudaFreeHost(h_meta_kvw_);
    if (h_meta_kvb_)   cudaFreeHost(h_meta_kvb_);
    if (h_meta_sids_)  cudaFreeHost(h_meta_sids_);
    if (h_bs_sids_)    cudaFreeHost(h_bs_sids_);
    if (h_bs_pos0_)    cudaFreeHost(h_bs_pos0_);
    if (h_bs_par_)     cudaFreeHost(h_bs_par_);
    if (h_bs_nc_)      cudaFreeHost(h_bs_nc_);
    if (h_df2_xfer_pin_) cudaFreeHost(h_df2_xfer_pin_);
    if (h_df2_out_pin_)  cudaFreeHost(h_df2_out_pin_);
    if (h_embed_w_uva_)  cudaFreeHost(h_embed_w_uva_);
    if (h_ple_fp8_table_) free(h_ple_fp8_table_);
}

template<typename F0, typename F1>
void Qwen4Engine::run_tp2(F0&& f0, F1&& f1) {
    std::thread t1(std::forward<F1>(f1));
    f0();
    t1.join();
}

void Qwen4Engine::load_bf16_matrix(const mayun::SafetensorsDir& st, const std::string& name, int gpu, BF16Matrix& out) {
    Q4_CUDA_CHECK(cudaSetDevice(gpu));
    const auto& tv = st.get(name);
    out.N = (int)tv.shape[0];
    out.K = (int)tv.shape[1];
    Q4_CUDA_CHECK(cudaMalloc(&out.data, tv.nbytes));
    Q4_CUDA_CHECK(cudaMemcpyAsync(out.data, tv.data, tv.nbytes, cudaMemcpyHostToDevice, comp_stream_[gpu]));
}

void Qwen4Engine::load_bf16_row_shard(const mayun::SafetensorsDir& st, const std::string& name, int gpu, int r0, int rcnt, BF16Matrix& out) {
    Q4_CUDA_CHECK(cudaSetDevice(gpu));
    const auto& tv = st.get(name);
    int K = (int)tv.shape[1];
    out.N = rcnt;
    out.K = K;
    size_t row_b = (size_t)K * 2;
    Q4_CUDA_CHECK(cudaMalloc(&out.data, (size_t)rcnt * row_b));
    Q4_CUDA_CHECK(cudaMemcpyAsync(out.data, tv.data + (size_t)r0 * row_b, (size_t)rcnt * row_b, cudaMemcpyHostToDevice, comp_stream_[gpu]));
}

void Qwen4Engine::load_bf16_col_shard(const mayun::SafetensorsDir& st, const std::string& name, int gpu, int c0, int ccnt, BF16Matrix& out) {
    Q4_CUDA_CHECK(cudaSetDevice(gpu));
    const auto& tv = st.get(name);
    int N = (int)tv.shape[0];
    int K = (int)tv.shape[1];
    out.N = N;
    out.K = ccnt;
    std::vector<uint8_t> tmp((size_t)N * ccnt * 2);
    for (int r = 0; r < N; ++r) {
        memcpy(tmp.data() + (size_t)r * ccnt * 2, tv.data + ((size_t)r * K + c0) * 2, (size_t)ccnt * 2);
    }
    Q4_CUDA_CHECK(cudaMalloc(&out.data, tmp.size()));
    Q4_CUDA_CHECK(cudaMemcpy(out.data, tmp.data(), tmp.size(), cudaMemcpyHostToDevice));
}

void Qwen4Engine::load_fp8_from_host_bf16(const void* h_bf16, int N, int K, int gpu, FP8Matrix& out) {
    Q4_CUDA_CHECK(cudaSetDevice(gpu));
    out.N = N; out.K = K;
    size_t bf_bytes = (size_t)N * K * 2;
    __nv_bfloat16* d_tmp = nullptr;
    Q4_CUDA_CHECK(cudaMalloc(&d_tmp, bf_bytes));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_tmp, h_bf16, bf_bytes, cudaMemcpyHostToDevice, comp_stream_[gpu]));
    Q4_CUDA_CHECK(cudaMalloc(&out.data, (size_t)N * K));
    Q4_CUDA_CHECK(cudaMalloc(&out.row_scale, (size_t)N * sizeof(float)));
    launch_quantize_bf16_to_fp8_matrix(d_tmp, out, comp_stream_[gpu]);
    Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[gpu]));
    cudaFree(d_tmp);
}

void Qwen4Engine::load_fp8_matrix(const mayun::SafetensorsDir& st, const std::string& name, int gpu, FP8Matrix& out) {
    const auto& tv = st.get(name);
    load_fp8_from_host_bf16(tv.data, (int)tv.shape[0], (int)tv.shape[1], gpu, out);
}

void Qwen4Engine::load_fp8_row_shard(const mayun::SafetensorsDir& st, const std::string& name, int gpu, int r0, int rcnt, FP8Matrix& out) {
    const auto& tv = st.get(name);
    int K = (int)tv.shape[1];
    load_fp8_from_host_bf16(tv.data + (size_t)r0 * K * 2, rcnt, K, gpu, out);
}

void Qwen4Engine::load_fp8_col_shard(const mayun::SafetensorsDir& st, const std::string& name, int gpu, int c0, int ccnt, FP8Matrix& out) {
    const auto& tv = st.get(name);
    int N = (int)tv.shape[0], K = (int)tv.shape[1];
    std::vector<uint8_t> tmp((size_t)N * ccnt * 2);
    for (int r = 0; r < N; ++r) {
        memcpy(tmp.data() + (size_t)r * ccnt * 2, tv.data + ((size_t)r * K + c0) * 2, (size_t)ccnt * 2);
    }
    load_fp8_from_host_bf16(tmp.data(), N, ccnt, gpu, out);
}

__nv_bfloat16* Qwen4Engine::load_bf16_vec(const mayun::SafetensorsDir& st, const std::string& name, int gpu, int off, int cnt) {
    Q4_CUDA_CHECK(cudaSetDevice(gpu));
    const auto& tv = st.get(name);
    size_t total_elems = tv.nbytes / 2;
    size_t n = (cnt < 0) ? (total_elems - (size_t)off) : (size_t)cnt;
    __nv_bfloat16* d = nullptr;
    Q4_CUDA_CHECK(cudaMalloc(&d, n * 2));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d, tv.data + (size_t)off * 2, n * 2, cudaMemcpyHostToDevice, comp_stream_[gpu]));
    return d;
}

void Qwen4Engine::load_moe_layer_nvfp4(const mayun::SafetensorsDir& st, int l, int gpu, MoELayerNVFP4& out) {
    Q4_CUDA_CHECK(cudaSetDevice(gpu));
    int E = cfg_.num_experts;     // 256
    int H = cfg_.hidden_size;     // 2048
    int Il = moe_I_loc_;          // 256
    int r0 = gpu * Il;

    size_t gu_row_w = (size_t)(H >> 1);  // 1024
    size_t gu_row_s = (size_t)(H >> 4);  // 128
    size_t dn_row_w = (size_t)(Il >> 1); // 128
    size_t dn_row_s = (size_t)(Il >> 4); // 16
    size_t full_dn_w = (size_t)(cfg_.moe_intermediate_size >> 1); // 256
    size_t full_dn_s = (size_t)(cfg_.moe_intermediate_size >> 4); // 32

    std::vector<uint8_t> h_gu_w((size_t)E * (2 * Il) * gu_row_w);
    std::vector<uint8_t> h_gu_s((size_t)E * (2 * Il) * gu_row_s);
    std::vector<float>   h_gu_s2((size_t)E * 2);
    std::vector<uint8_t> h_dn_w((size_t)E * H * dn_row_w);
    std::vector<uint8_t> h_dn_s((size_t)E * H * dn_row_s);
    std::vector<float>   h_dn_s2((size_t)E);

    std::string lp = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.";
    for (int e = 0; e < E; ++e) {
        std::string ep = lp + std::to_string(e) + ".";
        // Gate + Up (row-sharded [r0..r0+Il))
        const auto& gw  = st.get(ep + "gate_proj.weight");
        const auto& gs  = st.get(ep + "gate_proj.weight_scale");
        const auto& uw  = st.get(ep + "up_proj.weight");
        const auto& us  = st.get(ep + "up_proj.weight_scale");
        h_gu_s2[e * 2 + 0] = st.get_scalar_f32(ep + "gate_proj.weight_scale_2", 1.0f);
        h_gu_s2[e * 2 + 1] = st.get_scalar_f32(ep + "up_proj.weight_scale_2", 1.0f);

        size_t e_gu_w_off = (size_t)e * (2 * Il) * gu_row_w;
        size_t e_gu_s_off = (size_t)e * (2 * Il) * gu_row_s;
        memcpy(h_gu_w.data() + e_gu_w_off, gw.data + (size_t)r0 * gu_row_w, (size_t)Il * gu_row_w);
        memcpy(h_gu_s.data() + e_gu_s_off, gs.data + (size_t)r0 * gu_row_s, (size_t)Il * gu_row_s);
        memcpy(h_gu_w.data() + e_gu_w_off + (size_t)Il * gu_row_w, uw.data + (size_t)r0 * gu_row_w, (size_t)Il * gu_row_w);
        memcpy(h_gu_s.data() + e_gu_s_off + (size_t)Il * gu_row_s, us.data + (size_t)r0 * gu_row_s, (size_t)Il * gu_row_s);

        // Down (col-sharded [gpu*dn_row_w .. (gpu+1)*dn_row_w))
        const auto& dw = st.get(ep + "down_proj.weight");
        const auto& ds = st.get(ep + "down_proj.weight_scale");
        h_dn_s2[e] = st.get_scalar_f32(ep + "down_proj.weight_scale_2", 1.0f);
        size_t e_dn_w_off = (size_t)e * H * dn_row_w;
        size_t e_dn_s_off = (size_t)e * H * dn_row_s;
        for (int h = 0; h < H; ++h) {
            memcpy(h_dn_w.data() + e_dn_w_off + (size_t)h * dn_row_w, dw.data + (size_t)h * full_dn_w + (size_t)gpu * dn_row_w, dn_row_w);
            memcpy(h_dn_s.data() + e_dn_s_off + (size_t)h * dn_row_s, ds.data + (size_t)h * full_dn_s + (size_t)gpu * dn_row_s, dn_row_s);
        }
    }

    Q4_CUDA_CHECK(cudaMalloc(&out.gate_up_w,  h_gu_w.size()));
    Q4_CUDA_CHECK(cudaMalloc(&out.gate_up_s,  h_gu_s.size()));
    Q4_CUDA_CHECK(cudaMalloc(&out.gate_up_s2, h_gu_s2.size() * sizeof(float)));
    Q4_CUDA_CHECK(cudaMalloc(&out.down_w,     h_dn_w.size()));
    Q4_CUDA_CHECK(cudaMalloc(&out.down_s,     h_dn_s.size()));
    Q4_CUDA_CHECK(cudaMalloc(&out.down_s2,    h_dn_s2.size() * sizeof(float)));

    Q4_CUDA_CHECK(cudaMemcpy(out.gate_up_w,  h_gu_w.data(),  h_gu_w.size(),  cudaMemcpyHostToDevice));
    Q4_CUDA_CHECK(cudaMemcpy(out.gate_up_s,  h_gu_s.data(),  h_gu_s.size(),  cudaMemcpyHostToDevice));
    Q4_CUDA_CHECK(cudaMemcpy(out.gate_up_s2, h_gu_s2.data(), h_gu_s2.size() * sizeof(float), cudaMemcpyHostToDevice));
    Q4_CUDA_CHECK(cudaMemcpy(out.down_w,     h_dn_w.data(),  h_dn_w.size(),  cudaMemcpyHostToDevice));
    Q4_CUDA_CHECK(cudaMemcpy(out.down_s,     h_dn_s.data(),  h_dn_s.size(),  cudaMemcpyHostToDevice));
    Q4_CUDA_CHECK(cudaMemcpy(out.down_s2,    h_dn_s2.data(), h_dn_s2.size() * sizeof(float), cudaMemcpyHostToDevice));
}

void Qwen4Engine::load_ple_host_table(const mayun::SafetensorsDir& st) {
    if (const char* dis = getenv("MAYUN_DISABLE_PLE"); dis && atoi(dis) != 0) {
        printf("[MaYun V1.0.0 PLE] Disabled by MAYUN_DISABLE_PLE=1\n");
        return;
    }
    std::string mult_k = "model.language_model.layers.1.ple.ple_embedding.layer_multipliers";
    if (!st.has(mult_k)) {
        printf("[MaYun V1.0.0 PLE] Warning: %s not found, PLE disabled.\n", mult_k.c_str());
        return;
    }
    const auto& mtv = st.get(mult_k);
    memcpy(ple_multipliers_, mtv.data, std::min<size_t>(mtv.nbytes, 3 * sizeof(int64_t)));

    // Load exact FP8 table dequantization scale + head offsets & prime vocab sizes from checkpoint!
    ple_weight_scale_ = st.get_scalar_f32(
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale", 1.0f);
    init_fp8_lut(ple_weight_scale_);

    std::string off_k = "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets";
    std::string vsz_k = "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes";
    if (st.has(off_k)) {
        const auto& otv = st.get(off_k);
        memcpy(ple_head_offsets_, otv.data, std::min<size_t>(otv.nbytes, 16 * sizeof(int64_t)));
    }
    if (st.has(vsz_k)) {
        const auto& vtv = st.get(vsz_k);
        memcpy(ple_head_primes_, vtv.data, std::min<size_t>(vtv.nbytes, 16 * sizeof(int64_t)));
    }

    // 128 shards * [1250028, 128] FP8 E4M3FN = 19.07 GiB in System Host RAM (0.00 GiB VRAM!)
    constexpr size_t SHARD_ROWS = 1250028ULL;
    constexpr size_t TOTAL_ROWS = 128ULL * SHARD_ROWS;
    size_t total_bytes = TOTAL_ROWS * 128ULL;
    h_ple_fp8_table_ = (uint8_t*)malloc(total_bytes);
    if (!h_ple_fp8_table_) {
        fprintf(stderr, "[MaYun V1.0.0 PLE] Failed to allocate %.2f GiB Host RAM for PLE!\n", total_bytes / (1024.0 * 1024.0 * 1024.0));
        return;
    }
    #pragma omp parallel for schedule(dynamic)
    for (int s = 0; s < 128; ++s) {
        std::string sk = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
        const auto& tv = st.get(sk);
        memcpy(h_ple_fp8_table_ + (size_t)s * SHARD_ROWS * 128ULL, tv.data, tv.nbytes);
    }
    ple_loaded_ = true;
    printf("[MaYun V1.0.0 PLE] Loaded 20.5B FP8 N-Gram Table (%.2f GiB Host RAM, 0.00 GiB VRAM) | scale=%.6g | mults=[%lld, %lld, %lld] | p0=%lld off0=%lld off15=%lld\n",
           total_bytes / (1024.0 * 1024.0 * 1024.0), ple_weight_scale_,
           (long long)ple_multipliers_[0], (long long)ple_multipliers_[1], (long long)ple_multipliers_[2],
           (long long)ple_head_primes_[0], (long long)ple_head_offsets_[0], (long long)ple_head_offsets_[15]);
    fflush(stdout);
}

void Qwen4Engine::gather_ple_embeddings_host(const std::vector<int32_t>& seq_toks, int off, int M, int mb) {
    if (!ple_loaded_ || M <= 0) return;
    // MaYun V1.0.0: 16-Thread Software-Prefetched Raw-FP8 Gather (HALF host writes, HALF PCIe H2D, 0 CPU LUT!)
    uint8_t* dst = reinterpret_cast<uint8_t*>(h_ple_gather_pin_[mb][0]);
    int32_t eos = cfg_.eos_token_id;
    int64_t m0 = ple_multipliers_[0], m1 = ple_multipliers_[1], m2 = ple_multipliers_[2];

    auto calc_row = [&](int pos, int64_t& mix2, int64_t& mix3) {
        int64_t t0 = seq_toks[pos];
        int64_t t1 = (pos >= 1) ? seq_toks[pos - 1] : eos;
        int64_t t2 = (pos >= 2) ? seq_toks[pos - 2] : eos;
        if (t1 == eos) t2 = eos;
        mix2 = (int64_t)((uint64_t)t0 * (uint64_t)m0) ^ (int64_t)((uint64_t)t1 * (uint64_t)m1);
        mix3 = mix2 ^ (int64_t)((uint64_t)t2 * (uint64_t)m2);
    };

    auto work = [&](int i0, int i1) {
        for (int i = i0; i < i1; ++i) {
            if (i + 2 < i1) {
                int64_t pm2, pm3;
                calc_row(off + i + 2, pm2, pm3);
                for (int h = 0; h < 16; ++h) {
                    int64_t p = ple_head_primes_[h];
                    int64_t rem = ((h < 8) ? pm2 : pm3) % p;
                    if (rem < 0) rem += p;
                    const uint8_t* psrc = h_ple_fp8_table_ + (size_t)(ple_head_offsets_[h] + rem) * 128;
                    __builtin_prefetch(psrc, 0, 0);
                    __builtin_prefetch(psrc + 64, 0, 0);
                }
            }
            int64_t mix2, mix3;
            calc_row(off + i, mix2, mix3);
            uint8_t* row = dst + (size_t)i * 2048;
            for (int h = 0; h < 16; ++h) {
                int64_t p = ple_head_primes_[h];
                int64_t rem = ((h < 8) ? mix2 : mix3) % p;
                if (rem < 0) rem += p;
                const uint8_t* src = h_ple_fp8_table_ + (size_t)(ple_head_offsets_[h] + rem) * 128;
                memcpy(row + h * 128, src, 128);
            }
        }
    };

    host_pool_.run(M, (M >= 256) ? 16 : 1, work);
}

void Qwen4Engine::gather_ple_embeddings_packed(const std::vector<PackedPrefillSeg>& segs, int M_tot, int mb) {
    if (!ple_loaded_ || M_tot <= 0 || segs.empty()) return;
    uint8_t* dst = reinterpret_cast<uint8_t*>(h_ple_gather_pin_[mb][0]);
    int32_t eos = cfg_.eos_token_id;
    int64_t m0 = ple_multipliers_[0], m1 = ple_multipliers_[1], m2 = ple_multipliers_[2];

    auto calc_packed_row = [&](int r, int64_t& mix2, int64_t& mix3) {
        // Binary/linear locate segment (segs.size() <= 16 -> ~2 iterations!)
        const PackedPrefillSeg* ps = &segs[0];
        for (size_t k = 0; k < segs.size(); ++k) {
            if (r < segs[k].tok_off + segs[k].len) { ps = &segs[k]; break; }
        }
        const auto& toks = *ps->tokens;
        int pos = ps->off + (r - ps->tok_off);
        int64_t t0 = toks[pos];
        int64_t t1 = (pos >= 1) ? toks[pos - 1] : eos;
        int64_t t2 = (pos >= 2) ? toks[pos - 2] : eos;
        if (t1 == eos) t2 = eos;
        mix2 = (int64_t)((uint64_t)t0 * (uint64_t)m0) ^ (int64_t)((uint64_t)t1 * (uint64_t)m1);
        mix3 = mix2 ^ (int64_t)((uint64_t)t2 * (uint64_t)m2);
    };

    auto work = [&](int i0, int i1) {
        for (int i = i0; i < i1; ++i) {
            if (i + 2 < i1) {
                int64_t pm2, pm3;
                calc_packed_row(i + 2, pm2, pm3);
                for (int h = 0; h < 16; ++h) {
                    int64_t p = ple_head_primes_[h];
                    int64_t rem = ((h < 8) ? pm2 : pm3) % p;
                    if (rem < 0) rem += p;
                    const uint8_t* psrc = h_ple_fp8_table_ + (size_t)(ple_head_offsets_[h] + rem) * 128;
                    __builtin_prefetch(psrc, 0, 0);
                    __builtin_prefetch(psrc + 64, 0, 0);
                }
            }
            int64_t mix2, mix3;
            calc_packed_row(i, mix2, mix3);
            uint8_t* row = dst + (size_t)i * 2048;
            for (int h = 0; h < 16; ++h) {
                int64_t p = ple_head_primes_[h];
                int64_t rem = ((h < 8) ? mix2 : mix3) % p;
                if (rem < 0) rem += p;
                const uint8_t* src = h_ple_fp8_table_ + (size_t)(ple_head_offsets_[h] + rem) * 128;
                memcpy(row + h * 128, src, 128);
            }
        }
    };
    host_pool_.run(M_tot, (M_tot >= 256) ? 16 : 1, work);
}

void Qwen4Engine::gather_ple_embeddings_batched(
    const std::vector<int32_t>& cur_toks,
    const std::vector<std::pair<int32_t, int32_t>>& prev2
) {
    if (!ple_loaded_) return;
    int B = (int)cur_toks.size();
    uint8_t* dst0 = reinterpret_cast<uint8_t*>(h_ple_gather_pin_[0][0]);
    uint8_t* dst1 = reinterpret_cast<uint8_t*>(h_ple_gather_pin_[0][1]);
    int32_t eos = cfg_.eos_token_id;
    int64_t m0 = ple_multipliers_[0], m1 = ple_multipliers_[1], m2 = ple_multipliers_[2];

    for (int b = 0; b < B; ++b) {
        int64_t t0 = cur_toks[b];
        int64_t t1 = prev2[b].second;
        int64_t t2 = (t1 == eos) ? eos : prev2[b].first;
        int64_t mix2 = (int64_t)((uint64_t)t0 * (uint64_t)m0) ^ (int64_t)((uint64_t)t1 * (uint64_t)m1);
        int64_t mix3 = mix2 ^ (int64_t)((uint64_t)t2 * (uint64_t)m2);
        uint8_t* row0 = dst0 + (size_t)b * 2048;
        uint8_t* row1 = dst1 + (size_t)b * 2048;
        for (int h = 0; h < 16; ++h) {
            int64_t mix = (h < 8) ? mix2 : mix3;
            int64_t p = ple_head_primes_[h];
            int64_t rem = mix % p;
            if (rem < 0) rem += p;
            const uint8_t* src = h_ple_fp8_table_ + (size_t)(ple_head_offsets_[h] + rem) * 128;
            memcpy(row0 + h * 128, src, 128);
            memcpy(row1 + h * 128, src, 128);
        }
    }
}

bool Qwen4Engine::load_model(const std::string& model_dir, int max_slots, int max_context) {
    auto t0 = std::chrono::steady_clock::now();
    max_slots_ = std::clamp(max_slots, 1, 64);
    max_ctx_   = max_context;

    mayun::SafetensorsDir st;
    if (!st.open(model_dir)) {
        fprintf(stderr, "[MaYun V1.0.0] Failed to open safetensors dir: %s\n", model_dir.c_str());
        return false;
    }

    // Verify RMSNorm offsets: in Qwen4, hc_norm / q_norm / k_norm / ple.norm_* are zero-centered (1+w),
    // while linear_attn.norm (Qwen3_5RMSNormGated) is standard (w, all positive > 1.0)!
    auto log_norm = [&](const std::string& k, float fixed_off) -> float {
        if (st.has(k)) {
            const auto& tv = st.get(k);
            float m = bf16_buf_mean(tv.data, tv.nbytes);
            printf("[MaYun V1.0.0 Norm] %s: mean=%.4f -> w_offset=%.1f\n", k.c_str(), m, fixed_off);
        }
        return fixed_off;
    };
    hc_norm_offset_  = log_norm("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", 1.0f);
    qk_norm_offset_  = log_norm("model.language_model.layers.3.self_attn.q_norm.weight", 1.0f);
    gdn_norm_offset_ = log_norm("model.language_model.layers.0.linear_attn.norm.weight", 0.0f);
    ple_norm_offset_ = log_norm("model.language_model.layers.1.ple.norm_key.weight", 1.0f);
    if (const char* s = getenv("MAYUN_HC_IN_SCALE"))  hc_input_scale_    = (float)atof(s);
    if (const char* s = getenv("MAYUN_HC_COLLAPSE"))  hc_collapse_scale_ = (float)atof(s);
    if (const char* s = getenv("MAYUN_HC_INJECT"))    hc_inject_scale_   = (float)atof(s);
    if (const char* s = getenv("MAYUN_HC_FULLNORM"))  hc_full_norm_      = (atoi(s) != 0);
    if (const char* s = getenv("MAYUN_QK_OFF"))       qk_norm_offset_    = (float)atof(s);
    if (const char* s = getenv("MAYUN_PLE_OFF"))      ple_norm_offset_   = (float)atof(s);
    printf("[MaYun V1.0.0 HC] in_scale=%.3f collapse_scale=%.3f inject_scale=%.3f full_norm=%d\n",
           hc_input_scale_, hc_collapse_scale_, hc_inject_scale_, (int)hc_full_norm_);
    fflush(stdout);

    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        Q4_CUDA_CHECK(cudaStreamCreateWithFlags(&comp_stream_[g], cudaStreamNonBlocking));
        Q4_CUDA_CHECK(cudaStreamCreateWithFlags(&comm_stream_[g], cudaStreamNonBlocking));
        Q4_CUDA_CHECK(cudaStreamCreateWithFlags(&h2d_stream_[g],  cudaStreamNonBlocking));
        gemm_[g] = std::make_unique<Bf16GemmContext>(g, 32ULL * 1024 * 1024);
    }

    // 1. Load 20.5B FP8 PLE N-Gram Table into System Host RAM (0.00 GiB VRAM!)
    load_ple_host_table(st);

    // 2. Load embed_tokens into Pinned Host-UVA (0.00 GiB VRAM! Parallel zero-broadcast read by GPU0 & GPU1!)
    {
        const auto& etv = st.get("model.language_model.embed_tokens.weight");
        Q4_CUDA_CHECK(cudaHostAlloc(&h_embed_w_uva_, etv.nbytes, cudaHostAllocMapped | cudaHostAllocPortable));
        memcpy(h_embed_w_uva_, etv.data, etv.nbytes);
    }
    if (const char* ex = getenv("MAYUN_EXACT_LM_HEAD"))   exact_lm_head_only_ = (atoi(ex) != 0);
    if (const char* pc = getenv("MAYUN_PREFIX_CACHE"))    prefix_cache_enabled_ = (atoi(pc) != 0);
    if (const char* sp = getenv("MAYUN_SMART_PRECISION")) smart_precision_ = (atoi(sp) != 0);

    // 3. Load ALL 40 Layers in TP=2 across BOTH GPUs in parallel (Online Per-Row FP8 Dense + HC + Shared!)
    for (int g = 0; g < 2; ++g) layers_[g].resize(cfg_.num_layers);

    #pragma omp parallel for num_threads(2)
    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        // Layer 1 PLE projection weights
        {
            std::string pp = "model.language_model.layers.1.ple.";
            load_bf16_matrix(st, pp + "key_proj.weight", g, ple_w_[g].key_proj);
            load_bf16_matrix(st, pp + "value_proj.weight", g, ple_w_[g].value_proj);
            ple_w_[g].norm_key   = load_bf16_vec(st, pp + "norm_key.weight", g);
            ple_w_[g].norm_query = load_bf16_vec(st, pp + "norm_query.weight", g);
            ple_w_[g].norm_conv  = load_bf16_vec(st, pp + "norm_conv.weight", g);
            ple_w_[g].conv1d_w   = load_bf16_vec(st, pp + "conv1d.weight", g);
        }

        for (int l = 0; l < cfg_.num_layers; ++l) {
            std::string p = "model.language_model.layers." + std::to_string(l) + ".";
            auto& lw = layers_[g][l];
            lw.is_full = cfg_.is_full_attn(l);

            // Hyper-Connections (Online Per-Row FP8 down/up, exact BF16 inject)
            lw.attn_hc.hc_norm = load_bf16_vec(st, p + "attn_hyper_connection.hc_norm.weight", g);
            load_fp8_matrix(st, p + "attn_hyper_connection.input_mix_weight_down.weight", g, lw.attn_hc.down);
            load_fp8_matrix(st, p + "attn_hyper_connection.input_mix_weight_up.weight", g, lw.attn_hc.up);
            load_bf16_matrix(st, p + "attn_hyper_connection.block_inject_weight.weight", g, lw.attn_hc.inject);

            lw.mlp_hc.hc_norm = load_bf16_vec(st, p + "mlp_hyper_connection.hc_norm.weight", g);
            load_fp8_matrix(st, p + "mlp_hyper_connection.input_mix_weight_down.weight", g, lw.mlp_hc.down);
            load_fp8_matrix(st, p + "mlp_hyper_connection.input_mix_weight_up.weight", g, lw.mlp_hc.up);
            load_bf16_matrix(st, p + "mlp_hyper_connection.block_inject_weight.weight", g, lw.mlp_hc.inject);

            if (!lw.is_full) {
                // Gated DeltaNet TP=2 sharding: Q[1024] | K[1024] | V[2048] -> Online FP8!
                const auto& qkv_tv = st.get(p + "linear_attn.in_proj_qkv.weight");
                int H = cfg_.hidden_size;
                size_t row_b = (size_t)H * 2;
                std::vector<uint8_t> qkv_sh((size_t)qkv_lin_loc_ * row_b);
                memcpy(qkv_sh.data() + 0ULL * row_b,    qkv_tv.data + (size_t)(0    + g * 1024) * row_b, 1024 * row_b);
                memcpy(qkv_sh.data() + 1024ULL * row_b, qkv_tv.data + (size_t)(2048 + g * 1024) * row_b, 1024 * row_b);
                memcpy(qkv_sh.data() + 2048ULL * row_b, qkv_tv.data + (size_t)(4096 + g * 2048) * row_b, 2048 * row_b);
                load_fp8_from_host_bf16(qkv_sh.data(), qkv_lin_loc_, H, g, lw.lin.in_proj_qkv);

                // conv1d.weight [8192, 1, 4] -> exact same Q|K|V shard [4096, 4]
                const auto& ctv = st.get(p + "linear_attn.conv1d.weight");
                size_t crb = 4 * 2;
                std::vector<uint8_t> csh((size_t)qkv_lin_loc_ * crb);
                memcpy(csh.data() + 0ULL * crb,    ctv.data + (size_t)(0    + g * 1024) * crb, 1024 * crb);
                memcpy(csh.data() + 1024ULL * crb, ctv.data + (size_t)(2048 + g * 1024) * crb, 1024 * crb);
                memcpy(csh.data() + 2048ULL * crb, ctv.data + (size_t)(4096 + g * 2048) * crb, 2048 * crb);
                Q4_CUDA_CHECK(cudaMalloc(&lw.lin.conv1d_w, csh.size()));
                Q4_CUDA_CHECK(cudaMemcpy(lw.lin.conv1d_w, csh.data(), csh.size(), cudaMemcpyHostToDevice));

                load_fp8_row_shard(st, p + "linear_attn.in_proj_z.weight", g, g * 2048, 2048, lw.lin.in_proj_z);
                load_bf16_row_shard(st, p + "linear_attn.in_proj_a.weight", g, g * 16, 16, lw.lin.in_proj_a);
                load_bf16_row_shard(st, p + "linear_attn.in_proj_b.weight", g, g * 16, 16, lw.lin.in_proj_b);
                lw.lin.A_log   = load_bf16_vec(st, p + "linear_attn.A_log", g, g * 16, 16);
                lw.lin.dt_bias = load_bf16_vec(st, p + "linear_attn.dt_bias", g, g * 16, 16);
                lw.lin.norm    = load_bf16_vec(st, p + "linear_attn.norm.weight", g);
                load_fp8_col_shard(st, p + "linear_attn.out_proj.weight", g, g * 2048, 2048, lw.lin.out_proj);
            } else {
                // QSA Full Attention TP=2 sharding: Online FP8!
                load_fp8_row_shard(st, p + "self_attn.q_proj.weight", g, g * 4096, 4096, lw.full.q_proj);
                load_fp8_row_shard(st, p + "self_attn.k_proj.weight", g, g * 256, 256, lw.full.k_proj);
                load_fp8_row_shard(st, p + "self_attn.v_proj.weight", g, g * 256, 256, lw.full.v_proj);
                lw.full.q_norm = load_bf16_vec(st, p + "self_attn.q_norm.weight", g);
                lw.full.k_norm = load_bf16_vec(st, p + "self_attn.k_norm.weight", g);
                load_fp8_col_shard(st, p + "self_attn.o_proj.weight", g, g * 2048, 2048, lw.full.o_proj);
                load_fp8_matrix(st, p + "self_attn.indexer.index_qk_proj.weight", g, lw.full.idx_qk_proj);
                lw.full.idx_q_ln = load_bf16_vec(st, p + "self_attn.indexer.q_layernorm.weight", g);
                lw.full.idx_k_ln = load_bf16_vec(st, p + "self_attn.indexer.k_layernorm.weight", g);
            }

            // MoE Router (exact BF16) + Shared Expert (Online FP8) + 256 NVFP4 Experts (TP=2)
            load_bf16_matrix(st, p + "mlp.gate.weight", g, lw.router_gate);
            load_bf16_matrix(st, p + "mlp.shared_expert_gate.weight", g, lw.sh_gate_scalar);
            {
                const auto& sg = st.get(p + "mlp.shared_expert.gate_proj.weight");
                const auto& su = st.get(p + "mlp.shared_expert.up_proj.weight");
                size_t rb = (size_t)cfg_.hidden_size * 2;
                std::vector<uint8_t> sgu((size_t)(2 * sh_I_loc_) * rb);
                memcpy(sgu.data(), sg.data + (size_t)(g * sh_I_loc_) * rb, (size_t)sh_I_loc_ * rb);
                memcpy(sgu.data() + (size_t)sh_I_loc_ * rb, su.data + (size_t)(g * sh_I_loc_) * rb, (size_t)sh_I_loc_ * rb);
                load_fp8_from_host_bf16(sgu.data(), 2 * sh_I_loc_, cfg_.hidden_size, g, lw.sh_gate_up);
            }
            load_fp8_col_shard(st, p + "mlp.shared_expert.down_proj.weight", g, g * sh_I_loc_, sh_I_loc_, lw.sh_down);
            load_moe_layer_nvfp4(st, l, g, lw.moe);
        }

        // Final Hyper-Connection Mixer + Vocab-Parallel BF16 lm_head + Block-64 Q2 Screening Shadow (75.7 MiB!)
        final_hc_mixer_[g].hc_norm = load_bf16_vec(st, "model.language_model.hyper_connection_mixer.hc_norm.weight", g);
        load_fp8_matrix(st, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", g, final_hc_mixer_[g].down);
        load_fp8_matrix(st, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", g, final_hc_mixer_[g].up);
        load_bf16_row_shard(st, "lm_head.weight", g, g * VOCAB_SPLIT, VOCAB_SPLIT, lm_head_w_[g]);
        Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[g]));

        lm_head_q2_[g].N = VOCAB_SPLIT; lm_head_q2_[g].K = cfg_.hidden_size;
        Q4_CUDA_CHECK(cudaMalloc(&lm_head_q2_[g].w,       (size_t)VOCAB_SPLIT * (cfg_.hidden_size >> 2)));
        Q4_CUDA_CHECK(cudaMalloc(&lm_head_q2_[g].sm,      (size_t)VOCAB_SPLIT * (cfg_.hidden_size >> 6) * sizeof(__half2)));
        Q4_CUDA_CHECK(cudaMalloc(&lm_head_q2_[g].row_err, (size_t)VOCAB_SPLIT * sizeof(float)));
        launch_quantize_bf16_to_q2_b64(lm_head_w_[g].data, lm_head_q2_[g], comp_stream_[g]);
        Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[g]));
    }

    // MaYun V1.0.0: Build GPU-1 Local Full-248K Block-64 Q4 Draft Head (273 MiB out of 2.65 GiB free -> ZERO GPU-0 sync!)
    if (const char* lq = getenv("MAYUN_DF2_LOCAL_Q4")) use_local_df2_q4_ = (atoi(lq) != 0);
    if (use_local_df2_q4_) {
        size_t half_w_bytes  = (size_t)VOCAB_SPLIT * (cfg_.hidden_size >> 1);
        size_t half_sm_bytes = (size_t)VOCAB_SPLIT * (cfg_.hidden_size >> 6) * sizeof(__half2);
        Q4_CUDA_CHECK(cudaSetDevice(1));
        df2_lm_q4_gpu1_.N = cfg_.vocab_size;
        df2_lm_q4_gpu1_.K = cfg_.hidden_size;
        Q4_CUDA_CHECK(cudaMalloc(&df2_lm_q4_gpu1_.w,  half_w_bytes * 2));
        Q4_CUDA_CHECK(cudaMalloc(&df2_lm_q4_gpu1_.sm, half_sm_bytes * 2));
        // Quantize GPU 1's second half directly into [VOCAB_SPLIT .. 2*VOCAB_SPLIT)
        Q4Matrix second_half{ df2_lm_q4_gpu1_.w + half_w_bytes, df2_lm_q4_gpu1_.sm + (size_t)VOCAB_SPLIT * (cfg_.hidden_size >> 6), VOCAB_SPLIT, cfg_.hidden_size };
        launch_quantize_bf16_to_q4_b64(lm_head_w_[1].data, second_half, comp_stream_[1]);
        // Quantize GPU 0's first half on GPU 0 and copy once via host staging to GPU 1
        Q4_CUDA_CHECK(cudaSetDevice(0));
        Q4Matrix q4_tmp0{ nullptr, nullptr, VOCAB_SPLIT, cfg_.hidden_size };
        Q4_CUDA_CHECK(cudaMalloc(&q4_tmp0.w,  half_w_bytes));
        Q4_CUDA_CHECK(cudaMalloc(&q4_tmp0.sm, half_sm_bytes));
        launch_quantize_bf16_to_q4_b64(lm_head_w_[0].data, q4_tmp0, comp_stream_[0]);
        Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[0]));
        std::vector<uint8_t> h_w0(half_w_bytes);
        std::vector<uint8_t> h_sm0(half_sm_bytes);
        Q4_CUDA_CHECK(cudaMemcpy(h_w0.data(),  q4_tmp0.w,  half_w_bytes,  cudaMemcpyDeviceToHost));
        Q4_CUDA_CHECK(cudaMemcpy(h_sm0.data(), q4_tmp0.sm, half_sm_bytes, cudaMemcpyDeviceToHost));
        cudaFree(q4_tmp0.w);
        cudaFree(q4_tmp0.sm);
        Q4_CUDA_CHECK(cudaSetDevice(1));
        Q4_CUDA_CHECK(cudaMemcpyAsync(df2_lm_q4_gpu1_.w,  h_w0.data(),  half_w_bytes,  cudaMemcpyHostToDevice, comp_stream_[1]));
        Q4_CUDA_CHECK(cudaMemcpyAsync(df2_lm_q4_gpu1_.sm, h_sm0.data(), half_sm_bytes, cudaMemcpyHostToDevice, comp_stream_[1]));
        Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[1]));
        printf("[MaYun V1.0.0 DFlash2] Built GPU-1 Local Full-248K Q4 Draft Head (%.1f MiB, ZERO GPU-0 PCIe bounce!)\n",
               (half_w_bytes * 2 + half_sm_bytes * 2) / (1024.0 * 1024.0));
    }

    // 4. Allocate Dual-Tier 1M FP8 QSA KV Cache (288K GDDR7 Hot = 18x16K blocks -> exact 256K+32K zero-UVA! + 736K Host-UVA!)
    int gpu_kv_cap = std::min(max_ctx_, 294912); // 288K GDDR7 Hot FP8 KV = 1.41 GiB + 0.18 GiB idx = 1.59 GiB/GPU!
    int ext_kv_cap = std::max(0, max_ctx_ - gpu_kv_cap);
    int n_full = 10, n_lin = 30;
    if (const char* mc = getenv("MAYUN_MAX_CHUNK")) {
        int v = atoi(mc);
        if (v >= 128 && v <= 2048) max_chunk_M_ = v;
    } else {
        max_chunk_M_ = 2048; // MaYun V1.0.0: 2048-tok micro-batch (4096 TBO pair -> 2x MoE & FP8 GEMM amortization!)
    }
    int max_M = max_chunk_M_;
    int max_M_lm = 32;

    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        init_rope_inv_freq_tables(cfg_.rope_dim, cfg_.rope_theta);
        kv_[g].gpu_cap = gpu_kv_cap;
        kv_[g].ext_cap = ext_kv_cap;
        kv_[g].k_cache.resize(n_full); kv_[g].v_cache.resize(n_full);
        kv_[g].k_scale.resize(n_full); kv_[g].v_scale.resize(n_full);
        kv_[g].k_uva.resize(n_full, nullptr); kv_[g].v_uva.resize(n_full, nullptr);
        kv_[g].k_scale_uva.resize(n_full, nullptr); kv_[g].v_scale_uva.resize(n_full, nullptr);
        kv_[g].k_idx_blk.resize(n_full); kv_[g].k_idx_blk_uva.resize(n_full, nullptr);
        kv_[g].k_idx_tail.resize(n_full);
        int gpu_blk_cap = gpu_kv_cap >> 2; // 65,536 blocks for 256K!
        for (int i = 0; i < n_full; ++i) {
            Q4_CUDA_CHECK(cudaMalloc(&kv_[g].k_cache[i], (size_t)gpu_kv_cap * 256));
            Q4_CUDA_CHECK(cudaMalloc(&kv_[g].v_cache[i], (size_t)gpu_kv_cap * 256));
            Q4_CUDA_CHECK(cudaMalloc(&kv_[g].k_scale[i], (size_t)gpu_kv_cap * sizeof(float)));
            Q4_CUDA_CHECK(cudaMalloc(&kv_[g].v_scale[i], (size_t)gpu_kv_cap * sizeof(float)));
            Q4_CUDA_CHECK(cudaMalloc(&kv_[g].k_idx_blk[i], (size_t)gpu_blk_cap * 128 * 2));
            Q4_CUDA_CHECK(cudaMalloc(&kv_[g].k_idx_tail[i], (size_t)max_slots_ * 4 * 128 * 2));
            Q4_CUDA_CHECK(cudaMemset(kv_[g].k_idx_tail[i], 0, (size_t)max_slots_ * 4 * 128 * 2));
            if (ext_kv_cap > 0) {
                Q4_CUDA_CHECK(cudaHostAlloc(&kv_[g].k_uva[i], (size_t)ext_kv_cap * 256, cudaHostAllocMapped | cudaHostAllocPortable));
                Q4_CUDA_CHECK(cudaHostAlloc(&kv_[g].v_uva[i], (size_t)ext_kv_cap * 256, cudaHostAllocMapped | cudaHostAllocPortable));
                Q4_CUDA_CHECK(cudaHostAlloc(&kv_[g].k_scale_uva[i], (size_t)ext_kv_cap * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable));
                Q4_CUDA_CHECK(cudaHostAlloc(&kv_[g].v_scale_uva[i], (size_t)ext_kv_cap * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable));
                Q4_CUDA_CHECK(cudaHostAlloc(&kv_[g].k_idx_blk_uva[i], (size_t)(ext_kv_cap / 4) * 128 * 2, cudaHostAllocMapped | cudaHostAllocPortable));
            }
        }
        kv_[g].gdn_ssm.resize(n_lin);
        kv_[g].gdn_conv.resize(n_lin);
        for (int i = 0; i < n_lin; ++i) {
            Q4_CUDA_CHECK(cudaMalloc(&kv_[g].gdn_ssm[i], (size_t)max_slots_ * n_v_loc_ * 16384 * sizeof(float)));
            Q4_CUDA_CHECK(cudaMalloc(&kv_[g].gdn_conv[i], (size_t)max_slots_ * 3 * qkv_lin_loc_ * 2));
            Q4_CUDA_CHECK(cudaMemset(kv_[g].gdn_ssm[i], 0, (size_t)max_slots_ * n_v_loc_ * 16384 * sizeof(float)));
            Q4_CUDA_CHECK(cudaMemset(kv_[g].gdn_conv[i], 0, (size_t)max_slots_ * 3 * qkv_lin_loc_ * 2));
        }
        Q4_CUDA_CHECK(cudaMalloc(&kv_[g].ple_hist, (size_t)max_slots_ * 9 * 8192 * 2));
        Q4_CUDA_CHECK(cudaMemset(kv_[g].ple_hist, 0, (size_t)max_slots_ * 9 * 8192 * 2));

        auto& sc = sc_[g];
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_hc_state,  (size_t)max_M * 8192 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_hc_normed, (size_t)max_M * 8192 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_hc_low,    (size_t)max_M * 256 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_hc_up,     (size_t)max_M * 8192 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_hc_inj,    (size_t)max_M * 4 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_x_in,      (size_t)max_M * 2048 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_y_out,     (size_t)max_M * 2048 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_dma_tmp,   (size_t)max_M * 2048 * 2));

        Q4_CUDA_CHECK(cudaMalloc(&sc.d_ple_emb,   (size_t)max_M * 2048 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_ple_k,     (size_t)max_M * 8192 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_ple_kn,    (size_t)max_M * 8192 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_ple_qn,    (size_t)max_M * 8192 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_ple_v,     (size_t)max_M * 2048 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_ple_u,     (size_t)max_M * 8192 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_ple_c,     (size_t)max_M * 8192 * 2));

        Q4_CUDA_CHECK(cudaMalloc(&sc.d_qkv_raw,   (size_t)max_M * 4096 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_qkv_conv,  (size_t)max_M * 4096 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_z,         (size_t)max_M * 2048 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_a,         (size_t)max_M * 16 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_b,         (size_t)max_M * 16 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_attn_o,    (size_t)max_M * 2048 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_q_full,    (size_t)max_M * 2048 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_gate_full, (size_t)max_M * 2048 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_k_full,    (size_t)max_M * 256 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_v_full,    (size_t)max_M * 256 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_idx_qk,    (size_t)max_M * 640 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_idx_q,     (size_t)max_M * 4 * 128 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_idx_sel,   (size_t)max_M * 512 * sizeof(int32_t)));

        Q4_CUDA_CHECK(cudaMalloc(&sc.d_router_logits, (size_t)max_M * 256 * sizeof(float)));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_exp_ids,       (size_t)max_M * 8 * sizeof(int32_t)));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_exp_w,         (size_t)max_M * 8 * sizeof(float)));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_moe_act,       (size_t)max_M * 8 * 256 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_sh_gu,         (size_t)max_M * 512 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_sh_act,        (size_t)max_M * 256 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_sh_gate,       (size_t)max_M * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_sh_out,        (size_t)max_M * 2048 * 2));

        // Grouped 1-Launch-Per-Layer NVFP4 Prefill MoE scratch (~34 MiB/GPU, 100% deterministic zero-atomic!)
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_moe_x_sorted,    (size_t)max_M * 8 * 2048 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_moe_act_sorted,  (size_t)max_M * 8 * 256 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_moe_y_sorted,    (size_t)max_M * 8 * 2048 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_moe_src_tok,     (size_t)max_M * 8 * sizeof(int32_t)));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_moe_tok_pairs,   (size_t)max_M * 8 * sizeof(int32_t)));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_moe_tiles,       (size_t)max_M * 8 * sizeof(MoETile)));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_moe_num_tiles,   sizeof(int32_t)));

        Q4_CUDA_CHECK(cudaMalloc(&sc.d_lm_logits,   (size_t)max_M_lm * VOCAB_SPLIT * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_lm_block,    64ULL * 128 * 64 * sizeof(TopKCandidate)));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_lm_final,    64ULL * 64 * sizeof(TopKCandidate)));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_lm_cand_ids, 64ULL * 512 * sizeof(int32_t)));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_lm_cand_sc,  64ULL * 512 * sizeof(TopKCandidate)));
        Q4_CUDA_CHECK(cudaMalloc(&d_tok_ids_[g],    (size_t)max_M * sizeof(int32_t)));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_pos,       (size_t)max_M * sizeof(int32_t)));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_mrope_pos, (size_t)max_M * 3 * sizeof(int32_t)));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_kv_write,  (size_t)max_M * sizeof(int32_t)));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_kv_base,   (size_t)max_M * sizeof(int32_t)));
        Q4_CUDA_CHECK(cudaMalloc(&sc.d_slot_ids,  (size_t)max_M * sizeof(int32_t)));

        // MaYun V1.0.0 Chunkwise WY-TC GDN Workspace (~9.4 MiB/GPU for max_M=512 = 8 chunks!)
        int max_wy_c = (max_M + 63) / 64;
        Q4_CUDA_CHECK(cudaMalloc(&gdn_wy_[g].ws_Q,  (size_t)n_v_loc_ * max_wy_c * 64 * 128 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&gdn_wy_[g].ws_Kd, (size_t)n_v_loc_ * max_wy_c * 64 * 128 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&gdn_wy_[g].ws_W,  (size_t)n_v_loc_ * max_wy_c * 64 * 128 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&gdn_wy_[g].ws_U,  (size_t)n_v_loc_ * max_wy_c * 64 * 128 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&gdn_wy_[g].ws_P,  (size_t)n_v_loc_ * max_wy_c * 64 * 64  * 2));
        Q4_CUDA_CHECK(cudaMalloc(&gdn_wy_[g].ws_G,  (size_t)n_v_loc_ * max_wy_c * 64 * sizeof(float)));

        // MaYun V1.0.0 TBO Second Micro-Batch Slot + Per-Row FP8 Wire Buffers (2064 B/row = 2x PCIe Roof!)
        tbo_[g].hc_state[0] = sc.d_hc_state; Q4_CUDA_CHECK(cudaMalloc(&tbo_[g].hc_state[1], (size_t)max_M * 8192 * 2));
        tbo_[g].hc_inj[0]   = sc.d_hc_inj;   Q4_CUDA_CHECK(cudaMalloc(&tbo_[g].hc_inj[1],   (size_t)max_M * 4 * 2));
        tbo_[g].y_out[0]    = sc.d_y_out;    Q4_CUDA_CHECK(cudaMalloc(&tbo_[g].y_out[1],    (size_t)max_M * 2048 * 2));
        tbo_[g].dma_tmp[0]  = sc.d_dma_tmp;  Q4_CUDA_CHECK(cudaMalloc(&tbo_[g].dma_tmp[1],  (size_t)max_M * 2048 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&tbo_[g].wire_out[0], (size_t)max_M * 2064));
        Q4_CUDA_CHECK(cudaMalloc(&tbo_[g].wire_out[1], (size_t)max_M * 2064));
        Q4_CUDA_CHECK(cudaMalloc(&tbo_[g].wire_in[0],  (size_t)max_M * 2064));
        Q4_CUDA_CHECK(cudaMalloc(&tbo_[g].wire_in[1],  (size_t)max_M * 2064));
        tbo_[g].ple_emb[0]  = sc.d_ple_emb;  Q4_CUDA_CHECK(cudaMalloc(&tbo_[g].ple_emb[1],  (size_t)max_M * 2048 * 2));
        tbo_[g].pos[0]       = sc.d_pos;       Q4_CUDA_CHECK(cudaMalloc(&tbo_[g].pos[1],       (size_t)max_M * sizeof(int32_t)));
        tbo_[g].mrope_pos[0] = sc.d_mrope_pos; Q4_CUDA_CHECK(cudaMalloc(&tbo_[g].mrope_pos[1], (size_t)max_M * 3 * sizeof(int32_t)));
        tbo_[g].kv_write[0]  = sc.d_kv_write;  Q4_CUDA_CHECK(cudaMalloc(&tbo_[g].kv_write[1],  (size_t)max_M * sizeof(int32_t)));

        Q4_CUDA_CHECK(cudaHostAlloc(&h_ar_buf_[g], (size_t)4 * 64 * 2048 * 2, cudaHostAllocMapped | cudaHostAllocPortable));
        for (int p = 0; p < 2; ++p) {
            Q4_CUDA_CHECK(cudaHostAlloc(&h_ple_gather_pin_[p][g], (size_t)max_M * 2048 * 2, cudaHostAllocPortable));
            Q4_CUDA_CHECK(cudaHostAlloc(&h_dma_buf_[p][g],        (size_t)max_M * 2048 * 2, cudaHostAllocPortable));
        }
        for (int p = 0; p < 4; ++p) {
            Q4_CUDA_CHECK(cudaEventCreateWithFlags(&ev_d2h_[p][g],        cudaEventDisableTiming));
            Q4_CUDA_CHECK(cudaEventCreateWithFlags(&ev_h2d_[p][g],        cudaEventDisableTiming));
            Q4_CUDA_CHECK(cudaEventCreateWithFlags(&ev_comp_ready_[p][g], cudaEventDisableTiming));
            Q4_CUDA_CHECK(cudaEventCreateWithFlags(&ev_ar_done_[p][g],    cudaEventDisableTiming));
        }
        for (int p = 0; p < 2; ++p) {
            Q4_CUDA_CHECK(cudaEventCreateWithFlags(&ev_idx_done_[p][g], cudaEventDisableTiming));
            Q4_CUDA_CHECK(cudaEventCreateWithFlags(&ev_idx_read_[p][g], cudaEventDisableTiming));
        }
        Q4_CUDA_CHECK(cudaEventCreateWithFlags(&ev_ple_h2d_[g], cudaEventDisableTiming));
        Q4_CUDA_CHECK(cudaEventCreateWithFlags(&ev_emb_h2d_[g], cudaEventDisableTiming));
        Q4_CUDA_CHECK(cudaHostAlloc((void**)&h_ar_flag_[g],    64, cudaHostAllocMapped | cudaHostAllocPortable));
        *h_ar_flag_[g] = 0;
        Q4_CUDA_CHECK(cudaMalloc(&d_ar_step_[g],    sizeof(uint32_t)));
        Q4_CUDA_CHECK(cudaMemset(d_ar_step_[g],    0, sizeof(uint32_t)));
        Q4_CUDA_CHECK(cudaHostAlloc(&h_lm_final_[g], 64ULL * 64 * sizeof(TopKCandidate), cudaHostAllocPortable));
        Q4_CUDA_CHECK(cudaMalloc(&d_lse_out_[g], (size_t)max_M_lm * sizeof(ShardLseResult)));
        Q4_CUDA_CHECK(cudaHostAlloc(&h_lse_out_[g], (size_t)max_M_lm * sizeof(ShardLseResult), cudaHostAllocPortable));
        Q4_CUDA_CHECK(cudaMalloc(&d_lse_tgt_[g], (size_t)max_M_lm * sizeof(int32_t)));
        Q4_CUDA_CHECK(cudaHostAlloc(&h_lse_tgt_[g], (size_t)max_M_lm * sizeof(int32_t), cudaHostAllocPortable));

        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        printf("[MaYun V1.0.0 Qwen4-35B TP=2] GPU %d ready: used=%.2f GiB / %.2f GiB (free=%.2f GiB) | FP8-Dense + 288K FP8-KV + 2-Stage LM + Host-UVA Embed\n",
               g, (tot_b - free_b) / (1024.0*1024.0*1024.0), tot_b / (1024.0*1024.0*1024.0), free_b / (1024.0*1024.0*1024.0));
    }
    Q4_CUDA_CHECK(cudaSetDevice(0));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_bcast_buf_,     (size_t)64 * 8192 * 2, cudaHostAllocMapped | cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_bcast_dma_pin_, (size_t)max_M * 8192 * 2, cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaEventCreateWithFlags(&ev_bcast_d2h_, cudaEventDisableTiming));
    Q4_CUDA_CHECK(cudaSetDevice(1));
    Q4_CUDA_CHECK(cudaEventCreateWithFlags(&ev_bcast_h2d_, cudaEventDisableTiming));
    Q4_CUDA_CHECK(cudaSetDevice(0));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_meta_toks_,     (size_t)max_M * 2 * sizeof(int32_t), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_meta_pos_,      (size_t)max_M * 2 * sizeof(int32_t), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_meta_mrope_,    (size_t)max_M * 2 * 3 * sizeof(int32_t), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_meta_kvw_,      (size_t)max_M * 2 * sizeof(int32_t), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_meta_kvb_,      (size_t)max_M * sizeof(int32_t), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_meta_sids_,     (size_t)max_M * sizeof(int32_t), cudaHostAllocPortable));

    // 5. Auto-load MaYun V1.0.0 DFlash2 Parallel Block-Diffusion Drafter on GPU 1 (if present!)
    if (const char* tm = getenv("MAYUN_DFLASH_TAP"))   dflash_tap_mode_ = atoi(tm);
    if (const char* ds = getenv("MAYUN_DFLASH_STATS")) dflash_stats_ = (atoi(ds) != 0);
    if (const char* uf = getenv("MAYUN_UVA_FP8_AR"))   use_uva_fp8_ar_ = (atoi(uf) != 0);
    if (const char* ak = getenv("MAYUN_ADAPTIVE_K"))   use_adaptive_k_ = (atoi(ak) != 0);
    if (!(getenv("MAYUN_DISABLE_DFLASH") && atoi(getenv("MAYUN_DISABLE_DFLASH")) != 0)) {
        std::string df_dir = getenv("MAYUN_DFLASH_DIR") ? getenv("MAYUN_DFLASH_DIR") : "/opt/models/qwen4-35b-a3b-dflash2";
        if (dflash2_.load(df_dir, 1, gemm_[1].get(), comp_stream_[1])) {
            alloc_dflash2_buffers();
        }
    }

    // Pre-warm cublasLt FP8 heuristic cache for Prefill M=2048 & M=1024 at boot (eliminates +335ms first-chunk stall!)
    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        const auto& l0 = layers_[g][0]; // GDN
        const auto& l3 = layers_[g][3]; // QSA
        for (int mw : {2048, 1536, 1024, 512}) {
            if (mw > max_chunk_M_) continue;
            gemm_[g]->gemm_fp8_prequant_raw(gemm_[g]->act_fp8_buf(), l0.attn_hc.down,    sc_[g].d_hc_low,  mw, comp_stream_[g]);
            gemm_[g]->gemm_fp8_prequant_raw(gemm_[g]->act_fp8_buf(), l0.attn_hc.up,      sc_[g].d_hc_up,   mw, comp_stream_[g]);
            gemm_[g]->gemm_fp8_prequant_raw(gemm_[g]->act_fp8_buf(), l0.lin.in_proj_qkv, sc_[g].d_qkv_raw, mw, comp_stream_[g]);
            gemm_[g]->gemm_fp8_prequant_raw(gemm_[g]->act_fp8_buf(), l0.lin.in_proj_z,   sc_[g].d_z,       mw, comp_stream_[g]);
            gemm_[g]->gemm_fp8_prequant_raw(gemm_[g]->act_fp8_buf(), l0.lin.out_proj,    sc_[g].d_y_out,   mw, comp_stream_[g]);
            gemm_[g]->gemm_fp8_prequant_raw(gemm_[g]->act_fp8_buf(), l3.full.q_proj,     sc_[g].d_qkv_raw, mw, comp_stream_[g]);
            gemm_[g]->gemm_fp8_prequant_raw(gemm_[g]->act_fp8_buf(), l3.full.k_proj,     sc_[g].d_k_full,  mw, comp_stream_[g]);
            gemm_[g]->gemm_fp8_prequant_raw(gemm_[g]->act_fp8_buf(), l3.full.idx_qk_proj,sc_[g].d_idx_qk,  mw, comp_stream_[g]);
            gemm_[g]->gemm_fp8_prequant_raw(gemm_[g]->act_fp8_buf(), l0.sh_gate_up,      sc_[g].d_sh_gu,   mw, comp_stream_[g]);
            gemm_[g]->gemm_fp8_prequant_raw(gemm_[g]->act_fp8_buf(), l0.sh_down,         sc_[g].d_sh_out,  mw, comp_stream_[g]);
        }
        // Pre-warm BF16 cuBLAS shapes (QSA Indexer, PLE, GDN a/b, MoE router) -> eliminates first-request cold stall!
        for (int gn : {512, 2048, 4096}) {
            BF16Matrix k_dummy{ kv_[g].k_idx_blk[0], gn, 128 };
            gemm_[g]->gemm(sc_[g].d_idx_q, k_dummy, reinterpret_cast<__nv_bfloat16*>(sc_[g].d_moe_x_sorted), 4096, comp_stream_[g]);
        }
        gemm_[g]->gemm(sc_[g].d_x_in, l0.lin.in_proj_a,  sc_[g].d_a,       2048, comp_stream_[g]);
        gemm_[g]->gemm(sc_[g].d_x_in, l0.lin.in_proj_b,  sc_[g].d_b,       2048, comp_stream_[g]);
        gemm_[g]->gemm(sc_[g].d_x_in, l0.sh_gate_scalar, sc_[g].d_sh_gate, 2048, comp_stream_[g]);
        gemm_[g]->gemm_f32_out(sc_[g].d_x_in, l0.router_gate, sc_[g].d_router_logits, 2048, comp_stream_[g]);
        if (ple_loaded_) {
            gemm_[g]->gemm(sc_[g].d_ple_u, ple_w_[g].key_proj,   sc_[g].d_ple_k, 1024, comp_stream_[g]);
            gemm_[g]->gemm(sc_[g].d_ple_u, ple_w_[g].value_proj, sc_[g].d_ple_v, 1024, comp_stream_[g]);
        }
        Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[g]));
    }

    slots_.assign(max_slots_, {0, max_ctx_, 0});
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[MaYun V1.0.0 Qwen4-35B] Loaded 100%% Original TP=2 SP2+TP2-TBO + MoE-TETRIS-L2 + SmartPrecision(L0,1,38,39) + Certified-Q2-LM(M<=64,K<=64) + SplitG-QSA + Pinned-VRAM-Prefix + CopyWin16%s in %.2fs!\n",
           dflash2_.is_loaded() ? " + AllSlot-Batched-DFlash2-SurvivalK" : "", sec);
    fflush(stdout);
    return true;
}

void Qwen4Engine::alloc_dflash2_buffers() {
    Q4_CUDA_CHECK(cudaSetDevice(1));
    Q4_CUDA_CHECK(cudaMalloc(&d_dflash_taps_gpu1_,  (size_t)max_chunk_M_ * 10240 * 2));
    d_dflash_taps_mb_[0] = d_dflash_taps_gpu1_;
    Q4_CUDA_CHECK(cudaMalloc(&d_dflash_taps_mb_[1], (size_t)max_chunk_M_ * 10240 * 2));
    Q4_CUDA_CHECK(cudaMalloc(&d_df2_emb_gpu1_,     (size_t)MAX_SPEC_SLOTS * 8ULL * 2048 * 2));
    Q4_CUDA_CHECK(cudaMalloc(&d_df2_mask_emb_gpu1_, 2048ULL * 2));
    Q4_CUDA_CHECK(cudaMemcpy(d_df2_mask_emb_gpu1_, h_embed_w_uva_ + (size_t)DFlash2Drafter::MASK_TOKEN_ID * 2048, 2048ULL * 2, cudaMemcpyHostToDevice));
    Q4_CUDA_CHECK(cudaMalloc(&d_df2_ids_gpu1_,     8ULL * sizeof(int32_t)));
    Q4_CUDA_CHECK(cudaMalloc(&d_df2_out_gpu1_,     7ULL * sizeof(int32_t)));
    Q4_CUDA_CHECK(cudaMalloc(&d_df2_blk_gpu1_,     7ULL * 128 * sizeof(TopKCandidate)));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_df2_out_pin_,   7ULL * sizeof(int32_t), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaSetDevice(0));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_df2_xfer_pin_,  (size_t)MAX_BATCH_R * 2048 * 2, cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_bs_sids_, (size_t)MAX_SPEC_SLOTS * sizeof(int32_t), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_bs_pos0_, (size_t)MAX_SPEC_SLOTS * sizeof(int32_t), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_bs_par_,  (size_t)MAX_SPEC_SLOTS * sizeof(int32_t), cudaHostAllocPortable));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_bs_nc_,   (size_t)(2 * MAX_SPEC_SLOTS) * sizeof(int32_t), cudaHostAllocPortable));

    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        auto& sn = snap_[g];
        sn.gdn_ssm.resize(30); sn.gdn_conv.resize(30);
        sn.rec_qkv_raw.resize(30); sn.rec_qkv_conv.resize(30);
        sn.rec_a.resize(30); sn.rec_b.resize(30);
        for (int i = 0; i < 30; ++i) {
            Q4_CUDA_CHECK(cudaMalloc(&sn.gdn_ssm[i],      (size_t)MAX_SPEC_SLOTS * n_v_loc_ * 16384 * sizeof(float)));
            Q4_CUDA_CHECK(cudaMemset(sn.gdn_ssm[i], 0,    (size_t)MAX_SPEC_SLOTS * n_v_loc_ * 16384 * sizeof(float)));
            Q4_CUDA_CHECK(cudaMalloc(&sn.gdn_conv[i],     (size_t)MAX_SPEC_SLOTS * 3ULL * qkv_lin_loc_ * 2));
            Q4_CUDA_CHECK(cudaMalloc(&sn.rec_qkv_raw[i],  (size_t)MAX_BATCH_R * qkv_lin_loc_ * 2));
            Q4_CUDA_CHECK(cudaMalloc(&sn.rec_qkv_conv[i], (size_t)MAX_BATCH_R * qkv_lin_loc_ * 2));
            Q4_CUDA_CHECK(cudaMalloc(&sn.rec_a[i],        (size_t)MAX_BATCH_R * 16 * 2));
            Q4_CUDA_CHECK(cudaMalloc(&sn.rec_b[i],        (size_t)MAX_BATCH_R * 16 * 2));
        }
        Q4_CUDA_CHECK(cudaMalloc(&sn.ple_hist,  (size_t)MAX_SPEC_SLOTS * 9ULL * 8192 * 2));
        Q4_CUDA_CHECK(cudaMalloc(&sn.rec_ple_c, (size_t)MAX_BATCH_R * 8192 * 2));
        sn.k_idx_tail.resize(10); sn.rec_idx_qk.resize(10);
        for (int i = 0; i < 10; ++i) {
            Q4_CUDA_CHECK(cudaMalloc(&sn.k_idx_tail[i], (size_t)MAX_SPEC_SLOTS * 4ULL * 128 * 2));
            Q4_CUDA_CHECK(cudaMalloc(&sn.rec_idx_qk[i], (size_t)MAX_BATCH_R * 640 * 2));
        }
        Q4_CUDA_CHECK(cudaMalloc(&d_bs_sids_[g], (size_t)MAX_SPEC_SLOTS * sizeof(int32_t)));
        Q4_CUDA_CHECK(cudaMalloc(&d_bs_pos0_[g], (size_t)MAX_SPEC_SLOTS * sizeof(int32_t)));
        Q4_CUDA_CHECK(cudaMalloc(&d_bs_par_[g],  (size_t)MAX_SPEC_SLOTS * sizeof(int32_t)));
        Q4_CUDA_CHECK(cudaMalloc(&d_bs_nc_[g],   (size_t)MAX_SPEC_SLOTS * sizeof(int32_t)));
    }
}

// MaYun V1.0.0 Unified All-Slot Ping-Pong GDN SSM Sync: only copies when exiting speculative mode on parity==1!
void Qwen4Engine::sync_slot_ssm_to_primary(int slot_id) {
    if (slot_id < 0 || slot_id >= MAX_SPEC_SLOTS) return;
    if (slot_ssm_parity_[slot_id] == 0) return;
    size_t ssm_off = (size_t)slot_id * n_v_loc_ * 16384;
    size_t ssm_bytes = (size_t)n_v_loc_ * 16384 * sizeof(float);
    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        for (int i = 0; i < 30; ++i) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                kv_[g].gdn_ssm[i] + ssm_off, snap_[g].gdn_ssm[i] + ssm_off,
                ssm_bytes, cudaMemcpyDeviceToDevice, comp_stream_[g]
            ));
        }
    }
    slot_ssm_parity_[slot_id] = 0;
}

// MaYun V1.0.0 Zero-SSM-Copy Tiny Snapshot (ONLY <0.9 MiB conv/ple/idx_tail; GDN SSM 31.45 MiB is Ping-Ponged!)
void Qwen4Engine::snapshot_slot0_state(int slot_id) {
    if (slot_id < 0 || slot_id >= MAX_SPEC_SLOTS) return;
    auto rec_gpu = [&](int g, int sid, cudaStream_t st) {
        auto& sn = snap_[g];
        size_t conv_off = (size_t)sid * 3ULL * qkv_lin_loc_;
        for (int i = 0; i < 30; ++i) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(sn.gdn_conv[i] + conv_off, kv_[g].gdn_conv[i] + conv_off, 3ULL * qkv_lin_loc_ * 2, cudaMemcpyDeviceToDevice, st));
        }
        size_t ple_off = (size_t)sid * 9ULL * 8192;
        Q4_CUDA_CHECK(cudaMemcpyAsync(sn.ple_hist + ple_off, kv_[g].ple_hist + ple_off, 9ULL * 8192 * 2, cudaMemcpyDeviceToDevice, st));
        size_t tail_off = (size_t)sid * 4ULL * 128;
        for (int i = 0; i < 10; ++i) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(sn.k_idx_tail[i] + tail_off, kv_[g].k_idx_tail[i] + tail_off, 4ULL * 128 * 2, cudaMemcpyDeviceToDevice, st));
        }
    };
    if (slot_id != 0) {
        for (int g = 0; g < 2; ++g) { Q4_CUDA_CHECK(cudaSetDevice(g)); rec_gpu(g, slot_id, comp_stream_[g]); }
        return;
    }
    if (snap_graph_[0] && snap_graph_[1]) {
        for (int g = 0; g < 2; ++g) {
            Q4_CUDA_CHECK(cudaSetDevice(g));
            Q4_CUDA_CHECK(cudaGraphLaunch(snap_graph_[g], comp_stream_[g]));
        }
        return;
    }
    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        cudaGraph_t gr;
        Q4_CUDA_CHECK(cudaStreamBeginCapture(comp_stream_[g], cudaStreamCaptureModeRelaxed));
        rec_gpu(g, 0, comp_stream_[g]);
        Q4_CUDA_CHECK(cudaStreamEndCapture(comp_stream_[g], &gr));
        Q4_CUDA_CHECK(cudaGraphInstantiate(&snap_graph_[g], gr, nullptr, nullptr, 0));
        cudaGraphDestroy(gr);
        Q4_CUDA_CHECK(cudaGraphLaunch(snap_graph_[g], comp_stream_[g]));
    }
}

// MaYun V1.0.0 Ping-Pong Direct-Replay Rollback (ZERO 31.45 MiB GDN SSM memcpy, CopyWin n_commit 1..15, any slot 0..7!)
void Qwen4Engine::rollback_slot0_state(int n_commit, int src_parity, int slot_id) {
    if (slot_id < 0 || slot_id >= MAX_SPEC_SLOTS) return;
    auto rec_gpu = [&](int g, int sid, cudaStream_t st) {
        auto& sn = snap_[g]; auto& sc = sc_[g];
        size_t ple_off  = (size_t)sid * 9ULL * 8192;
        size_t conv_off = (size_t)sid * 3ULL * qkv_lin_loc_;
        size_t ssm_off  = (size_t)sid * n_v_loc_ * 16384;
        size_t tail_off = (size_t)sid * 4ULL * 128;
        Q4_CUDA_CHECK(cudaMemcpyAsync(kv_[g].ple_hist + ple_off, sn.ple_hist + ple_off, 9ULL * 8192 * 2, cudaMemcpyDeviceToDevice, st));
        if (ple_loaded_) launch_advance_ple_hist(sn.rec_ple_c, kv_[g].ple_hist + ple_off, n_commit, 8192, st);

        int lin_i = 0, full_i = 0;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto& lw = layers_[g][l];
            if (!lw.is_full) {
                Q4_CUDA_CHECK(cudaMemcpyAsync(kv_[g].gdn_conv[lin_i] + conv_off, sn.gdn_conv[lin_i] + conv_off, 3ULL * qkv_lin_loc_ * 2, cudaMemcpyDeviceToDevice, st));
                launch_advance_gdn_conv_state(sn.rec_qkv_raw[lin_i], kv_[g].gdn_conv[lin_i] + conv_off, n_commit, qkv_lin_loc_, st);
                const float* ssm_src = (src_parity == 0) ? (kv_[g].gdn_ssm[lin_i] + ssm_off) : (sn.gdn_ssm[lin_i] + ssm_off);
                float*       ssm_dst = (src_parity == 0) ? (sn.gdn_ssm[lin_i] + ssm_off)     : (kv_[g].gdn_ssm[lin_i] + ssm_off);
                launch_gdn_recurrent_single_seq_pingpong(
                    sn.rec_qkv_conv[lin_i], sn.rec_a[lin_i], sn.rec_b[lin_i],
                    lw.lin.A_log, lw.lin.dt_bias, ssm_src, ssm_dst, nullptr,
                    n_commit, n_k_loc_, n_v_loc_, 128, st
                );
                ++lin_i;
            } else {
                Q4_CUDA_CHECK(cudaMemcpyAsync(kv_[g].k_idx_tail[full_i] + tail_off, sn.k_idx_tail[full_i] + tail_off, 4ULL * 128 * 2, cudaMemcpyDeviceToDevice, st));
                launch_qsa_indexer_update_single_seq(
                    sn.rec_idx_qk[full_i], lw.full.idx_q_ln, lw.full.idx_k_ln,
                    sc.d_pos, sc.d_kv_write, sc.d_idx_q, kv_[g].k_idx_tail[full_i] + tail_off,
                    kv_[g].k_idx_blk[full_i], kv_[g].k_idx_blk_uva[full_i],
                    kv_[g].gpu_cap >> 2, n_commit, cfg_.rope_dim, cfg_.rms_norm_eps, cfg_.rope_theta, qk_norm_offset_, st,
                    active_mrope_[g] ? sc.d_mrope_pos : nullptr
                );
                ++full_i;
            }
        }
    };
    bool use_rb_graph = (slot_id == 0) && !active_mrope_[0] && (n_commit >= 1 && n_commit <= 15);
    if (use_rb_graph && rb_graph_[0][src_parity][n_commit] && rb_graph_[1][src_parity][n_commit]) {
        for (int g = 0; g < 2; ++g) {
            Q4_CUDA_CHECK(cudaSetDevice(g));
            Q4_CUDA_CHECK(cudaGraphLaunch(rb_graph_[g][src_parity][n_commit], comp_stream_[g]));
        }
        return;
    }
    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        if (use_rb_graph) {
            cudaGraph_t gr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(comp_stream_[g], cudaStreamCaptureModeRelaxed));
            rec_gpu(g, 0, comp_stream_[g]);
            Q4_CUDA_CHECK(cudaStreamEndCapture(comp_stream_[g], &gr));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&rb_graph_[g][src_parity][n_commit], gr, nullptr, nullptr, 0));
            cudaGraphDestroy(gr);
            Q4_CUDA_CHECK(cudaGraphLaunch(rb_graph_[g][src_parity][n_commit], comp_stream_[g]));
        } else {
            rec_gpu(g, slot_id, comp_stream_[g]);
        }
    }
}

void Qwen4Engine::dflash2_draft_7(int32_t anchor_tok, int ctx_len, int32_t* out_draft_7, int draft_k, int slot_id, int* out_rec_k, float temperature) {
    int dk = std::max(1, std::min(7, draft_k));
    // MaYun V1.0.0: All-Slot DFlash2 + Top-2 Logit-Margin Survival-Probability Dynamic Verify-K!
    Q4_CUDA_CHECK(cudaSetDevice(1));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_df2_ids_gpu1_, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[1]));
    launch_embed_dflash_block8(d_df2_ids_gpu1_, h_embed_w_uva_, d_df2_mask_emb_gpu1_, d_df2_emb_gpu1_, cfg_.hidden_size, comp_stream_[1]);
    dflash2_.draft_forward(d_df2_emb_gpu1_, ctx_len, comp_stream_[1], slot_id);
    const __nv_bfloat16* h_pos1_7_gpu1 = dflash2_.final_hidden() + 2048;

    if (use_local_df2_q4_ && dflash2_.sel_mode_ == 0 && df2_lm_q4_gpu1_.w != nullptr) {
        launch_lm_head_q4_argmax_248k(h_pos1_7_gpu1, df2_lm_q4_gpu1_, d_df2_blk_gpu1_, d_df2_out_gpu1_, dk, comp_stream_[1]);
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_df2_out_pin_, d_df2_out_gpu1_, (size_t)dk * sizeof(int32_t), cudaMemcpyDeviceToHost, comp_stream_[1]));
        Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[1]));
        for (int t = 0; t < dk; ++t) out_draft_7[t] = h_df2_out_pin_[t];
        if (out_rec_k) *out_rec_k = dk;
        return;
    }

    int draft_topk = (dflash2_.sel_mode_ == 0) ? 2 : 16;
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_df2_xfer_pin_, h_pos1_7_gpu1, (size_t)dk * 2048 * 2, cudaMemcpyDeviceToHost, comp_stream_[1]));
    Q4_CUDA_CHECK(cudaEventRecord(ev_d2h_[0][1], comp_stream_[1]));
    launch_lm_head_q2_bf16_2stage(h_pos1_7_gpu1, lm_head_q2_[1], lm_head_w_[1], sc_[1].d_lm_cand_ids, sc_[1].d_lm_cand_sc, sc_[1].d_lm_final, dk, draft_topk, comp_stream_[1]);
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_lm_final_[1], sc_[1].d_lm_final, (size_t)dk * draft_topk * sizeof(TopKCandidate), cudaMemcpyDeviceToHost, comp_stream_[1]));
    Q4_CUDA_CHECK(cudaSetDevice(0));
    Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[0], ev_d2h_[0][1], 0));
    Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[0].d_x_in, h_df2_xfer_pin_, (size_t)dk * 2048 * 2, cudaMemcpyHostToDevice, comp_stream_[0]));
    launch_lm_head_q2_bf16_2stage(sc_[0].d_x_in, lm_head_q2_[0], lm_head_w_[0], sc_[0].d_lm_cand_ids, sc_[0].d_lm_cand_sc, sc_[0].d_lm_final, dk, draft_topk, comp_stream_[0]);
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_lm_final_[0], sc_[0].d_lm_final, (size_t)dk * draft_topk * sizeof(TopKCandidate), cudaMemcpyDeviceToHost, comp_stream_[0]));
    Q4_CUDA_CHECK(cudaSetDevice(0)); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[0]));
    Q4_CUDA_CHECK(cudaSetDevice(1)); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[1]));
    auto topk_m = merge_tp2_topk(dk, draft_topk);
    if (dflash2_.sel_mode_ == 0 || dk < 7) {
        for (int t = 0; t < dk; ++t) out_draft_7[t] = topk_m[(size_t)t * draft_topk].token_id;
    } else {
        dflash2_.select_candidates(anchor_tok, topk_m.data(), out_draft_7, comp_stream_[1]);
    }
    if (out_rec_k) {
        if (temperature <= 1e-5f) {
            // Greedy T=0: rank-1 match rate stays high even at small logit margins, and smallM(M=8 vs M=5)
            // differs by <1ms; always verify full draft_k=7 on greedy unless EMA collapses!
            *out_rec_k = dk;
        } else {
            // MaYun V1.0.0 Per-Position Survival-Probability Cutoff for T>0 sampling: truncates verify M in {3, 5, 8}!
            float inv_t = 1.0f / std::max(temperature, 0.7f);
            float surv = 1.0f, s2 = 0.0f, s4 = 0.0f;
            for (int t = 0; t < dk; ++t) {
                const auto& c0 = topk_m[(size_t)t * draft_topk + 0];
                const auto& c1 = topk_m[(size_t)t * draft_topk + 1];
                float margin = std::max(0.0f, c0.logit - c1.logit);
                float pt = std::tanh(margin * 0.5f * inv_t);
                surv *= pt;
                if (t == 1) s2 = surv;
                if (t == 3) s4 = surv;
            }
            float thr4 = 0.24f;
            float thr2 = 0.24f;
            if (dk >= 7 && s4 >= thr4) *out_rec_k = 7;
            else if (dk >= 4 && s2 >= thr2) *out_rec_k = 4;
            else *out_rec_k = std::min(dk, 2);
        }
    }
}

std::vector<TopKCandidate> Qwen4Engine::verify_k_single_seq(
    int slot_id, const std::vector<int32_t>& tokens, int M, int start_pos, int topk,
    const std::vector<int32_t>* full_history_for_ple, int ssm_parity
) {
    int kv_base = slots_[slot_id].kv_base;
    if (ple_loaded_) {
        if (full_history_for_ple && (int)full_history_for_ple->size() >= start_pos + M) {
            gather_ple_embeddings_host(*full_history_for_ple, start_pos, M);
        } else {
            gather_ple_embeddings_host(tokens, 0, M);
        }
    }
    int rdelta = slots_[slot_id].rope_delta;
    bool has_mrope = (rdelta != 0);
    for (int m = 0; m < M; ++m) {
        h_meta_toks_[m] = tokens[m]; h_meta_pos_[m] = start_pos + m; h_meta_kvw_[m] = kv_base + start_pos + m;
        if (has_mrope) {
            int rp = start_pos + m + rdelta;
            h_meta_mrope_[m * 3 + 0] = rp; h_meta_mrope_[m * 3 + 1] = rp; h_meta_mrope_[m * 3 + 2] = rp;
        }
    }
    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        active_mrope_[g] = has_mrope;
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_[g], h_meta_toks_, M * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
        Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_pos, h_meta_pos_, M * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
        if (has_mrope) Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_mrope_pos, h_meta_mrope_, M * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
        Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_kv_write, h_meta_kvw_, M * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
        if (ple_loaded_) Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_ple_emb, h_ple_gather_pin_[0][0], (size_t)M * 2048, cudaMemcpyHostToDevice, comp_stream_[g]));
    }

    // Lockstep CUDA Graph capture for M=5 & M=8 DFlash2 Ping-Pong Verify (parity bit baked into gkey!)
    uint64_t gkey = (2ULL << 60) | (has_mrope ? (1ULL << 59) : 0ULL) | ((uint64_t)(ssm_parity & 1) << 58)
                  | ((uint64_t)slot_id << 32) | ((uint64_t)M << 16) | ((uint64_t)topk << 4) | 3ULL;
    if (start_pos > 0 && graph_cache_[0].count(gkey) && graph_cache_[1].count(gkey)) {
        cudaGraphExec_t e0 = graph_cache_[0][gkey], e1 = graph_cache_[1][gkey];
        Q4_CUDA_CHECK(cudaSetDevice(0)); Q4_CUDA_CHECK(cudaGraphLaunch(e0, comp_stream_[0]));
        Q4_CUDA_CHECK(cudaSetDevice(1)); Q4_CUDA_CHECK(cudaGraphLaunch(e1, comp_stream_[1]));
        Q4_CUDA_CHECK(cudaSetDevice(0)); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[0]));
        Q4_CUDA_CHECK(cudaSetDevice(1)); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[1]));
    } else {
        run_tp2(
            [&]{ run_forward_single_seq_uva_gpu(0, slot_id, M, start_pos, topk, true, false, comp_stream_[0], ssm_parity); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[0])); },
            [&]{ run_forward_single_seq_uva_gpu(1, slot_id, M, start_pos, topk, true, true,  comp_stream_[1], ssm_parity); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[1])); }
        );
        if (start_pos > 0) {
            for (int g = 0; g < 2; ++g) {
                Q4_CUDA_CHECK(cudaSetDevice(g));
                cudaGraph_t gr;
                Q4_CUDA_CHECK(cudaStreamBeginCapture(comp_stream_[g], cudaStreamCaptureModeRelaxed));
                run_forward_single_seq_uva_gpu(g, slot_id, M, 1, topk, true, (g == 1), comp_stream_[g], ssm_parity);
                Q4_CUDA_CHECK(cudaStreamEndCapture(comp_stream_[g], &gr));
                cudaGraphExec_t ex;
                Q4_CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
                cudaGraphDestroy(gr);
                graph_cache_[g][gkey] = ex;
            }
        }
    }
    return merge_tp2_topk(M, topk);
}

void Qwen4Engine::configure_slot(int slot_id, int kv_base, int kv_cap) {
    if (slot_id < 0 || slot_id >= max_slots_) return;
    if (slots_[slot_id].kv_base != kv_base) {
        // MaYun V1.0.0: Invalidate single-seq / verify8 CUDA Graphs baked with stale kv_base for this slot!
        bool synced = false;
        for (int g = 0; g < 2; ++g) {
            for (auto it = graph_cache_[g].begin(); it != graph_cache_[g].end(); ) {
                uint64_t k = it->first;
                uint64_t typ = k & 0xFULL;
                int k_slot = (int)((k >> 32) & 0xFFFFULL);
                if ((typ == 1ULL || typ == 3ULL) && k_slot == slot_id) {
                    if (!synced) {
                        for (int dg = 0; dg < 2; ++dg) {
                            Q4_CUDA_CHECK(cudaSetDevice(dg));
                            Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[dg]));
                        }
                        synced = true;
                    }
                    Q4_CUDA_CHECK(cudaSetDevice(g));
                    cudaGraphExecDestroy(it->second);
                    it = graph_cache_[g].erase(it);
                } else {
                    ++it;
                }
            }
        }
    }
    slots_[slot_id].kv_base = kv_base;
    slots_[slot_id].kv_cap  = kv_cap;
    slots_[slot_id].seq_len = 0;
    slots_[slot_id].rope_delta = 0;
}

void Qwen4Engine::reset_slot_state(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots_) return;
    if (slot_id < MAX_SPEC_SLOTS) slot_ssm_parity_[slot_id] = 0;
    if (slot_id < DFlash2Drafter::MAX_DF2_SLOTS && dflash2_.is_loaded()) dflash2_.reset(slot_id);
    slots_[slot_id].rope_delta = 0;
    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        for (int i = 0; i < 30; ++i) {
            Q4_CUDA_CHECK(cudaMemsetAsync(kv_[g].gdn_ssm[i] + (size_t)slot_id * n_v_loc_ * 16384, 0, (size_t)n_v_loc_ * 16384 * sizeof(float), comp_stream_[g]));
            Q4_CUDA_CHECK(cudaMemsetAsync(kv_[g].gdn_conv[i] + (size_t)slot_id * 3 * qkv_lin_loc_, 0, (size_t)3 * qkv_lin_loc_ * 2, comp_stream_[g]));
        }
        for (int i = 0; i < 10; ++i) {
            Q4_CUDA_CHECK(cudaMemsetAsync(kv_[g].k_idx_tail[i] + (size_t)slot_id * 4 * 128, 0, (size_t)4 * 128 * 2, comp_stream_[g]));
        }
        Q4_CUDA_CHECK(cudaMemsetAsync(kv_[g].ple_hist + (size_t)slot_id * 9 * 8192, 0, (size_t)9 * 8192 * 2, comp_stream_[g]));
    }
}

void Qwen4Engine::allreduce_dma_bf16(int M) {
    // Double-Buffered Cross-Device cudaEvent Pipelined AllReduce — ZERO CPU cudaStreamSynchronize!
    int elems = M * cfg_.hidden_size;
    size_t bytes = (size_t)elems * 2;
    int p = dma_ar_step_ & 1;
    bool wait_prev = (dma_ar_step_ >= 2);
    ++dma_ar_step_;

    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        if (wait_prev) Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[g], ev_h2d_[p][1 - g], 0));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_dma_buf_[p][g], sc_[g].d_y_out, bytes, cudaMemcpyDeviceToHost, comp_stream_[g]));
        Q4_CUDA_CHECK(cudaEventRecord(ev_d2h_[p][g], comp_stream_[g]));
    }
    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[g], ev_d2h_[p][1 - g], 0));
        Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_dma_tmp, h_dma_buf_[p][1 - g], bytes, cudaMemcpyHostToDevice, comp_stream_[g]));
        Q4_CUDA_CHECK(cudaEventRecord(ev_h2d_[p][g], comp_stream_[g]));
        launch_add_bf16(sc_[g].d_y_out, sc_[g].d_dma_tmp, elems, comp_stream_[g]);
    }
}

void Qwen4Engine::bind_mb(int gpu, int mb) {
    auto& sc = sc_[gpu];
    auto& tb = tbo_[gpu];
    sc.d_hc_state = tb.hc_state[mb];
    sc.d_hc_inj   = tb.hc_inj[mb];
    sc.d_y_out    = tb.y_out[mb];
    sc.d_dma_tmp  = tb.dma_tmp[mb];
    sc.d_ple_emb  = tb.ple_emb[mb];
    sc.d_pos       = tb.pos[mb];
    sc.d_mrope_pos = tb.mrope_pos[mb];
    sc.d_kv_write  = tb.kv_write[mb];
    if (gpu == 1 && d_dflash_taps_mb_[mb]) d_dflash_taps_gpu1_ = d_dflash_taps_mb_[mb];
}

void Qwen4Engine::allreduce_tbo_mb(int mb, int M, bool wait_prev_peer) {
    // MaYun V1.0.0 2-Stream Full-Duplex Per-Row FP8 Wire TBO DMA (5.16 GB/s/dir/GPU = 1.48x faster PCIe!)
    static bool use_fp8_tbo = !(getenv("MAYUN_FP8_TBO") != nullptr && atoi(getenv("MAYUN_FP8_TBO")) == 0);
    size_t bytes = use_fp8_tbo ? ((size_t)M * 2064) : ((size_t)M * cfg_.hidden_size * 2);
    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(comm_stream_[g], ev_comp_ready_[mb][g], 0));
        if (wait_prev_peer) Q4_CUDA_CHECK(cudaStreamWaitEvent(comm_stream_[g], ev_h2d_[mb][1 - g], 0));
        const void* src = use_fp8_tbo ? (const void*)tbo_[g].wire_out[mb] : (const void*)tbo_[g].y_out[mb];
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_dma_buf_[mb][g], src, bytes, cudaMemcpyDeviceToHost, comm_stream_[g]));
        Q4_CUDA_CHECK(cudaEventRecord(ev_d2h_[mb][g], comm_stream_[g]));
    }
    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(h2d_stream_[g], ev_d2h_[mb][1 - g], 0));
        void* dst = use_fp8_tbo ? (void*)tbo_[g].wire_in[mb] : (void*)tbo_[g].dma_tmp[mb];
        Q4_CUDA_CHECK(cudaMemcpyAsync(dst, h_dma_buf_[mb][1 - g], bytes, cudaMemcpyHostToDevice, h2d_stream_[g]));
        Q4_CUDA_CHECK(cudaEventRecord(ev_h2d_[mb][g], h2d_stream_[g]));
        Q4_CUDA_CHECK(cudaEventRecord(ev_ar_done_[mb][g], h2d_stream_[g]));
    }
}

void Qwen4Engine::comm_tbo_half_mb(int mb, int M_half, bool is_ag, bool wait_prev_peer) {
    // MaYun V1.0.0 SP2+TP2 Half-Size Full-Duplex FP8 Wire Exchange (RS uses [0..M_half), AG uses [M_half..2*M_half)!)
    size_t bytes = (size_t)M_half * 2064;
    size_t off   = is_ag ? bytes : 0;
    int es = is_ag ? (2 + mb) : mb;
    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(comm_stream_[g], ev_comp_ready_[es][g], 0));
        if (wait_prev_peer) Q4_CUDA_CHECK(cudaStreamWaitEvent(comm_stream_[g], ev_h2d_[es][1 - g], 0));
        const uint8_t* src = tbo_[g].wire_out[mb] + off;
        uint8_t* hbuf = reinterpret_cast<uint8_t*>(h_dma_buf_[mb][g]) + off;
        Q4_CUDA_CHECK(cudaMemcpyAsync(hbuf, src, bytes, cudaMemcpyDeviceToHost, comm_stream_[g]));
        Q4_CUDA_CHECK(cudaEventRecord(ev_d2h_[es][g], comm_stream_[g]));
    }
    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(h2d_stream_[g], ev_d2h_[es][1 - g], 0));
        const uint8_t* hbuf = reinterpret_cast<const uint8_t*>(h_dma_buf_[mb][1 - g]) + off;
        uint8_t* dst = tbo_[g].wire_in[mb] + off;
        Q4_CUDA_CHECK(cudaMemcpyAsync(dst, hbuf, bytes, cudaMemcpyHostToDevice, h2d_stream_[g]));
        Q4_CUDA_CHECK(cudaEventRecord(ev_h2d_[es][g], h2d_stream_[g]));
        Q4_CUDA_CHECK(cudaEventRecord(ev_ar_done_[es][g], h2d_stream_[g]));
    }
}

void Qwen4Engine::run_hc_read_gpu(int gpu, const HCWeights& hc, int M, cudaStream_t stream, __nv_bfloat16* x_in_out, bool hc_already_normed, bool prefill_norm_done) {
    auto& sc = sc_[gpu];
    auto& gemm = *gemm_[gpu];
    int H = cfg_.hidden_size;
    __nv_bfloat16* x_dst = (x_in_out != nullptr) ? x_in_out : sc.d_x_in;
    if (M >= 16 && H == 2048 && hc.down.N == 256 && hc.up.K == 256) {
        // MaYun V1.0.0 / v15.2 Fused Prefill HC FP8 Pipeline (saves 14.7+ GB DRAM traffic per 2048 tokens!)
        int M_pad = (M + 15) & ~15;
        uint8_t* d_norm_fp8 = reinterpret_cast<uint8_t*>(sc.d_hc_normed);
        float*   d_norm_sc  = reinterpret_cast<float*>(d_norm_fp8 + (size_t)M_pad * 8192);
        if (!prefill_norm_done) {
            launch_hc_norm_quant_inject_fp8(
                sc.d_hc_state, hc.hc_norm, hc.inject.data,
                d_norm_fp8, d_norm_sc, sc.d_hc_inj,
                M, cfg_.rms_norm_eps, hc_norm_offset_, hc_input_scale_, hc_full_norm_, stream
            );
        }
        gemm.gemm_fp8_prequant_raw(d_norm_fp8, hc.down, sc.d_hc_low, M, stream);
        launch_hc_low_scale_silu_quant_fp8(
            sc.d_hc_low, d_norm_sc, hc.down.row_scale,
            gemm.act_fp8_buf(), gemm.act_scale_buf(), M, 256, hc_input_scale_ * (448.0f * 448.0f), stream
        );
        gemm.gemm_fp8_prequant_raw(gemm.act_fp8_buf(), hc.up, sc.d_hc_up, M, stream);
        launch_hc_scale_gate_collapse_fp8(
            d_norm_fp8, d_norm_sc, sc.d_hc_up, gemm.act_scale_buf(), hc.up.row_scale,
            x_dst, M, hc_collapse_scale_, 448.0f * 448.0f, stream
        );
        return;
    }
    int hc_ng = hc_full_norm_ ? 1 : 4;
    int hc_gd = hc_full_norm_ ? (4 * H) : H;
    if (!hc_already_normed) {
        launch_grouped_rmsnorm_bf16(sc.d_hc_state, hc.hc_norm, sc.d_hc_normed, M, hc_ng, hc_gd, cfg_.rms_norm_eps, hc_norm_offset_, stream);
    }
    if (M >= 1 && M <= 8 && H == 2048 && hc.down.N == 256 && hc.up.K == 256) {
        launch_hc_down_silu_smallM_fp8(sc.d_hc_normed, hc.down, sc.d_hc_low, M, hc_input_scale_, stream);
        launch_hc_up_collapse_smallM_fp8(sc.d_hc_low, hc.up, sc.d_hc_normed, x_dst, M, hc_collapse_scale_, stream);
    } else {
        gemm.gemm_fp8(sc.d_hc_normed, hc.down, sc.d_hc_low, M, stream, 0.0f, hc_input_scale_);
        launch_silu_inplace_bf16(sc.d_hc_low, M * cfg_.hc_lowrank, stream);
        gemm.gemm_fp8(sc.d_hc_low, hc.up, sc.d_hc_up, M, stream);
        launch_hc_gate_collapse_bf16(sc.d_hc_normed, sc.d_hc_up, x_dst, M, H, hc_collapse_scale_, stream);
    }
    if (hc.inject.data) {
        gemm.gemm(sc.d_hc_normed, hc.inject, sc.d_hc_inj, M, stream, 0.0f, hc_input_scale_);
    }
}

void Qwen4Engine::run_mlp_moe_gpu(int gpu, const LayerWeights& lw, int M, bool use_grouped_tc, bool use_uva, cudaStream_t stream, bool skip_hc, bool hc_already_normed, const __nv_bfloat16* next_hc_norm, bool exact_act_bf16) {
    Q4_CUDA_CHECK(cudaSetDevice(gpu));
    auto& sc = sc_[gpu];
    auto& gemm = *gemm_[gpu];
    int H = cfg_.hidden_size;
    if (!skip_hc) run_hc_read_gpu(gpu, lw.mlp_hc, M, stream, nullptr, hc_already_normed);

    // Full-36-SM BF16 Router GEMV/TC + Exact Softmax Top-8 (saturates all 36 SMs at M=1..2048!)
    gemm.gemm_f32_out(sc.d_x_in, lw.router_gate, sc.d_router_logits, M, stream);
    launch_moe_router_topk8(sc.d_router_logits, sc.d_exp_ids, sc.d_exp_w, M, cfg_.num_experts, true, stream);

    if (M > 8 && sh_I_loc_ == 256) {
        // MaYun V1.0.0 Fused Shared-MLP Scale+SwiGLU+FP8-Quant & Scale+Sigmoid (0 intermediate scale/quant DRAM!)
        gemm.quantize_act_fp8(sc.d_x_in, M, H, stream);
        gemm.gemm_fp8_prequant_raw(gemm.act_fp8_buf(), lw.sh_gate_up, sc.d_sh_gu, M, stream);
        launch_shared_scale_swiglu_quant_fp8(
            sc.d_sh_gu, gemm.act_scale_buf(), lw.sh_gate_up.row_scale,
            gemm.act_fp8_buf(), gemm.act_scale_buf(), M, sh_I_loc_, 448.0f * 448.0f, stream
        );
        gemm.gemm_fp8_prequant_raw(gemm.act_fp8_buf(), lw.sh_down, sc.d_sh_out, M, stream);
        gemm.gemm(sc.d_x_in, lw.sh_gate_scalar, sc.d_sh_gate, M, stream);
        launch_scale_sigmoid_bf16_scaled(
            sc.d_sh_out, sc.d_sh_gate, gemm.act_scale_buf(), lw.sh_down.row_scale,
            M, H, 448.0f * 448.0f, stream
        );
    } else if (M >= 1 && M <= 3 && H == 2048 && sh_I_loc_ == 256) {
        // MaYun V1.0.0 Fused M=1..3 Shared-MLP: GateUp+SwiGLU & Down*Sigmoid(gate) (-80 launches, 0 d_sh_gu DRAM!)
        launch_shared_gu_swiglu_smallM_fp8(sc.d_x_in, lw.sh_gate_up, sc.d_sh_act, M, stream);
        gemm.gemm(sc.d_x_in, lw.sh_gate_scalar, sc.d_sh_gate, M, stream);
        launch_shared_down_sigmoid_smallM_fp8(sc.d_sh_act, lw.sh_down, sc.d_sh_gate, sc.d_sh_out, M, stream);
    } else {
        // M=4..8 uses Blackwell Split-K FP8 Tensor Cores (fp8_w8a16_tc_splitk_u4) + Fused Down*Sigmoid!
        gemm.gemm_fp8(sc.d_x_in, lw.sh_gate_up, sc.d_sh_gu, M, stream);
        launch_shared_swiglu_bf16(sc.d_sh_gu, sc.d_sh_act, M, sh_I_loc_, stream);
        gemm.gemm_fp8(sc.d_sh_act, lw.sh_down, sc.d_sh_out, M, stream);
        gemm.gemm(sc.d_x_in, lw.sh_gate_scalar, sc.d_sh_gate, M, stream);
        launch_scale_sigmoid_bf16(sc.d_sh_out, sc.d_sh_gate, M, H, stream);
    }

    if (use_grouped_tc) {
        run_moe_prefill_tc_gpu(gpu, lw, M, stream, exact_act_bf16);
    } else {
        launch_moe_nvfp4_gate_up_swiglu(sc.d_x_in, lw.moe, sc.d_exp_ids, sc.d_moe_act, M, H, moe_I_loc_, cfg_.top_k, stream);
        launch_moe_nvfp4_down_reduce(sc.d_moe_act, lw.moe, sc.d_exp_ids, sc.d_exp_w, sc.d_sh_out, sc.d_y_out, M, H, moe_I_loc_, cfg_.top_k, stream);
    }
    if (use_uva) {
        bool fp8_wire = (use_uva_fp8_ar_ && M >= 4);
        launch_uva_allreduce_hc_inject_rmsnorm(
            sc.d_hc_state, sc.d_y_out, sc.d_hc_inj,
            (!hc_full_norm_ ? next_hc_norm : nullptr), sc.d_hc_normed,
            h_ar_buf_[gpu], h_ar_buf_[1 - gpu], h_ar_flag_[gpu], h_ar_flag_[1 - gpu], d_ar_step_[gpu],
            M, H, hc_inject_scale_, cfg_.rms_norm_eps, hc_norm_offset_, fp8_wire, stream
        );
    }
}

static inline int dflash_tap_idx_for_layer(int l) {
    if (l == 19) return 0;
    if (l == 23) return 1;
    if (l == 27) return 2;
    if (l == 31) return 3;
    if (l == 35) return 4;
    return -1;
}

void Qwen4Engine::run_layer_single_seq_gpu(
    int gpu, int l, int lin_i, int full_i, int slot_id, int M, int start_pos, bool use_uva, bool record_verify, bool capture_taps, cudaStream_t stream, bool skip_hc_and_ple, int qsa_sp2_phase, bool hc_already_normed, int pingpong_parity
) {
    Q4_CUDA_CHECK(cudaSetDevice(gpu));
    const auto& lw = layers_[gpu][l];
    auto& sc = sc_[gpu];
    auto& gemm = *gemm_[gpu];
    int H = cfg_.hidden_size;

    // Fast path: SP2 QSA phase 2 (after 1 MB uint16 Top-512 index exchange!)
    if (qsa_sp2_phase == 2 && lw.is_full) {
        launch_qsa_flash_attn_tc_single_seq(
            sc.d_q_full, sc.d_gate_full,
            kv_[gpu].k_cache[full_i], kv_[gpu].v_cache[full_i],
            kv_[gpu].k_scale[full_i], kv_[gpu].v_scale[full_i],
            kv_[gpu].k_uva[full_i], kv_[gpu].v_uva[full_i],
            kv_[gpu].k_scale_uva[full_i], kv_[gpu].v_scale_uva[full_i],
            sc.d_idx_sel, sc.d_pos, sc.d_attn_o, M, start_pos, slots_[slot_id].kv_base, kv_[gpu].gpu_cap,
            nqh_full_loc_, cfg_.head_dim, stream
        );
        gemm.gemm_fp8(sc.d_attn_o, lw.full.o_proj, sc.d_y_out, M, stream);
        return;
    }

    // 0. PLE Injection at Layer 1 (ple_layer_ids: [2], BEFORE Attention Hyper-Connection!)
    if (!skip_hc_and_ple && l == cfg_.ple_layer_idx && ple_loaded_) {
        const auto& pw = ple_w_[gpu];
        launch_dequant_ple_fp8_to_bf16(reinterpret_cast<const uint8_t*>(sc.d_ple_emb), sc.d_ple_u, M * 2048, ple_weight_scale_, stream);
        gemm.gemm(sc.d_ple_u, pw.key_proj, sc.d_ple_k, M, stream);
        gemm.gemm(sc.d_ple_u, pw.value_proj, sc.d_ple_v, M, stream);
        launch_grouped_rmsnorm_bf16(sc.d_ple_k, pw.norm_key, sc.d_ple_kn, M, 4, H, cfg_.rms_norm_eps, ple_norm_offset_, stream);
        launch_grouped_rmsnorm_bf16(sc.d_hc_state, pw.norm_query, sc.d_ple_qn, M, 4, H, cfg_.rms_norm_eps, ple_norm_offset_, stream);
        launch_ple_gate_conv_inject(
            sc.d_hc_state, sc.d_ple_kn, sc.d_ple_qn, sc.d_ple_v,
            pw.norm_conv, pw.conv1d_w, kv_[gpu].ple_hist + (size_t)slot_id * 9 * 8192,
            sc.d_ple_u, sc.d_ple_c, M, H, cfg_.rms_norm_eps, ple_norm_offset_, start_pos, stream
        );
        if (record_verify && M <= MAX_SPEC_M) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(snap_[gpu].rec_ple_c, sc.d_ple_c, (size_t)M * 8192 * 2, cudaMemcpyDeviceToDevice, stream));
        }
    }

    // 1. Attention Hyper-Connection Read (Single Source of Truth)
    if (!skip_hc_and_ple) run_hc_read_gpu(gpu, lw.attn_hc, M, stream, nullptr, hc_already_normed);

    if (capture_taps && gpu == 1 && (dflash_tap_mode_ == 3 || dflash_tap_mode_ == 4)) {
        int ti = dflash_tap_idx_for_layer(dflash_tap_mode_ == 3 ? (l - 1) : l);
        if (ti >= 0) launch_tap_hc_state(sc.d_hc_state, sc.d_x_in, d_dflash_taps_gpu1_, M, H, ti, 3, stream);
    }

    // 2. Sub-layer: Gated DeltaNet (30L) OR QSA Full Attention (10L)
    if (!lw.is_full) {
        bool fused_gdn_scale = (M > 8 && !record_verify);
        if (fused_gdn_scale) {
            gemm.quantize_act_fp8(sc.d_x_in, M, H, stream);
            gemm.gemm_fp8_prequant_raw(gemm.act_fp8_buf(), lw.lin.in_proj_qkv, sc.d_qkv_raw, M, stream);
            gemm.gemm_fp8_prequant_raw(gemm.act_fp8_buf(), lw.lin.in_proj_z,   sc.d_z,       M, stream);
        } else if (M > 8) {
            gemm.quantize_act_fp8(sc.d_x_in, M, H, stream);
            gemm.gemm_fp8_cached_act(lw.lin.in_proj_qkv, sc.d_qkv_raw, M, stream);
            gemm.gemm_fp8_cached_act(lw.lin.in_proj_z,   sc.d_z,       M, stream);
        } else {
            gemm.gemm_fp8(sc.d_x_in, lw.lin.in_proj_qkv, sc.d_qkv_raw, M, stream);
            gemm.gemm_fp8(sc.d_x_in, lw.lin.in_proj_z,   sc.d_z,       M, stream);
        }
        gemm.gemm(sc.d_x_in, lw.lin.in_proj_a,       sc.d_a,       M, stream);
        gemm.gemm(sc.d_x_in, lw.lin.in_proj_b,       sc.d_b,       M, stream);
        if (fused_gdn_scale) {
            launch_gdn_conv1d_silu_scaled(
                sc.d_qkv_raw, gemm.act_scale_buf(), lw.lin.in_proj_qkv.row_scale, lw.lin.conv1d_w,
                kv_[gpu].gdn_conv[lin_i] + (size_t)slot_id * 3 * qkv_lin_loc_,
                sc.d_qkv_conv, M, qkv_lin_loc_, start_pos, 448.0f * 448.0f, stream
            );
        } else {
            launch_gdn_conv1d_silu(sc.d_qkv_raw, lw.lin.conv1d_w, kv_[gpu].gdn_conv[lin_i] + (size_t)slot_id * 3 * qkv_lin_loc_, sc.d_qkv_conv, M, qkv_lin_loc_, start_pos, stream);
        }
        if (record_verify && M <= MAX_SPEC_M) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(snap_[gpu].rec_qkv_raw[lin_i],  sc.d_qkv_raw,  (size_t)M * qkv_lin_loc_ * 2, cudaMemcpyDeviceToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(snap_[gpu].rec_qkv_conv[lin_i], sc.d_qkv_conv, (size_t)M * qkv_lin_loc_ * 2, cudaMemcpyDeviceToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(snap_[gpu].rec_a[lin_i],        sc.d_a,        (size_t)M * 16 * 2, cudaMemcpyDeviceToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(snap_[gpu].rec_b[lin_i],        sc.d_b,        (size_t)M * 16 * 2, cudaMemcpyDeviceToDevice, stream));
        }
        if (M >= 64) {
            launch_gdn_wy_chunked_single_seq(sc.d_qkv_conv, sc.d_a, sc.d_b, lw.lin.A_log, lw.lin.dt_bias, gdn_wy_[gpu], kv_[gpu].gdn_ssm[lin_i] + (size_t)slot_id * n_v_loc_ * 16384, sc.d_attn_o, M, n_k_loc_, n_v_loc_, stream);
        } else if (pingpong_parity >= 0 && slot_id < MAX_SPEC_SLOTS) {
            size_t ssm_off = (size_t)slot_id * n_v_loc_ * 16384;
            const float* ssm_src = (pingpong_parity == 0) ? (kv_[gpu].gdn_ssm[lin_i] + ssm_off) : (snap_[gpu].gdn_ssm[lin_i] + ssm_off);
            float*       ssm_dst = (pingpong_parity == 0) ? (snap_[gpu].gdn_ssm[lin_i] + ssm_off) : (kv_[gpu].gdn_ssm[lin_i] + ssm_off);
            launch_gdn_recurrent_single_seq_pingpong(sc.d_qkv_conv, sc.d_a, sc.d_b, lw.lin.A_log, lw.lin.dt_bias, ssm_src, ssm_dst, sc.d_attn_o, M, n_k_loc_, n_v_loc_, 128, stream);
        } else {
            launch_gdn_recurrent_single_seq(sc.d_qkv_conv, sc.d_a, sc.d_b, lw.lin.A_log, lw.lin.dt_bias, kv_[gpu].gdn_ssm[lin_i] + (size_t)slot_id * n_v_loc_ * 16384, sc.d_attn_o, M, n_k_loc_, n_v_loc_, 128, stream);
        }
        if (fused_gdn_scale) {
            launch_gdn_rmsnorm_gated_scaled(
                sc.d_attn_o, sc.d_z, gemm.act_scale_buf(), lw.lin.in_proj_z.row_scale,
                lw.lin.norm, M, n_v_loc_, 128, cfg_.rms_norm_eps, gdn_norm_offset_, 448.0f * 448.0f, stream
            );
        } else {
            launch_gdn_rmsnorm_gated(sc.d_attn_o, sc.d_z, lw.lin.norm, M, n_v_loc_, 128, cfg_.rms_norm_eps, gdn_norm_offset_, stream);
        }
        gemm.gemm_fp8(sc.d_attn_o, lw.lin.out_proj, sc.d_y_out, M, stream);
    } else {
        if (M > 8) {
            gemm.quantize_act_fp8(sc.d_x_in, M, H, stream);
            gemm.gemm_fp8_cached_act(lw.full.q_proj,      sc.d_qkv_raw, M, stream);
            gemm.gemm_fp8_cached_act(lw.full.k_proj,      sc.d_k_full,  M, stream);
            gemm.gemm_fp8_cached_act(lw.full.v_proj,      sc.d_v_full,  M, stream);
            gemm.gemm_fp8_cached_act(lw.full.idx_qk_proj, sc.d_idx_qk,  M, stream);
        } else {
            gemm.gemm_fp8(sc.d_x_in, lw.full.q_proj,      sc.d_qkv_raw, M, stream);
            gemm.gemm_fp8(sc.d_x_in, lw.full.k_proj,      sc.d_k_full,  M, stream);
            gemm.gemm_fp8(sc.d_x_in, lw.full.v_proj,      sc.d_v_full,  M, stream);
            gemm.gemm_fp8(sc.d_x_in, lw.full.idx_qk_proj, sc.d_idx_qk,  M, stream);
        }
        if (record_verify && M <= MAX_SPEC_M) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(snap_[gpu].rec_idx_qk[full_i], sc.d_idx_qk, (size_t)M * 640 * 2, cudaMemcpyDeviceToDevice, stream));
        }
        const int32_t* mrp = active_mrope_[gpu] ? sc.d_mrope_pos : nullptr;
        launch_qsa_qkv_norm_rope_scatter(
            sc.d_qkv_raw, sc.d_k_full, sc.d_v_full, lw.full.q_norm, lw.full.k_norm,
            sc.d_pos, sc.d_kv_write, sc.d_q_full, sc.d_gate_full,
            kv_[gpu].k_cache[full_i], kv_[gpu].v_cache[full_i],
            kv_[gpu].k_scale[full_i], kv_[gpu].v_scale[full_i],
            kv_[gpu].k_uva[full_i], kv_[gpu].v_uva[full_i],
            kv_[gpu].k_scale_uva[full_i], kv_[gpu].v_scale_uva[full_i],
            kv_[gpu].gpu_cap, M, nqh_full_loc_, cfg_.head_dim, cfg_.rope_dim,
            cfg_.rms_norm_eps, cfg_.rope_theta, qk_norm_offset_, true, stream, mrp
        );
        launch_qsa_indexer_update_single_seq(
            sc.d_idx_qk, lw.full.idx_q_ln, lw.full.idx_k_ln, sc.d_pos, sc.d_kv_write,
            sc.d_idx_q, kv_[gpu].k_idx_tail[full_i] + (size_t)slot_id * 4 * 128,
            kv_[gpu].k_idx_blk[full_i], kv_[gpu].k_idx_blk_uva[full_i],
            kv_[gpu].gpu_cap >> 2, M, cfg_.rope_dim, cfg_.rms_norm_eps, cfg_.rope_theta, qk_norm_offset_, stream, mrp
        );
        int max_g_blks = (start_pos + M) >> 2;
        int kv_blk_base = slots_[slot_id].kv_base >> 2;
        int gpu_blk_cap = kv_[gpu].gpu_cap >> 2;
        if (qsa_sp2_phase == 1 && M >= 64 && max_g_blks > 512 && (kv_blk_base + max_g_blks <= gpu_blk_cap)) {
            int M_h = M >> 1;
            int m_off = (gpu == 1) ? M_h : 0;
            launch_qsa_indexer_select_top512_bf16_slice(
                gemm, sc.d_idx_q, kv_[gpu].k_idx_blk[full_i],
                sc.d_pos, sc.d_idx_sel, sc.d_moe_x_sorted,
                m_off, M_h, start_pos + m_off, slots_[slot_id].kv_base, stream
            );
            return;
        }
        if (M >= 64 && max_g_blks > 512) {
            launch_qsa_indexer_select_top512_bf16_slice(
                gemm, sc.d_idx_q, kv_[gpu].k_idx_blk[full_i],
                sc.d_pos, sc.d_idx_sel, sc.d_moe_x_sorted,
                0, M, start_pos, slots_[slot_id].kv_base, stream,
                kv_[gpu].k_idx_blk_uva[full_i], gpu_blk_cap
            );
        } else if (M <= 16) {
            launch_qsa_indexer_select_top512_splitg(
                sc.d_idx_q, kv_[gpu].k_idx_blk[full_i], kv_[gpu].k_idx_blk_uva[full_i],
                sc.d_pos, sc.d_idx_sel, sc.d_moe_x_sorted, M, slots_[slot_id].kv_base, gpu_blk_cap, stream
            );
        } else {
            launch_qsa_indexer_select_top512_single_seq(
                sc.d_idx_q, kv_[gpu].k_idx_blk[full_i], kv_[gpu].k_idx_blk_uva[full_i],
                sc.d_pos, sc.d_idx_sel, M, slots_[slot_id].kv_base, gpu_blk_cap, stream
            );
        }
        if (M > 16 || (M == 16 && !record_verify)) {
            launch_qsa_flash_attn_tc_single_seq(
                sc.d_q_full, sc.d_gate_full,
                kv_[gpu].k_cache[full_i], kv_[gpu].v_cache[full_i],
                kv_[gpu].k_scale[full_i], kv_[gpu].v_scale[full_i],
                kv_[gpu].k_uva[full_i], kv_[gpu].v_uva[full_i],
                kv_[gpu].k_scale_uva[full_i], kv_[gpu].v_scale_uva[full_i],
                sc.d_idx_sel, sc.d_pos, sc.d_attn_o, M, start_pos, slots_[slot_id].kv_base, kv_[gpu].gpu_cap,
                nqh_full_loc_, cfg_.head_dim, stream
            );
        } else {
            launch_qsa_flash_attn_splitkv_single(
                sc.d_q_full, sc.d_gate_full,
                kv_[gpu].k_cache[full_i], kv_[gpu].v_cache[full_i],
                kv_[gpu].k_scale[full_i], kv_[gpu].v_scale[full_i],
                kv_[gpu].k_uva[full_i], kv_[gpu].v_uva[full_i],
                kv_[gpu].k_scale_uva[full_i], kv_[gpu].v_scale_uva[full_i],
                sc.d_idx_sel, sc.d_pos, sc.d_moe_x_sorted, sc.d_attn_o,
                M, slots_[slot_id].kv_base, kv_[gpu].gpu_cap, nqh_full_loc_, cfg_.head_dim, stream
            );
        }
        gemm.gemm_fp8(sc.d_attn_o, lw.full.o_proj, sc.d_y_out, M, stream);
    }

    if (use_uva) {
        bool fp8_wire = (use_uva_fp8_ar_ && M >= 4);
        launch_uva_allreduce_hc_inject_rmsnorm(
            sc.d_hc_state, sc.d_y_out, sc.d_hc_inj,
            (!hc_full_norm_ ? lw.mlp_hc.hc_norm : nullptr), sc.d_hc_normed,
            h_ar_buf_[gpu], h_ar_buf_[1 - gpu], h_ar_flag_[gpu], h_ar_flag_[1 - gpu], d_ar_step_[gpu],
            M, H, hc_inject_scale_, cfg_.rms_norm_eps, hc_norm_offset_, fp8_wire, stream,
            lw.mlp_hc.down.data, (uint32_t)((size_t)lw.mlp_hc.down.N * lw.mlp_hc.down.K)
        );
    }
}

void Qwen4Engine::run_moe_prefill_tc_gpu(int gpu, const LayerWeights& lw, int M, cudaStream_t stream, bool exact_act_bf16) {
    Q4_CUDA_CHECK(cudaSetDevice(gpu));
    auto& sc = sc_[gpu];
    int H = cfg_.hidden_size;
    int Il = moe_I_loc_;
    int total_pairs = M * cfg_.top_k;
    static bool use_w4a4 = !(getenv("MAYUN_W4A4_MOE") != nullptr && atoi(getenv("MAYUN_W4A4_MOE")) == 0);
    static bool use_tm64 = !(getenv("MAYUN_MOE_TM64") != nullptr && atoi(getenv("MAYUN_MOE_TM64")) == 0);

    // MaYun V1.0.0: Zero-Expand L2-Resident MoE-TETRIS TM=64 W4A4 + SmartPrecision W4A16 on Boundary Layers (L0,L1,L38,L39)!
    if (!exact_act_bf16 && use_w4a4 && use_tm64 && M >= 128 && H == 2048 && Il == 256) {
        int max_tiles = std::min(total_pairs, 256 + total_pairs / 64);
        launch_moe_build_tiles_tm64_gpu(sc.d_exp_ids, sc.d_moe_src_tok, sc.d_moe_tok_pairs, sc.d_moe_tiles, sc.d_moe_num_tiles, M, cfg_.top_k, stream);
        // Quantize ONLY M unique rows (2.26 MiB at M=2048 -> 100% resident in 32 MiB L2!)
        uint8_t* x_fp4_w = reinterpret_cast<uint8_t*>(sc.d_moe_x_sorted);
        uint8_t* x_fp4_s = x_fp4_w + (size_t)M * (H >> 1);
        size_t s_align = ((size_t)M * (H >> 4) + 255) & ~255ULL;
        float* x_row_s2 = reinterpret_cast<float*>(x_fp4_s + s_align);
        launch_moe_quant_x_unique_nvfp4(sc.d_x_in, x_fp4_w, x_fp4_s, x_row_s2, M, H, stream);
        // Fused GateUp + SwiGLU + In-Place NVFP4 Quantize directly into sc.d_moe_act_sorted (ZERO act_bf16 DRAM!)
        uint8_t* a_fp4_w = reinterpret_cast<uint8_t*>(sc.d_moe_act_sorted);
        uint8_t* a_fp4_s = a_fp4_w + (size_t)total_pairs * (Il >> 1);
        size_t as_align = ((size_t)total_pairs * (Il >> 4) + 255) & ~255ULL;
        float* a_row_s2 = reinterpret_cast<float*>(a_fp4_s + as_align);
        launch_moe_grouped_w4a4_gu_swiglu_tm64_direct(
            x_fp4_w, x_fp4_s, x_row_s2, sc.d_moe_src_tok, lw.moe,
            sc.d_moe_tiles, sc.d_moe_num_tiles, a_fp4_w, a_fp4_s, a_row_s2,
            max_tiles, H, Il, stream
        );
        launch_moe_grouped_w4a4_down_tm64(
            a_fp4_w, a_fp4_s, a_row_s2, lw.moe,
            sc.d_moe_tiles, sc.d_moe_num_tiles, sc.d_moe_y_sorted,
            max_tiles, H, Il, stream
        );
    } else if (!exact_act_bf16 && use_w4a4 && M >= 64 && H == 2048 && Il == 256) {
        int max_tiles = std::min(total_pairs, 256 + total_pairs / 32);
        launch_moe_build_tiles_tm32_gpu(sc.d_exp_ids, sc.d_moe_src_tok, sc.d_moe_tok_pairs, sc.d_moe_tiles, sc.d_moe_num_tiles, M, cfg_.top_k, stream);
        // Alias NVFP4 activation buffers directly inside sc.d_moe_x_sorted (64 MiB -> uses only 18.1 MiB!)
        uint8_t* x_fp4_w = reinterpret_cast<uint8_t*>(sc.d_moe_x_sorted);
        uint8_t* x_fp4_s = x_fp4_w + (size_t)total_pairs * (H >> 1);
        size_t s_align = ((size_t)total_pairs * (H >> 4) + 255) & ~255ULL;
        float* x_row_s2 = reinterpret_cast<float*>(x_fp4_s + s_align);
        launch_moe_gather_quant_nvfp4(sc.d_x_in, sc.d_moe_src_tok, x_fp4_w, x_fp4_s, x_row_s2, total_pairs, H, stream);
        launch_moe_grouped_w4a4_gu_swiglu_tm32(x_fp4_w, x_fp4_s, x_row_s2, lw.moe, sc.d_moe_tiles, sc.d_moe_num_tiles, sc.d_moe_act, max_tiles, H, Il, stream);
        // Alias NVFP4 intermediate activation buffers inside sc.d_moe_act_sorted (8 MiB -> uses only 2.3 MiB!)
        uint8_t* a_fp4_w = reinterpret_cast<uint8_t*>(sc.d_moe_act_sorted);
        uint8_t* a_fp4_s = a_fp4_w + (size_t)total_pairs * (Il >> 1);
        size_t as_align = ((size_t)total_pairs * (Il >> 4) + 255) & ~255ULL;
        float* a_row_s2 = reinterpret_cast<float*>(a_fp4_s + as_align);
        launch_moe_quant_act256_nvfp4(sc.d_moe_act, a_fp4_w, a_fp4_s, a_row_s2, total_pairs, stream);
        launch_moe_grouped_w4a4_down_tm32(a_fp4_w, a_fp4_s, a_row_s2, lw.moe, sc.d_moe_tiles, sc.d_moe_num_tiles, sc.d_moe_y_sorted, max_tiles, H, Il, stream);
    } else if (M >= 128) {
        int max_tiles = std::min(total_pairs, 256 + total_pairs / 32);
        launch_moe_build_tiles_tm32_gpu(sc.d_exp_ids, sc.d_moe_src_tok, sc.d_moe_tok_pairs, sc.d_moe_tiles, sc.d_moe_num_tiles, M, cfg_.top_k, stream);
        launch_moe_gather_x_bf16(sc.d_x_in, sc.d_moe_src_tok, sc.d_moe_x_sorted, total_pairs, H, stream);
        launch_moe_grouped_nvfp4_gate_up_swiglu_tm32(sc.d_moe_x_sorted, lw.moe, sc.d_moe_tiles, sc.d_moe_num_tiles, sc.d_moe_act_sorted, max_tiles, H, Il, stream);
        launch_moe_grouped_nvfp4_down_tm32(sc.d_moe_act_sorted, lw.moe, sc.d_moe_tiles, sc.d_moe_num_tiles, sc.d_moe_y_sorted, max_tiles, H, Il, stream);
    } else if (M >= 2 && M <= 8 && H == 2048 && Il == 256) {
        // MaYun V1.0.0 Small-M (M=2..8) Zero-Gather Transposed-MMA 4-Tier MoE-TETRIS (C=1..4 & C=5..8 decode!)
        int max_tiles = total_pairs;
        launch_moe_build_tiles_smallM_gpu(sc.d_exp_ids, sc.d_moe_src_tok, sc.d_moe_tok_pairs, sc.d_moe_tiles, sc.d_moe_num_tiles, M, cfg_.top_k, stream);
        launch_moe_smallM_grouped_nvfp4_gu_swiglu(sc.d_x_in, sc.d_moe_src_tok, lw.moe, sc.d_moe_tiles, sc.d_moe_num_tiles, sc.d_moe_act_sorted, max_tiles, H, Il, stream);
        launch_moe_smallM_grouped_nvfp4_down(sc.d_moe_act_sorted, lw.moe, sc.d_moe_tiles, sc.d_moe_num_tiles, sc.d_moe_y_sorted, max_tiles, H, Il, stream);
    } else {
        int max_tiles = std::min(total_pairs, 256 + total_pairs / 16);
        launch_moe_build_tiles_gpu(sc.d_exp_ids, sc.d_moe_src_tok, sc.d_moe_tok_pairs, sc.d_moe_tiles, sc.d_moe_num_tiles, M, cfg_.top_k, stream);
        launch_moe_gather_x_bf16(sc.d_x_in, sc.d_moe_src_tok, sc.d_moe_x_sorted, total_pairs, H, stream);
        launch_moe_grouped_nvfp4_gate_up_swiglu(sc.d_moe_x_sorted, lw.moe, sc.d_moe_tiles, sc.d_moe_num_tiles, sc.d_moe_act_sorted, max_tiles, H, Il, stream);
        launch_moe_grouped_nvfp4_down(sc.d_moe_act_sorted, lw.moe, sc.d_moe_tiles, sc.d_moe_num_tiles, sc.d_moe_y_sorted, max_tiles, H, Il, stream);
    }
    launch_moe_gather_weighted_add_bf16(sc.d_moe_y_sorted, sc.d_moe_tok_pairs, sc.d_exp_w, sc.d_sh_out, sc.d_y_out, M, H, cfg_.top_k, stream);
}

void Qwen4Engine::run_lm_head_gpu(int gpu, int M, int row_off, int topk, cudaStream_t stream, bool hc_already_normed) {
    Q4_CUDA_CHECK(cudaSetDevice(gpu));
    auto& sc = sc_[gpu];
    auto& gemm = *gemm_[gpu];
    int H = cfg_.hidden_size;
    // Final hyper_connection_mixer collapses [M, 8192] -> [M, 2048] (replaces final_norm!)
    const __nv_bfloat16* hc_in = sc.d_hc_state + (size_t)row_off * 8192;
    int hc_ng = hc_full_norm_ ? 1 : 4;
    int hc_gd = hc_full_norm_ ? (4 * H) : H;
    if (!hc_already_normed) {
        launch_grouped_rmsnorm_bf16(hc_in, final_hc_mixer_[gpu].hc_norm, sc.d_hc_normed, M, hc_ng, hc_gd, cfg_.rms_norm_eps, hc_norm_offset_, stream);
    }
    if (M >= 1 && M <= 8 && H == 2048 && final_hc_mixer_[gpu].down.N == 256 && final_hc_mixer_[gpu].up.K == 256) {
        launch_hc_down_silu_smallM_fp8(sc.d_hc_normed, final_hc_mixer_[gpu].down, sc.d_hc_low, M, hc_input_scale_, stream);
        launch_hc_up_collapse_smallM_fp8(sc.d_hc_low, final_hc_mixer_[gpu].up, sc.d_hc_normed, sc.d_x_in, M, hc_collapse_scale_, stream);
    } else {
        gemm.gemm_fp8(sc.d_hc_normed, final_hc_mixer_[gpu].down, sc.d_hc_low, M, stream, 0.0f, hc_input_scale_);
        launch_silu_inplace_bf16(sc.d_hc_low, M * cfg_.hc_lowrank, stream);
        gemm.gemm_fp8(sc.d_hc_low, final_hc_mixer_[gpu].up, sc.d_hc_up, M, stream);
        launch_hc_gate_collapse_bf16(sc.d_hc_normed, sc.d_hc_up, sc.d_x_in, M, H, hc_collapse_scale_, stream);
    }

    if (!exact_lm_head_only_ && M <= 64) {
        // MaYun V1.0.0 Certified Row-Error Q2+BF16 2-Stage LM-Head (M=1..64, topk<=64, 0-ULP exact!)
        launch_lm_head_q2_bf16_2stage(sc.d_x_in, lm_head_q2_[gpu], lm_head_w_[gpu], sc.d_lm_cand_ids, sc.d_lm_cand_sc, sc.d_lm_final, M, topk, stream);
    } else {
        gemm.gemm(sc.d_x_in, lm_head_w_[gpu], sc.d_lm_logits, M, stream);
        launch_topk_bf16_logits(sc.d_lm_logits, sc.d_lm_block, sc.d_lm_final, M, VOCAB_SPLIT, topk, stream);
    }
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_lm_final_[gpu], sc.d_lm_final, (size_t)M * topk * sizeof(TopKCandidate), cudaMemcpyDeviceToHost, stream));
}

std::vector<TopKCandidate> Qwen4Engine::merge_tp2_topk(int M, int topk) const {
    std::vector<TopKCandidate> out((size_t)M * topk);
    for (int m = 0; m < M; ++m) {
        const TopKCandidate* a = h_lm_final_[0] + (size_t)m * topk;
        const TopKCandidate* b = h_lm_final_[1] + (size_t)m * topk;
        TopKCandidate* dst = out.data() + (size_t)m * topk;
        int ia = 0, ib = 0;
        for (int k = 0; k < topk; ++k) {
            bool take_a = (ib >= topk) || (ia < topk && a[ia].logit >= b[ib].logit);
            if (take_a) dst[k] = a[ia++];
            else {
                TopKCandidate c = b[ib++];
                if (c.token_id >= 0) c.token_id += VOCAB_SPLIT;
                dst[k] = c;
            }
        }
    }
    return out;
}

void Qwen4Engine::run_forward_single_seq_uva_gpu(int gpu, int slot_id, int M, int start_pos, int topk, bool record_verify, bool capture_taps, cudaStream_t stream, int pingpong_parity) {
    if (M > 64) {
        fprintf(stderr, "[MaYun V1.0.0] FATAL: UVA single-seq M=%d exceeds 64-row staging buffer\n", M);
        std::abort();
    }
    Q4_CUDA_CHECK(cudaSetDevice(gpu));
    auto& sc = sc_[gpu];
    auto& gemm = *gemm_[gpu];
    int H = cfg_.hidden_size;

    // MaYun V1.0.0 Parallel Zero-Broadcast Host-UVA Embed on BOTH GPUs!
    launch_embed_tile_hc4(d_tok_ids_[gpu], h_embed_w_uva_, sc.d_hc_state, M, H, stream);

    int lin_i = 0, full_i = 0;
    bool use_grp_moe = (M >= 2);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[gpu][l];
        bool attn_normed = (l > 0 && !hc_full_norm_ && !(l == cfg_.ple_layer_idx && ple_loaded_));
        run_layer_single_seq_gpu(gpu, l, lin_i, full_i, slot_id, M, start_pos, true, record_verify, capture_taps, stream, false, 0, attn_normed, pingpong_parity);

        const __nv_bfloat16* next_norm = nullptr;
        if (!hc_full_norm_) {
            if (l + 1 < cfg_.num_layers) {
                if (!(l + 1 == cfg_.ple_layer_idx && ple_loaded_)) {
                    next_norm = layers_[gpu][l + 1].attn_hc.hc_norm;
                }
            } else {
                next_norm = final_hc_mixer_[gpu].hc_norm;
            }
        }
        run_mlp_moe_gpu(gpu, lw, M, use_grp_moe, true, stream, false, !hc_full_norm_, next_norm);

        if (capture_taps && gpu == 1 && dflash_tap_mode_ < 3) {
            int ti = dflash_tap_idx_for_layer(l);
            if (ti >= 0) launch_tap_hc_state(sc.d_hc_state, sc.d_x_in, d_dflash_taps_gpu1_, M, H, ti, dflash_tap_mode_, stream);
        }

        if (lw.is_full) ++full_i; else ++lin_i;
    }

    run_lm_head_gpu(gpu, M, 0, topk, stream, !hc_full_norm_);
}

void Qwen4Engine::compute_chunk_prompt_logprobs(
    int mb, int M, const std::vector<int32_t>& tokens, int chunk_off, std::vector<float>& out_lps
) {
    int total = (int)tokens.size();
    int valid_M = std::min(M, std::max(0, total - 1 - chunk_off));
    if (valid_M <= 0) return;
    int H = cfg_.hidden_size;
    int hc_ng = hc_full_norm_ ? 1 : 4;
    int hc_gd = hc_full_norm_ ? (4 * H) : H;

    for (int r = 0; r < valid_M; r += 32) {
        int sub = std::min(32, valid_M - r);
        for (int g = 0; g < 2; ++g) {
            bind_mb(g, mb);
            Q4_CUDA_CHECK(cudaSetDevice(g));
            auto& sc = sc_[g];
            auto& gemm = *gemm_[g];
            for (int k = 0; k < sub; ++k) h_lse_tgt_[g][k] = tokens[chunk_off + r + k + 1];
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_lse_tgt_[g], h_lse_tgt_[g], (size_t)sub * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));

            const __nv_bfloat16* hc_in = sc.d_hc_state + (size_t)r * 8192;
            launch_grouped_rmsnorm_bf16(hc_in, final_hc_mixer_[g].hc_norm, sc.d_hc_normed, sub, hc_ng, hc_gd, cfg_.rms_norm_eps, hc_norm_offset_, comp_stream_[g]);
            gemm.gemm_fp8(sc.d_hc_normed, final_hc_mixer_[g].down, sc.d_hc_low, sub, comp_stream_[g], 0.0f, hc_input_scale_);
            launch_silu_inplace_bf16(sc.d_hc_low, sub * cfg_.hc_lowrank, comp_stream_[g]);
            gemm.gemm_fp8(sc.d_hc_low, final_hc_mixer_[g].up, sc.d_hc_up, sub, comp_stream_[g]);
            launch_hc_gate_collapse_bf16(sc.d_hc_normed, sc.d_hc_up, sc.d_x_in, sub, H, hc_collapse_scale_, comp_stream_[g]);

            gemm.gemm(sc.d_x_in, lm_head_w_[g], sc.d_lm_logits, sub, comp_stream_[g]);
            launch_vocab_shard_logsumexp_target(sc.d_lm_logits, d_lse_tgt_[g], d_lse_out_[g], sub, VOCAB_SPLIT, g * VOCAB_SPLIT, comp_stream_[g]);
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_lse_out_[g], d_lse_out_[g], (size_t)sub * sizeof(ShardLseResult), cudaMemcpyDeviceToHost, comp_stream_[g]));
        }
        for (int g = 0; g < 2; ++g) {
            Q4_CUDA_CHECK(cudaSetDevice(g));
            Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[g]));
        }
        for (int k = 0; k < sub; ++k) {
            const auto& r0 = h_lse_out_[0][k];
            const auto& r1 = h_lse_out_[1][k];
            double mx = std::max((double)r0.max_val, (double)r1.max_val);
            double s = (double)r0.sum_exp * std::exp((double)r0.max_val - mx)
                     + (double)r1.sum_exp * std::exp((double)r1.max_val - mx);
            double lse = mx + std::log(std::max(s, 1e-300));
            double tl = r0.has_tgt ? (double)r0.tgt_logit : (double)r1.tgt_logit;
            out_lps[chunk_off + r + k + 1] = (float)(tl - lse);
        }
    }
}

std::vector<TopKCandidate> Qwen4Engine::prefill_chunk_seq(
    int slot_id, const std::vector<int32_t>& tokens, int chunk_off, int chunk_len,
    int topk, bool compute_last_logits, std::vector<float>* out_prompt_logprobs,
    std::function<bool()> should_yield, int* out_done,
    const std::vector<VisualSplice>* visual_splices
) {
    if (chunk_off == 0) {
        reset_slot_state(slot_id);
        if (out_prompt_logprobs) out_prompt_logprobs->assign(tokens.size(), NAN);
    } else {
        sync_slot_ssm_to_primary(slot_id);
    }
    int full_total = (int)tokens.size();
    int end_pos = std::min(full_total, chunk_off + chunk_len);
    int H = cfg_.hidden_size;
    int kv_base = slots_[slot_id].kv_base;
    if (end_pos > chunk_off) invalidate_vram_kv_range(kv_base, chunk_off, end_pos - chunk_off);
    static bool no_grp_moe = (getenv("MAYUN_NO_GROUPED_MOE") != nullptr && atoi(getenv("MAYUN_NO_GROUPED_MOE")) != 0);
    static bool no_tbo     = (getenv("MAYUN_NO_TBO") != nullptr && atoi(getenv("MAYUN_NO_TBO")) != 0);

    // Build exact Official Qwen4-VL 3D Interleaved MRoPE (t, h, w) positions when visual_splices is non-empty,
    // or apply cached slot rope_delta when appending text tokens after a multimodal prefix!
    bool has_vision = (visual_splices != nullptr && !visual_splices->empty());
    bool has_delta_mrope = (!has_vision && chunk_off > 0 && slots_[slot_id].rope_delta != 0);
    std::vector<int32_t> mrope_thw;
    if (has_vision) {
        mrope_thw.resize((size_t)full_total * 3);
        int cur_p = 0;
        size_t sp_i = 0;
        for (int pos = 0; pos < full_total; ) {
            while (sp_i < visual_splices->size() && (*visual_splices)[sp_i].start_token_idx < pos) ++sp_i;
            if (sp_i < visual_splices->size() && (*visual_splices)[sp_i].start_token_idx == pos) {
                const auto& sp = (*visual_splices)[sp_i];
                int mh = std::max(1, sp.merged_h);
                int mw = std::max(1, sp.merged_w);
                for (int k = 0; k < sp.num_tokens && pos + k < full_total; ++k) {
                    int r = k / mw;
                    int c = k % mw;
                    mrope_thw[(size_t)(pos + k) * 3 + 0] = cur_p;
                    mrope_thw[(size_t)(pos + k) * 3 + 1] = cur_p + r;
                    mrope_thw[(size_t)(pos + k) * 3 + 2] = cur_p + c;
                }
                pos += sp.num_tokens;
                cur_p += std::max(mh, mw);
                ++sp_i;
            } else {
                mrope_thw[(size_t)pos * 3 + 0] = cur_p;
                mrope_thw[(size_t)pos * 3 + 1] = cur_p;
                mrope_thw[(size_t)pos * 3 + 2] = cur_p;
                ++pos;
                ++cur_p;
            }
        }
        slots_[slot_id].rope_delta = cur_p - full_total;
    }
    active_mrope_[0] = (has_vision || has_delta_mrope);
    active_mrope_[1] = (has_vision || has_delta_mrope);

    auto gather_emb_host = [&](int tok_off, int cnt) {
        auto work = [&](int i0, int i1) {
            for (int i = i0; i < i1; ++i) {
                int gpos = tok_off + i;
                const __nv_bfloat16* src = nullptr;
                if (has_vision) {
                    for (const auto& sp : *visual_splices) {
                        if (gpos >= sp.start_token_idx && gpos < sp.start_token_idx + sp.num_tokens) {
                            src = sp.embeds + (size_t)(gpos - sp.start_token_idx) * H;
                            break;
                        }
                    }
                }
                if (src == nullptr) {
                    int32_t id = tokens[gpos];
                    if (id < 0 || id >= cfg_.vocab_size) id = 0;
                    src = h_embed_w_uva_ + (size_t)id * H;
                }
                memcpy(h_bcast_dma_pin_ + (size_t)i * H, src, (size_t)H * 2);
            }
        };
        host_pool_.run(cnt, 8, work);
    };

    int off = chunk_off;
    bool ple_prefetched = false;
    bool emb_prefetched = false;
    bool prev_sp2_active = false;
    while (off < end_pos) {
        int rem = end_pos - off;
        // MaYun V1.0.0 Zero-Drain SP2+TP2 Two-Batch Overlap (TBO) + Async Host-PLE & Host-Embed Prefetch!
        if (!no_tbo && rem >= 384) {
            int M_pair = std::min(max_chunk_M_ * 2, rem);
            int M0 = M_pair / 2;
            int M1 = M_pair - M0;
            int cpos0 = off;
            int cpos1 = off + M0;
            bool is_last_chunk = (off + M_pair >= end_pos);
            bool need_lm = (is_last_chunk && compute_last_logits);
            bool need_taps0 = (slot_id < DFlash2Drafter::MAX_DF2_SLOTS && dflash2_.is_loaded() && (cpos0 + M0 > end_pos - DFlash2Drafter::SLIDING_WIN));
            bool need_taps1 = (slot_id < DFlash2Drafter::MAX_DF2_SLOTS && dflash2_.is_loaded() && (cpos1 + M1 > end_pos - DFlash2Drafter::SLIDING_WIN));

            auto t_pf0 = std::chrono::steady_clock::now();
            if (!ple_prefetched) {
                gather_ple_embeddings_host(tokens, off,      M0, 0);
                gather_ple_embeddings_host(tokens, off + M0, M1, 1);
            }
            ple_prefetched = false;
            auto t_pf1 = std::chrono::steady_clock::now();
            if (!emb_prefetched) {
                for (int m = 0; m < M0; ++m) { h_meta_toks_[m] = tokens[off + m]; h_meta_pos_[m] = cpos0 + m; h_meta_kvw_[m] = kv_base + cpos0 + m; }
                for (int m = 0; m < M1; ++m) { h_meta_toks_[M0 + m] = tokens[off + M0 + m]; h_meta_pos_[M0 + m] = cpos1 + m; h_meta_kvw_[M0 + m] = kv_base + cpos1 + m; }
                if (has_vision) memcpy(h_meta_mrope_, mrope_thw.data() + (size_t)off * 3, (size_t)M_pair * 3 * sizeof(int32_t));
                gather_emb_host(off, M_pair);
            }
            emb_prefetched = false;
            auto t_pf2 = std::chrono::steady_clock::now();

            bool tc0 = (M0 >= 16 && !no_grp_moe);
            bool tc1 = (M1 >= 16 && !no_grp_moe);
            static bool use_fp8_tbo = !(getenv("MAYUN_FP8_TBO") != nullptr && atoi(getenv("MAYUN_FP8_TBO")) == 0);
            static bool use_sp2_env = !(getenv("MAYUN_SP2_TBO") != nullptr && atoi(getenv("MAYUN_SP2_TBO")) == 0);
            bool taps_ok_sp2 = (!need_taps0 && !need_taps1) || (dflash_tap_mode_ == 3 || dflash_tap_mode_ == 4);
            bool use_sp2 = use_sp2_env && use_fp8_tbo && taps_ok_sp2
                        && (M0 >= 128 && M1 >= 128 && (M0 & 1) == 0 && (M1 & 1) == 0);

            int M0_h = M0 >> 1, M1_h = M1 >> 1;
            for (int g = 0; g < 2; ++g) {
                Q4_CUDA_CHECK(cudaSetDevice(g));
                Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].pos[0],      h_meta_pos_,      M0 * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
                Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].kv_write[0], h_meta_kvw_,      M0 * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
                Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].pos[1],      h_meta_pos_ + M0, M1 * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
                Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].kv_write[1], h_meta_kvw_ + M0, M1 * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
                if (has_vision) {
                    Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].mrope_pos[0], h_meta_mrope_,          (size_t)M0 * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
                    Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].mrope_pos[1], h_meta_mrope_ + M0 * 3, (size_t)M1 * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
                }
                if (ple_loaded_) {
                    if (use_sp2) {
                        const uint8_t* p0 = reinterpret_cast<const uint8_t*>(h_ple_gather_pin_[0][0]) + (g == 1 ? (size_t)M0_h * 2048 : 0);
                        const uint8_t* p1 = reinterpret_cast<const uint8_t*>(h_ple_gather_pin_[1][0]) + (g == 1 ? (size_t)M1_h * 2048 : 0);
                        Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].ple_emb[0], p0, (size_t)M0_h * 2048, cudaMemcpyHostToDevice, comp_stream_[g]));
                        Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].ple_emb[1], p1, (size_t)M1_h * 2048, cudaMemcpyHostToDevice, comp_stream_[g]));
                    } else {
                        Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].ple_emb[0], h_ple_gather_pin_[0][0], (size_t)M0 * 2048, cudaMemcpyHostToDevice, comp_stream_[g]));
                        Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].ple_emb[1], h_ple_gather_pin_[1][0], (size_t)M1 * 2048, cudaMemcpyHostToDevice, comp_stream_[g]));
                    }
                    Q4_CUDA_CHECK(cudaEventRecord(ev_ple_h2d_[g], comp_stream_[g]));
                }
                if (use_sp2) {
                    const __nv_bfloat16* e0 = h_bcast_dma_pin_ + (g == 1 ? (size_t)M0_h * H : 0);
                    const __nv_bfloat16* e1 = h_bcast_dma_pin_ + (size_t)M0 * H + (g == 1 ? (size_t)M1_h * H : 0);
                    Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].y_out[0], e0, (size_t)M0_h * H * 2, cudaMemcpyHostToDevice, comp_stream_[g]));
                    launch_tile_bf16_to_hc4(tbo_[g].y_out[0], tbo_[g].hc_state[0], M0_h, H, comp_stream_[g]);
                    Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].y_out[1], e1, (size_t)M1_h * H * 2, cudaMemcpyHostToDevice, comp_stream_[g]));
                    launch_tile_bf16_to_hc4(tbo_[g].y_out[1], tbo_[g].hc_state[1], M1_h, H, comp_stream_[g]);
                } else {
                    Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].y_out[0], h_bcast_dma_pin_,                 (size_t)M0 * H * 2, cudaMemcpyHostToDevice, comp_stream_[g]));
                    launch_tile_bf16_to_hc4(tbo_[g].y_out[0], tbo_[g].hc_state[0], M0, H, comp_stream_[g]);
                    Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].y_out[1], h_bcast_dma_pin_ + (size_t)M0 * H, (size_t)M1 * H * 2, cudaMemcpyHostToDevice, comp_stream_[g]));
                    launch_tile_bf16_to_hc4(tbo_[g].y_out[1], tbo_[g].hc_state[1], M1, H, comp_stream_[g]);
                }
                Q4_CUDA_CHECK(cudaEventRecord(ev_emb_h2d_[g], comp_stream_[g]));
            }

            if (use_sp2) {
                // =================================================================
                // MaYun V1.0.0 SP2 + TP2 Row-Sharded TBO Pipeline!
                //   - Halves ALL 80x Hyper-Connection + PLE compute & DRAM traffic!
                //   - Total PCIe bytes = RS(M/2) + AG(M/2) == AllReduce(M) (0 extra!)
                // =================================================================
                __nv_bfloat16* orig_x_in[2] = { sc_[0].d_x_in, sc_[1].d_x_in };

                auto kick_ag_sp2 = [&](int mb, int M_h, const HCWeights& hc0, const HCWeights& hc1, bool wait_prev) {
                    const HCWeights* hcs[2] = { &hc0, &hc1 };
                    size_t ag_off = (size_t)M_h * 2064;
                    for (int g = 0; g < 2; ++g) {
                        bind_mb(g, mb);
                        Q4_CUDA_CHECK(cudaSetDevice(g));
                        __nv_bfloat16* loc_dst = tbo_[g].dma_tmp[mb] + (g == 1 ? (size_t)M_h * H : 0);
                        run_hc_read_gpu(g, *hcs[g], M_h, comp_stream_[g], loc_dst);
                        launch_pack_bf16_to_fp8_wire(loc_dst, tbo_[g].wire_out[mb] + ag_off, M_h, H, comp_stream_[g]);
                        Q4_CUDA_CHECK(cudaEventRecord(ev_comp_ready_[2 + mb][g], comp_stream_[g]));
                    }
                    comm_tbo_half_mb(mb, M_h, true, wait_prev);
                };

                auto finish_ag_unpack_sp2 = [&](int g, int mb, int M_h) {
                    size_t ag_off = (size_t)M_h * 2064;
                    Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[g], ev_ar_done_[2 + mb][g], 0));
                    __nv_bfloat16* peer_dst = tbo_[g].dma_tmp[mb] + (g == 0 ? (size_t)M_h * H : 0);
                    launch_unpack_fp8_wire_to_bf16(tbo_[g].wire_in[mb] + ag_off, peer_dst, M_h, H, comp_stream_[g]);
                    sc_[g].d_x_in = tbo_[g].dma_tmp[mb];
                };

                auto pack_rs_ready_sp2 = [&](int g, int mb, int M_h) {
                    const __nv_bfloat16* peer_y = sc_[g].d_y_out + (g == 0 ? (size_t)M_h * H : 0);
                    launch_pack_bf16_to_fp8_wire(peer_y, tbo_[g].wire_out[mb], M_h, H, comp_stream_[g]);
                    Q4_CUDA_CHECK(cudaEventRecord(ev_comp_ready_[mb][g], comp_stream_[g]));
                };

                auto wait_rs_inject_sp2 = [&](int g, int mb, int M_h) {
                    Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[g], ev_ar_done_[mb][g], 0));
                    const __nv_bfloat16* loc_y = sc_[g].d_y_out + (g == 1 ? (size_t)M_h * H : 0);
                    launch_hc_inject_add_fp8_wire(sc_[g].d_hc_state, loc_y, tbo_[g].wire_in[mb], sc_[g].d_hc_inj, M_h, H, hc_inject_scale_, comp_stream_[g]);
                };

                // MaYun V1.0.0 Fused RS-Inject + Next-HC Norm+Quant+Inject (saves 156 launches + 2.50 GB d_hc_state reads!)
                auto wait_rs_and_kick_ag_sp2 = [&](int mb, int M_h, const HCWeights& hc0, const HCWeights& hc1, bool wait_prev_ag) {
                    const HCWeights* hcs[2] = { &hc0, &hc1 };
                    size_t ag_off = (size_t)M_h * 2064;
                    int M_pad = (M_h + 15) & ~15;
                    for (int g = 0; g < 2; ++g) {
                        bind_mb(g, mb);
                        Q4_CUDA_CHECK(cudaSetDevice(g));
                        Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[g], ev_ar_done_[mb][g], 0));
                        const __nv_bfloat16* loc_y = sc_[g].d_y_out + (g == 1 ? (size_t)M_h * H : 0);
                        uint8_t* d_norm_fp8 = reinterpret_cast<uint8_t*>(sc_[g].d_hc_normed);
                        float*   d_norm_sc  = reinterpret_cast<float*>(d_norm_fp8 + (size_t)M_pad * 8192);
                        launch_hc_inject_add_fp8_wire_norm_quant_inject_fp8(
                            sc_[g].d_hc_state, loc_y, tbo_[g].wire_in[mb], sc_[g].d_hc_inj, hc_inject_scale_,
                            hcs[g]->hc_norm, hcs[g]->inject.data,
                            d_norm_fp8, d_norm_sc, sc_[g].d_hc_inj,
                            M_h, cfg_.rms_norm_eps, hc_norm_offset_, hc_input_scale_, hc_full_norm_, comp_stream_[g]
                        );
                        __nv_bfloat16* loc_dst = tbo_[g].dma_tmp[mb] + (g == 1 ? (size_t)M_h * H : 0);
                        run_hc_read_gpu(g, *hcs[g], M_h, comp_stream_[g], loc_dst, false, true);
                        launch_pack_bf16_to_fp8_wire(loc_dst, tbo_[g].wire_out[mb] + ag_off, M_h, H, comp_stream_[g]);
                        Q4_CUDA_CHECK(cudaEventRecord(ev_comp_ready_[2 + mb][g], comp_stream_[g]));
                    }
                    comm_tbo_half_mb(mb, M_h, true, wait_prev_ag);
                };

                auto run_ple_sp2 = [&](int mb, int M_h, int cpos_mb) {
                    if (!ple_loaded_) return;
                    for (int g = 0; g < 2; ++g) {
                        bind_mb(g, mb);
                        Q4_CUDA_CHECK(cudaSetDevice(g));
                        auto& sc = sc_[g]; auto& gemm = *gemm_[g]; const auto& pw = ple_w_[g];
                        launch_dequant_ple_fp8_to_bf16(reinterpret_cast<const uint8_t*>(sc.d_ple_emb), sc.d_ple_u, M_h * 2048, ple_weight_scale_, comp_stream_[g]);
                        gemm.gemm(sc.d_ple_u, pw.key_proj, sc.d_ple_k, M_h, comp_stream_[g]);
                        gemm.gemm(sc.d_ple_u, pw.value_proj, sc.d_ple_v, M_h, comp_stream_[g]);
                        launch_grouped_rmsnorm_bf16(sc.d_ple_k, pw.norm_key, sc.d_ple_kn, M_h, 4, H, cfg_.rms_norm_eps, ple_norm_offset_, comp_stream_[g]);
                        launch_grouped_rmsnorm_bf16(sc.d_hc_state, pw.norm_query, sc.d_ple_qn, M_h, 4, H, cfg_.rms_norm_eps, ple_norm_offset_, comp_stream_[g]);
                        launch_ple_gate_conv_prep(sc.d_ple_kn, sc.d_ple_qn, sc.d_ple_v, pw.norm_conv, sc.d_ple_u, sc.d_ple_c, M_h, H, cfg_.rms_norm_eps, ple_norm_offset_, comp_stream_[g]);
                    }
                    // Exact causal dilated conv: GPU 0 [0..M_h) -> 144KB hist -> GPU 1 [M_h..2*M_h) -> 144KB hist -> GPU 0!
                    size_t hist_bytes = 9ULL * 8192 * 2;
                    Q4_CUDA_CHECK(cudaSetDevice(0));
                    bind_mb(0, mb);
                    launch_ple_dilated_conv_only(sc_[0].d_hc_state, sc_[0].d_ple_u, sc_[0].d_ple_c, ple_w_[0].conv1d_w, kv_[0].ple_hist + (size_t)slot_id * 9 * 8192, M_h, H, cpos_mb, comp_stream_[0]);
                    Q4_CUDA_CHECK(cudaMemcpyAsync(h_bcast_buf_, kv_[0].ple_hist + (size_t)slot_id * 9 * 8192, hist_bytes, cudaMemcpyDeviceToHost, comp_stream_[0]));
                    Q4_CUDA_CHECK(cudaEventRecord(ev_bcast_d2h_, comp_stream_[0]));

                    Q4_CUDA_CHECK(cudaSetDevice(1));
                    bind_mb(1, mb);
                    Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[1], ev_bcast_d2h_, 0));
                    Q4_CUDA_CHECK(cudaMemcpyAsync(kv_[1].ple_hist + (size_t)slot_id * 9 * 8192, h_bcast_buf_, hist_bytes, cudaMemcpyHostToDevice, comp_stream_[1]));
                    launch_ple_dilated_conv_only(sc_[1].d_hc_state, sc_[1].d_ple_u, sc_[1].d_ple_c, ple_w_[1].conv1d_w, kv_[1].ple_hist + (size_t)slot_id * 9 * 8192, M_h, H, cpos_mb + M_h, comp_stream_[1]);
                    Q4_CUDA_CHECK(cudaMemcpyAsync(h_bcast_buf_ + 9 * 8192, kv_[1].ple_hist + (size_t)slot_id * 9 * 8192, hist_bytes, cudaMemcpyDeviceToHost, comp_stream_[1]));
                    Q4_CUDA_CHECK(cudaEventRecord(ev_bcast_h2d_, comp_stream_[1]));

                    Q4_CUDA_CHECK(cudaSetDevice(0));
                    Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[0], ev_bcast_h2d_, 0));
                    Q4_CUDA_CHECK(cudaMemcpyAsync(kv_[0].ple_hist + (size_t)slot_id * 9 * 8192, h_bcast_buf_ + 9 * 8192, hist_bytes, cudaMemcpyHostToDevice, comp_stream_[0]));
                };

                // Prologue: Layer 0 Attn HC + Half-AG for mb=0 and mb=1
                kick_ag_sp2(0, M0_h, layers_[0][0].attn_hc, layers_[1][0].attn_hc, prev_sp2_active);
                kick_ag_sp2(1, M1_h, layers_[0][0].attn_hc, layers_[1][0].attn_hc, prev_sp2_active);

                bool idx_used_mb[2] = {false, false};
                auto run_attn_sp2_mb = [&](int mb, int Mm, int M_h, int cpos_mb, bool need_taps_mb, int l, int lin_i, int full_i, bool wait_prev_rs) {
                    int max_g_blks = (cpos_mb + Mm) >> 2;
                    int kv_blk_base = slots_[slot_id].kv_base >> 2;
                    int gpu_blk_cap = kv_[0].gpu_cap >> 2;
                    bool split_idx = layers_[0][l].is_full && (Mm >= 128) && (max_g_blks > 512) && (max_g_blks <= 65536) && (kv_blk_base + max_g_blks <= gpu_blk_cap);
                    if (split_idx) {
                        // MaYun V1.0.0: 0-ULP Exact BF16 SP2 Row-Sharded QSA Indexer + 1 MiB uint16 swap at +16 MiB offset (disjoint from Embed!)
                        size_t idx_elems = (size_t)M_h * 512;
                        size_t idx_bytes = idx_elems * sizeof(uint16_t); // 1.0 MiB at M=2048!
                        uint16_t* h_idx_base = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(h_bcast_dma_pin_) + 16ULL * 1024 * 1024);
                        uint16_t* h_idx0 = h_idx_base + (size_t)mb * 2 * idx_elems;
                        uint16_t* h_idx1 = h_idx0 + idx_elems;
                        for (int g = 0; g < 2; ++g) {
                            bind_mb(g, mb);
                            Q4_CUDA_CHECK(cudaSetDevice(g));
                            finish_ag_unpack_sp2(g, mb, M_h);
                            run_layer_single_seq_gpu(g, l, lin_i, full_i, slot_id, Mm, cpos_mb, false, false, (g == 1 && need_taps_mb), comp_stream_[g], true, 1);
                            uint16_t* d_u16_out = reinterpret_cast<uint16_t*>(sc_[g].d_moe_x_sorted);
                            launch_pack_i32_to_u16(sc_[g].d_idx_sel + (g == 1 ? idx_elems : 0), d_u16_out, (int)idx_elems, comp_stream_[g]);
                            if (idx_used_mb[mb]) Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[g], ev_idx_read_[mb][1 - g], 0));
                            Q4_CUDA_CHECK(cudaMemcpyAsync(g == 0 ? h_idx0 : h_idx1, d_u16_out, idx_bytes, cudaMemcpyDeviceToHost, comp_stream_[g]));
                            Q4_CUDA_CHECK(cudaEventRecord(ev_idx_done_[mb][g], comp_stream_[g]));
                        }
                        for (int g = 0; g < 2; ++g) {
                            bind_mb(g, mb);
                            Q4_CUDA_CHECK(cudaSetDevice(g));
                            Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[g], ev_idx_done_[mb][1 - g], 0));
                            uint16_t* d_u16_in = reinterpret_cast<uint16_t*>(sc_[g].d_moe_x_sorted) + idx_elems;
                            Q4_CUDA_CHECK(cudaMemcpyAsync(d_u16_in, g == 0 ? h_idx1 : h_idx0, idx_bytes, cudaMemcpyHostToDevice, comp_stream_[g]));
                            Q4_CUDA_CHECK(cudaEventRecord(ev_idx_read_[mb][g], comp_stream_[g]));
                            launch_unpack_u16_to_i32(d_u16_in, sc_[g].d_idx_sel + (g == 0 ? idx_elems : 0), (int)idx_elems, comp_stream_[g]);
                            run_layer_single_seq_gpu(g, l, lin_i, full_i, slot_id, Mm, cpos_mb, false, false, false, comp_stream_[g], true, 2);
                            pack_rs_ready_sp2(g, mb, M_h);
                        }
                        idx_used_mb[mb] = true;
                    } else {
                        for (int g = 0; g < 2; ++g) {
                            bind_mb(g, mb);
                            Q4_CUDA_CHECK(cudaSetDevice(g));
                            finish_ag_unpack_sp2(g, mb, M_h);
                            run_layer_single_seq_gpu(g, l, lin_i, full_i, slot_id, Mm, cpos_mb, false, false, (g == 1 && need_taps_mb), comp_stream_[g], true, 0);
                            pack_rs_ready_sp2(g, mb, M_h);
                        }
                    }
                    comm_tbo_half_mb(mb, M_h, false, wait_prev_rs);
                };

                int lin_i = 0, full_i = 0;
                for (int l = 0; l < cfg_.num_layers; ++l) {
                    // 1. Attn(0) -> kick RS(0)
                    run_attn_sp2_mb(0, M0, M0_h, cpos0, need_taps0, l, lin_i, full_i, l > 0 || prev_sp2_active);
                    // 2. Attn(1) (overlapped with RS(0)!) -> kick RS(1)
                    run_attn_sp2_mb(1, M1, M1_h, cpos1, need_taps1, l, lin_i, full_i, l > 0 || prev_sp2_active);

                    // 3. Fused Post-Attn(0) Inject + MLP_HC(0) on M0/2 -> kick AG(0)
                    wait_rs_and_kick_ag_sp2(0, M0_h, layers_[0][l].mlp_hc, layers_[1][l].mlp_hc, true);

                    // 4. Fused Post-Attn(1) Inject + MLP_HC(1) on M1/2 -> kick AG(1)
                    wait_rs_and_kick_ag_sp2(1, M1_h, layers_[0][l].mlp_hc, layers_[1][l].mlp_hc, true);

                    // 5. MLP_MoE(0) (overlapped with AG(1)!) -> kick RS(0)
                    bool exact_act = smart_precision_ && (l <= 1 || l >= cfg_.num_layers - 2);
                    for (int g = 0; g < 2; ++g) {
                        bind_mb(g, 0);
                        Q4_CUDA_CHECK(cudaSetDevice(g));
                        finish_ag_unpack_sp2(g, 0, M0_h);
                        run_mlp_moe_gpu(g, layers_[g][l], M0, tc0, false, comp_stream_[g], true, false, nullptr, exact_act);
                        pack_rs_ready_sp2(g, 0, M0_h);
                    }
                    comm_tbo_half_mb(0, M0_h, false, true);

                    // 6. MLP_MoE(1) (overlapped with RS(0)!) -> kick RS(1)
                    for (int g = 0; g < 2; ++g) {
                        bind_mb(g, 1);
                        Q4_CUDA_CHECK(cudaSetDevice(g));
                        finish_ag_unpack_sp2(g, 1, M1_h);
                        run_mlp_moe_gpu(g, layers_[g][l], M1, tc1, false, comp_stream_[g], true, false, nullptr, exact_act);
                        pack_rs_ready_sp2(g, 1, M1_h);
                    }
                    comm_tbo_half_mb(1, M1_h, false, true);

                    // 7 & 8. Post-MLP Inject (+ PLE if l+1==1) + Next Attn_HC -> kick AG (Fused when no PLE!)
                    bool next_has_ple = (l + 1 == cfg_.ple_layer_idx && ple_loaded_);
                    if (l + 1 < cfg_.num_layers && !next_has_ple) {
                        wait_rs_and_kick_ag_sp2(0, M0_h, layers_[0][l + 1].attn_hc, layers_[1][l + 1].attn_hc, true);
                        wait_rs_and_kick_ag_sp2(1, M1_h, layers_[0][l + 1].attn_hc, layers_[1][l + 1].attn_hc, true);
                    } else {
                        for (int g = 0; g < 2; ++g) {
                            bind_mb(g, 0); Q4_CUDA_CHECK(cudaSetDevice(g));
                            wait_rs_inject_sp2(g, 0, M0_h);
                        }
                        if (next_has_ple) run_ple_sp2(0, M0_h, cpos0);
                        if (l + 1 < cfg_.num_layers) kick_ag_sp2(0, M0_h, layers_[0][l + 1].attn_hc, layers_[1][l + 1].attn_hc, true);

                        for (int g = 0; g < 2; ++g) {
                            bind_mb(g, 1); Q4_CUDA_CHECK(cudaSetDevice(g));
                            wait_rs_inject_sp2(g, 1, M1_h);
                        }
                        if (next_has_ple) run_ple_sp2(1, M1_h, cpos1);
                        if (l + 1 < cfg_.num_layers) kick_ag_sp2(1, M1_h, layers_[0][l + 1].attn_hc, layers_[1][l + 1].attn_hc, true);
                    }

                    if (layers_[0][l].is_full) ++full_i; else ++lin_i;
                }

                // Restore original d_x_in pointers
                sc_[0].d_x_in = orig_x_in[0];
                sc_[1].d_x_in = orig_x_in[1];

                if (need_taps0 || need_taps1) {
                    Q4_CUDA_CHECK(cudaSetDevice(1));
                    if (need_taps0) dflash2_.append_target_hidden(d_dflash_taps_mb_[0], M0, cpos0, comp_stream_[1], slot_id);
                    if (need_taps1) dflash2_.append_target_hidden(d_dflash_taps_mb_[1], M1, cpos1, comp_stream_[1], slot_id);
                }

                if (out_prompt_logprobs) {
                    // Gather full hc_state[0..M) onto both GPUs once after all 40 layers for exact prompt logprobs!
                    auto gather_full_hc = [&](int mb, int Mm) {
                        int Mh = Mm >> 1;
                        size_t half_b = (size_t)Mh * 8192 * 2;
                        for (int g = 0; g < 2; ++g) { Q4_CUDA_CHECK(cudaSetDevice(g)); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[g])); }
                        Q4_CUDA_CHECK(cudaSetDevice(0));
                        Q4_CUDA_CHECK(cudaMemcpy(h_bcast_dma_pin_, tbo_[0].hc_state[mb], half_b, cudaMemcpyDeviceToHost));
                        Q4_CUDA_CHECK(cudaSetDevice(1));
                        Q4_CUDA_CHECK(cudaMemcpy(h_bcast_dma_pin_ + (size_t)Mh * 8192, tbo_[1].hc_state[mb], half_b, cudaMemcpyDeviceToHost));
                        Q4_CUDA_CHECK(cudaSetDevice(0));
                        Q4_CUDA_CHECK(cudaMemcpy(tbo_[0].hc_state[mb] + (size_t)Mh * 8192, h_bcast_dma_pin_ + (size_t)Mh * 8192, half_b, cudaMemcpyHostToDevice));
                        Q4_CUDA_CHECK(cudaSetDevice(1));
                        Q4_CUDA_CHECK(cudaMemcpy(tbo_[1].hc_state[mb], h_bcast_dma_pin_, (size_t)Mm * 8192 * 2, cudaMemcpyHostToDevice));
                    };
                    gather_full_hc(0, M0);
                    gather_full_hc(1, M1);
                    compute_chunk_prompt_logprobs(0, M0, tokens, off,      *out_prompt_logprobs);
                    compute_chunk_prompt_logprobs(1, M1, tokens, off + M0, *out_prompt_logprobs);
                    if (need_lm) {
                        for (int g = 0; g < 2; ++g) {
                            bind_mb(g, 1);
                            run_lm_head_gpu(g, 1, M1 - 1, topk, comp_stream_[g]);
                        }
                    }
                } else if (need_lm) {
                    // Only the very last token (row M1_h - 1 on GPU 1) is needed -> 16 KB copy (0.003 ms)!
                    size_t row_off_el = (size_t)(M1_h - 1) * 8192;
                    Q4_CUDA_CHECK(cudaSetDevice(1));
                    Q4_CUDA_CHECK(cudaMemcpyAsync(h_bcast_buf_, tbo_[1].hc_state[1] + row_off_el, 8192 * 2, cudaMemcpyDeviceToHost, comp_stream_[1]));
                    Q4_CUDA_CHECK(cudaEventRecord(ev_bcast_h2d_, comp_stream_[1]));
                    Q4_CUDA_CHECK(cudaSetDevice(0));
                    Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[0], ev_bcast_h2d_, 0));
                    Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[0].hc_state[1] + row_off_el, h_bcast_buf_, 8192 * 2, cudaMemcpyHostToDevice, comp_stream_[0]));
                    for (int g = 0; g < 2; ++g) {
                        bind_mb(g, 1);
                        run_lm_head_gpu(g, 1, M1_h - 1, topk, comp_stream_[g]);
                    }
                }
            } else {
                auto inject_tbo = [&](int g, int mb, int Mm) {
                    if (use_fp8_tbo) {
                        launch_hc_inject_add_fp8_wire(sc_[g].d_hc_state, sc_[g].d_y_out, tbo_[g].wire_in[mb], sc_[g].d_hc_inj, Mm, H, hc_inject_scale_, comp_stream_[g]);
                    } else {
                        launch_hc_inject_add_bf16(sc_[g].d_hc_state, sc_[g].d_y_out, sc_[g].d_dma_tmp, sc_[g].d_hc_inj, Mm, H, hc_inject_scale_, comp_stream_[g]);
                    }
                };
                auto pack_ready_tbo = [&](int g, int mb, int Mm) {
                    if (use_fp8_tbo) launch_pack_bf16_to_fp8_wire(sc_[g].d_y_out, tbo_[g].wire_out[mb], Mm, H, comp_stream_[g]);
                    Q4_CUDA_CHECK(cudaEventRecord(ev_comp_ready_[mb][g], comp_stream_[g]));
                };
                int lin_i = 0, full_i = 0;

                for (int l = 0; l < cfg_.num_layers; ++l) {
                    for (int g = 0; g < 2; ++g) {
                        bind_mb(g, 0);
                        Q4_CUDA_CHECK(cudaSetDevice(g));
                        if (l > 0) {
                            Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[g], ev_ar_done_[0][g], 0));
                            inject_tbo(g, 0, M0);
                            if (need_taps0 && g == 1 && dflash_tap_mode_ < 3) {
                                int ti = dflash_tap_idx_for_layer(l - 1);
                                if (ti >= 0) launch_tap_hc_state(sc_[1].d_hc_state, sc_[1].d_x_in, d_dflash_taps_gpu1_, M0, H, ti, dflash_tap_mode_, comp_stream_[1]);
                            }
                        }
                        run_layer_single_seq_gpu(g, l, lin_i, full_i, slot_id, M0, cpos0, false, false, (g == 1 && need_taps0), comp_stream_[g]);
                        pack_ready_tbo(g, 0, M0);
                    }
                    allreduce_tbo_mb(0, M0, l > 0);

                    for (int g = 0; g < 2; ++g) {
                        bind_mb(g, 1);
                        Q4_CUDA_CHECK(cudaSetDevice(g));
                        if (l > 0) {
                            Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[g], ev_ar_done_[1][g], 0));
                            inject_tbo(g, 1, M1);
                            if (need_taps1 && g == 1 && dflash_tap_mode_ < 3) {
                                int ti = dflash_tap_idx_for_layer(l - 1);
                                if (ti >= 0) launch_tap_hc_state(sc_[1].d_hc_state, sc_[1].d_x_in, d_dflash_taps_gpu1_, M1, H, ti, dflash_tap_mode_, comp_stream_[1]);
                            }
                        }
                        run_layer_single_seq_gpu(g, l, lin_i, full_i, slot_id, M1, cpos1, false, false, (g == 1 && need_taps1), comp_stream_[g]);
                        pack_ready_tbo(g, 1, M1);
                    }
                    allreduce_tbo_mb(1, M1, l > 0);

                    bool exact_act = smart_precision_ && (l <= 1 || l >= cfg_.num_layers - 2);
                    for (int g = 0; g < 2; ++g) {
                        bind_mb(g, 0);
                        Q4_CUDA_CHECK(cudaSetDevice(g));
                        Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[g], ev_ar_done_[0][g], 0));
                        inject_tbo(g, 0, M0);
                        run_mlp_moe_gpu(g, layers_[g][l], M0, tc0, false, comp_stream_[g], false, false, nullptr, exact_act);
                        pack_ready_tbo(g, 0, M0);
                    }
                    allreduce_tbo_mb(0, M0, true);

                    for (int g = 0; g < 2; ++g) {
                        bind_mb(g, 1);
                        Q4_CUDA_CHECK(cudaSetDevice(g));
                        Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[g], ev_ar_done_[1][g], 0));
                        inject_tbo(g, 1, M1);
                        run_mlp_moe_gpu(g, layers_[g][l], M1, tc1, false, comp_stream_[g], false, false, nullptr, exact_act);
                        pack_ready_tbo(g, 1, M1);
                    }
                    allreduce_tbo_mb(1, M1, true);

                    if (layers_[0][l].is_full) ++full_i; else ++lin_i;
                }

                for (int g = 0; g < 2; ++g) {
                    Q4_CUDA_CHECK(cudaSetDevice(g));
                    bind_mb(g, 0);
                    Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[g], ev_ar_done_[0][g], 0));
                    inject_tbo(g, 0, M0);
                    bind_mb(g, 1);
                    Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[g], ev_ar_done_[1][g], 0));
                    inject_tbo(g, 1, M1);
                }

                if (need_taps0 || need_taps1) {
                    Q4_CUDA_CHECK(cudaSetDevice(1));
                    if (need_taps0) dflash2_.append_target_hidden(d_dflash_taps_mb_[0], M0, cpos0, comp_stream_[1], slot_id);
                    if (need_taps1) dflash2_.append_target_hidden(d_dflash_taps_mb_[1], M1, cpos1, comp_stream_[1], slot_id);
                }

                if (out_prompt_logprobs) {
                    compute_chunk_prompt_logprobs(0, M0, tokens, off,      *out_prompt_logprobs);
                    compute_chunk_prompt_logprobs(1, M1, tokens, off + M0, *out_prompt_logprobs);
                }

                if (need_lm) {
                    for (int g = 0; g < 2; ++g) {
                        bind_mb(g, 1);
                        run_lm_head_gpu(g, 1, M1 - 1, topk, comp_stream_[g]);
                    }
                }
            }

            bool want_yield = (!is_last_chunk && should_yield && should_yield());
            int next_off = off + M_pair;
            int next_rem = end_pos - next_off;
            bool next_is_tbo = (!no_tbo && next_rem >= 384);
            bool zero_drain_next = (use_sp2 && !is_last_chunk && !want_yield && !out_prompt_logprobs && next_is_tbo);

            // MaYun V1.0.0: Overlap NEXT chunk's 20.5B Host-PLE + Host-Embed gather completely behind GPU execution!
            if (!is_last_chunk && !want_yield) {
                for (int g = 0; g < 2; ++g) {
                    if (ple_loaded_) Q4_CUDA_CHECK(cudaEventSynchronize(ev_ple_h2d_[g]));
                    if (zero_drain_next) Q4_CUDA_CHECK(cudaEventSynchronize(ev_emb_h2d_[g]));
                }
                if (next_is_tbo) {
                    int np = std::min(max_chunk_M_ * 2, next_rem);
                    int n0 = np / 2, n1 = np - n0;
                    if (ple_loaded_) {
                        gather_ple_embeddings_host(tokens, next_off,      n0, 0);
                        gather_ple_embeddings_host(tokens, next_off + n0, n1, 1);
                        ple_prefetched = true;
                    }
                    if (zero_drain_next) {
                        for (int m = 0; m < n0; ++m) { h_meta_toks_[m] = tokens[next_off + m]; h_meta_pos_[m] = next_off + m; h_meta_kvw_[m] = kv_base + next_off + m; }
                        for (int m = 0; m < n1; ++m) { h_meta_toks_[n0 + m] = tokens[next_off + n0 + m]; h_meta_pos_[n0 + m] = next_off + n0 + m; h_meta_kvw_[n0 + m] = kv_base + next_off + n0 + m; }
                        if (has_vision) memcpy(h_meta_mrope_, mrope_thw.data() + (size_t)next_off * 3, (size_t)np * 3 * sizeof(int32_t));
                        gather_emb_host(next_off, np);
                        emb_prefetched = true;
                    }
                } else if (ple_loaded_) {
                    int nm = std::min(max_chunk_M_, next_rem);
                    gather_ple_embeddings_host(tokens, next_off, nm, 0);
                    ple_prefetched = true;
                }
            }

            if (zero_drain_next) {
                // Zero-Drain Cross-Chunk Pipeline: GPUs stay 100% saturated with 0.0ms inter-chunk bubble!
                for (int g = 0; g < 2; ++g) bind_mb(g, 0);
                prev_sp2_active = true;
            } else {
                // Restore slot-0 pointers & sync all streams before remainder, yield, logprobs, or decode!
                for (int g = 0; g < 2; ++g) {
                    bind_mb(g, 0);
                    Q4_CUDA_CHECK(cudaSetDevice(g));
                    Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[g]));
                    Q4_CUDA_CHECK(cudaStreamSynchronize(comm_stream_[g]));
                    Q4_CUDA_CHECK(cudaStreamSynchronize(h2d_stream_[g]));
                }
                prev_sp2_active = false;
                if (off == 0 && chunk_len >= 4096) {
                    auto t_pf3 = std::chrono::steady_clock::now();
                    double ple_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
                    double emb_ms = std::chrono::duration<double, std::milli>(t_pf2 - t_pf1).count();
                    double gpu_ms = std::chrono::duration<double, std::milli>(t_pf3 - t_pf2).count();
                    printf("[Prefill-TBO] M=%d+%d | ple=%.1fms emb=%.1fms gpu+tbo=%.1fms -> %.0f tok/s\n",
                           M0, M1, ple_ms, emb_ms, gpu_ms, M_pair / std::max((ple_ms + emb_ms + gpu_ms) / 1000.0, 1e-6));
                    fflush(stdout);
                }
            }
            off += M_pair;
            if (want_yield) break;
            continue;
        }

        // Standard path for small chunks / remainder (< 384 tokens)
        int M = std::min(max_chunk_M_, rem);
        int cpos = off;
        bool is_last_chunk = (off + M >= end_pos);
        bool need_lm = (is_last_chunk && compute_last_logits);
        bool need_taps = (slot_id < DFlash2Drafter::MAX_DF2_SLOTS && dflash2_.is_loaded() && (cpos + M > end_pos - DFlash2Drafter::SLIDING_WIN));

        if (!ple_prefetched) gather_ple_embeddings_host(tokens, off, M, 0);
        ple_prefetched = false;
        for (int m = 0; m < M; ++m) { h_meta_toks_[m] = tokens[off + m]; h_meta_pos_[m] = cpos + m; h_meta_kvw_[m] = kv_base + cpos + m; }
        if (has_vision) {
            memcpy(h_meta_mrope_, mrope_thw.data() + (size_t)off * 3, (size_t)M * 3 * sizeof(int32_t));
            gather_emb_host(off, M);
        } else if (has_delta_mrope) {
            int rdelta = slots_[slot_id].rope_delta;
            for (int m = 0; m < M; ++m) {
                int rp = cpos + m + rdelta;
                h_meta_mrope_[m * 3 + 0] = rp;
                h_meta_mrope_[m * 3 + 1] = rp;
                h_meta_mrope_[m * 3 + 2] = rp;
            }
        }

        for (int g = 0; g < 2; ++g) {
            Q4_CUDA_CHECK(cudaSetDevice(g));
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_[g], h_meta_toks_, M * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
            Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_pos, h_meta_pos_, M * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
            if (has_vision || has_delta_mrope) Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_mrope_pos, h_meta_mrope_, (size_t)M * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
            Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_kv_write, h_meta_kvw_, M * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
            if (ple_loaded_) {
                Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_ple_emb, h_ple_gather_pin_[0][0], (size_t)M * 2048, cudaMemcpyHostToDevice, comp_stream_[g]));
            }
        }

        if (M <= 32 && need_lm && !out_prompt_logprobs && !has_vision) {
            run_tp2(
                [&]{ run_forward_single_seq_uva_gpu(0, slot_id, M, cpos, topk, false, false, comp_stream_[0]); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[0])); },
                [&]{
                    run_forward_single_seq_uva_gpu(1, slot_id, M, cpos, topk, false, need_taps, comp_stream_[1]);
                    if (need_taps) dflash2_.append_target_hidden(d_dflash_taps_gpu1_, M, cpos, comp_stream_[1], slot_id);
                    Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[1]));
                }
            );
            active_mrope_[0] = active_mrope_[1] = false;
            slots_[slot_id].seq_len = end_pos;
            if (out_done) *out_done = end_pos - chunk_off;
            auto all = merge_tp2_topk(M, topk);
            return std::vector<TopKCandidate>(all.begin() + (size_t)(M - 1) * topk, all.end());
        }

        for (int g = 0; g < 2; ++g) {
            Q4_CUDA_CHECK(cudaSetDevice(g));
            if (has_vision) {
                Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_y_out, h_bcast_dma_pin_, (size_t)M * H * 2, cudaMemcpyHostToDevice, comp_stream_[g]));
                launch_tile_bf16_to_hc4(sc_[g].d_y_out, sc_[g].d_hc_state, M, H, comp_stream_[g]);
            } else {
                launch_embed_tile_hc4(d_tok_ids_[g], h_embed_w_uva_, sc_[g].d_hc_state, M, H, comp_stream_[g]);
            }
        }

        bool use_tc_moe = (M >= 16 && !no_grp_moe);
        int lin_i = 0, full_i = 0;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            run_layer_single_seq_gpu(0, l, lin_i, full_i, slot_id, M, cpos, false, false, false, comp_stream_[0]);
            run_layer_single_seq_gpu(1, l, lin_i, full_i, slot_id, M, cpos, false, false, need_taps, comp_stream_[1]);
            allreduce_dma_bf16(M);
            bool exact_act = smart_precision_ && (l <= 1 || l >= cfg_.num_layers - 2);
            for (int g = 0; g < 2; ++g) {
                Q4_CUDA_CHECK(cudaSetDevice(g));
                launch_hc_inject_bf16(sc_[g].d_hc_state, sc_[g].d_y_out, sc_[g].d_hc_inj, M, H, hc_inject_scale_, comp_stream_[g]);
                run_mlp_moe_gpu(g, layers_[g][l], M, use_tc_moe, false, comp_stream_[g], false, false, nullptr, exact_act);
            }
            allreduce_dma_bf16(M);
            for (int g = 0; g < 2; ++g) {
                Q4_CUDA_CHECK(cudaSetDevice(g));
                launch_hc_inject_bf16(sc_[g].d_hc_state, sc_[g].d_y_out, sc_[g].d_hc_inj, M, H, hc_inject_scale_, comp_stream_[g]);
            }
            if (need_taps && dflash_tap_mode_ < 3) {
                int ti = dflash_tap_idx_for_layer(l);
                if (ti >= 0) {
                    Q4_CUDA_CHECK(cudaSetDevice(1));
                    launch_tap_hc_state(sc_[1].d_hc_state, sc_[1].d_x_in, d_dflash_taps_gpu1_, M, H, ti, dflash_tap_mode_, comp_stream_[1]);
                }
            }
            if (layers_[0][l].is_full) ++full_i; else ++lin_i;
        }

        if (need_taps) {
            Q4_CUDA_CHECK(cudaSetDevice(1));
            dflash2_.append_target_hidden(d_dflash_taps_gpu1_, M, cpos, comp_stream_[1], slot_id);
        }
        if (out_prompt_logprobs) {
            compute_chunk_prompt_logprobs(0, M, tokens, off, *out_prompt_logprobs);
        }
        if (need_lm) {
            run_lm_head_gpu(0, 1, M - 1, topk, comp_stream_[0]);
            run_lm_head_gpu(1, 1, M - 1, topk, comp_stream_[1]);
        }
        for (int g = 0; g < 2; ++g) { Q4_CUDA_CHECK(cudaSetDevice(g)); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[g])); }
        off += M;
    }
    active_mrope_[0] = active_mrope_[1] = false;
    slots_[slot_id].seq_len = off;
    if (out_done) *out_done = off - chunk_off;
    return (compute_last_logits && off >= end_pos) ? merge_tp2_topk(1, topk) : std::vector<TopKCandidate>{};
}

void Qwen4Engine::run_layer_packed_gpu(
    int gpu, int l, int lin_i, int full_i,
    const std::vector<PackedPrefillSeg>& segs, int M, bool capture_taps, cudaStream_t stream
) {
    Q4_CUDA_CHECK(cudaSetDevice(gpu));
    auto& sc = sc_[gpu];
    auto& gemm = *gemm_[gpu];
    const auto& lw = layers_[gpu][l];
    int H = cfg_.hidden_size;

    // 0. PLE Injection at Layer 1 (token-independent GEMM/norm once on M, causal dilated conv per segment!)
    if (l == cfg_.ple_layer_idx && ple_loaded_) {
        const auto& pw = ple_w_[gpu];
        launch_dequant_ple_fp8_to_bf16(reinterpret_cast<const uint8_t*>(sc.d_ple_emb), sc.d_ple_u, M * 2048, ple_weight_scale_, stream);
        gemm.gemm(sc.d_ple_u, pw.key_proj, sc.d_ple_k, M, stream);
        gemm.gemm(sc.d_ple_u, pw.value_proj, sc.d_ple_v, M, stream);
        launch_grouped_rmsnorm_bf16(sc.d_ple_k, pw.norm_key, sc.d_ple_kn, M, 4, H, cfg_.rms_norm_eps, ple_norm_offset_, stream);
        launch_grouped_rmsnorm_bf16(sc.d_hc_state, pw.norm_query, sc.d_ple_qn, M, 4, H, cfg_.rms_norm_eps, ple_norm_offset_, stream);
        launch_ple_gate_conv_prep(sc.d_ple_kn, sc.d_ple_qn, sc.d_ple_v, pw.norm_conv, sc.d_ple_u, sc.d_ple_c, M, H, cfg_.rms_norm_eps, ple_norm_offset_, stream);
        for (const auto& s : segs) {
            size_t roff = (size_t)s.tok_off * 8192;
            launch_ple_dilated_conv_only(
                sc.d_hc_state + roff, sc.d_ple_u + roff, sc.d_ple_c + roff,
                pw.conv1d_w, kv_[gpu].ple_hist + (size_t)s.slot_id * 9 * 8192,
                s.len, H, s.off, stream
            );
        }
    }

    // 1. Attention Hyper-Connection Read on ALL M packed tokens
    run_hc_read_gpu(gpu, lw.attn_hc, M, stream);

    if (capture_taps && gpu == 1 && (dflash_tap_mode_ == 3 || dflash_tap_mode_ == 4)) {
        int ti = dflash_tap_idx_for_layer(dflash_tap_mode_ == 3 ? (l - 1) : l);
        if (ti >= 0) launch_tap_hc_state(sc.d_hc_state, sc.d_x_in, d_dflash_taps_gpu1_, M, H, ti, 3, stream);
    }

    // 2. Sub-layer: GDN (30L) OR QSA Full Attention (10L)
    if (!lw.is_full) {
        gemm.quantize_act_fp8(sc.d_x_in, M, H, stream);
        gemm.gemm_fp8_prequant_raw(gemm.act_fp8_buf(), lw.lin.in_proj_qkv, sc.d_qkv_raw, M, stream);
        gemm.gemm_fp8_prequant_raw(gemm.act_fp8_buf(), lw.lin.in_proj_z,   sc.d_z,       M, stream);
        gemm.gemm(sc.d_x_in, lw.lin.in_proj_a, sc.d_a, M, stream);
        gemm.gemm(sc.d_x_in, lw.lin.in_proj_b, sc.d_b, M, stream);
        for (const auto& s : segs) {
            size_t qoff = (size_t)s.tok_off * qkv_lin_loc_;
            size_t aoff = (size_t)s.tok_off * 16;
            size_t ooff = (size_t)s.tok_off * (size_t)n_v_loc_ * 128;
            launch_gdn_conv1d_silu_scaled(
                sc.d_qkv_raw + qoff, gemm.act_scale_buf() + s.tok_off, lw.lin.in_proj_qkv.row_scale, lw.lin.conv1d_w,
                kv_[gpu].gdn_conv[lin_i] + (size_t)s.slot_id * 3 * qkv_lin_loc_,
                sc.d_qkv_conv + qoff, s.len, qkv_lin_loc_, s.off, 448.0f * 448.0f, stream
            );
            if (s.len >= 64) {
                launch_gdn_wy_chunked_single_seq(
                    sc.d_qkv_conv + qoff, sc.d_a + aoff, sc.d_b + aoff, lw.lin.A_log, lw.lin.dt_bias,
                    gdn_wy_[gpu], kv_[gpu].gdn_ssm[lin_i] + (size_t)s.slot_id * n_v_loc_ * 16384,
                    sc.d_attn_o + ooff, s.len, n_k_loc_, n_v_loc_, stream
                );
            } else {
                launch_gdn_recurrent_single_seq(
                    sc.d_qkv_conv + qoff, sc.d_a + aoff, sc.d_b + aoff, lw.lin.A_log, lw.lin.dt_bias,
                    kv_[gpu].gdn_ssm[lin_i] + (size_t)s.slot_id * n_v_loc_ * 16384,
                    sc.d_attn_o + ooff, s.len, n_k_loc_, n_v_loc_, 128, stream
                );
            }
        }
        launch_gdn_rmsnorm_gated_scaled(
            sc.d_attn_o, sc.d_z, gemm.act_scale_buf(), lw.lin.in_proj_z.row_scale,
            lw.lin.norm, M, n_v_loc_, 128, cfg_.rms_norm_eps, gdn_norm_offset_, 448.0f * 448.0f, stream
        );
        gemm.gemm_fp8(sc.d_attn_o, lw.lin.out_proj, sc.d_y_out, M, stream);
    } else {
        gemm.quantize_act_fp8(sc.d_x_in, M, H, stream);
        gemm.gemm_fp8_cached_act(lw.full.q_proj,      sc.d_qkv_raw, M, stream);
        gemm.gemm_fp8_cached_act(lw.full.k_proj,      sc.d_k_full,  M, stream);
        gemm.gemm_fp8_cached_act(lw.full.v_proj,      sc.d_v_full,  M, stream);
        gemm.gemm_fp8_cached_act(lw.full.idx_qk_proj, sc.d_idx_qk,  M, stream);
        launch_qsa_qkv_norm_rope_scatter(
            sc.d_qkv_raw, sc.d_k_full, sc.d_v_full, lw.full.q_norm, lw.full.k_norm,
            sc.d_pos, sc.d_kv_write, sc.d_q_full, sc.d_gate_full,
            kv_[gpu].k_cache[full_i], kv_[gpu].v_cache[full_i],
            kv_[gpu].k_scale[full_i], kv_[gpu].v_scale[full_i],
            kv_[gpu].k_uva[full_i], kv_[gpu].v_uva[full_i],
            kv_[gpu].k_scale_uva[full_i], kv_[gpu].v_scale_uva[full_i],
            kv_[gpu].gpu_cap, M, nqh_full_loc_, cfg_.head_dim, cfg_.rope_dim,
            cfg_.rms_norm_eps, cfg_.rope_theta, qk_norm_offset_, true, stream, nullptr
        );
        int gpu_blk_cap = kv_[gpu].gpu_cap >> 2;
        for (const auto& s : segs) {
            int kv_base = slots_[s.slot_id].kv_base;
            size_t qfoff = (size_t)s.tok_off * (size_t)nqh_full_loc_ * cfg_.head_dim;
            size_t ikoff = (size_t)s.tok_off * 640;
            size_t iqoff = (size_t)s.tok_off * 512;
            launch_qsa_indexer_update_single_seq(
                sc.d_idx_qk + ikoff, lw.full.idx_q_ln, lw.full.idx_k_ln, sc.d_pos + s.tok_off, sc.d_kv_write + s.tok_off,
                sc.d_idx_q + iqoff, kv_[gpu].k_idx_tail[full_i] + (size_t)s.slot_id * 4 * 128,
                kv_[gpu].k_idx_blk[full_i], kv_[gpu].k_idx_blk_uva[full_i],
                gpu_blk_cap, s.len, cfg_.rope_dim, cfg_.rms_norm_eps, cfg_.rope_theta, qk_norm_offset_, stream, nullptr
            );
            int max_g_blks = (s.off + s.len) >> 2;
            if (s.len >= 64 && max_g_blks > 512) {
                launch_qsa_indexer_select_top512_bf16_slice(
                    gemm, sc.d_idx_q + iqoff, kv_[gpu].k_idx_blk[full_i],
                    sc.d_pos + s.tok_off, sc.d_idx_sel + iqoff, sc.d_moe_x_sorted,
                    0, s.len, s.off, kv_base, stream, kv_[gpu].k_idx_blk_uva[full_i], gpu_blk_cap
                );
            } else if (s.len <= 16) {
                launch_qsa_indexer_select_top512_splitg(
                    sc.d_idx_q + iqoff, kv_[gpu].k_idx_blk[full_i], kv_[gpu].k_idx_blk_uva[full_i],
                    sc.d_pos + s.tok_off, sc.d_idx_sel + iqoff, sc.d_moe_x_sorted, s.len, kv_base, gpu_blk_cap, stream
                );
            } else {
                launch_qsa_indexer_select_top512_single_seq(
                    sc.d_idx_q + iqoff, kv_[gpu].k_idx_blk[full_i], kv_[gpu].k_idx_blk_uva[full_i],
                    sc.d_pos + s.tok_off, sc.d_idx_sel + iqoff, s.len, kv_base, gpu_blk_cap, stream
                );
            }
            if (s.len > 16) {
                launch_qsa_flash_attn_tc_single_seq(
                    sc.d_q_full + qfoff, sc.d_gate_full + qfoff,
                    kv_[gpu].k_cache[full_i], kv_[gpu].v_cache[full_i],
                    kv_[gpu].k_scale[full_i], kv_[gpu].v_scale[full_i],
                    kv_[gpu].k_uva[full_i], kv_[gpu].v_uva[full_i],
                    kv_[gpu].k_scale_uva[full_i], kv_[gpu].v_scale_uva[full_i],
                    sc.d_idx_sel + iqoff, sc.d_pos + s.tok_off, sc.d_attn_o + qfoff,
                    s.len, s.off, kv_base, kv_[gpu].gpu_cap, nqh_full_loc_, cfg_.head_dim, stream
                );
            } else {
                launch_qsa_flash_attn_splitkv_single(
                    sc.d_q_full + qfoff, sc.d_gate_full + qfoff,
                    kv_[gpu].k_cache[full_i], kv_[gpu].v_cache[full_i],
                    kv_[gpu].k_scale[full_i], kv_[gpu].v_scale[full_i],
                    kv_[gpu].k_uva[full_i], kv_[gpu].v_uva[full_i],
                    kv_[gpu].k_scale_uva[full_i], kv_[gpu].v_scale_uva[full_i],
                    sc.d_idx_sel + iqoff, sc.d_pos + s.tok_off, sc.d_moe_x_sorted, sc.d_attn_o + qfoff,
                    s.len, kv_base, kv_[gpu].gpu_cap, nqh_full_loc_, cfg_.head_dim, stream
                );
            }
        }
        gemm.gemm_fp8(sc.d_attn_o, lw.full.o_proj, sc.d_y_out, M, stream);
    }
}

std::vector<TopKCandidate> Qwen4Engine::prefill_packed_batch(
    std::vector<PackedPrefillSeg>& segs0,
    std::vector<PackedPrefillSeg>& segs1,
    int topk
) {
    int H = cfg_.hidden_size;
    active_mrope_[0] = active_mrope_[1] = false;
    static bool no_grp_moe = (getenv("MAYUN_NO_GROUPED_MOE") != nullptr && atoi(getenv("MAYUN_NO_GROUPED_MOE")) != 0);
    static bool use_fp8_tbo = !(getenv("MAYUN_FP8_TBO") != nullptr && atoi(getenv("MAYUN_FP8_TBO")) == 0);

    int M[2] = {0, 0};
    std::vector<PackedPrefillSeg>* mb_segs[2] = {&segs0, &segs1};
    bool need_taps[2] = {false, false};
    for (int mb = 0; mb < 2; ++mb) {
        for (auto& s : *mb_segs[mb]) {
            if (s.off == 0) reset_slot_state(s.slot_id);
            else sync_slot_ssm_to_primary(s.slot_id);
            invalidate_vram_kv_range(slots_[s.slot_id].kv_base, s.off, s.len);
            s.tok_off = M[mb];
            M[mb] += s.len;
            if (s.slot_id < DFlash2Drafter::MAX_DF2_SLOTS && dflash2_.is_loaded() &&
                s.off + s.len > (int)s.tokens->size() - DFlash2Drafter::SLIDING_WIN) {
                need_taps[mb] = true;
            }
        }
    }
    int M0 = M[0], M1 = M[1], M_tot = M0 + M1;

    // 1. Parallel Host PLE + Embedding Gather via persistent HostGatherPool (ZERO std::thread spawn!)
    if (ple_loaded_) {
        gather_ple_embeddings_packed(segs0, M0, 0);
        gather_ple_embeddings_packed(segs1, M1, 1);
    }
    for (int mb = 0; mb < 2; ++mb) {
        int base_r = (mb == 0) ? 0 : M0;
        for (const auto& s : *mb_segs[mb]) {
            int kv_base = slots_[s.slot_id].kv_base;
            const auto& toks = *s.tokens;
            for (int k = 0; k < s.len; ++k) {
                int r = base_r + s.tok_off + k;
                h_meta_toks_[r] = toks[s.off + k];
                h_meta_pos_[r]  = s.off + k;
                h_meta_kvw_[r]  = kv_base + s.off + k;
            }
        }
    }
    host_pool_.run(M_tot, 8, [&](int i0, int i1) {
        for (int i = i0; i < i1; ++i) {
            int32_t id = h_meta_toks_[i];
            if (id < 0 || id >= cfg_.vocab_size) id = 0;
            memcpy(h_bcast_dma_pin_ + (size_t)i * H, h_embed_w_uva_ + (size_t)id * H, (size_t)H * 2);
        }
    });

    // 2. Upload metadata, PLE, and embeddings to both GPUs (both micro-batches!)
    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].pos[0],      h_meta_pos_,      M0 * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
        Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].kv_write[0], h_meta_kvw_,      M0 * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
        Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].pos[1],      h_meta_pos_ + M0, M1 * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
        Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].kv_write[1], h_meta_kvw_ + M0, M1 * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
        if (ple_loaded_) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].ple_emb[0], h_ple_gather_pin_[0][0], (size_t)M0 * 2048, cudaMemcpyHostToDevice, comp_stream_[g]));
            Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].ple_emb[1], h_ple_gather_pin_[1][0], (size_t)M1 * 2048, cudaMemcpyHostToDevice, comp_stream_[g]));
        }
        Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].y_out[0], h_bcast_dma_pin_,                 (size_t)M0 * H * 2, cudaMemcpyHostToDevice, comp_stream_[g]));
        launch_tile_bf16_to_hc4(tbo_[g].y_out[0], tbo_[g].hc_state[0], M0, H, comp_stream_[g]);
        Q4_CUDA_CHECK(cudaMemcpyAsync(tbo_[g].y_out[1], h_bcast_dma_pin_ + (size_t)M0 * H, (size_t)M1 * H * 2, cudaMemcpyHostToDevice, comp_stream_[g]));
        launch_tile_bf16_to_hc4(tbo_[g].y_out[1], tbo_[g].hc_state[1], M1, H, comp_stream_[g]);
    }

    // 3. 40-Layer Dual-Microbatch FP8-Wire TBO Forward (100% PCIe AllReduce Overlap + TM=64 MoE Saturation!)
    auto inject_tbo = [&](int g, int mb, int Mm) {
        if (use_fp8_tbo) {
            launch_hc_inject_add_fp8_wire(sc_[g].d_hc_state, sc_[g].d_y_out, tbo_[g].wire_in[mb], sc_[g].d_hc_inj, Mm, H, hc_inject_scale_, comp_stream_[g]);
        } else {
            launch_hc_inject_add_bf16(sc_[g].d_hc_state, sc_[g].d_y_out, sc_[g].d_dma_tmp, sc_[g].d_hc_inj, Mm, H, hc_inject_scale_, comp_stream_[g]);
        }
    };
    auto pack_ready_tbo = [&](int g, int mb, int Mm) {
        if (use_fp8_tbo) launch_pack_bf16_to_fp8_wire(sc_[g].d_y_out, tbo_[g].wire_out[mb], Mm, H, comp_stream_[g]);
        Q4_CUDA_CHECK(cudaEventRecord(ev_comp_ready_[mb][g], comp_stream_[g]));
    };

    bool tc0 = (M0 >= 16 && !no_grp_moe);
    bool tc1 = (M1 >= 16 && !no_grp_moe);
    int lin_i = 0, full_i = 0;
    for (int l = 0; l < cfg_.num_layers; ++l) {
        for (int g = 0; g < 2; ++g) {
            bind_mb(g, 0);
            Q4_CUDA_CHECK(cudaSetDevice(g));
            if (l > 0) {
                Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[g], ev_ar_done_[0][g], 0));
                inject_tbo(g, 0, M0);
                if (need_taps[0] && g == 1 && dflash_tap_mode_ < 3) {
                    int ti = dflash_tap_idx_for_layer(l - 1);
                    if (ti >= 0) launch_tap_hc_state(sc_[1].d_hc_state, sc_[1].d_x_in, d_dflash_taps_gpu1_, M0, H, ti, dflash_tap_mode_, comp_stream_[1]);
                }
            }
            run_layer_packed_gpu(g, l, lin_i, full_i, segs0, M0, (g == 1 && need_taps[0]), comp_stream_[g]);
            pack_ready_tbo(g, 0, M0);
        }
        allreduce_tbo_mb(0, M0, l > 0);

        for (int g = 0; g < 2; ++g) {
            bind_mb(g, 1);
            Q4_CUDA_CHECK(cudaSetDevice(g));
            if (l > 0) {
                Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[g], ev_ar_done_[1][g], 0));
                inject_tbo(g, 1, M1);
                if (need_taps[1] && g == 1 && dflash_tap_mode_ < 3) {
                    int ti = dflash_tap_idx_for_layer(l - 1);
                    if (ti >= 0) launch_tap_hc_state(sc_[1].d_hc_state, sc_[1].d_x_in, d_dflash_taps_gpu1_, M1, H, ti, dflash_tap_mode_, comp_stream_[1]);
                }
            }
            run_layer_packed_gpu(g, l, lin_i, full_i, segs1, M1, (g == 1 && need_taps[1]), comp_stream_[g]);
            pack_ready_tbo(g, 1, M1);
        }
        allreduce_tbo_mb(1, M1, l > 0);

        bool exact_act = smart_precision_ && (l <= 1 || l >= cfg_.num_layers - 2);
        for (int g = 0; g < 2; ++g) {
            bind_mb(g, 0);
            Q4_CUDA_CHECK(cudaSetDevice(g));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[g], ev_ar_done_[0][g], 0));
            inject_tbo(g, 0, M0);
            run_mlp_moe_gpu(g, layers_[g][l], M0, tc0, false, comp_stream_[g], false, false, nullptr, exact_act);
            pack_ready_tbo(g, 0, M0);
        }
        allreduce_tbo_mb(0, M0, true);

        for (int g = 0; g < 2; ++g) {
            bind_mb(g, 1);
            Q4_CUDA_CHECK(cudaSetDevice(g));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[g], ev_ar_done_[1][g], 0));
            inject_tbo(g, 1, M1);
            run_mlp_moe_gpu(g, layers_[g][l], M1, tc1, false, comp_stream_[g], false, false, nullptr, exact_act);
            pack_ready_tbo(g, 1, M1);
        }
        allreduce_tbo_mb(1, M1, true);

        if (layers_[0][l].is_full) ++full_i; else ++lin_i;
    }

    // 4. Final AllReduce inject + DFlash2 target taps per slot + Batched Certified-Q2 LM-Head for completing prompts!
    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        bind_mb(g, 0);
        Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[g], ev_ar_done_[0][g], 0));
        inject_tbo(g, 0, M0);
        bind_mb(g, 1);
        Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[g], ev_ar_done_[1][g], 0));
        inject_tbo(g, 1, M1);
    }

    if (need_taps[0] || need_taps[1]) {
        Q4_CUDA_CHECK(cudaSetDevice(1));
        for (int mb = 0; mb < 2; ++mb) {
            if (!need_taps[mb]) continue;
            for (const auto& s : *mb_segs[mb]) {
                if (s.slot_id < DFlash2Drafter::MAX_DF2_SLOTS &&
                    s.off + s.len > (int)s.tokens->size() - DFlash2Drafter::SLIDING_WIN) {
                    dflash2_.append_target_hidden(d_dflash_taps_mb_[mb] + (size_t)s.tok_off * 10240, s.len, s.off, comp_stream_[1], s.slot_id);
                }
            }
        }
    }

    int W = 0;
    for (int mb = 0; mb < 2; ++mb) {
        for (const auto& s : *mb_segs[mb]) {
            slots_[s.slot_id].seq_len = s.off + s.len;
            if (s.want_lm) {
                int last_row = s.tok_off + s.len - 1;
                for (int g = 0; g < 2; ++g) {
                    Q4_CUDA_CHECK(cudaSetDevice(g));
                    __nv_bfloat16* dst = tbo_[g].hc_state[0] + (size_t)W * 8192;
                    const __nv_bfloat16* src = tbo_[g].hc_state[mb] + (size_t)last_row * 8192;
                    if (dst != src) {
                        Q4_CUDA_CHECK(cudaMemcpyAsync(dst, src, 8192ULL * 2, cudaMemcpyDeviceToDevice, comp_stream_[g]));
                    }
                }
                ++W;
            }
        }
    }
    if (W > 0) {
        for (int g = 0; g < 2; ++g) {
            bind_mb(g, 0);
            run_lm_head_gpu(g, W, 0, topk, comp_stream_[g]);
        }
    }
    for (int g = 0; g < 2; ++g) {
        bind_mb(g, 0);
        Q4_CUDA_CHECK(cudaSetDevice(g));
        Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[g]));
        Q4_CUDA_CHECK(cudaStreamSynchronize(comm_stream_[g]));
        Q4_CUDA_CHECK(cudaStreamSynchronize(h2d_stream_[g]));
    }
    return (W > 0) ? merge_tp2_topk(W, topk) : std::vector<TopKCandidate>{};
}

std::vector<TopKCandidate> Qwen4Engine::forward_single_seq(
    int slot_id, const std::vector<int32_t>& tokens, int start_pos, int topk,
    const std::vector<int32_t>* full_history_for_ple
) {
    sync_slot_ssm_to_primary(slot_id);
    int M = (int)tokens.size();
    int kv_base = slots_[slot_id].kv_base;
    invalidate_vram_kv_range(kv_base, start_pos, M);
    int rdelta = slots_[slot_id].rope_delta;
    bool has_mrope = (rdelta != 0);
    if (ple_loaded_) {
        if (full_history_for_ple && (int)full_history_for_ple->size() >= start_pos + M) {
            gather_ple_embeddings_host(*full_history_for_ple, start_pos, M);
        } else {
            gather_ple_embeddings_host(tokens, 0, M);
        }
    }
    for (int m = 0; m < M; ++m) {
        h_meta_toks_[m] = tokens[m]; h_meta_pos_[m] = start_pos + m; h_meta_kvw_[m] = kv_base + start_pos + m;
        if (has_mrope) {
            int rp = start_pos + m + rdelta;
            h_meta_mrope_[m * 3 + 0] = rp; h_meta_mrope_[m * 3 + 1] = rp; h_meta_mrope_[m * 3 + 2] = rp;
        }
    }
    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        active_mrope_[g] = has_mrope;
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_[g], h_meta_toks_, M * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
        Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_pos, h_meta_pos_, M * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
        if (has_mrope) Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_mrope_pos, h_meta_mrope_, M * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
        Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_kv_write, h_meta_kvw_, M * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
        if (ple_loaded_) Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_ple_emb, h_ple_gather_pin_[0][0], (size_t)M * 2048, cudaMemcpyHostToDevice, comp_stream_[g]));
    }

    // Lockstep CUDA Graph capture for M=1 decode (zero std::thread spawn on graph hit!)
    bool cap_taps = (slot_id < DFlash2Drafter::MAX_DF2_SLOTS && dflash2_.is_loaded());
    bool can_graph = (M == 1 && start_pos > 0);
    uint64_t gkey = (has_mrope ? (1ULL << 59) : 0ULL) | (cap_taps ? (1ULL << 57) : 0ULL) | ((uint64_t)slot_id << 32) | ((uint64_t)M << 16) | ((uint64_t)topk << 4) | 1ULL;
    if (can_graph && graph_cache_[0].count(gkey) && graph_cache_[1].count(gkey)) {
        cudaGraphExec_t e0 = graph_cache_[0][gkey], e1 = graph_cache_[1][gkey];
        Q4_CUDA_CHECK(cudaSetDevice(0)); Q4_CUDA_CHECK(cudaGraphLaunch(e0, comp_stream_[0]));
        Q4_CUDA_CHECK(cudaSetDevice(1)); Q4_CUDA_CHECK(cudaGraphLaunch(e1, comp_stream_[1]));
        Q4_CUDA_CHECK(cudaSetDevice(0)); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[0]));
        Q4_CUDA_CHECK(cudaSetDevice(1)); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[1]));
    } else {
        run_tp2(
            [&]{ run_forward_single_seq_uva_gpu(0, slot_id, M, start_pos, topk, false, false,    comp_stream_[0]); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[0])); },
            [&]{ run_forward_single_seq_uva_gpu(1, slot_id, M, start_pos, topk, false, cap_taps, comp_stream_[1]); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[1])); }
        );
        if (can_graph) {
            for (int g = 0; g < 2; ++g) {
                Q4_CUDA_CHECK(cudaSetDevice(g));
                cudaGraph_t gr;
                Q4_CUDA_CHECK(cudaStreamBeginCapture(comp_stream_[g], cudaStreamCaptureModeRelaxed));
                run_forward_single_seq_uva_gpu(g, slot_id, 1, 1, topk, false, (g == 1 && cap_taps), comp_stream_[g]);
                Q4_CUDA_CHECK(cudaStreamEndCapture(comp_stream_[g], &gr));
                cudaGraphExec_t ex;
                Q4_CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
                cudaGraphDestroy(gr);
                graph_cache_[g][gkey] = ex;
            }
        }
    }
    if (cap_taps) {
        dflash2_.append_target_hidden(d_dflash_taps_gpu1_, M, start_pos, comp_stream_[1], slot_id);
    }
    active_mrope_[0] = active_mrope_[1] = false;
    slots_[slot_id].seq_len = start_pos + M;
    return merge_tp2_topk(M, topk);
}

std::vector<TopKCandidate> Qwen4Engine::decode_batch(
    const std::vector<int>& slot_ids,
    const std::vector<int32_t>& tokens,
    const std::vector<int32_t>& positions,
    const std::vector<std::pair<int32_t, int32_t>>& prev2_tokens,
    int topk
) {
    int B = (int)slot_ids.size();
    for (int i = 0; i < B; ++i) {
        sync_slot_ssm_to_primary(slot_ids[i]);
        invalidate_vram_kv_range(slots_[slot_ids[i]].kv_base, positions[i], 1);
    }
    if (B > 64) {
        fprintf(stderr, "[MaYun V1.0.0] FATAL: decode_batch B=%d exceeds 64-row UVA staging buffer\n", B);
        std::abort();
    }
    int H = cfg_.hidden_size;
    if (ple_loaded_) gather_ple_embeddings_batched(tokens, prev2_tokens);

    bool any_mrope = false;
    for (int i = 0; i < B; ++i) {
        if (slots_[slot_ids[i]].rope_delta != 0) any_mrope = true;
    }
    for (int i = 0; i < B; ++i) {
        h_meta_toks_[i] = tokens[i];
        h_meta_pos_[i]  = positions[i];
        h_meta_sids_[i] = slot_ids[i];
        h_meta_kvb_[i]  = slots_[slot_ids[i]].kv_base;
        h_meta_kvw_[i]  = h_meta_kvb_[i] + positions[i];
        if (any_mrope) {
            int rp = positions[i] + slots_[slot_ids[i]].rope_delta;
            h_meta_mrope_[i * 3 + 0] = rp; h_meta_mrope_[i * 3 + 1] = rp; h_meta_mrope_[i * 3 + 2] = rp;
        }
    }
    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        active_mrope_[g] = any_mrope;
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_[g], h_meta_toks_, B * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
        Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_pos, h_meta_pos_, B * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
        if (any_mrope) Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_mrope_pos, h_meta_mrope_, B * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
        Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_kv_write, h_meta_kvw_, B * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
        Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_kv_base, h_meta_kvb_, B * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
        Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_slot_ids, h_meta_sids_, B * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[g]));
        if (ple_loaded_) Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_ple_emb, h_ple_gather_pin_[0][g], (size_t)B * 2048, cudaMemcpyHostToDevice, comp_stream_[g]));
    }

    auto run_b_gpu = [&](int gpu, cudaStream_t stream) {
        Q4_CUDA_CHECK(cudaSetDevice(gpu));
        auto& sc = sc_[gpu]; auto& gemm = *gemm_[gpu];
        launch_embed_tile_hc4(d_tok_ids_[gpu], h_embed_w_uva_, sc.d_hc_state, B, H, stream);
        int lin_i = 0, full_i = 0;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto& lw = layers_[gpu][l];
            if (l == cfg_.ple_layer_idx && ple_loaded_) {
                const auto& pw = ple_w_[gpu];
                launch_dequant_ple_fp8_to_bf16(reinterpret_cast<const uint8_t*>(sc.d_ple_emb), sc.d_ple_u, B * 2048, ple_weight_scale_, stream);
                gemm.gemm(sc.d_ple_u, pw.key_proj, sc.d_ple_k, B, stream);
                gemm.gemm(sc.d_ple_u, pw.value_proj, sc.d_ple_v, B, stream);
                launch_grouped_rmsnorm_bf16(sc.d_ple_k, pw.norm_key, sc.d_ple_kn, B, 4, H, cfg_.rms_norm_eps, ple_norm_offset_, stream);
                launch_grouped_rmsnorm_bf16(sc.d_hc_state, pw.norm_query, sc.d_ple_qn, B, 4, H, cfg_.rms_norm_eps, ple_norm_offset_, stream);
                launch_ple_gate_conv_inject_batched(
                    sc.d_hc_state, sc.d_ple_kn, sc.d_ple_qn, sc.d_ple_v,
                    pw.norm_conv, pw.conv1d_w, kv_[gpu].ple_hist,
                    sc.d_slot_ids, sc.d_pos, sc.d_ple_u, sc.d_ple_c,
                    B, H, cfg_.rms_norm_eps, ple_norm_offset_, stream
                );
            }
            bool attn_normed = (l > 0 && !hc_full_norm_ && !(l == cfg_.ple_layer_idx && ple_loaded_));
            run_hc_read_gpu(gpu, lw.attn_hc, B, stream, nullptr, attn_normed);

            if (gpu == 1 && dflash2_.is_loaded() && (dflash_tap_mode_ == 3 || dflash_tap_mode_ == 4)) {
                int ti = dflash_tap_idx_for_layer(dflash_tap_mode_ == 3 ? (l - 1) : l);
                if (ti >= 0) launch_tap_hc_state(sc.d_hc_state, sc.d_x_in, d_dflash_taps_gpu1_, B, H, ti, 3, stream);
            }

            if (!lw.is_full) {
                gemm.gemm_fp8(sc.d_x_in, lw.lin.in_proj_qkv, sc.d_qkv_raw, B, stream);
                gemm.gemm_fp8(sc.d_x_in, lw.lin.in_proj_z, sc.d_z, B, stream);
                gemm.gemm(sc.d_x_in, lw.lin.in_proj_a, sc.d_a, B, stream);
                gemm.gemm(sc.d_x_in, lw.lin.in_proj_b, sc.d_b, B, stream);
                launch_gdn_conv1d_silu_batched(sc.d_qkv_raw, lw.lin.conv1d_w, kv_[gpu].gdn_conv[lin_i], sc.d_slot_ids, sc.d_pos, sc.d_qkv_conv, B, qkv_lin_loc_, stream);
                launch_gdn_recurrent_batched(sc.d_qkv_conv, sc.d_a, sc.d_b, lw.lin.A_log, lw.lin.dt_bias, kv_[gpu].gdn_ssm[lin_i], sc.d_slot_ids, sc.d_attn_o, B, n_k_loc_, n_v_loc_, 128, stream);
                launch_gdn_rmsnorm_gated(sc.d_attn_o, sc.d_z, lw.lin.norm, B, n_v_loc_, 128, cfg_.rms_norm_eps, gdn_norm_offset_, stream);
                gemm.gemm_fp8(sc.d_attn_o, lw.lin.out_proj, sc.d_y_out, B, stream);
            } else {
                gemm.gemm_fp8(sc.d_x_in, lw.full.q_proj, sc.d_qkv_raw, B, stream);
                gemm.gemm_fp8(sc.d_x_in, lw.full.k_proj, sc.d_k_full, B, stream);
                gemm.gemm_fp8(sc.d_x_in, lw.full.v_proj, sc.d_v_full, B, stream);
                gemm.gemm_fp8(sc.d_x_in, lw.full.idx_qk_proj, sc.d_idx_qk, B, stream);
                const int32_t* mrp_b = any_mrope ? sc.d_mrope_pos : nullptr;
                launch_qsa_qkv_norm_rope_scatter(
                    sc.d_qkv_raw, sc.d_k_full, sc.d_v_full, lw.full.q_norm, lw.full.k_norm,
                    sc.d_pos, sc.d_kv_write, sc.d_q_full, sc.d_gate_full,
                    kv_[gpu].k_cache[full_i], kv_[gpu].v_cache[full_i],
                    kv_[gpu].k_scale[full_i], kv_[gpu].v_scale[full_i],
                    nullptr, nullptr, nullptr, nullptr, kv_[gpu].gpu_cap, B, nqh_full_loc_,
                    cfg_.head_dim, cfg_.rope_dim, cfg_.rms_norm_eps, cfg_.rope_theta, qk_norm_offset_, true, stream, mrp_b
                );
                launch_qsa_indexer_update_batched(sc.d_idx_qk, lw.full.idx_q_ln, lw.full.idx_k_ln, sc.d_slot_ids, sc.d_pos, sc.d_kv_write, sc.d_idx_q, kv_[gpu].k_idx_tail[full_i], kv_[gpu].k_idx_blk[full_i], B, cfg_.rope_dim, cfg_.rms_norm_eps, cfg_.rope_theta, qk_norm_offset_, stream, mrp_b);
                launch_qsa_indexer_select_top512_batched_splitg(sc.d_idx_q, kv_[gpu].k_idx_blk[full_i], sc.d_pos, sc.d_kv_base, sc.d_idx_sel, sc.d_moe_x_sorted, B, kv_[gpu].gpu_cap >> 2, stream);
                launch_qsa_flash_attn_splitkv_batched(
                    sc.d_q_full, sc.d_gate_full, kv_[gpu].k_cache[full_i], kv_[gpu].v_cache[full_i],
                    kv_[gpu].k_scale[full_i], kv_[gpu].v_scale[full_i],
                    sc.d_idx_sel, sc.d_pos, sc.d_kv_base, sc.d_moe_x_sorted, sc.d_attn_o, B, nqh_full_loc_, cfg_.head_dim, stream
                );
                gemm.gemm_fp8(sc.d_attn_o, lw.full.o_proj, sc.d_y_out, B, stream);
            }
            bool fp8_wire = (use_uva_fp8_ar_ && B >= 4);
            launch_uva_allreduce_hc_inject_rmsnorm(
                sc.d_hc_state, sc.d_y_out, sc.d_hc_inj,
                (!hc_full_norm_ ? lw.mlp_hc.hc_norm : nullptr), sc.d_hc_normed,
                h_ar_buf_[gpu], h_ar_buf_[1 - gpu], h_ar_flag_[gpu], h_ar_flag_[1 - gpu], d_ar_step_[gpu],
                B, H, hc_inject_scale_, cfg_.rms_norm_eps, hc_norm_offset_, fp8_wire, stream,
                lw.mlp_hc.down.data, (uint32_t)((size_t)lw.mlp_hc.down.N * lw.mlp_hc.down.K)
            );
            const __nv_bfloat16* next_norm = nullptr;
            if (!hc_full_norm_) {
                if (l + 1 < cfg_.num_layers) {
                    if (!(l + 1 == cfg_.ple_layer_idx && ple_loaded_)) {
                        next_norm = layers_[gpu][l + 1].attn_hc.hc_norm;
                    }
                } else {
                    next_norm = final_hc_mixer_[gpu].hc_norm;
                }
            }
            run_mlp_moe_gpu(gpu, lw, B, (B >= 2), true, stream, false, !hc_full_norm_, next_norm);
            if (gpu == 1 && dflash2_.is_loaded() && dflash_tap_mode_ < 3) {
                int ti = dflash_tap_idx_for_layer(l);
                if (ti >= 0) launch_tap_hc_state(sc.d_hc_state, sc.d_x_in, d_dflash_taps_gpu1_, B, H, ti, dflash_tap_mode_, stream);
            }
            if (lw.is_full) ++full_i; else ++lin_i;
        }
        run_lm_head_gpu(gpu, B, 0, topk, stream, !hc_full_norm_);
    };

    // Lockstep CUDA Graph capture for Batched Decode (zero std::thread spawn on graph hit!)
    uint64_t gkey = (1ULL << 60) | (any_mrope ? (1ULL << 59) : 0ULL) | ((uint64_t)B << 16) | ((uint64_t)topk << 4) | 2ULL;
    if (graph_cache_[0].count(gkey) && graph_cache_[1].count(gkey)) {
        cudaGraphExec_t e0 = graph_cache_[0][gkey], e1 = graph_cache_[1][gkey];
        Q4_CUDA_CHECK(cudaSetDevice(0)); Q4_CUDA_CHECK(cudaGraphLaunch(e0, comp_stream_[0]));
        Q4_CUDA_CHECK(cudaSetDevice(1)); Q4_CUDA_CHECK(cudaGraphLaunch(e1, comp_stream_[1]));
        Q4_CUDA_CHECK(cudaSetDevice(0)); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[0]));
        Q4_CUDA_CHECK(cudaSetDevice(1)); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[1]));
    } else {
        run_tp2(
            [&]{ run_b_gpu(0, comp_stream_[0]); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[0])); },
            [&]{ run_b_gpu(1, comp_stream_[1]); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[1])); }
        );
        for (int g = 0; g < 2; ++g) {
            Q4_CUDA_CHECK(cudaSetDevice(g));
            cudaGraph_t gr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(comp_stream_[g], cudaStreamCaptureModeRelaxed));
            run_b_gpu(g, comp_stream_[g]);
            Q4_CUDA_CHECK(cudaStreamEndCapture(comp_stream_[g], &gr));
            cudaGraphExec_t ex;
            Q4_CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
            cudaGraphDestroy(gr);
            graph_cache_[g][gkey] = ex;
        }
    }
    active_mrope_[0] = active_mrope_[1] = false;
    if (dflash2_.is_loaded()) {
        // Keep ALL slots < MAX_DF2_SLOTS 100% continuous in DFlash2 KV cache (ZERO holes when interleaving prefill+decode!)
        bool all_spec = (B <= DFlash2Drafter::MAX_DF2_SLOTS);
        if (all_spec) {
            for (int i = 0; i < B; ++i) if (slot_ids[i] >= DFlash2Drafter::MAX_DF2_SLOTS) { all_spec = false; break; }
        }
        if (all_spec) {
            int32_t sids_b[DFlash2Drafter::MAX_DF2_SLOTS], pos_b[DFlash2Drafter::MAX_DF2_SLOTS], nc_b[DFlash2Drafter::MAX_DF2_SLOTS];
            for (int i = 0; i < B; ++i) { sids_b[i] = slot_ids[i]; pos_b[i] = positions[i]; nc_b[i] = 1; }
            dflash2_.append_target_hidden_batch(d_dflash_taps_gpu1_, B, 1, sids_b, pos_b, nc_b, comp_stream_[1]);
        } else {
            for (int i = 0; i < B; ++i) {
                if (slot_ids[i] < DFlash2Drafter::MAX_DF2_SLOTS) {
                    dflash2_.append_target_hidden(d_dflash_taps_gpu1_ + (size_t)i * 10240, 1, positions[i], comp_stream_[1], slot_ids[i]);
                }
            }
        }
    }
    for (int i = 0; i < B; ++i) slots_[slot_ids[i]].seq_len = positions[i] + 1;
    return merge_tp2_topk(B, topk);
}

std::vector<int32_t> Qwen4Engine::generate_single(
    int slot_id, const std::vector<int32_t>& prompt, int32_t first_token,
    int max_new_tokens, float temperature, float top_p, GenStats* stats,
    std::function<bool(int32_t)> on_token, bool ignore_eos
) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> full_seq = prompt;
    std::vector<int32_t> gen;
    gen.reserve(max_new_tokens);
    gen.push_back(first_token);
    full_seq.push_back(first_token);
    if (on_token && !on_token(first_token)) {
        if (stats) { stats->tokens_generated = 1; }
        return gen;
    }
    if ((!ignore_eos && (first_token == cfg_.eos_token_id || first_token == cfg_.im_end_id)) || max_new_tokens <= 1) {
        if (stats) { stats->tokens_generated = 1; }
        return gen;
    }

    int topk = (temperature <= 1e-5f) ? 4 : 64;
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();

    int pos = (int)prompt.size();
    int32_t cur = first_token;

    // MaYun V1.0.0 Hybrid CopyWin(K<=15) + Survival-K Ping-Pong DFlash2 Speculative Loop!
    if (dflash_enabled_ && dflash2_.is_loaded() && slot_id < MAX_SPEC_SLOTS && max_new_tokens >= 4 && pos > 0) {
        int steps = 0, total_accepted = 0, m5_steps = 0, m8_steps = 0;
        double ema_acc = 4.0;
        double ms_draft = 0.0, ms_verify = 0.0, ms_rb = 0.0;
        DualSamDrafter sam;
        sam.ingest(full_seq);
        int32_t committed[16];
        bool stop_now = false;
        while (!stop_now && (int)gen.size() + 3 <= max_new_tokens && pos + 8 < slots_[slot_id].kv_cap) {
            double d_ms = 0.0, v_ms = 0.0, r_ms = 0.0;
            int vM = 8;
            int rem_draft = std::max(1, max_new_tokens - (int)gen.size() - 1);
            int n_commit = step_dflash2_single(
                slot_id, full_seq, cur, pos, temperature, top_p, rng, &sam,
                committed, &ema_acc, &d_ms, &v_ms, &r_ms, &vM, rem_draft
            );
            ++steps;
            total_accepted += n_commit;
            if (vM <= 5) ++m5_steps; else ++m8_steps;
            ms_draft += d_ms; ms_verify += v_ms; ms_rb += r_ms;
            pos += n_commit;
            cur = committed[n_commit - 1];

            for (int i = 0; i < n_commit; ++i) {
                int32_t tok = committed[i];
                gen.push_back(tok);
                if ((on_token && !on_token(tok)) || (!ignore_eos && (tok == cfg_.eos_token_id || tok == cfg_.im_end_id)) || (int)gen.size() >= max_new_tokens) {
                    stop_now = true; break;
                }
            }
            double min_acc = (temperature > 1e-5f) ? 1.45 : 1.40;
            double avg_acc = (steps > 0) ? ((double)total_accepted / steps) : 4.0;
            if (!stop_now && steps >= 10 && ema_acc < min_acc && avg_acc < min_acc + 0.15) break;
        }
        if (dflash_stats_ && steps > 0) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            printf("[DFlash2+SAM v16.0] T=%.2f steps=%d (M<=5:%d M>=8:%d) avg_acc=%.2f | draft=%.2fms ver=%.2fms rb=%.2fms | gen=%zu in %.1fms (%.1f tok/s)\n",
                   temperature, steps, m5_steps, m8_steps, (double)total_accepted / steps, ms_draft / steps, ms_verify / steps, ms_rb / steps,
                   gen.size(), ms, gen.size() / std::max(ms / 1000.0, 1e-6));
            fflush(stdout);
        }
        if (stop_now) {
            if (stats) {
                stats->tokens_generated = (int)gen.size();
                stats->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                stats->tok_per_sec = stats->tokens_generated / std::max(stats->total_ms / 1000.0, 1e-6);
            }
            return gen;
        }
    }

    while ((int)gen.size() < max_new_tokens && pos < slots_[slot_id].kv_cap - 2) {
        auto top = forward_single_seq(slot_id, {cur}, pos, topk, &full_seq);
        int32_t nxt = sample_topk_candidates(top.data(), topk, temperature, top_p, rng);
        gen.push_back(nxt);
        full_seq.push_back(nxt);
        ++pos;
        cur = nxt;
        if (on_token && !on_token(nxt)) break;
        if (!ignore_eos && (nxt == cfg_.eos_token_id || nxt == cfg_.im_end_id)) break;
    }

    if (stats) {
        stats->tokens_generated = (int)gen.size();
        stats->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats->tok_per_sec = stats->tokens_generated / std::max(stats->total_ms / 1000.0, 1e-6);
    }
    return gen;
}

int Qwen4Engine::step_dflash2_single(
    int slot_id, std::vector<int32_t>& full_seq, int32_t cur_tok, int pos,
    float temperature, float top_p, uint64_t& rng,
    DualSamDrafter* sam_drafter,
    int32_t* out_committed_16, double* ema_acc_inout,
    double* out_ms_draft, double* out_ms_verify, double* out_ms_rb,
    int* out_verify_M, int max_draft_rem
) {
    auto ta = std::chrono::steady_clock::now();
    snapshot_slot0_state(slot_id);
    int32_t draft_15[15];
    // Roofline guard: CopyWin K=15 (vM=16) accelerates <64K code/edit; at >=64K keep vM<=8 so QSA Indexer & UVA PCIe stay lean!
    int sam_cap = (pos < 65536 && (slots_[slot_id].kv_base + pos + 16 <= kv_[0].gpu_cap)) ? 15 : 7;
    int max_sam_k = std::min({sam_cap, std::max(0, max_draft_rem), std::max(0, slots_[slot_id].kv_cap - pos - 2)});
    int sam_k = (sam_drafter != nullptr && max_sam_k >= 7) ? sam_drafter->try_draft_k(full_seq, draft_15, max_sam_k) : 0;
    bool used_sam = false;
    int draft_k = 7;
    if (sam_k >= 15) {
        used_sam = true;
        draft_k = 15; // CopyWin K=15 -> vM=16 (uses single-weight-read TM=16!)
    } else if (sam_k >= 7) {
        used_sam = true;
        draft_k = 7;
    }
    if (!used_sam) {
        int rec_k = 7;
        dflash2_draft_7(cur_tok, pos, draft_15, 7, slot_id, use_adaptive_k_ ? &rec_k : nullptr, temperature);
        if (use_adaptive_k_) {
            draft_k = rec_k;
            if (ema_acc_inout && *ema_acc_inout < 2.15 && draft_k > 4) draft_k = 4;
        }
    }
    int vM = draft_k + 1; // 3, 5, 8, or 16!
    auto tb = std::chrono::steady_clock::now();

    std::vector<int32_t> v_toks(vM);
    v_toks[0] = cur_tok;
    for (int i = 0; i < draft_k; ++i) v_toks[i + 1] = draft_15[i];
    size_t base_fsz = full_seq.size();
    full_seq.insert(full_seq.end(), draft_15, draft_15 + draft_k);

    invalidate_vram_kv_range(slots_[slot_id].kv_base, pos, vM);
    int v_topk = (temperature <= 1e-5f) ? 4 : 64;
    int p = slot_ssm_parity_[slot_id];
    auto top = verify_k_single_seq(slot_id, v_toks, vM, pos, v_topk, &full_seq, p);
    auto tc = std::chrono::steady_clock::now();

    int k = 0;
    int32_t next_tok = 0;
    while (k < draft_k) {
        int32_t out_t = 0;
        bool acc = leviathan_verify_token(top.data() + (size_t)k * v_topk, v_topk, draft_15[k], temperature, top_p, rng, out_t);
        if (acc) { out_committed_16[k] = draft_15[k]; ++k; }
        else     { next_tok = out_t; break; }
    }
    if (k == draft_k) {
        next_tok = sample_topk_candidates(top.data() + (size_t)draft_k * v_topk, v_topk, temperature, top_p, rng);
    }
    out_committed_16[k] = next_tok;
    int n_commit = k + 1;
    if (ema_acc_inout) {
        double obs = (vM == 5 && n_commit == 5) ? 5.6 : ((vM == 3 && n_commit == 3) ? 3.8 : (double)n_commit);
        *ema_acc_inout = 0.88 * (*ema_acc_inout) + 0.12 * obs;
    }

    if (n_commit < vM) rollback_slot0_state(n_commit, p, slot_id);
    slot_ssm_parity_[slot_id] ^= 1;
    active_mrope_[0] = active_mrope_[1] = false;
    dflash2_.append_target_hidden(d_dflash_taps_gpu1_, n_commit, pos, comp_stream_[1], slot_id);
    auto td = std::chrono::steady_clock::now();

    if (out_ms_draft)  *out_ms_draft  = std::chrono::duration<double, std::milli>(tb - ta).count();
    if (out_ms_verify) *out_ms_verify = std::chrono::duration<double, std::milli>(tc - tb).count();
    if (out_ms_rb)     *out_ms_rb     = std::chrono::duration<double, std::milli>(td - tc).count();
    if (out_verify_M)  *out_verify_M  = vM;

    full_seq.resize(base_fsz + (size_t)k);
    full_seq.push_back(next_tok);
    slots_[slot_id].seq_len = pos + n_commit;
    return n_commit;
}

// =========================================================================
// MaYun V1.0.0 All-Slot Multi-User Batched Speculative Decoding (S = 1..8!)
//   - 1-Sync Batched DFlash2 Drafting + Dual-SAM
//   - 1 CUDA-Graphed Multi-Session Verify (R = S * L <= 24, Split-G QSA, Certified Q2+BF16 LM Head)
//   - Exact Leviathan Verification (topk=64 for T>0, topk=4 for T=0)
//   - 1-Shot Batched Ping-Pong Rollback (ZERO 30MB SSM memcpy!)
// =========================================================================
void Qwen4Engine::step_dflash2_batch(std::vector<BatchSpecItem*>& items) {
    int S = (int)items.size();
    if (S <= 0 || S > MAX_SPEC_SLOTS) return;
    static int env_bs_L = getenv("MAYUN_BATCH_SPEC_L") ? std::clamp(atoi(getenv("MAYUN_BATCH_SPEC_L")), 2, 8) : 0;
    // Roofline-optimal L*(S) keeps R = S * L <= 16 inside smallM Zero-Gather Transposed-MMA MoE & 80% zero-rollback!
    int L = (env_bs_L > 0) ? env_bs_L : ((S == 2) ? 4 : ((S == 3) ? 3 : 2));
    int draft_k = L - 1;
    int R = S * L;
    int H = cfg_.hidden_size;
    // Hard safety guard: batched speculative QSA kernels operate strictly on GDDR7-resident KV!
    for (int s = 0; s < S; ++s) {
        int sid = items[s]->slot_id;
        if (sid < 0 || sid >= MAX_SPEC_SLOTS || slots_[sid].kv_base + items[s]->pos + L > kv_[0].gpu_cap) {
            fprintf(stderr, "[MaYun V1.0.0] FATAL: step_dflash2_batch slot=%d kv_base=%d pos=%d L=%d exceeds gpu_cap=%d\n",
                    sid, (sid >= 0 && sid < max_slots_) ? slots_[sid].kv_base : -1, items[s]->pos, L, kv_[0].gpu_cap);
            std::abort();
        }
    }
    // 1. Draft draft_k tokens per session (Dual-SAM first, then 1-Pass Batched DFlash2 + 1-Sync TP2 LM-Head!)
    int32_t draft_buf[MAX_SPEC_SLOTS][8] = {};
    int df_idx[MAX_SPEC_SLOTS];
    int32_t df_sids[MAX_SPEC_SLOTS];
    int32_t df_ctx[MAX_SPEC_SLOTS];
    int n_df = 0;
    for (int s = 0; s < S; ++s) {
        auto* it = items[s];
        int sk = (it->sam != nullptr) ? it->sam->try_draft_k(*it->full_seq, draft_buf[s], draft_k) : 0;
        if (sk < draft_k) {
            df_idx[n_df]  = s;
            df_sids[n_df] = it->slot_id;
            df_ctx[n_df]  = it->pos;
            ++n_df;
        }
    }
    if (n_df > 0) {
        int df_rows = n_df * draft_k;
        for (int i = 0; i < n_df; ++i) h_meta_toks_[i] = items[df_idx[i]]->cur_tok;
        Q4_CUDA_CHECK(cudaSetDevice(1));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_[1], h_meta_toks_, (size_t)n_df * sizeof(int32_t), cudaMemcpyHostToDevice, comp_stream_[1]));
        launch_embed_dflash_block8_batch(d_tok_ids_[1], h_embed_w_uva_, d_df2_mask_emb_gpu1_, d_df2_emb_gpu1_, n_df, H, comp_stream_[1]);
        dflash2_.draft_forward_batch(d_df2_emb_gpu1_, n_df, df_sids, df_ctx, comp_stream_[1]);
        // Pack rows [1..draft_k] of each 8-row block into contiguous sc_[1].d_x_in in 1 single 2D DMA!
        Q4_CUDA_CHECK(cudaMemcpy2DAsync(
            sc_[1].d_x_in, (size_t)draft_k * H * 2,
            dflash2_.final_hidden() + H, (size_t)8 * H * 2,
            (size_t)draft_k * H * 2, (size_t)n_df,
            cudaMemcpyDeviceToDevice, comp_stream_[1]
        ));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_df2_xfer_pin_, sc_[1].d_x_in, (size_t)df_rows * H * 2, cudaMemcpyDeviceToHost, comp_stream_[1]));
        Q4_CUDA_CHECK(cudaEventRecord(ev_d2h_[0][1], comp_stream_[1]));
        launch_lm_head_q2_bf16_2stage(sc_[1].d_x_in, lm_head_q2_[1], lm_head_w_[1], sc_[1].d_lm_cand_ids, sc_[1].d_lm_cand_sc, sc_[1].d_lm_final, df_rows, 1, comp_stream_[1]);
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_lm_final_[1], sc_[1].d_lm_final, (size_t)df_rows * sizeof(TopKCandidate), cudaMemcpyDeviceToHost, comp_stream_[1]));

        Q4_CUDA_CHECK(cudaSetDevice(0));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(comp_stream_[0], ev_d2h_[0][1], 0));
        Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[0].d_x_in, h_df2_xfer_pin_, (size_t)df_rows * H * 2, cudaMemcpyHostToDevice, comp_stream_[0]));
        launch_lm_head_q2_bf16_2stage(sc_[0].d_x_in, lm_head_q2_[0], lm_head_w_[0], sc_[0].d_lm_cand_ids, sc_[0].d_lm_cand_sc, sc_[0].d_lm_final, df_rows, 1, comp_stream_[0]);
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_lm_final_[0], sc_[0].d_lm_final, (size_t)df_rows * sizeof(TopKCandidate), cudaMemcpyDeviceToHost, comp_stream_[0]));

        Q4_CUDA_CHECK(cudaSetDevice(0)); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[0]));
        Q4_CUDA_CHECK(cudaSetDevice(1)); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[1]));
        auto dtop = merge_tp2_topk(df_rows, 1);
        for (int i = 0; i < n_df; ++i) {
            int s = df_idx[i];
            for (int t = 0; t < draft_k; ++t) draft_buf[s][t] = dtop[(size_t)i * draft_k + t].token_id;
        }
    }

    // 2. Prepare R = S * L metadata + PLE 3-gram rows (Tiny Snapshot is folded INSIDE Verify CUDA Graph!)
    bool any_temp = false, any_mrope = false;
    size_t base_fsz[MAX_SPEC_SLOTS] = {};
    for (int s = 0; s < S; ++s) {
        auto* it = items[s];
        int sid = it->slot_id;
        if (it->temperature > 1e-5f) any_temp = true;
        if (slots_[sid].rope_delta != 0) any_mrope = true;
        h_bs_sids_[s] = sid;
        h_bs_pos0_[s] = it->pos;
        h_bs_par_[s]  = slot_ssm_parity_[sid];
        h_bs_nc_[s]   = L;
        base_fsz[s] = it->full_seq->size();
        it->full_seq->insert(it->full_seq->end(), draft_buf[s], draft_buf[s] + draft_k);
        invalidate_vram_kv_range(slots_[sid].kv_base, it->pos, L);
    }
    int v_topk = any_temp ? 64 : 4;
    int32_t eos = cfg_.eos_token_id;
    int64_t m0 = ple_multipliers_[0], m1 = ple_multipliers_[1], m2 = ple_multipliers_[2];
    uint8_t* ple_dst = reinterpret_cast<uint8_t*>(h_ple_gather_pin_[0][0]);

    for (int s = 0; s < S; ++s) {
        auto* it = items[s];
        int sid = it->slot_id;
        int kv_base = slots_[sid].kv_base;
        int rdelta = slots_[sid].rope_delta;
        const auto& seq = *it->full_seq;
        for (int t = 0; t < L; ++t) {
            int r = s * L + t;
            int pos = it->pos + t;
            int32_t tok = (t == 0) ? it->cur_tok : draft_buf[s][t - 1];
            h_meta_toks_[r] = tok;
            h_meta_pos_[r]  = pos;
            h_meta_kvb_[r]  = kv_base;
            h_meta_kvw_[r]  = kv_base + pos;
            h_meta_sids_[r] = sid;
            if (any_mrope) {
                int rp = pos + rdelta;
                h_meta_mrope_[r * 3 + 0] = rp;
                h_meta_mrope_[r * 3 + 1] = rp;
                h_meta_mrope_[r * 3 + 2] = rp;
            }
            if (ple_loaded_) {
                int64_t t0 = seq[pos];
                int64_t t1 = (pos >= 1) ? seq[pos - 1] : eos;
                int64_t t2 = (pos >= 2) ? seq[pos - 2] : eos;
                if (t1 == eos) t2 = eos;
                int64_t mix2 = (int64_t)((uint64_t)t0 * (uint64_t)m0) ^ (int64_t)((uint64_t)t1 * (uint64_t)m1);
                int64_t mix3 = mix2 ^ (int64_t)((uint64_t)t2 * (uint64_t)m2);
                uint8_t* row = ple_dst + (size_t)r * 2048;
                for (int h = 0; h < 16; ++h) {
                    int64_t p = ple_head_primes_[h];
                    int64_t rem = ((h < 8) ? mix2 : mix3) % p;
                    if (rem < 0) rem += p;
                    const uint8_t* src = h_ple_fp8_table_ + (size_t)(ple_head_offsets_[h] + rem) * 128;
                    memcpy(row + h * 128, src, 128);
                }
            }
        }
    }

    for (int g = 0; g < 2; ++g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        active_mrope_[g] = any_mrope;
        auto st = comp_stream_[g];
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_[g],    h_meta_toks_, (size_t)R * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_pos,     h_meta_pos_,  (size_t)R * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        if (any_mrope) Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_mrope_pos, h_meta_mrope_, (size_t)R * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_kv_write,h_meta_kvw_,  (size_t)R * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_kv_base, h_meta_kvb_,  (size_t)R * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_slot_ids,h_meta_sids_, (size_t)R * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_bs_sids_[g],    h_bs_sids_,   (size_t)S * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_bs_pos0_[g],    h_bs_pos0_,   (size_t)S * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_bs_par_[g],     h_bs_par_,    (size_t)S * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_bs_nc_[g],      h_bs_nc_,     (size_t)S * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        if (ple_loaded_) Q4_CUDA_CHECK(cudaMemcpyAsync(sc_[g].d_ple_emb, ple_dst, (size_t)R * 2048, cudaMemcpyHostToDevice, st));
    }

    // 3. ONE CUDA-Graphed Multi-Session Verify Forward (Snapshot + 40L Verify + Taps + Certified Q2 LM-Head!)
    auto run_bs_gpu = [&](int gpu, cudaStream_t stream) {
        Q4_CUDA_CHECK(cudaSetDevice(gpu));
        auto& sc = sc_[gpu]; auto& gemm = *gemm_[gpu]; auto& sn = snap_[gpu];
        // Graphed tiny snapshot for S active slots (0 ungraphed CPU memcpy launches!)
        launch_copy_slot_slices_bf16(kv_[gpu].ple_hist, sn.ple_hist, d_bs_sids_[gpu], S, 9 * 8192, stream);
        for (int i = 0; i < 30; ++i) launch_copy_slot_slices_bf16(kv_[gpu].gdn_conv[i], sn.gdn_conv[i], d_bs_sids_[gpu], S, 3 * qkv_lin_loc_, stream);
        for (int i = 0; i < 10; ++i) launch_copy_slot_slices_bf16(kv_[gpu].k_idx_tail[i], sn.k_idx_tail[i], d_bs_sids_[gpu], S, 4 * 128, stream);

        launch_embed_tile_hc4(d_tok_ids_[gpu], h_embed_w_uva_, sc.d_hc_state, R, H, stream);
        int lin_i = 0, full_i = 0;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto& lw = layers_[gpu][l];
            if (l == cfg_.ple_layer_idx && ple_loaded_) {
                const auto& pw = ple_w_[gpu];
                launch_dequant_ple_fp8_to_bf16(reinterpret_cast<const uint8_t*>(sc.d_ple_emb), sc.d_ple_u, R * 2048, ple_weight_scale_, stream);
                gemm.gemm(sc.d_ple_u, pw.key_proj, sc.d_ple_k, R, stream);
                gemm.gemm(sc.d_ple_u, pw.value_proj, sc.d_ple_v, R, stream);
                launch_grouped_rmsnorm_bf16(sc.d_ple_k, pw.norm_key, sc.d_ple_kn, R, 4, H, cfg_.rms_norm_eps, ple_norm_offset_, stream);
                launch_grouped_rmsnorm_bf16(sc.d_hc_state, pw.norm_query, sc.d_ple_qn, R, 4, H, cfg_.rms_norm_eps, ple_norm_offset_, stream);
                launch_ple_gate_conv_inject_batched_multi(
                    sc.d_hc_state, sc.d_ple_kn, sc.d_ple_qn, sc.d_ple_v,
                    pw.norm_conv, pw.conv1d_w, kv_[gpu].ple_hist,
                    d_bs_sids_[gpu], d_bs_pos0_[gpu], sc.d_ple_u, sc.d_ple_c,
                    S, L, H, cfg_.rms_norm_eps, ple_norm_offset_, stream
                );
                Q4_CUDA_CHECK(cudaMemcpyAsync(sn.rec_ple_c, sc.d_ple_c, (size_t)R * 8192 * 2, cudaMemcpyDeviceToDevice, stream));
            }
            bool attn_normed = (l > 0 && !hc_full_norm_ && !(l == cfg_.ple_layer_idx && ple_loaded_));
            run_hc_read_gpu(gpu, lw.attn_hc, R, stream, nullptr, attn_normed);

            if (gpu == 1 && (dflash_tap_mode_ == 3 || dflash_tap_mode_ == 4)) {
                int ti = dflash_tap_idx_for_layer(dflash_tap_mode_ == 3 ? (l - 1) : l);
                if (ti >= 0) launch_tap_hc_state(sc.d_hc_state, sc.d_x_in, d_dflash_taps_gpu1_, R, H, ti, 3, stream);
            }

            if (!lw.is_full) {
                if (R > 8) {
                    gemm.quantize_act_fp8(sc.d_x_in, R, H, stream);
                    gemm.gemm_fp8_cached_act(lw.lin.in_proj_qkv, sc.d_qkv_raw, R, stream);
                    gemm.gemm_fp8_cached_act(lw.lin.in_proj_z,   sc.d_z,       R, stream);
                } else {
                    gemm.gemm_fp8(sc.d_x_in, lw.lin.in_proj_qkv, sc.d_qkv_raw, R, stream);
                    gemm.gemm_fp8(sc.d_x_in, lw.lin.in_proj_z,   sc.d_z,       R, stream);
                }
                gemm.gemm(sc.d_x_in, lw.lin.in_proj_a, sc.d_a, R, stream);
                gemm.gemm(sc.d_x_in, lw.lin.in_proj_b, sc.d_b, R, stream);
                launch_gdn_conv1d_silu_batched_multi(sc.d_qkv_raw, lw.lin.conv1d_w, kv_[gpu].gdn_conv[lin_i], d_bs_sids_[gpu], d_bs_pos0_[gpu], sc.d_qkv_conv, S, L, qkv_lin_loc_, stream);
                Q4_CUDA_CHECK(cudaMemcpyAsync(sn.rec_qkv_raw[lin_i],  sc.d_qkv_raw,  (size_t)R * qkv_lin_loc_ * 2, cudaMemcpyDeviceToDevice, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(sn.rec_qkv_conv[lin_i], sc.d_qkv_conv, (size_t)R * qkv_lin_loc_ * 2, cudaMemcpyDeviceToDevice, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(sn.rec_a[lin_i],        sc.d_a,        (size_t)R * 16 * 2, cudaMemcpyDeviceToDevice, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(sn.rec_b[lin_i],        sc.d_b,        (size_t)R * 16 * 2, cudaMemcpyDeviceToDevice, stream));
                launch_gdn_recurrent_batched_multi_pingpong(
                    sc.d_qkv_conv, sc.d_a, sc.d_b, lw.lin.A_log, lw.lin.dt_bias,
                    kv_[gpu].gdn_ssm[lin_i], sn.gdn_ssm[lin_i],
                    d_bs_sids_[gpu], d_bs_par_[gpu], d_bs_nc_[gpu], sc.d_attn_o,
                    S, L, n_k_loc_, n_v_loc_, 128, stream
                );
                launch_gdn_rmsnorm_gated(sc.d_attn_o, sc.d_z, lw.lin.norm, R, n_v_loc_, 128, cfg_.rms_norm_eps, gdn_norm_offset_, stream);
                gemm.gemm_fp8(sc.d_attn_o, lw.lin.out_proj, sc.d_y_out, R, stream);
            } else {
                if (R > 8) {
                    gemm.quantize_act_fp8(sc.d_x_in, R, H, stream);
                    gemm.gemm_fp8_cached_act(lw.full.q_proj,      sc.d_qkv_raw, R, stream);
                    gemm.gemm_fp8_cached_act(lw.full.k_proj,      sc.d_k_full,  R, stream);
                    gemm.gemm_fp8_cached_act(lw.full.v_proj,      sc.d_v_full,  R, stream);
                    gemm.gemm_fp8_cached_act(lw.full.idx_qk_proj, sc.d_idx_qk,  R, stream);
                } else {
                    gemm.gemm_fp8(sc.d_x_in, lw.full.q_proj,      sc.d_qkv_raw, R, stream);
                    gemm.gemm_fp8(sc.d_x_in, lw.full.k_proj,      sc.d_k_full,  R, stream);
                    gemm.gemm_fp8(sc.d_x_in, lw.full.v_proj,      sc.d_v_full,  R, stream);
                    gemm.gemm_fp8(sc.d_x_in, lw.full.idx_qk_proj, sc.d_idx_qk,  R, stream);
                }
                Q4_CUDA_CHECK(cudaMemcpyAsync(sn.rec_idx_qk[full_i], sc.d_idx_qk, (size_t)R * 640 * 2, cudaMemcpyDeviceToDevice, stream));
                const int32_t* mrp_b = any_mrope ? sc.d_mrope_pos : nullptr;
                launch_qsa_qkv_norm_rope_scatter(
                    sc.d_qkv_raw, sc.d_k_full, sc.d_v_full, lw.full.q_norm, lw.full.k_norm,
                    sc.d_pos, sc.d_kv_write, sc.d_q_full, sc.d_gate_full,
                    kv_[gpu].k_cache[full_i], kv_[gpu].v_cache[full_i],
                    kv_[gpu].k_scale[full_i], kv_[gpu].v_scale[full_i],
                    nullptr, nullptr, nullptr, nullptr, kv_[gpu].gpu_cap, R, nqh_full_loc_,
                    cfg_.head_dim, cfg_.rope_dim, cfg_.rms_norm_eps, cfg_.rope_theta, qk_norm_offset_, true, stream, mrp_b
                );
                launch_qsa_indexer_update_batched_multi(
                    sc.d_idx_qk, lw.full.idx_q_ln, lw.full.idx_k_ln,
                    d_bs_sids_[gpu], sc.d_pos, sc.d_kv_write,
                    sc.d_idx_q, nullptr, kv_[gpu].k_idx_tail[full_i], kv_[gpu].k_idx_blk[full_i],
                    nullptr, S, L, cfg_.rope_dim, cfg_.rms_norm_eps, cfg_.rope_theta, qk_norm_offset_, stream, mrp_b
                );
                launch_qsa_indexer_select_top512_batched_splitg(
                    sc.d_idx_q, kv_[gpu].k_idx_blk[full_i], sc.d_pos, sc.d_kv_base, sc.d_idx_sel, sc.d_moe_x_sorted,
                    R, kv_[gpu].gpu_cap >> 2, stream
                );
                launch_qsa_flash_attn_splitkv_batched(
                    sc.d_q_full, sc.d_gate_full, kv_[gpu].k_cache[full_i], kv_[gpu].v_cache[full_i],
                    kv_[gpu].k_scale[full_i], kv_[gpu].v_scale[full_i],
                    sc.d_idx_sel, sc.d_pos, sc.d_kv_base, sc.d_moe_x_sorted, sc.d_attn_o, R, nqh_full_loc_, cfg_.head_dim, stream
                );
                gemm.gemm_fp8(sc.d_attn_o, lw.full.o_proj, sc.d_y_out, R, stream);
            }
            bool fp8_wire = (use_uva_fp8_ar_ && R >= 4);
            launch_uva_allreduce_hc_inject_rmsnorm(
                sc.d_hc_state, sc.d_y_out, sc.d_hc_inj,
                (!hc_full_norm_ ? lw.mlp_hc.hc_norm : nullptr), sc.d_hc_normed,
                h_ar_buf_[gpu], h_ar_buf_[1 - gpu], h_ar_flag_[gpu], h_ar_flag_[1 - gpu], d_ar_step_[gpu],
                R, H, hc_inject_scale_, cfg_.rms_norm_eps, hc_norm_offset_, fp8_wire, stream,
                lw.mlp_hc.down.data, (uint32_t)((size_t)lw.mlp_hc.down.N * lw.mlp_hc.down.K)
            );
            const __nv_bfloat16* next_norm = nullptr;
            if (!hc_full_norm_) {
                if (l + 1 < cfg_.num_layers) {
                    if (!(l + 1 == cfg_.ple_layer_idx && ple_loaded_)) next_norm = layers_[gpu][l + 1].attn_hc.hc_norm;
                } else {
                    next_norm = final_hc_mixer_[gpu].hc_norm;
                }
            }
            run_mlp_moe_gpu(gpu, lw, R, true, true, stream, false, !hc_full_norm_, next_norm);
            if (gpu == 1 && dflash_tap_mode_ < 3) {
                int ti = dflash_tap_idx_for_layer(l);
                if (ti >= 0) launch_tap_hc_state(sc.d_hc_state, sc.d_x_in, d_dflash_taps_gpu1_, R, H, ti, dflash_tap_mode_, stream);
            }
            if (lw.is_full) ++full_i; else ++lin_i;
        }
        run_lm_head_gpu(gpu, R, 0, v_topk, stream, !hc_full_norm_);
    };

    uint64_t gkey = (3ULL << 60) | (any_mrope ? (1ULL << 59) : 0ULL) | ((uint64_t)S << 24) | ((uint64_t)L << 16) | ((uint64_t)v_topk << 4) | 4ULL;
    if (graph_cache_[0].count(gkey) && graph_cache_[1].count(gkey)) {
        cudaGraphExec_t e0 = graph_cache_[0][gkey], e1 = graph_cache_[1][gkey];
        Q4_CUDA_CHECK(cudaSetDevice(0)); Q4_CUDA_CHECK(cudaGraphLaunch(e0, comp_stream_[0]));
        Q4_CUDA_CHECK(cudaSetDevice(1)); Q4_CUDA_CHECK(cudaGraphLaunch(e1, comp_stream_[1]));
        Q4_CUDA_CHECK(cudaSetDevice(0)); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[0]));
        Q4_CUDA_CHECK(cudaSetDevice(1)); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[1]));
    } else {
        run_tp2(
            [&]{ run_bs_gpu(0, comp_stream_[0]); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[0])); },
            [&]{ run_bs_gpu(1, comp_stream_[1]); Q4_CUDA_CHECK(cudaStreamSynchronize(comp_stream_[1])); }
        );
        for (int g = 0; g < 2; ++g) {
            Q4_CUDA_CHECK(cudaSetDevice(g));
            cudaGraph_t gr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(comp_stream_[g], cudaStreamCaptureModeRelaxed));
            run_bs_gpu(g, comp_stream_[g]);
            Q4_CUDA_CHECK(cudaStreamEndCapture(comp_stream_[g], &gr));
            cudaGraphExec_t ex;
            Q4_CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
            cudaGraphDestroy(gr);
            graph_cache_[g][gkey] = ex;
        }
    }
    auto top = merge_tp2_topk(R, v_topk);

    // 4. Exact Leviathan Verification per session + compute rollback counts
    bool any_rb = false;
    for (int s = 0; s < S; ++s) {
        auto* it = items[s];
        int k = 0;
        int32_t next_tok = 0;
        while (k < draft_k) {
            int32_t out_t = 0;
            bool acc = leviathan_verify_token(
                top.data() + (size_t)(s * L + k) * v_topk, v_topk,
                draft_buf[s][k], it->temperature, it->top_p, *it->rng, out_t
            );
            if (acc) { it->out_committed[k] = draft_buf[s][k]; ++k; }
            else     { next_tok = out_t; break; }
        }
        if (k == draft_k) {
            next_tok = sample_topk_candidates(
                top.data() + (size_t)(s * L + draft_k) * v_topk, v_topk,
                it->temperature, it->top_p, *it->rng
            );
        }
        it->out_committed[k] = next_tok;
        it->n_commit = k + 1;
        it->full_seq->resize(base_fsz[s] + (size_t)k);
        it->full_seq->push_back(next_tok);
        h_bs_nc_[MAX_SPEC_SLOTS + s] = it->n_commit;
        if (it->n_commit < L) any_rb = true;
        slot_ssm_parity_[it->slot_id] ^= 1;
        slots_[it->slot_id].seq_len = it->pos + it->n_commit;
    }

    // 5. CUDA-Graphed 1-Shot Batched Rollback for all sessions with n_commit < L!
    if (any_rb) {
        auto rec_rb_gpu = [&](int g, cudaStream_t st) {
            if (ple_loaded_) {
                launch_advance_ple_hist_batched(
                    snap_[g].rec_ple_c, snap_[g].ple_hist, kv_[g].ple_hist,
                    d_bs_sids_[g], d_bs_nc_[g], S, L, 8192, st
                );
            }
            int lin_i = 0, full_i = 0;
            const int32_t* mrp_b = any_mrope ? sc_[g].d_mrope_pos : nullptr;
            for (int l = 0; l < cfg_.num_layers; ++l) {
                const auto& lw = layers_[g][l];
                if (!lw.is_full) {
                    launch_advance_gdn_conv_batched(
                        snap_[g].rec_qkv_raw[lin_i], snap_[g].gdn_conv[lin_i], kv_[g].gdn_conv[lin_i],
                        d_bs_sids_[g], d_bs_nc_[g], S, L, qkv_lin_loc_, st
                    );
                    launch_gdn_recurrent_batched_multi_pingpong(
                        snap_[g].rec_qkv_conv[lin_i], snap_[g].rec_a[lin_i], snap_[g].rec_b[lin_i],
                        lw.lin.A_log, lw.lin.dt_bias, kv_[g].gdn_ssm[lin_i], snap_[g].gdn_ssm[lin_i],
                        d_bs_sids_[g], d_bs_par_[g], d_bs_nc_[g], nullptr,
                        S, L, n_k_loc_, n_v_loc_, 128, st
                    );
                    ++lin_i;
                } else {
                    launch_qsa_indexer_update_batched_multi(
                        snap_[g].rec_idx_qk[full_i], lw.full.idx_q_ln, lw.full.idx_k_ln,
                        d_bs_sids_[g], sc_[g].d_pos, sc_[g].d_kv_write, nullptr,
                        snap_[g].k_idx_tail[full_i], kv_[g].k_idx_tail[full_i], kv_[g].k_idx_blk[full_i],
                        d_bs_nc_[g], S, L, cfg_.rope_dim, cfg_.rms_norm_eps, cfg_.rope_theta, qk_norm_offset_, st, mrp_b
                    );
                    ++full_i;
                }
            }
        };
        bool use_g = !any_mrope && S <= MAX_SPEC_SLOTS && L <= 8;
        for (int g = 0; g < 2; ++g) {
            Q4_CUDA_CHECK(cudaSetDevice(g));
            auto st = comp_stream_[g];
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_bs_nc_[g], h_bs_nc_ + MAX_SPEC_SLOTS, (size_t)S * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            if (use_g && bs_rb_graph_[g][S][L]) {
                Q4_CUDA_CHECK(cudaGraphLaunch(bs_rb_graph_[g][S][L], st));
            } else if (use_g) {
                cudaGraph_t gr;
                Q4_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
                rec_rb_gpu(g, st);
                Q4_CUDA_CHECK(cudaStreamEndCapture(st, &gr));
                Q4_CUDA_CHECK(cudaGraphInstantiate(&bs_rb_graph_[g][S][L], gr, nullptr, nullptr, 0));
                cudaGraphDestroy(gr);
                Q4_CUDA_CHECK(cudaGraphLaunch(bs_rb_graph_[g][S][L], st));
            } else {
                rec_rb_gpu(g, st);
            }
        }
    }
    active_mrope_[0] = active_mrope_[1] = false;

    // 6. 1-Pass CUDA-Graphed Batched DFlash2 Tap Append on GPU 1 (1x weight read, 0 tap copies!)
    dflash2_.append_target_hidden_batch(
        d_dflash_taps_gpu1_, S, L, h_bs_sids_, h_bs_pos0_, h_bs_nc_ + MAX_SPEC_SLOTS, comp_stream_[1]
    );
}

void Qwen4Engine::invalidate_vram_kv_range(int kv_base, int start_pos, int len) {
    if (len <= 0 || vram_kv_tracks_.empty()) return;
    int w0 = kv_base + start_pos;
    int w1 = w0 + len;
    for (auto it = vram_kv_tracks_.begin(); it != vram_kv_tracks_.end(); ) {
        int t0 = it->kv_base;
        int t1 = t0 + it->valid_len;
        if (w0 < t1 && w1 > t0) {
            if (w0 <= t0) {
                it = vram_kv_tracks_.erase(it);
                continue;
            } else {
                int new_len = (w0 - t0) & ~3;
                if (new_len < 256) {
                    it = vram_kv_tracks_.erase(it);
                    continue;
                }
                it->valid_len = new_len;
                it->tokens.resize((size_t)new_len);
                it->img_stamps.erase(
                    std::remove_if(it->img_stamps.begin(), it->img_stamps.end(),
                        [new_len](const std::pair<int, uint64_t>& s) { return s.first >= new_len; }),
                    it->img_stamps.end()
                );
            }
        }
        ++it;
    }
}

int Qwen4Engine::prefix_cache_restore(
    int slot_id, const std::string& cache_salt, const std::vector<int32_t>& tokens,
    const std::vector<std::pair<int, uint64_t>>* img_stamps
) {
    if (!prefix_cache_enabled_ || slot_id < 0 || slot_id >= max_slots_ || tokens.size() < 260) return 0;
    int kv_base = slots_[slot_id].kv_base;
    int kv_cap  = slots_[slot_id].kv_cap;
    PrefixEntry* best = nullptr;
    for (auto& up : prefix_cache_) {
        auto* e = up.get();
        int L = (int)e->tokens.size();
        if (e->salt != cache_salt) continue;
        if (L >= (int)tokens.size()) continue;
        if (L > kv_cap - 4 || kv_base + L > kv_[0].gpu_cap) continue;
        if (best && L <= (int)best->tokens.size()) continue;
        if (memcmp(e->tokens.data(), tokens.data(), (size_t)L * sizeof(int32_t)) != 0) continue;
        bool imgs_ok = true;
        if (img_stamps && !img_stamps->empty()) {
            for (const auto& st : *img_stamps) {
                if (st.first >= L) break;
                bool found = false;
                for (const auto& est : e->img_stamps) {
                    if (est.first == st.first && est.second == st.second) { found = true; break; }
                }
                if (!found) { imgs_ok = false; break; }
            }
            for (const auto& est : e->img_stamps) {
                if (est.first >= L) break;
                bool found = false;
                for (const auto& st : *img_stamps) {
                    if (st.first == est.first && st.second == est.second) { found = true; break; }
                }
                if (!found) { imgs_ok = false; break; }
            }
        } else if (!e->img_stamps.empty()) {
            imgs_ok = false;
        }
        if (imgs_ok) best = e;
    }
    if (!best) return 0;

    int L = (int)best->tokens.size();
    best->last_use = ++prefix_cache_clock_;

    // MaYun V1.0.0 In-VRAM Zero-Copy KV Cache Check: if [kv_base, kv_base+L) STILL holds exact KV & exact img_stamps, skip 100% of KV DMA!
    bool vram_kv_hit = false;
    for (const auto& tr : vram_kv_tracks_) {
        if (tr.kv_base == kv_base && tr.valid_len >= L && tr.salt == cache_salt &&
            memcmp(tr.tokens.data(), best->tokens.data(), (size_t)L * sizeof(int32_t)) == 0) {
            bool st_ok = true;
            for (const auto& est : best->img_stamps) {
                if (est.first >= L) continue;
                bool found = false;
                for (const auto& tst : tr.img_stamps) {
                    if (tst.first == est.first && tst.second == est.second) { found = true; break; }
                }
                if (!found) { st_ok = false; break; }
            }
            if (st_ok) {
                for (const auto& tst : tr.img_stamps) {
                    if (tst.first >= L) continue;
                    bool found = false;
                    for (const auto& est : best->img_stamps) {
                        if (est.first == tst.first && est.second == tst.second) { found = true; break; }
                    }
                    if (!found) { st_ok = false; break; }
                }
            }
            if (st_ok) { vram_kv_hit = true; break; }
        }
    }

    auto restore_gpu = [&](int g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        const auto& sn = best->gpu[g];
        auto st = comp_stream_[g];
        for (int i = 0; i < 10; ++i) {
            if (!vram_kv_hit) {
                Q4_CUDA_CHECK(cudaMemcpyAsync(kv_[g].k_cache[i] + (size_t)kv_base * 256, sn.k_cache + (size_t)i * L * 256, (size_t)L * 256, cudaMemcpyHostToDevice, st));
                Q4_CUDA_CHECK(cudaMemcpyAsync(kv_[g].v_cache[i] + (size_t)kv_base * 256, sn.v_cache + (size_t)i * L * 256, (size_t)L * 256, cudaMemcpyHostToDevice, st));
                Q4_CUDA_CHECK(cudaMemcpyAsync(kv_[g].k_scale[i] + kv_base, sn.k_scale + (size_t)i * L, (size_t)L * sizeof(float), cudaMemcpyHostToDevice, st));
                Q4_CUDA_CHECK(cudaMemcpyAsync(kv_[g].v_scale[i] + kv_base, sn.v_scale + (size_t)i * L, (size_t)L * sizeof(float), cudaMemcpyHostToDevice, st));
                Q4_CUDA_CHECK(cudaMemcpyAsync(kv_[g].k_idx_blk[i] + (size_t)(kv_base >> 2) * 128, sn.k_idx_blk + (size_t)i * (L >> 2) * 128, (size_t)(L >> 2) * 128 * 2, cudaMemcpyHostToDevice, st));
            }
            Q4_CUDA_CHECK(cudaMemcpyAsync(kv_[g].k_idx_tail[i] + (size_t)slot_id * 4 * 128, sn.k_idx_tail + (size_t)i * 4 * 128, 4ULL * 128 * 2, cudaMemcpyHostToDevice, st));
        }
        for (int i = 0; i < 30; ++i) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(kv_[g].gdn_ssm[i] + (size_t)slot_id * n_v_loc_ * 16384, sn.gdn_ssm + (size_t)i * n_v_loc_ * 16384, (size_t)n_v_loc_ * 16384 * sizeof(float), cudaMemcpyHostToDevice, st));
            Q4_CUDA_CHECK(cudaMemcpyAsync(kv_[g].gdn_conv[i] + (size_t)slot_id * 3 * qkv_lin_loc_, sn.gdn_conv + (size_t)i * 3 * qkv_lin_loc_, 3ULL * qkv_lin_loc_ * 2, cudaMemcpyHostToDevice, st));
        }
        Q4_CUDA_CHECK(cudaMemcpyAsync(kv_[g].ple_hist + (size_t)slot_id * 9 * 8192, sn.ple_hist, 9ULL * 8192 * 2, cudaMemcpyHostToDevice, st));
        if (g == 1 && slot_id < DFlash2Drafter::MAX_DF2_SLOTS && dflash2_.is_loaded()) {
            if (sn.df2_kv) dflash2_.restore_slot_kv(slot_id, L, sn.df2_kv, st);
            else dflash2_.clear_slot_kv(slot_id, st);
        }
        Q4_CUDA_CHECK(cudaStreamSynchronize(st));
    };
    run_tp2([&]{ restore_gpu(0); }, [&]{ restore_gpu(1); });

    if (!vram_kv_hit) {
        invalidate_vram_kv_range(kv_base, 0, L);
        vram_kv_tracks_.push_back({kv_base, L, cache_salt, best->tokens, best->img_stamps});
    }
    if (slot_id < MAX_SPEC_SLOTS) slot_ssm_parity_[slot_id] = 0;
    slots_[slot_id].seq_len = L;
    slots_[slot_id].rope_delta = best->rope_delta;
    return L;
}

void Qwen4Engine::prefix_cache_store(
    int slot_id, const std::string& cache_salt, const std::vector<int32_t>& tokens, int prefix_len,
    const std::vector<std::pair<int, uint64_t>>* img_stamps
) {
    if (!prefix_cache_enabled_ || slot_id < 0 || slot_id >= max_slots_) return;
    sync_slot_ssm_to_primary(slot_id);
    if (prefix_len < 256 || (prefix_len & 3) != 0 || prefix_len > (int)tokens.size()) return;
    int kv_base = slots_[slot_id].kv_base;
    if (kv_base + prefix_len > kv_[0].gpu_cap) return;

    std::vector<std::pair<int, uint64_t>> stamps;
    if (img_stamps) {
        for (const auto& s : *img_stamps) if (s.first < prefix_len) stamps.push_back(s);
    }

    // Always refresh In-VRAM KV track for this kv_base so subsequent warm hits are 0-byte VRAM hits!
    invalidate_vram_kv_range(kv_base, 0, prefix_len);
    vram_kv_tracks_.push_back({kv_base, prefix_len, cache_salt, std::vector<int32_t>(tokens.begin(), tokens.begin() + prefix_len), stamps});

    for (auto& up : prefix_cache_) {
        if (up->salt == cache_salt && (int)up->tokens.size() == prefix_len &&
            up->img_stamps == stamps &&
            memcmp(up->tokens.data(), tokens.data(), (size_t)prefix_len * sizeof(int32_t)) == 0) {
            up->last_use = ++prefix_cache_clock_;
            return;
        }
    }

    auto entry = std::make_unique<PrefixEntry>();
    entry->salt = cache_salt;
    entry->tokens.assign(tokens.begin(), tokens.begin() + prefix_len);
    entry->img_stamps = std::move(stamps);
    entry->rope_delta = slots_[slot_id].rope_delta;
    entry->last_use = ++prefix_cache_clock_;

    auto align64 = [](size_t x) -> size_t { return (x + 63ULL) & ~63ULL; };
    size_t sz_kc   = align64(10ULL * prefix_len * 256);
    size_t sz_vc   = align64(10ULL * prefix_len * 256);
    size_t sz_ks   = align64(10ULL * prefix_len * sizeof(float));
    size_t sz_vs   = align64(10ULL * prefix_len * sizeof(float));
    size_t sz_ib   = align64(10ULL * (prefix_len >> 2) * 128 * sizeof(uint16_t));
    size_t sz_it   = align64(10ULL * 4 * 128 * sizeof(uint16_t));
    size_t sz_ssm  = align64(30ULL * n_v_loc_ * 16384 * sizeof(float));
    size_t sz_conv = align64(30ULL * 3 * qkv_lin_loc_ * sizeof(uint16_t));
    size_t sz_ple  = align64(9ULL * 8192 * sizeof(uint16_t));
    size_t sz_df2  = (slot_id < DFlash2Drafter::MAX_DF2_SLOTS && dflash2_.is_loaded()) ? align64(DFlash2Drafter::slot_kv_bytes(prefix_len)) : 0ULL;
    size_t per_gpu_base = sz_kc + sz_vc + sz_ks + sz_vs + sz_ib + sz_it + sz_ssm + sz_conv + sz_ple;
    entry->bytes = per_gpu_base * 2 + sz_df2 + entry->tokens.size() * sizeof(int32_t);

    // Evict LRU entries BEFORE allocating new pinned host slabs!
    while (!prefix_cache_.empty() && prefix_cache_bytes_ + entry->bytes > prefix_cache_max_bytes_) {
        auto victim = std::min_element(prefix_cache_.begin(), prefix_cache_.end(),
            [](const auto& a, const auto& b) { return a->last_use < b->last_use; });
        prefix_cache_bytes_ -= (*victim)->bytes;
        prefix_cache_.erase(victim);
    }

    for (int g = 0; g < 2; ++g) {
        auto& sn = entry->gpu[g];
        size_t alloc_b = per_gpu_base + ((g == 1) ? sz_df2 : 0ULL);
        cudaError_t cerr = cudaHostAlloc(&sn.slab, alloc_b, cudaHostAllocPortable);
        if (cerr != cudaSuccess || !sn.slab) {
            fprintf(stderr, "[MaYun V1.0.0 PrefixCache] cudaHostAlloc(%.1f MiB) failed (%s); skipping store\n",
                    alloc_b / (1024.0 * 1024.0), cudaGetErrorString(cerr));
            return;
        }
        sn.slab_bytes = alloc_b;
        size_t o = 0;
        sn.k_cache    = sn.slab + o; o += sz_kc;
        sn.v_cache    = sn.slab + o; o += sz_vc;
        sn.k_scale    = reinterpret_cast<float*>(sn.slab + o);    o += sz_ks;
        sn.v_scale    = reinterpret_cast<float*>(sn.slab + o);    o += sz_vs;
        sn.k_idx_blk  = reinterpret_cast<uint16_t*>(sn.slab + o); o += sz_ib;
        sn.k_idx_tail = reinterpret_cast<uint16_t*>(sn.slab + o); o += sz_it;
        sn.gdn_ssm    = reinterpret_cast<float*>(sn.slab + o);    o += sz_ssm;
        sn.gdn_conv   = reinterpret_cast<uint16_t*>(sn.slab + o); o += sz_conv;
        sn.ple_hist   = reinterpret_cast<uint16_t*>(sn.slab + o); o += sz_ple;
        sn.df2_kv     = (g == 1 && sz_df2 > 0) ? (sn.slab + o) : nullptr;
    }

    auto store_gpu = [&](int g) {
        Q4_CUDA_CHECK(cudaSetDevice(g));
        auto& sn = entry->gpu[g];
        auto st = comp_stream_[g];
        for (int i = 0; i < 10; ++i) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(sn.k_cache + (size_t)i * prefix_len * 256, kv_[g].k_cache[i] + (size_t)kv_base * 256, (size_t)prefix_len * 256, cudaMemcpyDeviceToHost, st));
            Q4_CUDA_CHECK(cudaMemcpyAsync(sn.v_cache + (size_t)i * prefix_len * 256, kv_[g].v_cache[i] + (size_t)kv_base * 256, (size_t)prefix_len * 256, cudaMemcpyDeviceToHost, st));
            Q4_CUDA_CHECK(cudaMemcpyAsync(sn.k_scale + (size_t)i * prefix_len, kv_[g].k_scale[i] + kv_base, (size_t)prefix_len * sizeof(float), cudaMemcpyDeviceToHost, st));
            Q4_CUDA_CHECK(cudaMemcpyAsync(sn.v_scale + (size_t)i * prefix_len, kv_[g].v_scale[i] + kv_base, (size_t)prefix_len * sizeof(float), cudaMemcpyDeviceToHost, st));
            Q4_CUDA_CHECK(cudaMemcpyAsync(sn.k_idx_blk + (size_t)i * (prefix_len >> 2) * 128, kv_[g].k_idx_blk[i] + (size_t)(kv_base >> 2) * 128, (size_t)(prefix_len >> 2) * 128 * 2, cudaMemcpyDeviceToHost, st));
            Q4_CUDA_CHECK(cudaMemcpyAsync(sn.k_idx_tail + (size_t)i * 4 * 128, kv_[g].k_idx_tail[i] + (size_t)slot_id * 4 * 128, 4ULL * 128 * 2, cudaMemcpyDeviceToHost, st));
        }
        for (int i = 0; i < 30; ++i) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(sn.gdn_ssm + (size_t)i * n_v_loc_ * 16384, kv_[g].gdn_ssm[i] + (size_t)slot_id * n_v_loc_ * 16384, (size_t)n_v_loc_ * 16384 * sizeof(float), cudaMemcpyDeviceToHost, st));
            Q4_CUDA_CHECK(cudaMemcpyAsync(sn.gdn_conv + (size_t)i * 3 * qkv_lin_loc_, kv_[g].gdn_conv[i] + (size_t)slot_id * 3 * qkv_lin_loc_, 3ULL * qkv_lin_loc_ * 2, cudaMemcpyDeviceToHost, st));
        }
        Q4_CUDA_CHECK(cudaMemcpyAsync(sn.ple_hist, kv_[g].ple_hist + (size_t)slot_id * 9 * 8192, 9ULL * 8192 * 2, cudaMemcpyDeviceToHost, st));
        if (g == 1 && sn.df2_kv) dflash2_.save_slot_kv(slot_id, prefix_len, sn.df2_kv, st);
        Q4_CUDA_CHECK(cudaStreamSynchronize(st));
    };
    run_tp2([&]{ store_gpu(0); }, [&]{ store_gpu(1); });

    prefix_cache_bytes_ += entry->bytes;
    prefix_cache_.push_back(std::move(entry));
}

size_t Qwen4Engine::evict_prefix_cache_to_bytes(size_t target_bytes) {
    size_t freed = 0;
    while (!prefix_cache_.empty() && prefix_cache_bytes_ > target_bytes) {
        auto victim = std::min_element(prefix_cache_.begin(), prefix_cache_.end(),
            [](const auto& a, const auto& b) { return a->last_use < b->last_use; });
        size_t b = (*victim)->bytes;
        prefix_cache_bytes_ -= b;
        freed += b;
        prefix_cache_.erase(victim);
    }
    return freed;
}

} // namespace mayun_q4
