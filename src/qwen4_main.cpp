#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <fcntl.h>
#include <unistd.h>

int run_qwen4_server(
    const std::string& model_dir,
    const std::string& model_id,
    const std::string& host,
    int port,
    int max_slots,
    int max_ctx
);

int main(int argc, char** argv) {
    std::string model_dir = "/opt/models/qwen4-35b-a3b-heretic-nvfp4";
    std::string model_id  = "MaYun-Qwen4-35B-A3B-Uncensored";
    std::string host      = "0.0.0.0";
    int port      = 8000;
    int max_slots = 16;
    int max_ctx   = 1048576;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--model-id") == 0 && i + 1 < argc) model_id = argv[++i];
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-slots") == 0 && i + 1 < argc) max_slots = std::max(1, std::min(64, std::atoi(argv[++i])));
        else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
    }

    int dma_lat_fd = open("/dev/cpu_dma_latency", O_WRONLY);
    if (dma_lat_fd >= 0) {
        int32_t zero_us = 0;
        if (write(dma_lat_fd, &zero_us, sizeof(zero_us)) < 0) {}
    }

    printf("================================================================\n");
    printf("  MaYun V1.0.0 — 100%% Original TP=2 Qwen4-35B-A3B Blackwell Engine\n");
    printf("  Model: %s\n", model_dir.c_str());
    printf("  Slots: %d | Max Context: %d | 27L BF16 Vision + 3D MRoPE + 30 GDN + 10 QSA + 256 NVFP4 MoE + 20.5B Host-PLE + DFlash2\n", max_slots, max_ctx);
    printf("================================================================\n");
    fflush(stdout);

    return run_qwen4_server(model_dir, model_id, host, port, max_slots, max_ctx);
}
