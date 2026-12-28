<div align="center">

<img src="assets/hero_banner.png" alt="MaYun-5060Ti V1.0.0 Hero Banner" width="100%"/>

<br/>

**🌐 English** &nbsp;|&nbsp; [简体中文](README.zh-CN.md) &nbsp;|&nbsp; [日本語](README.ja.md) &nbsp;|&nbsp; [한국어](README.ko.md)

<br/>

[![Release](https://img.shields.io/badge/Release-V1.0.0-10B981?style=for-the-badge&logo=github)](https://github.com/ZackO2o/MaYun-5060Ti/releases)
[![CUDA](https://img.shields.io/badge/CUDA-13.0%20sm__120a-06B6D4?style=for-the-badge&logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Zero-Spill](https://img.shields.io/badge/PTXAS-215%2F215%20Zero--Spill-10B981?style=for-the-badge)](build.sh)
[![Context](https://img.shields.io/badge/Context-1M%20%2B%2027L%20Vision-8B5CF6?style=for-the-badge)](#-engine-architecture--core-innovations)
[![Original](https://img.shields.io/badge/Code-100%25%20Original%20C%2B%2B17%2FCUDA-F59E0B?style=for-the-badge)](#-project-structure)
[![License](https://img.shields.io/badge/License-MIT-64748B?style=for-the-badge)](LICENSE)

<h3>2× Consumer RTX 5060 Ti 16GB × 12-Year-Old Xeon E5 + DDR3-1600 Platform<br/>100% Original C++17 / CUDA Blackwell Engine Driving Full-Precision 35B-A3B Multimodal 1M-Context Inference</h3>

[**Benchmarks**](#-flagship-performance-benchmarks) · [**Multi-Model Shootout**](#-multi-model-shootout-same-2-rtx-5060-ti-rig) · [**Hardware Specs**](#-test-hardware--software-configuration) · [**Full Recipe**](#-complete-deployment-recipe) · [**Architecture**](#-engine-architecture--core-innovations) · [**API Guide**](#-openai-compatible-api-quick-start)

</div>

---

## ⚡ Why MaYun-5060Ti V1.0.0?

Serving a modern hybrid-architecture **35B-A3B** multimodal model (`30× GDN Linear Attention + 10× QSA Sparse Attention + 256-Expert NVFP4 MoE + 20.5B N-Gram PLE + 27-Layer Native BF16 Vision`) at full **1M context** typically demands costly datacenter GPUs or unified-memory workstations.

**MaYun V1.0.0** is written **100% from scratch in pure C++17 & Blackwell `sm_120a` CUDA** — **zero PyTorch, zero vLLM, zero llama.cpp**. On just two consumer **RTX 5060 Ti 16GB** GPUs (**no NVLink**, plugged into a **12-year-old Intel Xeon E5-2673 v3 + DDR3-1600 + PCIe Gen3 x8** board), it shatters the PCIe and VRAM walls:

- 🚀 **Blazing Single-Stream Decode**: **`241.6 tok/s`** code editing (`34.5 ms` TTFT), **`211.0 tok/s`** code generation, **`169.7 tok/s`** prose reasoning, and **`149.9 tok/s`** at 64K context — with mathematically lossless Leviathan rejection sampling.
- 🔥 **True Multi-User Concurrency**: **`558.9 tok/s`** aggregate at `C=8` (`71.2 tok/s/user`), **`412.5 tok/s`** at `C=4` (`104.2 tok/s/user`), and **`C=10`** stress-tested at **10/10 exact with zero cross-slot bleed**.
- ⚡ **Brute-Force Long-Context Prefill**: **`7,385.9 tok/s`** cold prefill at 64K (`54,624` prompt tokens, `7.40 s` TTFT); Pinned VRAM Prefix-Cache drops warm TTFT to **`70.3 ms`** (**`105×` faster**).
- 🧠 **Zero Compromises on Capabilities**: Full **1M (`1,048,576`) context**, **27-layer native BF16 Vision + 3D MRoPE** (`0 B` idle VRAM), **native OpenAI Tool Calling SSE**, and **13-parameter Anti-Overthinking Reasoning Guard**.
- 🛡️ **Industrial-Grade Hardware Safety**: **`215 / 215`** compiled `sm_120a` CUDA kernels verified at **`0` bytes register spill (`SPILLS = 0`)**; 25s idle power stays at **`16.2–17.4 W`**, **`46–47 °C`**, **`0 XID`**, with **`3.6 GiB`** free VRAM headroom across the pair.

---

## 📊 Flagship Performance Benchmarks

<div align="center">
<img src="assets/perf_decode_concurrency.png" alt="MaYun V1.0.0 Decode & Concurrency Scaling" width="100%"/>
<br/><br/>
<img src="assets/perf_prefill_vram.png" alt="MaYun V1.0.0 64K Prefill & VRAM Efficiency" width="100%"/>
</div>

### Steady-State Benchmark Summary (`Qwen4-35B-A3B-Heretic-NVFP4 + DFlash2`)

> Measured end-to-end on the exact hardware below (`2× RTX 5060 Ti 16GB` + `Xeon E5-2673 v3` + `128GB DDR3-1600` + `PCIe Gen3 x8`) with all production features active (1M context, 27L BF16 Vision, Tools, DFlash2, SmartPrecision, Anti-Overthinking).

| Workload | Concurrency | Input / Output Tokens | TTFT | Throughput | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Code Edit (`CopyWin16`)** | `C=1` | Short / `512` | **`34.5 ms`** | **`241.6 tok/s`** decode | E2E `238.2 tok/s` |
| **Code Generation** | `C=1` | Short / `512` | **`57.6 ms`** | **`211.0 tok/s`** decode | E2E `206.5 tok/s` |
| **Prose & Reasoning** | `C=1` | Short / `512` | **`59.9 ms`** | **`169.7 tok/s`** decode | E2E `166.7 tok/s` |
| **2-User Concurrent** | `C=2` | `512` total out | — | **`318.1 tok/s`** agg | `164.8 tok/s` per stream |
| **4-User Concurrent** | `C=4` | `1,024` total out | — | **`412.5 tok/s`** agg | `104.2 tok/s` per stream |
| **8-User Concurrent** | `C=8` | `2,048` total out | — | **`558.9 tok/s`** agg | `71.2 tok/s` per stream |
| **10-User Isolation Stress** | `C=10` | 10 simultaneous slots | — | **Wall `3.14 s`** | **10/10 exact · `bleed=0`** |
| **64K Cold Prefill** | `C=1` | `54,624` prompt | `7.40 s` | **`7,385.9 tok/s`** prefill | Followed by **`149.9 tok/s`** decode |
| **64K Warm Prefix-Cache Hit** | `C=1` | `54,604` cached | **`70.3 ms`** | **`105×` faster TTFT** | Pinned VRAM Prefix-Cache |

---

## 🏆 Multi-Model Shootout (Same 2× RTX 5060 Ti Rig)

In addition to our flagship **Qwen4-35B-A3B** engine published in this repository, we also benchmarked two additional uncensored multimodal models using our native MaYun engine family on the **exact same `2× RTX 5060 Ti 16GB` + `Xeon E5` + `128GB DDR3` machine** — including running a massive **220B-A12B (`Hy4.1-Flash`)** model at **`21.96–23.15 tok/s`** with zero disk swap!

<div align="center">
<img src="assets/multi_model_comparison.png" alt="Multi-Model Shootout on 2x RTX 5060 Ti 16GB" width="100%"/>
</div>

### Side-by-Side Specs, Speed & 15-Task Hard Arena Matrix

| Dimension | **Qwen4-35B-A3B-Heretic** *(Default Flagship)* | **Muse-1.5-30B-Uncensored** | **Hy4.1-Flash-Unbound-220B** |
| :--- | :---: | :---: | :---: |
| **Total / Active Params** | `35B` / `3B` MoE (+ `20.5B` PLE) | `30B` / `~3B` MoE | **`220B` / `11.3B` Text + `0.43B` Vision** (+ `63.5B` Engram) |
| **Quantization & Placement** | `NVFP4` Dual-GPU `TP=2 + SP2-TBO` + Host PLE | `NVFP4` Dual-GPU `TP=2` Full VRAM | `NKQ-Q4_K_M + IQ4_NL` Dual-GPU `PP=2` + `4,151` Hot-Expert VRAM Cache + `116.8 GiB` mlock AVX2 + GPU-1 `DFly2.1` |
| **Context Window** | **1M (`1,048,576`)** | **1M (`1,048,576`)** | **1M Architecture** (`131K` active KV, SWA+DSA verified) |
| **Native Vision (`0 B` Idle VRAM)** | **27L BF16 Qwen4-VL + 3D MRoPE** (`0.10 s` cached) | **50L BF16 ViT-G/14** | **27L BF16 SigLIP2-So400M + 3D MRoPE** (`200 ms`) |
| **Code Decode** | **`211.0 tok/s`** (Edit **`241.6 tok/s`**) | `162.9 tok/s` | **`21.96 tok/s`** (`DFly2.1` zero-copy GPU-1) |
| **Prose Decode** | **`169.7 tok/s`** | `53.4 tok/s` | **`13.06 tok/s`** (`0.00 MB` disk fault / `0` Swap) |
| **Structured / JSON Decode** | **`332.3 tok/s`** | `309.0 tok/s` | **`23.15 tok/s`** (`5.47` avg accept) |
| **Cold Prefill** | **`7,385.9`** (64K) / **`8,129 tok/s`** (32K) | `5,346` (8K) / `5,109 tok/s` (32K) | `32.1 – 37.7 tok/s` (DDR3-1600 bandwidth bound) |
| **Dual-GPU Idle VRAM** | `28.1 GiB / 32 GiB` (`3.6 GiB` free) | `~24.0 GiB / 32 GiB` (`~8 GiB` free) | `28.4 GiB / 32 GiB` (`~3.6 GiB` free) |
| **15-Task Hard Arena (`150` pts)** | **`139.5 / 150`** (**`35.3 s` total** — `2.2×–16×` faster!) | **`140.0 / 150`** (`77.0 s` total — `14/15` full marks) | **`137.5 / 150`** (`~575 s` total — top literary prose) |
| **Key Strength** | **Best all-rounder & production flagship** (only 100% on 3-bug binary-search audit, fastest long-ctx & vision) | **Strictest IFEval formatting & concise execution** (`C=64` slots) | **Highest literary prose quality & concise CoT** (220B knowledge ceiling on consumer hardware) |

---

## 🖥️ Test Hardware & Software Configuration

These numbers were **not** captured on an H200 or PCIe Gen5 server — they come from an ultra-accessible consumer dual-GPU + vintage Xeon build, proving what bare-metal CUDA engineering can extract from PCIe Gen3 x8:

| Component | Exact Hardware / Software Spec | Engineering Impact |
| :--- | :--- | :--- |
| **GPUs** | `2 × NVIDIA GeForce RTX 5060 Ti 16GB` | Blackwell `sm_120a` · `32 GB` total GDDR7 · **No NVLink** |
| **PCIe Topology** | `PCIe Gen3 x8` (`PHB` shared Host Bridge) | ~6.5 GB/s unidirectional — overcome via FP8-wire compression & TBO |
| **CPU** | `1 × Intel Xeon E5-2673 v3 @ 2.40 GHz` | 12 Cores / 24 Threads · Single NUMA 0 (2014 Haswell-EP) |
| **System RAM** | `128 GB DDR3 @ 1600 MT/s` (`4 × 32 GB`) | Hosts 20.5B FP8 PLE (`19.07 GiB`) + Prefix LRU (`≤12 GiB`) + Vision pinned slab |
| **OS & Kernel** | `Ubuntu 26.04 LTS` (`Linux 7.0.0-48-generic`) | Kernel args: `iommu=pt intel_iommu=on` |
| **Driver / CUDA** | `NVIDIA Driver 580.196.11` · `CUDA 13.0.88` | Native `sm_120a` `mxf4nvf4` & hardware PDL support |
| **Compilers** | `g++ 15.2.0` + `nvcc 13.0` (`-O3 -std=c++17`) | Zero-warning build · `215 / 215` kernels at `0` register spills |

### Dual-GPU VRAM & 25-Second Post-Load Idle Audit

| GPU | VRAM Used | Free Headroom | Temp | Idle Power | Live XID Faults |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GPU 0** (`RTX 5060 Ti 16GB`) | `13,844 MiB` (`84.9%`) | **`2,003 MiB`** | `47 °C` | **`17.44 W`** | **`0`** |
| **GPU 1** (`RTX 5060 Ti 16GB`) | `14,272 MiB` (`87.5%`) | **`1,577 MiB`** | `46 °C` | **`16.19 W`** | **`0`** |

---

## 🧪 Complete Deployment Recipe

### 1. Recommended Model Weights

| Role | HuggingFace Repository | Disk Size | Memory Placement |
| :--- | :--- | :---: | :--- |
| **Main Uncensored Multimodal Model** | [`yanauto/Qwen4-35B-A3B-Heretic-NVFP4`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic-NVFP4) | `44 GiB` (11 shards) | MoE + Dense + 288K FP8-KV in Dual VRAM; 20.5B PLE (`19.07 GiB`) & Embed in Host RAM |
| **Parallel Diffusion Drafter** | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | `754 MiB` (1 shard) | ~`250 MiB` FP8 + CUDA-Graphed on GPU 1 |

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download yanauto/Qwen4-35B-A3B-Heretic-NVFP4 --local-dir /opt/models/qwen4-35b-a3b-heretic-nvfp4
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2       --local-dir /opt/models/qwen4-35b-a3b-dflash2
```

### 2. Safe PCIe & Linux Host Tuning (Recommended for PCIe Gen3 x8)

1. Add `iommu=pt intel_iommu=on` to `GRUB_CMDLINE_LINUX_DEFAULT` in `/etc/default/grub`, run `sudo update-grub`, and reboot.
2. Apply [`scripts/hw-tune.sh`](scripts/hw-tune.sh):
   ```bash
   sudo bash scripts/hw-tune.sh
   ```
   - Enables persistence mode (`nvidia-smi -pm 1`) and raises GPU PCIe `MaxReadReq` to **`4096 B`**
   - Disables PCIe ACS on parent bridges strictly when `iommu=pt` is active
   - Disables deep CPU C-states to eliminate UVA spin-barrier wake latency
   - Sets `vm.swappiness=1`, `vm.vfs_cache_pressure=50`, `kernel.numa_balancing=0`
   - Configures GPU boost window `2100..3090 MHz` (instant TTFT while idling at `15–17 W` P3)

### 3. Build & Verify Zero-Spill `sm_120a` Kernels

```bash
git clone https://github.com/ZackO2o/MaYun-5060Ti.git
cd MaYun-5060Ti

# Parallel build -> build/mayun-5060ti
bash build.sh

# Optional: full PTXAS register-spill audit (verifies 215/215 kernels at 0 spills)
bash build.sh ptxas
```

### 4. Launch Command & Environment Variables

```bash
./build/mayun-5060ti \
  --model /opt/models/qwen4-35b-a3b-heretic-nvfp4 \
  --model-id MaYun-Qwen4-35B-A3B-Uncensored \
  --host 0.0.0.0 \
  --port 8000 \
  --max-slots 16 \
  --max-ctx 1048576
```

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `MAYUN_DFLASH_DIR` | `/opt/models/qwen4-35b-a3b-dflash2` | Path to DFlash2 speculative drafter weights |
| `MAYUN_API_KEY` | *(empty — open)* | Enables `Authorization: Bearer <KEY>` auth when set |
| `MAYUN_DFLASH_STATS` | `0` | Set `1` to log per-round speculation acceptance & latency |
| `MAYUN_ADAPTIVE_K` | `1` | Survival-Probability dynamic verify-K (`M=3/5/8`) + `CopyWin16` |
| `MAYUN_DISABLE_DFLASH` | `0` | Set `1` to disable DFlash2 for autoregressive baselines |

<details>
<summary><b>Click to expand Systemd Production Unit Template (<code>/etc/systemd/system/mayun-5060ti.service</code>)</b></summary>

```ini
[Unit]
Description=MaYun V1.0.0 Blackwell Dual-5060Ti Qwen4-35B-A3B Engine
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/MaYun-5060Ti
Environment=MAYUN_DFLASH_DIR=/opt/models/qwen4-35b-a3b-dflash2
ExecStartPre=/bin/bash /opt/MaYun-5060Ti/scripts/hw-tune.sh
ExecStart=/opt/MaYun-5060Ti/build/mayun-5060ti \
    --model /opt/models/qwen4-35b-a3b-heretic-nvfp4 \
    --model-id MaYun-Qwen4-35B-A3B-Uncensored \
    --host 0.0.0.0 --port 8000 --max-slots 16 --max-ctx 1048576
Restart=on-failure
RestartSec=3
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
```

</details>

---

## 🏗️ Engine Architecture & Core Innovations

<div align="center">
<img src="assets/architecture.png" alt="MaYun V1.0.0 Engine Architecture" width="100%"/>
</div>

1. **SP2 + TP2-TBO Zero-Drain Micro-Batch Overlap**: Splits prefill into dual micro-batches, compresses cross-GPU wire transfers with per-row FP8 (halving PCIe traffic), and hides full-duplex DMA 100% behind compute — hitting **`7,385.9 tok/s`** over `PCIe Gen3 x8`.
2. **MoE-TETRIS-L2 Native `sm_120a` W4A4 Grouped GEMM**: 4-tier tile builder + `TM=64` 2-stage `cp.async` L2-resident kernels + in-place NVFP4 writeback, paired with small-M Zero-Gather Transposed-MMA and Blackwell PDL — **`215/215` kernels with `0` register spills**.
3. **SmartPrecision Accuracy Guard**: Protects numerically sensitive boundary layers (`L0 / L1 / L38 / L39`) with W4A16 BF16 activations while running interior layers at peak Blackwell FP8/NVFP4 throughput.
4. **All-Slot Batched DFlash2 + CopyWin16 Speculation**: CUDA-Graphed DFlash2 parallel diffusion drafting for both single-stream and batched (`S=1..8`) decode + `<5 µs` zero-VRAM CPU Dual-SAM/CopyWin16 + Ping-Pong SSM zero-copy rollback + mathematically lossless Leviathan verification (`topk=64`).
5. **Certified 2-Stage Q2+BF16 LM-Head**: Screens the 248K vocabulary in 2-bit with a Cauchy-Schwarz mathematical error certificate followed by exact BF16 rescoring.
6. **Zero-VRAM-Idle 20.5B Host-PLE & 27L BF16 Vision**: Keeps the 20.5B FP8 N-Gram PLE table (`19.07 GiB`) in Host RAM with 16-thread overlapped prefetch; streams the 27-layer BF16 Vision encoder from an `851.8 MiB` pinned host slab (`0 B` idle VRAM) with full 3D MRoPE.
7. **Production Anti-Overthinking & Reasoning Budget Guard**: Compatible with 13 parameter styles (`reasoning_effort`, `max_thinking_tokens`, `thinking_budget`, `thinking`, `chat_template_kwargs.thinking`, etc.), featuring safe hard-close sequences, duplicate `</think>` restart prevention, tight-budget answer preservation, and 3-gram soft-loop circuit breaking.
8. **5-State Memory PressureMonitor & Pinned VRAM Prefix-Cache**: Tracks host available memory and bidirectional multimodal image stamps to prevent false prefix hits and proactively evict prefix slabs before OOM.

---

## ✅ Production Quality & Edge-Case Verification (`8 / 8 PASS`)

| Verification Test | Status | Measured Result |
| :--- | :---: | :--- |
| **Forced Tool-Call SSE (`tool_calls`)** | ✅ PASS | Valid structured `tool_calls` + `completion_tokens_details` (`0.47 s`) |
| **Thinking Disabled (`reasoning_effort=off`)** | ✅ PASS | Clean direct response, zero leaked `<think>` (`0.04 s`) |
| **Tight-Budget Forced-Close (`max_tokens=48`)** | ✅ PASS | Preserves `</think>` closure & visible answer with zero garbling |
| **Vision + 3D MRoPE + Forced-Close Batch-Bridge** | ✅ PASS | Accurate image description & clean forced-close (`2.59 s`) |
| **Complex SVG Stress (`Pelican` & `Cat-Bike` `high @8192`)** | ✅ PASS | Both `finish_reason=stop` in `24.2–25.5 s`, `6,021–9,817 ch` valid XML, `0` restarts |
| **Mixed Concurrency (`C=4` mixed + `C=10` full stress)** | ✅ PASS | `100%` isolated, `bleed=0`, `loop_breaks=0` |
| **PTXAS `sm_120a` & 25s Idle Hardware Safety** | ✅ PASS | `215/215` `SPILLS=0`, `16.2–17.4 W`, `46–47 °C`, `0 XID` |

---

## 🔌 OpenAI-Compatible API Quick Start

### Chat & Reasoning Budget Control
```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MaYun-Qwen4-35B-A3B-Uncensored",
    "messages": [{"role": "user", "content": "Write a lock-free SPSC ring buffer in C++20"}],
    "reasoning_effort": "medium",
    "max_tokens": 2048,
    "stream": true
  }'
```
- Instant no-think mode: `"reasoning_effort": "off"` or `"thinking": false`.
- Explicit reasoning cap: `"max_thinking_tokens": 1024` or `"thinking_budget": 1024`.

### Multimodal Vision Input (Base64 / Image URL)
```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MaYun-Qwen4-35B-A3B-Uncensored",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "Describe every detail in this image."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<YOUR_BASE64>"}}
      ]
    }],
    "max_tokens": 1024
  }'
```

### Live Health & Pressure Telemetry
```bash
curl http://127.0.0.1:8000/health
```

---

## 📁 Project Structure

```text
MaYun-5060Ti/
├── README.md                     # English documentation (Default)
├── README.zh-CN.md               # Simplified Chinese documentation
├── README.ja.md                  # Japanese documentation
├── README.ko.md                  # Korean documentation
├── LICENSE                       # MIT License
├── build.sh                      # Parallel build + PTXAS sm_120a zero-spill audit
├── scripts/
│   └── hw-tune.sh                # Safe PCIe Gen3 x8 / MaxReadReq / C-State tuning script
├── assets/                       # 2x Retina English charts (+ assets/zh/ Chinese charts)
├── include/                      # 100% Original C++17 / CUDA headers (9 files)
└── src/                          # 100% Original C++17 / CUDA implementation (9 files)
```

---

## 📄 License

Released under the [MIT License](LICENSE). Upstream model weights remain subject to their respective licenses.
