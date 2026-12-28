<div align="center">

<img src="assets/hero_banner.png" alt="MaYun-5060Ti V1.0.0 Hero Banner" width="100%"/>

<br/>

[![Release](https://img.shields.io/badge/Release-V1.0.0-10B981?style=for-the-badge&logo=github)](https://github.com/ZackO2o/MaYun-5060Ti/releases)
[![CUDA](https://img.shields.io/badge/CUDA-13.0%20sm__120a-06B6D4?style=for-the-badge&logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Zero-Spill](https://img.shields.io/badge/PTXAS-215%2F215%20Zero--Spill-10B981?style=for-the-badge)](build.sh)
[![Context](https://img.shields.io/badge/Context-1M%20%2B%2027L%20Vision-8B5CF6?style=for-the-badge)](#引擎架构与核心技术)
[![Original](https://img.shields.io/badge/Code-100%25%20Original%20C%2B%2B17%2FCUDA-F59E0B?style=for-the-badge)](#项目目录结构)
[![License](https://img.shields.io/badge/License-MIT-64748B?style=for-the-badge)](LICENSE)

<h3>双卡消费级 RTX 5060 Ti 16GB × 十二年前 Xeon E5 + DDR3 老平台<br/>100% 自研原生 C++17 / CUDA Blackwell 引擎，满血驱动 35B-A3B 多模态 1M 上下文推理</h3>

[**实测数据**](#-核心性能实测) · [**硬件配置**](#-测试硬件与软件配置) · [**完整配方 (Recipe)**](#-完整部署配方-recipe) · [**系统架构**](#-引擎架构与核心技术) · [**API 使用**](#-openai-兼容-api-快速上手)

</div>

---

## ⚡ 为什么是 MaYun-5060Ti V1.0.0？

市面上跑 `35B-A3B` 混合架构（`30× GDN 线性注意力 + 10× QSA 稀疏注意力 + 256 专家 NVFP4 MoE + 20.5B N-Gram PLE + 27 层原生 BF16 视觉`）往往需要昂贵的数据中心级显卡或大内存统一架构。

**MaYun V1.0.0** 从第一性原理出发，**零 PyTorch / 零 vLLM / 零 llama.cpp 依赖**，用纯原创 C++17 + Blackwell `sm_120a` CUDA 内核，把两张普通消费级 **RTX 5060 Ti 16GB**（无 NVLink，甚至插在 **12 年前的 Intel Xeon E5-2673 v3 + DDR3-1600 + PCIe Gen3 x8** 主板上）压榨到了极致：

- 🚀 **单流极速 Decode**：代码改写 **`241.6 tok/s`**（TTFT `34.5 ms`）、代码生成 **`211.0 tok/s`**、散文推理 **`169.7 tok/s`**、64K 长文本 **`149.9 tok/s`**，数学无损拒绝采样，绝不降智。
- 🔥 **真多用户高并发**：8 路并发聚合 **`558.9 tok/s`**（每流仍达 `71.2 tok/s`），4 路并发聚合 **`412.5 tok/s`**（单流破百 `104.2 tok/s`），`C=10` 压测 **10/10 零串流**。
- ⚡ **长上下文暴力 Prefill**：`54,624` tokens 冷启动 Prefill **`7,385.9 tok/s`**（`7.40 s` 首字）；Prefix-Cache 命中后 TTFT 骤降至 **`70.3 ms`**（**`105×` 首字提速**）。
- 🧠 **完整满血功能，零妥协**：原生对齐 **1M (1,048,576) 上下文**、**27 层 BF16 Qwen4-VL 视觉 + 3D MRoPE**、**OpenAI 原生工具调用 SSE**、**防雷霆大思考预算硬保护**。
- 🛡️ **工业级硬件安全**：全部 **`215 / 215`** 个 `sm_120a` CUDA 核函数实现 **0 字节寄存器溢出 (`SPILLS = 0`)**；25 秒空载功耗仅 **`16.2–17.4 W`**、温度 **`46–47 °C`**、**`0 XID`**，双卡保留 **`3.6 GiB`** 显存安全余量。

---

## 📊 核心性能实测

<div align="center">
<img src="assets/perf_decode_concurrency.png" alt="MaYun V1.0.0 Decode & Concurrency Scaling" width="100%"/>
<br/><br/>
<img src="assets/perf_prefill_vram.png" alt="MaYun V1.0.0 64K Prefill & VRAM Efficiency" width="100%"/>
</div>

### 完整稳态性能数据汇总

> 所有数据均在下方真实硬件平台（`2× RTX 5060 Ti 16GB` + `Xeon E5-2673 v3` + `128GB DDR3-1600` + `PCIe Gen3 x8`）上开启全功能（1M 上下文 + Vision + Tools + DFlash2 + SmartPrecision + 防过度思考）端到端实测获得。

| 测试场景 | 并发度 | 输入 / 输出 Tokens | 首字延迟 (TTFT) | Decode / Prefill 速度 | 备注 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **代码改写 (CopyWin16)** | `C=1` | 短 Prompt / `512` | **`34.5 ms`** | **`241.6 tok/s`** | E2E `238.2 tok/s` |
| **代码生成 (Code)** | `C=1` | 短 Prompt / `512` | **`57.6 ms`** | **`211.0 tok/s`** | E2E `206.5 tok/s` |
| **散文与逻辑推理 (Prose)** | `C=1` | 短 Prompt / `512` | **`59.9 ms`** | **`169.7 tok/s`** | E2E `166.7 tok/s` |
| **2 路并发稳态** | `C=2` | 合计输出 `512` | — | **`318.1 tok/s`** 聚合 | 单流均值 `164.8 tok/s` |
| **4 路并发稳态** | `C=4` | 合计输出 `1,024` | — | **`412.5 tok/s`** 聚合 | 单流均值 `104.2 tok/s` |
| **8 路并发稳态** | `C=8` | 合计输出 `2,048` | — | **`558.9 tok/s`** 聚合 | 单流均值 `71.2 tok/s` |
| **10 路并发隔离压测** | `C=10` | 10 槽位同时推理 | — | **Wall `3.14 s`** | **10/10 精确通过 · 0 串流** |
| **64K 长文本冷启动** | `C=1` | `54,624` / 长生成 | `7.40 s` | **Prefill `7,385.9 tok/s`** | 随后 Decode **`149.9 tok/s`** |
| **64K 长文本缓存命中** | `C=1` | `54,604` cached | **`70.3 ms`** | **`105×` 首字提速** | Pinned VRAM Prefix-Cache |

---

## 🖥️ 测试硬件与软件配置

这套惊人数据并非跑在昂贵的 H200 / PCIe Gen5 服务器上，而是跑在一台**极其亲民的老平台双卡主机**上——证明了纯原生 CUDA 架构优化对 PCIe 瓶颈与显存墙的彻底击穿：

| 组件 | 实际配置详情 | 关键说明 |
| :--- | :--- | :--- |
| **GPU** | `2 × NVIDIA GeForce RTX 5060 Ti 16GB` | Blackwell `sm_120a` · 总计 32 GB GDDR7 · **无 NVLink** |
| **PCIe 拓扑** | `PCIe Gen3 x8` (`PHB` 同 Host Bridge 直通) | 单向有效带宽仅 ~6.5 GB/s，靠 FP8 线缆压缩与 TBO 重叠打满 |
| **CPU** | `1 × Intel Xeon E5-2673 v3 @ 2.40 GHz` | 12 核 24 线程 · 单路 NUMA 0（2014 Haswell-EP 平台） |
| **主机内存** | `128 GB DDR3 @ 1600 MT/s` (`4 × 32 GB`) | 承载 20.5B FP8 PLE (`19.07 GiB`) + Prefix LRU (`≤12 GiB`) + 视觉锁页缓存 |
| **操作系统** | `Ubuntu 26.04 LTS` (`Linux 7.0.0-48-generic`) | 内核参数开启 `iommu=pt intel_iommu=on` |
| **驱动 / CUDA** | `NVIDIA Driver 580.196.11` · `CUDA 13.0.88` | 原生支持 Blackwell `sm_120a` `mxf4nvf4` 与 PDL 硬件指令 |
| **编译器** | `g++ 15.2.0` + `nvcc 13.0` (`-O3 -std=c++17`) | 零警告编译，`215 / 215` 核函数 `0 spill` |

### 双卡显存与空载实测快照（25 秒压测静置后）

| 设备 | 已用显存 | 剩余安全余量 | 温度 | 空载功耗 | XID 硬件错误 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GPU 0** (`RTX 5060 Ti 16GB`) | `13,844 MiB` (`84.9%`) | **`2,003 MiB`** | `47 °C` | **`17.44 W`** | **`0`** |
| **GPU 1** (`RTX 5060 Ti 16GB`) | `14,272 MiB` (`87.5%`) | **`1,577 MiB`** | `46 °C` | **`16.19 W`** | **`0`** |

---

## 🧪 完整部署配方 (Recipe)

### 1. 模型权重配方（推荐组合）

| 角色 | 推荐 HuggingFace 仓库 | 磁盘体积 | 显存 / 内存落位 |
| :--- | :--- | :---: | :--- |
| **主力无审查多模态模型** | [`yanauto/Qwen4-35B-A3B-Heretic-NVFP4`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic-NVFP4) | `44 GiB` (11 shards) | MoE + Dense + 288K FP8-KV 在双卡显存；20.5B PLE (`19.07 GiB`) 与词嵌入在 Host RAM |
| **并行扩散投机草稿器** | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | `754 MiB` (1 shard) | GPU 1 常驻约 **`250 MiB`**（引擎加载时自动在线转为 FP8 + CUDA Graph） |

```bash
# 下载主力模型与 DFlash2 草稿器（示例路径 /opt/models）
pip install -U "huggingface_hub[cli]"
huggingface-cli download yanauto/Qwen4-35B-A3B-Heretic-NVFP4 --local-dir /opt/models/qwen4-35b-a3b-heretic-nvfp4
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2       --local-dir /opt/models/qwen4-35b-a3b-dflash2
```

### 2. 系统与 PCIe 底层调优配方（强烈推荐）

在 `PCIe Gen3 x8` 无 NVLink 环境下，以下安全调优可显著降低 UVA 通信延迟并提升大块 DMA 吞吐：

1. **GRUB 内核参数**（`/etc/default/grub` 中追加并 `update-grub` 后重启）：
   ```text
   iommu=pt intel_iommu=on
   ```
2. **执行一键安全硬件调优脚本**（详见 [`scripts/hw-tune.sh`](scripts/hw-tune.sh)）：
   ```bash
   sudo bash scripts/hw-tune.sh
   ```
   - 开启驱动持久模式 `nvidia-smi -pm 1`
   - 仅在 `iommu=pt` 生效时关闭 GPU 上游桥 PCIe ACS
   - 提升 GPU PCIe `MaxReadReq` 至 **`4096 B`**
   - 关闭 CPU 深度 C-States，消除 UVA Spin-Barrier 唤醒抖动
   - 设置 `vm.swappiness=1`、`vm.vfs_cache_pressure=50`、`kernel.numa_balancing=0`
   - 锁频窗口 `2100..3090 MHz`（首字零爬坡延迟，同时空载自动维持 `15–17 W` P3 低功耗）

### 3. 一键编译与 `sm_120a` 零溢出审计

```bash
git clone https://github.com/ZackO2o/MaYun-5060Ti.git
cd MaYun-5060Ti

# 并行编译（输出 build/mayun-5060ti）
bash build.sh

# 可选：执行全量 PTXAS sm_120a 寄存器溢出审计（验证 215/215 核函数 0 spill）
bash build.sh ptxas
```

### 4. 启动引擎（单行命令 & Systemd 生产配方）

```bash
# 快速启动（默认自动加载 /opt/models/qwen4-35b-a3b-dflash2）
./build/mayun-5060ti \
  --model /opt/models/qwen4-35b-a3b-heretic-nvfp4 \
  --model-id MaYun-Qwen4-35B-A3B-Uncensored \
  --host 0.0.0.0 \
  --port 8000 \
  --max-slots 16 \
  --max-ctx 1048576
```

#### 常用环境变量配方

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `MAYUN_DFLASH_DIR` | `/opt/models/qwen4-35b-a3b-dflash2` | DFlash2 投机草稿器权重路径 |
| `MAYUN_API_KEY` | 空（免鉴权） | 设置后启用 `Authorization: Bearer <KEY>` 鉴权 |
| `MAYUN_DFLASH_STATS` | `0` | 设为 `1` 时打印每轮投机接受率与耗时明细 |
| `MAYUN_ADAPTIVE_K` | `1` | 开启 Survival-K 动态验证步长 (`M=3/5/8`) + `CopyWin16` |
| `MAYUN_DISABLE_DFLASH` | `0` | 设为 `1` 可关闭 DFlash2 回退纯自回归对比 |

<details>
<summary><b>展开查看 Systemd 生产服务模板（<code>/etc/systemd/system/mayun-5060ti.service</code>）</b></summary>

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

## 🏗️ 引擎架构与核心技术

<div align="center">
<img src="assets/architecture.png" alt="MaYun V1.0.0 Engine Architecture" width="100%"/>
</div>

### 八大核心自研黑科技

1. **SP2 + TP2-TBO 零排水双微批流水线**：将长文本 Prefill 拆为双微批，利用 Per-Row FP8 线缆压缩将 PCIe 通信量砍半，并把全双工 DMA 通信 100% 掩盖在另一微批的计算背后，在 `PCIe Gen3 x8` 上跑出 **`7,385.9 tok/s`**。
2. **MoE-TETRIS-L2 原生 `sm_120a` NVFP4 分组矩阵乘**：4 级动态 Tile 排布 + `TM=64` 2-Stage `cp.async` 驻留 L2 缓存 + 原地 NVFP4 写回，配合小批（`M=2..8`）Zero-Gather 转置 MMA 与 Blackwell PDL 发射，全部 `215/215` 核函数零寄存器溢出。
3. **SmartPrecision 无损精度保护**：对数值敏感的首尾关键层（`L0 / L1 / L38 / L39`）启用 W4A16 BF16 激活保护，中间层采用高精度硬件 FP8/NVFP4，兼顾满血速度与零降智精度。
4. **All-Slot Batched DFlash2 + CopyWin16 投机解码**：单流与多并发（`S=1..8`）全面接入 CUDA-Graphed DFlash2 扩散草稿器 + CPU `<5 µs` Dual-SAM / CopyWin16 滚动匹配 + Ping-Pong SSM 零拷贝回滚，辅以数学无损 Leviathan 拒绝采样（支持 `topk=64`）。
5. **Certified 2-Stage Q2+BF16 词表投影**：248K 超大词表采用 2-Bit 粗筛 + Cauchy-Schwarz 误差上界数学证书 + BF16 精确重打分，相比全量 BF16 LM-Head 提速数倍且保持 Top-K 精确一致。
6. **20.5B Host-PLE & 27L BF16 视觉零空载显存卸载**：20.5B N-Gram PLE 表常驻主机内存（`19.07 GiB`），16 线程异步预取完全隐藏延迟；27 层原生 BF16 视觉编码器通过 `851.8 MiB` 锁页主机块按需流式加载，空载显存占用 **`0 B`**，并支持完整 3D MRoPE。
7. **工业级防过度思考与思考预算保护**：全面兼容 `reasoning_effort`（`off/none/low/medium/high/xhigh`）、`max_thinking_tokens`、`thinking_budget`、`thinking`、`chat_template_kwargs.thinking` 等 13 种主流参数形态；内置安全闭合序列、防二次重启思考保护、紧预算保底输出与 3-gram 软循环熔断。
8. **5 级内存压力监控与 Pinned VRAM Prefix-Cache**：实时监控宿主可用内存与 VRAM 轨迹，支持双向多模态图像戳校验防前缀误命中，并在内存紧张时按 LRU 自动温和回收 Prefix Slab，杜绝 OOM。

---

## ✅ 生产质量与边界验收总览

| 验收项 | 结果 | 实测细节 |
| :--- | :---: | :--- |
| **强制工具调用 SSE (`tool_calls`)** | ✅ PASS | 严格输出结构化 `tool_calls` + `completion_tokens_details`（`0.47 s`） |
| **关闭思考极速直答 (`reasoning_effort=off`)** | ✅ PASS | 无多余思维链，精确返回（`0.04 s`） |
| **极紧预算强制收尾 (`max_tokens=48`)** | ✅ PASS | 触发安全 `</think>` 闭合后保留正文预算，零截断乱码 |
| **多模态视觉 + 3D MRoPE + 强制收尾** | ✅ PASS | 精确识别图像色彩/内容并正确走完 Batch-Bridge（`2.59 s`） |
| **复杂长 SVG 推理压测（Pelican & Cat-Bike `high @8192`）** | ✅ PASS | 均在 `24.2–25.5 s` 内 `finish_reason=stop`，输出 `6,021–9,817 ch` 合法 XML，无复读重启 |
| **混合并发隔离（`C=4` 混合思考/关闭 + `C=10` 满载）** | ✅ PASS | `100%` 精确隔离，零跨槽位串流（`bleed=0`），`loop_breaks=0` |
| **PTXAS `sm_120a` 零溢出 + 25s 空载安全** | ✅ PASS | `215/215` 核函数 `SPILLS=0`，空载 `16.2–17.4 W` / `46–47 °C` / `0 XID` |

---

## 🔌 OpenAI 兼容 API 快速上手

### 1. 基础对话与思考预算控制

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MaYun-Qwen4-35B-A3B-Uncensored",
    "messages": [{"role": "user", "content": "用 C++20 写一个无锁环形队列"}],
    "reasoning_effort": "medium",
    "max_tokens": 2048,
    "stream": true
  }'
```

- 极速关闭思考：传入 `"reasoning_effort": "off"` 或 `"thinking": false`。
- 精确限制思考 token 上限：传入 `"max_thinking_tokens": 1024` 或 `"thinking_budget": 1024`。

### 2. 多模态视觉识别（Base64 / Image URL）

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MaYun-Qwen4-35B-A3B-Uncensored",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "详细描述这张图片的内容"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<YOUR_BASE64>"}}
      ]
    }],
    "max_tokens": 1024
  }'
```

### 3. 服务健康与运行指标观测

```bash
curl http://127.0.0.1:8000/health
```

返回字段包含引擎状态、当前内存压力等级（`Normal` / `Elevated` / `High` / `Critical`）、宿主可用内存、累计请求数、强制闭合次数与循环熔断统计。

---

## 📁 项目目录结构

```text
MaYun-5060Ti/
├── README.md                     # 项目说明、实测数据与完整部署配方
├── LICENSE                       # MIT 开源协议
├── build.sh                      # 一键并行编译与 PTXAS sm_120a 零溢出审计脚本
├── scripts/
│   └── hw-tune.sh                # PCIe Gen3 x8 / MaxReadReq / C-State 安全调优脚本
├── assets/                       # 高清实测性能图表与系统架构图
│   ├── hero_banner.png
│   ├── perf_decode_concurrency.png
│   ├── perf_prefill_vram.png
│   └── architecture.png
├── include/                      # 原生 C++17 / CUDA 核心头文件
│   ├── mayun_safetensors.h       # 零拷贝 mmap Safetensors 读取器
│   ├── mayun_tokenizer.h         # 原生 C++20 BPE 分词器头文件
│   ├── qwen4_dflash2.h           # All-Slot Batched DFlash2 扩散草稿器
│   ├── qwen4_engine.h            # TP=2 + SP2-TBO 推理引擎与前缀缓存接口
│   ├── qwen4_kernels.cuh         # Blackwell CUDA 核函数启动声明
│   ├── qwen4_pdl.cuh             # sm_120a 硬件 PDL 与 L2 缓存策略原语
│   ├── qwen4_protocol.h          # OpenAI 协议、思考预算状态机与工具调用解析
│   ├── qwen4_types.h             # NVFP4/FP8/Q2 数据结构、Dual-SAM 与 Leviathan 采样
│   └── qwen4_vision.h            # 27 层原生 BF16 Qwen4-VL 视觉编码器头文件
└── src/                          # 原生 C++17 / CUDA 核心实现
    ├── qwen4_blackwell_ops.cu    # sm_120a W4A4 MoE-TETRIS-L2 / 融合 HC / FP8 算子
    ├── qwen4_dflash2.cu          # CUDA-Graphed DFlash2 并行扩散草稿核函数
    ├── qwen4_engine.cpp          # 双卡引擎编排、TBO 流水线与 1M 上下文管理
    ├── qwen4_kernels.cu          # GDN / QSA / Split-KV / Certified Q2-LM / UVA 核函数
    ├── qwen4_main.cpp            # CLI 入口
    ├── qwen4_server.cpp          # 高并发 HTTP/SSE 服务、动态合批与压力监控
    ├── qwen4_vision.cu           # 27 层 BF16 视觉编码与 3D MRoPE 拼接
    ├── safetensors.cpp           # Safetensors 解析实现
    └── tokenizer.cpp             # 原生 BPE 分词实现
```

---

## 📄 License

本项目基于 [MIT License](LICENSE) 开源。模型权重归各自上游社区作者与协议所有，请遵守对应模型许可协议。
