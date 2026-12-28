<div align="center">

<img src="assets/zh/hero_banner.png" alt="MaYun-5060Ti V1.0.0 封面横幅" width="100%"/>

<br/>

[English](README.md) &nbsp;|&nbsp; **🌐 简体中文** &nbsp;|&nbsp; [日本語](README.ja.md) &nbsp;|&nbsp; [한국어](README.ko.md)

<br/>

[![Release](https://img.shields.io/badge/Release-V1.0.0-10B981?style=for-the-badge&logo=github)](https://github.com/ZackO2o/MaYun-5060Ti/releases)
[![CUDA](https://img.shields.io/badge/CUDA-13.0%20sm__120a-06B6D4?style=for-the-badge&logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Zero-Spill](https://img.shields.io/badge/PTXAS-215%2F215%20Zero--Spill-10B981?style=for-the-badge)](build.sh)
[![Context](https://img.shields.io/badge/Context-1M%20%2B%2027L%20Vision-8B5CF6?style=for-the-badge)](#-引擎架构与核心技术)
[![Original](https://img.shields.io/badge/Code-100%25%20Original%20C%2B%2B17%2FCUDA-F59E0B?style=for-the-badge)](#-项目目录结构)
[![License](https://img.shields.io/badge/License-MIT-64748B?style=for-the-badge)](LICENSE)

<h3>双卡消费级 RTX 5060 Ti 16GB × 十二年前 Xeon E5 + DDR3 老平台<br/>100% 自研原生 C++17 / CUDA Blackwell 引擎，满血驱动 35B-A3B 多模态 1M 上下文推理</h3>

[**主力实测**](#-核心性能实测) · [**三模型横评**](#-同机三模型硬核横评) · [**硬件配置**](#-测试硬件与软件配置) · [**完整配方 (Recipe)**](#-完整部署配方-recipe) · [**系统架构**](#-引擎架构与核心技术) · [**API 使用**](#-openai-兼容-api-快速上手)

</div>

---

## ⚡ 为什么是 MaYun-5060Ti V1.0.0？

市面上跑 `35B-A3B` 混合架构（`30× GDN 线性注意力 + 10× QSA 稀疏注意力 + 256 专家 NVFP4 MoE + 20.5B N-Gram PLE + 27 层原生 BF16 视觉`）往往需要昂贵的数据中心显卡或大内存统一架构。

**MaYun V1.0.0** 从第一性原理出发，**零 PyTorch / 零 vLLM / 零 llama.cpp 依赖**，用纯原创 C++17 + Blackwell `sm_120a` CUDA 内核，把两张普通消费级 **RTX 5060 Ti 16GB**（无 NVLink，插在 **12 年前的 Intel Xeon E5-2673 v3 + DDR3-1600 + PCIe Gen3 x8** 主板上）压榨到极致：

- 🚀 **单流极速 Decode**：代码改写 **`241.6 tok/s`**（TTFT `34.5 ms`）、代码生成 **`211.0 tok/s`**、散文推理 **`169.7 tok/s`**、64K 长文本 **`149.9 tok/s`**，数学无损拒绝采样，绝不降智。
- 🔥 **真多用户高并发**：8 路并发聚合 **`558.9 tok/s`**（单流 `71.2 tok/s`），4 路并发聚合 **`412.5 tok/s`**（单流破百 `104.2 tok/s`），`C=10` 压测 **10/10 零串流**。
- ⚡ **长上下文暴力 Prefill**：`54,624` tokens 冷启动 Prefill **`7,385.9 tok/s`**（`7.40 s` 首字）；Prefix-Cache 命中后 TTFT 骤降至 **`70.3 ms`**（**`105×` 首字提速**）。
- 🧠 **完整满血功能，零妥协**：原生对齐 **1M (1,048,576) 上下文**、**27 层 BF16 Qwen4-VL 视觉 + 3D MRoPE**（空载 `0 B` 显存）、**OpenAI 原生工具调用 SSE**、**13 种思考预算与防过度思考保护**。
- 🛡️ **工业级硬件安全**：全部 **`215 / 215`** 个 `sm_120a` CUDA 核函数实现 **0 字节寄存器溢出 (`SPILLS = 0`)**；25 秒空载功耗仅 **`16.2–17.4 W`**、温度 **`46–47 °C`**、**`0 XID`**，双卡保留 **`3.6 GiB`** 显存余量。

---

## 📊 核心性能实测

<div align="center">
<img src="assets/zh/perf_decode_concurrency.png" alt="MaYun V1.0.0 Decode 与多并发扩展实测" width="100%"/>
<br/><br/>
<img src="assets/zh/perf_prefill_vram.png" alt="MaYun V1.0.0 64K Prefill 与显存功耗实测" width="100%"/>
</div>

### 主力模型稳态性能汇总（`Qwen4-35B-A3B-Heretic-NVFP4 + DFlash2`）

| 测试场景 | 并发度 | 输入 / 输出 Tokens | 首字延迟 (TTFT) | Decode / Prefill 速度 | 备注 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **代码改写 (`CopyWin16`)** | `C=1` | 短 Prompt / `512` | **`34.5 ms`** | **`241.6 tok/s`** | E2E `238.2 tok/s` |
| **代码生成 (Code)** | `C=1` | 短 Prompt / `512` | **`57.6 ms`** | **`211.0 tok/s`** | E2E `206.5 tok/s` |
| **散文与逻辑推理 (Prose)** | `C=1` | 短 Prompt / `512` | **`59.9 ms`** | **`169.7 tok/s`** | E2E `166.7 tok/s` |
| **2 路并发稳态** | `C=2` | 合计输出 `512` | — | **`318.1 tok/s`** 聚合 | 单流均值 `164.8 tok/s` |
| **4 路并发稳态** | `C=4` | 合计输出 `1,024` | — | **`412.5 tok/s`** 聚合 | 单流均值 `104.2 tok/s` |
| **8 路并发稳态** | `C=8` | 合计输出 `2,048` | — | **`558.9 tok/s`** 聚合 | 单流均值 `71.2 tok/s` |
| **10 路并发隔离压测** | `C=10` | 10 槽位同时推理 | — | **Wall `3.14 s`** | **10/10 精确通过 · 0 串流** |
| **64K 长文本冷启动** | `C=1` | `54,624` / 长生成 | `7.40 s` | **Prefill `7,385.9 tok/s`** | 随后 Decode **`149.9 tok/s`** |
| **64K 长文本缓存命中** | `C=1` | `54,604` cached | **`70.3 ms`** | **`105×` 首字提速** | Pinned VRAM Prefix-Cache |

---

## 🏆 同机三模型硬核横评

除了本仓库默认主力 **Qwen4-35B-A3B** 外，我们也在**完全相同的 `2× RTX 5060 Ti 16GB` + `Xeon E5` + `128GB DDR3` 主机**上，用自研 MaYun 原生引擎家族实测了另外两款无审查多模态模型——甚至把 **220B-A12B (`Hy4.1-Flash`)** 庞然大物在 32GB 显存 + DDR3 上跑到了 **`21.96–23.15 tok/s`**（零 Swap、零磁盘缺页）！

<div align="center">
<img src="assets/zh/multi_model_comparison.png" alt="同机三模型硬核横评" width="100%"/>
</div>

### 三模型全维度实测对比（速度 + 显存 + 15 维硬核质量擂台）

| 对比维度 | **Qwen4-35B-A3B-Heretic** *（默认主力）* | **Muse-1.5-30B-Uncensored** | **Hy4.1-Flash-Unbound-220B** |
| :--- | :---: | :---: | :---: |
| **参数规模（总参 / 激活）** | `35B` / `3B` MoE（+ `20.5B` PLE） | `30B` / `~3B` MoE | **`220B` / `11.3B` 文本 + `0.43B` 视觉**（+ `63.5B` Engram） |
| **量化与部署形态** | `NVFP4` 双卡 `TP=2 + SP2-TBO` + Host PLE | `NVFP4` 双卡 `TP=2` 全显存 | `NKQ-Q4_K_M + IQ4_NL` 双卡 `PP=2` + `4,151` 热专家缓存 + `116.8 GiB` mlock AVX2 + GPU-1 `DFly2.1` |
| **上下文规格** | **1M (`1,048,576`)** | **1M (`1,048,576`)** | **1M 架构**（当前 `131K` 活跃 KV，SWA+DSA 实测通过） |
| **原生多模态视觉（空载 `0 B`）** | **27L BF16 Qwen4-VL + 3D MRoPE**（命中 `0.10 s`） | **50L BF16 ViT-G/14** | **27L BF16 SigLIP2-So400M + 3D MRoPE**（`200 ms`） |
| **代码 Decode** | **`211.0 tok/s`**（改写 **`241.6 tok/s`**） | `162.9 tok/s` | **`21.96 tok/s`**（`DFly2.1` GPU-1 零拷贝投机） |
| **散文 Decode** | **`169.7 tok/s`** | `53.4 tok/s` | **`13.06 tok/s`**（`0.00 MB` 磁盘缺页 / `0` Swap） |
| **结构化 / JSON Decode** | **`332.3 tok/s`** | `309.0 tok/s` | **`23.15 tok/s`**（步均接受 `5.47`） |
| **冷启动 Prefill** | **`7,385.9`** (64K) / **`8,129 tok/s`** (32K) | `5,346` (8K) / `5,109 tok/s` (32K) | `32.1 – 37.7 tok/s`（受 DDR3-1600 带宽物理约束） |
| **双卡待机显存** | `28.1 GiB / 32 GiB`（余 `3.6 GiB`） | `~24.0 GiB / 32 GiB`（余 `~8 GiB`） | `28.4 GiB / 32 GiB`（余 `~3.6 GiB`） |
| **15 维硬核质量总分（150 分）** | **`139.5 / 150`**（**总耗时 `35.3 s`**，快 `2.2×–16×`） | **`140.0 / 150`**（总耗时 `77.0 s`，`14/15` 满分） | **`137.5 / 150`**（总耗时 `~575 s`，中文文学天花板） |
| **最佳适用定位** | **综合最能干、生产主力首选**（唯一满分通关隐蔽 Bug 审计，代码/视觉/并发断层第一） | **严苛格式遵循与简洁指令执行首选**（支持最高 `C=64` 槽位） | **重度中文文学创作与 220B 知识上限首选**（思考链最凝练） |

---

## 🖥️ 测试硬件与软件配置

| 组件 | 实际配置详情 | 关键说明 |
| :--- | :--- | :--- |
| **GPU** | `2 × NVIDIA GeForce RTX 5060 Ti 16GB` | Blackwell `sm_120a` · 总计 32 GB GDDR7 · **无 NVLink** |
| **PCIe 拓扑** | `PCIe Gen3 x8` (`PHB` 同 Host Bridge 直通) | 单向有效带宽 ~6.5 GB/s，靠 FP8 线缆压缩与 TBO 重叠打满 |
| **CPU** | `1 × Intel Xeon E5-2673 v3 @ 2.40 GHz` | 12 核 24 线程 · 单路 NUMA 0（2014 Haswell-EP 平台） |
| **主机内存** | `128 GB DDR3 @ 1600 MT/s` (`4 × 32 GB`) | 承载 20.5B FP8 PLE (`19.07 GiB`) + Prefix LRU (`≤12 GiB`) + 视觉锁页缓存 |
| **操作系统** | `Ubuntu 26.04 LTS` (`Linux 7.0.0-48-generic`) | 内核参数：`iommu=pt intel_iommu=on` |
| **驱动 / CUDA** | `NVIDIA Driver 580.196.11` · `CUDA 13.0.88` | 原生支持 Blackwell `sm_120a` `mxf4nvf4` 与 PDL 硬件指令 |
| **编译器** | `g++ 15.2.0` + `nvcc 13.0` (`-O3 -std=c++17`) | 零警告编译，`215 / 215` 核函数 `0 spill` |

### 双卡显存与 25 秒空载安全快照

| 设备 | 已用显存 | 剩余安全余量 | 温度 | 空载功耗 | XID 硬件错误 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GPU 0** (`RTX 5060 Ti 16GB`) | `13,844 MiB` (`84.9%`) | **`2,003 MiB`** | `47 °C` | **`17.44 W`** | **`0`** |
| **GPU 1** (`RTX 5060 Ti 16GB`) | `14,272 MiB` (`87.5%`) | **`1,577 MiB`** | `46 °C` | **`16.19 W`** | **`0`** |

---

## 🧪 完整部署配方 (Recipe)

### 1. 模型权重配方

| 角色 | 推荐 HuggingFace 仓库 | 磁盘体积 | 显存 / 内存落位 |
| :--- | :--- | :---: | :--- |
| **主力无审查多模态模型** | [`yanauto/Qwen4-35B-A3B-Heretic-NVFP4`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic-NVFP4) | `44 GiB` (11 shards) | MoE + Dense + 288K FP8-KV 在双卡显存；20.5B PLE (`19.07 GiB`) 与词嵌入在 Host RAM |
| **并行扩散投机草稿器** | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | `754 MiB` (1 shard) | GPU 1 常驻约 **`250 MiB`**（在线 FP8 + CUDA Graph） |

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download yanauto/Qwen4-35B-A3B-Heretic-NVFP4 --local-dir /opt/models/qwen4-35b-a3b-heretic-nvfp4
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2       --local-dir /opt/models/qwen4-35b-a3b-dflash2
```

### 2. 系统与 PCIe 安全调优配方

1. 在 `/etc/default/grub` 中加入 `iommu=pt intel_iommu=on`，执行 `sudo update-grub` 并重启。
2. 运行 [`scripts/hw-tune.sh`](scripts/hw-tune.sh)：
   ```bash
   sudo bash scripts/hw-tune.sh
   ```
   - 开启持久模式 `nvidia-smi -pm 1`，提升 PCIe `MaxReadReq` 至 **`4096 B`**
   - 仅在 `iommu=pt` 生效时安全关闭 GPU 上游桥 PCIe ACS
   - 关闭 CPU 深度 C-States，消除 UVA Spin-Barrier 唤醒抖动
   - 配置 `vm.swappiness=1`、`vm.vfs_cache_pressure=50`、`kernel.numa_balancing=0` 及 `2100..3090 MHz` 锁频窗口（空载维持 `15–17 W` P3 低功耗）

### 3. 一键编译与 `sm_120a` 零溢出审计

```bash
git clone https://github.com/ZackO2o/MaYun-5060Ti.git
cd MaYun-5060Ti

bash build.sh          # 并行编译 -> build/mayun-5060ti
bash build.sh ptxas    # 可选：审计全部 215/215 核函数 0 spill
```

### 4. 启动命令与环境变量

```bash
./build/mayun-5060ti \
  --model /opt/models/qwen4-35b-a3b-heretic-nvfp4 \
  --model-id MaYun-Qwen4-35B-A3B-Uncensored \
  --host 0.0.0.0 \
  --port 8000 \
  --max-slots 16 \
  --max-ctx 1048576
```

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `MAYUN_DFLASH_DIR` | `/opt/models/qwen4-35b-a3b-dflash2` | DFlash2 投机草稿器权重路径 |
| `MAYUN_API_KEY` | 空（免鉴权） | 设置后启用 `Authorization: Bearer <KEY>` 鉴权 |
| `MAYUN_DFLASH_STATS` | `0` | 设为 `1` 打印每轮投机接受率与耗时明细 |
| `MAYUN_ADAPTIVE_K` | `1` | 开启 Survival-K 动态步长 (`M=3/5/8`) + `CopyWin16` |
| `MAYUN_DISABLE_DFLASH` | `0` | 设为 `1` 关闭 DFlash2 回退纯自回归对比 |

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
<img src="assets/zh/architecture.png" alt="MaYun V1.0.0 引擎架构总览" width="100%"/>
</div>

1. **SP2 + TP2-TBO 零排水双微批流水线**：FP8 线缆压缩减半 PCIe 流量，全双工 DMA 与计算 100% 重叠，`PCIe Gen3 x8` 跑出 **`7,385.9 tok/s`**。
2. **MoE-TETRIS-L2 原生 `sm_120a` W4A4 分组矩阵乘**：4 级动态 Tile + `TM=64` 2-Stage `cp.async` L2 驻留 + 原地 NVFP4 写回，**`215/215` 核函数零溢出**。
3. **SmartPrecision 无损精度保护**：`L0 / L1 / L38 / L39` 关键首尾层采用 W4A16 BF16 激活保护，兼顾满血速度与零降智。
4. **All-Slot Batched DFlash2 + CopyWin16 投机解码**：单流与多并发（`S=1..8`）全面接入 CUDA-Graphed DFlash2 + `<5 µs` CPU 滚动匹配 + Ping-Pong SSM 零拷贝回滚 + 数学无损 Leviathan 拒绝采样。
5. **Certified 2-Stage Q2+BF16 词表投影**：248K 词表 2-Bit 粗筛 + Cauchy-Schwarz 数学误差证书 + BF16 精确重打分。
6. **20.5B Host-PLE & 27L BF16 视觉零空载显存**：PLE 表常驻主机内存 16 线程异步预取；27 层 BF16 视觉按需流式加载，空载 **`0 B`** 显存。
7. **防过度思考与思考预算硬保护**：兼容 13 种主流参数形态，具备安全闭合、防二次重启思考、紧预算保底与 3-gram 软循环熔断。
8. **5 级内存压力监控与 Pinned VRAM Prefix-Cache**：双向多模态图像戳校验防误命中，内存紧张时按 LRU 温和回收。

---

## ✅ 生产质量与边界验收总览（`8 / 8 PASS`）

| 验收项 | 结果 | 实测细节 |
| :--- | :---: | :--- |
| **强制工具调用 SSE (`tool_calls`)** | ✅ PASS | 严格输出结构化 `tool_calls` + `completion_tokens_details`（`0.47 s`） |
| **关闭思考极速直答 (`reasoning_effort=off`)** | ✅ PASS | 无多余思维链，精确返回（`0.04 s`） |
| **极紧预算强制收尾 (`max_tokens=48`)** | ✅ PASS | 触发安全 `</think>` 闭合后保留正文预算，零截断乱码 |
| **多模态视觉 + 3D MRoPE + 强制收尾** | ✅ PASS | 精确识别图像并走完 Batch-Bridge（`2.59 s`） |
| **复杂长 SVG 压测（Pelican & Cat-Bike `high @8192`）** | ✅ PASS | `24.2–25.5 s` 内 `finish_reason=stop`，`6,021–9,817 ch` 合法 XML，无重启 |
| **混合并发隔离（`C=4` 混合 + `C=10` 满载）** | ✅ PASS | `100%` 精确隔离，`bleed=0`，`loop_breaks=0` |
| **PTXAS `sm_120a` 零溢出 + 25s 空载安全** | ✅ PASS | `215/215` `SPILLS=0`，空载 `16.2–17.4 W` / `46–47 °C` / `0 XID` |

---

## 🔌 OpenAI 兼容 API 快速上手

```bash
# 基础对话 + 思考预算控制（关闭思考传 "reasoning_effort": "off"）
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MaYun-Qwen4-35B-A3B-Uncensored",
    "messages": [{"role": "user", "content": "用 C++20 写一个无锁环形队列"}],
    "reasoning_effort": "medium",
    "max_tokens": 2048,
    "stream": true
  }'

# 健康与压力监控
curl http://127.0.0.1:8000/health
```

---

## 📁 项目目录结构

```text
MaYun-5060Ti/
├── README.md                     # 英文主文档（默认）
├── README.zh-CN.md               # 简体中文文档
├── README.ja.md                  # 日语文档
├── README.ko.md                  # 韩语文档
├── LICENSE                       # MIT 开源协议
├── build.sh                      # 并行编译 + PTXAS sm_120a 零溢出审计脚本
├── scripts/hw-tune.sh            # PCIe Gen3 x8 / MaxReadReq / C-State 安全调优脚本
├── assets/                       # 高清英文实测图表（assets/zh/ 为中文图表）
├── include/                      # 100% 原创 C++17 / CUDA 头文件（9 个）
└── src/                          # 100% 原创 C++17 / CUDA 核心源码（9 个）
```

---

## 📄 License

本项目基于 [MIT License](LICENSE) 开源。
