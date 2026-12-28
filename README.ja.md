<div align="center">

<img src="assets/hero_banner.png" alt="MaYun-5060Ti V1.0.0 Hero Banner" width="100%"/>

<br/>

[English](README.md) &nbsp;|&nbsp; [简体中文](README.zh-CN.md) &nbsp;|&nbsp; **🌐 日本語** &nbsp;|&nbsp; [한국어](README.ko.md)

<br/>

[![Release](https://img.shields.io/badge/Release-V1.0.0-10B981?style=for-the-badge&logo=github)](https://github.com/ZackO2o/MaYun-5060Ti/releases)
[![CUDA](https://img.shields.io/badge/CUDA-13.0%20sm__120a-06B6D4?style=for-the-badge&logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Zero-Spill](https://img.shields.io/badge/PTXAS-215%2F215%20Zero--Spill-10B981?style=for-the-badge)](build.sh)
[![Context](https://img.shields.io/badge/Context-1M%20%2B%2027L%20Vision-8B5CF6?style=for-the-badge)](#-アーキテクチャと8つの独自技術)
[![License](https://img.shields.io/badge/License-MIT-64748B?style=for-the-badge)](LICENSE)

<h3>コンシューマー向け RTX 5060 Ti 16GB × 2 + 12年前の Xeon E5 / DDR3-1600 プラットフォーム<br/>100% 独自開発 C++17 / CUDA Blackwell エンジンで 35B-A3B マルチモーダル 1M コンテキストをフルスピード推論</h3>

</div>

---

## ⚡ MaYun-5060Ti V1.0.0 の特長

**MaYun V1.0.0** は PyTorch / vLLM / llama.cpp に一切依存しない **100% オリジナルの C++17 + Blackwell `sm_120a` CUDA 推論エンジン**です。NVLink 非搭載・**PCIe Gen3 x8** 接続のコンシューマー GPU **RTX 5060 Ti 16GB × 2** と **Intel Xeon E5-2673 v3 + 128GB DDR3-1600** の組み合わせで、以下の実測性能を達成しました：

- 🚀 **超高速シングルスレッド Decode**：コード編集 **`241.6 tok/s`**（TTFT `34.5 ms`）、コード生成 **`211.0 tok/s`**、散文推論 **`169.7 tok/s`**、64K 長文 **`149.9 tok/s`**（数学的無劣化 Leviathan 検証）。
- 🔥 **本格的なマルチユーザー並列推論**：8並列合計 **`558.9 tok/s`**（1ストリーム `71.2 tok/s`）、4並列合計 **`412.5 tok/s`**（1ストリーム `104.2 tok/s`）、`C=10` 負荷試験で **10/10 完全分離・混線ゼロ**。
- ⚡ **爆速 64K Prefill & キャッシュ**：54,624 トークンのコールド Prefill で **`7,385.9 tok/s`**（TTFT `7.40 s`）、Prefix-Cache ヒット時は **`70.3 ms`**（**`105×` 高速化**）。
- 🧠 **フル機能対応**：ネイティブ **1M (`1,048,576`) コンテキスト**、**27層 BF16 Vision + 3D MRoPE**（アイドル時 VRAM `0 B`）、OpenAI Tool Calling SSE、13種類の思考予算＆過思考防止ガード。
- 🛡️ **高いハードウェア安全性**：全 **`215 / 215`** 個の `sm_120a` カーネルで **レジスタスピル `0` (`SPILLS = 0`)**。25秒アイドル時は **`16.2–17.4 W`**・**`46–47 °C`**・**`0 XID`**。

---

## 📊 フラッグシップ実測ベンチマーク

<div align="center">
<img src="assets/perf_decode_concurrency.png" alt="MaYun V1.0.0 Decode & Concurrency" width="100%"/>
<br/><br/>
<img src="assets/perf_prefill_vram.png" alt="MaYun V1.0.0 64K Prefill & VRAM" width="100%"/>
</div>

| テスト項目 | 並列数 | 入力 / 出力 | TTFT | スループット | 備考 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **コード編集 (`CopyWin16`)** | `C=1` | 短文 / `512` | **`34.5 ms`** | **`241.6 tok/s`** | E2E `238.2 tok/s` |
| **コード生成 (Code)** | `C=1` | 短文 / `512` | **`57.6 ms`** | **`211.0 tok/s`** | E2E `206.5 tok/s` |
| **散文・推論 (Prose)** | `C=1` | 短文 / `512` | **`59.9 ms`** | **`169.7 tok/s`** | E2E `166.7 tok/s` |
| **2 / 4 / 8 並列** | `C=2 / 4 / 8` | `512 / 1024 / 2048` | — | **`318.1 / 412.5 / 558.9 tok/s`** | 単流 `164.8 / 104.2 / 71.2` |
| **10 並列分離テスト** | `C=10` | 10 スロット同時 | — | **Wall `3.14 s`** | **10/10 完全一致・混線 `0`** |
| **64K コールド Prefill** | `C=1` | `54,624` トークン | `7.40 s` | **`7,385.9 tok/s`** | Decode **`149.9 tok/s`** |
| **64K Prefix-Cache ヒット** | `C=1` | `54,604` cached | **`70.3 ms`** | **`105×` 高速化** | Pinned VRAM Prefix-Cache |

---

## 🏆 同一ハードウェア 3モデル徹底比較

同一の **`2× RTX 5060 Ti 16GB` + `Xeon E5` + `128GB DDR3`** 環境で、**Qwen4-35B-A3B**・**Muse-1.5-30B**・**Hy4.1-Flash-220B** の3モデルを独自 MaYun エンジン群で実測比較しました（220B-A12B モデルもゼロスワップで **`21.96–23.15 tok/s`** を達成）。

<div align="center">
<img src="assets/multi_model_comparison.png" alt="Multi-Model Shootout on 2x RTX 5060 Ti 16GB" width="100%"/>
</div>

| 比較項目 | **Qwen4-35B-A3B-Heretic** *(標準推奨)* | **Muse-1.5-30B-Uncensored** | **Hy4.1-Flash-Unbound-220B** |
| :--- | :---: | :---: | :---: |
| **パラメータ規模** | `35B` / `3B` MoE (+ `20.5B` PLE) | `30B` / `~3B` MoE | **`220B` / `11.3B` + `0.43B` Vision** (+ `63.5B` Engram) |
| **コンテキスト / Vision** | **1M** · 27層 BF16 Vision (`0 B` 待機) | **1M** · 50層 BF16 ViT-G/14 | **1M 設計 (`131K` KV)** · 27層 SigLIP2-So400M |
| **Code / Prose / JSON Decode** | **`211.0`** / **`169.7`** / **`332.3 tok/s`** | `162.9` / `53.4` / `309.0 tok/s` | **`21.96`** / **`13.06`** / **`23.15 tok/s`** (`DFly2.1`) |
| **コールド Prefill** | **`7,385.9`** (64K) / **`8,129 tok/s`** (32K) | `5,346` (8K) / `5,109 tok/s` (32K) | `32.1 – 37.7 tok/s` (DDR3-1600 帯域律速) |
| **15課題ハード評価 (150点満点)** | **`139.5 / 150`** (**計 `35.3 s`** 最速) | **`140.0 / 150`** (計 `77.0 s`・14/15満点) | **`137.5 / 150`** (計 `~575 s`・最高品質の散文) |
| **アイドル時デュアル VRAM** | `28.1 / 32 GiB` (空き `3.6 GiB`) | `~24.0 / 32 GiB` | `28.4 / 32 GiB` (0 Swap / 0 Page-Fault) |

---

## 🖥️ 検証ハードウェア & ソフトウェア環境

| 項目 | 構成 | 備考 |
| :--- | :--- | :--- |
| **GPU** | `2 × NVIDIA GeForce RTX 5060 Ti 16GB` | Blackwell `sm_120a` · 計 32 GB GDDR7 · **NVLink なし** |
| **PCIe トポロジ** | `PCIe Gen3 x8` (`PHB` 接続) | FP8 ワイヤー圧縮 & TBO で帯域ボトルネックを隠蔽 |
| **CPU / メモリ** | `Intel Xeon E5-2673 v3 (12C/24T)` · `128 GB DDR3-1600` | 20.5B PLE (`19.07 GiB`) と Prefix LRU をホストメモリに常駐 |
| **OS / CUDA / GCC** | `Ubuntu 26.04 LTS` (`Linux 7.0.0`) · `Driver 580.196.11` · `CUDA 13.0.88` · `g++ 15.2.0` | `iommu=pt intel_iommu=on` 有効化 |

---

## 🧪 デプロイレシピ (Recipe)

```bash
# 1. モデル重みのダウンロード
pip install -U "huggingface_hub[cli]"
huggingface-cli download yanauto/Qwen4-35B-A3B-Heretic-NVFP4 --local-dir /opt/models/qwen4-35b-a3b-heretic-nvfp4
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2       --local-dir /opt/models/qwen4-35b-a3b-dflash2

# 2. PCIe Gen3 x8 & Linux 安全チューニング（MaxReadReq=4096B, ACS-Off, C-State無効化）
sudo bash scripts/hw-tune.sh

# 3. ビルド & sm_120a ゼロスピル監査
bash build.sh
bash build.sh ptxas

# 4. サーバー起動
./build/mayun-5060ti \
  --model /opt/models/qwen4-35b-a3b-heretic-nvfp4 \
  --model-id MaYun-Qwen4-35B-A3B-Uncensored \
  --host 0.0.0.0 --port 8000 --max-slots 16 --max-ctx 1048576
```

---

## 🏗️ アーキテクチャと8つの独自技術

<div align="center">
<img src="assets/architecture.png" alt="MaYun V1.0.0 Engine Architecture" width="100%"/>
</div>

- **SP2+TP2-TBO ゼロドレイン重複実行** / **MoE-TETRIS-L2 `sm_120a` W4A4 ゼロスピルカーネル (`215/215`)** / **SmartPrecision 境界層 BF16 保護** / **All-Slot Batched DFlash2 + CopyWin16 無劣化投機デコード** / **Certified 2-Stage Q2+BF16 LM-Head** / **20.5B Host-PLE & 27層 Vision 待機時 `0 B` VRAM** / **13形式対応の過思考防止ガード** / **5段階メモリ圧力監視 & Pinned VRAM Prefix-Cache**。

---

## 📄 License

[MIT License](LICENSE)
