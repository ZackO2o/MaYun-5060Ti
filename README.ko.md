<div align="center">

<img src="assets/hero_banner.png" alt="MaYun-5060Ti V1.0.0 Hero Banner" width="100%"/>

<br/>

[English](README.md) &nbsp;|&nbsp; [简体中文](README.zh-CN.md) &nbsp;|&nbsp; [日本語](README.ja.md) &nbsp;|&nbsp; **🌐 한국어**

<br/>

[![Release](https://img.shields.io/badge/Release-V1.0.0-10B981?style=for-the-badge&logo=github)](https://github.com/ZackO2o/MaYun-5060Ti/releases)
[![CUDA](https://img.shields.io/badge/CUDA-13.0%20sm__120a-06B6D4?style=for-the-badge&logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Zero-Spill](https://img.shields.io/badge/PTXAS-215%2F215%20Zero--Spill-10B981?style=for-the-badge)](build.sh)
[![Context](https://img.shields.io/badge/Context-1M%20%2B%2027L%20Vision-8B5CF6?style=for-the-badge)](#-엔진-아키텍처-및-핵심-기술)
[![License](https://img.shields.io/badge/License-MIT-64748B?style=for-the-badge)](LICENSE)

<h3>소비자용 RTX 5060 Ti 16GB × 2 + 12년 된 Xeon E5 / DDR3-1600 플랫폼<br/>100% 자체 개발 C++17 / CUDA Blackwell 엔진으로 35B-A3B 멀티모달 1M 컨텍스트 풀스피드 추론</h3>

</div>

---

## ⚡ 왜 MaYun-5060Ti V1.0.0 인가?

**MaYun V1.0.0**은 PyTorch / vLLM / llama.cpp 의존성 없이 **100% 순수 C++17과 Blackwell `sm_120a` CUDA 커널**로 직접 구현한 고성능 추론 엔진입니다. NVLink가 없는 **PCIe Gen3 x8** 환경의 소비자용 **RTX 5060 Ti 16GB 2장**과 **Intel Xeon E5-2673 v3 + 128GB DDR3-1600** 시스템에서 다음과 같은 압도적인 성능을 달성했습니다:

- 🚀 **초고속 단일 스트림 Decode**: 코드 편집 **`241.6 tok/s`** (TTFT `34.5 ms`), 코드 생성 **`211.0 tok/s`**, 산문 추론 **`169.7 tok/s`**, 64K 장문 **`149.9 tok/s`** (수학적 무손실 Leviathan 검증).
- 🔥 **진정한 다중 사용자 동시 처리**: 8동시 합산 **`558.9 tok/s`** (스트림당 `71.2 tok/s`), 4동시 합산 **`412.5 tok/s`** (스트림당 `104.2 tok/s`), `C=10` 스트레스 테스트 **10/10 완전 격리 · 누출 0**.
- ⚡ **초고속 64K Prefill & 캐시**: 54,624 토큰 콜드 Prefill **`7,385.9 tok/s`** (TTFT `7.40 s`), Prefix-Cache 히트 시 **`70.3 ms`** (**`105×` 첫 토큰 가속**).
- 🧠 **타협 없는 풀 스펙**: 네이티브 **1M (`1,048,576`) 컨텍스트**, **27층 BF16 Vision + 3D MRoPE** (유휴 VRAM `0 B`), OpenAI Tool Calling SSE, 13종 추론 예산 및 과사고 방지 가드.
- 🛡️ **산업급 하드웨어 안정성**: 전체 **`215 / 215`** 개 `sm_120a` 커널 **레지스터 스필 `0` (`SPILLS = 0`)**. 25초 유휴 전력 **`16.2–17.4 W`**, 온도 **`46–47 °C`**, **`0 XID`**.

---

## 📊 핵심 실측 벤치마크

<div align="center">
<img src="assets/perf_decode_concurrency.png" alt="MaYun V1.0.0 Decode & Concurrency" width="100%"/>
<br/><br/>
<img src="assets/perf_prefill_vram.png" alt="MaYun V1.0.0 64K Prefill & VRAM" width="100%"/>
</div>

| 테스트 시나리오 | 동시성 | 입력 / 출력 | TTFT | 처리량 | 비고 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **코드 편집 (`CopyWin16`)** | `C=1` | 단문 / `512` | **`34.5 ms`** | **`241.6 tok/s`** | E2E `238.2 tok/s` |
| **코드 생성 (Code)** | `C=1` | 단문 / `512` | **`57.6 ms`** | **`211.0 tok/s`** | E2E `206.5 tok/s` |
| **산문 및 추론 (Prose)** | `C=1` | 단문 / `512` | **`59.9 ms`** | **`169.7 tok/s`** | E2E `166.7 tok/s` |
| **2 / 4 / 8 동시 실행** | `C=2 / 4 / 8` | `512 / 1024 / 2048` | — | **`318.1 / 412.5 / 558.9 tok/s`** | 스트림당 `164.8 / 104.2 / 71.2` |
| **10 동시 격리 테스트** | `C=10` | 10 슬롯 동시 | — | **Wall `3.14 s`** | **10/10 통과 · `bleed=0`** |
| **64K 콜드 Prefill** | `C=1` | `54,624` 토큰 | `7.40 s` | **`7,385.9 tok/s`** | Decode **`149.9 tok/s`** |
| **64K Prefix-Cache 히트** | `C=1` | `54,604` cached | **`70.3 ms`** | **`105×` 가속** | Pinned VRAM Prefix-Cache |

---

## 🏆 동일 하드웨어 3종 모델 종합 비교

동일한 **`2× RTX 5060 Ti 16GB` + `Xeon E5` + `128GB DDR3`** 서버에서 자체 MaYun 엔진으로 **Qwen4-35B-A3B**, **Muse-1.5-30B**, **Hy4.1-Flash-220B** 3종 무검열 멀티모달 모델을 직접 비교 실측했습니다 (220B-A12B 모델도 스왑 0으로 **`21.96–23.15 tok/s`** 달성).

<div align="center">
<img src="assets/multi_model_comparison.png" alt="Multi-Model Shootout on 2x RTX 5060 Ti 16GB" width="100%"/>
</div>

| 비교 항목 | **Qwen4-35B-A3B-Heretic** *(기본 주력)* | **Muse-1.5-30B-Uncensored** | **Hy4.1-Flash-Unbound-220B** |
| :--- | :---: | :---: | :---: |
| **파라미터 규모** | `35B` / `3B` MoE (+ `20.5B` PLE) | `30B` / `~3B` MoE | **`220B` / `11.3B` + `0.43B` Vision** (+ `63.5B` Engram) |
| **컨텍스트 / 비전** | **1M** · 27층 BF16 Vision (`0 B` 유휴) | **1M** · 50층 BF16 ViT-G/14 | **1M 아키텍처 (`131K` KV)** · 27층 SigLIP2-So400M |
| **Code / Prose / JSON Decode** | **`211.0`** / **`169.7`** / **`332.3 tok/s`** | `162.9` / `53.4` / `309.0 tok/s` | **`21.96`** / **`13.06`** / **`23.15 tok/s`** (`DFly2.1`) |
| **콜드 Prefill** | **`7,385.9`** (64K) / **`8,129 tok/s`** (32K) | `5,346` (8K) / `5,109 tok/s` (32K) | `32.1 – 37.7 tok/s` (DDR3-1600 대역폭 한계) |
| **15개 하드 평가 총점 (150점)** | **`139.5 / 150`** (**총 `35.3 s`** 압도적 최속) | **`140.0 / 150`** (총 `77.0 s`, 14/15 만점) | **`137.5 / 150`** (총 `~575 s`, 최고 문체 품질) |
| **유휴 듀얼 VRAM** | `28.1 / 32 GiB` (여유 `3.6 GiB`) | `~24.0 / 32 GiB` | `28.4 / 32 GiB` (`0` Swap / `0` Page-Fault) |

---

## 🖥️ 테스트 하드웨어 및 소프트웨어 구성

| 구성 요소 | 상세 사양 | 비고 |
| :--- | :--- | :--- |
| **GPU** | `2 × NVIDIA GeForce RTX 5060 Ti 16GB` | Blackwell `sm_120a` · 총 32 GB GDDR7 · **NVLink 없음** |
| **PCIe 토폴로지** | `PCIe Gen3 x8` (`PHB` 직결) | FP8 와이어 압축 및 TBO 중첩으로 대역폭 한계 돌파 |
| **CPU / 메모리** | `Intel Xeon E5-2673 v3 (12C/24T)` · `128 GB DDR3-1600` | 20.5B PLE (`19.07 GiB`) 및 Prefix LRU 호스트 RAM 상주 |
| **OS / CUDA / GCC** | `Ubuntu 26.04 LTS` (`Linux 7.0.0`) · `Driver 580.196.11` · `CUDA 13.0.88` · `g++ 15.2.0` | `iommu=pt intel_iommu=on` 적용 |

---

## 🧪 배포 레시피 (Recipe)

```bash
# 1. 모델 가중치 다운로드
pip install -U "huggingface_hub[cli]"
huggingface-cli download yanauto/Qwen4-35B-A3B-Heretic-NVFP4 --local-dir /opt/models/qwen4-35b-a3b-heretic-nvfp4
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2       --local-dir /opt/models/qwen4-35b-a3b-dflash2

# 2. PCIe Gen3 x8 & Linux 안전 튜닝 (MaxReadReq=4096B, ACS-Off, C-State 비활성화)
sudo bash scripts/hw-tune.sh

# 3. 병렬 빌드 및 sm_120a 제로 스필 감사
bash build.sh
bash build.sh ptxas

# 4. 서버 실행
./build/mayun-5060ti \
  --model /opt/models/qwen4-35b-a3b-heretic-nvfp4 \
  --model-id MaYun-Qwen4-35B-A3B-Uncensored \
  --host 0.0.0.0 --port 8000 --max-slots 16 --max-ctx 1048576
```

---

## 🏗️ 엔진 아키텍처 및 핵심 기술

<div align="center">
<img src="assets/architecture.png" alt="MaYun V1.0.0 Engine Architecture" width="100%"/>
</div>

- **SP2+TP2-TBO 마이크로배치 통신/연산 100% 중첩** · **MoE-TETRIS-L2 `sm_120a` W4A4 제로 스필 커널 (`215/215`)** · **SmartPrecision 경계층 BF16 보호** · **All-Slot Batched DFlash2 + CopyWin16 무손실 투기적 디코딩** · **Certified 2-Stage Q2+BF16 LM-Head** · **20.5B Host-PLE & 27층 Vision 유휴 `0 B` VRAM** · **13종 과사고 방지 가드** · **5단계 메모리 압력 모니터 & Pinned VRAM Prefix-Cache**.

---

## 📄 License

[MIT License](LICENSE)
