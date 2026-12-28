#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PATH="/usr/local/cuda/bin:/usr/bin:/bin:${PATH:-}"
mkdir -p build

CUDA_ARCH="${CUDA_ARCH:-sm_120a}"
CUDA_COMPUTE="${CUDA_COMPUTE:-compute_120a}"
NVCC_FLAGS="-O3 -std=c++17 -gencode arch=${CUDA_COMPUTE},code=${CUDA_ARCH} --use_fast_math -Iinclude"
CXX_FLAGS="-O3 -std=c++17 -fopenmp -Iinclude -I/usr/local/cuda/include"

if [ "${1:-}" = "clean" ]; then
    rm -rf build
    echo "[CLEAN] Removed build/"
    exit 0
fi

if [ "${1:-}" = "ptxas" ]; then
    echo "[PTXAS AUDIT] Auditing register spills across all 4 CUDA translation units (${CUDA_ARCH})..."
    for src in src/qwen4_kernels.cu src/qwen4_blackwell_ops.cu src/qwen4_dflash2.cu src/qwen4_vision.cu; do
        obj="build/$(basename "${src%.cu}.o")"
        echo "=== $src ==="
        nvcc $NVCC_FLAGS --ptxas-options=-v -c "$src" -o "$obj" 2>&1 \
            | grep -E "Compiling entry function|spill|Used [0-9]+ registers|error:" || true
    done
    exit 0
fi

pids=()
for src in src/qwen4_kernels.cu src/qwen4_blackwell_ops.cu src/qwen4_dflash2.cu src/qwen4_vision.cu; do
    obj="build/$(basename "${src%.cu}.o")"
    if [ ! -f "$obj" ] || [ "$src" -nt "$obj" ] || [ include/qwen4_types.h -nt "$obj" ] || [ include/qwen4_kernels.cuh -nt "$obj" ] || [ include/qwen4_dflash2.h -nt "$obj" ] || [ include/qwen4_vision.h -nt "$obj" ] || [ include/mayun_safetensors.h -nt "$obj" ]; then
        echo "[NVCC] $src"
        nvcc $NVCC_FLAGS -c "$src" -o "$obj" &
        pids+=($!)
    fi
done

for src in src/qwen4_main.cpp src/qwen4_engine.cpp src/qwen4_server.cpp src/tokenizer.cpp src/safetensors.cpp; do
    obj="build/$(basename "${src%.cpp}.o")"
    if [ ! -f "$obj" ] || [ "$src" -nt "$obj" ] || [ include/qwen4_types.h -nt "$obj" ] || [ include/qwen4_kernels.cuh -nt "$obj" ] || [ include/qwen4_engine.h -nt "$obj" ] || [ include/qwen4_dflash2.h -nt "$obj" ] || [ include/qwen4_vision.h -nt "$obj" ] || [ include/qwen4_protocol.h -nt "$obj" ] || [ include/mayun_tokenizer.h -nt "$obj" ]; then
        echo "[G++]  $src"
        g++ $CXX_FLAGS -c "$src" -o "$obj" &
        pids+=($!)
    fi
done

for p in "${pids[@]}"; do
    wait "$p"
done

echo "[LINK] build/mayun-5060ti"
nvcc -O3 -gencode "arch=${CUDA_COMPUTE},code=${CUDA_ARCH}" \
    build/qwen4_main.o build/qwen4_engine.o build/qwen4_server.o \
    build/qwen4_kernels.o build/qwen4_blackwell_ops.o build/qwen4_dflash2.o build/qwen4_vision.o \
    build/tokenizer.o build/safetensors.o \
    -o build/mayun-5060ti.new -lcublas -lcublasLt -lgomp -lpthread
mv build/mayun-5060ti.new build/mayun-5060ti
echo "[DONE] Built build/mayun-5060ti (MaYun V1.0.0)"
