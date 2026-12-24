#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "=== DGX Spark CUDA Bench: B12 OMEGA-BOLTZMANN ==="
echo "Host: $(uname -m) | $(uname -sr)"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader
    CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. ')
else
    CC=""
fi
nvcc --version | head -n4

compile_and_run() {
    local src="$1"
    local bin="/tmp/${src%.cu}"
    echo "--- Building & running $src ---"
    if nvcc -O3 -std=c++17 -arch=native -Xcompiler -Wall,-Wextra "$src" -o "$bin" 2>/dev/null; then
        echo "Compiled $src with -arch=native"
    elif [ -n "$CC" ] && nvcc -O3 -std=c++17 -arch="sm_${CC}" -Xcompiler -Wall,-Wextra "$src" -o "$bin" 2>/dev/null; then
        echo "Compiled $src with -arch=sm_${CC}"
    else
        echo "Fallback: compiling $src with PTX compute_90 forward-compat"
        nvcc -O3 -std=c++17 -gencode arch=compute_90,code=compute_90 -Xcompiler -Wall,-Wextra "$src" -o "$bin"
    fi
    "$bin"
}

compile_and_run b12_boltzmann_cuda.cu
compile_and_run xib4_dgx_spark_suite.cu
