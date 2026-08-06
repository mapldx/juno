#!/usr/bin/env bash
set -euo pipefail

git clone https://github.com/ggml-org/llama.cpp vendor/llama.cpp
git -C vendor/llama.cpp checkout 6ea215d171fd31df943bf1ac8227129f2b963160

cmake -S vendor/llama.cpp -B build-metal -DCMAKE_BUILD_TYPE=Release
cmake --build build-metal -j 10 --target llama-cli llama-bench llama-tokenize

cmake -S vendor/llama.cpp -B build-kleidiai -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=OFF -DGGML_ACCELERATE=OFF -DGGML_BLAS=OFF \
  -DGGML_CPU_KLEIDIAI=ON
cmake --build build-kleidiai -j 10 --target llama-cli llama-bench llama-tokenize

cmake -S vendor/llama.cpp -B build-neon -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=OFF -DGGML_ACCELERATE=OFF -DGGML_BLAS=OFF
cmake --build build-neon -j 10 --target llama-cli llama-bench llama-tokenize

nm build-kleidiai/bin/libggml-cpu.0.18.1.dylib | grep -c kai_
nm build-kleidiai/bin/libggml-cpu.0.18.1.dylib | grep 'kai_.*sme' | head
