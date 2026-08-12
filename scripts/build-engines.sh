#!/usr/bin/env bash
set -euo pipefail

git clone https://github.com/ggml-org/llama.cpp vendor/llama.cpp
git -C vendor/llama.cpp checkout 6ea215d171fd31df943bf1ac8227129f2b963160

cmake -S vendor/llama.cpp -B build-reference -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=OFF -DGGML_ACCELERATE=OFF -DGGML_BLAS=OFF \
  -DGGML_CPU_KLEIDIAI=OFF
cmake --build build-reference -j 10 --target llama-bench

git -C vendor/llama.cpp apply ../../patches/llama-juno.patch

cmake -S . -B build-juno-llama -DCMAKE_BUILD_TYPE=Release \
  -DJUNO_BUILD_RUNTIME=ON \
  -DBUILD_SHARED_LIBS=OFF \
  -DGGML_METAL=OFF -DGGML_ACCELERATE=OFF -DGGML_BLAS=OFF \
  -DGGML_CPU_KLEIDIAI=ON
cmake --build build-juno-llama -j 10 --target juno-runtime llama-bench llama-server
