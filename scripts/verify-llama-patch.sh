#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! -f "$1" ]]; then
  echo "usage: $0 /path/to/supported-model.gguf" >&2
  exit 2
fi

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
model_path="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
work_dir=$(mktemp -d /tmp/juno-patch.XXXXXX)
project_dir="$work_dir/juno"
build_dir="$work_dir/build"
install_dir="$work_dir/install"
trace_path="$work_dir/runtime.txt"

trap 'rm -rf "$work_dir"' EXIT

mkdir -p "$project_dir/vendor"
cp "$repo_root/CMakeLists.txt" "$project_dir/"
cp -R \
  "$repo_root/include" \
  "$repo_root/patches" \
  "$repo_root/src" \
  "$repo_root/tests" \
  "$repo_root/tools" \
  "$project_dir/"

git init "$project_dir/vendor/llama.cpp"
git -C "$project_dir/vendor/llama.cpp" remote add origin https://github.com/ggml-org/llama.cpp
git -C "$project_dir/vendor/llama.cpp" fetch --depth 1 origin 6ea215d171fd31df943bf1ac8227129f2b963160
git -C "$project_dir/vendor/llama.cpp" checkout --detach FETCH_HEAD
git -C "$project_dir/vendor/llama.cpp" apply "$project_dir/patches/llama-juno.patch"

cmake -S "$project_dir" -B "$build_dir" \
  -DCMAKE_BUILD_TYPE=Release \
  -DJUNO_BUILD_RUNTIME=ON \
  -DBUILD_SHARED_LIBS=OFF \
  -DGGML_METAL=OFF \
  -DGGML_ACCELERATE=OFF \
  -DGGML_BLAS=OFF \
  -DGGML_CPU_KLEIDIAI=ON
cmake --build "$build_dir" -j 10 --target juno llama-server llama-bench test-source-pages
ctest --test-dir "$build_dir" --output-on-failure -R '^(source-pages|cli-help)$'
cmake --install "$build_dir" --prefix "$install_dir"
"$install_dir/bin/juno" --help >/dev/null
test -x "$install_dir/bin/llama-server"

GGML_JUNO_Q2_K=1 \
GGML_JUNO_IQ2_S=1 \
GGML_JUNO_IQ3_XXS=1 \
GGML_JUNO_IQ3_S=1 \
GGML_JUNO_IQ4_XS=1 \
GGML_JUNO_IQ2_XS=1 \
GGML_JUNO_RECEIPT=1 \
GGML_JUNO_RELEASE_SOURCE_PAGES=1 \
  "$build_dir/bin/llama-bench" \
    -m "$model_path" \
    -p 32 \
    -n 4 \
    -t 1 \
    -r 1 2>&1 | tee "$trace_path"

if ! awk '/load_all_data: released/ && $3 + 0 > 0 { found = 1 } END { exit !found }' "$trace_path"; then
  echo "verification failed: no model source pages were released" >&2
  exit 1
fi

if ! grep -Eq 'compute: executed Juno .* SME2 kernel' "$trace_path"; then
  echo "verification failed: no Juno SME2 kernel executed" >&2
  exit 1
fi

echo "verified tracked llama patch"
