<p align="center">
  <img src="assets/juno-cover.svg" width="100%" alt="Juno">
</p>

<p align="center">
  Efficient low-bit inference with SME2
</p>

Juno is a load-time weight compiler and CPU inference runtime for efficient local AI on Arm edge devices with SME2, starting with M4 Macs. It transforms supported low-bit GGUF weights into SME2-native layouts, then executes them with custom kernels integrated into `llama.cpp`.

[SME2](https://www.arm.com/technologies/sme2) is Arm's Scalable Matrix Extension 2, a set of CPU instructions for accelerating matrix-heavy work such as language-model inference.

<p align="center">
  <img src="assets/juno-benchmark.gif" alt="Native and Juno benchmark race">
</p>

<p align="center"><sub>Llama 3.2 1B Q2_K at one thread. Native and Juno are measured separately, then replayed side by side on a shared timeline.</sub></p>

## Move translation out of the inference loop

Low-bit GGUF formats keep models compact and portable across different hardware. Their portable representation is not the layout SME2 needs for its matrix operations.

A runtime must either interpret that representation while tensors run or prepare a hardware-specific form. Juno does the latter: it losslessly rearranges supported weights once at model load, then reuses the SME2-native representation throughout inference.

```text
standard low-bit GGUF
        ↓
Juno load-time compiler
        ↓
SME2-native weights
        ↓
custom SME2 kernels
```

## Benchmarks

Across all nine fixed-thread measurements, Juno reduced measured CPU and GPU energy per generated token by 20.7% to 64.6%.

At one and two threads, Juno also improved end-to-end generation throughput in all six comparisons, by 3.2% to 84.2%.

<p align="center">
  <img src="assets/juno-results.png" width="100%" alt="Energy reduction across the measured models and thread counts">
</p>

| Model | GGUF | Threads | End-to-end generation throughput | Idle-adjusted CPU + GPU energy per generated token |
| --- | --- | ---: | ---: | ---: |
| [Granite 4.1 3B](https://huggingface.co/ibm-granite/granite-4.1-3b) | [IQ4_XS](https://huggingface.co/bartowski/ibm-granite_granite-4.1-3b-GGUF/blob/main/ibm-granite_granite-4.1-3b-IQ4_XS.gguf) | 1 | 11.70 -> 21.54 t/s (**+84.2%**) | 0.5237 -> 0.1895 J/token (**-63.8%**) |
| [Granite 4.1 3B](https://huggingface.co/ibm-granite/granite-4.1-3b) | [IQ4_XS](https://huggingface.co/bartowski/ibm-granite_granite-4.1-3b-GGUF/blob/main/ibm-granite_granite-4.1-3b-IQ4_XS.gguf) | 2 | 21.37 -> 34.48 t/s (**+61.3%**) | 0.5368 -> 0.2135 J/token (**-60.2%**) |
| [Granite 4.1 3B](https://huggingface.co/ibm-granite/granite-4.1-3b) | [IQ4_XS](https://huggingface.co/bartowski/ibm-granite_granite-4.1-3b-GGUF/blob/main/ibm-granite_granite-4.1-3b-IQ4_XS.gguf) | 4 | 39.59 -> 34.16 t/s (**-13.7%**) | 0.5555 -> 0.3114 J/token (**-43.9%**) |
| [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) | [UD-IQ3_XXS](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/blob/main/gemma-4-E4B-it-UD-IQ3_XXS.gguf) | 1 | 3.34 -> 5.41 t/s (**+61.9%**) | 1.8692 -> 0.6609 J/token (**-64.6%**) |
| [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) | [UD-IQ3_XXS](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/blob/main/gemma-4-E4B-it-UD-IQ3_XXS.gguf) | 2 | 6.36 -> 9.68 t/s (**+52.1%**) | 1.8494 -> 0.6866 J/token (**-62.9%**) |
| [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) | [UD-IQ3_XXS](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/blob/main/gemma-4-E4B-it-UD-IQ3_XXS.gguf) | 4 | 11.95 -> 8.23 t/s (**-31.2%**) | 1.8949 -> 1.1798 J/token (**-37.7%**) |
| [Qwen3.5 0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | [UD-Q2_K_XL](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/blob/main/Qwen3.5-0.8B-UD-Q2_K_XL.gguf) | 1 | 34.86 -> 44.48 t/s (**+27.6%**) | 0.1907 -> 0.1114 J/token (**-41.6%**) |
| [Qwen3.5 0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | [UD-Q2_K_XL](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/blob/main/Qwen3.5-0.8B-UD-Q2_K_XL.gguf) | 2 | 62.48 -> 64.45 t/s (**+3.2%**) | 0.1938 -> 0.1302 J/token (**-32.8%**) |
| [Qwen3.5 0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | [UD-Q2_K_XL](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/blob/main/Qwen3.5-0.8B-UD-Q2_K_XL.gguf) | 4 | 110.27 -> 74.00 t/s (**-32.9%**) | 0.2050 -> 0.1626 J/token (**-20.7%**) |

Higher throughput and lower energy per token are better. Each result is shown as Native to Juno at the listed thread count.

Measured on an M4 Pro:

- Same CPU-only `llama-server` binary with Juno disabled and enabled
- One, two, and four threads per arm
- One discarded warm-up followed by deterministic 512-token requests until each measured window exceeded 30 seconds
- Native, Juno, Juno, Native ordering to control for drift
- CPU and GPU energy sampled with Apple `powermetrics` during each request window, with 60-second idle baselines before and after each model
- Exact output match between Native and Juno at each thread count
- Duplicate-run relative ranges no greater than 3.16% across throughput and idle-adjusted energy

These are mixed-format models. Juno accelerates eligible tensors and leaves the remaining tensors on the existing `llama.cpp` CPU path.

Juno optimizes Arm CPU inference. These results compare `llama.cpp`'s existing CPU path with Juno's SME2 CPU path.

Throughput is generated tokens divided by request-window wall time, including prompt processing and HTTP overhead. Model loading, Juno repacking, warm-up, and cooldown are outside the measured request windows.

The command-line tools default to two threads. At two threads, Juno reached 58%, 87%, and 81% of Native's four-thread throughput on Qwen, Granite, and Gemma while using 36.5%, 61.6%, and 63.8% less energy per generated token respectively.

Granite and Gemma reached their highest Juno throughput at two threads. Qwen continued scaling to four. Native was faster at four threads on all three models. Juno is tuned for the low-thread, energy-constrained regime where its efficiency advantage is largest. Extending that advantage to higher core counts is the next area of work.

The [measurement evidence](evidence/benchmark) contains the complete uninterrupted three-model sweep, compressed `powermetrics` output, server traces, response bodies, and hashes. Verify it without SME2 hardware using `python3 scripts/verify-evidence.py`. Regenerate the table with `python3 scripts/render-energy-table.py`.

## Support

### Formats

Juno currently accelerates `Q2_K`, `IQ2_S`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`, and `IQ4_XS` tensors.

Eligibility is determined tensor by tensor from its format and dimensions.

### Hardware

Juno requires Arm64 with SME2 and a 512-bit streaming vector length. SME2 detection covers macOS and Linux. On SME2 hardware with a different vector length, Juno leaves every tensor on the existing `llama.cpp` CPU path rather than producing unverified results.

Verified and measured on an M4 Pro.

## How it works

```mermaid
flowchart LR
    App[Swift app] --> Runtime[Juno runtime]
    API[OpenAI-compatible API] --> Runtime
    Runtime --> Compiler[Load-time weight compiler]
    Compiler --> Packed[(SME2-native weights)]
    Runtime --> Llama[llama.cpp inference]
    Packed --> Llama
    Llama --> SME2[Juno SME2 kernels]
    Llama --> CPU[Existing CPU kernels]
```

Juno compiles eligible weights when the model loads and reuses the packed representation during inference. llama.cpp routes supported operations to Juno's SME2 kernels and other operations to its existing CPU kernels. The app, benchmark, and local server use the same runtime.

<p align="center">
  <img src="assets/juno-weight-layout.png" width="100%" alt="IQ4_XS weights before and after Juno arranges them into an SME2-native layout">
</p>

After compilation, Juno releases GGUF source pages that are no longer referenced by fallback tensors. The compiled weights remain available for the lifetime of the loaded model.

## Build from source

Requirements:

- An Arm64 system with SME2 and a 512-bit streaming vector length
- A C and C++ compiler with SME2 support
- CMake 3.20 or later
- Git

The runtime includes SME2 detection for macOS and Linux. The current measurements were collected on macOS. The Swift app requires macOS and Xcode, and its energy measurements use the macOS `powermetrics` utility.

Clone the pinned llama.cpp source and apply the Juno integration patch:

```bash
git clone https://github.com/ggml-org/llama.cpp vendor/llama.cpp

git -C vendor/llama.cpp checkout 6ea215d171fd31df943bf1ac8227129f2b963160

git -C vendor/llama.cpp apply ../../patches/llama-juno.patch
```

Build Juno and its OpenAI-compatible server:

```bash
cmake -S . -B build-juno-runtime \
  -DCMAKE_BUILD_TYPE=Release \
  -DJUNO_BUILD_RUNTIME=ON \
  -DBUILD_SHARED_LIBS=OFF \
  -DGGML_METAL=OFF \
  -DGGML_ACCELERATE=OFF \
  -DGGML_BLAS=OFF \
  -DGGML_CPU_KLEIDIAI=ON

cmake --build build-juno-runtime -j \
  --target juno llama-server
```

Install Juno into `/usr/local`:

```bash
sudo cmake --install build-juno-runtime --prefix /usr/local
```

## Usage

### Command line

Inspect the tensors Juno can accelerate:

```bash
juno inspect /path/to/model.gguf
```

Run one prompt:

```bash
juno run /path/to/model.gguf \
  --prompt "Draft a three-item checklist for preparing a product demo."
```

Compare Native and Juno using isolated repeated runs:

```bash
juno benchmark /path/to/model.gguf
```

Start the local OpenAI-compatible API:

```bash
juno serve /path/to/model.gguf
```

Send a chat-completions request from another terminal:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local",
    "messages": [
      {"role": "user", "content": "Explain why local inference is useful."}
    ]
  }'
```

`juno inspect` reports expected tensor eligibility. The execution commands report recorded kernel dispatches. Unsupported tensors continue through the existing `llama.cpp` CPU path.

### macOS app

Build Juno and `llama-server` using the commands above, then open the Xcode project:

```bash
open app/Juno.xcodeproj
```

Select the Juno scheme and run it on My Mac. The app provides model inspection, one-turn inference, isolated Native-versus-Juno benchmarking, hardware details, and local server controls through the same runtime as the command-line tools.

## Verify

Build and run the calculation, model-inspection, runtime-dispatch, source-page, and command-line tests:

```bash
cmake --build build-juno-runtime -j

ctest --test-dir build-juno-runtime --output-on-failure
```

Run the tracked llama.cpp patch through a clean temporary checkout and a real supported model:

```bash
./scripts/verify-llama-patch.sh /path/to/supported-model.gguf
```

The verifier fetches the pinned llama.cpp commit, applies the patch, builds Juno, runs the focused tests, and executes the supplied model. The final run must name an executed Juno SME2 kernel.

`juno benchmark` adds an end-to-end check. Native and Juno run in isolation with the same model, prompt, token count, and thread count. The command succeeds only when repeated measurements agree, deterministic outputs match exactly, and the Juno arm records SME2 dispatches.

## License

Juno is licensed under the [Apache License 2.0](LICENSE). It integrates with the separately fetched [MIT-licensed `llama.cpp` project](https://github.com/ggml-org/llama.cpp) through a tracked patch.
