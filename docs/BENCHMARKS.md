# Reproducing the benchmarks

The [README](../README.md#benchmarks) tables come from the commands below, run on
2026-12-21. The GTX 1060 results use the [Pascal setup](#pascal-gpus) and the rest use
this one.

| Component | Version |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3060 (12 GB), driver 620.85.02 |
| CPU | AMD Ryzen 5 2600, 16 GB of RAM |
| OS | Arch Linux, kernel 7.3.8 |
| PyTorch | 2.15.0+cu132 |
| Transformers | 5.27.1 |
| Model | Qwen2.5-1.5B-Instruct, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| llama.cpp | build 12714 (`0ce7f213b`), CUDA 13.5 |

## Setup

Install [uv](https://docs.astral.sh/uv/) and an NVIDIA driver that supports CUDA 13.2.
`uv sync --frozen` installs the locked PyTorch and Transformers versions.

```sh
git clone https://github.com/JoeyPatricio/nanoinfer.git
cd nanoinfer
uv sync --frozen
uv run pytest
```

The tests download the model on first use. Check that its revision matches the table.

```sh
ls ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots
```

## nanoinfer and Hugging Face

Close other programs that use the GPU and run one benchmark at a time.

```sh
uv run python bench/baseline_hf.py
uv run python bench/benchmark.py
uv run python bench/concurrency.py
uv run python bench/quality.py
uv run python bench/soak.py
```

GPUs without native BF16 default to FP16. Pass `--dtype` to choose a precision
and compare results only at the same one.

## Triton kernels

Run these on a CUDA GPU with compute capability 8.0 or newer. Neither command
loads a checkpoint.

```sh
uv run pytest -q bench/test_kernels.py
uv run python bench/triton_kernels.py --dtype bf16
```

The first kernel adds the residual in a Qwen2.5-1.5B layer. It runs only in
the benchmark. The inputs have 1,536 hidden units and cover single-token
decode at batch sizes 1 and 8, a 256-token prefill chunk and a 2,048-token
prompt. Pass `--dtype fp16` to time both kernels in FP16 or `--dtype fp32`
to time only residual addition.

`compare()` checks the kernel against PyTorch on the same inputs before
timing either implementation. Residual addition must match exactly.
The table reports median GPU time in microseconds from
`triton.testing.do_bench` after warmup. Speedup is PyTorch time divided
by Triton time. These timings exclude compilation and input generation.

The second kernel computes causal prefill for one sequence with 12 query
heads, two KV heads and 128 features per head. The reference is PyTorch
scaled dot product attention (SDPA) with grouped-query attention enabled.
These are BF16 medians on the RTX 3060 with Triton 3.9.0.

| Tokens | SDPA (µs) | Triton (µs) | Speedup |
| ---: | ---: | ---: | ---: |
| 32 | 8.19 | 7.17 | 1.14x |
| 128 | 12.29 | 13.33 | 0.92x |
| 256 | 27.52 | 29.57 | 0.93x |
| 512 | 58.43 | 65.54 | 0.89x |
| 1,024 | 174.98 | 196.61 | 0.89x |
| 2,048 | 588.93 | 651.26 | 0.90x |
| 4,096 | 2,144.26 | 2,384.90 | 0.90x |

SDPA was faster at all measured lengths above 32 tokens, so it remains
the default. Run `uv run nanoinfer --triton-prefill` to try the kernel.

## Paged decode

Compare the scheduler's default page gathering and SDPA with Triton reading
the KV pages directly. Both runs use CUDA graphs and PyTorch prefill.

```sh
uv run python bench/concurrency.py --requests 12 --concurrency 1 8
uv run python bench/concurrency.py --requests 12 --concurrency 1 8 --triton-decode
uv run python bench/soak.py --triton-decode
```

One 12-request run per backend on the RTX 3060 with BF16 and eight slots
gave the following rates, including prefill. Both peaked at 3,881.2 MiB.

| Clients | Gather + SDPA (tok/s) | Triton (tok/s) |
| ---: | ---: | ---: |
| 1 | 68.0 | 71.8 |
| 8 | 167.4 | 213.4 |

## Pascal GPUs

Current PyTorch builds for CUDA 13 leave out GTX 10-series GPUs, so nanoinfer falls
back to the CPU on them. PyTorch 2.14.1 for CUDA 12.6 still supports these cards.
Install it in a separate environment from the nanoinfer root.

```sh
uv venv --python 3.12 .cache/pascal
uv pip install --python .cache/pascal/bin/python -e . "torch==2.14.1+cu126" \
  --index https://download.pytorch.org/whl/cu126
.cache/pascal/bin/python bench/benchmark.py
.cache/pascal/bin/python bench/concurrency.py --concurrency 1 8
```

These cards lack native BF16, so nanoinfer uses FP16. It runs attention in FP32
because PyTorch's fused FP16 attention is about 20 times slower on Pascal.

The Hugging Face tests and `bench/quality.py` load two models and need more than
6 GB of VRAM.

## llama.cpp

Build the same commit with CUDA and convert the checkpoint to BF16. Run these
commands from the nanoinfer root.

```sh
git clone https://github.com/ggml-org/llama.cpp.git ../llama.cpp
git -C ../llama.cpp checkout 0ce7f213b
cmake -S ../llama.cpp -B ../llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build ../llama.cpp/build -j --target llama-server
PYTHONPATH=../llama.cpp/gguf-py uv run --with sentencepiece \
  python ../llama.cpp/convert_hf_to_gguf.py \
  ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --outtype bf16 --outfile ../qwen2.5-1.5b-bf16.gguf
```

Start the server.

```sh
../llama.cpp/build/bin/llama-server -m ../qwen2.5-1.5b-bf16.gguf \
  --host 127.0.0.1 --port 18764 -ngl 99 -np 1 \
  -c 4096 -b 2048 -ub 2048 -ctk bf16 -ctv bf16 -fa auto --no-cache-prompt -cram 0
```

In a second terminal, run the same prompt sweep.

```sh
uv run python bench/benchmark.py --llama-port 18764
```
