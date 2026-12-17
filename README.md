# tinyserve

tinyserve is a lightweight inference engine for small language models on a
single consumer GPU. The goal is to make modern inference techniques easy
to follow in code and measure on affordable hardware.

Run from the repository root with `uv` installed. The first run downloads
the model from Hugging Face. Responses stream as the model generates them.
Press `Ctrl+C` to stop a response and return to `>>>`. Use the up and down
arrows to recall prompts from this session. Each prompt starts a new request.
Type `exit` or press `Ctrl+D` to quit.

After each response, the terminal shows the generated token count (including
EOS), decode speed, and time to first token (TTFT). Set `NO_COLOR=1` to disable
colors. Piped output contains only the responses.

```sh
uv run tinyserve
```

To load a local Qwen2 checkpoint offline, pass the directory containing
`config.json`, `generation_config.json`, `model.safetensors`, and the tokenizer files.

```sh
uv run tinyserve --model ~/models/qwen
```

The CLI defaults to CUDA when the installed PyTorch build supports the GPU.
It uses native BF16 when available, FP16 on other supported CUDA GPUs, and
FP32 on CPU. Use `--device cpu` to force CPU inference. Override precision
with `--dtype fp16`, `--dtype bf16`, or `--dtype fp32`.

```sh
uv run tinyserve --device cuda --dtype fp16
```

Generation is greedy by default. Use a positive temperature to sample.
`--top-k` limits sampling to the highest-scoring tokens. Leave it at zero
to sample from the full vocabulary. The same flags work in `bench/benchmark.py`
when benchmarking tinyserve.

```sh
uv run tinyserve --temperature 0.7 --top-k 40
```

Use `uv run tinyserve --ctx-size 8192` to change the default of 4096 positions.
The checkpoint's `max_position_embeddings` sets the upper limit. The CLI
rejects prompts that exceed the limit and shortens the 256-token response
budget when needed.

## Tests

Run the CPU tests with a small, randomly initialized Qwen2 model. They
require no GPU or checkpoint download.

```sh
uv run pytest -q tests/test_cpu.py
```

Run `uv run pytest` on a BF16 CUDA machine for the full suite, including
Hugging Face comparisons and golden outputs. The full suite loads the
1.5B checkpoint and can use more than 12 GB of RAM on CPU.

## Benchmark

Qwen2.5-1.5B-Instruct on an NVIDIA RTX 3060 (12 GB), BF16, batch size 1.

| Engine | Tokens/s | Relative throughput |
| --- | ---: | ---: |
| Hugging Face Transformers `generate()` | 37.6 | 1.00x |
| tinyserve | 39.7 | 1.06x |

After one warmup per engine, the benchmark averages generation rates across
[20 prompts](tests/prompts.json) with 256 new tokens each. Timing includes
prefill and decoding and excludes model loading and tokenization.

Run from the repository root on a CUDA machine.

```sh
uv run python bench/baseline_hf.py
```

### Prefill and decode

Both CUDA benchmarks accept the same `--dtype` choices as the CLI.
Regenerating golden outputs requires native BF16. To benchmark FP16, run

```sh
uv run python bench/benchmark.py --dtype fp16
```

The benchmark repeats the tokenized test prompts to build inputs of 32, 128,
512, 1024, and 2048 tokens. Each request generates 256 tokens regardless of
EOS. Each length gets one warmup and three measured runs. Model loading and
tokenization are excluded.

Pass `--ctx-size` to the benchmark for longer prompts. The prompt length plus
the requested output length minus one must fit because the final output token
never goes back into the model.

Results on the RTX 3060 with Qwen2.5-1.5B-Instruct in BF16

| Prompt tokens | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | TPOT (ms) | Peak VRAM (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 25.81 | 1,252.3 | 40.50 | 24.69 | 2,974.8 |
| 128 | 26.35 | 4,904.7 | 40.35 | 24.78 | 3,006.3 |
| 512 | 79.95 | 6,425.1 | 40.11 | 24.93 | 3,128.5 |
| 1,024 | 155.22 | 6,609.6 | 40.19 | 24.88 | 3,292.1 |
| 2,048 | 310.07 | 6,611.5 | 40.28 | 24.82 | 3,620.9 |

Timings use the median of three runs. Time to first token (TTFT) includes
cache allocation, the prompt forward pass (prefill), and token selection.
Decode throughput and time per output token (TPOT) cover the remaining 255
tokens. Peak VRAM is the highest allocation PyTorch recorded across runs,
including model weights.

For a short FP32 CPU check without VRAM metrics, run

```sh
uv run python bench/benchmark.py --device cpu --prompt-lengths 32 128 --new-tokens 4 --repeats 2
```

### Profiling

Use one prompt length and a short generation to keep the trace small.

```sh
uv run python bench/benchmark.py --prompt-lengths 512 --new-tokens 5 --trace /tmp/tinyserve.json
```

The benchmark prints unprofiled timings first, then records a separate
request with PyTorch Profiler. Open the trace in Perfetto to inspect the
prompt forward pass and four cached decode steps. Profiling adds overhead,
so use the printed timings for performance comparisons.

### llama.cpp baseline

On the same RTX 3060, llama.cpp build 12714 (`0ce7f213b`) decoded about
twice as fast as tinyserve. Both runs used the same prompt token IDs,
BF16 weights and KV cache, greedy decoding, and a 1.1 repetition penalty.

| Prompt tokens | tinyserve TTFT (ms) | llama.cpp TTFT (ms) | tinyserve tok/s | llama.cpp tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 25.81 | 19.18 | 40.50 | 82.39 |
| 128 | 26.35 | 25.54 | 40.35 | 82.07 |
| 512 | 79.95 | 78.49 | 40.11 | 81.62 |
| 1,024 | 155.22 | 147.96 | 40.19 | 80.86 |
| 2,048 | 310.07 | 300.43 | 40.28 | 78.87 |

Use llama.cpp's `convert_hf_to_gguf.py` with `--outtype bf16` on the
Qwen2.5-1.5B-Instruct checkpoint. Start a CUDA build of `llama-server`
with the converted file.

```sh
llama-server -m model.gguf --host 127.0.0.1 --port 18764 -ngl 99 -np 1 \
  -c 4096 -b 2048 -ub 2048 -ctk bf16 -ctv bf16 -fa auto --no-cache-prompt -cram 0
```

In a second terminal, run the same prompt sweep from the tinyserve root.

```sh
uv run python bench/benchmark.py --llama-port 18764
```

The client uses server timings, excluding HTTP overhead. The server's
prompt timer includes first-token sampling, so the client reports it as
TTFT and marks forward-only prefill and PyTorch memory metrics as `n/a`.
Both engines generate 256 tokens. llama.cpp suppresses EOS while tinyserve
continues past it, so generated sequences can differ.
