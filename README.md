# tinyserve

tinyserve is a lightweight inference engine for small language models on a
single consumer GPU. The goal is to make modern inference techniques easy
to follow in code and measure on affordable hardware.

Run from the repository root with `uv` installed. The first run downloads
the model from Hugging Face. Type `exit` to quit.

```sh
uv run tinyserve
```

The CLI uses BF16 on supported CUDA GPUs and FP32 on CPU otherwise.
Use `uv run tinyserve --device cpu` to force CPU inference.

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
