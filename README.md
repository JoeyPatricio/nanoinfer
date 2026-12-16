# tinyserve

A small LLM inference engine

[IN PROGRESS]

## Benchmark

Qwen2.5-1.5B-Instruct on an NVIDIA RTX 3060 (12 GB), BF16, batch size 1.

| Engine | Tokens/s | Relative throughput |
| --- | ---: | ---: |
| Hugging Face Transformers `generate()` | 37.6 | 1.00x |
| tinyserve with KV cache | 39.7 | 1.06x |

After one warmup per engine, the benchmark averages generation rates across
[20 prompts](tests/prompts.json) with 256 new tokens each. Timing includes
prefill and decoding and excludes model loading and tokenization.

Run from the repository root on a CUDA machine.

```sh
uv run python bench/baseline_hf.py
```
