# nanoinfer

![nanoinfer streaming a haiku about a GPU dreaming of snow](assets/nanoinfer.gif)

[![PyPI version](https://img.shields.io/pypi/v/nanoinfer)](https://pypi.org/project/nanoinfer/)

nanoinfer is a PyTorch inference engine for small language models on a single
consumer GPU. It runs Qwen2 models on CUDA or CPU and streams responses to
the terminal.

## Quick start

Install nanoinfer with Python 3.12 or later.

```sh
pip install nanoinfer
nanoinfer
```

The first run downloads Qwen2.5-1.5B-Instruct from Hugging Face. Enter a
prompt at `>>>`. Each prompt starts a new request. After each response,
nanoinfer reports the token count, decode speed, and time to first token (TTFT).

Press `Ctrl+C` to stop generation or `Ctrl+D` to quit. Piped output contains
only the response text.

## CLI options

| Option | Default | Example |
| --- | --- | --- |
| Model | Qwen2.5-1.5B-Instruct | `--model ~/models/qwen` |
| Device | CUDA when available, otherwise CPU | `--device cpu` |
| Precision | Native BF16 or FP16 on CUDA, FP32 on CPU | `--dtype fp16` |
| Context | 4,096 positions | `--ctx-size 8192` |
| Sampling | Greedy decoding | `--temperature 0.7 --top-k 40` |

For offline use, point `--model` to a local Qwen2 directory containing
`config.json`, `generation_config.json`, `model.safetensors`, and the tokenizer files.

<details>
<summary>Generation limits and terminal controls</summary>

The checkpoint's `max_position_embeddings` caps the context size. The CLI
rejects prompts longer than the configured context and shortens the
256-token response budget as needed.

A positive temperature enables sampling. Set `--top-k` to limit sampling
to the highest-scoring tokens or leave it at zero for the full vocabulary.

Use the arrow keys to recall prompts from the current session. Type `exit`
to quit. Set `NO_COLOR=1` to disable colors. Token counts include EOS.

</details>

## API server

`nanoinfer serve` exposes the model through an OpenAI-compatible API.

```sh
nanoinfer serve --port 8000
```

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen2.5-1.5B-Instruct", "stream": true,
       "messages": [{"role": "user", "content": "Write a haiku about snow."}]}'
```

OpenAI clients can connect with the base URL `http://127.0.0.1:8000/v1` and
any API key. The server has no authentication and listens on `127.0.0.1`
unless `--host` is set. It runs up to eight requests at once and queues the rest.
Change the limit with `--max-batch`.

Requests share a KV cache of 16-token pages. Each request reserves pages for its
prompt and token limit, waits if too few are free, and returns them when it finishes.
A request without a token limit reserves the full context. By default, the cache holds
a full context for every request in the batch. `--pages` sets its size, so
`--max-batch 32 --pages 2048` runs up to 32 short requests in the memory that
eight full contexts take.

Requests whose prompts start with the same tokens, such as a system prompt, share the
pages for that part and skip its prefill. Finished prompts stay cached until their pages
are needed.

<details>
<summary>Supported endpoints and parameters</summary>

- `GET /v1/models` returns the model name that requests must use.
- `POST /v1/chat/completions` accepts `messages`, `stream`, `stream_options`,
  `temperature`, `top_k`, `max_tokens`, and `max_completion_tokens`.

Messages must contain text and use the `system`, `user`, or `assistant` role.
The server rejects parameters that it does not support, such as `stop` and
`tools`, with a 400 error. `--temperature` and `--top-k` set the defaults for
requests that omit them. Without a token limit, a response can fill the
remaining context.

</details>

## Benchmarks

Qwen2.5-1.5B-Instruct on an NVIDIA RTX 3060 (12 GB), BF16, batch size 1.

| Engine | Tokens/s | Relative throughput |
| --- | ---: | ---: |
| Hugging Face Transformers `generate()` | 37.6 | 1.00x |
| nanoinfer | 39.7 | 1.06x |

Throughput includes prefill and decoding. Each engine ran one warmup,
then generated 256 tokens for each of [20 prompts](tests/prompts.json).
The table shows the mean generation rate, excluding model loading and tokenization.

```sh
uv run python bench/baseline_hf.py
```

<details>
<summary>Prefill, decode, and peak GPU memory</summary>

```sh
uv run python bench/benchmark.py
```

| Prompt tokens | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | TPOT (ms) | Peak VRAM (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 25.81 | 1,252.3 | 40.50 | 24.69 | 2,974.8 |
| 128 | 26.35 | 4,904.7 | 40.35 | 24.78 | 3,006.3 |
| 512 | 79.95 | 6,425.1 | 40.11 | 24.93 | 3,128.5 |
| 1,024 | 155.22 | 6,609.6 | 40.19 | 24.88 | 3,292.1 |
| 2,048 | 310.07 | 6,611.5 | 40.28 | 24.82 | 3,620.9 |

The benchmark repeats tokenized prompts to reach each input length and
generates 256 tokens even if the model emits EOS. Each length gets one
warmup and three timed runs. Timings are medians and exclude model loading
and tokenization.

- TTFT includes cache allocation, prefill, and first-token selection.
- Decode speed and time per output token (TPOT) cover the remaining 255 tokens.
- Peak VRAM is the highest PyTorch allocation across runs, including weights.

All CUDA benchmarks accept `--dtype`. Regenerating golden outputs requires
native BF16. The prompt sweep also accepts `--temperature`, `--top-k`, and
`--ctx-size`. The context must fit the prompt and all but the last output token.

For a short FP32 CPU run without VRAM metrics, use

```sh
uv run python bench/benchmark.py --device cpu --prompt-lengths 32 128 --new-tokens 4 --repeats 2
```

</details>

<details>
<summary>Output quality and perplexity</summary>

```sh
uv run python bench/quality.py
```

| Engine | Precision | Perplexity | KL from HF (nats/token) | Top-1 agreement |
| --- | --- | ---: | ---: | ---: |
| Hugging Face Transformers | BF16 | 9.6465 | | |
| nanoinfer | BF16 | 9.6466 | 0.000660 | 98.89% |
| nanoinfer | FP16 | 9.6399 | 0.000727 | 97.92% |

The benchmark splits the WikiText-2 test set into 146 windows of 2,048 tokens and
scores every token after the first in each window. KL divergence and top-1
agreement compare next-token predictions with Hugging Face at the GPU's native
precision. Select nanoinfer's precision with `--dtype`. A full run takes about
two minutes, and `--limit 4` gives a quick check.

</details>

<details>
<summary>Concurrent requests</summary>

```sh
uv run python bench/concurrency.py
```

| Clients | Tokens/s | TTFT p50 (ms) | TTFT p95 (ms) | Token gap p50 (ms) | Token gap p99 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 37.4 | 50.2 | 138.4 | 26.3 | 28.7 |
| 2 | 66.0 | 72.3 | 138.8 | 28.5 | 30.6 |
| 4 | 120.7 | 72.4 | 149.1 | 28.9 | 56.7 |
| 8 | 200.3 | 72.4 | 485.3 | 30.0 | 168.8 |
| 16 | 200.8 | 4,532.6 | 6,268.5 | 29.9 | 168.5 |

The benchmark drives the scheduler directly with eight slots and a 4,096-token
context, so it excludes HTTP and tokenization. Each client sends its next
request as soon as the last one finishes. The 36 requests mix prompts of 32 to
1,024 tokens with outputs of 64 to 256 tokens and ignore EOS.

- TTFT includes time spent waiting for a free slot. With 16 clients, half of
  them are waiting.
- Token gap is the time between consecutive tokens of one request. The p99
  shows how long a new prompt's prefill stalls the requests already running.
- Peak VRAM was 3,928 MiB, including 896 MiB reserved for the eight slots.

</details>

<details>
<summary>Sustained load and memory</summary>

```sh
uv run python bench/soak.py
```

| Seconds | Requests finished | Tokens/s | Peak VRAM (MiB) | Host memory (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 30 | 36 | 177.8 | 3,086.8 | 1,448.5 |
| 90 | 121 | 192.4 | 3,086.8 | 1,449.7 |
| 150 | 199 | 208.5 | 3,086.8 | 1,449.7 |
| 210 | 275 | 174.3 | 3,086.8 | 1,450.5 |
| 270 | 345 | 202.5 | 3,086.8 | 1,450.6 |

Sixteen clients share eight slots and 256 cache pages for five minutes. The pool is
too small to keep every slot busy, so requests wait for pages and evict cached
prompts. Half of the prompts longer than 256 tokens share a prefix, and one in ten
clients disconnects partway. Throughput varies with the random mix of requests in
each 30-second interval.

The benchmark fails if a finished request still holds pages or if allocated VRAM
has grown by more than 1 MiB once the load drains.

</details>

<details>
<summary>Memory limits of 4 and 6 GiB</summary>

`--vram-gib` caps PyTorch's memory at what a smaller GPU would leave it after the
CUDA context and display. These runs used the RTX 3060 with eight clients, so they
show what fits, not how fast a smaller GPU runs.

```sh
uv run python bench/concurrency.py --vram-gib 4 --pages 1024 --concurrency 8
```

| Limit | Cache pages | Tokens/s | Peak VRAM (MiB) | Peak device memory (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 4 GiB | 2,048 (default) | Out of memory | | |
| 4 GiB | 1,024 | 189.1 | 3,422.8 | 3,822 |
| 6 GiB | 2,048 (default) | 187.6 | 3,870.8 | 4,270 |

Device memory comes from `nvidia-smi` and includes the CUDA context and display.
At batch size 1, a 2,048-token prompt with 256 new tokens also fits in 4 GiB.

</details>

<details>
<summary>llama.cpp comparison</summary>

On the same RTX 3060, llama.cpp build 12714 (`0ce7f213b`) decoded about
twice as fast as nanoinfer. Both used identical prompt token IDs, BF16
weights and KV cache, greedy decoding, and a 1.1 repetition penalty.

| Prompt tokens | nanoinfer TTFT (ms) | llama.cpp TTFT (ms) | nanoinfer tok/s | llama.cpp tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 25.81 | 19.18 | 40.50 | 82.39 |
| 128 | 26.35 | 25.54 | 40.35 | 82.07 |
| 512 | 79.95 | 78.49 | 40.11 | 81.62 |
| 1,024 | 155.22 | 147.96 | 40.19 | 80.86 |
| 2,048 | 310.07 | 300.43 | 40.28 | 78.87 |

Convert Qwen2.5-1.5B-Instruct with llama.cpp's `convert_hf_to_gguf.py`
and `--outtype bf16`. Start a CUDA build of `llama-server` with the converted file.

```sh
llama-server -m model.gguf --host 127.0.0.1 --port 18764 -ngl 99 -np 1 \
  -c 4096 -b 2048 -ub 2048 -ctk bf16 -ctv bf16 -fa auto --no-cache-prompt -cram 0
```

In a second terminal, run the same prompt sweep from the nanoinfer root.

```sh
uv run python bench/benchmark.py --llama-port 18764
```

The client uses server timings, excluding HTTP overhead. The server's
prompt timer includes first-token sampling, so the client reports it as
TTFT and marks forward-only prefill and PyTorch memory metrics as `n/a`.
Both engines generate 256 tokens. llama.cpp suppresses EOS while nanoinfer
continues past it, so generated sequences can differ.

</details>

<details>
<summary>Profiling with PyTorch and Perfetto</summary>

```sh
uv run python bench/benchmark.py --prompt-lengths 512 --new-tokens 5 --trace /tmp/nanoinfer.json
```

Open the trace in Perfetto to inspect prefill and four cached decode steps.
Use the printed timings for comparisons. The profiler records a separate
request after the timed runs.

</details>

## Development

From the repository root, run `uv run nanoinfer` to start the CLI from source.
Use the same directory for the benchmark and test commands.

The CPU tests use a randomly initialized Qwen2 model and require no checkpoint download.

```sh
uv run pytest -q tests/test_cpu.py
```

Run `uv run pytest` on a CUDA GPU with native BF16 support for the full suite,
including Hugging Face comparisons and golden outputs. The suite loads the
1.5B checkpoint and can use more than 12 GB of system RAM.

See the [roadmap](docs/ROADMAP.md) for planned work.
