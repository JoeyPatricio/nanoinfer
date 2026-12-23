import argparse
import json
from collections import deque
from itertools import count, pairwise
from pathlib import Path
from statistics import quantiles
from time import perf_counter

import torch
from benchmark import cap_vram
from transformers import AutoTokenizer

from nanoinfer.model import DTYPES, Qwen2, resolve_dtype
from nanoinfer.scheduler import Request, Scheduler
from nanoinfer.weights import MODEL

PROMPT_LENGTHS = (32, 128, 512, 1024)
NEW_TOKENS = (64, 128, 256)
unique = count()


class TokenTimes:
    """Stand in for a request's output queue and record when tokens arrive."""

    def __init__(self):
        self.sent = perf_counter()
        self.times = []
        self.done = False

    def put(self, token):
        if token is None:
            self.done = True
        else:
            self.times.append(perf_counter())


def measure(scheduler, work, concurrency):
    """Keep `concurrency` requests in flight until all the work is done."""
    pending = deque(work)
    active, finished = [], []
    start = perf_counter()
    while pending or active:
        while pending and len(active) < concurrency:
            prompt, new_tokens = pending.popleft()
            # A unique first token keeps the prefix cache from skipping prefill.
            prompt = [next(unique), *prompt[1:]]
            active.append(TokenTimes())
            scheduler.submit(Request(prompt, new_tokens, output=active[-1]))
        scheduler.step()
        finished += [client for client in active if client.done]
        active = [client for client in active if not client.done]
    elapsed = perf_counter() - start

    tokens = sum(len(client.times) for client in finished)
    if tokens != sum(new_tokens for _, new_tokens in work):
        raise RuntimeError(f"Unexpected token count: {tokens}")
    ttft = [client.times[0] - client.sent for client in finished]
    gaps = [b - a for client in finished for a, b in pairwise(client.times)]
    return tokens / elapsed, ttft, gaps


def percentile_ms(values, p):
    return quantiles(values, n=100, method="inclusive")[p - 1] * 1000


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark the scheduler under concurrent requests on CUDA."
    )
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--max-batch", type=int, default=8)
    parser.add_argument("--pages", type=int, help="KV cache pages")
    parser.add_argument("--requests", type=int, default=36)
    parser.add_argument("--dtype", choices=DTYPES)
    parser.add_argument(
        "--vram-gib", type=float, help="Emulate the memory limit of a smaller GPU"
    )
    parser.add_argument("--triton-decode", action="store_true")
    args = parser.parse_args()
    if min(args.concurrency) < 1 or args.max_batch < 1 or args.requests < 2:
        parser.error("Use positive concurrency and batch sizes and at least 2 requests")
    try:
        dtype = resolve_dtype("cuda", args.dtype)
        if args.vram_gib is not None:
            cap_vram(args.vram_gib)
        # An unreachable EOS gives every run the same number of tokens.
        model = Qwen2(dtype=dtype, triton_decode=args.triton_decode)
        scheduler = Scheduler(model, -1, args.max_batch, args.pages)
    except ValueError as exc:
        parser.error(str(exc))

    prompts = json.loads(
        (Path(__file__).resolve().parents[1] / "tests/prompts.json").read_text()
    )
    tok = AutoTokenizer.from_pretrained(MODEL)
    seed = tok.encode("\n".join(prompts), add_special_tokens=False)
    seed *= max(PROMPT_LENGTHS) // len(seed) + 1
    work = [
        (
            seed[: PROMPT_LENGTHS[i % len(PROMPT_LENGTHS)]],
            NEW_TOKENS[i % len(NEW_TOKENS)],
        )
        for i in range(args.requests)
    ]

    cap = "" if args.vram_gib is None else f" | capped at {args.vram_gib:g} GiB"
    decode = "Triton" if args.triton_decode else "SDPA"
    print(
        f"{MODEL} | {torch.cuda.get_device_name()} | {dtype} | {decode} decode"
        f" | {args.max_batch} slots | {len(scheduler.cache.refs)} pages"
        f" | {args.requests} requests{cap}",
        flush=True,
    )
    print("Clients   Tok/s   TTFT p50 ms   TTFT p95 ms   Gap p50 ms   Gap p99 ms")
    for concurrency in args.concurrency:
        measure(scheduler, [(p, 8) for p, _ in work[:12]], concurrency)  # Warm up.
        rate, ttft, gaps = measure(scheduler, work, concurrency)
        print(
            f"{concurrency:7d} {rate:7.1f}"
            f" {percentile_ms(ttft, 50):13.1f} {percentile_ms(ttft, 95):13.1f}"
            f" {percentile_ms(gaps, 50):12.1f} {percentile_ms(gaps, 99):12.1f}",
            flush=True,
        )
    print(f"Peak VRAM: {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
