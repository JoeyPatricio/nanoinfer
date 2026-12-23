import argparse
import random
from pathlib import Path
from time import perf_counter

import torch
from concurrency import NEW_TOKENS, PROMPT_LENGTHS, percentile_ms

from nanoinfer.model import DTYPES, Qwen2, resolve_dtype
from nanoinfer.scheduler import Request, Scheduler

SHARED = 256  # Leading tokens that half of the longer prompts have in common.


class Client:
    """Send one random request and time its tokens as the scheduler emits them."""

    def __init__(self, rng, vocab_size, ttft, gaps):
        prompt = [rng.randrange(vocab_size) for _ in range(rng.choice(PROMPT_LENGTHS))]
        if len(prompt) > SHARED and rng.random() < 0.5:
            prompt[:SHARED] = range(SHARED)
        new_tokens = rng.choice(NEW_TOKENS)
        self.request = Request(prompt, new_tokens, output=self)
        # One in ten clients disconnects partway through its response.
        self.stop_after = rng.randrange(1, new_tokens) if rng.random() < 0.1 else None
        self.ttft, self.gaps = ttft, gaps
        self.tokens = 0
        self.done = False
        self.last = perf_counter()

    def put(self, token):
        if token is None:
            self.done = True
            return
        now = perf_counter()
        (self.gaps if self.tokens else self.ttft).append(now - self.last)
        self.last = now
        self.tokens += 1
        if self.tokens == self.stop_after:
            self.request.cancelled = True


def rss_mib():
    status = Path("/proc/self/status").read_text()
    return int(status.split("VmRSS:")[1].split()[0]) / 1024


def main():
    parser = argparse.ArgumentParser(
        description="Hold the scheduler under load on CUDA and check for memory leaks."
    )
    parser.add_argument("--minutes", type=float, default=5)
    parser.add_argument("--interval", type=float, default=30, help="Seconds per row")
    parser.add_argument("--clients", type=int, default=16)
    parser.add_argument("--max-batch", type=int, default=8)
    parser.add_argument(
        "--pages",
        type=int,
        default=256,
        help="KV cache pages (default: %(default)s, too few to keep every slot busy)",
    )
    parser.add_argument("--dtype", choices=DTYPES)
    parser.add_argument("--triton-decode", action="store_true")
    args = parser.parse_args()
    if min(args.minutes, args.interval, args.clients, args.max_batch) <= 0:
        parser.error("Use positive durations, clients and batch sizes")
    try:
        dtype = resolve_dtype("cuda", args.dtype)
        model = Qwen2(dtype=dtype, triton_decode=args.triton_decode)
        scheduler = Scheduler(model, -1, args.max_batch, args.pages)
    except ValueError as exc:
        parser.error(str(exc))

    decode = "Triton" if args.triton_decode else "SDPA"
    print(
        f"{torch.cuda.get_device_name()} | {decode} decode | {args.clients} clients"
        f" | {args.max_batch} slots | {args.pages} pages"
    )
    print(
        "Seconds   Requests   Tok/s   TTFT p95 ms   Gap p99 ms"
        "   Peak VRAM MiB   Reserved MiB   RSS MiB",
        flush=True,
    )
    rng = random.Random(0)
    idle = torch.cuda.memory_allocated()
    ttft, gaps, active = [], [], []
    requests = cancelled = 0
    start = row = perf_counter()
    deadline = start + args.minutes * 60
    while active or perf_counter() < deadline:
        while len(active) < args.clients and perf_counter() < deadline:
            active.append(Client(rng, model.cfg["vocab_size"], ttft, gaps))
            scheduler.submit(active[-1].request)
        scheduler.step()
        finished = [client for client in active if client.done]
        requests += len(finished)
        cancelled += sum(client.request.cancelled for client in finished)
        active = [client for client in active if not client.done]
        now = perf_counter()
        if now - row >= args.interval and now < deadline:
            print(
                f"{now - start:7.0f} {requests:10d}"
                f" {(len(ttft) + len(gaps)) / (now - row):7.1f}"
                f" {percentile_ms(ttft, 95):13.1f} {percentile_ms(gaps, 99):12.1f}"
                f" {torch.cuda.max_memory_allocated() / 2**20:15.1f}"
                f" {torch.cuda.memory_reserved() / 2**20:14.1f} {rss_mib():9.1f}",
                flush=True,
            )
            torch.cuda.reset_peak_memory_stats()
            ttft.clear()
            gaps.clear()
            row = now

    cache = scheduler.cache
    if any(cache.refs) or sorted(cache.free) != list(range(len(cache.refs))):
        raise RuntimeError("Finished requests still hold KV cache pages")
    scheduler.graphs.clear()
    # The last page table and positions stay allocated between steps.
    growth = torch.cuda.memory_allocated() - idle
    if growth > 2**20:
        raise RuntimeError(f"Allocated VRAM grew by {growth / 2**20:.1f} MiB")
    print(
        f"Finished {requests} requests, {cancelled} cancelled."
        " All KV cache pages were returned."
    )


if __name__ == "__main__":
    main()
