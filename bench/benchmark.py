import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import urlopen

import torch
from transformers import AutoTokenizer

from nanoinfer.engine import generate, validate_sampling
from nanoinfer.model import DEFAULT_CTX_SIZE, DTYPES, Qwen2, resolve_dtype
from nanoinfer.weights import MODEL


class TimedModel:
    """Measure phase boundaries without changing the generation loop."""

    def __init__(self, model):
        self.model = model
        self.repetition_penalty = model.repetition_penalty
        self.first_token = None

    def make_cache(self, max_seq_len, pad=None):
        return self.model.make_cache(max_seq_len, pad)

    def forward(self, ids, *, cache=None, last_token_only=False):
        if cache.length == 0:
            if ids.is_cuda:
                torch.cuda.synchronize()
            start = perf_counter()
            logits = self.model.forward(
                ids, cache=cache, last_token_only=last_token_only
            )
            if ids.is_cuda:
                torch.cuda.synchronize()
            self.prefill = perf_counter() - start
            return logits

        if self.first_token is None:
            # generate() has already read the first token for its EOS check.
            self.first_token = perf_counter()
        return self.model.forward(ids, cache=cache, last_token_only=last_token_only)


def cap_vram(gib):
    """Leave PyTorch the memory it would have on a card with `gib` GiB of VRAM."""
    torch.zeros(1, device="cuda")  # Create the CUDA context so that it counts as used.
    free, total = torch.cuda.mem_get_info()
    limit = gib * 2**30 - (total - free) + torch.cuda.memory_reserved()
    if not 0 < limit < total:
        raise ValueError(f"Cannot emulate {gib} GiB on this GPU")
    torch.cuda.set_per_process_memory_fraction(limit / total)


def measure(model, ids, new_tokens, *, temperature=0.0, top_k=0):
    timed = TimedModel(model)
    if ids.is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    out = generate(
        timed, ids, new_tokens, eos_token_id=-1, temperature=temperature, top_k=top_k
    )
    if ids.is_cuda:
        torch.cuda.synchronize()
    end = perf_counter()
    if out.shape[1] != new_tokens or timed.first_token is None:
        raise RuntimeError("Expected a full generation with at least one decode step")

    ttft = timed.first_token - start
    tpot = (end - timed.first_token) / (new_tokens - 1)
    peak = torch.cuda.max_memory_allocated() / 2**20 if ids.is_cuda else None
    return ttft, timed.prefill, tpot, peak


def measure_llama(port, tokens, new_tokens):
    request = json.dumps(
        {
            "prompt": tokens,
            "n_predict": new_tokens,
            "cache_prompt": False,
            "ignore_eos": True,
            "temperature": 0,
            "repeat_penalty": 1.1,
            "repeat_last_n": len(tokens) + new_tokens,
            "samplers": ["penalties", "temperature"],
        }
    ).encode()
    with urlopen(
        f"http://127.0.0.1:{port}/completion", data=request, timeout=180
    ) as response:
        result = json.load(response)
    timing = result["timings"]
    if (
        timing["cache_n"]
        or timing["prompt_n"] != len(tokens)
        or timing["predicted_n"] != new_tokens
        or result["truncated"]
    ):
        raise RuntimeError(f"Unexpected llama.cpp token counts: {timing}")

    # llama-server ends prompt timing after sampling the first token.
    return (
        timing["prompt_ms"] / 1000,
        None,
        timing["predicted_ms"] / 1000 / (new_tokens - 1),
        None,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark nanoinfer or llama.cpp at batch size 1."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    group.add_argument(
        "--llama-port",
        type=int,
        help="Benchmark a local llama-server instead of nanoinfer",
    )
    parser.add_argument(
        "--prompt-lengths", type=int, nargs="+", default=[32, 128, 512, 1024, 2048]
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--dtype", choices=DTYPES)
    parser.add_argument("--ctx-size", type=int, help="Maximum nanoinfer sequence positions")
    parser.add_argument(
        "--vram-gib", type=float, help="Emulate the memory limit of a smaller GPU"
    )
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--trace",
        type=Path,
        help="Export a separate nanoinfer profiler trace for one prompt length",
    )
    args = parser.parse_args()
    if args.trace and (args.llama_port is not None or len(args.prompt_lengths) != 1):
        parser.error("--trace requires nanoinfer and one --prompt-lengths value")
    if min(args.prompt_lengths) < 1 or args.new_tokens < 2 or args.repeats < 1:
        parser.error(
            "Use positive prompt lengths, at least 2 new tokens and at least 1 repeat"
        )
    if args.llama_port is not None:
        if any(v is not None for v in (args.ctx_size, args.dtype, args.vram_gib)):
            parser.error("--ctx-size, --dtype and --vram-gib apply only to nanoinfer")
        if args.temperature or args.top_k:
            parser.error("The llama-server benchmark uses greedy decoding")
        label = f"llama-server on port {args.llama_port}"
        run = partial(measure_llama, args.llama_port)
    else:
        cuda = args.device == "cuda"
        ctx_size = DEFAULT_CTX_SIZE if args.ctx_size is None else args.ctx_size
        if args.vram_gib is not None and not cuda:
            parser.error("--vram-gib requires CUDA")
        if max(args.prompt_lengths) + args.new_tokens - 1 > ctx_size:
            parser.error(
                f"Prompt plus generated tokens minus one exceeds {ctx_size} positions"
            )
        try:
            validate_sampling(args.temperature, args.top_k)
            dtype = resolve_dtype(args.device, args.dtype)
            if args.vram_gib is not None:
                cap_vram(args.vram_gib)
            model = Qwen2(device=args.device, dtype=dtype, ctx_size=ctx_size)
        except ValueError as exc:
            parser.error(str(exc))
        device = torch.cuda.get_device_name() if cuda else "CPU"
        label = f"{MODEL} | {device} | {dtype}"
        if args.vram_gib is not None:
            label += f" | capped at {args.vram_gib:g} GiB"
        if args.temperature:
            label += f" | temperature {args.temperature} | top-k {args.top_k}"
        run = partial(measure, model, temperature=args.temperature, top_k=args.top_k)

    prompts = json.loads(
        (Path(__file__).resolve().parents[1] / "tests/prompts.json").read_text()
    )
    tok = AutoTokenizer.from_pretrained(MODEL)
    seed = tok.encode("\n".join(prompts), add_special_tokens=False)
    print(
        f"{label} | batch 1 | {args.new_tokens} new tokens | {args.repeats} runs",
        flush=True,
    )
    print(
        "Prompt   TTFT ms   Prefill tok/s   Decode tok/s   TPOT ms   Peak MiB",
        flush=True,
    )
    for length in args.prompt_lengths:
        tokens = (seed * ((length + len(seed) - 1) // len(seed)))[:length]
        inputs = (
            tokens
            if args.llama_port is not None
            else torch.tensor([tokens], device=args.device)
        )
        run(inputs, args.new_tokens)  # Warm up each shape.
        runs = [run(inputs, args.new_tokens) for _ in range(args.repeats)]
        ttft, prefill, tpot, peaks = zip(*runs)
        rate = f"{length / median(prefill):.1f}" if prefill[0] is not None else "n/a"
        peak = f"{max(peaks):.1f}" if peaks[0] is not None else "n/a"
        print(
            f"{length:6d} {median(ttft) * 1000:9.2f} {rate:>15}"
            f" {1 / median(tpot):14.2f} {median(tpot) * 1000:9.2f} {peak:>10}",
            flush=True,
        )
        if args.trace:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if inputs.is_cuda:
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            with torch.profiler.profile(activities=activities) as trace:
                generate(
                    model, inputs, args.new_tokens, eos_token_id=-1,
                    temperature=args.temperature, top_k=args.top_k,
                )
            trace.export_chrome_trace(str(args.trace))


if __name__ == "__main__":
    main()
