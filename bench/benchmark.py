import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from transformers import AutoTokenizer

from tinyserve.engine import generate
from tinyserve.model import Qwen2, default_device
from tinyserve.weights import MODEL


class TimedModel:
    """Measure phase boundaries without changing the generation loop."""

    def __init__(self, model):
        self.model = model
        self.repetition_penalty = model.repetition_penalty
        self.first_token = None

    def make_cache(self, max_seq_len):
        return self.model.make_cache(max_seq_len)

    def forward(self, ids, *, cache=None):
        if cache.length == 0:
            if ids.is_cuda:
                torch.cuda.synchronize()
            start = perf_counter()
            logits = self.model.forward(ids, cache=cache)
            if ids.is_cuda:
                torch.cuda.synchronize()
            self.prefill = perf_counter() - start
            return logits

        if self.first_token is None:
            # generate() has already read the first token for its EOS check.
            self.first_token = perf_counter()
        return self.model.forward(ids, cache=cache)


def measure(model, ids, new_tokens):
    timed = TimedModel(model)
    if ids.is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    out = generate(timed, ids, new_tokens, eos_token_id=-1)
    if ids.is_cuda:
        torch.cuda.synchronize()
    end = perf_counter()
    if out.shape[1] != new_tokens or timed.first_token is None:
        raise RuntimeError("Expected a full generation with at least one decode step")

    ttft = timed.first_token - start
    tpot = (end - timed.first_token) / (new_tokens - 1)
    peak = torch.cuda.max_memory_allocated() / 2**20 if ids.is_cuda else None
    return ttft, timed.prefill, tpot, peak


def main():
    parser = argparse.ArgumentParser(description="Benchmark tinyserve at batch size 1.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--prompt-lengths", type=int, nargs="+", default=[32, 128, 512, 1024, 2048]
    )
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.prompt_lengths) < 1 or args.new_tokens < 2 or args.repeats < 1:
        parser.error(
            "Use positive prompt lengths, at least 2 new tokens and at least 1 repeat"
        )
    cuda = args.device == "cuda"
    if cuda and default_device() != "cuda":
        parser.error("CUDA requires native BF16 support. Use --device cpu for FP32.")

    dtype = torch.bfloat16 if cuda else torch.float32
    model = Qwen2(device=args.device, dtype=dtype)
    if max(args.prompt_lengths) + args.new_tokens - 1 > model.cos.shape[0]:
        parser.error(
            f"Prompt plus generated tokens minus one exceeds {model.cos.shape[0]} positions"
        )

    prompts = json.loads(
        (Path(__file__).resolve().parents[1] / "tests/prompts.json").read_text()
    )
    tok = AutoTokenizer.from_pretrained(MODEL)
    seed = tok.encode("\n".join(prompts), add_special_tokens=False)
    device = torch.cuda.get_device_name() if cuda else "CPU"
    print(
        f"{MODEL} | {device} | {dtype} | batch 1 | {args.new_tokens} new tokens | {args.repeats} runs",
        flush=True,
    )
    print(
        "Prompt   TTFT ms   Prefill tok/s   Decode tok/s   TPOT ms   Peak MiB",
        flush=True,
    )
    for length in args.prompt_lengths:
        tokens = (seed * ((length + len(seed) - 1) // len(seed)))[:length]
        ids = torch.tensor([tokens], device=args.device)
        measure(model, ids, args.new_tokens)  # Warm up each shape.
        runs = [measure(model, ids, args.new_tokens) for _ in range(args.repeats)]
        ttft, prefill, tpot, peaks = zip(*runs)
        peak = f"{max(peaks):.1f}" if cuda else "n/a"
        print(
            f"{length:6d} {median(ttft) * 1000:9.2f} {length / median(prefill):15.1f}"
            f" {1 / median(tpot):14.2f} {median(tpot) * 1000:9.2f} {peak:>10}",
            flush=True,
        )


if __name__ == "__main__":
    main()
