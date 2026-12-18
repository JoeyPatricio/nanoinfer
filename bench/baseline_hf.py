import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from leanserve.engine import generate
from leanserve.model import DTYPES, Qwen2, resolve_dtype
from leanserve.weights import MODEL

TESTS = Path(__file__).resolve().parents[1] / "tests"
N = 256


@torch.inference_mode()
def bench(name, run, inputs):
    run(inputs[0])  # warmup
    rates = []
    for ids in inputs:
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = run(ids)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if out.shape[1] != N:
            raise RuntimeError(f"{name} generated {out.shape[1]} tokens, expected {N}")
        rates.append(N / elapsed)
    rate = sum(rates) / len(rates)
    print(f"{name}, batch 1: {rate:.1f} tok/s", flush=True)
    return rate


def bench_hf(inputs, write_golden, dtype):
    hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).cuda().eval()
    if write_golden:
        golden = {}
        for i, ids in enumerate(inputs):
            out = hf.generate(ids, max_new_tokens=64, do_sample=False)
            golden[i] = out[0, ids.shape[1] :].tolist()
        (TESTS / "golden.json").write_text(json.dumps(golden))
        return

    def run_hf(ids):
        out = hf.generate(ids, max_new_tokens=N, min_new_tokens=N, do_sample=False)
        return out[:, ids.shape[1] :]

    return bench("HF generate", run_hf, inputs)


def main():
    parser = argparse.ArgumentParser(description="Compare HF and leanserve on CUDA.")
    parser.add_argument(
        "--write-golden",
        action="store_true",
        help="Regenerate tests/golden.json with HF",
    )
    parser.add_argument("--dtype", choices=DTYPES)
    args = parser.parse_args()
    if args.write_golden and args.dtype not in (None, "bf16"):
        parser.error("--write-golden requires BF16")
    try:
        dtype = resolve_dtype("cuda", "bf16" if args.write_golden else args.dtype)
    except ValueError as exc:
        parser.error(str(exc))

    tok = AutoTokenizer.from_pretrained(MODEL)
    inputs = []
    for prompt in json.loads((TESTS / "prompts.json").read_text()):
        enc = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        inputs.append(enc["input_ids"].cuda())

    hf_rate = bench_hf(inputs, args.write_golden, dtype)
    if args.write_golden:
        return
    torch.cuda.empty_cache()

    model = Qwen2(dtype=dtype)
    # An unreachable EOS keeps leanserve running for the full token budget.
    rate = bench("leanserve", lambda ids: generate(model, ids, N, -1), inputs)
    print(f"leanserve / HF: {rate / hf_rate:.2f}x")


if __name__ == "__main__":
    main()
