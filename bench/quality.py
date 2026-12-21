import argparse
import math
from zipfile import ZipFile

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanoinfer.model import DTYPES, Qwen2, resolve_dtype
from nanoinfer.weights import MODEL

CHUNK = 256  # Positions to score at once. Full-vocabulary FP32 logits are large.


def load_text():
    path = hf_hub_download("ggml-org/ci", "wikitext-2-raw-v1.zip", repo_type="dataset")
    with ZipFile(path) as archive:
        return archive.read("wikitext-2-raw/wiki.test.raw").decode()


@torch.inference_mode()
def score(model, hf, ids):
    """Return summed losses, KL divergence, and top-1 matches for one window."""
    cache = model.make_cache(ids.shape[1])
    ours = model.forward(ids, cache=cache)[0, :-1]
    theirs = hf(ids, use_cache=False).logits[0, :-1]
    totals = torch.zeros(4, dtype=torch.float64, device=ids.device)
    for a, b, target in zip(
        ours.split(CHUNK), theirs.split(CHUNK), ids[0, 1:].split(CHUNK)
    ):
        p, q = a.float().log_softmax(-1), b.float().log_softmax(-1)
        totals += torch.stack(
            [
                F.nll_loss(p, target, reduction="sum"),
                F.nll_loss(q, target, reduction="sum"),
                F.kl_div(p, q, reduction="sum", log_target=True),
                (a.argmax(-1) == b.argmax(-1)).sum(),
            ]
        )
    return totals


def main():
    parser = argparse.ArgumentParser(
        description="Compare nanoinfer's output quality with HF on WikiText-2."
    )
    parser.add_argument("--dtype", choices=DTYPES, help="nanoinfer precision")
    parser.add_argument("--window", type=int, default=2048, help="Tokens per window")
    parser.add_argument("--limit", type=int, help="Score only the first LIMIT windows")
    args = parser.parse_args()
    if args.window < 2 or (args.limit is not None and args.limit < 1):
        parser.error("Use windows of at least 2 tokens and a positive limit")
    try:
        # HF stays at the native precision so that every dtype has one reference.
        reference = resolve_dtype("cuda")
        dtype = resolve_dtype("cuda", args.dtype)
        model = Qwen2(dtype=dtype, ctx_size=args.window)
    except ValueError as exc:
        parser.error(str(exc))
    hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=reference).cuda().eval()

    tok = AutoTokenizer.from_pretrained(MODEL)
    ids = torch.tensor(tok.encode(load_text(), add_special_tokens=False))
    windows = ids[: len(ids) // args.window * args.window].view(-1, args.window)
    windows = windows[: args.limit]
    totals = sum(score(model, hf, window[None].cuda()) for window in windows)
    count = len(windows) * (args.window - 1)
    loss, hf_loss, kl, matches = (totals / count).tolist()

    print(
        f"{MODEL} | {torch.cuda.get_device_name()} | WikiText-2 test"
        f" | {len(windows)} windows of {args.window} tokens"
    )
    print(f"HF {reference} perplexity: {math.exp(hf_loss):.4f}")
    print(f"nanoinfer {dtype} perplexity: {math.exp(loss):.4f}")
    print(f"KL divergence from HF: {kl:.6f} nats per token")
    print(f"Top-1 agreement with HF: {matches:.2%}")


if __name__ == "__main__":
    main()
