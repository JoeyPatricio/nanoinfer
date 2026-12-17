def main() -> None:
    import argparse
    from pathlib import Path

    from huggingface_hub.utils import disable_progress_bars
    from transformers import AutoTokenizer

    from tinyserve.engine import generate, validate_sampling
    from tinyserve.model import (
        DEFAULT_CTX_SIZE,
        DTYPES,
        Qwen2,
        default_device,
        resolve_dtype,
    )
    from tinyserve.weights import model_dir

    parser = argparse.ArgumentParser()
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--dtype", choices=DTYPES)
    parser.add_argument(
        "--ctx-size",
        type=int,
        default=DEFAULT_CTX_SIZE,
        help="Maximum sequence positions (default: %(default)s)",
    )
    parser.add_argument("--model", type=Path, help="Local Qwen2 model directory")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        help="Default to CUDA when supported, otherwise CPU",
    )
    args = parser.parse_args()
    device = args.device or default_device()
    try:
        validate_sampling(args.temperature, args.top_k)
        dtype = resolve_dtype(device, args.dtype)
    except ValueError as exc:
        parser.error(str(exc))

    disable_progress_bars()
    try:
        path = model_dir(args.model)
    except NotADirectoryError as exc:
        parser.error(f"Expected a model directory: {exc}")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    try:
        model = Qwen2(
            device=device,
            dtype=dtype,
            model_path=path,
            ctx_size=args.ctx_size,
        )
    except ValueError as exc:
        parser.error(str(exc))

    while True:
        prompt = input(">>> ")
        if prompt == "exit":
            break

        enc = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        prompt_len = enc["input_ids"].shape[1]
        if prompt_len > args.ctx_size:
            print(f"Prompt has {prompt_len} tokens, exceeding --ctx-size {args.ctx_size}.")
            continue
        out = generate(
            model,
            enc["input_ids"].to(device),
            max_new_tokens=min(256, args.ctx_size - prompt_len + 1),
            eos_token_id=tok.eos_token_id,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print(tok.decode(out[0], skip_special_tokens=True))
