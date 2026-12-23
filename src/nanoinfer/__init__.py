def main() -> None:
    import argparse
    import os
    import sys
    from contextlib import closing
    from pathlib import Path
    from time import perf_counter

    from huggingface_hub.utils import disable_progress_bars
    from transformers import AutoTokenizer, TextStreamer

    from nanoinfer.engine import generate_stream, validate_sampling
    from nanoinfer.model import (
        DEFAULT_CTX_SIZE,
        DTYPES,
        Qwen2,
        default_device,
        resolve_dtype,
    )
    from nanoinfer.weights import MODEL, model_dir

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        nargs="?",
        choices=("serve",),
        help="Serve an OpenAI-compatible API instead of the terminal chat",
    )
    parser.add_argument("--host", default="127.0.0.1", help="API address")
    parser.add_argument("--port", type=int, default=8000, help="API port")
    parser.add_argument(
        "--max-batch",
        type=int,
        default=8,
        help="Requests the API runs at once (default: %(default)s)",
    )
    parser.add_argument(
        "--pages",
        type=int,
        help="16-token KV cache pages the API shares between requests"
        " (default: enough for every request to fill the context)",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--dtype", choices=DTYPES)
    parser.add_argument(
        "--triton-prefill",
        action="store_true",
        help="Use Triton FlashAttention for unpadded causal prefill",
    )
    parser.add_argument(
        "--triton-decode",
        action="store_true",
        help="Use Triton PagedAttention for server decode",
    )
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
    if args.triton_decode and args.command != "serve":
        parser.error("--triton-decode requires serve")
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
            triton_prefill=args.triton_prefill,
            triton_decode=args.triton_decode,
        )
    except ValueError as exc:
        parser.error(str(exc))

    name = path.resolve().name if args.model else MODEL.split("/")[-1]
    if args.command == "serve":
        from threading import Thread

        from nanoinfer.scheduler import Scheduler
        from nanoinfer.server import Server

        if args.max_batch < 1:
            parser.error("--max-batch must be at least 1")
        try:
            scheduler = Scheduler(model, tok.eos_token_id, args.max_batch, args.pages)
        except ValueError as exc:
            parser.error(str(exc))
        address = (args.host, args.port)
        with Server(address, scheduler, tok, name, args.temperature, args.top_k) as server:
            Thread(target=server.serve_forever, daemon=True).start()
            print(f"Serving {name} at http://{args.host}:{args.port}/v1", flush=True)
            try:
                scheduler.run()
            except KeyboardInterrupt:
                print()
        return

    interactive = sys.stdin.isatty() and sys.stdout.isatty()
    color = interactive and "NO_COLOR" not in os.environ and os.getenv("TERM") != "dumb"
    prompt_text = ">>> " if interactive else ""
    if interactive:
        import readline  # Enable line editing and in-session history.

        if color:
            prompt_text = "\001\033[32m\002>>>\001\033[0m\002 "
        precision = next(key for key, value in DTYPES.items() if value == dtype)
        print("nanoinfer")
        print(f"{name} {device.upper()} {precision.upper()} {args.ctx_size} ctx\n")

    while True:
        try:
            prompt = input(prompt_text)
        except KeyboardInterrupt:
            print()
            continue
        except EOFError:
            if interactive:
                print()
            break
        if not prompt.strip():
            continue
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
            print(
                f"Prompt has {prompt_len} tokens, exceeding --ctx-size {args.ctx_size}.",
                file=sys.stderr,
            )
            continue
        streamer = TextStreamer(tok, skip_special_tokens=True)
        stream = generate_stream(
            model,
            enc["input_ids"].to(device),
            max_new_tokens=min(256, args.ctx_size - prompt_len + 1),
            eos_token_id=tok.eos_token_id,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        if interactive:
            print()
        start = perf_counter()
        try:
            with closing(stream):
                for count, token in enumerate(stream, 1):
                    token = token.cpu()
                    last = perf_counter()
                    if count == 1:
                        first = last
                    streamer.put(token)
        except KeyboardInterrupt:
            streamer.end()
            print("Generation cancelled.\n", file=sys.stderr)
            continue
        streamer.end()
        if interactive:
            stats = "1 token" if count == 1 else f"{count} tokens"
            if count > 1:
                stats += f" · {(count - 1) / (last - first):.1f} tok/s"
            stats += f" · {(first - start) * 1000:.0f} ms TTFT"
            line = f"[{stats}]"
            if color:
                line = f"\033[2m{line}\033[0m"
            print(f"\n{line}\n")
