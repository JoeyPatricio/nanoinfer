def main() -> None:
    import argparse
    from pathlib import Path

    import torch
    from huggingface_hub.utils import disable_progress_bars
    from transformers import AutoTokenizer

    from tinyserve.engine import generate
    from tinyserve.model import Qwen2, default_device
    from tinyserve.weights import model_dir

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, help="Local Qwen2 model directory")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        help="Default to CUDA with native BF16 support, otherwise CPU",
    )
    args = parser.parse_args()
    device = args.device
    if device is None:
        device = default_device()
    elif device == "cuda" and default_device() != "cuda":
        parser.error("CUDA requires a GPU with native BF16 support. Use --device cpu.")

    disable_progress_bars()
    try:
        path = model_dir(args.model)
    except NotADirectoryError as exc:
        parser.error(f"Expected a model directory: {exc}")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = Qwen2(
        device=device,
        dtype=torch.float32 if device == "cpu" else torch.bfloat16,
        model_path=path,
    )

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
        out = generate(
            model,
            enc["input_ids"].to(device),
            max_new_tokens=256,
            eos_token_id=tok.eos_token_id,
        )
        print(tok.decode(out[0], skip_special_tokens=True))
