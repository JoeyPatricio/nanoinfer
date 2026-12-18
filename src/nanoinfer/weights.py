# src/nanoinfer/weights.py
import json
from functools import cache
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


@cache
def _default_model_dir() -> Path:
    return Path(snapshot_download(MODEL))


def model_dir(path: Path | None = None) -> Path:
    if path is None:
        return _default_model_dir()
    if not path.is_dir():
        raise NotADirectoryError(path)
    return path


def load_config(path: Path | None = None) -> dict[str, Any]:
    return json.loads((model_dir(path) / "config.json").read_text())


def load_generation_config(path: Path | None = None) -> dict[str, Any]:
    return json.loads((model_dir(path) / "generation_config.json").read_text())


def load_weights(
    device: str = "cuda", path: Path | None = None
) -> dict[str, torch.Tensor]:
    return load_file(str(model_dir(path) / "model.safetensors"), device=device)


if __name__ == "__main__":
    cfg = load_config()
    for k in ["hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
              "intermediate_size", "vocab_size", "rope_theta", "rms_norm_eps", "tie_word_embeddings"]:
        print(f"{k:24s} {cfg.get(k)}")
    w = load_weights("cpu")
    for name, t in sorted(w.items()):
        if ".layers." in name and ".layers.0." not in name:
            continue  # only show layer 0; the other 27 are identical
        print(f"{name:60s} {tuple(t.shape)} {t.dtype}")
