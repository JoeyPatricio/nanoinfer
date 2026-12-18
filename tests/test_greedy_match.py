import json
from pathlib import Path

import pytest
import torch

from nanoinfer.engine import generate

HERE = Path(__file__).parent
PROMPTS = json.loads((HERE / "prompts.json").read_text())
GOLDEN = json.loads((HERE / "golden.json").read_text())


@pytest.fixture(scope="module")
def model_and_tokenizer():
    from nanoinfer.model import Qwen2, default_device

    if default_device() != "cuda" or not torch.cuda.is_bf16_supported(
        including_emulation=False
    ):
        pytest.skip("Qwen golden outputs require BF16 CUDA")

    from transformers import AutoTokenizer

    from nanoinfer.weights import MODEL

    return Qwen2(), AutoTokenizer.from_pretrained(MODEL)


@pytest.mark.parametrize("index", range(len(PROMPTS)))
def test_greedy_match(model_and_tokenizer, index):
    model, tok = model_and_tokenizer
    enc = tok.apply_chat_template(
        [{"role": "user", "content": PROMPTS[index]}],
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    out = generate(model, enc["input_ids"].cuda(), 64, tok.eos_token_id)
    expected = GOLDEN[str(index)]
    assert out[0].tolist() == expected, PROMPTS[index]
