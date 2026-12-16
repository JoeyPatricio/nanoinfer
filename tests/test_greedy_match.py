import json
from pathlib import Path

import pytest
import torch

from tinyserve.engine import generate, greedy_step

HERE = Path(__file__).parent
PROMPTS = json.loads((HERE / "prompts.json").read_text())
GOLDEN = json.loads((HERE / "golden.json").read_text())


def test_greedy_step():
    logits = torch.tensor([[[9.0, 0.0, 1.0], [0.0, 3.0, 2.6]]])
    history = torch.tensor([[1, 1]])
    assert greedy_step(logits, history, 1.1).tolist() == [[1]]
    assert greedy_step(logits, history, 2.0).tolist() == [[2]]


class CountingModel:
    repetition_penalty = 1.0

    def make_cache(self, max_seq_len):
        return None

    def forward(self, ids, *, cache=None):
        return torch.nn.functional.one_hot(ids + 1, num_classes=10).float()


@pytest.mark.parametrize("limit, expected", [(0, []), (2, [3, 4]), (6, [3, 4, 5])])
def test_generate(limit, expected):
    ids = torch.tensor([[1, 2]])
    out = generate(CountingModel(), ids, max_new_tokens=limit, eos_token_id=5)
    assert out.tolist() == [expected]


@pytest.fixture(scope="module")
def model_and_tokenizer():
    from tinyserve.model import Qwen2, default_device

    if default_device() != "cuda":
        pytest.skip("Qwen golden outputs require BF16 CUDA")

    from transformers import AutoTokenizer

    from tinyserve.weights import MODEL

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
