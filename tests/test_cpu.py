import json

import pytest
import torch
from safetensors.torch import save_file

from tinyserve import model
from tinyserve.engine import generate, generate_stream, sample


def test_cuda_precision(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_75", "sm_80"])
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (6, 1))
    assert model.default_device() == "cpu"
    assert model.resolve_dtype("cpu") == torch.float32
    with pytest.raises(ValueError, match="unsupported"):
        model.resolve_dtype("cuda", "fp16")

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (7, 5))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation: False)
    assert model.resolve_dtype("cuda") == torch.float16
    with pytest.raises(ValueError, match="native BF16"):
        model.resolve_dtype("cuda", "bf16")

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 6))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation: True)
    assert model.resolve_dtype("cuda") == torch.bfloat16
    assert model.resolve_dtype("cuda", "fp16") == torch.float16
    assert model.resolve_dtype("cuda", "fp32") == torch.float32


def test_sample():
    logits = torch.tensor([[[9.0, 0.0, 1.0], [0.0, 3.0, 2.6]]])
    history = torch.tensor([[1, 1]])
    assert sample(logits, history, 1.1).tolist() == [[1]]
    assert sample(logits, history, 2.0).tolist() == [[2]]


def test_top_k_sampling(monkeypatch):
    logits = torch.tensor([[[0.0, 1.0, 2.0, 3.0]]])
    history = torch.tensor([[0]])

    assert sample(logits, history, 1.0, temperature=0.5, top_k=1).tolist() == [[3]]

    def pick_second(probs, num_samples):
        expected = torch.softmax(torch.tensor([[6.0, 4.0]]), dim=-1)
        torch.testing.assert_close(probs, expected)
        return torch.tensor([[1]])

    monkeypatch.setattr(torch, "multinomial", pick_second)
    token = sample(logits, history, 1.0, temperature=0.5, top_k=2)
    assert token.tolist() == [[2]]


class CountingModel:
    repetition_penalty = 1.0

    def make_cache(self, max_seq_len):
        return None

    def forward(self, ids, *, cache=None, last_token_only=False):
        assert last_token_only
        ids = ids[:, -1:]
        return torch.nn.functional.one_hot(ids + 1, num_classes=10).float()


@pytest.mark.parametrize("limit, expected", [(0, []), (2, [3, 4]), (6, [3, 4, 5])])
def test_generate(limit, expected):
    ids = torch.tensor([[1, 2]])
    out = generate(CountingModel(), ids, max_new_tokens=limit, eos_token_id=5)
    assert out.tolist() == [expected]
    stream = generate_stream(CountingModel(), ids, max_new_tokens=limit, eos_token_id=5)
    assert [token.item() for token in stream] == expected


def test_cancel_stream(tiny_model):
    ids = torch.tensor([[1, 2, 3]])
    stream = generate_stream(tiny_model, ids, 3, eos_token_id=-1)
    first = next(stream)
    stream.close()
    assert list(stream) == []
    assert torch.equal(first, generate(tiny_model, ids, 1, eos_token_id=-1))


@pytest.mark.parametrize("temperature, top_k", [(-1, 0), (float("nan"), 0), (1, -1)])
def test_invalid_sampling(temperature, top_k):
    with pytest.raises(ValueError, match="temperature|top_k"):
        generate(CountingModel(), torch.tensor([[1]]), 1, 5, temperature, top_k)


@pytest.fixture
def tiny_model(tmp_path):
    cfg = {
        "max_position_embeddings": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "hidden_size": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000,
    }
    rng = torch.Generator().manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, generator=rng) * 0.2

    weights = {
        "model.embed_tokens.weight": rand(32, 16),
        "model.norm.weight": torch.ones(16),
    }
    for i in range(cfg["num_hidden_layers"]):
        layer = f"model.layers.{i}."
        weights[layer + "input_layernorm.weight"] = torch.ones(16)
        weights[layer + "post_attention_layernorm.weight"] = torch.ones(16)
        for name, size in (("q", 16), ("k", 8), ("v", 8)):
            weights[layer + f"self_attn.{name}_proj.weight"] = rand(size, 16)
            weights[layer + f"self_attn.{name}_proj.bias"] = rand(size)
        weights[layer + "self_attn.o_proj.weight"] = rand(16, 16)
        weights[layer + "mlp.gate_proj.weight"] = rand(32, 16)
        weights[layer + "mlp.up_proj.weight"] = rand(32, 16)
        weights[layer + "mlp.down_proj.weight"] = rand(16, 32)

    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "generation_config.json").write_text('{"repetition_penalty": 1.1}')
    save_file(weights, tmp_path / "model.safetensors")
    return model.Qwen2(dtype=torch.float32, device="cpu", model_path=tmp_path, ctx_size=5)


def test_fp16_decode(tiny_model, tmp_path):
    half = model.Qwen2(device="cpu", dtype=torch.float16, model_path=tmp_path, ctx_size=5)
    ids = torch.tensor([[3, 1, 4]])
    cache = half.make_cache(3)
    assert all(w.dtype == torch.float16 for w in half.w.values())
    assert cache.k.dtype == cache.v.dtype == torch.float16
    half.forward(ids[:, :2], cache=cache)
    logits = half.forward(ids[:, 2:], cache=cache)
    assert logits.dtype == torch.float16
    assert torch.isfinite(logits).all()
    expected = tiny_model.forward(ids, last_token_only=True)
    torch.testing.assert_close(logits.float(), expected, atol=0.005, rtol=0.005)


@pytest.mark.parametrize("last_token_only", [False, True])
def test_cached_decode(tiny_model, last_token_only):
    ids = torch.tensor([[3, 1, 4, 1, 5]])
    cache = tiny_model.make_cache(ids.shape[1])
    expected = tiny_model.forward(ids)
    prefill = tiny_model.forward(ids[:, :3], cache=cache, last_token_only=last_token_only)
    expected_prefill = expected[:, 2:3] if last_token_only else expected[:, :3]
    torch.testing.assert_close(prefill, expected_prefill)
    assert cache.length == 3

    for i in (3, 4):
        keys = cache.k[:, :, :, :i].clone()
        values = cache.v[:, :, :, :i].clone()
        logits = tiny_model.forward(ids[:, i : i + 1], cache=cache)
        torch.testing.assert_close(logits[:, 0], expected[:, i])
        assert cache.length == i + 1
        assert torch.equal(cache.k[:, :, :, :i], keys)
        assert torch.equal(cache.v[:, :, :, :i], values)

    with pytest.raises(ValueError, match="capacity exceeded"):
        tiny_model.forward(ids[:, :1], cache=cache)
    assert cache.length == ids.shape[1]


def test_independent_caches(tiny_model):
    first = tiny_model.make_cache(3)
    second = tiny_model.make_cache(3)
    ids = torch.tensor([[1, 2, 3]])
    tiny_model.forward(ids[:, :2], cache=first)
    tiny_model.forward(torch.tensor([[4]]), cache=second)
    logits = tiny_model.forward(ids[:, 2:], cache=first)
    torch.testing.assert_close(logits[:, 0], tiny_model.forward(ids)[:, -1])
    assert second.length == 1


@pytest.mark.parametrize("ctx_size", [0, 17])
def test_invalid_context_size(tmp_path, ctx_size):
    (tmp_path / "config.json").write_text('{"max_position_embeddings": 16}')
    with pytest.raises(ValueError, match="between 1 and 16"):
        model.Qwen2(model_path=tmp_path, ctx_size=ctx_size)


def test_generation_limits(tiny_model):
    assert tiny_model.cos.shape[0] == tiny_model.sin.shape[0] == 5
    ids = torch.tensor([[1, 2, 3]])
    with pytest.raises(ValueError, match="exceeds"):
        generate(tiny_model, ids, 4, eos_token_id=-1)

    prefix = ids
    for _ in range(3):
        token = sample(
            tiny_model.forward(prefix), prefix, tiny_model.repetition_penalty
        )
        prefix = torch.cat([prefix, token], dim=1)
    out = generate(tiny_model, ids, 3, eos_token_id=-1)
    assert torch.equal(out, prefix[:, ids.shape[1] :])
