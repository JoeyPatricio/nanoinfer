import pytest, torch
from transformers import AutoModelForCausalLM
from nanoinfer.model import Qwen2, default_device, rms_norm
from nanoinfer.weights import MODEL
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
from nanoinfer.model import apply_rope

DEVICE = default_device()


@pytest.fixture(scope="module")
def models():
    hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()  # CPU
    ours = Qwen2(dtype=torch.float32, device=DEVICE)
    return hf, ours


def rel_err(a, b):
    return ((a.cpu() - b).norm() / b.norm()).item()


@torch.inference_mode()
def test_rms_norm(models):
    hf, ours = models
    x = torch.randn(1, 7, 1536)
    ref = hf.model.layers[0].input_layernorm(x)
    out = rms_norm(x.to(DEVICE), ours.p(0, "input_layernorm.weight"), ours.eps)
    print(f"rms_norm rel err: {rel_err(out, ref):.2e}")
    assert rel_err(out, ref) < 1e-5


@torch.inference_mode()
def test_mlp(models):
    hf, ours = models
    x = torch.randn(1, 7, 1536)
    ref = hf.model.layers[0].mlp(x)
    out = ours.mlp(x.to(DEVICE), 0)
    print(f"mlp rel err: {rel_err(out, ref):.2e}")
    assert rel_err(out, ref) < 1e-4


@torch.inference_mode()
def test_rope(models):
    hf, ours = models
    T = 9
    q = torch.randn(1, 12, T, 128)
    k = torch.randn(1, 2, T, 128)
    pos = torch.arange(100, 100 + T)  # offset start, like decode mid-sequence
    cos, sin = hf.model.rotary_emb(q, pos[None])
    ref_q, ref_k = apply_rotary_pos_emb(q, k, cos, sin)
    out_q = apply_rope(q.to(DEVICE), ours.cos, ours.sin, pos.to(DEVICE))
    out_k = apply_rope(k.to(DEVICE), ours.cos, ours.sin, pos.to(DEVICE))
    print(
        f"rope rel err q: {rel_err(out_q, ref_q):.2e}  k: {rel_err(out_k, ref_k):.2e}"
    )
    assert rel_err(out_q, ref_q) < 1e-5
    assert rel_err(out_k, ref_k) < 1e-5


@torch.inference_mode()
def test_attention(models):
    hf, ours = models
    T = 9
    x = torch.randn(1, T, 1536)
    pos = torch.arange(T)
    cos, sin = hf.model.rotary_emb(x, pos[None])
    ref, _ = hf.model.layers[0].self_attn(
        x, position_embeddings=(cos, sin), attention_mask=None
    )
    out = ours.attention(x.to(DEVICE), 0, pos.to(DEVICE))
    print(f"attention rel err: {rel_err(out, ref):.2e}")
    assert rel_err(out, ref) < 1e-4


@torch.inference_mode()
def test_layer(models):
    hf, ours = models
    T = 9
    x = torch.randn(1, T, 1536)
    pos = torch.arange(T)
    cos, sin = hf.model.rotary_emb(x, pos[None])
    ref = hf.model.layers[0](x, position_embeddings=(cos, sin), attention_mask=None)
    ref = ref[0] if isinstance(ref, tuple) else ref
    out = ours.layer(x.to(DEVICE), 0, pos.to(DEVICE))
    print(f"layer rel err: {rel_err(out, ref):.2e}")
    assert rel_err(out, ref) < 1e-4


@torch.inference_mode()
def test_forward(models):
    hf, ours = models
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    ids = tok("The capital of France is", return_tensors="pt")["input_ids"]

    ref = hf(ids).logits  # (1, T, 151936)
    ids = ids.to(DEVICE)
    out = ours.forward(ids)
    print(f"logits rel err: {rel_err(out, ref):.2e}")
    assert rel_err(out, ref) < 1e-3

    cache = ours.make_cache(ids.shape[1])
    ours.forward(ids[:, :-2], cache=cache)
    for i in (-2, -1):
        decoded = ours.forward(ids[:, i, None], cache=cache)
        assert rel_err(decoded[:, 0], ref[:, i]) < 1e-3

    # does it predict the same next token?
    print(
        "HF next:",
        tok.decode(ref[0, -1].argmax()),
        "| ours:",
        tok.decode(out[0, -1].argmax().cpu()),
    )
    assert ref[0, -1].argmax() == out[0, -1].argmax().cpu()
