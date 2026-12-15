import pytest, torch
from transformers import AutoModelForCausalLM
from tinyserve.model import Qwen2, rms_norm
from tinyserve.weights import MODEL


@pytest.fixture(scope="module")
def models():
    hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()  # CPU
    ours = Qwen2(dtype=torch.float32)  # GPU
    return hf, ours


def rel_err(a, b):
    return ((a.cpu() - b).norm() / b.norm()).item()


@torch.inference_mode()
def test_rms_norm(models):
    hf, ours = models
    x = torch.randn(1, 7, 1536)
    ref = hf.model.layers[0].input_layernorm(x)
    out = rms_norm(x.cuda(), ours.p(0, "input_layernorm.weight"), ours.eps)
    print(f"rms_norm rel err: {rel_err(out, ref):.2e}")
    assert rel_err(out, ref) < 1e-5


@torch.inference_mode()
def test_mlp(models):
    hf, ours = models
    x = torch.randn(1, 7, 1536)
    ref = hf.model.layers[0].mlp(x)
    out = ours.mlp(x.cuda(), 0)
    print(f"mlp rel err: {rel_err(out, ref):.2e}")
    assert rel_err(out, ref) < 1e-4
