import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tinyserve.model import Qwen2, default_device
from tinyserve.weights import MODEL


def test_layer0_matches_hf():
    tok = AutoTokenizer.from_pretrained(MODEL)
    ids = tok("The quick brown fox jumps over the lazy dog", return_tensors="pt")["input_ids"]

    # HF reference in fp32 on CPU, so the two fp32 copies don't both need VRAM
    hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    captured = {}
    hook = hf.model.layers[0].register_forward_hook(
        lambda mod, args, out: captured.__setitem__("out", out[0] if isinstance(out, tuple) else out))
    with torch.inference_mode():
        hf(ids)
    hook.remove()
    ref = captured["out"]
    del hf

    device = default_device()
    ours = Qwen2(dtype=torch.float32, device=device)
    with torch.inference_mode():
        ids = ids.to(device)
        x = ours.w["model.embed_tokens.weight"][ids]
        y = ours.layer(x, 0, torch.arange(ids.shape[1], device=device)).cpu()

    rel = ((y - ref).norm() / ref.norm()).item()
    print(f"layer 0 relative error: {rel:.2e}")
    assert rel < 1e-4
