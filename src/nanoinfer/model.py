import warnings
from pathlib import Path

import torch
import torch.nn.functional as F

from nanoinfer.weights import load_config, load_generation_config, load_weights

DEFAULT_CTX_SIZE = 4096
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def default_device() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    # CUDA can see GPUs that this PyTorch build has no kernels for.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Found GPU\d+ .* which is of compute capability"
            r"|\s*.* with CUDA capability sm_\d+ is not compatible with the current PyTorch",
            category=UserWarning,
            module=r"torch\.cuda$",
        )
        major, minor = torch.cuda.get_device_capability()
    archs = torch.cuda.get_arch_list()
    if any(f"sm_{major}{m}" in archs for m in range(minor + 1)):
        return "cuda"
    return "cpu"


def resolve_dtype(device: str, dtype: str | None = None) -> torch.dtype:
    if dtype is not None and dtype not in DTYPES:
        raise ValueError(f"Unknown dtype: {dtype}")
    if device == "cpu":
        return DTYPES[dtype] if dtype else torch.float32
    if default_device() != "cuda":
        raise ValueError("CUDA is unavailable or unsupported by this PyTorch build")
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if dtype == "bf16" and not bf16:
        raise ValueError("This GPU lacks native BF16 support. Use --dtype fp16.")
    if dtype is not None:
        return DTYPES[dtype]
    return torch.bfloat16 if bf16 else torch.float16


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    x = x.float()
    var = x.pow(2).mean(dim=-1, keepdim=True)  # (B, T, 1)
    x = x * torch.rsqrt(var + eps)
    return weight * x.to(dtype)


def rope_cache(
    head_dim: int, theta: float, max_pos: int, device: str | torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    # one frequency per pair: (64,)
    inv_freq = 1.0 / (
        theta
        ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    pos = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(
        pos, inv_freq
    )  # (max_pos, 64): angle for each position and pair
    emb = torch.cat(
        [freqs, freqs], dim=-1
    )  # (max_pos, 128): dims j and j+64 share an angle
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)  # first 64 dims, last 64 dims
    return torch.cat([-x2, x1], dim=-1)


def padding_mask(pad: torch.Tensor, start: int, T: int) -> torch.Tensor:
    cols = torch.arange(start + T, device=pad.device)
    rows = cols[start:, None]
    real = cols >= pad[:, None, None]
    # Padding attends to itself because a fully masked row can softmax to NaN.
    return ((cols <= rows) & real | (cols == rows))[:, None]  # (B, 1, T, start + T)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    # x: (B, H, T, 128); positions: (T,) or (B, T)
    c = cos[positions].unsqueeze(-3).to(x.dtype)  # (1 or B, 1, T, 128)
    s = sin[positions].unsqueeze(-3).to(x.dtype)
    return x * c + rotate_half(x) * s


class KVCache:
    def __init__(
        self, model: "Qwen2", max_seq_len: int, pad: torch.Tensor | None = None
    ) -> None:
        batch = 1 if pad is None else pad.shape[0]
        shape = (model.n_layers, batch, model.n_kv, max_seq_len, model.head_dim)
        weight = model.w["model.embed_tokens.weight"]
        self.k = weight.new_empty(shape)
        self.v = weight.new_empty(shape)
        self.length = 0
        self.pad = pad  # Left padding per row: (B,)


class Qwen2:
    def __init__(
        self,
        dtype: torch.dtype | None = None,
        device: str = "cuda",
        model_path: Path | None = None,
        ctx_size: int = DEFAULT_CTX_SIZE,
    ) -> None:
        c = self.cfg = load_config(model_path)
        if not 1 <= ctx_size <= c["max_position_embeddings"]:
            raise ValueError(
                f"Context size must be between 1 and {c['max_position_embeddings']}"
            )
        if dtype is None:
            dtype = resolve_dtype(device)
        self.repetition_penalty = load_generation_config(model_path)["repetition_penalty"]
        self.w = {
            k: v.to(device=device, dtype=dtype)
            for k, v in load_weights("cpu", model_path).items()
        }
        self.n_layers = c["num_hidden_layers"]
        self.n_heads = c["num_attention_heads"]
        self.n_kv = c["num_key_value_heads"]
        self.head_dim = c["hidden_size"] // self.n_heads
        self.eps = c["rms_norm_eps"]
        self.cos, self.sin = rope_cache(self.head_dim, c["rope_theta"], ctx_size, device)

    def make_cache(self, max_seq_len: int, pad: torch.Tensor | None = None) -> KVCache:
        if max_seq_len > self.cos.shape[0]:
            raise ValueError(f"Requested sequence exceeds {self.cos.shape[0]} positions")
        return KVCache(self, max_seq_len, pad)

    def p(self, i: int, name: str) -> torch.Tensor:
        return self.w[f"model.layers.{i}.{name}"]

    def attention(
        self,
        x: torch.Tensor,
        i: int,
        positions: torch.Tensor,
        cache: KVCache | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query = F.linear(
            x, self.p(i, "self_attn.q_proj.weight"), self.p(i, "self_attn.q_proj.bias")
        )
        key = F.linear(
            x, self.p(i, "self_attn.k_proj.weight"), self.p(i, "self_attn.k_proj.bias")
        )
        value = F.linear(
            x, self.p(i, "self_attn.v_proj.weight"), self.p(i, "self_attn.v_proj.bias")
        )
        B, T, _ = x.shape
        q = query.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = key.view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        v = value.view(B, T, self.n_kv, self.head_dim).transpose(1, 2)

        q = apply_rope(q, self.cos, self.sin, positions)
        k = apply_rope(k, self.cos, self.sin, positions)

        if cache is not None:
            start = cache.length
            end = start + T
            cache.k[i, :, :, start:end, :] = k
            cache.v[i, :, :, start:end, :] = v
            k = cache.k[i, :, :, :end, :]
            v = cache.v[i, :, :, :end, :]

        o = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=mask is None and T > 1, enable_gqa=True
        )
        o = o.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim)
        return F.linear(o, self.p(i, "self_attn.o_proj.weight"))

    def mlp(self, x: torch.Tensor, i: int) -> torch.Tensor:
        gate = F.linear(x, self.p(i, "mlp.gate_proj.weight"))
        up = F.linear(x, self.p(i, "mlp.up_proj.weight"))
        return F.linear(F.silu(gate) * up, self.p(i, "mlp.down_proj.weight"))

    def layer(
        self,
        x: torch.Tensor,
        i: int,
        positions: torch.Tensor,
        cache: KVCache | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # attention block
        a = rms_norm(x, self.p(i, "input_layernorm.weight"), self.eps)
        h = x + self.attention(a, i, positions, cache, mask)

        # MLP block
        m = rms_norm(h, self.p(i, "post_attention_layernorm.weight"), self.eps)
        return h + self.mlp(m, i)

    def forward(
        self,
        ids: torch.Tensor,
        positions: torch.Tensor | None = None,
        *,
        cache: KVCache | None = None,
        last_token_only: bool = False,
    ) -> torch.Tensor:
        T = ids.shape[1]
        start = cache.length if cache is not None else 0
        if cache is not None:
            if start and T != 1:
                raise ValueError("Cached decoding expects one token after prefill")
            if start + T > cache.k.shape[3]:
                raise ValueError("KV cache capacity exceeded")
        if positions is None:
            positions = torch.arange(start, start + T, device=ids.device)
        mask = None
        if cache is not None and cache.pad is not None:
            mask = padding_mask(cache.pad, start, T)
            positions = (positions - cache.pad[:, None]).clamp(min=0)

        x = self.w["model.embed_tokens.weight"][ids]  # (B, T, 1536)
        for i in range(self.n_layers):
            x = self.layer(x, i, positions, cache, mask)  # (B, T, 1536)
        if cache is not None:
            cache.length += T
        if last_token_only:
            x = x[:, -1:, :]
        x = rms_norm(x, self.w["model.norm.weight"], self.eps)
        return F.linear(x, self.w["model.embed_tokens.weight"])
