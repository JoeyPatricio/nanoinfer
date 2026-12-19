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
        self, k: torch.Tensor, v: torch.Tensor, pad: torch.Tensor | None = None
    ) -> None:
        self.k = k  # (layers, B, n_kv, capacity, head_dim)
        self.v = v
        self.pad = pad  # Left padding per row: (B,)
        self.start = self.length = 0

    def prepare(self, T: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.length and T != 1:
            raise ValueError("Cached decoding expects one token after prefill")
        if self.length + T > self.k.shape[3]:
            raise ValueError("KV cache capacity exceeded")
        self.start, self.length = self.length, self.length + T
        positions = torch.arange(self.start, self.length, device=self.k.device)
        if self.pad is None:
            return positions, None
        mask = padding_mask(self.pad, self.start, T)
        return (positions - self.pad[:, None]).clamp(min=0), mask

    def update(
        self, i: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.k[i, :, :, self.start : self.length] = k
        self.v[i, :, :, self.start : self.length] = v
        return self.k[i, :, :, : self.length], self.v[i, :, :, : self.length]


class SlotCache:
    """One row per running request. Each row has its own length."""

    def __init__(self, k: torch.Tensor, v: torch.Tensor) -> None:
        self.k = k
        self.v = v
        self.lengths = torch.zeros(k.shape[1], dtype=torch.long, device=k.device)

    def slot(self, i: int) -> KVCache:
        return KVCache(self.k[:, i : i + 1], self.v[:, i : i + 1])

    def prepare(self, T: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        self.rows = torch.arange(len(self.lengths), device=self.k.device)
        self.end = int(self.lengths.max()) + 1
        positions = self.lengths[:, None]
        if len(self.lengths) == 1:
            return positions, None
        cols = torch.arange(self.end, device=self.k.device)
        return positions, (cols <= positions)[:, None, None]  # (B, 1, 1, end)

    def update(
        self, i: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.k[i, self.rows, :, self.lengths] = k[:, :, 0]
        self.v[i, self.rows, :, self.lengths] = v[:, :, 0]
        B = len(self.lengths)
        return self.k[i, :B, :, : self.end], self.v[i, :B, :, : self.end]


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
        batch = 1 if pad is None else pad.shape[0]
        return KVCache(*self.allocate(batch, max_seq_len), pad)

    def make_slots(self, slots: int) -> SlotCache:
        return SlotCache(*self.allocate(slots, self.cos.shape[0]))

    def allocate(self, batch: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (self.n_layers, batch, self.n_kv, length, self.head_dim)
        weight = self.w["model.embed_tokens.weight"]
        return weight.new_empty(shape), weight.new_empty(shape)

    def p(self, i: int, name: str) -> torch.Tensor:
        return self.w[f"model.layers.{i}.{name}"]

    def attention(
        self,
        x: torch.Tensor,
        i: int,
        positions: torch.Tensor,
        cache: KVCache | SlotCache | None = None,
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
            k, v = cache.update(i, k, v)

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
        cache: KVCache | SlotCache | None = None,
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
        *,
        cache: KVCache | SlotCache | None = None,
        last_token_only: bool = False,
    ) -> torch.Tensor:
        T = ids.shape[1]
        if cache is None:
            positions, mask = torch.arange(T, device=ids.device), None
        else:
            positions, mask = cache.prepare(T)

        x = self.w["model.embed_tokens.weight"][ids]  # (B, T, 1536)
        for i in range(self.n_layers):
            x = self.layer(x, i, positions, cache, mask)  # (B, T, 1536)
        if last_token_only:
            x = x[:, -1:, :]
        x = rms_norm(x, self.w["model.norm.weight"], self.eps)
        return F.linear(x, self.w["model.embed_tokens.weight"])
