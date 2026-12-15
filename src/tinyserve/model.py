import torch
import torch.nn.functional as F
from tinyserve.weights import load_config, load_weights


def rms_norm(x, weight, eps):
    dtype = x.dtype
    x = x.float()
    var = x.pow(2).mean(dim=-1, keepdim=True)  # (B, T, 1)
    x = x * torch.rsqrt(var + eps)
    return weight * x.to(dtype)


def rope_cache(head_dim, theta, max_pos, device):
    # TODO: return (cos, sin), each shaped (max_pos, head_dim)
    return None, None  # TODO


def apply_rope(x, cos, sin, positions):
    # x: (B, H, T, D); positions: (T,)
    # TODO: rotate-half style
    ...


class Qwen2:
    def __init__(self, dtype=torch.bfloat16, device="cuda"):
        c = self.cfg = load_config()
        self.w = {
            k: v.to(device=device, dtype=dtype) for k, v in load_weights(device).items()
        }
        self.n_layers = c["num_hidden_layers"]
        self.n_heads = c["num_attention_heads"]
        self.n_kv = c["num_key_value_heads"]
        self.head_dim = c["hidden_size"] // self.n_heads
        self.eps = c["rms_norm_eps"]
        self.cos, self.sin = rope_cache(self.head_dim, c["rope_theta"], 4096, device)

    def p(self, i, name):
        return self.w[f"model.layers.{i}.{name}"]

    def attention(self, x, i, positions):
        # TODO: q/k/v proj (with bias) -> reshape to (B, H, T, D) -> RoPE on q,k
        #       -> SDPA(causal, enable_gqa=True) -> back to (B, T, hidden) -> o_proj
        ...

    def mlp(self, x, i):
        gate = F.linear(x, self.p(i, "mlp.gate_proj.weight"))
        up = F.linear(x, self.p(i, "mlp.up_proj.weight"))
        return F.linear(F.silu(gate) * up, self.p(i, "mlp.down_proj.weight"))

    def layer(self, x, i, positions):
        # TODO: two pre-norm residual blocks
        ...

    def forward(self, ids):
        # TODO: embed -> 28 layers -> final norm -> tied lm_head
        ...
