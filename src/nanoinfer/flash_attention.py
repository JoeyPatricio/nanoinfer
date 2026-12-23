import torch
import triton
import triton.language as tl


# Keep this kernel opt-in (--triton-prefill) for benchmarking and tuning.
# PyTorch SDPA was faster at every tested length above 32 tokens on the RTX 3060.
# See docs/BENCHMARKS.md for the comparison.
@triton.jit
def _flash_attention(
    Q,
    K,
    V,
    O,
    T,
    scale,
    stride_qb,
    stride_qh,
    stride_qt,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kt,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vt,
    stride_vd,
    stride_ob,
    stride_oh,
    stride_ot,
    stride_od,
    N_HEADS: tl.constexpr,
    N_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    pid_m = tl.program_id(0)
    q_head = tl.program_id(1)
    batch = tl.program_id(2)
    group_size = N_HEADS // N_KV
    kv_head = q_head // group_size
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, HEAD_DIM)
    q_base = batch * stride_qb + q_head * stride_qh
    k_base = batch * stride_kb + kv_head * stride_kh
    v_base = batch * stride_vb + kv_head * stride_vh
    q_offsets = q_base + rows[:, None] * stride_qt + dims[None, :] * stride_qd
    q = tl.load(Q + q_offsets, mask=rows[:, None] < T, other=0.0)
    running_max = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    running_sum = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)
    # Later key tiles are entirely above the causal diagonal.
    for start in range(0, (pid_m + 1) * BLOCK_M, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        k_offsets = k_base + cols[:, None] * stride_kt + dims[None, :] * stride_kd
        v_offsets = v_base + cols[:, None] * stride_vt + dims[None, :] * stride_vd
        if ALIGNED:
            k = tl.load(K + k_offsets)
            v = tl.load(V + v_offsets)
        else:
            k = tl.load(K + k_offsets, mask=cols[:, None] < T, other=0.0)
            v = tl.load(V + v_offsets, mask=cols[:, None] < T, other=0.0)
        scores = tl.dot(q, tl.trans(k)) * scale
        if start >= pid_m * BLOCK_M:
            causal = rows[:, None] >= cols[None, :]
            scores = tl.where(causal, scores, float("-inf"))
        tile_max = tl.max(scores, axis=1)
        new_max = tl.maximum(running_max, tile_max)
        alpha = tl.exp2(running_max - new_max)
        p = tl.exp2(scores - new_max[:, None])
        running_sum = running_sum * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = acc + tl.dot(p.to(v.dtype), v)
        running_max = new_max
    out = acc / running_sum[:, None]
    o_base = batch * stride_ob + q_head * stride_oh
    o_offsets = o_base + rows[:, None] * stride_ot + dims[None, :] * stride_od
    tl.store(O + o_offsets, out, mask=rows[:, None] < T)


def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    batch, n_heads, T, head_dim = q.shape
    n_kv = k.shape[1]
    if k.shape != (batch, n_kv, T, head_dim) or v.shape != k.shape:
        raise ValueError(
            "Expected matching batches, sequence lengths and head dimensions"
        )
    if not n_kv or n_heads % n_kv:
        raise ValueError("Query heads must divide evenly into KV groups")
    if head_dim != 128 or q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("FlashAttention requires 128-wide FP16 or BF16 heads")
    if any(x.device != q.device or x.dtype != q.dtype for x in (k, v)):
        raise ValueError("Q, K and V must share a device and dtype")

    out = torch.empty_like(q)
    block_m = 32 if T <= 32 else 64
    block_n = 32
    grid = (triton.cdiv(T, block_m), n_heads, batch)
    _flash_attention[grid](
        q,
        k,
        v,
        out,
        T,
        head_dim**-0.5 * 1.4426950408889634,  # log2(e) for exp2
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *out.stride(),
        N_HEADS=n_heads,
        N_KV=n_kv,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        ALIGNED=T % block_m == 0,
        num_warps=2 if block_m == 32 else 4,
        num_stages=2,
    )
    return out
