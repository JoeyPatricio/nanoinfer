import torch
import triton
import triton.language as tl


@triton.jit
def _flash_attention(
    Q,
    K,
    O,
    T,
    scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, HEAD_DIM)
    q_offsets = rows[:, None] * HEAD_DIM + dims[None, :]
    q = tl.load(Q + q_offsets, mask=rows[:, None] < T, other=0.0)
    running_max = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    running_sum = tl.zeros((BLOCK_M,), tl.float32)
    for start in range(0, T, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        k_offsets = cols[:, None] * HEAD_DIM + dims[None, :]
        k = tl.load(K + k_offsets, mask=cols[:, None] < T, other=0.0)
        scores = tl.dot(q, tl.trans(k)) * scale
        causal = rows[:, None] >= cols[None, :]
        scores = tl.where(causal, scores, float("-inf"))
        tile_max = tl.max(scores, axis=1)
        new_max = tl.maximum(running_max, tile_max)
        alpha = tl.exp(running_max - new_max)
        p = tl.exp(scores - new_max[:, None])
        running_sum = running_sum * alpha + tl.sum(p, axis=1)
        running_max = new_max
    lse = running_max + tl.log(running_sum)
    tl.store(O + rows, lse, mask=rows < T)


def flash_attention(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    T, head_dim = q.shape
    out = torch.empty(T, device=q.device, dtype=torch.float32)
    block_m = 16
    block_n = 16
    scale = head_dim**-0.5
    grid = (triton.cdiv(T, block_m),)
    _flash_attention[grid](
        q,
        k,
        out,
        T,
        scale,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
    )
    return out
