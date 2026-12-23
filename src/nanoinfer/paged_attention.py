import torch
import triton
import triton.language as tl


@triton.jit
def _page_offsets(
    PAGE_TABLE,
    batch,
    kv_head,
    logical_page,
    stride_table_b,
    stride_page,
    stride_head,
    stride_token,
    stride_dim,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    table_offset = batch * stride_table_b + logical_page
    physical_page = tl.load(PAGE_TABLE + table_offset)
    page_base = physical_page * stride_page + kv_head * stride_head
    tokens = tl.arange(0, PAGE_SIZE)
    dims = tl.arange(0, HEAD_DIM)
    offsets = page_base + tokens[:, None] * stride_token + dims[None, :] * stride_dim
    return offsets


@triton.jit
def _paged_attention(
    Q,
    K,
    V,
    O,
    PAGE_TABLE,
    LENGTHS,
    scale,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_table_b,
    stride_page,
    stride_head,
    stride_token,
    stride_dim,
    N_HEADS: tl.constexpr,
    N_KV: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    q_head = tl.program_id(0)
    batch = tl.program_id(1)
    group_size = N_HEADS // N_KV
    kv_head = q_head // group_size
    dims = tl.arange(0, HEAD_DIM)
    tokens = tl.arange(0, PAGE_SIZE)
    q_base = batch * stride_qb + q_head * stride_qh
    q_offsets = q_base + dims * stride_qd
    q = tl.load(Q + q_offsets).to(tl.float32)
    # The scheduler counts tokens before the current KV write.
    length = tl.load(LENGTHS + batch) + 1
    num_pages = tl.cdiv(length, PAGE_SIZE)
    running_max = tl.full((), float("-inf"), tl.float32)
    running_sum = tl.zeros((), tl.float32)
    acc = tl.zeros((HEAD_DIM,), tl.float32)
    for logical_page in range(0, num_pages):
        offsets = _page_offsets(
            PAGE_TABLE,
            batch,
            kv_head,
            logical_page,
            stride_table_b,
            stride_page,
            stride_head,
            stride_token,
            stride_dim,
            PAGE_SIZE,
            HEAD_DIM,
        )
        positions = logical_page * PAGE_SIZE + tokens
        valid = positions < length
        k = tl.load(K + offsets)
        v = tl.load(V + offsets, mask=valid[:, None], other=0.0)
        products = q[None, :] * k
        scores = tl.sum(products, axis=1) * scale
        scores = tl.where(valid, scores, float("-inf"))
        page_max = tl.max(scores, axis=0)
        new_max = tl.maximum(running_max, page_max)
        alpha = tl.exp(running_max - new_max)
        p = tl.exp(scores - new_max)
        running_sum = running_sum * alpha + tl.sum(p, axis=0)
        weighted_values = p[:, None] * v
        acc = acc * alpha + tl.sum(weighted_values, axis=0)
        running_max = new_max
    out = acc / running_sum
    tl.store(O + q_offsets, out)


def paged_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    batch, n_heads, tokens, head_dim = q.shape
    _, n_kv, page_size, _ = k.shape
    if tokens != 1:
        raise ValueError("PagedAttention requires a single decode token")
    if k.shape != v.shape or k.stride() != v.stride():
        raise ValueError("K and V must have matching shapes and strides")
    if k.shape[-1] != head_dim:
        raise ValueError("Q and K must have matching head dimensions")
    if not n_kv or n_heads % n_kv:
        raise ValueError("Query heads must divide evenly into KV groups")
    if page_table.ndim != 2 or page_table.shape[0] != batch or lengths.shape != (batch,):
        raise ValueError("Expected one page table row and length per request")
    if page_table.stride(1) != 1 or lengths.stride(0) != 1:
        raise ValueError("Page IDs and lengths must have unit stride")
    q = q.contiguous()
    out = torch.empty_like(q)
    scale = head_dim**-0.5
    grid = (n_heads, batch)
    _paged_attention[grid](
        q,
        k,
        v,
        out,
        page_table,
        lengths,
        scale,
        q.stride(0),
        q.stride(1),
        q.stride(3),
        page_table.stride(0),
        *k.stride(),
        N_HEADS=n_heads,
        N_KV=n_kv,
        PAGE_SIZE=page_size,
        HEAD_DIM=head_dim,
        num_warps=2,
    )
    return out
