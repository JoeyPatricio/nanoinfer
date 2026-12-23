import pytest
import torch

from nanoinfer.model import default_device

pytestmark = pytest.mark.skipif(
    default_device() != "cuda" or torch.cuda.get_device_capability() < (8, 0),
    reason="Triton needs an Ampere or newer GPU",
)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(1, 1, 1536), (1, 256, 1536)])
def test_residual_add(dtype, shape):
    pytest.importorskip("triton")
    from triton_kernels import residual_add

    x = torch.randn(shape, device="cuda", dtype=dtype)
    residual = torch.randn_like(x)
    expected = x + residual
    torch.testing.assert_close(residual_add(x, residual), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "batch, heads, kv_heads, tokens",
    [(1, 1, 1, 17), (2, 12, 2, 129), (1, 12, 2, 256), (1, 12, 2, 2048)],
)
def test_flash_attention(dtype, batch, heads, kv_heads, tokens):
    pytest.importorskip("triton")
    from nanoinfer.flash_attention import flash_attention

    torch.manual_seed(0)
    # Q and V come from transposed projections. K has extra cache capacity.
    q = torch.randn(batch, tokens, heads + 1, 128, device="cuda", dtype=dtype)
    q = q[:, :, :heads].transpose(1, 2)
    k = torch.randn(batch, kv_heads, tokens + 16, 128, device="cuda", dtype=dtype)
    k = k[:, :, :tokens]
    v = torch.randn(batch, tokens, kv_heads, 128, device="cuda", dtype=dtype)
    v = v.transpose(1, 2)

    expected = torch.nn.functional.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), is_causal=True, enable_gqa=True
    )
    actual = flash_attention(q, k, v)
    torch.testing.assert_close(actual.float(), expected, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_paged_attention(dtype):
    pytest.importorskip("triton")
    from nanoinfer.paged_attention import paged_attention

    torch.manual_seed(0)
    sizes = [1, 16, 17, 37, 2048]
    batch = len(sizes)
    q = torch.randn(batch, 12, 1, 128, device="cuda", dtype=dtype)
    k = torch.randn(batch * 128, 2, 16, 128, device="cuda", dtype=dtype)
    v = torch.randn_like(k)
    table = torch.randperm(len(k), device="cuda").view(batch, -1)
    lengths = torch.tensor(sizes, device="cuda") - 1
    expected = []
    for i, size in enumerate(sizes):
        pages = table[i, : (size + 15) // 16]
        if size % 16:
            v[pages[-1], :, size % 16 :] = torch.nan
        keys = k[pages].transpose(0, 1).flatten(1, 2)[:, :size]
        values = v[pages].transpose(0, 1).flatten(1, 2)[:, :size]
        expected.append(
            torch.nn.functional.scaled_dot_product_attention(
                q[i].float(), keys.float(), values.float(), enable_gqa=True
            )
        )

    # Replay with new page IDs and lengths, including a page boundary.
    active = table.flip(0)
    cached = torch.zeros_like(lengths)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        paged_attention(q, k, v, active, cached)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = paged_attention(q, k, v, active, cached)
    active.copy_(table)
    cached.copy_(lengths)
    graph.replay()
    torch.testing.assert_close(
        actual.float(), torch.stack(expected), rtol=1e-2, atol=1e-3
    )
