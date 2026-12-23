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


@pytest.mark.parametrize("tokens", [16, 17, 128, 512, 2048])
def test_flash_attention_online_softmax(tokens):
    pytest.importorskip("triton")
    from nanoinfer.flash_attention import flash_attention

    q = torch.randn(tokens, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)

    expected = (q.float() @ k.float().T) * (128**-0.5)
    future = torch.ones(tokens, tokens, device="cuda", dtype=torch.bool).triu(1)
    expected.masked_fill_(future, float("-inf"))
    expected = torch.logsumexp(expected, dim=-1)

    actual = flash_attention(q, k)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
