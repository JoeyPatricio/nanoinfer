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
