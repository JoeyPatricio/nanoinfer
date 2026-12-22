import argparse

import torch
import triton
import triton.language as tl

from nanoinfer.model import DTYPES, resolve_dtype
from nanoinfer.scheduler import CHUNK_SIZE


@triton.jit
def _residual_add(x, residual, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    a = tl.load(x + offsets, mask=mask)
    b = tl.load(residual + offsets, mask=mask)
    tl.store(out + offsets, a + b, mask=mask)


def residual_add(x, residual):
    out = torch.empty_like(x)
    block = 1024
    grid = (triton.cdiv(x.numel(), block),)
    _residual_add[grid](x, residual, out, x.numel(), BLOCK=block)
    return out


def compare(reference, kernel, *args, rtol=None, atol=None):
    expected = reference(*args)
    actual = kernel(*args)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)

    def median_us(fn):
        return 1000 * triton.testing.do_bench(lambda: fn(*args), return_mode="median")

    return median_us(reference), median_us(kernel)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Compare Triton kernels with PyTorch.")
    parser.add_argument("--dtype", choices=DTYPES)
    args = parser.parse_args()
    try:
        dtype = resolve_dtype("cuda", args.dtype)
    except ValueError as exc:
        parser.error(str(exc))
    if torch.cuda.get_device_capability() < (8, 0):
        parser.error("Triton benchmarks require an Ampere or newer GPU")

    torch.manual_seed(0)
    print(f"{torch.cuda.get_device_name()} | {dtype} | Triton {triton.__version__}")
    print("Kernel          Batch  Tokens  Hidden  PyTorch us  Triton us  Speedup")
    for batch, tokens in [(1, 1), (8, 1), (1, CHUNK_SIZE), (1, 2048)]:
        x = torch.randn(batch, tokens, 1536, device="cuda", dtype=dtype)
        residual = torch.randn_like(x)
        ref, actual = compare(torch.add, residual_add, x, residual, rtol=0, atol=0)
        print(
            f"residual_add {batch:8d} {tokens:7d} {x.shape[-1]:7d}"
            f" {ref:11.2f} {actual:10.2f} {ref / actual:7.2f}x"
        )


if __name__ == "__main__":
    main()
