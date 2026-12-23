## Decode and kernel optimization

- FlashAttention weighted value accumulation and normalization *
- Batched grouped-query attention in FlashAttention *
- FlashAttention integration for causal prefill *
- FlashAttention benchmarks and tuning against PyTorch SDPA *
- PagedAttention in Triton *
- Fused RMSNorm in Triton *
- Fused RoPE in Triton *
- Fused SwiGLU in Triton *

## Quantization

- INT4 weight quantization *
- Quantized matrix multiplication in Triton *
- KV cache quantization *

## Advanced optimization

- CUDA C++ extensions for measured Triton bottlenecks *
- Specialized decode kernels *
- GPU architecture-specific optimizations *
- Speculative decoding (stretch goal) *
