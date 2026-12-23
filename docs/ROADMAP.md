## Highest priority

- CUDA graph replay for CLI decode *
- Repeated PagedAttention benchmarks across batch sizes and context lengths
- Automatic PagedAttention selection where it beats SDPA *
- Packed INT4 weights with perplexity and memory checks *
- Fused INT4 dequantization and matrix multiplication in Triton *

## Decode and prefill

- Fused RoPE and KV cache writes in Triton *
- Fused residual addition and RMSNorm in Triton *
- CUDA graph reuse across page table widths *
- Batched repetition penalty and greedy sampling *
- Combined QKV and gate/up projections *
- Fused SwiGLU in Triton *
- Skip vocabulary projection for intermediate prefill chunks *

## Long contexts and advanced optimization

- Parallel KV page reductions for long-context decode *
- KV cache quantization *
- Speculative decoding *
- Specialized decode kernels for measured bottlenecks *
- CUDA C++ extensions for measured Triton bottlenecks *
- GPU architecture-specific optimizations *
