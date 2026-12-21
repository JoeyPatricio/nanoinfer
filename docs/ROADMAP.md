## First release

- Benchmarks on GPUs with 4 to 6 GB of VRAM

## Decode and kernel optimization

- CUDA graphs for decoding *
- Triton kernel benchmarks and correctness tests
- FlashAttention in Triton *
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
