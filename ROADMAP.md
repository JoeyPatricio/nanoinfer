## Core inference

- Last-token logits during generation *
- Local model loading and configurable context lengths *
- FP16 inference *
- GPU-side sampling with temperature and top-p *
- CLI streaming and cancellation *

## Serving and scheduling

- OpenAI-compatible streaming API
- Variable-length batching *
- Continuous batching and request scheduling *
- Concurrent request benchmarks

## KV cache management

- Paged KV cache allocation, reuse, and request isolation *
- PagedAttention reference implementation in PyTorch *
- Chunked prefill *
- Prefix caching *

## First release

- Output quality and perplexity benchmarks
- Sustained load and memory tests
- Benchmarks on GPUs with 4 to 6 GB of VRAM
- Reproducible performance comparisons and setup guide

## Decode and kernel optimization

- CUDA graphs for decoding *
- Triton kernel benchmarks and correctness tests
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

## Design rules

- Keep engine logic in Python and runtime dependencies minimal.
- Keep a PyTorch reference for every custom kernel.
- Test correctness and benchmark each optimization.
- Adopt CUDA C++ only when it measurably improves on Triton.
