## Foundations

- Lightweight CPU tests for decoding and cache behavior
- Last-token logits during generation
- Local model loading and configurable context lengths
- FP16 inference

## Inference optimization

- GPU-side sampling with temperature and top-p
- CUDA graphs for decoding
- Triton kernel benchmarks and correctness tests
- Fused RMSNorm in Triton
- Fused RoPE in Triton
- Fused SwiGLU in Triton
- Output quality and perplexity benchmarks
- INT4 weight quantization
- Quantized matrix multiplication in Triton
- KV cache quantization
- Benchmarks on GPUs with 4 to 6 GB of VRAM

## Serving in Python

- CLI streaming and cancellation
- OpenAI-compatible streaming API
- Variable-length batching
- Continuous batching and request scheduling
- Paged KV cache allocation, reuse, and request isolation
- PagedAttention in Triton
- Prefix caching
- Chunked prefill
- Concurrent request benchmarks

## Advanced optimization

- CUDA C++ extensions for measured Triton bottlenecks
- Specialized decode kernels
- GPU architecture-specific optimizations
- Speculative decoding (stretch goal)
- Sustained load and memory tests
- Reproducible performance comparisons and setup guide

## Design rules

- Keep engine logic in Python and runtime dependencies minimal.
- Keep a PyTorch reference for every custom kernel.
- Test correctness and benchmark each optimization.
- Adopt CUDA C++ only when it measurably improves on Triton.
