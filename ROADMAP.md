## Foundations

1. Latency, throughput, and peak VRAM benchmarks
2. Matched llama.cpp baseline on the RTX 3060
3. Prefill, decode, and FlashAttention profiling
4. Lightweight CPU tests for decoding and cache behavior
5. Last-token logits during generation
6. Local model loading and configurable context lengths
7. FP16 inference

## Inference optimization

8. GPU-side sampling with temperature and top-p
9. CUDA graphs for decoding
10. Triton kernel benchmarks and correctness tests
11. Fused RMSNorm in Triton
12. Fused RoPE in Triton
13. Fused SwiGLU in Triton
14. Output quality and perplexity benchmarks
15. INT4 weight quantization
16. Quantized matrix multiplication in Triton
17. KV cache quantization
18. Benchmarks on GPUs with 4 to 6 GB of VRAM

## Serving in Python

19. CLI streaming and cancellation
20. OpenAI-compatible streaming API
21. Variable-length batching
22. Continuous batching and request scheduling
23. Paged KV cache allocation, reuse, and request isolation
24. PagedAttention in Triton
25. Prefix caching
26. Chunked prefill
27. Concurrent request benchmarks

## Advanced optimization

28. CUDA C++ extensions for measured Triton bottlenecks
29. Specialized decode kernels
30. GPU architecture-specific optimizations
31. Speculative decoding (stretch goal)
32. Sustained load and memory tests
33. Reproducible performance comparisons and setup guide

## Design rules

- Keep engine logic in Python and runtime dependencies minimal.
- Keep a PyTorch reference for every custom kernel.
- Test correctness and benchmark each optimization.
- Adopt CUDA C++ only when it measurably improves on Triton.
