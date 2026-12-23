# References

## Model architecture

- Qwen Team.
  [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115).
  2024.
- Qwen Team.
  [Qwen2.5-1.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
- Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu.
  [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864).
  2021.
- Biao Zhang and Rico Sennrich.
  [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467).
  2019.
- Noam Shazeer.
  [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202).
  2020.
- Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai.
  [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245).
  2023.

## Online softmax and FlashAttention

- Maxim Milakov and Natalia Gimelshein.
  [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867).
  2018.
- Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré.
  [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135).
  2022.
- Tri Dao.
  [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691).
  2023.
- Triton.
  [Fused Attention tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html).
- PyTorch.
  [Scaled dot product attention and backend selection](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html).

## Sampling

- Nitish Shirish Keskar, Bryan McCann, Lav R. Varshney, Caiming Xiong, and Richard Socher.
  [CTRL: A Conditional Transformer Language Model for Controllable Generation](https://arxiv.org/abs/1909.05858).
  2019.

## Continuous batching and chunked prefill

- Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, and Byung-Gon Chun.
  [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu).
  OSDI 2022.
- Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S. Gulavani, Alexey Tumanov, and Ramachandran Ramjee.
  [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal).
  OSDI 2024.

## PagedAttention and KV cache management

- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica.
  [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180).
  SOSP 2023.
- vLLM.
  [Paged Attention kernel design](https://docs.vllm.ai/en/latest/design/paged_attention/).
- vLLM.
  [Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching/).

## CUDA graphs and kernel benchmarks

- PyTorch.
  [CUDA graph capture and replay](https://docs.pytorch.org/docs/2.15/notes/cuda.html#cuda-graphs).
- Triton.
  [Kernel timing with `triton.testing.do_bench`](https://triton-lang.org/main/python-api/generated/triton.testing.do_bench.html).
