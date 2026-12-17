from typing import Protocol

import torch

from tinyserve.model import KVCache


class Model(Protocol):
    repetition_penalty: float

    def make_cache(self, max_seq_len: int) -> KVCache | None: ...

    def forward(
        self,
        ids: torch.Tensor,
        *,
        cache: KVCache | None = None,
        last_token_only: bool = False,
    ) -> torch.Tensor: ...


def greedy_step(
    logits: torch.Tensor, history: torch.Tensor, penalty: float
) -> torch.Tensor:
    scores = logits[:, -1, :].to(dtype=torch.float32, copy=True)
    seen = scores.gather(1, history)
    scores.scatter_(1, history, torch.where(seen < 0, seen * penalty, seen / penalty))
    return scores.argmax(dim=-1, keepdim=True)


@torch.inference_mode()
def generate(
    model: Model, ids: torch.Tensor, max_new_tokens: int, eos_token_id: int
) -> torch.Tensor:
    if max_new_tokens <= 0:
        return ids[:, :0]
    prompt_len = ids.shape[1]
    total = prompt_len + max_new_tokens
    cache = model.make_cache(total - 1)
    tokens = ids.new_empty((ids.shape[0], total))
    tokens[:, :prompt_len] = ids
    for i in range(prompt_len, total):
        logits = model.forward(ids, cache=cache, last_token_only=True)
        ids = greedy_step(logits, tokens[:, :i], model.repetition_penalty)
        tokens[:, i : i + 1] = ids
        if ids.item() == eos_token_id:
            break
    return tokens[:, prompt_len : i + 1]
