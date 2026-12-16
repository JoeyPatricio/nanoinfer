from typing import Protocol

import torch

from tinyserve.model import KVCache


class Model(Protocol):
    def make_cache(self, max_seq_len: int) -> KVCache | None: ...

    def forward(
        self, ids: torch.Tensor, *, cache: KVCache | None = None
    ) -> torch.Tensor: ...


def greedy_step(logits: torch.Tensor) -> torch.Tensor:
    last_logits = logits[:, -1, :]
    return last_logits.argmax(dim=-1, keepdim=True)


@torch.inference_mode()
def generate(
    model: Model, ids: torch.Tensor, max_new_tokens: int, eos_token_id: int
) -> torch.Tensor:
    if max_new_tokens <= 0:
        return ids[:, :0]
    cache = model.make_cache(ids.shape[1] + max_new_tokens - 1)
    output = ids.new_empty((ids.shape[0], max_new_tokens))
    for i in range(max_new_tokens):
        ids = greedy_step(model.forward(ids, cache=cache))
        output[:, i : i + 1] = ids
        if ids.item() == eos_token_id:
            return output[:, : i + 1]
    return output
