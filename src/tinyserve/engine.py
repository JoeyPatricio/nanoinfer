from typing import Protocol

import torch


class Model(Protocol):
    def forward(self, ids: torch.Tensor) -> torch.Tensor: ...


def greedy_step(logits: torch.Tensor) -> torch.Tensor:
    last_logits = logits[:, -1, :]
    return last_logits.argmax(dim=-1, keepdim=True)


@torch.inference_mode()
def generate(
    model: Model, ids: torch.Tensor, max_new_tokens: int, eos_token_id: int
) -> torch.Tensor:
    prompt_len = ids.shape[1]
    for _ in range(max_new_tokens):
        next_token = greedy_step(model.forward(ids))
        ids = torch.cat([ids, next_token], dim=1)
        if next_token.item() == eos_token_id:
            break
    return ids[:, prompt_len:]
