import math
from collections.abc import Generator
from typing import Protocol

import torch

from nanoinfer.model import KVCache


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


def validate_sampling(temperature: float, top_k: int) -> None:
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if top_k < 0:
        raise ValueError("top_k must be nonnegative")


def sample(
    logits: torch.Tensor,
    history: torch.Tensor,
    penalty: float,
    temperature: float = 0.0,
    top_k: int = 0,
) -> torch.Tensor:
    scores = logits[:, -1, :].to(dtype=torch.float32, copy=True)
    seen = scores.gather(1, history)
    scores.scatter_(1, history, torch.where(seen < 0, seen * penalty, seen / penalty))
    if temperature == 0:
        return scores.argmax(dim=-1, keepdim=True)
    indices = None
    if top_k > 0:
        k = min(top_k, scores.shape[-1])
        scores, indices = torch.topk(scores, k, dim=-1)
    scores /= temperature
    probs = torch.softmax(scores, dim=-1)
    token = torch.multinomial(probs, num_samples=1)
    if indices is not None:
        token = indices.gather(1, token)
    return token


@torch.inference_mode()
def generate_stream(
    model: Model,
    ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int,
    temperature: float = 0.0,
    top_k: int = 0,
) -> Generator[torch.Tensor]:
    validate_sampling(temperature, top_k)
    if max_new_tokens <= 0:
        return
    prompt_len = ids.shape[1]
    total = prompt_len + max_new_tokens
    cache = model.make_cache(total - 1)
    tokens = ids.new_empty((ids.shape[0], total))
    tokens[:, :prompt_len] = ids
    for i in range(prompt_len, total):
        logits = model.forward(ids, cache=cache, last_token_only=True)
        ids = sample(
            logits, tokens[:, :i], model.repetition_penalty, temperature, top_k
        )
        tokens[:, i : i + 1] = ids
        yield ids
        if ids.item() == eos_token_id:
            break


@torch.inference_mode()
def generate(
    model: Model,
    ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int,
    temperature: float = 0.0,
    top_k: int = 0,
) -> torch.Tensor:
    stream = generate_stream(model, ids, max_new_tokens, eos_token_id, temperature, top_k)
    tokens = list(stream)
    return torch.cat(tokens, dim=1) if tokens else ids[:, :0]
