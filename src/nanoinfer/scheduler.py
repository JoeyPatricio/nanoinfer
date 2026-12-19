from collections.abc import Iterator
from dataclasses import dataclass, field
from queue import Empty, Queue

import torch

from nanoinfer.engine import sample
from nanoinfer.model import Qwen2


@dataclass(eq=False)
class Request:
    prompt: list[int]
    max_new_tokens: int
    temperature: float = 0.0
    top_k: int = 0
    cancelled: bool = False
    length: int = 0  # Prompt plus generated tokens.
    output: Queue[int | None] = field(default_factory=Queue)

    def __iter__(self) -> Iterator[int]:
        return iter(self.output.get, None)


class Scheduler:
    def __init__(self, model: Qwen2, eos_token_id: int, max_batch: int) -> None:
        self.model = model
        self.eos_token_id = eos_token_id
        self.ctx_size = model.cos.shape[0]
        self.device = model.cos.device
        self.cache = model.make_slots(max_batch)
        self.tokens = torch.zeros(
            max_batch, self.ctx_size + 1, dtype=torch.long, device=self.device
        )
        self.running: list[Request | None] = [None] * max_batch
        self.waiting: Queue[Request] = Queue()

    def submit(self, request: Request) -> None:
        self.waiting.put(request)

    def run(self) -> None:
        while True:
            self.step()

    @torch.inference_mode()
    def step(self) -> None:
        if None in self.running:
            self.admit(self.running.index(None))
        if any(self.running):
            self.decode()

    def admit(self, slot: int) -> None:
        try:
            # With nothing to decode, sleep until a request arrives.
            request = self.waiting.get(block=not any(self.running))
        except Empty:
            return
        if request.cancelled:
            return
        ids = torch.tensor([request.prompt], device=self.device)
        request.length = ids.shape[1]
        self.tokens[slot, : request.length] = ids[0]
        self.running[slot] = request
        logits = self.model.forward(
            ids, cache=self.cache.slot(slot), last_token_only=True
        )
        self.emit([slot], logits)

    def decode(self) -> None:
        slots = [i for i, request in enumerate(self.running) if request]
        # The newest token of each request is not in the cache yet.
        lengths = [r.length - 1 if r else 0 for r in self.running[: slots[-1] + 1]]
        self.cache.lengths = torch.tensor(lengths, device=self.device)
        ids = self.tokens[: len(lengths)].gather(1, self.cache.lengths[:, None])
        logits = self.model.forward(ids, cache=self.cache, last_token_only=True)
        self.emit(slots, logits[slots])

    def emit(self, slots: list[int], logits: torch.Tensor) -> None:
        picked = []
        for row, slot in enumerate(slots):
            request = self.running[slot]
            history = self.tokens[slot : slot + 1, : request.length]
            token = sample(
                logits[row : row + 1],
                history,
                self.model.repetition_penalty,
                request.temperature,
                request.top_k,
            )
            self.tokens[slot, request.length] = token[0, 0]
            picked.append(token)
        for slot, token in zip(slots, torch.cat(picked)[:, 0].tolist()):
            request = self.running[slot]
            request.length += 1
            request.output.put(token)
            generated = request.length - len(request.prompt)
            if (
                token == self.eos_token_id
                or generated == request.max_new_tokens
                or request.cancelled
            ):
                request.output.put(None)
                self.running[slot] = None
