from collections.abc import Iterator
from copy import copy
from dataclasses import dataclass, field
from queue import Empty, Queue

import torch

from nanoinfer.engine import sample
from nanoinfer.model import PagedCache, Qwen2

CHUNK_SIZE = 256  # Prompt tokens to process between decode steps.


@dataclass(eq=False)
class Request:
    prompt: list[int]
    max_new_tokens: int
    temperature: float = 0.0
    top_k: int = 0
    cancelled: bool = False
    length: int = 0  # Prompt plus generated tokens.
    prefilled: int = 0  # Prompt tokens already in the cache.
    keys: list[bytes] = field(default_factory=list)  # One per full prompt page.
    pages: list[int] = field(default_factory=list)
    output: Queue[int | None] = field(default_factory=Queue)

    def __iter__(self) -> Iterator[int]:
        return iter(self.output.get, None)


class DecodeInputs:
    def __init__(self, ids: torch.Tensor, cache: PagedCache) -> None:
        self.ids = torch.empty_like(ids)
        self.table = torch.empty_like(cache.table)
        self.lengths = torch.empty_like(cache.lengths)

    def update(self, ids: torch.Tensor, cache: PagedCache) -> None:
        self.ids.copy_(ids)
        self.table.copy_(cache.table)
        self.lengths.copy_(cache.lengths)


class DecodeGraph:
    def __init__(self, model: Qwen2, ids: torch.Tensor, cache: PagedCache) -> None:
        self.inputs = DecodeInputs(ids, cache)
        self.inputs.update(ids, cache)

        static_cache = copy(cache)
        static_cache.table = self.inputs.table
        static_cache.lengths = self.inputs.lengths
        static_cache.fixed_width = True

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())

        with torch.cuda.stream(stream):
            for _ in range(3):
                model.forward(self.inputs.ids, cache=static_cache, last_token_only=True)

        torch.cuda.current_stream().wait_stream(stream)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.logits = model.forward(
                self.inputs.ids, cache=static_cache, last_token_only=True
            )

    def replay(self, ids: torch.Tensor, cache: PagedCache) -> torch.Tensor:
        self.inputs.update(ids, cache)
        self.graph.replay()
        return self.logits


class Scheduler:
    def __init__(
        self,
        model: Qwen2,
        eos_token_id: int,
        max_batch: int,
        pages: int | None = None,
    ) -> None:
        self.model = model
        self.eos_token_id = eos_token_id
        self.ctx_size = model.cos.shape[0]
        self.device = model.cos.device
        self.cache = model.make_pages(max_batch, pages)
        self.graphs: dict[int, DecodeGraph] = {}
        self.tokens = torch.zeros(
            max_batch, self.ctx_size + 1, dtype=torch.long, device=self.device
        )
        self.running: list[Request | None] = [None] * max_batch
        self.prefilling: int | None = None  # Slot whose prompt is being processed.
        self.pending: Request | None = None  # Waiting for free pages.
        self.waiting: Queue[Request] = Queue()

    def submit(self, request: Request) -> None:
        request.keys = self.cache.page_keys(request.prompt)
        self.waiting.put(request)

    def run(self) -> None:
        while True:
            self.step()

    @torch.inference_mode()
    def step(self) -> None:
        if self.prefilling is None and None in self.running:
            self.admit(self.running.index(None))
        if self.prefilling is not None:
            self.prefill(self.prefilling)
        self.decode()

    def admit(self, slot: int) -> None:
        if self.pending is None:
            try:
                # With nothing to decode, sleep until a request arrives.
                self.pending = self.waiting.get(block=not any(self.running))
            except Empty:
                return
        request = self.pending
        if request.cancelled:
            self.pending = None
            return
        # The last generated token never enters the cache.
        tokens = len(request.prompt) + request.max_new_tokens - 1
        shared = self.cache.match(request.keys)
        cached = len(shared) * self.cache.page_size
        pages = self.cache.allocate(tokens - cached)
        if pages is None:
            self.cache.release(shared)
            return
        self.pending = None
        request.pages = shared + pages
        request.prefilled = cached
        request.length = len(request.prompt)
        self.tokens[slot, : request.length] = torch.tensor(
            request.prompt, device=self.device
        )
        self.running[slot] = request
        self.prefilling = slot

    def prefill(self, slot: int) -> None:
        request = self.running[slot]
        start = request.prefilled
        end = min(start + CHUNK_SIZE, len(request.prompt))
        self.cache.select([request.pages], [start])
        ids = self.tokens[slot : slot + 1, start:end]
        logits = self.model.forward(ids, cache=self.cache, last_token_only=True)
        request.prefilled = end
        if end == len(request.prompt):
            self.prefilling = None
            self.cache.register(request.keys, request.pages)
            self.emit([slot], logits)

    def decode(self) -> None:
        slots = [i for i, r in enumerate(self.running) if r and i != self.prefilling]
        if not slots:
            return
        active = [self.running[i] for i in slots]
        # The newest token of each request is not in the cache yet.
        lengths = [r.length - 1 for r in active]
        self.cache.select([r.pages for r in active], lengths)
        ids = self.tokens[slots, lengths][:, None]
        if self.device.type == "cuda":
            batch = len(active)
            graph = self.graphs.get(batch)
            if graph is None or graph.inputs.table.shape != self.cache.table.shape:
                graph = DecodeGraph(self.model, ids, self.cache)
                self.graphs[batch] = graph
            logits = graph.replay(ids, self.cache)
        else:
            logits = self.model.forward(ids, cache=self.cache, last_token_only=True)
        self.emit(slots, logits)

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
                self.cache.release(request.pages)
                self.running[slot] = None
