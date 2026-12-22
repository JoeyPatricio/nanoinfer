import json
from threading import Thread
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from nanoinfer import model
from nanoinfer.engine import generate, generate_stream, pad_left, sample
from nanoinfer.scheduler import DecodeInputs, Request, Scheduler
from nanoinfer.server import Server


def test_cuda_precision(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_75", "sm_80"])
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (6, 1))
    assert model.default_device() == "cpu"
    assert model.resolve_dtype("cpu") == torch.float32
    with pytest.raises(ValueError, match="unsupported"):
        model.resolve_dtype("cuda", "fp16")

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (7, 5))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation: False)
    assert model.resolve_dtype("cuda") == torch.float16
    with pytest.raises(ValueError, match="native BF16"):
        model.resolve_dtype("cuda", "bf16")

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 6))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation: True)
    assert model.resolve_dtype("cuda") == torch.bfloat16
    assert model.resolve_dtype("cuda", "fp16") == torch.float16
    assert model.resolve_dtype("cuda", "fp32") == torch.float32


def test_sample():
    logits = torch.tensor([[[9.0, 0.0, 1.0], [0.0, 3.0, 2.6]]])
    history = torch.tensor([[1, 1]])
    assert sample(logits, history, 1.1).tolist() == [[1]]
    assert sample(logits, history, 2.0).tolist() == [[2]]


def test_top_k_sampling(monkeypatch):
    logits = torch.tensor([[[0.0, 1.0, 2.0, 3.0]]])
    history = torch.tensor([[0]])

    assert sample(logits, history, 1.0, temperature=0.5, top_k=1).tolist() == [[3]]

    def pick_second(probs, num_samples):
        expected = torch.softmax(torch.tensor([[6.0, 4.0]]), dim=-1)
        torch.testing.assert_close(probs, expected)
        return torch.tensor([[1]])

    monkeypatch.setattr(torch, "multinomial", pick_second)
    token = sample(logits, history, 1.0, temperature=0.5, top_k=2)
    assert token.tolist() == [[2]]


class CountingModel:
    repetition_penalty = 1.0

    def make_cache(self, max_seq_len, pad=None):
        return None

    def forward(self, ids, *, cache=None, last_token_only=False):
        assert last_token_only
        ids = ids[:, -1:]
        return torch.nn.functional.one_hot(ids + 1, num_classes=10).float()


@pytest.mark.parametrize("limit, expected", [(0, []), (2, [3, 4]), (6, [3, 4, 5])])
def test_generate(limit, expected):
    ids = torch.tensor([[1, 2]])
    out = generate(CountingModel(), ids, max_new_tokens=limit, eos_token_id=5)
    assert out.tolist() == [expected]
    stream = generate_stream(CountingModel(), ids, max_new_tokens=limit, eos_token_id=5)
    assert [token.item() for token in stream] == expected


def test_cancel_stream(tiny_model):
    ids = torch.tensor([[1, 2, 3]])
    stream = generate_stream(tiny_model, ids, 3, eos_token_id=-1)
    first = next(stream)
    stream.close()
    assert list(stream) == []
    assert torch.equal(first, generate(tiny_model, ids, 1, eos_token_id=-1))


@pytest.mark.parametrize("temperature, top_k", [(-1, 0), (float("nan"), 0), (1, -1)])
def test_invalid_sampling(temperature, top_k):
    with pytest.raises(ValueError, match="temperature|top_k"):
        generate(CountingModel(), torch.tensor([[1]]), 1, 5, temperature, top_k)


@pytest.fixture
def tiny_model(tmp_path):
    cfg = {
        "max_position_embeddings": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "hidden_size": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000,
    }
    rng = torch.Generator().manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, generator=rng) * 0.2

    weights = {
        "model.embed_tokens.weight": rand(32, 16),
        "model.norm.weight": torch.ones(16),
    }
    for i in range(cfg["num_hidden_layers"]):
        layer = f"model.layers.{i}."
        weights[layer + "input_layernorm.weight"] = torch.ones(16)
        weights[layer + "post_attention_layernorm.weight"] = torch.ones(16)
        for name, size in (("q", 16), ("k", 8), ("v", 8)):
            weights[layer + f"self_attn.{name}_proj.weight"] = rand(size, 16)
            weights[layer + f"self_attn.{name}_proj.bias"] = rand(size)
        weights[layer + "self_attn.o_proj.weight"] = rand(16, 16)
        weights[layer + "mlp.gate_proj.weight"] = rand(32, 16)
        weights[layer + "mlp.up_proj.weight"] = rand(32, 16)
        weights[layer + "mlp.down_proj.weight"] = rand(16, 32)

    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "generation_config.json").write_text('{"repetition_penalty": 1.1}')
    save_file(weights, tmp_path / "model.safetensors")
    return model.Qwen2(dtype=torch.float32, device="cpu", model_path=tmp_path, ctx_size=5)


@pytest.mark.parametrize("fp32_attention", [False, True])
def test_fp16_decode(tiny_model, tmp_path, fp32_attention):
    half = model.Qwen2(device="cpu", dtype=torch.float16, model_path=tmp_path, ctx_size=5)
    half.fp32_attention = fp32_attention
    ids = torch.tensor([[3, 1, 4]])
    cache = half.make_cache(3)
    assert all(w.dtype == torch.float16 for w in half.w.values())
    assert cache.k.dtype == cache.v.dtype == torch.float16
    half.forward(ids[:, :2], cache=cache)
    logits = half.forward(ids[:, 2:], cache=cache)
    assert logits.dtype == torch.float16
    assert torch.isfinite(logits).all()
    expected = tiny_model.forward(ids, last_token_only=True)
    torch.testing.assert_close(logits.float(), expected, atol=0.005, rtol=0.005)


@pytest.mark.parametrize("last_token_only", [False, True])
def test_cached_decode(tiny_model, last_token_only):
    ids = torch.tensor([[3, 1, 4, 1, 5]])
    cache = tiny_model.make_cache(ids.shape[1])
    expected = tiny_model.forward(ids)
    prefill = tiny_model.forward(ids[:, :3], cache=cache, last_token_only=last_token_only)
    expected_prefill = expected[:, 2:3] if last_token_only else expected[:, :3]
    torch.testing.assert_close(prefill, expected_prefill)
    assert cache.length == 3

    for i in (3, 4):
        keys = cache.k[:, :, :, :i].clone()
        values = cache.v[:, :, :, :i].clone()
        logits = tiny_model.forward(ids[:, i : i + 1], cache=cache)
        torch.testing.assert_close(logits[:, 0], expected[:, i])
        assert cache.length == i + 1
        assert torch.equal(cache.k[:, :, :, :i], keys)
        assert torch.equal(cache.v[:, :, :, :i], values)

    with pytest.raises(ValueError, match="capacity exceeded"):
        tiny_model.forward(ids[:, :1], cache=cache)
    assert cache.length == ids.shape[1]


def test_independent_caches(tiny_model):
    first = tiny_model.make_cache(3)
    second = tiny_model.make_cache(3)
    ids = torch.tensor([[1, 2, 3]])
    tiny_model.forward(ids[:, :2], cache=first)
    tiny_model.forward(torch.tensor([[4]]), cache=second)
    logits = tiny_model.forward(ids[:, 2:], cache=first)
    torch.testing.assert_close(logits[:, 0], tiny_model.forward(ids)[:, -1])
    assert second.length == 1


@pytest.mark.parametrize("ctx_size", [0, 17])
def test_invalid_context_size(tmp_path, ctx_size):
    (tmp_path / "config.json").write_text('{"max_position_embeddings": 16}')
    with pytest.raises(ValueError, match="between 1 and 16"):
        model.Qwen2(model_path=tmp_path, ctx_size=ctx_size)


def test_generation_limits(tiny_model):
    assert tiny_model.cos.shape[0] == tiny_model.sin.shape[0] == 5
    ids = torch.tensor([[1, 2, 3]])
    with pytest.raises(ValueError, match="exceeds"):
        generate(tiny_model, ids, 4, eos_token_id=-1)

    prefix = ids
    for _ in range(3):
        token = sample(
            tiny_model.forward(prefix), prefix, tiny_model.repetition_penalty
        )
        prefix = torch.cat([prefix, token], dim=1)
    out = generate(tiny_model, ids, 3, eos_token_id=-1)
    assert torch.equal(out, prefix[:, ids.shape[1] :])


def test_batched_prompts_match_single(tiny_model):
    prompts = [torch.tensor([7]), torch.tensor([1, 2, 3]), torch.tensor([4, 5])]
    alone = [generate(tiny_model, p[None], 3, eos_token_id=-1) for p in prompts]
    ids, pad = pad_left(prompts)
    out = generate(tiny_model, ids, 3, eos_token_id=-1, pad=pad)
    assert torch.equal(out, torch.cat(alone))

    eos = alone[0][0, 1].item()  # The first row finishes a step before the others.
    assert not any((row == eos).any() for row in alone[1:])
    out = generate(tiny_model, ids, 3, eos_token_id=eos, pad=pad)
    assert out[0].tolist() == [alone[0][0, 0].item(), eos, eos]
    assert torch.equal(out[1:], torch.cat(alone[1:]))


def test_scheduler_matches_single(tiny_model):
    prompts = [[7], [1, 2, 3], [4, 5]]
    alone = [
        generate(tiny_model, torch.tensor([p]), 3, eos_token_id=-1)[0].tolist()
        for p in prompts
    ]
    # With two slots, the third request waits and then reuses a freed slot.
    scheduler = Scheduler(tiny_model, eos_token_id=-1, max_batch=2)
    requests = [Request(prompt, 3) for prompt in prompts]
    for request in requests:
        scheduler.submit(request)
    scheduler.step()
    assert scheduler.running == [requests[0], None]
    while any(scheduler.running) or not scheduler.waiting.empty():
        scheduler.step()
    assert [list(request) for request in requests] == alone


def test_cancelled_request_frees_slot(tiny_model):
    scheduler = Scheduler(tiny_model, eos_token_id=-1, max_batch=1)
    request = Request([1], 5)
    scheduler.submit(request)
    scheduler.step()
    request.cancelled = True
    scheduler.step()
    assert scheduler.running == [None]
    assert len(list(request)) == 3


@pytest.fixture
def chat(tiny_model):
    words = Tokenizer(models.WordLevel({f"w{i}": i for i in range(32)}, unk_token="w0"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=words, eos_token="w31")
    tok.chat_template = "{% for m in messages %}{{ m.content }} {% endfor %}"

    scheduler = Scheduler(tiny_model, tok.eos_token_id, max_batch=2)
    Thread(target=scheduler.run, daemon=True).start()
    with Server(("127.0.0.1", 0), scheduler, tok, "tiny") as server:
        Thread(target=server.serve_forever, daemon=True).start()

        def post(**params):
            body = {
                "model": "tiny",
                "messages": [{"role": "user", "content": "w1 w2 w3"}],
                **params,
            }
            url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
            with urlopen(url, json.dumps(body).encode(), timeout=10) as response:
                return response.read().decode()

        yield post, tok
        server.shutdown()


def test_chat_completions(chat, tiny_model):
    post, tok = chat
    # The context holds five positions, so three prompt tokens leave room for three more.
    expected = generate(tiny_model, torch.tensor([[1, 2, 3]]), 3, eos_token_id=31)
    text = tok.decode(expected[0], skip_special_tokens=True)
    usage = {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6}

    result = json.loads(post(max_tokens=100, top_p=1, stop=None))
    assert result["choices"][0]["message"] == {"role": "assistant", "content": text}
    assert result["choices"][0]["finish_reason"] == "length"
    assert result["usage"] == usage

    *events, done, end = post(
        stream=True, stream_options={"include_usage": True}
    ).split("\n\n")
    assert (done, end) == ("data: [DONE]", "")
    *chunks, last = [json.loads(event.removeprefix("data: ")) for event in events]
    deltas = [chunk["choices"][0]["delta"] for chunk in chunks]
    assert "".join(delta.get("content", "") for delta in deltas) == text
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"
    assert last["choices"] == [] and last["usage"] == usage


@pytest.mark.parametrize(
    "params, message",
    [
        ({"model": "other"}, "model must be"),
        ({"stop": ["w4"]}, "Unsupported parameter"),
        ({"messages": [{"role": "user", "content": "w1 " * 6}]}, "exceeding"),
        ({"temperature": "hot"}, "must be a number"),
    ],
)
def test_rejected_chat_request(chat, params, message):
    post, _ = chat
    with pytest.raises(HTTPError) as exc:
        post(**params)
    assert exc.value.code == 400
    assert message in json.load(exc.value)["error"]["message"]


@pytest.mark.parametrize("pages", [3, 5, None])
def test_paged_requests_match_single(tiny_model, monkeypatch, pages):
    monkeypatch.setattr(model, "PAGE_SIZE", 2)
    work = [([7], 5), ([1, 2, 3], 3), ([4, 5], 2), ([9, 8], 4), ([6], 1)]
    alone = [
        generate(tiny_model, torch.tensor([p]), n, eos_token_id=-1)[0].tolist()
        for p, n in work
    ]
    scheduler = Scheduler(tiny_model, eos_token_id=-1, max_batch=3, pages=pages)
    cache = scheduler.cache
    cache.k.fill_(100.0)  # Stale values must never reach a request.
    cache.v.fill_(100.0)
    requests = [Request(prompt, n) for prompt, n in work]
    for request in requests:
        scheduler.submit(request)
    while scheduler.pending or any(scheduler.running) or not scheduler.waiting.empty():
        scheduler.step()
        held = [page for r in scheduler.running if r for page in r.pages]
        assert sorted(held + cache.free) == list(range(cache.k.shape[1]))
    assert [list(request) for request in requests] == alone


def test_idle_slot_leaves_free_pages_alone(tiny_model, monkeypatch):
    monkeypatch.setattr(model, "PAGE_SIZE", 2)
    scheduler = Scheduler(tiny_model, eos_token_id=-1, max_batch=2)
    short, long = Request([7], 3), Request([1], 5)
    scheduler.submit(short)
    scheduler.submit(long)
    scheduler.step()
    scheduler.step()
    assert scheduler.running == [None, long]
    free = list(scheduler.cache.free)
    scheduler.cache.k[:, free] = 100.0
    scheduler.step()
    assert (scheduler.cache.k[:, free] == 100.0).all()


def test_chunked_prefill_matches_full(tiny_model, monkeypatch):
    monkeypatch.setattr(model, "PAGE_SIZE", 2)
    ids = torch.tensor([[3, 1, 4, 1, 5]])
    expected = tiny_model.forward(ids)
    cache = tiny_model.make_pages(1)
    pages = cache.allocate(5)
    for start, end in ((0, 1), (1, 3), (3, 5)):
        cache.select([pages], [start])
        logits = tiny_model.forward(ids[:, start:end], cache=cache)
        torch.testing.assert_close(logits, expected[:, start:end])


def test_fixed_width_decode(tiny_model, monkeypatch):
    monkeypatch.setattr(model, "PAGE_SIZE", 2)
    ids = torch.tensor([[3, 1, 4, 1]])
    expected = tiny_model.forward(ids)
    cache = tiny_model.make_pages(1)
    pages = cache.allocate(4)
    cache.v.fill_(100.0)
    cache.select([pages], [0])
    tiny_model.forward(ids[:, :1], cache=cache)
    for start in range(1, 4):
        cache.select([pages], [start], fixed_width=True)
        logits = tiny_model.forward(ids[:, start : start + 1], cache=cache)
        assert cache.end == 4
        torch.testing.assert_close(logits, expected[:, start : start + 1])


def test_decode_inputs_keep_addresses(tiny_model):
    cache = tiny_model.make_pages(2)
    cache.select([[0], [1]], [1, 2], fixed_width=True)
    ids = torch.tensor([[3], [4]])
    inputs = DecodeInputs(ids, cache)
    buffers = (inputs.ids, inputs.table, inputs.lengths)
    addresses = [buf.data_ptr() for buf in buffers]
    inputs.update(ids, cache)

    cache.select([[1], [0]], [3, 2], fixed_width=True)
    ids = torch.tensor([[5], [6]])
    inputs.update(ids, cache)
    current = (inputs.ids, inputs.table, inputs.lengths)
    assert [buf.data_ptr() for buf in current] == addresses
    torch.testing.assert_close(current, (ids, cache.table, cache.lengths))


def test_decode_continues_during_prefill(tiny_model, monkeypatch):
    monkeypatch.setattr("nanoinfer.scheduler.CHUNK_SIZE", 2)
    prompts = [([7], 5), ([1, 2, 3, 4, 5], 1)]
    alone = [
        generate(tiny_model, torch.tensor([p]), n, eos_token_id=-1)[0].tolist()
        for p, n in prompts
    ]
    scheduler = Scheduler(tiny_model, eos_token_id=-1, max_batch=2)
    short, long = requests = [Request(p, n) for p, n in prompts]
    scheduler.submit(short)
    scheduler.step()
    scheduler.submit(long)
    # Three chunks of the long prompt, with one short token decoded after each.
    for decoded, done in ((3, False), (4, False), (5, True)):
        scheduler.step()
        assert short.output.qsize() == decoded + (decoded == 5)
        assert long.output.empty() != done
    assert [list(request) for request in requests] == alone


@pytest.mark.parametrize("pages, expected", [(12, [0, 4, 0, 0, 4]), (3, [0, 4, 0, 0, 0])])
def test_prefix_reuse_matches_single(tiny_model, monkeypatch, pages, expected):
    monkeypatch.setattr(model, "PAGE_SIZE", 2)
    work = [
        ([1, 2, 3, 4, 5], 1),
        ([1, 2, 3, 4, 6], 1),  # Shares two pages with the first prompt.
        ([3, 4, 5], 3),  # The same tokens as an earlier page, at another position.
        ([9, 8, 7, 6, 5], 1),  # Evicts the first prompt from the small pool.
        ([1, 2, 3, 4, 5], 1),
    ]
    scheduler = Scheduler(tiny_model, eos_token_id=-1, max_batch=1, pages=pages)
    select, starts, skipped = scheduler.cache.select, [], []

    def record(pages, lengths):
        starts.append(lengths[0])
        select(pages, lengths)

    monkeypatch.setattr(scheduler.cache, "select", record)
    for prompt, n in work:
        starts.clear()
        request = Request(prompt, n)
        scheduler.submit(request)
        scheduler.step()
        while any(scheduler.running):
            scheduler.step()
        alone = generate(tiny_model, torch.tensor([prompt]), n, eos_token_id=-1)
        assert list(request) == alone[0].tolist()
        assert sorted(scheduler.cache.free) == list(range(pages))
        skipped.append(starts[0])
    assert skipped == expected


def test_shared_page_outlives_first_request(tiny_model, monkeypatch):
    monkeypatch.setattr(model, "PAGE_SIZE", 2)
    scheduler = Scheduler(tiny_model, eos_token_id=-1, max_batch=2)
    first, second = Request([1, 2, 3], 3), Request([1, 2, 4], 3)
    scheduler.submit(first)
    scheduler.step()
    scheduler.submit(second)
    scheduler.step()
    assert scheduler.running == [None, second]
    assert second.pages[0] == first.pages[0]
    assert second.pages[0] not in scheduler.cache.free
    scheduler.cache.k[:, scheduler.cache.free] = 100.0
    scheduler.step()
    alone = generate(tiny_model, torch.tensor([[1, 2, 4]]), 3, eos_token_id=-1)
    assert list(second) == alone[0].tolist()


def test_waiting_request_returns_shared_pages(tiny_model, monkeypatch):
    monkeypatch.setattr(model, "PAGE_SIZE", 2)
    scheduler = Scheduler(tiny_model, eos_token_id=-1, max_batch=2, pages=4)
    first, second = Request([1, 2, 3], 3), Request([1, 2, 4], 3)
    scheduler.submit(first)
    scheduler.step()
    scheduler.submit(second)
    scheduler.step()
    assert scheduler.pending is second  # It shares a page but needs two more.
    while any(scheduler.running) or scheduler.pending:
        scheduler.step()
    assert len(list(second)) == 3
    assert sorted(scheduler.cache.free) == [0, 1, 2, 3]
