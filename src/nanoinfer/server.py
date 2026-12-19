import json
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from time import time
from typing import Any
from uuid import uuid4

from transformers import PreTrainedTokenizerBase, TextStreamer

from nanoinfer.engine import generate_stream, validate_sampling
from nanoinfer.model import Qwen2

PARAMS = {
    "model",
    "messages",
    "stream",
    "stream_options",
    "temperature",
    "top_k",
    "max_tokens",
    "max_completion_tokens",
}
# Some clients always send these. Accept only the values that change nothing.
NEUTRAL = {
    "n": 1,
    "top_p": 1,
    "frequency_penalty": 0,
    "presence_penalty": 0,
    "logprobs": False,
}


class TextBuffer(TextStreamer):
    text = ""

    def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
        self.text += text

    def take(self) -> str:
        text, self.text = self.text, ""
        return text


def parse_messages(messages: Any) -> list[dict[str, str]]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    parsed = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in (
            "system",
            "user",
            "assistant",
        ):
            raise ValueError("Each message needs a system, user, or assistant role")
        content = message.get("content")
        if isinstance(content, list):
            if not all(isinstance(p, dict) and p.get("type") == "text" for p in content):
                raise ValueError("Only text content is supported")
            content = "".join(str(p.get("text", "")) for p in content)
        if not isinstance(content, str):
            raise ValueError("Message content must be text")
        parsed.append({"role": message["role"], "content": content})
    return parsed


def parse_request(
    body: bytes, model_name: str, temperature: float, top_k: int
) -> dict[str, Any]:
    raw = json.loads(body)
    if not isinstance(raw, dict):
        raise ValueError("Request body must be a JSON object")
    request = {key: value for key, value in raw.items() if value is not None}
    for key, value in request.items():
        if key not in PARAMS and (key not in NEUTRAL or value != NEUTRAL[key]):
            raise ValueError(f"Unsupported parameter: {key}={value!r}")
    if request.get("model") != model_name:
        raise ValueError(f"model must be {model_name!r}")

    temperature = request.get("temperature", temperature)
    top_k = request.get("top_k", top_k)
    if not isinstance(temperature, int | float) or not isinstance(top_k, int):
        raise ValueError("temperature must be a number and top_k an integer")
    validate_sampling(temperature, top_k)
    max_tokens = request.get("max_completion_tokens", request.get("max_tokens"))
    if max_tokens is not None and (not isinstance(max_tokens, int) or max_tokens < 1):
        raise ValueError("max_tokens must be a positive integer")
    stream_options = request.get("stream_options", {})
    if not isinstance(stream_options, dict):
        raise ValueError("stream_options must be an object")
    return {
        "messages": parse_messages(request.get("messages")),
        "temperature": temperature,
        "top_k": top_k,
        "max_tokens": max_tokens,
        "stream": bool(request.get("stream")),
        "include_usage": bool(stream_options.get("include_usage")),
    }


class Server(ThreadingHTTPServer):
    def __init__(
        self,
        address: tuple[str, int],
        model: Qwen2,
        tokenizer: PreTrainedTokenizerBase,
        model_name: str,
        temperature: float = 0.0,
        top_k: int = 0,
    ) -> None:
        super().__init__(address, Handler)
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.temperature = temperature
        self.top_k = top_k
        self.created = int(time())
        self.lock = Lock()  # The engine runs one request at a time.


class Handler(BaseHTTPRequestHandler):
    server: Server
    timeout = 30  # A stalled client must not hold the model lock.

    def send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_failure(self, status: int, message: str) -> None:
        error = {"message": message, "type": "invalid_request_error"}
        self.send_json(status, {"error": error})

    def send_event(self, payload: dict[str, Any]) -> None:
        self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())

    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_failure(404, f"Unknown path: {self.path}")
            return
        model = {
            "id": self.server.model_name,
            "object": "model",
            "created": self.server.created,
            "owned_by": "nanoinfer",
        }
        self.send_json(200, {"object": "list", "data": [model]})

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_failure(404, f"Unknown path: {self.path}")
            return
        server = self.server
        try:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            request = parse_request(
                body, server.model_name, server.temperature, server.top_k
            )
        except ValueError as exc:
            self.send_failure(400, str(exc))
            return
        try:
            with server.lock:
                self.complete(request)
        except ConnectionError:
            self.log_message("Client disconnected")

    def complete(self, request: dict[str, Any]) -> None:
        model, tok = self.server.model, self.server.tokenizer
        ids = tok.apply_chat_template(
            request["messages"],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )["input_ids"]
        prompt_len = ids.shape[1]
        ctx_size = model.cos.shape[0]
        if prompt_len > ctx_size:
            self.send_failure(
                400, f"Prompt has {prompt_len} tokens, exceeding the {ctx_size} context"
            )
            return
        budget = ctx_size - prompt_len + 1
        stream = request["stream"]
        head = {
            "id": f"chatcmpl-{uuid4().hex}",
            "object": "chat.completion.chunk" if stream else "chat.completion",
            "created": int(time()),
            "model": self.server.model_name,
        }

        def send_delta(delta: dict[str, str], finish_reason: str | None = None) -> None:
            choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
            self.send_event({**head, "choices": [choice]})

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            send_delta({"role": "assistant", "content": ""})

        buffer = TextBuffer(tok, skip_special_tokens=True)
        tokens = generate_stream(
            model,
            ids.to(model.cos.device),
            max_new_tokens=min(request["max_tokens"] or budget, budget),
            eos_token_id=tok.eos_token_id,
            temperature=request["temperature"],
            top_k=request["top_k"],
        )
        with closing(tokens):
            for count, token in enumerate(tokens, 1):
                buffer.put(token.cpu())
                if stream and (text := buffer.take()):
                    send_delta({"content": text})
        buffer.end()
        text = buffer.take()
        finish_reason = "stop" if token.item() == tok.eos_token_id else "length"
        usage = {
            "prompt_tokens": prompt_len,
            "completion_tokens": count,
            "total_tokens": prompt_len + count,
        }
        if not stream:
            message = {"role": "assistant", "content": text}
            choice = {"index": 0, "message": message, "finish_reason": finish_reason}
            self.send_json(200, {**head, "choices": [choice], "usage": usage})
            return
        if text:
            send_delta({"content": text})
        send_delta({}, finish_reason)
        if request["include_usage"]:
            self.send_event({**head, "choices": [], "usage": usage})
        self.wfile.write(b"data: [DONE]\n\n")
