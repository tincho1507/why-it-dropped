"""Minimal client for the local Ollama chat endpoint."""

import http.client
import json
import time
import urllib.error
import urllib.request

URL = "http://localhost:11434/api/chat"
SHOW_URL = "http://localhost:11434/api/show"
MODEL = "qwen4:35b-a3b-q4_K_M"
NUM_CTX = 32768
SEED = 1


class DeadlineReached(Exception):
    """The time limit of the case ran out during a model call."""


class ContextFull(Exception):
    """The conversation no longer fits in the context window."""


class OllamaError(Exception):
    """Ollama failed or could not be reached."""


def _post(payload: dict, timeout: float, seed: int = SEED) -> http.client.HTTPResponse:
    body = json.dumps(
        {
            "model": MODEL,
            "keep_alive": "30m",
            "options": {"num_ctx": NUM_CTX, "seed": seed},
            **payload,
        }
    ).encode()
    request = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=timeout)


def load_model() -> None:
    """Load the model so that loading does not count against the time of a case."""
    try:
        with _post({"messages": [], "stream": False}, 300) as response:
            response.read()
    except OSError as error:
        raise OllamaError(str(error)) from error


def model_parameters() -> dict[str, str]:
    """Return the sampling defaults stored with the model, which apply to every request."""
    body = json.dumps({"model": MODEL}).encode()
    request = urllib.request.Request(SHOW_URL, body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            text = json.load(response).get("parameters", "")
    except OSError as error:
        raise OllamaError(str(error)) from error
    return dict(line.split(maxsplit=1) for line in text.splitlines() if line.strip())


def chat(
    messages: list[dict], tools: list[dict], deadline: float, seed: int = SEED
) -> tuple[dict, dict]:
    """Send the conversation and return the reply and its token counts.

    Truncation and shifting are off: by default Ollama drops old messages without notice.
    """
    payload = {
        "messages": messages,
        "tools": tools,
        "think": True,
        "stream": True,
        "truncate": False,
        "shift": False,
    }
    reply: dict = {"role": "assistant", "content": "", "thinking": "", "tool_calls": []}
    try:
        with _post(payload, max(deadline - time.monotonic(), 0.1), seed) as response:
            for line in response:
                chunk = json.loads(line)
                if "error" in chunk:
                    text = reply["content"] or reply["thinking"]
                    raise OllamaError(f"{chunk['error']} | end of the output: {text[-80:]!r}")
                message = chunk.get("message", {})
                reply["content"] += message.get("content") or ""
                reply["thinking"] += message.get("thinking") or ""
                reply["tool_calls"] += message.get("tool_calls") or []
                if chunk.get("done"):
                    if chunk.get("done_reason") == "length":
                        raise ContextFull("generation reached the end of the context window")
                    usage = {
                        "prompt_tokens": chunk.get("prompt_eval_count", 0),
                        "cached_tokens": chunk.get("prompt_eval_cached_count", 0),
                        "output_tokens": chunk.get("eval_count", 0),
                        "output_seconds": round(chunk.get("eval_duration", 0) / 1e9, 2),
                    }
                    return {k: v for k, v in reply.items() if v or k in ("role", "content")}, usage
                if time.monotonic() > deadline:
                    raise DeadlineReached
    except TimeoutError as error:
        raise DeadlineReached from error
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        if error.code == 400 and "context" in detail.lower():
            raise ContextFull(detail) from error
        raise OllamaError(f"HTTP {error.code}: {detail}") from error
    except (OSError, http.client.HTTPException) as error:
        if isinstance(getattr(error, "reason", None), TimeoutError):
            raise DeadlineReached from error
        raise OllamaError(str(error)) from error
    raise OllamaError("the response ended early")
