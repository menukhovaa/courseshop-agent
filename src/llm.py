"""Small OpenAI-style HTTP adapter, based on the verified course probe."""
import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from src.config import ModelConfig


class LLMError(RuntimeError):
    """Sanitized service/protocol error; never stores raw credentials or body."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@dataclass
class Reply:
    message: dict
    usage: dict | None
    finish_reason: str | None


class LLMClient:
    def __init__(self, config: ModelConfig):
        self.config = config
        self.opener = urllib.request.build_opener(NoRedirect())

    def complete(self, messages: list[dict], tools: list[dict]) -> Reply:
        cfg = self.config
        payload = {"model": cfg.model, "messages": messages, "tools": tools,
                   "tool_choice": "auto", "stream": False,
                   "temperature": cfg.temperature, "max_tokens": cfg.max_tokens}
        req = urllib.request.Request(
            cfg.base_url.rstrip("/") + "/chat/completions",
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            {"Authorization": f"Bearer {cfg.token}", "Content-Type": "application/json"},
        )
        try:
            with self.opener.open(req, timeout=cfg.timeout) as response:
                raw = json.load(response)
            choice = raw["choices"][0]
            m = choice["message"]
            if not isinstance(m, dict):
                raise TypeError("Invalid message")
            message = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("tool_calls"):
                message["tool_calls"] = m["tool_calls"]
            usage = raw.get("usage")
            return Reply(message, usage if isinstance(usage, dict) else None,
                         choice.get("finish_reason"))
        except urllib.error.HTTPError as error:
            raise LLMError(f"HTTP {error.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise LLMError("Connection failed or timeout") from None
        except (ValueError, KeyError, TypeError, IndexError):
            raise LLMError("Unexpected API response") from None
