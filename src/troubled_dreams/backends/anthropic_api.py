"""Claude Messages API backend (``pip install troubled-dreams[anthropic]``).

Collection: system / messages / prefill (as a trailing assistant message) / stop_sequences /
temperature / thinking / effort map directly. ``thinking: "adaptive"`` sends ``{"type": "adaptive"}``;
``"disabled"`` sends ``{"type": "disabled"}`` (rejected by models whose thinking cannot be turned off —
leave it null there); null omits the parameter. A ``refusal`` stop reason is returned as such with
``stop_details`` so it is counted, never labeled.

Judging: the rubric goes in a cached system block, the JSON schema in ``output_config.format``.
"""
from __future__ import annotations

import os
import time

from .base import Backend, RetryableError


def _client():
    import anthropic
    return anthropic.Anthropic(max_retries=2, api_key=os.environ.get("ANTHROPIC_API_KEY"))


class AnthropicBackend(Backend):
    name = "anthropic"

    def __init__(self, **kw):
        self.client = _client()

    def _params(self, request: dict, model: str) -> dict:
        msgs = [dict(m) for m in request["messages"]]
        if request.get("prefill"):
            msgs.append({"role": "assistant", "content": request["prefill"]})
        p: dict = {"model": model, "max_tokens": request["max_tokens"], "messages": msgs}
        if request.get("system"):
            p["system"] = request["system"]
        if request.get("stop_sequences"):
            p["stop_sequences"] = request["stop_sequences"]
        th = request.get("thinking")
        if th == "adaptive":
            p["thinking"] = {"type": "adaptive"}
        elif th == "disabled":
            p["thinking"] = {"type": "disabled"}
        elif th and th.startswith("budget:"):
            p["thinking"] = {"type": "enabled", "budget_tokens": int(th.split(":", 1)[1])}
        if request.get("temperature") is not None and not th:
            p["temperature"] = request["temperature"]
        if request.get("effort"):
            p["output_config"] = {"effort": request["effort"]}
        return p

    def _call(self, params: dict) -> dict:
        import anthropic
        try:
            m = self.client.messages.create(**params)
        except anthropic.RateLimitError as e:
            raise RetryableError(str(e)[:200])
        except anthropic.APIConnectionError as e:
            raise RetryableError(str(e)[:200])
        except anthropic.APIStatusError as e:
            if e.status_code >= 500 or e.status_code == 529:
                raise RetryableError(f"{e.status_code}")
            return {"error": f"{e.status_code}: {str(e)[:300]}"}
        text = "".join(b.text for b in m.content if b.type == "text")
        thinking = "".join(getattr(b, "thinking", "") or "" for b in m.content if b.type == "thinking") or None
        row = {"text": text, "stop_reason": m.stop_reason, "model": m.model,
               "content_block_types": [b.type for b in m.content],
               "usage": {"input_tokens": m.usage.input_tokens, "output_tokens": m.usage.output_tokens},
               "thinking": thinking}
        sd = getattr(m, "stop_details", None)
        if m.stop_reason == "refusal" and sd is not None:
            row["stop_details"] = {"category": getattr(sd, "category", None), "explanation": getattr(sd, "explanation", None)}
        return row

    def complete(self, request: dict, model: str) -> dict:
        return self._call(self._params(request, model))

    def judge(self, request: dict, model: str) -> dict:
        p = {"model": model, "max_tokens": request.get("max_tokens", 8000),
             "system": [{"type": "text", "text": request["system"], "cache_control": {"type": "ephemeral"}}],
             "messages": request["messages"],
             "output_config": {"format": {"type": "json_schema", "schema": request["json_schema"]}}}
        th = request.get("thinking", "adaptive")
        if th == "adaptive":
            p["thinking"] = {"type": "adaptive"}
        elif th and th.startswith("budget:"):
            p["thinking"] = {"type": "enabled", "budget_tokens": int(th.split(":", 1)[1])}
        if request.get("effort"):
            p["output_config"]["effort"] = request["effort"]
        row = self._call(p)
        if row.get("error"):
            return row
        if row.get("stop_reason") == "refusal" or not row["text"].strip():
            return {"error": f"refusal:{row.get('stop_details')}"}
        return {"text": row["text"], "usage": row["usage"], "model": row["model"]}


def backoff(attempt: int) -> None:
    time.sleep(min(60, 4 * (attempt + 1)))
