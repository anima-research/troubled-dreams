"""OpenAI-compatible backend (vLLM, TGI, llama.cpp server, OpenRouter, gateways). Standard library only.

Collection uses ``/v1/chat/completions``. A prefill is sent as a trailing assistant message together
with ``continue_final_message: true`` / ``add_generation_prompt: false`` (vLLM's continuation flags;
other servers ignore unknown fields — check that your server actually continues the assistant turn
rather than starting a new one, or use ``mode="completions"`` with the ``raw_prompt`` rendering).
``thinking`` maps to ``reasoning: {effort}`` / ``{enabled: false}`` where the server supports it.

Judging uses ``response_format: {"type": "json_schema", ...}``; if the server does not support it the
pipeline still parses the first JSON object in the reply.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from .base import Backend, RetryableError


class OpenAICompatBackend(Backend):
    name = "openai"

    def __init__(self, base_url: str | None = None, api_key: str | None = None, mode: str = "chat", extra: dict | None = None, **kw):
        self.base = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or ""
        self.mode = mode
        self.extra = extra or {}

    def _post(self, path: str, body: dict) -> dict:
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body_txt = e.read().decode("utf-8", "replace")[:300]
            if e.code in (408, 409, 429) or e.code >= 500:
                raise RetryableError(f"{e.code}: {body_txt}")
            return {"error": f"{e.code}: {body_txt}"}
        except (urllib.error.URLError, TimeoutError) as e:
            raise RetryableError(str(e)[:200])

    def complete(self, request: dict, model: str) -> dict:
        if self.mode == "completions":
            from ..contract import render_raw_prompt
            body = {"model": model, "prompt": render_raw_prompt(request), "max_tokens": request["max_tokens"], **self.extra}
            if request.get("stop_sequences"):
                body["stop"] = request["stop_sequences"]
            if request.get("temperature") is not None:
                body["temperature"] = request["temperature"]
            out = self._post("/completions", body)
            if out.get("error"):
                return out
            ch = out["choices"][0]
            return {"text": ch.get("text", ""), "stop_reason": _map_finish(ch.get("finish_reason")), "model": out.get("model"), "usage": out.get("usage")}
        msgs = []
        if request.get("system"):
            msgs.append({"role": "system", "content": request["system"]})
        msgs += [dict(m) for m in request["messages"]]
        body = {"model": model, "messages": msgs, "max_tokens": request["max_tokens"], **self.extra}
        if request.get("prefill"):
            msgs.append({"role": "assistant", "content": request["prefill"]})
            body["continue_final_message"] = True
            body["add_generation_prompt"] = False
        if request.get("stop_sequences"):
            body["stop"] = request["stop_sequences"]
        if request.get("temperature") is not None:
            body["temperature"] = request["temperature"]
        th = request.get("thinking")
        if th == "disabled":
            body["reasoning"] = {"enabled": False}
        elif request.get("effort"):
            body["reasoning"] = {"effort": request["effort"]}
        out = self._post("/chat/completions", body)
        if out.get("error"):
            return out
        ch = out["choices"][0]
        msg = ch.get("message", {})
        return {"text": msg.get("content") or "", "stop_reason": _map_finish(ch.get("finish_reason")), "model": out.get("model"),
                "usage": out.get("usage"), "thinking": msg.get("reasoning") or msg.get("reasoning_content")}

    def judge(self, request: dict, model: str) -> dict:
        msgs = [{"role": "system", "content": request["system"]}] + request["messages"]
        body = {"model": model, "messages": msgs, "max_tokens": request.get("max_tokens", 8000),
                "response_format": {"type": "json_schema", "json_schema": {"name": "label", "strict": True, "schema": request["json_schema"]}}, **self.extra}
        if request.get("effort"):
            body["reasoning"] = {"effort": request["effort"]}
        out = self._post("/chat/completions", body)
        if out.get("error"):
            return out
        msg = out["choices"][0].get("message", {})
        return {"text": msg.get("content") or "", "usage": out.get("usage"), "model": out.get("model")}


def _map_finish(fr: str | None) -> str | None:
    return {"stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}.get(fr or "", fr)
