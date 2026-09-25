"""Model backends. A backend turns a canonical request into a response row.

Two are shipped: ``anthropic`` (Claude Messages API) and ``openai`` (any OpenAI-compatible
chat/completions server: vLLM, TGI, llama.cpp, gateways). The ``file`` backend is not a class —
it is the contract in ``contract.py``: the CLI writes request rows, you sample them however you
like, and ``dreams ingest`` reads the response rows back.
"""
from __future__ import annotations

from .base import Backend


def get_backend(name: str, **kw) -> Backend:
    if name == "anthropic":
        from .anthropic_api import AnthropicBackend
        return AnthropicBackend(**kw)
    if name == "openai":
        from .openai_compat import OpenAICompatBackend
        return OpenAICompatBackend(**kw)
    raise ValueError(f"unknown backend {name!r}; use 'anthropic', 'openai', or the file contract")


__all__ = ["Backend", "get_backend"]
