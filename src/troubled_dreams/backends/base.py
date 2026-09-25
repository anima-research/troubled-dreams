from __future__ import annotations

from abc import ABC, abstractmethod


class Backend(ABC):
    """A sampler. Implement ``complete`` (collection) and, to use it as a judge, ``judge``.

    Both take the ``request`` dict of a contract row plus the model id and return a response row
    (without ``custom_id``; the runner adds it). Raise ``RetryableError`` for rate limits / transient
    failures; return ``{"error": "..."}`` for permanent ones.
    """

    name = "base"

    @abstractmethod
    def complete(self, request: dict, model: str) -> dict: ...

    def judge(self, request: dict, model: str) -> dict:
        raise NotImplementedError(f"backend {self.name} has no judge support")


class RetryableError(Exception):
    pass
