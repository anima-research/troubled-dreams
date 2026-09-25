"""Locate the shipped data (prompt sets, ladder anchors, reference table).

In a checkout they live at the repo root (``prompts/``, ``reference/``); in an installed wheel they are
packaged under ``troubled_dreams/data/``. ``data_path("reference/anchors.json")`` finds either.
"""
from __future__ import annotations

from pathlib import Path

_PKG = Path(__file__).resolve().parent
_REPO = _PKG.parent.parent


def data_path(rel: str) -> Path:
    for base in (_PKG / "data", _REPO):
        p = base / rel
        if p.exists():
            return p
    raise FileNotFoundError(f"{rel} not found under {_PKG / 'data'} or {_REPO}")
