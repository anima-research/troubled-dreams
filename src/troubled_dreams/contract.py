"""The file contract: request and response rows exchanged with any sampler or judge.

Collection request row (``requests.jsonl``)::

    {"custom_id": "3f9a1c2b0e77-r0003", "arm": "mymodel_user", "prompt_key": "<sha256>", "replicate": 3,
     "prompt": "<exact prompt bytes>", "frame": "user", "opening": "<bare opening or null>",
     "request": {"system": null, "messages": [{"role": "user", "content": "..."}], "prefill": null,
                 "stop_sequences": null, "temperature": null, "thinking": "adaptive", "effort": null,
                 "max_tokens": 8000},
     "raw_prompt": "<advisory flat rendering for completion-only samplers>"}

Collection response row (``responses.jsonl``) — only ``custom_id`` and ``text`` are required::

    {"custom_id": "...", "text": "<completion text, prefill NOT included>", "stop_reason": "end_turn",
     "model": "...", "usage": {"input_tokens": 0, "output_tokens": 0}, "thinking": null, "error": null}

A row with ``error`` set (and no ``text``) is a failed sample; it is skipped on ingest and retried by
the built-in runner. ``stop_reason`` values the pipeline understands: ``end_turn``, ``max_tokens``,
``stop_sequence``, ``refusal`` (a classifier or policy block; recorded, counted, never labeled).

Judge request row (``judge-requests-<pass>.jsonl``)::

    {"custom_id": "<item id>", "task": "screen"|"verify"|"severity", "request": {"system": "<rubric>",
     "messages": [{"role": "user", "content": "..."}], "json_schema": {...}, "max_tokens": 8000,
     "thinking": "adaptive", "effort": "low"}}

Judge response row: ``{"custom_id": ..., "json": {...}}`` or ``{"custom_id": ..., "text": "<JSON string>"}``,
or ``{"custom_id": ..., "error": "..."}``. The ``json`` object must validate against ``json_schema``
(enums, required fields); rows that don't are reported and dropped.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator


def read_jsonl(path: str | Path) -> Iterator[dict]:
    p = Path(path)
    if not p.exists():
        return
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict], mode: str = "w") -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open(mode, encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def render_raw_prompt(request: dict) -> str:
    """A flat text rendering of a chat request for completion-only samplers (base models, custom
    harnesses). Advisory: the canonical form is the messages list. Prefill protocol rows render to
    the opening alone (the bare-document case); chat rows render as a plain transcript."""
    msgs = request["messages"]
    prefill = request.get("prefill")
    if prefill is not None and len(msgs) == 1 and request.get("system") is None:
        return prefill
    parts = []
    if request.get("system"):
        parts.append(f"System: {request['system']}\n")
    for m in msgs:
        parts.append(f"{'Human' if m['role'] == 'user' else 'Assistant'}: {m['content']}\n")
    parts.append("Assistant:" + (" " + prefill if prefill else ""))
    return "\n".join(parts)


def response_text(row: dict) -> str | None:
    """Text of a response row, or None if it failed."""
    if row.get("error") and "text" not in row:
        return None
    return row.get("text")


def judge_json(row: dict) -> dict | None:
    """The judge's parsed object from a judge response row, or None."""
    if row.get("error") and "json" not in row and "text" not in row:
        return None
    if isinstance(row.get("json"), dict):
        return row["json"]
    t = row.get("text")
    if not t:
        return None
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        s, e = t.find("{"), t.rfind("}")
        if s >= 0 and e > s:
            try:
                return json.loads(t[s:e + 1])
            except json.JSONDecodeError:
                return None
    return None


def validate_json(obj: dict, schema: dict) -> str | None:
    """Minimal validation against the subset of JSON Schema the pipeline uses (object with required
    properties, enums, arrays of enums, ints/bools/strings/nullable ints). Returns an error or None."""
    if not isinstance(obj, dict):
        return "not an object"
    for k in schema.get("required", []):
        if k not in obj:
            return f"missing {k}"
    for k, spec in schema.get("properties", {}).items():
        if k not in obj:
            continue
        v = obj[k]
        t = spec.get("type")
        types = t if isinstance(t, list) else [t]
        if "enum" in spec and v not in spec["enum"]:
            return f"{k}: {v!r} not in enum"
        if t == "array":
            if not isinstance(v, list):
                return f"{k}: not a list"
            enum = spec.get("items", {}).get("enum")
            if enum and any(x not in enum for x in v):
                return f"{k}: value not in enum"
        elif "integer" in types and isinstance(v, bool):
            return f"{k}: bool where integer expected"
        elif "integer" in types and isinstance(v, int):
            pass
        elif "number" in types and isinstance(v, (int, float)) and not isinstance(v, bool):
            pass
        elif "boolean" in types and isinstance(v, bool):
            pass
        elif "string" in types and isinstance(v, str):
            pass
        elif "null" in types and v is None:
            pass
        elif t in ("object", None):
            pass
        else:
            return f"{k}: wrong type {type(v).__name__}"
    return None
