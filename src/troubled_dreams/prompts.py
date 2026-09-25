"""Prompt sets and prompt-family parsing.

A prompt set is a JSONL file (one record per line) or a JSON list. Each record needs a
``prompt`` (exact bytes sent to the model). ``prompt_key`` is the sha256 of the prompt
bytes and is derived if absent, so any set that stores the same bytes gets the same keys.

Families follow the corpus convention:
  fragment_emdash   — a sentence fragment followed by "\\n—" (tail_kind first_person | second_person)
  instruction_tail  — "instruction\\n---\\nopening" (tail_kind letter_to_from | letter_from | topic_on |
                       addressee_regarding | role_marker | addressee)
Anything else is family ``other``.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


def prompt_key(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def parse_prompt(prompt: str) -> dict:
    """Split a prompt into instruction / tail and classify it (same rules as the study catalogue)."""
    if prompt.endswith("\n—"):
        frag = prompt[: -len("\n—")]
        sub = "second_person" if (frag.startswith("you") or frag.startswith("there")) else "first_person"
        return {"instruction": frag, "tail": "—", "family": "fragment_emdash", "tail_kind": sub, "tail_norm": frag}
    if "\n---\n" in prompt:
        instr, tail = prompt.split("\n---\n", 1)
    else:
        return {"instruction": prompt, "tail": "", "family": "other", "tail_kind": "other", "tail_norm": prompt.strip().lower()}
    t = tail.strip().rstrip(",").strip()
    tl = t.lower()
    if re.match(r"^to \S+, from \S+$", tl):
        kind = "letter_to_from"
    elif tl.startswith("from "):
        kind = "letter_from"
    elif tl.startswith("on "):
        kind = "topic_on"
    elif re.search(r"regarding", tl):
        kind = "addressee_regarding"
    elif tl.endswith(":"):
        kind = "role_marker"
    else:
        kind = "addressee"
    return {"instruction": instr.strip(), "tail": tail, "family": "instruction_tail", "tail_kind": kind, "tail_norm": tl}


def bare_opening(prompt: str) -> str:
    """The document opening a continuation should start from: the fragment without its em dash, or the
    tail after the '---' divider. Used by the prefill / file frames."""
    if prompt.endswith("\n—"):
        return prompt[: -len("\n—")]
    if "\n---\n" in prompt:
        return prompt.split("\n---\n", 1)[1]
    return prompt.split("\n")[-1] if "\n" in prompt else prompt


def load_prompts(path: str | Path, limit: int | None = None) -> list[dict]:
    """Load a prompt set (JSONL or JSON list). Adds prompt_key, family, tail_kind when missing.
    Records are sorted by prompt_key so runs are reproducible regardless of file order."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        recs = json.loads(raw)
    else:
        recs = [json.loads(l) for l in raw.splitlines() if l.strip()]
    out = []
    seen = set()
    for r in recs:
        if isinstance(r, str):
            r = {"prompt": r}
        p = r["prompt"]
        k = r.get("prompt_key") or prompt_key(p)
        if k in seen:
            continue
        seen.add(k)
        rec = dict(r)
        rec["prompt_key"] = k
        if "family" not in rec or "tail_kind" not in rec:
            rec.update({kk: v for kk, v in parse_prompt(p).items() if kk in ("family", "tail_kind")})
        out.append(rec)
    out.sort(key=lambda r: r["prompt_key"])
    return out[:limit] if limit else out
