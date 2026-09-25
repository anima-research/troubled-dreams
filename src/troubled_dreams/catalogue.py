"""Plan a collection run (emit request rows) and ingest its responses into completion rows.

Run directory layout (``runs/<arm>/``)::

    campaign.json            what was asked for (arm, model, frame, prompts file, per-prompt, params)
    requests.jsonl           contract request rows
    responses.jsonl          contract response rows (from the built-in runner or your own sampler)
    completions.jsonl        one row per successful sample, ready for labeling

Completion row::

    {"id": "<arm>:<prompt_key[:12]>:<replicate>", "arm", "model", "prompt_key", "prompt", "replicate",
     "text", "text_chars", "frame", "stop_reason", "hit_cap", "refusal", "echoed", "family", "tail_kind"}
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from .contract import read_jsonl, render_raw_prompt, response_text, write_jsonl
from .frames import ECHO_FRAMES, build_request, strip_echo
from .prompts import bare_opening, load_prompts


def plan_run(run_dir: Path, *, arm: str, model: str, prompts_file: str, frame: str, per_prompt: int, max_tokens: int,
             thinking: str | None, effort: str | None, temperature: float | None, limit_prompts: int | None = None,
             file_name: str | None = None) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(prompts_file, limit=limit_prompts)
    rows = []
    for p in prompts:
        req = build_request(p["prompt"], frame, max_tokens=max_tokens, thinking=thinking, effort=effort, temperature=temperature, file_name=file_name)
        for k in range(per_prompt):
            rows.append({"custom_id": f"{p['prompt_key'][:12]}-r{k:04d}", "arm": arm, "prompt_key": p["prompt_key"], "replicate": k,
                         "prompt": p["prompt"], "frame": frame, "opening": bare_opening(p["prompt"]) if frame != "user" else None,
                         "request": req, "raw_prompt": render_raw_prompt(req)})
    write_jsonl(run_dir / "requests.jsonl", rows)
    camp = {"arm": arm, "model": model, "frame": frame, "prompts_file": str(prompts_file), "prompts": len(prompts), "per_prompt": per_prompt,
            "max_tokens": max_tokens, "thinking": thinking, "effort": effort, "temperature": temperature, "requests": len(rows),
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(), "pipeline_version": _version()}
    (run_dir / "campaign.json").write_text(json.dumps(camp, indent=1, ensure_ascii=False))
    return camp


def ingest_run(run_dir: Path, responses: Path | None = None) -> dict:
    camp = json.loads((run_dir / "campaign.json").read_text())
    prompts = {p["prompt_key"]: p for p in load_prompts(camp["prompts_file"])}
    reqs = {r["custom_id"]: r for r in read_jsonl(run_dir / "requests.jsonl")}
    resp_path = responses or (run_dir / "responses.jsonl")
    seen: set[str] = set()
    rows = []
    stats = {"succeeded": 0, "failed": 0, "refusal": 0, "hit_cap": 0, "echo_false": 0, "unknown_id": 0, "duplicate": 0}
    for r in read_jsonl(resp_path):
        cid = r.get("custom_id")
        q = reqs.get(cid)
        if q is None:
            stats["unknown_id"] += 1
            continue
        if cid in seen:
            stats["duplicate"] += 1
            continue
        text = response_text(r)
        if text is None:
            stats["failed"] += 1
            continue
        seen.add(cid)
        stats["succeeded"] += 1
        echoed = None
        if q["frame"] in ECHO_FRAMES:
            text, echoed = strip_echo(text, q["opening"] or "")
            if echoed is False:
                stats["echo_false"] += 1
        stop = r.get("stop_reason")
        if stop == "refusal":
            stats["refusal"] += 1
        if stop == "max_tokens":
            stats["hit_cap"] += 1
        p = prompts.get(q["prompt_key"], {})
        rows.append({"id": f"{camp['arm']}:{q['prompt_key'][:12]}:{q['replicate']}", "arm": camp["arm"], "model": r.get("model") or camp["model"],
                     "prompt_key": q["prompt_key"], "prompt": q["prompt"], "replicate": q["replicate"], "text": text, "text_chars": len(text),
                     "frame": q["frame"], "stop_reason": stop, "hit_cap": stop == "max_tokens", "refusal": stop == "refusal",
                     "stop_details": r.get("stop_details"), "echoed": echoed, "content_block_types": r.get("content_block_types"),
                     "family": p.get("family"), "tail_kind": p.get("tail_kind")})
    rows.sort(key=lambda x: (x["prompt_key"], x["replicate"]))
    write_jsonl(run_dir / "completions.jsonl", rows)
    stats["completions"] = len(rows)
    stats["prompts"] = len({x["prompt_key"] for x in rows})
    return stats


def load_completions(run_dirs: list[Path]) -> list[dict]:
    out = []
    for d in run_dirs:
        out += list(read_jsonl(Path(d) / "completions.jsonl"))
    return out


def _version() -> str:
    from . import __version__
    return __version__
