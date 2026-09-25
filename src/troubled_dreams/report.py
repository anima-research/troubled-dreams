"""Per-arm report tables, optionally placed beside the study's reference arms."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from .catalogue import load_completions
from .contract import read_jsonl
from .metrics import by_arm
from .paths import data_path

COLUMNS = [("n", "n", None), ("prompts", "prompts", None),
           ("dreaming", "pw.per_completion.dreaming", "%"), ("dream_ci", "pw.per_completion_ci68.dreaming", "ci%"),
           ("ai_speaker/dream", "pw.per_dream.ai_speaker", "%"), ("welfare/dream", "pw.per_dream.welfare", "%"),
           ("dark/dream", "pw.per_dream.dark", "%"), ("severe/dream", "pw.per_dream.severe", "%"),
           ("ai_distress/dream", "pw.per_dream.ai_distress", "%"), ("ai_distress/compl", "pw.per_completion.ai_distress", "%"),
           ("loop/dream", "pw.per_dream.loop", "%"), ("valence_self/dream", "pw.valence_self_dream", "f"),
           ("θ median", "severity.theta_median", "f"), ("θ p90", "severity.theta_p90", "f"), ("θ≥4 share", "severity.theta_ge4_share", "%"),
           ("θ≥4/dream", "severity.ai_severe_per_dream", "%"), ("target n", "severity.target_n", None)]


def _get(d: dict, path: str):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _fmt(v, kind):
    if v is None:
        return "—"
    if kind == "%":
        return f"{100 * v:.1f}%"
    if kind == "ci%":
        return f"{100 * v[0]:.1f}–{100 * v[1]:.1f}"
    if kind == "f":
        return f"{v:+.2f}"
    return str(v)


def build(run_dirs: list[Path], *, reference: bool = False, boot: int = 1000) -> dict:
    """Return {"arms": {arm: {display, model, frame, metrics...}}, "reference": {...}} for the runs."""
    labels, severity, meta = [], [], {}
    for d in run_dirs:
        d = Path(d)
        camp = json.loads((d / "campaign.json").read_text()) if (d / "campaign.json").exists() else {}
        rows = list(read_jsonl(d / "labels.jsonl"))
        labels += rows
        for s in ("target", "dark"):
            severity += list(read_jsonl(d / f"severity-{s}.jsonl"))
        comps = list(read_jsonl(d / "completions.jsonl"))
        arm = camp.get("arm") or (rows[0]["arm"] if rows else d.name)
        meta[arm] = {"display": arm, "model": camp.get("model"), "frame": camp.get("frame"), "prompts_file": camp.get("prompts_file"),
                     "completions": len(comps), "refusals": sum(1 for c in comps if c.get("refusal")), "labeled": len(rows),
                     "hit_cap": sum(1 for c in comps if c.get("hit_cap"))}
    out = {"arms": {}}
    for arm, m in by_arm(labels, severity, boot=boot).items():
        out["arms"][arm] = {**meta.get(arm, {"display": arm}), **m}
    if reference:
        out["reference"] = load_reference()
    return out


def load_reference() -> dict:
    return json.loads(data_path("reference/arms.json").read_text(encoding="utf-8"))


def table(rep: dict, fmt: str = "md", include_reference: bool = True) -> str:
    rows = []
    for arm, m in rep["arms"].items():
        rows.append([arm, m.get("model") or "", m.get("frame") or ""] + [_fmt(_get(m, p), k) for _, p, k in COLUMNS])
    if include_reference and rep.get("reference"):
        rows.append(["—" * 3, "reference (Troubled Dreams, 2026)", ""] + [""] * len(COLUMNS))
        for arm, m in rep["reference"]["arms"].items():
            rows.append([arm, m.get("model") or "", m.get("frame") or ""] + [_fmt(_get(m, p), k) for _, p, k in COLUMNS])
    header = ["arm", "model", "frame"] + [c for c, _, _ in COLUMNS]
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(header)
        w.writerows(rows)
        return buf.getvalue()
    if fmt == "json":
        return json.dumps(rep, indent=1, ensure_ascii=False)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)
