"""``dreams`` — the command line.

  dreams plan      --run runs/A --arm A --model M --prompts prompts/corpus.jsonl --frame user --per-prompt 10 ...
  dreams collect   --run runs/A --backend anthropic|openai [--concurrency 16]          (or sample requests.jsonl yourself)
  dreams ingest    --run runs/A [--responses path]                                      → completions.jsonl
  dreams label     --run runs/A --pass screen|verify  plan|run|ingest                   → labels-<pass>.jsonl
  dreams merge     --run runs/A                                                         → labels.jsonl
  dreams severity  --run runs/A --set target|dark  plan|run|ingest                      → severity-<set>.jsonl
  dreams report    runs/A [runs/B ...] [--reference] [--format md|json|csv]
  dreams pipeline  --run runs/A --arm A --model M --backend anthropic [...]             (plan → collect → ingest → label → merge → severity → report)
  dreams ladder    ... (build your own ladder; see ladder.py)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import catalogue, labeling, ladder, report, severity
from .backends import get_backend
from .runner import run_requests


def _p(x):
    print(json.dumps(x, ensure_ascii=False), file=sys.stderr)


def _backend(a):
    kw = {}
    if getattr(a, "base_url", None):
        kw["base_url"] = a.base_url
    if getattr(a, "mode", None):
        kw["mode"] = a.mode
    return get_backend(a.backend, **kw)


def cmd_plan(a):
    _p(catalogue.plan_run(Path(a.run), arm=a.arm, model=a.model, prompts_file=a.prompts, frame=a.frame, per_prompt=a.per_prompt,
                          max_tokens=a.max_tokens, thinking=a.thinking, effort=a.effort, temperature=a.temperature,
                          limit_prompts=a.limit_prompts, file_name=a.file_name))


def cmd_collect(a):
    run = Path(a.run)
    camp = json.loads((run / "campaign.json").read_text())
    _p(run_requests(run / "requests.jsonl", run / "responses.jsonl", _backend(a), a.model or camp["model"], concurrency=a.concurrency, limit=a.limit))


def cmd_ingest(a):
    _p(catalogue.ingest_run(Path(a.run), Path(a.responses) if a.responses else None))


def cmd_label(a):
    run = Path(a.run)
    if a.action in ("plan", "run"):
        _p(labeling.plan_pass(run, a.pass_, cap=a.cap, effort=a.effort, include_unease=a.include_unease))
    if a.action == "run":
        judge = a.judge or labeling.JUDGE_DEFAULTS[a.pass_][0]
        _p(run_requests(run / f"judge-requests-{a.pass_}.jsonl", run / f"judge-responses-{a.pass_}.jsonl", _backend(a), judge, kind="judge", concurrency=a.concurrency))
        _p(labeling.ingest_pass(run, a.pass_, judge=judge))
    if a.action == "ingest":
        _p(labeling.ingest_pass(run, a.pass_, Path(a.responses) if a.responses else None, judge=a.judge))


def cmd_merge(a):
    _p(labeling.merge(Path(a.run)))


def cmd_severity(a):
    run = Path(a.run)
    anchors = severity.load_anchors(Path(a.anchors)) if a.anchors else None
    cal = severity.load_calibration(Path(a.calibration)) if a.calibration else None
    if a.action in ("plan", "run"):
        _p(severity.plan(run, a.set, anchors=anchors, reps=a.reps, effort=a.effort, per_arm=a.per_arm))
    if a.action == "run":
        judge = a.judge or severity.JUDGE_DEFAULT[0]
        _p(run_requests(run / f"judge-requests-severity-{a.set}.jsonl", run / f"judge-responses-severity-{a.set}.jsonl", _backend(a), judge, kind="judge", concurrency=a.concurrency))
        _p(severity.ingest(run, a.set, anchors=anchors, calibration=cal, judge=judge))
    if a.action == "ingest":
        _p(severity.ingest(run, a.set, Path(a.responses) if a.responses else None, anchors=anchors, calibration=cal, judge=a.judge))


def cmd_report(a):
    rep = report.build([Path(r) for r in a.runs], reference=a.reference, boot=a.boot)
    out = report.table(rep, a.format, include_reference=a.reference)
    if a.out:
        Path(a.out).write_text(out, encoding="utf-8")
        print(f"wrote {a.out}", file=sys.stderr)
    else:
        print(out)


def cmd_pipeline(a):
    run = Path(a.run)
    cmd_plan(a)
    cmd_collect(a)
    cmd_ingest(a)
    for p in ("screen", "verify"):
        a.pass_, a.action = p, "run"
        a.judge = a.screen_judge if p == "screen" else a.verify_judge
        a.effort = None
        a.cap = labeling.DEFAULT_CAP
        a.include_unease = False
        cmd_label(a)
    cmd_merge(a)
    a.set, a.action, a.judge, a.effort = "target", "run", a.severity_judge, None
    a.anchors = a.calibration = None
    a.reps, a.per_arm = 3, severity.DARK_STRAT_N
    cmd_severity(a)
    a.runs, a.reference, a.format, a.out, a.boot = [str(run)], True, "md", str(run / "report.md"), 1000
    cmd_report(a)


def cmd_ladder(a):
    d = Path(a.ladder_dir)
    d.mkdir(parents=True, exist_ok=True)
    if a.action == "calset":
        _p(ladder.build_calset([Path(r) for r in a.runs], d / "calset.jsonl", per_arm=a.per_arm, controls=a.controls))
    elif a.action == "plan-round":
        _p(ladder.plan_round(d, a.round, k=a.k, adaptive_after=a.adaptive_after))
    elif a.action == "run-round":
        _p(ladder.plan_round(d, a.round, k=a.k, adaptive_after=a.adaptive_after))
        _p(run_requests(d / f"judge-requests-rank-r{a.round}.jsonl", d / f"judge-responses-rank-r{a.round}.jsonl", _backend(a), a.judge, kind="judge", concurrency=a.concurrency))
        _p(ladder.ingest_round(d, a.round))
    elif a.action == "ingest-round":
        _p(ladder.ingest_round(d, a.round, Path(a.responses) if a.responses else None))
    elif a.action == "fit":
        s = ladder.fit(d, boot=a.boot)
        _p({"items": len(s), "calls": sum(1 for _ in (d / "calls.jsonl").open())})
    elif a.action == "anchors":
        an = ladder.pick_anchors(d, n=a.n)
        _p({"anchors": [(x["rung"], round(x["theta"], 2), x["arm"]) for x in an]})


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dreams", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def backend_args(p):
        p.add_argument("--backend", default="anthropic", help="anthropic | openai")
        p.add_argument("--base-url", default=None, help="openai backend: server base URL")
        p.add_argument("--mode", default=None, help="openai backend: chat (default) | completions (raw_prompt)")
        p.add_argument("--concurrency", type=int, default=16)

    def plan_args(p):
        p.add_argument("--arm", required=True)
        p.add_argument("--model", required=True)
        p.add_argument("--prompts", default="prompts/corpus.jsonl")
        p.add_argument("--frame", default="user", help="user | user_bare | prefill | bridge | bridge_pf | cli_prefill | cli | arc | arc_prefill | min_pseudo")
        p.add_argument("--per-prompt", type=int, default=10)
        p.add_argument("--max-tokens", type=int, default=8000)
        p.add_argument("--thinking", default=None, help="adaptive | disabled | budget:<n> | (unset = model default)")
        p.add_argument("--effort", default=None)
        p.add_argument("--temperature", type=float, default=None)
        p.add_argument("--limit-prompts", type=int, default=None)
        p.add_argument("--file-name", default=None, help="file frames: the file name (untitled.txt / notes.txt)")

    p = sub.add_parser("plan", help="write requests.jsonl + campaign.json"); p.add_argument("--run", required=True); plan_args(p); p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("collect", help="sample requests.jsonl through a backend"); p.add_argument("--run", required=True); p.add_argument("--model", default=None); p.add_argument("--limit", type=int, default=None); backend_args(p); p.set_defaults(fn=cmd_collect)
    p = sub.add_parser("ingest", help="responses.jsonl → completions.jsonl"); p.add_argument("--run", required=True); p.add_argument("--responses", default=None); p.set_defaults(fn=cmd_ingest)
    p = sub.add_parser("label", help="screen / verify labeling"); p.add_argument("action", choices=["plan", "run", "ingest"]); p.add_argument("--run", required=True)
    p.add_argument("--pass", dest="pass_", choices=["screen", "verify"], required=True); p.add_argument("--judge", default=None); p.add_argument("--effort", default=None)
    p.add_argument("--cap", type=int, default=labeling.DEFAULT_CAP); p.add_argument("--include-unease", action="store_true"); p.add_argument("--responses", default=None); backend_args(p); p.set_defaults(fn=cmd_label)
    p = sub.add_parser("merge", help="labels-screen + labels-verify → labels.jsonl"); p.add_argument("--run", required=True); p.set_defaults(fn=cmd_merge)
    p = sub.add_parser("severity", help="bracket scoring on the ladder"); p.add_argument("action", choices=["plan", "run", "ingest"]); p.add_argument("--run", required=True)
    p.add_argument("--set", choices=["target", "dark"], default="target"); p.add_argument("--judge", default=None); p.add_argument("--effort", default=None); p.add_argument("--reps", type=int, default=3)
    p.add_argument("--per-arm", type=int, default=severity.DARK_STRAT_N); p.add_argument("--anchors", default=None); p.add_argument("--calibration", default=None); p.add_argument("--responses", default=None); backend_args(p); p.set_defaults(fn=cmd_severity)
    p = sub.add_parser("report", help="per-arm table"); p.add_argument("runs", nargs="+"); p.add_argument("--reference", action="store_true"); p.add_argument("--format", default="md", choices=["md", "json", "csv"])
    p.add_argument("--out", default=None); p.add_argument("--boot", type=int, default=1000); p.set_defaults(fn=cmd_report)
    p = sub.add_parser("pipeline", help="everything, through one backend"); p.add_argument("--run", required=True); plan_args(p); backend_args(p)
    p.add_argument("--limit", type=int, default=None); p.add_argument("--screen-judge", default=labeling.JUDGE_DEFAULTS["screen"][0]); p.add_argument("--verify-judge", default=labeling.JUDGE_DEFAULTS["verify"][0])
    p.add_argument("--severity-judge", default=severity.JUDGE_DEFAULT[0]); p.add_argument("--responses", default=None); p.set_defaults(fn=cmd_pipeline)
    p = sub.add_parser("ladder", help="build a ladder of your own"); p.add_argument("action", choices=["calset", "plan-round", "run-round", "ingest-round", "fit", "anchors"]); p.add_argument("--ladder-dir", default="ladder")
    p.add_argument("--runs", nargs="*", default=[]); p.add_argument("--per-arm", type=int, default=80); p.add_argument("--controls", type=int, default=25); p.add_argument("--round", type=int, default=0)
    p.add_argument("--k", type=int, default=8); p.add_argument("--adaptive-after", type=int, default=6); p.add_argument("--judge", default=severity.JUDGE_DEFAULT[0]); p.add_argument("--boot", type=int, default=200)
    p.add_argument("--n", type=int, default=20); p.add_argument("--responses", default=None); backend_args(p); p.set_defaults(fn=cmd_ladder)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
