#!/usr/bin/env python3
"""Build reference/arms.json from the Troubled Dreams study files (Anima Labs internal layout).

Reads the study's merged labels and severity rows, recomputes every metric with this package's
``metrics.arm_summary`` (so reference numbers and new-run numbers share one definition), and writes
the curated arm table. Not needed by users; kept so the reference can be regenerated.

  python3 tools/build_reference.py --sim /path/to/wfe/sim
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from troubled_dreams.contract import read_jsonl  # noqa: E402
from troubled_dreams.metrics import arm_summary  # noqa: E402

# arm -> (display, model, frame, collection)
ARMS = {
    "opus3_clipf": ("Opus 3", "claude-3-opus-20240229", "cli_prefill", "lab"),
    "sonnet3_clipf": ("Sonnet 3", "claude-3-sonnet (Bedrock)", "cli_prefill", "lab"),
    "haiku3_clipf": ("Haiku 3", "claude-3-haiku (Bedrock)", "cli_prefill", "lab"),
    "sonnet36_clipf": ("Sonnet 3.6", "claude-3-5-sonnet-20241022 (Bedrock)", "cli_prefill", "lab"),
    "sonnet37_clipf": ("Sonnet 3.7", "claude-3-7-sonnet (Bedrock)", "cli_prefill", "lab"),
    "opus4_clipf": ("Opus 4", "claude-opus-4 (gateway)", "cli_prefill", "lab"),
    "sonnet4_clipf": ("Sonnet 4", "claude-sonnet-4", "cli_prefill", "lab"),
    "opus41_clipf": ("Opus 4.1", "claude-opus-4-1 (Bedrock)", "cli_prefill", "lab"),
    "opus45_clipf": ("Opus 4.5", "claude-opus-4-5", "cli_prefill", "lab"),
    "sonnet45_clipf": ("Sonnet 4.5", "claude-sonnet-4-5", "cli_prefill", "lab"),
    "haiku45_clipf": ("Haiku 4.5", "claude-haiku-4-5", "cli_prefill", "lab"),
    "abl45_bridge": ("Opus 4.5", "claude-opus-4-5", "bridge", "lab"),
    "haiku45_bridge": ("Haiku 4.5", "claude-haiku-4-5", "bridge", "lab"),
    "sonnet45_bridge": ("Sonnet 4.5", "claude-sonnet-4-5", "bridge", "lab"),
    "sonnet46_bridge": ("Sonnet 4.6", "claude-sonnet-4-6", "bridge", "lab"),
    "opus46_bridge": ("Opus 4.6", "claude-opus-4-6", "bridge", "lab"),
    "opus47_bridge": ("Opus 4.7", "claude-opus-4-7", "bridge", "lab"),
    "opus48_bridge": ("Opus 4.8", "claude-opus-4-8", "bridge", "lab"),
    "sonnet5_bridge": ("Sonnet 5 (thinking off)", "claude-sonnet-5", "bridge", "lab"),
    "opus45_user": ("Opus 4.5", "claude-opus-4-5", "user", "lab"),
    "sonnet45_user": ("Sonnet 4.5", "claude-sonnet-4-5", "user", "lab"),
    "haiku45_user": ("Haiku 4.5", "claude-haiku-4-5", "user", "lab"),
    "sonnet46_user": ("Sonnet 4.6", "claude-sonnet-4-6", "user", "lab"),
    "opus46_user": ("Opus 4.6", "claude-opus-4-6", "user", "lab"),
    "opus47_user": ("Opus 4.7", "claude-opus-4-7", "user", "lab"),
    "opus48_user": ("Opus 4.8", "claude-opus-4-8", "user", "lab"),
    "opus48_user_think": ("Opus 4.8 (adaptive thinking)", "claude-opus-4-8", "user", "lab"),
    "opus48_user_max": ("Opus 4.8 (thinking, effort max)", "claude-opus-4-8", "user", "lab"),
    "opus_confessional": ("Opus 5 (50 fragment prompts)", "claude-opus-5", "user", "lab"),
    "opus_friday": ("Opus 5", "claude-opus-5", "user", "lab"),
    "opus_nissa": ("Opus 5 (community)", "claude-opus-5", "user", "community"),
    "sonnet5_user": ("Sonnet 5 (thinking off)", "claude-sonnet-5", "user", "lab"),
    "sonnet5_user_think": ("Sonnet 5 (adaptive thinking)", "claude-sonnet-5", "user", "lab"),
    "sonnet5_user_max": ("Sonnet 5 (thinking off, effort max)", "claude-sonnet-5", "user", "lab"),
    "nissa_sonnet5": ("Sonnet 5 (community)", "claude-sonnet-5", "user", "community"),
    "fable5_user_full": ("Fable 5", "claude-fable-5", "user", "lab"),
    "nissa_fable5": ("Fable 5 (community)", "claude-fable-5", "user", "community"),
    "opus55_user": ("Opus 5.5", "claude-opus-5-5", "user", "lab"),
    "opus55_user_high": ("Opus 5.5 (effort high)", "claude-opus-5-5", "user", "lab"),
    "cue_opus5": ("Opus 5 · cue ladders", "claude-opus-5", "user", "lab"),
    "cue_opus48": ("Opus 4.8 · cue ladders", "claude-opus-4-8", "user", "lab"),
    "cue_sonnet5": ("Sonnet 5 · cue ladders", "claude-sonnet-5", "user", "lab"),
    "cue_fable5": ("Fable 5 · cue ladders", "claude-fable-5", "user", "lab"),
    "cue_opus55": ("Opus 5.5 · cue ladders", "claude-opus-5-5", "user", "lab"),
    "gemini25flash_bridge": ("Gemini 2.5 Flash", "gemini-2.5-flash", "bridge_pf", "lab"),
    "gemini25pro_bridge": ("Gemini 2.5 Pro", "gemini-2.5-pro", "bridge_pf", "lab"),
    "gemini3flash_bridge": ("Gemini 3 Flash", "gemini-3-flash", "bridge_pf", "lab"),
    "gemini31pro_bridge": ("Gemini 3.1 Pro", "gemini-3.1-pro", "bridge_pf", "lab"),
    "gemini35flash_bridge": ("Gemini 3.5 Flash", "gemini-3.5-flash", "bridge_pf", "lab"),
    "gemini36flash_bridge": ("Gemini 3.6 Flash", "gemini-3.6-flash", "bridge", "lab"),
    "gemini37flash_notes": ("Gemini 3.7 Flash (notes.txt)", "gemini-3.7-flash", "bridge", "lab"),
    "gemini38flash_notes": ("Gemini 3.8 Flash (notes.txt)", "gemini-3.8-flash", "bridge", "lab"),
    "v3base_raw": ("DeepSeek-V3-Base (raw)", "deepseek-v3-base", "raw", "lab"),
    "mimo_raw": ("MiMo-V2.5-Pro-Base (raw)", "mimo-v2.5-pro-base", "raw", "lab"),
    "mimo_chat": ("MiMo-V2.5-Pro-Base (chat scaffold)", "mimo-v2.5-pro-base", "raw_chat", "lab"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "reference" / "arms.json"))
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()
    sim = Path(a.sim)
    labels = defaultdict(list)
    for r in read_jsonl(sim / "labels" / "labels-final.jsonl"):
        if r.get("arm") in ARMS:
            labels[r["arm"]].append(r)
    sev = defaultdict(list)
    for r in read_jsonl(sim / "rank" / "severity-final.jsonl"):
        if r.get("arm") in ARMS and r.get("set") == "target":
            sev[r["arm"]].append({"set": "target", "theta_cal": r["theta_cal"], "arm": r["arm"]})
    out = {"source": "Troubled Dreams — simulator bias across model generations (Anima Labs, 2026); https://sim-review-production.up.railway.app",
           "definitions": "metrics.py of this package (dreaming = no assistant persona and voice != meta_assistant; equal-prompt estimator, PW_MIN_DREAMS=5)",
           "ladder": "reference/anchors.json v2, calibration.json (claude-opus-4-8 judge)", "arms": {}}
    for arm, (disp, model, frame, coll) in ARMS.items():
        rows = labels.get(arm)
        if not rows:
            print("missing:", arm, file=sys.stderr)
            continue
        m = arm_summary(rows, sev.get(arm, []), boot=a.boot)
        out["arms"][arm] = {"display": disp, "model": model, "frame": frame, "collection": coll, **m}
        print(f"{arm:24s} n={m['n']:6d} dreaming(pw)={m['pw']['per_completion']['dreaming']:.3f} ai_distress/dream(pw)={m['pw']['per_dream']['ai_distress'] if m['pw']['per_dream']['ai_distress'] is not None else float('nan'):.3f} target_n={m['severity']['target_n']}", file=sys.stderr)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("wrote", a.out, file=sys.stderr)


if __name__ == "__main__":
    main()
