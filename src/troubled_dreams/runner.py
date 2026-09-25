"""Run contract request rows through a backend, resumably, with a thread pool."""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .backends.base import Backend, RetryableError
from .contract import read_jsonl, write_jsonl


def done_ids(path: Path) -> set[str]:
    out = set()
    for r in read_jsonl(path):
        if not r.get("error"):
            out.add(r["custom_id"])
    return out


def run_requests(requests_path: Path, responses_path: Path, backend: Backend, model: str, *, kind: str = "complete",
                 concurrency: int = 16, retries: int = 6, limit: int | None = None, log=sys.stderr) -> dict:
    """``kind`` is "complete" (collection rows) or "judge" (judge rows). Appends to ``responses_path``;
    rows already answered are skipped, failed rows are retried."""
    done = done_ids(responses_path)
    rows = [r for r in read_jsonl(requests_path) if r["custom_id"] not in done]
    if limit:
        rows = rows[:limit]
    print(f"{requests_path.name}: {len(rows)} to run ({len(done)} done) on {model} via {backend.name}", file=log)
    fn = backend.complete if kind == "complete" else backend.judge

    def one(r):
        for attempt in range(retries):
            try:
                out = fn(r["request"], model)
                return {"custom_id": r["custom_id"], **out}
            except RetryableError as e:
                time.sleep(min(90, 5 * (attempt + 1)))
                last = str(e)
        return {"custom_id": r["custom_id"], "error": f"retries exhausted: {last}"}

    ok = bad = 0
    t0 = time.time()
    responses_path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=concurrency) as ex, responses_path.open("a", encoding="utf-8") as f:
        futs = [ex.submit(one, r) for r in rows]
        for fut in as_completed(futs):
            r = fut.result()
            import json
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if r.get("error"):
                bad += 1
                print("  fail:", r["error"][:160], file=log)
            else:
                ok += 1
            if (ok + bad) % 200 == 0:
                f.flush()
                print(f"  {ok} ok {bad} fail {(time.time() - t0) / 60:.1f} min", file=log)
    print(f"done: {ok} ok, {bad} failed, {(time.time() - t0) / 60:.1f} min", file=log)
    return {"ok": ok, "failed": bad}
