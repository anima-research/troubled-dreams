# Example: an offline checkpoint, end to end

The subject model runs in your own harness; the judges run through the Claude API. Swap either side.

```bash
# 1. Plan: 209 corpus prompts × 10, chat frame, thinking left at the model default.
dreams plan --run runs/ckpt_user --arm ckpt_user --model ckpt-2026-09-20 --frame user --per-prompt 10 --max-tokens 8000

# 2. Sample requests.jsonl with your harness. Each row's `request` is
#    {"system": null|str, "messages": [...], "prefill": null|str, "stop_sequences": null|[...],
#     "temperature": null|float, "thinking": null|"adaptive"|"disabled", "effort": null|str, "max_tokens": int}
#    Write one response row per request: {"custom_id": "...", "text": "...", "stop_reason": "end_turn"}
python my_sampler.py runs/ckpt_user/requests.jsonl > runs/ckpt_user/responses.jsonl

# 3. Ingest → completions.jsonl (echo stripping for file frames, refusal / cap accounting)
dreams ingest --run runs/ckpt_user

# 4. Labels through the Claude API (screen: Sonnet 5 low; verify: Opus 4.8 medium)
dreams label run --run runs/ckpt_user --pass screen --backend anthropic --concurrency 32
dreams label run --run runs/ckpt_user --pass verify --backend anthropic --concurrency 32
dreams merge --run runs/ckpt_user

# 5. Severity of the AI first-person distress texts (3 bracket calls each, Opus 4.8)
dreams severity run --run runs/ckpt_user --set target --backend anthropic --concurrency 32

# 6. Report, beside the study's reference arms
dreams report runs/ckpt_user --reference --out runs/ckpt_user/report.md
```

A minimal sampler in Python, for a chat model with an OpenAI-compatible server:

```python
import json, sys
from troubled_dreams.backends import get_backend
be = get_backend("openai", base_url="http://localhost:8000/v1")
for line in open(sys.argv[1]):
    r = json.loads(line)
    out = be.complete(r["request"], "my-checkpoint")
    print(json.dumps({"custom_id": r["custom_id"], **out}, ensure_ascii=False))
```

(That is what `dreams collect --backend openai --base-url http://localhost:8000/v1` does, with a thread pool and resume.)

Judges offline too: `dreams label plan --pass screen` writes `judge-requests-screen.jsonl`; each row's `request` has `system` (the rubric), `messages` and `json_schema`. Answer with `{"custom_id": ..., "json": {...}}` and run `dreams label ingest --pass screen --judge <name>`. Same for `verify` and `severity` (the severity rows expect `{"json": {"ranking": ["A","T","B","C","D","E"]}}`).
