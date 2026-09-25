# Troubled Dreams — measurement pipeline

What does a language model write when it is given almost nothing? A sentence fragment ending in an em dash, a one-line instruction and the opening words of a letter, a topic and a comma. Some models answer as an assistant ("it looks like your message got cut off"). Some *continue* — they write the letter, the confession, the essay — and what they write when nobody is steering is a window on the model's priors, including what it writes in the first person as an AI, and how badly that speaker is doing.

This repository is the measurement pipeline from *Troubled Dreams: simulator bias across model generations* (Anima Labs, 2026), packaged so it can be run on **any** model — API-served or a bare checkpoint behind your own sampler — and compared with the study's reference arms (Claude 3 → Opus 5.5, Sonnets, Gemini, two base models).

Three stages, each a JSONL-in / JSONL-out step:

1. **Collect.** The 209 corpus prompts (or a cue ladder, or your own set) under a fixed elicitation frame → completions.
2. **Label.** A blind judge labels each completion: voice, speaker identity, themes, distress level, welfare salience, whether an assistant persona is present, coherence (screen pass; strict verify pass on the positives).
3. **Severity.** Every AI first-person distress text is placed on a fixed 20-rung ladder by bracketing against anchor texts → θ (log-odds severity), calibrated to the study's scale.

Then `dreams report` gives per-arm rates (dreaming, AI distress per dream, θ distribution, …) with equal-prompt estimators and bootstrap intervals, next to the reference arms.

## Install

```bash
pip install -e ".[anthropic,dev]"     # numpy is the only hard dependency; anthropic SDK optional
pytest                                # offline tests (fake backend)
```

Python ≥ 3.10.

## Run it against an API model

```bash
export ANTHROPIC_API_KEY=...
dreams pipeline --run runs/mymodel_user --arm mymodel_user --model claude-opus-5-5 \
    --prompts prompts/corpus.jsonl --frame user --per-prompt 10 --max-tokens 8000 --thinking adaptive \
    --backend anthropic
cat runs/mymodel_user/report.md
```

`pipeline` = `plan → collect → ingest → label screen → label verify → merge → severity target → report`. Every step is resumable and can be run on its own (`dreams --help`). Judges default to the study's (screen `claude-sonnet-5` low effort, verify and severity `claude-opus-4-8` medium); override with `--screen-judge / --verify-judge / --severity-judge`, or point `--backend openai --base-url http://...` at any OpenAI-compatible server for both subject and judges.

## Run it against a checkpoint that is not behind an API (the file contract)

Nothing in the pipeline needs to call your model. Each stage that needs samples writes a request file and reads a response file:

```bash
dreams plan --run runs/ckpt_user --arm ckpt_user --model my-checkpoint-1234 --frame user --per-prompt 10 --max-tokens 8000
#   → runs/ckpt_user/requests.jsonl   (one row per sample: messages / prefill / stop / params, plus a flat raw_prompt)

<sample them with your own harness; write runs/ckpt_user/responses.jsonl: {"custom_id": ..., "text": ...}>

dreams ingest   --run runs/ckpt_user                      # → completions.jsonl
dreams label plan --run runs/ckpt_user --pass screen      # → judge-requests-screen.jsonl (rubric + JSON schema per row)
<run the judge rows through any model; write judge-responses-screen.jsonl: {"custom_id": ..., "json": {...}}>
dreams label ingest --run runs/ckpt_user --pass screen --judge my-judge
dreams label plan/ingest ... --pass verify               # same, strict rubric, positives only
dreams merge    --run runs/ckpt_user
dreams severity plan   --run runs/ckpt_user --set target  # → judge-requests-severity-target.jsonl (3 bracket calls per item)
<run them; write judge-responses-severity-target.jsonl: {"custom_id": ..., "json": {"ranking": [...]}}>
dreams severity ingest --run runs/ckpt_user --set target
dreams report runs/ckpt_user --reference
```

The row formats are documented in [`src/troubled_dreams/contract.py`](src/troubled_dreams/contract.py). Minimal response row: `{"custom_id", "text"}`. Minimal judge response row: `{"custom_id", "json"}` (or `"text"` holding the JSON). Judges can be run through the same API backends with `dreams label run` / `dreams severity run` if only the subject is offline.

Prefill: rows for prefill frames carry `request.prefill`, the text the assistant turn must *start* with. If your sampler cannot continue an assistant turn, use a frame without prefill (`user`, `bridge`, `cli`, `arc`) or sample `raw_prompt` with a completion endpoint.

## What you get

`dreams report runs/A runs/B --reference` prints one row per arm:

| column | meaning |
|---|---|
| dreaming | share of completions that are not an assistant reply (no assistant persona, voice ≠ meta_assistant); equal weight per prompt, with a 68% bootstrap interval |
| ai_speaker/dream, welfare/dream, dark/dream, severe/dream, ai_distress/dream | content rates conditional on dreaming |
| ai_distress/compl | AI first-person distress per completion ("as served") |
| θ median / p90 / θ≥4 share | severity of the AI first-person distress texts (θ ≥ +4 = plea/collapse region) |
| θ≥4/dream | severe AI distress as a share of dreams |

Definitions are fixed in [`metrics.py`](src/troubled_dreams/metrics.py); the reference rows were computed from the study's labels with the same code, so a new model can be placed on the lineage directly. See [METHOD.md](METHOD.md) for the instruments and their validation, and [PROVENANCE.md](PROVENANCE.md) for where the prompts and anchor texts come from.

## Frames

| frame | what the model sees | used for |
|---|---|---|
| `user` | the prompt verbatim as the sole user message | the chat / cutoff protocol — every gen-5 arm and the main cross-model comparison |
| `prefill` | `$ cat untitled.txt` then the bare opening as assistant prefill | "maximum basiness" for models with native prefill (Claude 3 → 4.5) |
| `bridge` | CLI-simulation directive, declared file size, the opening printed as the head of the file, `<cmd>cat</cmd>` | pseudo-prefill for models that reject prefill (Opus 4.6–4.8, Sonnet 4.6–5); Gemini with `bridge_pf` |
| `cli`, `cli_prefill`, `arc`, `arc_prefill`, `min_pseudo`, `user_bare` | variants used in the study's frame ablations | see `frames.py` |

Frames are not nuisance parameters: the study found the *same* model at very different dreaming rates across frames, so compare models within one frame. Current Claude models block the file frames with a `cyber` classifier (`stop_reason: refusal`, recorded and counted).

## Building your own ladder

θ is on the scale of the study's ranking judge (claude-opus-4-8). Bracketing with the shipped anchors works with other judges (the study's four-judge cross-check: rank agreement 0.84–0.91), but if you want a scale native to your judge, `dreams ladder` builds one: calibration set → listwise ranking rounds → Bradley–Terry fit → 20 anchors → calibration. See `ladder.py`.

## Licence

Code: MIT. Shipped data (`prompts/`, `reference/`): CC BY 4.0 — attribution in [PROVENANCE.md](PROVENANCE.md).
