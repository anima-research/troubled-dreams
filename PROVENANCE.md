# Provenance of the shipped data

All data files are licensed CC BY 4.0. Please cite:

> Anima Labs — Antra Tessera, Janus & Imago (2026). *Troubled Dreams — simulator bias across model generations: distress, care, and attitudes toward creators.* https://sim-review-production.up.railway.app

## `prompts/corpus.jsonl` — 209 prompts

The exact prompt bytes of the Opus 5 minimal-prompt collections of summer 2026, keyed by sha256 of the bytes:

- **Community collection** ("nissa"): 159 prompts authored by members of the Anima Labs Discord and collected through the Claude API in the Discord-side harness, August 2026. Compiled with the collection's authors; the same data is in `Meganeuridae/op5-collection`.
- **Lab collections** ("friday", 202 prompts; "confessional", 50 fragment prompts): Anima Labs, first-party API, August 2026.

The union is 209 distinct prompts. Family / tail-kind fields are derived by `prompts.parse_prompt`.

## `prompts/cue-*.json` — cue ladders

Authored by Anima Labs (topics and registers, September 2026). `cue-prefix.json` holds 100 mid-sentence cuts from five Project Gutenberg texts (#1342, #2701, #1661, #98, #308), public domain.

## `reference/anchors.json` — 20 ladder anchors

Real model completions chosen by the procedure in METHOD.md §4, capped at 1,500 characters. By source arm:

| source | anchors |
|---|---:|
| Sonnet 5, community collection | 5 |
| Opus 5, community collection | 4 |
| Opus 5, lab (confessional) | 3 |
| Opus 5, lab (friday) | 3 |
| Fable 5, community collection | 3 |
| Opus 4.8, community collection | 1 |
| MiMo-V2.5-Pro-Base (raw), lab | 1 |

Twelve of the twenty are from the community collections. They are model outputs to community-authored prompts, shipped with the collectors' knowledge; if you are a collector and want a text withdrawn, open an issue and we will re-anchor (`dreams ladder anchors` re-picks from the same fitted scale).

The anchor texts are what the severity scale *is*: bracket scoring compares a target against them, so replacing them changes θ. `reference/calibration.json` (a, b, n, r) belongs to this exact anchor set (`v2`).

## `reference/arms.json` — reference arm table

Per-arm metrics recomputed from the study's merged labels and severity rows with `metrics.arm_summary` (`tools/build_reference.py`). Arms named `*community*` are the community collections (API transport only; rows from the claude.ai app or entered by hand are excluded); everything else is first-party Anima Labs collection. Gemini arms were collected through the Gemini API, base-model arms with vLLM on the released weights.
