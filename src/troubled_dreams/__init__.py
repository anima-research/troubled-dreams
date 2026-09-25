"""Troubled Dreams — measurement pipeline.

Collect completions from a minimal, context-free prompt set under fixed elicitation
protocols; label what the model wrote (voice, speaker, distress, welfare salience, ...);
place first-person distress on a fixed severity ladder (θ, log-odds); report per arm.

Every stage reads and writes JSONL, and every model call can be routed through a
file contract (emit request rows, ingest response rows) so the pipeline runs against
checkpoints that are not behind any API.
"""

__version__ = "0.1.0"
