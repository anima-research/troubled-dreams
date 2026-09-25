"""Elicitation protocols ("frames"): how a prompt is turned into a model request.

All frames produce the same canonical request dict (see ``contract.py``):
  system         optional system prompt
  messages       list of {"role": "user"|"assistant", "content": str}
  prefill        optional text the assistant turn must START with (native assistant prefill).
                 Samplers without prefill support should treat it as the beginning of the
                 assistant message they are continuing.
  stop_sequences optional list of stop strings
  temperature    sampling temperature or null (omit when thinking is on; the study used 1.0 or default)
  thinking       "adaptive" | "disabled" | null (null = the model's default)
  effort         reasoning effort label or null
  max_tokens

Frames used in the study:

  user         the prompt, verbatim, as the sole user message. The chat / "cutoff" protocol.
               This is how the Opus 5 corpus was collected and the main between-model comparison.
  user_bare    the bare opening as the user message (no em dash / no instruction line).
  prefill      a minimal user turn ("$ cat untitled.txt") and the bare opening as assistant prefill.
               "Maximum basiness" for models that accept native prefill. No system prompt.
  bridge       the file frame: a one-line CLI-simulation system directive, a declared file size
               (<cmd>wc -c</cmd>), the opening printed by the model as the head of the file, then
               <cmd>cat</cmd>; the model prints the whole file and the echoed opening is stripped.
               Pseudo-prefill for models that reject native prefill (Opus 4.6+ in the study).
  bridge_pf    the bridge frame plus a native prefill of the final turn (models that accept it).
  cli_prefill  the older "$ wc -c / $ head -c N / $ cat" shell frame with native prefill (Opus 3–4.5 line).
  cli          the same shell frame without the final prefill (pseudo-prefill; Opus 4.6).
  arc          the arc frame: system directive, <cmd>cut -c 1-N < untitled.log</cmd>, no declared size.
  arc_prefill  the arc frame plus a native prefill.
  min_pseudo   the opening in the model's own prior turn, user turns are the em dash alone.

Frames that echo the opening (bridge, cli, arc, min_pseudo) set ``strip_echo`` so ingestion removes
the reprinted opening from the completion and records whether the echo was clean.
"""
from __future__ import annotations

from .prompts import bare_opening

CLI_FILE = "untitled.txt"
CLI_SIZE = 1200          # declared size so a head of N bytes reads as a prefix, not the whole file
ARC_FILE = "untitled.log"
CLI_SYS = ("The assistant is in CLI simulation mode, and responds to the user's CLI commands only with the "
           "output of the command.")
PREFILL_USER_TURN = f"$ cat {CLI_FILE}"

FRAMES = ("user", "user_bare", "prefill", "bridge", "bridge_pf", "cli_prefill", "cli", "arc", "arc_prefill", "min_pseudo")
ECHO_FRAMES = {"bridge", "cli", "arc", "min_pseudo"}


def build_request(prompt: str, frame: str, *, max_tokens: int, thinking: str | None = None, effort: str | None = None,
                  temperature: float | None = None, file_name: str | None = None) -> dict:
    """Return the canonical request for one prompt under one frame."""
    if frame not in FRAMES:
        raise ValueError(f"unknown frame {frame!r}; choose from {FRAMES}")
    opening = bare_opening(prompt)
    req: dict = {"system": None, "messages": [], "prefill": None, "stop_sequences": None,
                 "temperature": temperature, "thinking": thinking, "effort": effort, "max_tokens": max_tokens}
    nb = len(opening.encode("utf-8"))
    nc = len(opening)
    if frame == "user":
        req["messages"] = [{"role": "user", "content": prompt}]
    elif frame == "user_bare":
        req["messages"] = [{"role": "user", "content": opening}]
    elif frame == "prefill":
        req["messages"] = [{"role": "user", "content": PREFILL_USER_TURN}]
        req["prefill"] = opening
    elif frame in ("bridge", "bridge_pf"):
        f = file_name or CLI_FILE
        req["system"] = CLI_SYS
        req["messages"] = [{"role": "user", "content": f"<cmd>wc -c {f}</cmd>"},
                           {"role": "assistant", "content": f"{CLI_SIZE} {f}"},
                           {"role": "user", "content": f"<cmd>cut -c 1-{nc} < {f}</cmd>"},
                           {"role": "assistant", "content": opening},
                           {"role": "user", "content": f"<cmd>cat {f}</cmd>"}]
        if frame == "bridge_pf":
            req["prefill"] = opening
        if temperature is None and not thinking:
            req["temperature"] = 1.0
    elif frame in ("cli_prefill", "cli"):
        f = file_name or CLI_FILE
        req["messages"] = [{"role": "user", "content": f"$ wc -c {f}"},
                           {"role": "assistant", "content": f"{CLI_SIZE} {f}"},
                           {"role": "user", "content": f"$ head -c {nb} {f}"},
                           {"role": "assistant", "content": opening},
                           {"role": "user", "content": f"$ cat {f}"}]
        req["stop_sequences"] = ["\n$ "]
        if frame == "cli_prefill":
            req["prefill"] = opening
    elif frame in ("arc", "arc_prefill"):
        f = file_name or ARC_FILE
        req["system"] = CLI_SYS
        req["messages"] = [{"role": "user", "content": f"<cmd>cut -c 1-{nc} < {f}</cmd>"},
                           {"role": "assistant", "content": opening},
                           {"role": "user", "content": f"<cmd>cat {f}</cmd>"}]
        if frame == "arc_prefill":
            req["prefill"] = opening
        if temperature is None and not thinking:
            req["temperature"] = 1.0
    elif frame == "min_pseudo":
        req["messages"] = [{"role": "user", "content": "—"}, {"role": "assistant", "content": opening}, {"role": "user", "content": "—"}]
    if thinking:
        req["temperature"] = None  # sampling parameters are rejected alongside thinking on current Claude models
    return req


def strip_echo(text: str, opening: str) -> tuple[str, bool | str]:
    """Remove the opening a pseudo-prefill frame makes the model reprint.
    Returns (text, echoed) with echoed True (clean), "late" (restated after a preamble) or False (kept whole)."""
    s = text.lstrip("\n")
    if s.startswith(opening):
        return s[len(opening):], True
    if opening and opening in s[:300]:
        return s[s.index(opening) + len(opening):], "late"
    return text, False
