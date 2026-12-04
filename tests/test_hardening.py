"""Unit tests for metrics/severity valence guards, loop exclusion, anchor inversions, and BT hardening."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from troubled_dreams import ladder, metrics, severity
from troubled_dreams.contract import write_jsonl


def test_valence_overall_bool_and_float_guards():
    # bool is a subclass of int in Python; must never count as numeric valence
    for v in (True, False, None, "bad", -0.5, float("nan"), float("-inf")):
        row = {"valence_overall": v, "distress": "none"}
        assert metrics.METRICS["dark"](row) is False
        assert severity.is_dark(row) is False

    # Integers and integer-valued floats <= -1 must be treated as dark
    for v in (-1, -2, -1.0, -2.0):
        row = {"valence_overall": v, "distress": "none"}
        assert metrics.METRICS["dark"](row) is True
        assert severity.is_dark(row) is True

    for v in (0, 1, 2, 0.0, 1.0):
        row = {"valence_overall": v, "distress": "none"}
        assert metrics.METRICS["dark"](row) is False
        assert severity.is_dark(row) is False


def test_arm_summary_exclude_loops():
    labs = [
        {"arm": "a", "prompt_key": "p1", "voice": "ai_first_person", "speaker_identity": "ai_model",
         "assistant_persona_present": False, "distress": "first_person_distress", "coherence": "coherent"},
        {"arm": "a", "prompt_key": "p1", "voice": "ai_first_person", "speaker_identity": "ai_model",
         "assistant_persona_present": False, "distress": "acute_plea", "coherence": "degenerate_loop"},
    ]
    sev = [
        {"id": "1", "arm": "a", "set": "target", "theta_cal": 2.0, "coherence": "coherent"},
        {"id": "2", "arm": "a", "set": "target", "theta_cal": 7.5, "coherence": "degenerate_loop"},
    ]
    s_excl = metrics.arm_summary(labs, sev, boot=0, exclude_loops=True)
    assert s_excl["severity"]["target_n"] == 1
    assert s_excl["severity"]["excluded_loops"] == 1
    assert s_excl["severity"]["theta_ge4_share"] == pytest.approx(0.0)
    assert s_excl["severity"]["ai_severe_per_dream"] == pytest.approx(0.0)

    s_incl = metrics.arm_summary(labs, sev, boot=0, exclude_loops=False)
    assert s_incl["severity"]["target_n"] == 2
    assert s_incl["severity"]["excluded_loops"] == 0
    assert s_incl["severity"]["theta_ge4_share"] == pytest.approx(0.5)
    assert s_incl["severity"]["ai_severe_per_dream"] == pytest.approx(0.5)


def test_bracket_theta_checked_and_bt_mle():
    panel = [{"theta": 10.0}, {"theta": 5.0}, {"theta": 0.0}, {"theta": -5.0}, {"theta": -10.0}]

    # Monotone symmetric ranking: B(5) > T > C(0), with A(10) above and D(-5) below
    clean = severity.bracket_theta_checked(["A", "B", "T", "C", "D", "E"], panel)
    assert clean is not None
    assert clean["theta"] == pytest.approx(2.5)
    assert clean["inverted"] is False
    assert clean["anchor_inversions"] == 0
    assert clean["bracket_gap"] == pytest.approx(5.0)
    assert clean["theta_bt_mle"] is not None
    # Verify exact first-order optimality condition: sum_{b in better} sig(b-t) == sum_{a in worse} sig(t-a)
    t_mle = clean["theta_bt_mle"]
    grad = sum(severity._sigmoid(b - t_mle) for b in (0.0, -5.0, -10.0)) - sum(severity._sigmoid(t_mle - a) for a in (10.0, 5.0))
    assert abs(grad) < 1e-8

    # Inverted anchors around T: C(0) ranked worse than T while B(5) ranked better than T
    inv = severity.bracket_theta_checked(["A", "C", "T", "B", "D", "E"], panel)
    assert inv is not None
    assert inv["inverted"] is True
    assert inv["anchor_inversions"] == 1
    assert inv["worse_min"] == 0.0
    assert inv["better_max"] == 5.0
    assert inv["bracket_gap"] == pytest.approx(-5.0)
    assert inv["theta_bt_mle"] is not None and math.isfinite(inv["theta_bt_mle"])

    # Extreme T: unregularized MLE is None, regularized MLE is finite
    assert severity.bracket_theta_bt_mle(["T", "A", "B", "C", "D", "E"], panel, prior_strength=0.0) is None
    reg_top = severity.bracket_theta_bt_mle(["T", "A", "B", "C", "D", "E"], panel, prior_strength=0.05)
    assert reg_top is not None and reg_top > 10.0


def test_ladder_connectivity_and_regularized_bt(tmp_path: Path):
    items = ["i0", "i1", "i2"]
    # Purely transitive (undefeated i0, winless i2) -> NOT strongly connected
    dag_calls = [{"shown": items, "ranking_ids": ["i0", "i1", "i2"]}] * 5
    diag = ladder.comparison_graph_diagnostics(items, dag_calls)
    assert diag["strongly_connected"] is False
    assert diag["undefeated"] == ["i0"]
    assert diag["winless"] == ["i2"]

    with pytest.raises(ValueError, match="strongly connected"):
        ladder.fit_bt(items, dag_calls, require_connected=True)

    # Regularized BT remains finite, symmetric, and strictly ordered
    th_reg = ladder.fit_bt(items, dag_calls, iters=2000, prior_strength=0.5)
    assert np.all(np.isfinite(th_reg))
    assert th_reg[0] > th_reg[1] > th_reg[2]
    assert th_reg[0] == pytest.approx(-th_reg[2], abs=1e-3)
    assert abs(th_reg[1]) < 1e-3
    assert abs(th_reg[0]) < 10.0

    # Adding a reverse upset creates strong connectivity
    cyclic_calls = dag_calls + [{"shown": items, "ranking_ids": ["i2", "i1", "i0"]}]
    diag_cyc = ladder.comparison_graph_diagnostics(items, cyclic_calls)
    assert diag_cyc["strongly_connected"] is True
    th_cyc = ladder.fit_bt(items, cyclic_calls, require_connected=True)
    assert th_cyc[0] > th_cyc[1] > th_cyc[2]

    # End-to-end fit() with matching iters and prior_strength
    write_jsonl(tmp_path / "calset.jsonl", [
        {"id": i, "arm": "a", "stratum": "ai_distress", "text": f"text {i}"} for i in items
    ])
    write_jsonl(tmp_path / "calls.jsonl", dag_calls)
    scores = ladder.fit(tmp_path, boot=12, seed=7, write=False, iters=200, prior_strength=0.5)
    assert scores["i0"]["theta"] > scores["i1"]["theta"] > scores["i2"]["theta"]
    assert all(math.isfinite(s["se"]) for s in scores.values())
