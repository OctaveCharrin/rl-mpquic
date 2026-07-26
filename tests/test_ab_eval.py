"""Tests for the A/B harness statistics (scripts/ab_eval.py).

Covers the two pieces that decide whether a reported result is trustworthy: the
paired per-cell delta, and the multi-checkpoint argument contract. Deliberately
does not touch ``run_evaluation`` -- that is exercised end-to-end elsewhere.
"""

import importlib.util
import os
import statistics

import pytest

_AB_EVAL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "ab_eval.py"
)
_spec = importlib.util.spec_from_file_location("ab_eval", _AB_EVAL)
ab_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ab_eval)


def test_cell_key_names_both_axes():
    assert ab_eval._cell_key(0, 1000) == "t0/s1000"
    assert ab_eval._cell_key(2, 3000) == "t2/s3000"


def test_paired_delta_hand_computed():
    """Paired delta = mean/std of the per-cell differences, not of the means."""
    a = {"t0/s1000": 0.50, "t0/s2000": 0.60, "t1/s1000": 0.70}
    b = {"t0/s1000": 0.55, "t0/s2000": 0.68, "t1/s1000": 0.71}
    d = ab_eval._paired_delta(a, b)

    diffs = [0.05, 0.08, 0.01]
    assert d["n"] == 3
    assert d["mean"] == pytest.approx(statistics.fmean(diffs))
    assert d["std"] == pytest.approx(statistics.stdev(diffs))
    assert d["ci95"] == pytest.approx(1.96 * statistics.stdev(diffs) / 3 ** 0.5)
    assert d["n_positive"] == 3


def test_paired_delta_uses_only_shared_cells():
    """Cells present in one arm only must be dropped, not silently mispaired."""
    a = {"t0/s1000": 0.5, "t0/s2000": 0.6, "t0/s9999": 99.0}
    b = {"t0/s1000": 0.4, "t0/s2000": 0.5}
    d = ab_eval._paired_delta(a, b)
    assert d["n"] == 2
    assert d["mean"] == pytest.approx(-0.1)
    assert d["n_positive"] == 0


def test_paired_delta_needs_two_cells():
    """Too few shared cells -> None, so the caller falls back to unpaired."""
    assert ab_eval._paired_delta({"t0/s1000": 0.5}, {"t0/s1000": 0.6}) is None
    assert ab_eval._paired_delta({"t0/s1000": 0.5}, {"t1/s2000": 0.6}) is None


def test_pairing_beats_unpaired_under_shared_env_noise():
    """The reason to pair: a consistent improvement swamped by per-cell spread.

    Both arms see the same large env-driven variation, so the *unpaired* CIs
    overlap while every cell improves by the same 0.05.
    """
    a = {f"t0/s{i}": v for i, v in enumerate([0.20, 0.55, 0.90])}
    b = {k: v + 0.05 for k, v in a.items()}

    unpaired_ci = 2 * 1.96 * statistics.stdev(a.values()) / 3 ** 0.5
    assert abs(statistics.fmean(b.values()) - statistics.fmean(a.values())) < unpaired_ci

    d = ab_eval._paired_delta(a, b)
    assert d["mean"] == pytest.approx(0.05)
    assert d["ci95"] == pytest.approx(0.0)  # zero variance in the differences
    assert d["n_positive"] == d["n"] == 3


def test_ranking_stability_flags_a_single_bad_training_seed():
    """A diverged training seed must fail the verdict (the dyn-attn-s3 case).

    Two checkpoints x two eval seeds; checkpoint t1 lost to a baseline in both of
    its cells. An eval-seed-only check that averaged over checkpoints would miss
    this -- naming the cell is the point.
    """
    percell = {
        "learned": {"t0/s1000": 0.63, "t0/s2000": 0.64, "t1/s1000": 0.23, "t1/s2000": 0.25},
        "webrtc": {"t0/s1000": 0.55, "t0/s2000": 0.54, "t1/s1000": 0.55, "t1/s2000": 0.54},
    }
    cells = ["t0/s1000", "t0/s2000", "t1/s1000", "t1/s2000"]
    stable, lines = ab_eval._ranking_stability(percell, cells)
    assert not stable
    joined = "\n".join(lines)
    assert "t1/s1000" in joined and "t1/s2000" in joined
    assert "t0/s1000" not in joined


def test_ranking_stability_all_good():
    percell = {
        "learned": {"t0/s1000": 0.63, "t1/s1000": 0.61},
        "webrtc": {"t0/s1000": 0.55, "t1/s1000": 0.54},
    }
    stable, lines = ab_eval._ranking_stability(percell, ["t0/s1000", "t1/s1000"])
    assert stable
    assert any("ranks first in every cell" in ln for ln in lines)


def test_arm_checkpoint_lists_must_pair_up():
    parser = _DummyParser()
    ab_eval._check_arm(parser, "A", ["a1", "a2", "a3"], ["p1", "p2", "p3"])
    assert parser.error_msg is None
    with pytest.raises(_ParserError):
        ab_eval._check_arm(parser, "B", ["a1", "a2"], ["p1"])
    assert "arm B" in parser.error_msg


def test_train_std_flag_follows_the_checkpoint_count():
    single = {"learned": {"qoe": {"mean": 0.5}}, "__percell__": {}}
    multi = {"learned": {"qoe": {"mean": 0.5, "train_std": 0.2}}, "__percell__": {}}
    assert not ab_eval._has_train_std(single)
    assert ab_eval._has_train_std(multi)


class _ParserError(Exception):
    pass


class _DummyParser:
    """Stand-in for argparse's parser: records the message and raises."""

    def __init__(self):
        self.error_msg = None

    def error(self, msg):
        self.error_msg = msg
        raise _ParserError(msg)
