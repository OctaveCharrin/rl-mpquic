"""minRTT split rule -- the MPTCP/MPQUIC default, as a per-frame split.

The rule is only a fair comparison point if it actually behaves like minRTT, so
these pin the four properties that distinguish it from the baselines either side
of it: it prefers low sRTT (unlike ``proportional``, which reads throughput), it
spreads once a window binds (unlike ``single``), it never allocates to a churned
path, and it degrades to an even split rather than a divide-by-zero.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ns3env.dataplane import FrameObs  # noqa: E402
from src.train.evaluate import _min_rtt  # noqa: E402


class _Cfg:
    """Only ``video.fps`` is read, so the rule needs nothing else."""

    class video:
        fps = 30.0


def _obs(srtt, cwnd, mask=None, n=None) -> FrameObs:
    n = n or len(srtt)
    return FrameObs(
        num_paths=n,
        clock_s=0.0,
        done=False,
        app_decision_due=False,
        current_bitrate_kbps=1500.0,
        rtt_ms=float(np.mean(srtt)),
        jitter_ms=1.0,
        loss=0.0,
        throughput_mbps=5.0,
        cwnd=list(map(float, cwnd)),
        srtt_ms=list(map(float, srtt)),
        buffer_occ=[0.0] * n,
        path_throughput_mbps=[1.0] * n,
        path_loss=[0.0] * n,
        path_active=[1.0] * n if mask is None else list(map(float, mask)),
    )


def test_prefers_lowest_srtt_when_window_is_ample():
    """One fat low-RTT path absorbs the whole frame: minRTT is not proportional."""
    fn = _min_rtt(_Cfg())
    # 1500 kbps at 30 fps = 6250 B/frame; path 1 alone has 10x that.
    split = fn(_obs(srtt=[50.0, 10.0, 30.0], cwnd=[60000, 60000, 60000]), 1500.0)
    assert split[1] == pytest.approx(1.0)
    assert split[0] == 0.0 and split[2] == 0.0


def test_spreads_when_the_window_binds():
    """A frame larger than the best path's window overflows to the next-lowest.

    This is what separates minRTT from ``single``: the reference scheduler moves
    to the next path when the window is exhausted rather than overdriving one.
    """
    fn = _min_rtt(_Cfg())
    # 1500 kbps at 30 fps = 6250 B/frame. Windows are unequal so the greedy fill
    # is distinguishable from an even split: 10ms takes 3000, 30ms takes 2000,
    # and 50ms takes only the 1250 that is left.
    split = fn(_obs(srtt=[50.0, 10.0, 30.0], cwnd=[5000, 3000, 2000]), 1500.0)
    assert split[1] == pytest.approx(3000 / 6250)
    assert split[2] == pytest.approx(2000 / 6250)
    assert split[0] == pytest.approx(1250 / 6250)
    assert split.sum() == pytest.approx(1.0)
    # Strictly ordered by sRTT, which is the property that names the rule.
    assert split[1] > split[2] > split[0]


def test_never_allocates_to_an_inactive_path():
    """Churned-out paths get exactly zero, even when they have the lowest sRTT."""
    fn = _min_rtt(_Cfg())
    split = fn(_obs(srtt=[50.0, 10.0, 30.0], cwnd=[60000, 60000, 60000],
                    mask=[1.0, 0.0, 1.0]), 1500.0)
    assert split[1] == 0.0
    assert split[2] == pytest.approx(1.0)  # lowest sRTT among the live ones
    assert split.sum() == pytest.approx(1.0)


def test_residue_is_queued_not_dropped():
    """A frame exceeding the total window still sums to one, spread by window."""
    fn = _min_rtt(_Cfg())
    split = fn(_obs(srtt=[50.0, 10.0], cwnd=[1000, 3000]), 1500.0)
    assert split.sum() == pytest.approx(1.0)
    assert (split >= 0).all()
    # The larger window carries more of the overflow.
    assert split[1] > split[0]


@pytest.mark.parametrize("cwnd,target", [([0, 0, 0], 1500.0), ([1, 1, 1], 0.0)])
def test_degenerate_inputs_fall_back_to_even(cwnd, target):
    """Zero windows or a zero bitrate must not divide by zero."""
    fn = _min_rtt(_Cfg())
    split = fn(_obs(srtt=[50.0, 10.0, 30.0], cwnd=cwnd), target)
    assert split.sum() == pytest.approx(1.0)
    assert np.allclose(split, 1.0 / 3.0)


def test_split_is_a_valid_allocation_on_random_states():
    """Non-negative and sums to one over a fuzz of states, including dead paths."""
    fn = _min_rtt(_Cfg())
    rng = np.random.default_rng(0)
    for _ in range(500):
        n = int(rng.integers(2, 9))
        mask = rng.integers(0, 2, size=n).astype(float)
        if not mask.any():
            mask[0] = 1.0
        split = fn(
            _obs(srtt=rng.uniform(1.0, 200.0, n), cwnd=rng.uniform(0.0, 5e4, n),
                 mask=mask),
            float(rng.uniform(300.0, 6000.0)),
        )
        assert split.shape == (n,)
        assert (split >= 0).all()
        assert split.sum() == pytest.approx(1.0)
        assert (split[mask < 0.5] == 0.0).all()
