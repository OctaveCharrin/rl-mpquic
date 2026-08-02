"""
Application **intent** as an explicit, continuous policy input.

The repo's three role profiles (``interactive`` / ``presenter`` / ``passive``)
are, three points in an *intent space* — the
objective the application is asking the controller to optimize. Historically each
point got its own separately-trained policy. This module makes the intent a
**feature vector** so a single policy can be conditioned on it.

The vector (``INTENT_DIM = 5`):

    [ b_latency,  c_jitter,  d_loss/2,  deadline_ms/800,  latency_norm_ms/800 ]

"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .qoe import QoEWeights

__all__ = [
    "INTENT_DIM",
    "INTENT_CONDITIONING_MODES",
    "IntentSpec",
    "intent_features",
    "lerp_intent",
    "stratified_intent_schedule",
    "split_divergence",
]

# Width of the intent feature vector (Variant A: k = 5).
INTENT_DIM = 5

# Where the intent is injected into the observation.
#   "none"    -- not injected at all (legacy; byte-identical to pre-W1 behavior)
#   "global"  -- global/context slot only (app obs + path `glob`). The W2 control
#                arm: the path agent's split is provably invariant to it.
#   "perpath" -- global slot *and* broadcast onto every per-path row, so the
#                shared encoder can let intent interact with each path's features.
INTENT_CONDITIONING_MODES = ("none", "global", "perpath")

# Normalization divisors (see module docstring). Chosen so the widest profile
# (`passive`) maps to 1.0 rather than clipping.
_D_LOSS_NORM = 2.0
_DEADLINE_NORM = 800.0
_LATENCY_NORM_NORM = 800.0


def intent_features(weights: QoEWeights, deadline_ms: float) -> np.ndarray:
    """The ``INTENT_DIM``-vector describing the objective currently being served."""
    return np.array(
        [
            weights.b_latency,
            weights.c_jitter,
            weights.d_loss / _D_LOSS_NORM,
            float(deadline_ms) / _DEADLINE_NORM,
            weights.latency_norm_ms / _LATENCY_NORM_NORM,
        ],
        dtype=np.float32,
    )


@dataclass(frozen=True)
class IntentSpec:
    """An intent: the reward weights plus the deadline, and its feature vector.

    ``name`` is for logging only (a profile name, or ``a~b@0.31`` for an
    interpolated point). Frozen so a schedule cannot be mutated underneath the
    training loop.
    """

    weights: QoEWeights
    deadline_ms: float
    name: str = ""

    def features(self) -> np.ndarray:
        return intent_features(self.weights, self.deadline_ms)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "deadline_ms": float(self.deadline_ms),
            "weights": self.weights.to_dict(),
            "features": [float(x) for x in self.features()],
        }


def lerp_intent(a: IntentSpec, b: IntentSpec, lam: float) -> IntentSpec:
    """Linear interpolation ``(1-lam)*a + lam*b`` over every weight + the deadline.

    This is the ``g(lambda)`` of the zero-shot interpolation experiment (W3): the
    whole objective moves together, not just one axis, so an interior point is a
    coherent intent rather than a mixture of two inconsistent ones.
    """
    lam = float(lam)
    fields = [f.name for f in dataclasses.fields(QoEWeights)]
    blended = QoEWeights(
        **{
            f: (1.0 - lam) * getattr(a.weights, f) + lam * getattr(b.weights, f)
            for f in fields
        }
    )
    return IntentSpec(
        weights=blended,
        deadline_ms=(1.0 - lam) * a.deadline_ms + lam * b.deadline_ms,
        name=f"{a.name}~{b.name}@{lam:.2f}" if lam not in (0.0, 1.0) else (a.name if lam == 0.0 else b.name),
    )


def stratified_intent_schedule(
    n_episodes: int,
    anchors: Sequence[IntentSpec],
    rng: np.random.Generator,
    *,
    anchor_frac: float = 0.5,
    continuous: bool = True,
) -> List[IntentSpec]:
    """One intent per episode, stratified over the anchors.
    
    Each anchor is repeated to fill the episode budget and the assignment is then
    shuffled, so every named intent gets an equal number of episodes.

    With ``continuous`` (the default), a ``1 - anchor_frac`` share of episodes is
    displaced off its anchor toward another one by ``lam ~ U(0, 0.5)``. The draw is
    capped at 0.5 so the episode stays nearer its assigned anchor than any other:
    the interior of the intent space gets covered **without** dissolving the
    stratification. With every interior point unseen at exactly the named
    profiles, W3's zero-shot claim is about a genuinely continuous space.
    """
    if not anchors:
        raise ValueError("stratified_intent_schedule needs at least one anchor")
    k = len(anchors)
    n = max(0, int(n_episodes))
    assignment = np.array([i % k for i in range(n)], dtype=int)
    rng.shuffle(assignment)

    schedule: List[IntentSpec] = []
    for a_idx in assignment:
        anchor = anchors[int(a_idx)]
        if not continuous or k == 1 or rng.random() < float(anchor_frac):
            schedule.append(anchor)
            continue
        others = [j for j in range(k) if j != int(a_idx)]
        b_idx = int(others[rng.integers(len(others))])
        schedule.append(lerp_intent(anchor, anchors[b_idx], float(rng.uniform(0.0, 0.5))))
    return schedule


def split_divergence(splits: Sequence[np.ndarray]) -> float:
    """Behavioral divergence of a set of splits produced under different intents.

    The continuous counterpart of the discrete divergence metric
    ``(d-1)/(min(K,N)-1)``: hold the decision context fixed, vary the intent across
    ``K`` profiles, and take the **mean pairwise total-variation distance** between
    the resulting splits,

    .. math::
        \\mathrm{div} = \\frac{2}{K(K-1)} \\sum_{i<j} \\tfrac12
                        \\lVert w^{(i)} - w^{(j)} \\rVert_1 \\in [0, 1]

    0 means every intent produced the identical split. A policy conditioned only
    through the global slot must score **exactly** 0 — that is the theoretical
    prediction W2 tests, and bottoming out at it is much stronger evidence than
    merely scoring low.
    """
    arr = [np.asarray(s, dtype=np.float64) for s in splits]
    k = len(arr)
    if k < 2:
        return 0.0
    total = 0.0
    for i in range(k):
        for j in range(i + 1, k):
            total += 0.5 * np.abs(arr[i] - arr[j]).sum()
    return float(2.0 * total / (k * (k - 1)))


def resolve_conditioning(mode: Optional[str]) -> str:
    """Validate an ``intent.conditioning`` value (``None`` -> ``"none"``)."""
    m = str(mode or "none").lower()
    if m not in INTENT_CONDITIONING_MODES:
        raise ValueError(
            f"unknown intent conditioning {mode!r} "
            f"(use one of {', '.join(INTENT_CONDITIONING_MODES)})"
        )
    return m
