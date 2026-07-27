#!/usr/bin/env python3
"""
W3 — zero-shot intent interpolation (``docs/THESIS_BRIEF.md`` §5).

Takes an intent-conditioned policy and sweeps the intent along a continuous
segment between two trained anchors,

.. math::
    g(\\lambda) = (1-\\lambda)\\, g_{\\text{from}} + \\lambda\\, g_{\\text{to}}

evaluating at each point. Evaluation-only; requires W1 checkpoints.

**The confound this script exists to handle.** The intent carries ``deadline_ms``,
and the deadline decides which frames count as delivered. So "delivered latency
rises with lambda" is *partly mechanical*: a looser deadline admits later frames
into the average no matter what the policy does. A Spearman rho of 1.000 on raw
latency would be close to unfalsifiable. Chapter 4's zero-shot section has no such
problem because its intent does not reconfigure the environment. Two corrections,
both reported:

1. **Deadline-normalized latency** (``latency_ms / deadline_ms``) alongside the raw
   figure. Note that *neither* is confound-free on its own, and they fail in
   opposite directions: a policy that does nothing shows rising raw latency (a
   looser deadline admits later frames) **and** falling normalized latency (a
   fixed latency over a growing divisor). Reporting both makes the mechanical
   component visible instead of hiding it in whichever direction flatters the
   result. The raw figure is also what a user actually experiences.
2. **A mechanical control** — and *this* is the de-confounded statistic. The same
   lambda sweep runs a non-learning baseline (``webrtc``: GCC bitrate +
   proportional split) through the *same* rollouts. It cannot see the intent, so
   every trend it shows is pure deadline mechanics. The learned arm's trend counts
   as adaptation only to the extent it exceeds the control's, reported per metric
   as ``adaptation_margin`` = learned span / control span. A margin near 1 means
   the trend is the deadline, not the agent; that is the number to quote, not the
   Spearman rho, which both arms can score 1.000 on for mechanical reasons.

**What counts as "unseen"** depends on how W1 was trained, and this script reads it
off the config rather than assuming:

* ``anchor_frac: 1.0`` (anchors only) -> every interior lambda is genuinely unseen;
  the zero-shot claim is the strong one.
* ``continuous: true`` with ``anchor_frac < 1.0`` (what ``dynamic_intent.yaml``
  ships) -> the interior *region* was sampled during training, so no specific
  interior point was trained on but the region is **in-distribution**. That is
  interpolation-within-distribution, a real but weaker claim. Say which one you are
  making; the meta block records it as ``interior_regime``.
* ``lambda < 0`` or ``> 1`` is **extrapolation and unseen under either schedule** —
  the genuinely zero-shot part of the sweep in all cases.

Note the segment ``interactive -> passive`` passes *near* but not *through*
``presenter`` (matching deadline 400 ms at lambda ~ 0.355, but c_jitter 0.268 vs
0.2 and d_loss 1.54 vs 2.0), so interior points are not the third anchor in
disguise.

Usage::

    uv run python scripts/intent_sweep.py --config configs/dynamic_intent.yaml \\
        --app  runs/intent-pp-s{1,2,3}/app.pth \\
        --path runs/intent-pp-s{1,2,3}/path.pth \\
        --out runs/sweep-intent-pp
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ns3env.intent import lerp_intent  # noqa: E402
from src.train.config import load_config  # noqa: E402
from src.train.evaluate import run_evaluation  # noqa: E402

# Metrics tracked along the sweep. `latency_norm` is derived, not a summary key.
_METRICS = ("latency_ms", "bitrate_kbps", "vmaf", "qoe", "loss")


# --------------------------------------------------------------------------- #
# statistics (no scipy dependency)
# --------------------------------------------------------------------------- #


def _rank(a: np.ndarray) -> np.ndarray:
    """Average ranks, ties shared (the standard Spearman tie correction)."""
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    ranks[order] = np.arange(1, len(a) + 1, dtype=np.float64)
    # Average the ranks within each group of tied values.
    vals, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    for i, c in enumerate(counts):
        if c > 1:
            ranks[inv == i] = ranks[inv == i].mean()
    return ranks


def _spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation. Chapter 4 reports rho = -1.000 for its sweep."""
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    ra, rb = _rank(a), _rank(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


def _curve_stats(lams: Sequence[float], vals: Sequence[float]) -> Dict[str, float]:
    """Monotonicity diagnostics for one metric against lambda.

    ``max_step_fraction`` is Chapter 4's shape check: no single step should carry a
    disproportionate share of the total span (Chapter 4 reports "no step more than
    a quarter"). A step function means the policy memorized the anchors rather than
    learning the space, and it is exactly what a large value here detects.
    """
    v = np.asarray(vals, dtype=np.float64)
    steps = np.diff(v)
    span = float(v.max() - v.min())
    return {
        "spearman_rho": _spearman(lams, vals),
        "span": span,
        "start": float(v[0]),
        "end": float(v[-1]),
        "max_step_fraction": float(np.abs(steps).max() / span) if span > 0 else 0.0,
        "monotone_increasing": bool(np.all(steps >= -1e-12)),
        "monotone_decreasing": bool(np.all(steps <= 1e-12)),
    }


# --------------------------------------------------------------------------- #
# sweep
# --------------------------------------------------------------------------- #


def _anchor(cfg, name: str):
    for a in cfg.intent.anchors:
        if a.name == name:
            return a
    raise SystemExit(
        f"anchor {name!r} not in config anchors {[a.name for a in cfg.intent.anchors]}"
    )


def _interior_regime(cfg) -> str:
    """How to describe interior points, given how W1 was actually trained."""
    if not cfg.intent.randomize:
        return "anchors-not-randomized (training used one fixed intent)"
    if not cfg.intent.continuous or cfg.intent.anchor_frac >= 1.0:
        return "unseen (training sampled the named anchors only)"
    return (
        f"in-distribution (training sampled the interior continuously, "
        f"anchor_frac={cfg.intent.anchor_frac}); no specific interior point was "
        f"trained on, but the region was covered"
    )


def _evaluate_point(cfg, spec, *, app_ckpt, path_ckpt, seed, episodes, backend,
                    policies) -> Dict[str, Dict[str, float]]:
    """One (lambda, checkpoint, seed) cell -> {policy: {metric: mean}}."""
    buf = io.StringIO()  # run_evaluation prints a table per call; keep the log clean
    with contextlib.redirect_stdout(buf):
        res = run_evaluation(
            cfg,
            backend=backend,
            episodes=episodes,
            seed=seed,
            app_ckpt=app_ckpt,
            path_ckpt=path_ckpt,
            save_json=False,
            intent=spec,
            policies=policies,
        )
    out = {}
    for name, s in res["summary"].items():
        row = {m: float(s[m]["mean"]) for m in _METRICS}
        # The de-confounded latency: what fraction of its own budget the policy
        # spends. Comparable across lambda in a way raw milliseconds are not.
        row["latency_norm"] = row["latency_ms"] / max(float(spec.deadline_ms), 1e-9)
        out[name] = row
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--config", default="configs/dynamic_intent.yaml")
    p.add_argument("--app", required=True, nargs="+", help="app.pth per training seed")
    p.add_argument("--path", required=True, nargs="+", help="path.pth per training seed")
    p.add_argument("--backend", choices=["mock", "ns3"], default="mock")
    p.add_argument("--from-anchor", default="interactive")
    p.add_argument("--to-anchor", default="passive")
    p.add_argument("--points", type=int, default=11,
                   help="interpolation points across lambda in [0, 1]")
    p.add_argument("--extrapolate", type=float, nargs="*", default=[-0.2, 1.2],
                   help="extra lambda values outside [0, 1] (genuinely unseen); "
                        "pass none to skip")
    p.add_argument("--seeds", type=int, nargs="+", default=[1000],
                   help="EVALUATION seeds. The training-seed spread (one checkpoint "
                        "pair per seed) is what carries trainSD; extra eval seeds "
                        "only shrink env noise and multiply wall-clock.")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--control", default="webrtc",
                   help="baseline used as the mechanical control (cannot see the intent)")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    if len(args.app) != len(args.path):
        raise SystemExit("--app and --path must list the same number of checkpoints")

    cfg = load_config(args.config)
    if not cfg.intent.enabled:
        raise SystemExit(
            f"{args.config} has intent.conditioning=none — an unconditioned policy "
            "cannot be swept; it never sees the intent."
        )
    if args.backend == "ns3":
        raise SystemExit(
            "the sweep varies deadline_ms, which the NS-3 body fixes at process "
            "start; run it on --backend mock"
        )

    a_from, a_to = _anchor(cfg, args.from_anchor), _anchor(cfg, args.to_anchor)
    lams = [float(x) for x in np.linspace(0.0, 1.0, args.points)]
    lams += [float(x) for x in (args.extrapolate or [])]
    lams = sorted(set(lams))
    specs = [lerp_intent(a_from, a_to, l) for l in lams]
    for l, s in zip(lams, specs):
        if s.deadline_ms <= 0:
            raise SystemExit(f"lambda={l} gives a non-positive deadline ({s.deadline_ms} ms)")

    policies = list(dict.fromkeys(["learned", args.control]))
    n_cells = len(lams) * len(args.app) * len(args.seeds)
    print(
        f"sweep {args.from_anchor} -> {args.to_anchor}: {len(lams)} lambda x "
        f"{len(args.app)} training seeds x {len(args.seeds)} eval seeds "
        f"= {n_cells} cells, {args.episodes} episodes each, policies={policies}",
        flush=True,
    )
    print(f"interior points: {_interior_regime(cfg)}\n", flush=True)

    t0 = time.time()
    # per_lambda[i][policy][metric] -> list over (checkpoint, eval seed)
    per_lambda: List[Dict[str, Dict[str, List[float]]]] = [
        {pol: {m: [] for m in (*_METRICS, "latency_norm")} for pol in policies}
        for _ in lams
    ]
    # Also keep the per-training-seed learned curves, for trainSD on the trend.
    per_ckpt_curves: List[Dict[str, List[float]]] = [
        {m: [] for m in (*_METRICS, "latency_norm")} for _ in args.app
    ]

    for li, (lam, spec) in enumerate(zip(lams, specs)):
        for ci, (ac, pc) in enumerate(zip(args.app, args.path)):
            acc = {m: [] for m in (*_METRICS, "latency_norm")}
            for sd in args.seeds:
                cell = _evaluate_point(
                    cfg, spec, app_ckpt=ac, path_ckpt=pc, seed=sd,
                    episodes=args.episodes, backend=args.backend, policies=policies,
                )
                for pol in policies:
                    for m, v in cell[pol].items():
                        per_lambda[li][pol][m].append(v)
                for m, v in cell["learned"].items():
                    acc[m].append(v)
            for m, vs in acc.items():
                per_ckpt_curves[ci][m].append(float(np.mean(vs)))
        lp = per_lambda[li]["learned"]
        print(
            f"  lambda={lam:+.2f}  deadline={spec.deadline_ms:6.1f}ms  "
            f"lat={np.mean(lp['latency_ms']):6.1f}ms  "
            f"lat/deadline={np.mean(lp['latency_norm']):.3f}  "
            f"kbps={np.mean(lp['bitrate_kbps']):6.0f}  "
            f"vmaf={np.mean(lp['vmaf']):5.1f}  qoe={np.mean(lp['qoe']):+.3f}",
            flush=True,
        )

    # -- aggregate ---------------------------------------------------------- #
    points = []
    for lam, spec, agg in zip(lams, specs, per_lambda):
        row = {
            "lambda": lam,
            "deadline_ms": float(spec.deadline_ms),
            "intent": spec.to_dict(),
            "extrapolation": bool(lam < 0.0 or lam > 1.0),
            "is_anchor": bool(lam in (0.0, 1.0)),
        }
        for pol in policies:
            row[pol] = {m: float(np.mean(v)) for m, v in agg[pol].items()}
            row[f"{pol}_trainSD"] = {
                m: (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
                for m, v in agg[pol].items()
            }
        points.append(row)

    interp = [r for r in points if not r["extrapolation"]]
    interp_lams = [r["lambda"] for r in interp]

    curves: Dict[str, Dict] = {}
    for metric in ("latency_ms", "latency_norm", "bitrate_kbps", "vmaf", "qoe"):
        learned = _curve_stats(interp_lams, [r["learned"][metric] for r in interp])
        control = _curve_stats(interp_lams, [r[args.control][metric] for r in interp])
        # How much of the learned trend is NOT explained by deadline mechanics.
        # >1 means the conditioned policy moves further than a policy that cannot
        # see the intent at all; ~1 means the trend is the deadline, not the agent.
        learned["adaptation_margin"] = (
            learned["span"] / control["span"] if control["span"] > 1e-12 else float("inf")
        )
        curves[metric] = {"learned": learned, "control": control}

    # Per-training-seed trend spread: does every seed produce the same monotonicity?
    trend_sd = {}
    for metric in ("latency_norm", "bitrate_kbps", "vmaf"):
        rhos = []
        for ci in range(len(args.app)):
            vals = [v for lam, v in zip(lams, per_ckpt_curves[ci][metric]) if 0.0 <= lam <= 1.0]
            rhos.append(_spearman(interp_lams, vals))
        trend_sd[metric] = {
            "spearman_per_training_seed": [float(r) for r in rhos],
            "trainSD": float(np.std(rhos, ddof=1)) if len(rhos) > 1 else 0.0,
        }

    result = {
        "meta": {
            "config": args.config,
            "backend": args.backend,
            "from_anchor": args.from_anchor,
            "to_anchor": args.to_anchor,
            "conditioning": cfg.intent.conditioning,
            "obs_norm": cfg.intent.obs_norm,
            "interior_regime": _interior_regime(cfg),
            "trained_anchor_lambdas": [0.0, 1.0],
            "control_policy": args.control,
            "training_seeds": len(args.app),
            "eval_seeds": args.seeds,
            "episodes": args.episodes,
            "checkpoints": {"app": args.app, "path": args.path},
            "wall_clock_s": round(time.time() - t0, 1),
        },
        "points": points,
        "curves": curves,
        "trend_stability": trend_sd,
    }

    # -- report ------------------------------------------------------------- #
    print(f"\n{'metric':<14}{'rho(learned)':>14}{'rho(control)':>14}"
          f"{'span':>10}{'adapt x':>10}{'maxstep':>9}")
    print("-" * 71)
    for metric, c in curves.items():
        print(
            f"{metric:<14}{c['learned']['spearman_rho']:>14.3f}"
            f"{c['control']['spearman_rho']:>14.3f}"
            f"{c['learned']['span']:>10.3f}"
            f"{c['learned']['adaptation_margin']:>10.2f}"
            f"{c['learned']['max_step_fraction']:>9.2f}"
        )
    print(
        "\nadapt x  = learned span / control span, and is THE de-confounded number.\n"
        "           ~1 means the trend is deadline mechanics, not policy adaptation;\n"
        "           rho alone proves nothing here, since the control scores it too.\n"
        "           maxstep > 0.25 suggests the policy memorized the anchors rather\n"
        "           than learning the space (Chapter 4's shape check)."
    )
    extra = [r for r in points if r["extrapolation"]]
    if extra:
        print("\nextrapolation (unseen under any training schedule):")
        for r in extra:
            print(
                f"  lambda={r['lambda']:+.2f}  lat/deadline={r['learned']['latency_norm']:.3f}"
                f"  kbps={r['learned']['bitrate_kbps']:6.0f}"
                f"  vmaf={r['learned']['vmaf']:5.1f}  qoe={r['learned']['qoe']:+.3f}"
            )

    out = args.out or f"runs/sweep-intent-{time.strftime('%Y%m%d-%H%M%S')}"
    os.makedirs(out, exist_ok=True)
    dest = os.path.join(out, "intent_sweep.json")
    with open(dest, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"\nsaved {dest}")


if __name__ == "__main__":
    main()
