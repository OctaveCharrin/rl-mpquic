#!/usr/bin/env python3
"""Minimum detectable effect for the intent-conditioning parity claim.

`docs/RESULTS.md` §10.4.4 and the thesis's Table 5.5 report that a single
conditioned policy matches the best per-intent specialist "with no margin
distinguishable from zero". That is a null, and a null without a resolution is
not a claim: "we found no difference" only means something alongside "we would
have found a difference larger than X".

This computes X. **No simulation is run**; it reads the `train_std` that
`ab_eval.py` already writes into every `ab_summary.json`.

Design: two independent arms of `n` training seeds each, compared on their mean
QoE, evaluated on the same grid of evaluation seeds. Treating the training seed
as the unit of replication -- which is the whole point of `trainSD` -- the
detectable difference at significance `alpha` and power `1 - beta` is

    MDE = (t_{1-alpha/2, df} + t_{1-beta, df}) * sigma_pooled * sqrt(2/n),
    df  = 2n - 2

with `sigma_pooled` the pooled training-seed spread of the two arms being
differenced, exactly as the thesis's `sigma` column defines it. The normal
approximation (1.96 + 0.84 = 2.80) understates the constant badly at n = 6, so
the t quantiles are used and both are reported.

The number to compare X against is the size of the effects the chapter cares
about: the specialist margins in its own transfer matrix, which run 0.002-0.048.
If X lands above them, the honest reading is that this design could not have
resolved the question either way -- which is itself worth stating, and is
consistent with the specialists having failed to separate from each other.

Usage::

    uv run python scripts/mde.py
    uv run python scripts/mde.py --alpha 0.05 --power 0.8
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

INTENTS = ["interactive", "presenter", "passive"]


# --------------------------------------------------------------------------- #
# t quantiles without scipy: invert the CDF by bisection on an exact-enough CDF
# --------------------------------------------------------------------------- #

def _t_cdf(t: float, df: int) -> float:
    """Student-t CDF via the regularized incomplete beta function."""
    x = df / (df + t * t)
    ib = _betainc(df / 2.0, 0.5, x)
    return 1.0 - 0.5 * ib if t > 0 else 0.5 * ib


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b) by continued fraction (Lentz)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
             + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbeta) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbeta) * _betacf(b, a, 1.0 - x) / b


def _betacf(a: float, b: float, x: float, itmax: int = 300, eps: float = 3e-14) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _t_ppf(p: float, df: int) -> float:
    """Inverse Student-t CDF by bisection; ample precision for a power calc."""
    lo, hi = -60.0, 60.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------- #

def _read(path: str, policy: str = "learned") -> Optional[Tuple[float, float, int]]:
    """(mean, train_std, n_train) for one ab_summary.json, or None."""
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        doc = json.load(fh)
    sets = doc.get("sets", {})
    if not sets:
        return None
    key = next(iter(sets))
    q = sets[key].get(policy, {}).get("qoe")
    if not q:
        return None
    n_train = doc.get("meta", {}).get("train_checkpoints", {}).get(key)
    return float(q["mean"]), float(q.get("train_std", 0.0)), int(n_train or 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--arm-a", default="ab-intent6-pp-{intent}",
                    help="first conditioned arm's run-dir template")
    ap.add_argument("--arm-b", default="ab-intent6-gl-{intent}",
                    help="second conditioned arm's run-dir template")
    ap.add_argument("--bar", default="ab-prof2-ev{intent}-tr{intent}",
                    help="specialist bar run-dir template")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--power", type=float, default=0.80)
    ap.add_argument("--out", default="runs/mde.json")
    args = ap.parse_args()

    rows: List[dict] = []
    for intent in INTENTS:
        a = _read(os.path.join(args.runs, args.arm_a.format(intent=intent),
                               "ab_summary.json"))
        b = _read(os.path.join(args.runs, args.arm_b.format(intent=intent),
                               "ab_summary.json"))
        bar = _read(os.path.join(args.runs, args.bar.format(intent=intent),
                                 "ab_summary.json"))
        if not a or not b:
            print(f"[{intent}] missing arm summary; skipped", file=sys.stderr)
            continue

        (mean_a, sd_a, n_a), (mean_b, sd_b, n_b) = a, b
        n = min(n_a, n_b) or 6
        sigma = math.sqrt((sd_a ** 2 + sd_b ** 2) / 2.0)
        df = 2 * n - 2
        t_a = _t_ppf(1.0 - args.alpha / 2.0, df)
        t_b = _t_ppf(args.power, df)
        mde_t = (t_a + t_b) * sigma * math.sqrt(2.0 / n)
        mde_z = (1.959964 + 0.841621) * sigma * math.sqrt(2.0 / n)

        row = {
            "intent": intent,
            "n_train_per_arm": n,
            "sd_a": sd_a, "sd_b": sd_b, "sigma_pooled": sigma,
            "observed_delta_a_minus_b": mean_a - mean_b,
            "mde_t": mde_t, "mde_normal": mde_z,
            "t_crit": t_a, "t_power": t_b, "df": df,
        }
        if bar:
            row["bar_mean"] = bar[0]
            row["delta_a_vs_bar"] = mean_a - bar[0]
            row["delta_b_vs_bar"] = mean_b - bar[0]
        rows.append(row)

        print(f"[{intent}] n={n}/arm  trainSD {sd_a:.3f} / {sd_b:.3f}  "
              f"pooled sigma {sigma:.3f}")
        print(f"    MDE (t, df={df}) = {mde_t:.3f} QoE      "
              f"[normal approx {mde_z:.3f}]")
        print(f"    observed pp - gl = {mean_a - mean_b:+.3f}"
              + (f"   vs bar: {row['delta_a_vs_bar']:+.3f} / "
                 f"{row['delta_b_vs_bar']:+.3f}" if bar else ""))

    if rows:
        lo = min(r["mde_t"] for r in rows)
        hi = max(r["mde_t"] for r in rows)
        print(f"\nMDE range over the three intents: {lo:.3f} to {hi:.3f} QoE "
              f"at alpha={args.alpha}, power={args.power:.0%}")
        print("Effects the chapter compares against (specialist margins in its "
              "own transfer matrix): 0.002 to 0.048 QoE.")
        biggest = max(abs(r.get("delta_a_vs_bar", 0.0)) for r in rows)
        print(f"Largest observed conditioned-vs-bar margin: {biggest:.3f} QoE.")
        if lo > 0.048:
            print("=> The design cannot resolve effects of the size it is being "
                  "asked about. The null is uninformative about differences "
                  "smaller than the MDE, and must be reported as such.")

    report = {
        "meta": {"alpha": args.alpha, "power": args.power,
                 "unit_of_replication": "training seed",
                 "note": "sigma is the pooled trainSD of the two arms, as in the "
                         "thesis's sigma column"},
        "rows": rows,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
