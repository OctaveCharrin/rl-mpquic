#!/usr/bin/env python3
"""D7 -- why do only half the training seeds transfer to NS-3?

`docs/RESULTS.md` §7.2 measured a 3-3 split over six training seeds of
`configs/dynamic.yaml`: `dyn-s{3,4,6}` keep their first-place ranking on the NS-3
body, `dyn-s{1,2,5}` fall behind the `path_only_gcc` heuristic. The two clusters
are clean (0.402-0.434 vs 0.262-0.289, nothing between) and **mock QoE does not
predict which cluster a seed lands in** (Spearman rho = -0.086, n = 6).

The cheap aggregate explanation is already ruled out there: mean split entropy
(1.357-1.460) and mean active-path count (4.87 for all six) do not separate the
clusters on either backend. So the difference is not *how concentrated* the split
is; it has to be *where and when* the bytes go, which is a per-frame question.

This script answers it from `traces.learned` in the cells that already exist --
`runs/ab-ns3-6seed/` and `runs/ab-mock-6seed/`. **No simulation is run.** It is
pure JSON reading, safe to run alongside an NS-3 job.

Five per-frame statistics, each a candidate mechanism:

* **loss_alloc**  = mean_t sum_i split[t,i] * path_loss[t,i]
  The fraction of the frame's bytes aimed at paths that are currently losing
  them. This is the most direct form of "putting traffic where it does not
  belong" and the one the §7.2 hypothesis predicts should separate the clusters.
* **srtt_alloc**  = mean_t sum_i split[t,i] * path_srtt[t,i]
  Delay-weighted allocation (ms). Low = bytes go to short-RTT paths.
* **align**       = mean_t spearman(split[t,:], -path_srtt[t,:])
  Rank alignment between where bytes go and which paths are fast, computed
  per frame so it is insensitive to the absolute RTT scale. +1 = perfectly
  ordered, 0 = indifferent.
* **volatility**  = mean_t |split[t] - split[t-1]|_1
  How much the split moves frame to frame. Separates "reacts to churn" from
  "thrashes"; on its own it is signed neither way, which is why it is read
  against `align` rather than alone.
* **shift**       = 0.5 * |mean_split[ns3] - mean_split[mock]|_1
  Total-variation distance between the same policy's mean allocation on the two
  backends. This is the direct test of the §7.2 hypothesis: if the
  non-transferring seeds are the ones whose behaviour is thrown off by real
  transport, their `shift` should be the larger.

**On endogeneity, which limits what any of these can claim.** `path_loss`,
`path_srtt` and `path_throughput` are all partly *consequences* of the split --
send more on a path and you queue it up yourself. `srtt_alloc` and `align` are
the least affected (per-path SRTT is dominated by the configured base delay:
10/15/40/20/25/30 ms), `loss_alloc` the most. None of these is a controlled
experiment; they describe behaviour, they do not establish causation. Read a
separation here as "the clusters differ in this respect", never as "this is why".

**And the honest n is 3 per group, not 9.** Each seed contributes three eval
cells, but cells from one checkpoint are the same policy and are not independent
draws of the learner. Per-seed means are what the group comparison uses; the
per-cell spread is reported only to show the eval-seed noise floor.

Usage:
    uv run python scripts/split_forensics.py
    uv run python scripts/split_forensics.py --json runs/d7_split_forensics.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
from typing import Dict, List, Sequence, Tuple

import numpy as np

# The §7.2 clusters, by checkpoint index in the six-seed A/B grids (t0 == dyn-s1).
TRANSFER = (2, 3, 5)        # dyn-s3, dyn-s4, dyn-s6 -- keep first place on NS-3
NO_TRANSFER = (0, 1, 4)     # dyn-s1, dyn-s2, dyn-s5 -- fall behind path_only_gcc

NS3_GLOB = "runs/ab-ns3-6seed/A/seed-*-t*"
MOCK_GLOB = "runs/ab-mock-6seed/mock6/seed-*-t*"

_METRICS = ("loss_alloc", "srtt_alloc", "align", "volatility")


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Average-tie ranks, so an indifferent (all-equal) split scores rho = 0."""
    order = np.argsort(a, kind="stable")
    ranks = np.empty(len(a), dtype=np.float64)
    ranks[order] = np.arange(1, len(a) + 1, dtype=np.float64)
    # average ties
    uniq, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        sums = np.zeros(len(uniq))
        np.add.at(sums, inv, ranks)
        ranks = (sums / counts)[inv]
    return ranks


def _row_spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-row Spearman rho for two (T, k) arrays; NaN where a row is constant."""
    out = np.empty(len(x), dtype=np.float64)
    for t in range(len(x)):
        rx, ry = _rankdata(x[t]), _rankdata(y[t])
        sx, sy = rx.std(), ry.std()
        if sx == 0.0 or sy == 0.0:
            out[t] = np.nan
        else:
            out[t] = float(((rx - rx.mean()) * (ry - ry.mean())).mean() / (sx * sy))
    return out


def _cell_stats(trace: Dict[str, List]) -> Dict[str, float]:
    split = np.asarray(trace["split"], dtype=np.float64)          # (T, k)
    srtt = np.asarray(trace["path_srtt_ms"], dtype=np.float64)    # (T, k)
    ploss = np.asarray(trace["path_loss"], dtype=np.float64)      # (T, k)

    align = _row_spearman(split, -srtt)
    dsplit = np.abs(np.diff(split, axis=0)).sum(axis=1)
    return {
        "loss_alloc": float((split * ploss).sum(axis=1).mean()),
        "srtt_alloc": float((split * srtt).sum(axis=1).mean()),
        "align": float(np.nanmean(align)),
        "volatility": float(dsplit.mean()),
        # kept separately: needed for the cross-backend TV distance, not a metric
        "_mean_split": split.mean(axis=0).tolist(),
    }


def _collect(pattern: str) -> Dict[int, List[Dict[str, float]]]:
    """checkpoint index -> one stats dict per evaluation cell."""
    by_ckpt: Dict[int, List[Dict[str, float]]] = {}
    for d in sorted(glob.glob(pattern)):
        path = os.path.join(d, "evaluation_results.json")
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            traces = json.load(fh)["traces"]
        if "learned" not in traces:
            continue
        t = int(d.rsplit("-t", 1)[-1])
        by_ckpt.setdefault(t, []).append(_cell_stats(traces["learned"]))
    return by_ckpt


def _per_seed(by_ckpt: Dict[int, List[Dict[str, float]]], metric: str) -> Dict[int, float]:
    return {t: statistics.fmean(c[metric] for c in cells) for t, cells in by_ckpt.items()}


def _group_compare(vals: Dict[int, float]) -> Tuple[float, float, float]:
    """(mean over transferring seeds, mean over non-transferring, separation).

    `separation` is the gap in units of the pooled per-seed SD -- a plain effect
    size. With n = 3 per group nothing here is a significance test, and it is not
    presented as one; |separation| < 1 means the groups overlap outright.
    """
    a = [vals[t] for t in TRANSFER if t in vals]
    b = [vals[t] for t in NO_TRANSFER if t in vals]
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    sd = statistics.fmean([statistics.stdev(a), statistics.stdev(b)])
    return ma, mb, (ma - mb) / sd if sd > 0 else float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ns3-glob", default=NS3_GLOB)
    p.add_argument("--mock-glob", default=MOCK_GLOB)
    p.add_argument("--json", default=None, help="also write the numbers here")
    args = p.parse_args()

    ns3 = _collect(args.ns3_glob)
    mock = _collect(args.mock_glob)
    if not ns3:
        p.error(f"no cells matched {args.ns3_glob} -- run D4b first (RESULTS.md §7.2)")

    names = {t: f"dyn-s{t + 1}" for t in sorted(set(ns3) | set(mock))}
    out: Dict[str, Dict] = {"per_seed": {}, "groups": {}}

    for backend, by_ckpt in (("ns3", ns3), ("mock", mock)):
        if not by_ckpt:
            continue
        ncells = statistics.fmean(len(v) for v in by_ckpt.values())
        print("=" * 78)
        print(f"{backend.upper()}  ({len(by_ckpt)} checkpoints x {ncells:.0f} eval cells)")
        print("=" * 78)
        hdr = f"{'seed':10s}" + "".join(f"{m:>13s}" for m in _METRICS) + "   cluster"
        print(hdr)
        for t in sorted(by_ckpt):
            row = {m: statistics.fmean(c[m] for c in by_ckpt[t]) for m in _METRICS}
            tag = "TRANSFERS" if t in TRANSFER else "no"
            print(f"{names[t]:10s}" + "".join(f"{row[m]:13.4f}" for m in _METRICS) + f"   {tag}")
            out["per_seed"].setdefault(backend, {})[names[t]] = row

        print(f"\n{'group mean':10s}" + "".join(f"{'':>13s}" for _ in _METRICS))
        for m in _METRICS:
            ma, mb, sep = _group_compare(_per_seed(by_ckpt, m))
            verdict = "SEPARATES" if abs(sep) >= 1.5 else ("weak" if abs(sep) >= 1.0 else "no")
            print(f"  {m:12s} transfers={ma:9.4f}  no-transfer={mb:9.4f}  "
                  f"sep={sep:+6.2f} SD  -> {verdict}")
            out["groups"].setdefault(backend, {})[m] = {
                "transfers": ma, "no_transfer": mb, "separation_sd": sep,
            }
        print()

    # --- cross-backend behavioural shift: the direct test of the §7.2 hypothesis ---
    if mock and ns3:
        print("=" * 78)
        print("MOCK -> NS-3 BEHAVIOURAL SHIFT  (TV distance between mean split vectors)")
        print("=" * 78)
        shifts: Dict[int, float] = {}
        for t in sorted(set(ns3) & set(mock)):
            a = np.mean([c["_mean_split"] for c in ns3[t]], axis=0)
            b = np.mean([c["_mean_split"] for c in mock[t]], axis=0)
            shifts[t] = float(0.5 * np.abs(a - b).sum())
            tag = "TRANSFERS" if t in TRANSFER else "no"
            print(f"  {names[t]:10s} shift={shifts[t]:.4f}   {tag}")
        ma, mb, sep = _group_compare(shifts)
        verdict = "SEPARATES" if abs(sep) >= 1.5 else ("weak" if abs(sep) >= 1.0 else "no")
        print(f"\n  group: transfers={ma:.4f}  no-transfer={mb:.4f}  "
              f"sep={sep:+.2f} SD  -> {verdict}")
        print("\n  The §7.2 hypothesis predicts the NON-transferring seeds shift MORE")
        print("  (their mock-tuned split does not survive real transport). A negative")
        print("  separation here supports it; near zero refutes it.")
        out["shift"] = {names[t]: v for t, v in shifts.items()}
        out["groups"].setdefault("shift", {})["separation_sd"] = sep

    print("\nn = 3 training seeds per group. `sep` is an effect size, not a test.")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
