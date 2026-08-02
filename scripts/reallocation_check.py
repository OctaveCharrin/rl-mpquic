#!/usr/bin/env python3
"""Is the churn-reallocation claim a measurement or an illustration?

Usage:
    uv run python scripts/reallocation_check.py          # -> runs/reallocation.json
    uv run python scripts/reallocation_check.py --policy path_only_gcc
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
import sys
from typing import Dict, List, Optional, Sequence, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

INTENTS = ["interactive", "presenter", "passive"]
_CELL_RE = re.compile(r"seed-(\d+)-t(\d+)$")


# --------------------------------------------------------------------------- #
# small statistics helpers (no scipy dependency, matching split_forensics.py)
# --------------------------------------------------------------------------- #

def _rank(xs: Sequence[float]) -> List[float]:
    """Average ranks, ties shared."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman rho, or nan when either side is constant."""
    if len(a) < 3:
        return float("nan")
    ra, rb = _rank(a), _rank(b)
    ma, mb = statistics.fmean(ra), statistics.fmean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = sum((x - ma) ** 2 for x in ra) ** 0.5
    db = sum((y - mb) ** 2 for y in rb) ** 0.5
    return num / (da * db) if da > 0 and db > 0 else float("nan")


# --------------------------------------------------------------------------- #
# per-cell analysis
# --------------------------------------------------------------------------- #

def _down_matrix(path_loss: List[List[float]], thr: float) -> List[List[bool]]:
    return [[l >= thr for l in row] for row in path_loss]


def _outage_intervals(down_col: List[bool]) -> List[Tuple[int, int]]:
    """[(start, end_exclusive)] of maximal runs of True."""
    spans, start = [], None
    for t, d in enumerate(down_col):
        if d and start is None:
            start = t
        elif not d and start is not None:
            spans.append((start, t))
            start = None
    if start is not None:
        spans.append((start, len(down_col)))
    return spans


def cell_stats(js_path: str, policy: str, down_thr: float, baseline: int,
               horizon: int, recover_frac: float) -> Optional[dict]:
    """Invariant check, recovery curve, and displacement tilt for one cell."""
    with open(js_path) as fh:
        doc = json.load(fh)
    tr = doc.get("traces", {}).get(policy)
    if not tr or "split" not in tr or "path_loss" not in tr:
        return None

    split, ploss = tr["split"], tr["path_loss"]
    srtt = tr.get("path_srtt_ms")
    frames, n_paths = len(split), len(split[0])
    down = _down_matrix(ploss, down_thr)

    # Live count and relative share (share * n_live) per frame.
    n_live = [max(1, sum(1 for d in row if not d)) for row in down]
    rel = [[split[t][i] * n_live[t] for i in range(n_paths)] for t in range(frames)]

    # -- (0) the forced invariant, reported as an implementation check ------- #
    down_shares = [split[t][i] for t in range(frames) for i in range(n_paths) if down[t][i]]
    invariant = {
        "down_frames": len(down_shares),
        "max_share_on_down_path": max(down_shares) if down_shares else float("nan"),
    }

    # -- (1) recovery: relative share after return, vs own pre-outage level -- #
    curves: List[List[float]] = []   # one normalized curve per churn event
    settle: List[int] = []
    for i in range(n_paths):
        for (s, e) in _outage_intervals([down[t][i] for t in range(frames)]):
            if s < baseline or e >= frames:
                continue                       # need a clean before and after
            base = statistics.fmean(rel[t][i] for t in range(s - baseline, s))
            if base <= 1e-6:                   # path was already unused: no claim
                continue
            after = [rel[t][i] / base for t in range(e, min(e + horizon, frames))]
            if len(after) < horizon:
                continue
            curves.append(after)
            hit = next((k for k, v in enumerate(after) if v >= recover_frac), None)
            if hit is not None:
                settle.append(hit + 1)

    # -- (2) displacement tilt during outages -------------------------------- #
    tilts: List[float] = []
    if srtt:
        for i in range(n_paths):
            for (s, e) in _outage_intervals([down[t][i] for t in range(frames)]):
                if s < baseline:
                    continue
                others = [j for j in range(n_paths)
                          if j != i and not any(down[t][j] for t in range(s, e))]
                if len(others) < 3:
                    continue
                gain, speed = [], []
                for j in others:
                    before = statistics.fmean(rel[t][j] for t in range(s - baseline, s))
                    during = statistics.fmean(rel[t][j] for t in range(s, e))
                    gain.append(during - before)
                    speed.append(-statistics.fmean(srtt[t][j] for t in range(s, e)))
                rho = _spearman(gain, speed)
                if rho == rho:                  # not nan
                    tilts.append(rho)

    out = {
        "frames": frames,
        "invariant": invariant,
        "events": len(curves),
        "recovery_curve": [statistics.fmean(c[k] for c in curves) for k in range(horizon)]
                          if curves else [],
        "recovered_frac": len(settle) / len(curves) if curves else float("nan"),
        "recovery_frames": statistics.fmean(settle) if settle else float("nan"),
        "rel_share_after": statistics.fmean(c[-1] for c in curves) if curves else float("nan"),
        "tilt": statistics.fmean(tilts) if tilts else float("nan"),
        "tilt_events": len(tilts),
    }
    return out


def aggregate(cells: List[dict], key: str) -> Optional[dict]:
    """Mean over cells plus the spread across training seeds (trainSD)."""
    vals = [c[key] for c in cells if key in c and c[key] == c[key]]
    if not vals:
        return None
    by_train: Dict[str, List[float]] = {}
    for c in cells:
        if key in c and c[key] == c[key]:
            by_train.setdefault(c["train"], []).append(c[key])
    per_train = [statistics.fmean(v) for v in by_train.values()]
    return {
        "mean": statistics.fmean(vals),
        "min": min(vals),
        "max": max(vals),
        "train_std": statistics.pstdev(per_train) if len(per_train) > 1 else 0.0,
        "n_cells": len(vals),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--pattern", default="ab-prof2-ev{intent}-tr{intent}",
                    help="run-dir template per intent (default: the D2b diagonal)")
    ap.add_argument("--policy", default="learned")
    ap.add_argument("--down-threshold", type=float, default=1.0,
                    help="path_loss at or above which a path counts as down")
    ap.add_argument("--baseline", type=int, default=30,
                    help="frames before an outage used as that path's own baseline")
    ap.add_argument("--horizon", type=int, default=30,
                    help="frames after recovery to follow the share for")
    ap.add_argument("--recover-frac", type=float, default=0.9,
                    help="fraction of baseline share counted as recovered")
    ap.add_argument("--out", default="runs/reallocation.json")
    args = ap.parse_args()

    report: Dict[str, dict] = {
        "meta": {
            "policy": args.policy,
            "down_threshold": args.down_threshold,
            "baseline_frames": args.baseline,
            "horizon_frames": args.horizon,
            "recover_frac": args.recover_frac,
            "note": "shares are relative to an even split over the live set "
                    "(split * n_live), so outage-time inflation is divided out",
        },
        "intents": {},
    }

    for intent in INTENTS:
        run_dir = os.path.join(args.runs, args.pattern.format(intent=intent), intent)
        cells: List[dict] = []
        for cell_dir in sorted(glob.glob(os.path.join(run_dir, "seed-*-t*"))):
            m = _CELL_RE.search(cell_dir)
            js = os.path.join(cell_dir, "evaluation_results.json")
            if not m or not os.path.exists(js):
                continue
            st = cell_stats(js, args.policy, args.down_threshold,
                            args.baseline, args.horizon, args.recover_frac)
            if st is None or not st["events"]:
                continue
            st["eval_seed"], st["train"] = m.group(1), m.group(2)
            st["cell"] = os.path.basename(cell_dir)
            cells.append(st)

        if not cells:
            print(f"[{intent}] no usable cells under {run_dir}", file=sys.stderr)
            continue

        agg = {k: aggregate(cells, k) for k in
               ("recovered_frac", "recovery_frames", "rel_share_after", "tilt")}
        curves = [c["recovery_curve"] for c in cells if c["recovery_curve"]]
        mean_curve = [statistics.fmean(c[k] for c in curves) for k in range(args.horizon)]
        report["intents"][intent] = {
            "cells": cells,
            "aggregate": agg,
            "mean_recovery_curve": mean_curve,
            "events": sum(c["events"] for c in cells),
            "down_frames": sum(c["invariant"]["down_frames"] for c in cells),
            "max_share_on_down_path": max(c["invariant"]["max_share_on_down_path"]
                                          for c in cells),
        }

        blk = report["intents"][intent]
        print(f"[{intent}] {len(cells)} cells, {blk['events']} churn events, "
              f"{blk['down_frames']:,} down-path frames")
        print(f"    invariant : max share on a down path "
              f"{blk['max_share_on_down_path']:.3e}  (mask-enforced)")
        print(f"    recovered : {agg['recovered_frac']['mean']:.1%} of events reach "
              f"{args.recover_frac:.0%} of baseline "
              f"[trainSD {agg['recovered_frac']['train_std']:.3f}]")
        print(f"    settling  : {agg['recovery_frames']['mean']:.1f} frames "
              f"({agg['recovery_frames']['mean'] / 30:.2f} s) "
              f"[trainSD {agg['recovery_frames']['train_std']:.2f}]")
        print(f"    rel share : {agg['rel_share_after']['mean']:.3f} of baseline at "
              f"+{args.horizon} frames "
              f"[trainSD {agg['rel_share_after']['train_std']:.3f}]")
        t = agg["tilt"]
        print(f"    tilt      : rho {t['mean']:+.3f} between share gain and -sRTT "
              f"[trainSD {t['train_std']:.3f}]  over {sum(c['tilt_events'] for c in cells)} outages")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
