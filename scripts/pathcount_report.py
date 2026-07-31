#!/usr/bin/env python3
"""Aggregate the path-count sweep into the numbers the thesis quotes (item A).

``scripts/ab_eval.py`` already writes ``ab_summary.json`` per path count. This
script joins the sweep back together and adds the two things the summary does
not carry:

* **Per-cell ranking** -- whether ``learned`` is top of its cell, counted over
  the (training checkpoint x evaluation seed) grid. ``ab_summary.json`` records
  a stability verdict but not the count, and the reporting contract
  (``docs/RESULTS.md`` §10) asks for ranking per cell, not only on the mean.
* **Decision-time percentiles** -- ``evaluate.py``'s ``_stats`` stops at p95.
  The per-call ``path_decision_ms`` array is in every cell's
  ``evaluation_results.json`` (warm-up already discarded by ``run_evaluation``),
  so p99 is recovered by pooling those arrays across the nine cells.

    uv run python scripts/pathcount_report.py --out runs/pc-report.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
from typing import Dict, List, Optional

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

POLICIES = ["learned", "path_only_gcc", "webrtc", "single", "app_only",
            "proportional", "even", "random"]


def _load(p: str):
    with open(p) as fh:
        return json.load(fh)


def _cells(run_dir: str) -> List[str]:
    return sorted(glob.glob(os.path.join(run_dir, "learned", "seed-*")))


def analyse(run_dir: str) -> Optional[Dict[str, object]]:
    summ_path = os.path.join(run_dir, "ab_summary.json")
    if not os.path.exists(summ_path):
        return None
    arm = _load(summ_path)["sets"]["learned"]

    percell_qoe: Dict[str, Dict[str, float]] = {}
    dec: Dict[str, List[float]] = {}
    app_dec: List[float] = []
    n_paths = None
    for cell in _cells(run_dir):
        res_path = os.path.join(cell, "evaluation_results.json")
        if not os.path.exists(res_path):
            continue
        res = _load(res_path)
        n_paths = res["meta"]["num_paths"]
        name = os.path.basename(cell)
        for policy, s in res["summary"].items():
            percell_qoe.setdefault(policy, {})[name] = float(s["qoe"]["mean"])
        dec.setdefault("learned", []).extend(
            res["distributions"]["learned"]["path_decision_ms"])
        app_dec.extend(res["distributions"]["learned"]["app_decision_ms"])

    cells = sorted(next(iter(percell_qoe.values())))
    wins = 0
    losers: List[str] = []
    for c in cells:
        top = max(percell_qoe, key=lambda p: percell_qoe[p][c])
        if top == "learned":
            wins += 1
        else:
            losers.append(f"{c}->{top}")

    d = np.asarray(dec["learned"], dtype=float)
    a = np.asarray(app_dec, dtype=float)
    return {
        "run_dir": os.path.relpath(run_dir, _ROOT),
        "num_paths": n_paths,
        "cells": len(cells),
        "qoe": {
            p: {"mean": arm[p]["qoe"]["mean"],
                "train_sd": arm[p]["qoe"].get("train_std", 0.0)}
            for p in POLICIES if p in arm
        },
        "learned_first_cells": wins,
        "cells_lost_to": losers,
        "path_decision_ms": {
            "mean": float(d.mean()), "p50": float(np.percentile(d, 50)),
            "p95": float(np.percentile(d, 95)), "p99": float(np.percentile(d, 99)),
            "max": float(d.max()), "n_calls": int(d.size),
        },
        "app_decision_ms": {
            "mean": float(a.mean()), "p99": float(np.percentile(a, 99)),
            "n_calls": int(a.size),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default=os.path.join(_ROOT, "runs"))
    p.add_argument("--modes", nargs="+", default=["fixed_total", "fixed_perpath"])
    p.add_argument("--counts", type=int, nargs="+", default=[2, 3, 4, 6, 8, 12])
    p.add_argument("--out", default=os.path.join(_ROOT, "runs", "pc-report.json"))
    args = p.parse_args()

    out: Dict[str, object] = {}
    for mode in args.modes:
        rows = []
        for n in args.counts:
            r = analyse(os.path.join(args.runs, f"pc-{mode}-n{n:02d}"))
            if r is not None:
                rows.append(r)
        out[mode] = rows
        if not rows:
            continue
        print(f"\n{'=' * 108}\n{mode}\n{'=' * 108}")
        head = (f"{'N':>3}{'learned':>10}{'[tSD]':>8}{'webrtc':>9}{'p_only':>9}"
                f"{'single':>9}{'app_only':>10}{'prop':>8}{'even':>8}"
                f"{'first':>7}{'dec_mean':>10}{'dec_p99':>9}")
        print(head)
        print("-" * len(head))
        for r in rows:
            q = r["qoe"]
            print(
                f"{r['num_paths']:>3}{q['learned']['mean']:>10.3f}"
                f"{q['learned']['train_sd']:>8.3f}"
                f"{q['webrtc']['mean']:>9.3f}{q['path_only_gcc']['mean']:>9.3f}"
                f"{q['single']['mean']:>9.3f}{q['app_only']['mean']:>10.3f}"
                f"{q['proportional']['mean']:>8.3f}{q['even']['mean']:>8.3f}"
                f"{str(r['learned_first_cells']) + '/' + str(r['cells']):>7}"
                f"{r['path_decision_ms']['mean']:>10.4f}"
                f"{r['path_decision_ms']['p99']:>9.4f}"
            )
        for r in rows:
            if r["cells_lost_to"]:
                print(f"  N={r['num_paths']}: learned lost cells "
                      + ", ".join(r["cells_lost_to"]))
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
