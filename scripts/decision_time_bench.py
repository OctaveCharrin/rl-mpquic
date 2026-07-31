#!/usr/bin/env python3
"""Transport-agent decision-time micro-benchmark vs. path count (thesis item A.3).

The permutation-equivariant path head has a parameter count independent of the
path count N and an inference cost that should be *linear* in N (a shared
per-path encoder + one masked softmax). The thesis extrapolates from a single
measured point -- 0.507 ms at N=6 -- to "roughly 200 paths before the 33 ms
frame budget binds". This script turns that arithmetic into a measurement.

What is timed is exactly what ``src/train/evaluate.py``'s ``_rollout`` times for
the ``learned`` policy: the whole ``split_fn`` -- observation build
(``build_path_state``) *plus* the torch forward pass *plus* the masked softmax
-- since that is the real per-frame cost the frame budget has to absorb. The
same warm-up-then-measure protocol is used (evaluate.py warms each policy 10
times before rolling out; here the warm-up is larger and explicitly discarded).

Full episodes are not needed and not run: the observation is taken from a real
env reset at that N and then re-timed, so the cost measured is the decision, not
the simulator.

    uv run python scripts/decision_time_bench.py \
        --path runs/dyn-s1/path.pth runs/dyn-s2/path.pth runs/dyn-s3/path.pth \
        --out runs/pc-decision-bench.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from typing import Dict, List

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from src.ns3env.realtime_env import HierarchicalRealtimeEnv  # noqa: E402
from src.rl.path_agent import PathAgent  # noqa: E402
from src.train.config import load_config  # noqa: E402

# Role templates shared with scripts/make_pathcount_configs.py, so a synthetic
# N-path topology here has the same character as the swept configs.
sys.path.insert(0, os.path.join(_ROOT, "scripts"))
from make_pathcount_configs import NOMINAL_TOTAL, role_sequence  # noqa: E402


def _topology(n: int) -> List[Dict[str, object]]:
    """N paths, aggregate capacity held at the nominal 15.5 Mbit/s."""
    seq = role_sequence(n)
    scale = NOMINAL_TOTAL / sum(s[0] for s in seq)
    return [
        {"rate": f"{s[0] * scale:.4g}Mbps", "delay": f"{s[1]:g}ms", "cross_frac": s[2]}
        for s in seq
    ]


def bench_one(cfg_path: str, path_ckpt: str, n: int, *, iters: int, warmup: int,
              seed: int = 1000) -> Dict[str, float]:
    import torch

    cfg = load_config(cfg_path)
    cfg.paths = _topology(n)
    if cfg.dynamics is not None:
        cfg.dynamics.min_active = max(1, math.ceil(n / 2))
        cfg.dynamics.corr_groups = [[6 * c + 4, 6 * c + 5] for c in range(n // 6)]
    dp = cfg.make_dataplane("mock", seed=seed)
    env = HierarchicalRealtimeEnv(
        dp, video=cfg.video, weights=cfg.weights,
        episode_seconds=cfg.episode_seconds, vmaf_fn=cfg.build_vmaf_fn(),
        deadline_ms=cfg.deadline_ms,
        intent_conditioning=cfg.intent.conditioning, obs_norm=cfg.intent.obs_norm,
    )
    obs = env.reset(seed=seed)

    sd = torch.load(path_ckpt, map_location="cpu")
    arch = sd.get("arch", "flat") if isinstance(sd, dict) else "flat"
    if arch not in ("scoring", "scoring_attn"):
        raise SystemExit(
            f"{path_ckpt} is a '{arch}' checkpoint; only the permutation-equivariant "
            "heads can be benchmarked at a path count they were not trained on"
        )
    agent = PathAgent(
        env.path_obs_dim, env.num_paths, config=cfg.sac, arch=arch,
        global_dim=env.path_global_dim, path_dim=env.path_feat_dim,
    )
    agent.sac.load_state_dict(sd)
    target = float(obs.current_bitrate_kbps)

    def decide() -> None:
        st = env.build_path_state(obs, target)
        agent.select(st, deterministic=True)

    for _ in range(warmup):
        decide()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        decide()
        samples.append((time.perf_counter() - t0) * 1e3)
    dp.close()

    a = np.asarray(samples)
    return {
        "n": n,
        "mean_ms": float(a.mean()),
        "p50_ms": float(np.percentile(a, 50)),
        "p99_ms": float(np.percentile(a, 99)),
        "max_ms": float(a.max()),
        "iters": len(samples),
        "params": int(sum(p.numel() for p in agent.sac.policy.parameters())),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/dynamic.yaml")
    p.add_argument("--path", nargs="+", required=True,
                   help="path checkpoint(s), one per training seed")
    p.add_argument("--counts", type=int, nargs="+",
                   default=[2, 3, 4, 6, 8, 12, 24, 48, 96])
    p.add_argument("--iters", type=int, default=2000)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--budget-ms", type=float, default=1000.0 / 30.0,
                   help="frame budget the decision must fit inside (30 fps -> 33.3 ms)")
    p.add_argument("--out", default="runs/pc-decision-bench.json")
    args = p.parse_args()

    rows: List[Dict[str, object]] = []
    for n in args.counts:
        per_ckpt = [
            bench_one(args.config, ck, n, iters=args.iters, warmup=args.warmup)
            for ck in args.path
        ]
        row = {
            "n": n,
            "params": per_ckpt[0]["params"],
            "mean_ms": statistics.fmean(r["mean_ms"] for r in per_ckpt),
            "p50_ms": statistics.fmean(r["p50_ms"] for r in per_ckpt),
            "p99_ms": statistics.fmean(r["p99_ms"] for r in per_ckpt),
            "max_ms": max(r["max_ms"] for r in per_ckpt),
            "ckpt_sd_mean_ms": (statistics.stdev([r["mean_ms"] for r in per_ckpt])
                                if len(per_ckpt) > 1 else 0.0),
            "per_ckpt": per_ckpt,
        }
        rows.append(row)
        print(f"N={n:>3}  mean={row['mean_ms']:.4f} ms  p50={row['p50_ms']:.4f}  "
              f"p99={row['p99_ms']:.4f}  max={row['max_ms']:.4f}  "
              f"policy params={row['params']}", flush=True)

    # Least-squares affine fit t(N) = a + b*N on the means, and the N at which
    # the fitted mean / p99 would reach the frame budget.
    ns = np.asarray([r["n"] for r in rows], dtype=float)
    fit: Dict[str, object] = {}
    for key in ("mean_ms", "p99_ms"):
        y = np.asarray([r[key] for r in rows], dtype=float)
        b, a = np.polyfit(ns, y, 1)
        resid = y - (a + b * ns)
        ss_tot = float(((y - y.mean()) ** 2).sum())
        fit[key] = {
            "intercept_ms": float(a),
            "slope_ms_per_path": float(b),
            "r2": float(1.0 - (resid ** 2).sum() / ss_tot) if ss_tot > 0 else 1.0,
            "crossover_n": float((args.budget_ms - a) / b) if b > 0 else None,
        }
        print(f"fit {key}: t(N) = {a:.4f} + {b:.6f}*N ms  "
              f"(R^2={fit[key]['r2']:.4f}), crosses {args.budget_ms:.1f} ms "
              f"at N={fit[key]['crossover_n']:.0f}")

    out = {
        "meta": {
            "config": args.config, "checkpoints": args.path, "iters": args.iters,
            "warmup": args.warmup, "budget_ms": args.budget_ms,
            "measured_max_n": int(max(args.counts)),
            "timed": "build_path_state + policy forward + masked softmax "
                     "(same span evaluate.py times for the learned split)",
        },
        "rows": rows,
        "fit": fit,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
