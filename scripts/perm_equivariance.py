#!/usr/bin/env python3
"""Permutation equivariance of the traffic split, measured on trained policies.

`sec:p2design:scoring` asserts that the scoring transport agent is
permutation-equivariant: relabelling the paths permutes the split and changes
nothing else. Chapter 4 backs the discrete counterpart with a 32256-trial
invariance test; this chapter has only `tests/test_scoring_agent.py`, which
checks the *critic* on **one** randomly initialised network with **one**
permutation. That is a unit test, not a measurement.

This script produces the measurement, and on the two objects the design claims
it for:

* **Policy equivariance.** For a context with live-path set `S` and a
  permutation `pi`, `split(pi . state)` must equal `pi . split(state)`,
  component by component. Reported as the max absolute deviation over all
  components of all trials -- the statistic that cannot be rescued by averaging.
* **Critic invariance.** The Deep Sets masked mean-pool should give a value
  estimate that does not move at all: `Q(pi . state, pi . action) == Q(state,
  action)`. Reported as max absolute deviation in Q, and also relative to the
  spread of Q over the contexts, since an absolute tolerance on a value function
  means nothing without its scale.

Contexts are sampled **on-distribution**, by rolling the policy itself out, for
the same reason `intent_probe.py` does: a property verified at states the policy
never visits says nothing about deployed behaviour. Permutations are drawn over
the full path set, so live and dead paths move together and the mask is carried
with them -- which is the case that actually matters under churn, and the one a
fixed-slot architecture cannot satisfy.

**No training and no simulation beyond the rollouts needed to collect contexts.**

Usage::

    uv run python scripts/perm_equivariance.py \\
        --path runs/dyn-s1/path.pth runs/dyn-s2/path.pth runs/dyn-s3/path.pth \\
        --app  runs/dyn-s1/app.pth  runs/dyn-s2/app.pth  runs/dyn-s3/app.pth
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from src.ns3env.realtime_env import HierarchicalRealtimeEnv, PathState  # noqa: E402
from src.rl.app_agent import AppAgent  # noqa: E402
from src.rl.path_agent import PathAgent  # noqa: E402
from src.train.config import load_config  # noqa: E402


def _build(cfg, seed, path_ckpt, app_ckpt):
    """Env + loaded agents, sized from the checkpoint's own architecture tag."""
    env = HierarchicalRealtimeEnv(
        cfg.mock_dataplane(seed=seed),
        video=cfg.video,
        weights=cfg.weights,
        episode_seconds=cfg.episode_seconds,
        vmaf_fn=cfg.build_vmaf_fn(),
        deadline_ms=cfg.deadline_ms,
        intent_conditioning=cfg.intent.conditioning,
        obs_norm=cfg.intent.obs_norm,
    )
    env.reset(seed=seed)

    sd = torch.load(path_ckpt, map_location="cpu")
    arch = sd.get("arch", "flat") if isinstance(sd, dict) else "flat"
    if arch not in ("scoring", "scoring_attn"):
        raise SystemExit(
            f"{path_ckpt}: arch={arch!r}. Permutation equivariance is a property "
            "of the per-path scoring head; a flat agent has fixed path slots and "
            "cannot have it."
        )
    agent = PathAgent(
        env.path_obs_dim, env.num_paths, config=cfg.sac, arch=arch,
        global_dim=env.path_global_dim, path_dim=env.path_feat_dim,
    )
    agent.sac.load_state_dict(sd)

    app = AppAgent(
        env.app_obs_dim,
        min_kbps=cfg.video.min_bitrate_kbps,
        max_kbps=cfg.video.max_bitrate_kbps,
        config=cfg.sac,
    )
    app.sac.load_state_dict(torch.load(app_ckpt, map_location="cpu"))
    return env, agent, app


def _sample_contexts(env, agent, app, *, n_contexts: int, stride: int):
    """Roll the policy out and snapshot decision contexts along the way."""
    ctxs = []
    obs = env.reset(seed=env.dp.config.seed)
    target = obs.current_bitrate_kbps
    frame = 0
    while len(ctxs) < n_contexts:
        if obs.app_decision_due:
            target, _ = app.select(env.build_app_obs(obs), deterministic=True)
        state = env.build_path_state(obs, target)
        if frame % stride == 0 and frame > 30:
            ctxs.append(state)
        split, _raw = agent.select(state, deterministic=True)
        obs, _r, done, _i = env.step(target, split)
        frame += 1
        if done:
            obs = env.reset(seed=env.dp.config.seed + len(ctxs) + 1)
            target = obs.current_bitrate_kbps
    return ctxs


def _q_values(agent, state: PathState, action: np.ndarray) -> np.ndarray:
    """Both critic heads for one (state, action), as a length-2 array."""
    sac = agent.sac
    g = torch.as_tensor(state.glob, dtype=torch.float32).unsqueeze(0)
    p = torch.as_tensor(state.paths, dtype=torch.float32).unsqueeze(0)
    m = torch.as_tensor(state.mask, dtype=torch.float32).unsqueeze(0)
    a = torch.as_tensor(action, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        q1, q2 = sac.critic(g, p, m, a)
        if hasattr(sac.critic, "denormalize"):
            q1, q2 = sac.critic.denormalize(q1), sac.critic.denormalize(q2)
    return np.array([q1.item(), q2.item()], dtype=np.float64)


def run_checkpoint(cfg, seed, path_ckpt, app_ckpt, *, n_contexts, stride,
                   n_perms, rng) -> dict:
    env, agent, app = _build(cfg, seed, path_ckpt, app_ckpt)
    ctxs = _sample_contexts(env, agent, app, n_contexts=n_contexts, stride=stride)
    n = env.num_paths

    split_dev: List[float] = []
    q_dev: List[float] = []
    q_scale: List[float] = []
    trials = 0

    for state in ctxs:
        base_split, base_raw = agent.select(state, deterministic=True)
        base_q = _q_values(agent, state, base_raw)
        q_scale.append(float(np.mean(np.abs(base_q))))

        for _ in range(n_perms):
            pi = rng.permutation(n)
            permuted = PathState(
                glob=state.glob,
                paths=state.paths[pi],
                mask=state.mask[pi],
            )
            perm_split, perm_raw = agent.select(permuted, deterministic=True)
            # Equivariance: permuting the input must permute the output.
            split_dev.append(float(np.max(np.abs(perm_split - base_split[pi]))))
            # Invariance of the value, evaluated at the correspondingly
            # permuted action so that (state, action) names the same decision.
            q_dev.append(float(np.max(np.abs(
                _q_values(agent, permuted, base_raw[pi]) - base_q))))
            trials += 1

    q_spread = float(np.std([s for s in q_scale])) if q_scale else float("nan")
    return {
        "checkpoint": path_ckpt,
        "num_paths": n,
        "contexts": len(ctxs),
        "perms_per_context": n_perms,
        "trials": trials,
        "split_max_dev": max(split_dev) if split_dev else float("nan"),
        "split_mean_dev": float(np.mean(split_dev)) if split_dev else float("nan"),
        "q_max_dev": max(q_dev) if q_dev else float("nan"),
        "q_mean_dev": float(np.mean(q_dev)) if q_dev else float("nan"),
        "q_abs_scale": float(np.mean(q_scale)) if q_scale else float("nan"),
        "q_context_spread": q_spread,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/dynamic.yaml")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--path", nargs="+", required=True, help="path.pth checkpoints")
    ap.add_argument("--app", nargs="+", required=True, help="app.pth checkpoints")
    ap.add_argument("--seed", type=int, default=1000, help="evaluation seed")
    ap.add_argument("--contexts", type=int, default=200,
                    help="on-distribution decision contexts per checkpoint")
    ap.add_argument("--stride", type=int, default=7,
                    help="frames between snapshots while rolling out")
    ap.add_argument("--perms", type=int, default=60,
                    help="random permutations per context")
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--out", default="runs/perm-equivariance.json")
    args = ap.parse_args()

    if len(args.path) != len(args.app):
        ap.error("--path and --app must list the same number of checkpoints")

    cfg = load_config(args.config, profile=args.profile)
    rng = np.random.default_rng(args.rng_seed)

    rows = []
    for pth, appck in zip(args.path, args.app):
        row = run_checkpoint(cfg, args.seed, pth, appck,
                             n_contexts=args.contexts, stride=args.stride,
                             n_perms=args.perms, rng=rng)
        rows.append(row)
        print(f"{pth}: {row['trials']:,} trials over {row['contexts']} contexts, "
              f"N={row['num_paths']}")
        print(f"    split  max dev {row['split_max_dev']:.3e}  "
              f"mean {row['split_mean_dev']:.3e}")
        print(f"    critic max dev {row['q_max_dev']:.3e}  "
              f"mean {row['q_mean_dev']:.3e}  "
              f"(|Q| ~ {row['q_abs_scale']:.3f}, context spread {row['q_context_spread']:.3f})")

    total = sum(r["trials"] for r in rows)
    split_max = max(r["split_max_dev"] for r in rows)
    q_max = max(r["q_max_dev"] for r in rows)
    scale = float(np.mean([r["q_context_spread"] for r in rows]))
    report = {
        "meta": {
            "config": args.config,
            "profile": args.profile,
            "eval_seed": args.seed,
            "trials_total": total,
            "note": "permutations are drawn over the full path set, so the "
                    "liveness mask permutes with the rows",
        },
        "checkpoints": rows,
        "totals": {
            "trials": total,
            "split_max_dev": split_max,
            "q_max_dev": q_max,
            "q_max_dev_relative_to_context_spread": q_max / scale if scale else float("nan"),
        },
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)

    print(f"\nTOTAL {total:,} permutation trials")
    print(f"  split  max component deviation : {split_max:.3e}")
    print(f"  critic max value deviation     : {q_max:.3e} "
          f"({q_max / scale:.2e} of the between-context spread)")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
