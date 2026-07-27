#!/usr/bin/env python3
"""
W2 — measure intent conditioning on **trained** policies, over on-distribution states.

``tests/test_intent_conditioning.py`` establishes the property at arbitrary
weights; this script produces the *numbers the thesis cites*, from real
checkpoints and real decision contexts sampled out of evaluation rollouts.

For each checkpoint it reports, per decision context:

* **behavioral divergence** — mean pairwise total-variation distance between the
  splits produced under the K named intents, holding the context fixed
  (``docs/THESIS_BRIEF.md`` §4.2; the continuous analogue of Chapter 4's
  ``(d-1)/(min(K,N)-1)``). In ``[0, 1]``; 0 means the intent changed nothing.
* **max component deviation** — the largest change in any single path's share.
* **common-mode fraction** of the logit perturbation — how much of the intent's
  effect on the per-path logits is the constant component the softmax discards.
  A global-only arm should be almost entirely common-mode.

Two sweep modes:

``--freeze-context`` (default)
    Rebuild only the intent slots of a fixed ``PathState``. Isolates the
    conditioning channel: this is the proposition's setting.
``--rebuild``
    Rebuild the whole observation after ``set_intent``. This is the end-to-end
    question, and under Variant A (``obs_norm: profile``) it additionally carries
    the per-profile normalizer leak.

Usage::

    uv run python scripts/intent_probe.py --config configs/dynamic_intent.yaml \\
        --path runs/intent-pp-s{1,2,3}/path.pth --app runs/intent-pp-s{1,2,3}/app.pth \\
        --label perpath --out runs/probe-intent-pp

    # the control arm, which should be ~0 in the frozen-context mode
    uv run python scripts/intent_probe.py --config configs/dynamic_intent_glob.yaml \\
        --path runs/intent-gl-s{1,2,3}/path.pth --app runs/intent-gl-s{1,2,3}/app.pth \\
        --label global --out runs/probe-intent-gl
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ns3env.intent import INTENT_DIM, split_divergence  # noqa: E402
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
            f"{path_ckpt}: arch={arch!r}. The cancellation result is about the "
            "per-path scoring head; a flat agent has no per-path logits."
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
    """Roll the *policy itself* out and snapshot decision contexts along the way.

    On-distribution matters: a divergence measured at states the policy never
    visits says nothing about its deployed behavior.
    """
    ctxs = []
    obs = env.reset(seed=env.dp.config.seed)
    target = obs.current_bitrate_kbps
    frame = 0
    while len(ctxs) < n_contexts:
        if obs.app_decision_due:
            target, _ = app.select(env.build_app_obs(obs), deterministic=True)
        state = env.build_path_state(obs, target)
        if frame % stride == 0 and frame > 30:
            ctxs.append((obs, float(target), state))
        split, _raw = agent.select(state, deterministic=True)
        obs, _r, done, _i = env.step(target, split)
        frame += 1
        if done:
            obs = env.reset(seed=env.dp.config.seed + len(ctxs) + 1)
            target = obs.current_bitrate_kbps
    return ctxs


def _probe_one(env, agent, ctxs, specs, *, rebuild: bool):
    """Per-context divergence / deviation / common-mode fraction over the intents."""
    rows = []
    for obs, target, base_state in ctxs:
        splits, logits = [], []
        for spec in specs:
            env.set_intent(spec)
            if rebuild:
                state = env.build_path_state(obs, target)
            else:
                state = PathState(
                    glob=base_state.glob.copy(),
                    paths=base_state.paths.copy(),
                    mask=base_state.mask.copy(),
                )
                feat = spec.features().astype(np.float32)
                if env.intent_conditioning != "none":
                    state.glob[-INTENT_DIM:] = feat
                if env.intent_conditioning == "perpath":
                    state.paths[:, -INTENT_DIM:] = feat
            split, raw = agent.select(state, deterministic=True)
            splits.append(np.asarray(split, dtype=np.float64))
            logits.append(np.asarray(raw, dtype=np.float64))

        arr = np.asarray(logits)
        delta = arr - arr[0]
        total = float(np.abs(delta).max())
        # The part the softmax does NOT discard: deviation from the per-context mean.
        residual = float(np.abs(delta - delta.mean(axis=1, keepdims=True)).max())
        rows.append(
            {
                "divergence": split_divergence(splits),
                "max_component_deviation": max(
                    float(np.max(np.abs(s - splits[0]))) for s in splits
                ),
                "logit_shift_max": total,
                "common_mode_fraction": (1.0 - residual / total) if total > 0 else 1.0,
                "active_paths": float(base_state.mask.sum()),
            }
        )
    return rows


def _agg(rows, key):
    a = np.asarray([r[key] for r in rows], dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "max": float(a.max()),
        "min": float(a.min()),
        "p95": float(np.percentile(a, 95)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/dynamic_intent.yaml")
    p.add_argument("--path", required=True, nargs="+", help="path.pth per training seed")
    p.add_argument("--app", required=True, nargs="+", help="app.pth per training seed")
    p.add_argument("--label", default="arm")
    p.add_argument("--seed", type=int, default=1000, help="evaluation env seed")
    p.add_argument("--contexts", type=int, default=200)
    p.add_argument("--stride", type=int, default=7, help="frames between snapshots")
    p.add_argument("--rebuild", action="store_true",
                   help="rebuild the full observation per intent (end-to-end; "
                        "includes the Variant A normalizer leak) instead of "
                        "varying only the intent slots")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    if len(args.path) != len(args.app):
        raise SystemExit("--path and --app must list the same number of checkpoints")

    cfg = load_config(args.config)
    if not cfg.intent.enabled:
        raise SystemExit(
            f"{args.config} has intent.conditioning=none — nothing to probe."
        )
    specs = cfg.intent.anchors
    if len(specs) < 2:
        raise SystemExit("need >= 2 intent anchors to measure divergence")

    per_seed = []
    for i, (pc, ac) in enumerate(zip(args.path, args.app)):
        env, agent, app = _build(cfg, args.seed, pc, ac)
        ctxs = _sample_contexts(
            env, agent, app, n_contexts=args.contexts, stride=args.stride
        )
        rows = _probe_one(env, agent, ctxs, specs, rebuild=args.rebuild)
        env.dp.close()
        per_seed.append(
            {
                "path_ckpt": pc,
                "app_ckpt": ac,
                "contexts": len(rows),
                "divergence": _agg(rows, "divergence"),
                "max_component_deviation": _agg(rows, "max_component_deviation"),
                "common_mode_fraction": _agg(rows, "common_mode_fraction"),
            }
        )
        print(
            f"[{args.label} seed{i+1}] div mean={per_seed[-1]['divergence']['mean']:.3e} "
            f"max={per_seed[-1]['divergence']['max']:.3e}  "
            f"common-mode={per_seed[-1]['common_mode_fraction']['mean']:.3f}  "
            f"({len(rows)} contexts)",
            flush=True,
        )

    div_means = np.array([s["divergence"]["mean"] for s in per_seed])
    result = {
        "meta": {
            "label": args.label,
            "config": args.config,
            "conditioning": cfg.intent.conditioning,
            "obs_norm": cfg.intent.obs_norm,
            "mode": "rebuild" if args.rebuild else "freeze-context",
            "intents": [s.name for s in specs],
            "K": len(specs),
            "eval_seed": args.seed,
            "contexts_per_seed": args.contexts,
        },
        "per_seed": per_seed,
        "divergence_mean_over_seeds": float(div_means.mean()),
        # Training-seed spread, per the RESULTS.md reporting contract.
        "divergence_trainSD": float(div_means.std(ddof=1)) if len(div_means) > 1 else 0.0,
    }

    print(
        f"\n{args.label}: divergence {result['divergence_mean_over_seeds']:.4e} "
        f"(trainSD {result['divergence_trainSD']:.2e}) over {len(per_seed)} training seeds, "
        f"K={len(specs)} intents, mode={result['meta']['mode']}"
    )

    out = args.out or f"runs/probe-intent-{args.label}"
    os.makedirs(out, exist_ok=True)
    dest = os.path.join(out, "intent_probe.json")
    with open(dest, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"saved {dest}")


if __name__ == "__main__":
    main()
