#!/usr/bin/env python3
"""Changing the intent *while the call is up* -- the case conditioning is for.

Every other intent result in this repo holds the intent fixed for a whole
episode, and that is precisely the regime in which three specialists and one
conditioned policy are interchangeable: a deployment can load the right
specialist at call setup and pay nothing. The conditioned policy's operational
advantage only exists when the intent moves mid-connection -- a call that starts
as screen-share and becomes conversational, or an application that tightens its
deadline under user interaction. Swapping model weights mid-call is a bad
answer; taking the intent as an input is the good one.

This script exercises it. Within a single episode it flips the intent at a fixed
frame and records how the controllers respond, for two arms graded on identical
environment draws:

* **conditioned** -- one policy, `env.set_intent()` called at the switch frame,
  so the intent change is an input flip and nothing else;
* **specialist** -- the per-intent policy trained for the *pre-switch* intent,
  which cannot see the change at all. It is the honest comparison point, because
  it is what a deployment without conditioning would be running at that moment.

Optionally a third arm (`--oracle`) loads the specialist trained for the
*post-switch* intent, which is what a deployment that could swap weights
instantaneously and for free would achieve. It bounds how much of the gap is
recoverable at all.

Run it once per direction. The two are not symmetric -- relaxing a deadline
frees the controller, tightening one puts it immediately out of budget -- and
the `specialist` and `oracle` arms exchange checkpoints when the direction
reverses, so a single invocation covers one direction only.

## What is reported

Per arm and direction, over `--seeds` x `--episodes`:

* the per-frame traces (target bitrate, delivered latency, split entropy),
  aligned on the switch frame, for the figure;
* `settling_frames` -- frames from the switch until the target bitrate first
  enters a band of `--settle-tol` around its own post-switch steady state
  (the last `--steady` frames of the episode);
* `post_qoe` -- mean QoE over the post-switch segment scored under the
  **post-switch** reward, which is the quantity a user experiences after the
  change, and the only one on which the arms are comparable.

Mock backend only: `set_intent` is mock-only by construction (the NS-3 body
takes its deadline as a process-start argument), which `realtime_env.py`
documents.

Usage::

    uv run python scripts/intent_switch.py \\
        --cond-app runs/intent-gl-s1/app.pth --cond-path runs/intent-gl-s1/path.pth \\
        --config configs/dynamic_intent_glob.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from src.ns3env.intent import IntentSpec  # noqa: E402
from src.ns3env.realtime_env import HierarchicalRealtimeEnv  # noqa: E402
from src.rl.app_agent import AppAgent  # noqa: E402
from src.rl.path_agent import PathAgent  # noqa: E402
from src.train.config import load_config  # noqa: E402


def _anchor(cfg, name: str) -> IntentSpec:
    for a in cfg.intent.anchors:
        if a.name == name:
            return a
    raise SystemExit(
        f"anchor {name!r} not in config anchors {[a.name for a in cfg.intent.anchors]}"
    )


def _build_env(cfg, seed: int, spec: IntentSpec) -> HierarchicalRealtimeEnv:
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
    env.set_intent(spec)
    env.reset(seed=seed)
    return env


def _load_agents(cfg, env, app_ckpt: str, path_ckpt: str):
    sd = torch.load(path_ckpt, map_location="cpu")
    arch = sd.get("arch", "flat") if isinstance(sd, dict) else "flat"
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
    return app, agent


def _entropy(split: Sequence[float]) -> float:
    return float(-sum(w * math.log(w) for w in split if w > 1e-12))


def run_episode(cfg, *, seed: int, spec_pre: IntentSpec, spec_post: IntentSpec,
                app_ckpt: str, path_ckpt: str, switch_frame: int,
                follow: bool) -> dict:
    """One episode with an intent flip at `switch_frame`.

    `follow=True` is the conditioned arm: the env is retargeted at the new
    intent, so the observation's intent slots change and the reward/deadline
    move with them. `follow=False` is the specialist arm: the env is retargeted
    identically -- the *world* changes for both, which is the point -- but the
    policy was trained for `spec_pre` and its observation carries no intent
    channel it can use, so it cannot know.
    """
    env = _build_env(cfg, seed, spec_pre)
    app, agent = _load_agents(cfg, env, app_ckpt, path_ckpt)

    tr = {"frame": [], "bitrate_kbps": [], "latency_ms": [], "entropy": [],
          "loss": [], "deadline_ms": []}
    # QoE is a per-window quantity (the App agent's reward), so it is collected
    # at window boundaries as `evaluate.py` does, with the frame it closed on so
    # that pre- and post-switch windows can be separated.
    win_qoe: List[tuple] = []
    obs = env.reset(seed=seed)
    target = obs.current_bitrate_kbps
    have_window = False
    frame = 0
    done = False
    while not done:
        if frame == switch_frame:
            # The world's intent changes for both arms. Only the conditioned
            # policy sees it, because only its observation carries the slots.
            env.set_intent(spec_post)
        if obs.app_decision_due:
            if have_window:
                r, _comps = env.pop_app_window_reward()
                win_qoe.append((frame, float(r)))
            target, _ = app.select(env.build_app_obs(obs), deterministic=True)
            have_window = True
        state = env.build_path_state(obs, target)
        split, _raw = agent.select(state, deterministic=True)
        nxt, _rew, done, info = env.step(target, split)

        tr["frame"].append(frame - switch_frame)
        tr["bitrate_kbps"].append(float(target))
        tr["latency_ms"].append(float(info.latency_ms))
        tr["entropy"].append(_entropy(split))
        tr["loss"].append(float(info.loss))
        tr["deadline_ms"].append(float(env.deadline_ms))
        obs = nxt
        frame += 1
    if have_window:
        r, _comps = env.pop_app_window_reward()
        win_qoe.append((frame, float(r)))
    tr["win_qoe"] = win_qoe
    return tr


def _settling(bitrate: List[float], switch_idx: int, steady: int,
              tol: float) -> Optional[int]:
    """Frames from the switch until bitrate first enters the steady-state band."""
    tail = bitrate[-steady:]
    if not tail:
        return None
    target = statistics.fmean(tail)
    band = tol * max(abs(target), 1.0)
    for k in range(switch_idx, len(bitrate)):
        if abs(bitrate[k] - target) <= band:
            # Require it to stay inside for 10 frames, so a crossing does not count.
            if all(abs(v - target) <= band for v in bitrate[k:k + 10]):
                return k - switch_idx
    return None


def _agg(rows: List[List[float]]) -> List[float]:
    """Element-wise mean over equal-length traces."""
    if not rows:
        return []
    n = min(len(r) for r in rows)
    return [statistics.fmean(r[i] for r in rows) for i in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/dynamic_intent_glob.yaml",
                    help="conditioned-arm config (decides conditioning + obs_norm)")
    ap.add_argument("--spec-config", default="configs/dynamic.yaml",
                    help="config used to build the *specialist* arm's env, which "
                         "has no intent conditioning")
    ap.add_argument("--cond-app", nargs="+", required=True)
    ap.add_argument("--cond-path", nargs="+", required=True)
    ap.add_argument("--spec-app", nargs="+", default=None,
                    help="specialist trained for the PRE-switch intent")
    ap.add_argument("--spec-path", nargs="+", default=None)
    ap.add_argument("--oracle-app", nargs="+", default=None,
                    help="specialist trained for the POST-switch intent (upper bound)")
    ap.add_argument("--oracle-path", nargs="+", default=None)
    ap.add_argument("--from-anchor", default="interactive")
    ap.add_argument("--to-anchor", default="passive")
    ap.add_argument("--switch-frac", type=float, default=0.5,
                    help="fraction of the episode at which the intent flips")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1000, 2000, 3000])
    ap.add_argument("--steady", type=int, default=120,
                    help="frames at the end used as the post-switch steady state")
    ap.add_argument("--settle-tol", type=float, default=0.10)
    ap.add_argument("--out", default="runs/intent-switch.json")
    args = ap.parse_args()

    cfg_cond = load_config(args.config)
    cfg_spec = load_config(args.spec_config)
    fps = cfg_cond.video.fps
    total_frames = int(round(cfg_cond.episode_seconds * fps))
    switch_frame = int(round(args.switch_frac * total_frames))

    # One direction per invocation, deliberately: the `specialist` arm is the
    # policy trained for the *pre-switch* intent and the `oracle` arm the one
    # trained for the *post-switch* intent, so running both directions in a
    # single call would silently swap their meanings.
    directions = [(args.from_anchor, args.to_anchor)]

    report: Dict[str, dict] = {
        "meta": {
            "config": args.config,
            "spec_config": args.spec_config,
            "switch_frame": switch_frame,
            "total_frames": total_frames,
            "fps": fps,
            "seeds": args.seeds,
            "settle_tol": args.settle_tol,
            "steady_frames": args.steady,
            "note": "the intent flips for every arm; only the conditioned arm "
                    "can observe it. QoE after the switch is scored under the "
                    "post-switch reward.",
        },
        "directions": {},
    }

    for pre_name, post_name in directions:
        pre = _anchor(cfg_cond, pre_name)
        post = _anchor(cfg_cond, post_name)
        key = f"{pre_name}->{post_name}"
        arms: Dict[str, dict] = {}

        specs = [("conditioned", cfg_cond, args.cond_app, args.cond_path)]
        if args.spec_app and args.spec_path:
            specs.append(("specialist", cfg_spec, args.spec_app, args.spec_path))
        if args.oracle_app and args.oracle_path:
            specs.append(("oracle", cfg_spec, args.oracle_app, args.oracle_path))

        for arm, cfg, apps, paths in specs:
            traces, settles, post_qoes = [], [], []
            per_train: List[List[float]] = []   # post-switch QoE grouped by checkpoint
            for ac, pc in zip(apps, paths):
                per_train.append([])
                for sd in args.seeds:
                    tr = run_episode(
                        cfg, seed=sd, spec_pre=pre, spec_post=post,
                        app_ckpt=ac, path_ckpt=pc,
                        switch_frame=switch_frame, follow=(arm == "conditioned"),
                    )
                    traces.append(tr)
                    s = _settling(tr["bitrate_kbps"], switch_frame,
                                  args.steady, args.settle_tol)
                    if s is not None:
                        settles.append(s)
                    # Only windows that closed after the switch are scored under
                    # the post-switch reward; the window straddling the switch is
                    # dropped, since half of it was earned under the old one.
                    after = [q for f, q in tr["win_qoe"]
                             if f > switch_frame + cfg.video.fps]
                    if after:
                        q = statistics.fmean(after)
                        post_qoes.append(q)
                        per_train[-1].append(q)

            arms[arm] = {
                "cells": len(traces),
                "settled_frac": len(settles) / len(traces) if traces else float("nan"),
                "settling_frames": statistics.fmean(settles) if settles else float("nan"),
                "settling_s": statistics.fmean(settles) / fps if settles else float("nan"),
                "post_qoe": statistics.fmean(post_qoes),
                "post_qoe_sd": statistics.pstdev(post_qoes) if len(post_qoes) > 1 else 0.0,
                # trainSD, the spread the chapter's decision rule is stated
                # against: the SD of per-checkpoint means, not of all cells.
                "post_qoe_train_sd": statistics.pstdev(
                    [statistics.fmean(v) for v in per_train if v]
                ) if len([v for v in per_train if v]) > 1 else 0.0,
                "per_train_mean": [statistics.fmean(v) for v in per_train if v],
                "mean_trace": {k: _agg([t[k] for t in traces])
                               for k in ("frame", "bitrate_kbps", "latency_ms",
                                         "entropy", "deadline_ms")},
            }
            a = arms[arm]
            print(f"[{key}] {arm:12s}  post-switch QoE {a['post_qoe']:+.4f} "
                  f"[trainSD {a['post_qoe_train_sd']:.3f}]   "
                  f"per-seed {['%+.3f' % v for v in a['per_train_mean']]}   "
                  f"settles in {a['settling_frames']:.1f} frames "
                  f"({a['settling_s']:.2f} s)")

        if "specialist" in arms:
            d = arms["conditioned"]["post_qoe"] - arms["specialist"]["post_qoe"]
            print(f"[{key}] conditioned - specialist = {d:+.4f} QoE after the switch")
            arms["delta_vs_specialist"] = d
        if "oracle" in arms:
            d = arms["conditioned"]["post_qoe"] - arms["oracle"]["post_qoe"]
            print(f"[{key}] conditioned - oracle     = {d:+.4f} QoE after the switch")
            arms["delta_vs_oracle"] = d
        report["directions"][key] = arms
        print()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
