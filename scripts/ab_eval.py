#!/usr/bin/env python3
"""Multi-seed A/B evaluation harness -- the "ruler" for reward/algorithm changes.

Wraps ``run_evaluation(..., ablation=True)`` over a *grid* of runs and aggregates
them, so no reward or algorithm change is judged on a single lucky seed. This is
the measurement foundation the roadmap's Phase 1-3 experiments are graded against
(ROADMAP tasks 0.2 / 0.3).

**Two seed axes, and the difference matters.** An arm is a set of *training*
checkpoints evaluated over a set of *evaluation* seeds; each (checkpoint, eval
seed) pair is one **cell**. Evaluation seeds vary only the environment, so a CI
over them alone measures env noise -- not whether the *learner* reliably produces
a good policy. Pass one checkpoint per training seed (``--app a1 a2 a3 --path p1
p2 p3``) and the reported ``trainSD`` (spread of the per-training-seed means)
exposes runs that diverged, which an eval-seed CI cannot see.

Two modes:

* **single** (default) -- one arm over the cell grid. Emits per-policy
  mean/std/CI, ``trainSD`` when several checkpoints are given, a ranking-stability
  verdict per cell (REWARD_TUNING S5C), and the per-window ``qoe_components``
  dump (via each run's JSON) for later reward calibration (Phase 2.2).
* **compare** (``--app-b/--path-b``) -- two arms (e.g. baseline vs +P1) over the
  same grid; prints per-policy QoE deltas. When both arms share the same cells
  the delta is **paired** (per-cell differences, which cancels env noise); it
  falls back to the unpaired combined-CI when they do not.

Usage:
    uv run python scripts/ab_eval.py --config configs/dynamic.yaml \
        --app runs/<run>/app.pth --path runs/<run>/path.pth \
        --seeds 1000 2000 3000 --episodes 5

    # three training seeds per arm (the statistically meaningful form):
    uv run python scripts/ab_eval.py --config configs/dynamic.yaml \
        --app   runs/base-s{1,2,3}/app.pth  --path   runs/base-s{1,2,3}/path.pth \
        --app-b runs/p1-s{1,2,3}/app.pth    --path-b runs/p1-s{1,2,3}/path.pth \
        --seeds 1000 2000 3000 --label-a baseline --label-b p1
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from src.train.config import load_config  # noqa: E402
from src.train.evaluate import run_evaluation  # noqa: E402

# Per-policy scalar metrics we aggregate across seeds. Each maps a per-run
# ``summary[policy]`` block to a single scalar (the run's central value).
_METRICS: Dict[str, callable] = {
    "qoe": lambda s: s["qoe"]["mean"],
    "vmaf": lambda s: s["vmaf"]["mean"],
    "latency_ms": lambda s: s["latency_ms"]["mean"],
    "jitter_ms": lambda s: s["jitter_ms"]["mean"],
    "loss": lambda s: s["loss"]["mean"],
    "deadline_miss_rate": lambda s: s["deadline_miss_rate"],
    "bitrate_kbps": lambda s: s["bitrate_kbps"]["mean"],
}


def _agg(values: List[float]) -> Dict[str, float]:
    """Across-cell mean / std / 95% CI half-width (normal approx)."""
    n = len(values)
    mean = statistics.fmean(values) if n else 0.0
    std = statistics.stdev(values) if n > 1 else 0.0
    ci95 = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
    return {"mean": mean, "std": std, "ci95": ci95, "n": n}


def _cell_key(train_idx: int, seed: int) -> str:
    """Stable name for one (training checkpoint, evaluation seed) pair."""
    return f"t{train_idx}/s{seed}"


def _paired_delta(
    a: Dict[str, float], b: Dict[str, float]
) -> Optional[Dict[str, float]]:
    """Paired ``b - a`` over the cells both arms share.

    Pairing per cell cancels the environment noise the two arms have in common,
    so it is strictly more powerful than differencing two independent means. See
    the module docstring. Returns ``None`` when fewer than two cells are shared
    (nothing to pair), so the caller can fall back to the unpaired comparison.
    """
    shared = sorted(set(a) & set(b))
    if len(shared) < 2:
        return None
    diffs = [b[c] - a[c] for c in shared]
    mean = statistics.fmean(diffs)
    std = statistics.stdev(diffs)
    return {
        "mean": mean,
        "std": std,
        "ci95": 1.96 * std / math.sqrt(len(diffs)),
        "n": len(diffs),
        "n_positive": sum(1 for d in diffs if d > 0),
    }


def _run_cell_ns3(
    *,
    config_path: str,
    profile: Optional[str],
    episodes: int,
    seed: int,
    app_ckpt: str,
    path_ckpt: str,
    cell_dir: str,
    use_learned_vmaf: Optional[bool],
) -> Dict[str, object]:
    """Run one NS-3 cell in a **fresh process** and read its JSON back.

    ns3-ai can create its shared-memory segment exactly once per process. The
    segment is a function-local ``static`` inside ``Ns3AiMsgInterfaceImpl``'s
    constructor (``contrib/ai/model/msg-interface/ns3-ai-msg-interface.h``), so a
    second ``Experiment`` in the same interpreter unlinks the shm file, *skips*
    re-constructing the already-initialized static segment, and then throws
    ``boost::interprocess_exception::library_error`` when it tries to construct
    message objects that are still living in it. ``Experiment``'s own singleton
    guard does not catch this: it writes ``self._created``, an instance
    attribute, so the class attribute stays ``False`` and a second instance
    sails past it into the boost error. One process per cell is the only way to
    sweep a grid.

    It is also the only way ``--seeds`` means anything on NS-3: the seed is a
    process-start CLI argument, so an in-band ``ACT_RESET`` cannot re-seed the
    simulator.
    """
    cell_dir = os.path.abspath(cell_dir)
    cmd = [
        sys.executable,
        os.path.join(_ROOT, "evaluate.py"),
        "--config", config_path,
        "--backend", "ns3",
        "--episodes", str(episodes),
        "--seed", str(seed),
        "--app", app_ckpt,
        "--path", path_ckpt,
        "--out", cell_dir,
        "--ablation",
    ]
    if profile:
        cmd += ["--profile", profile]
    if use_learned_vmaf:
        cmd += ["--learned-vmaf"]
    proc = subprocess.run(cmd, cwd=_ROOT)
    if proc.returncode != 0:
        raise SystemExit(
            f"NS-3 cell failed (exit {proc.returncode}). Reproduce with:\n  "
            + " ".join(cmd)
        )
    with open(os.path.join(cell_dir, "evaluation_results.json")) as fh:
        return json.load(fh)


def _run_set(
    cfg,
    *,
    label: str,
    app_ckpts: List[str],
    path_ckpts: List[str],
    seeds: List[int],
    episodes: int,
    backend: str,
    out_dir: str,
    use_learned_vmaf: Optional[bool],
    config_path: str = "configs/dynamic.yaml",
    profile: Optional[str] = None,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Run one arm over the (checkpoint x evaluation-seed) grid; aggregate it.

    Returns ``{policy: {metric: {mean,std,ci95,n[,train_std]}}}`` plus a special
    ``__percell__`` entry ``{policy: {cell_key: qoe}}`` used for ranking
    stability and for the paired A/B delta. ``train_std`` is present only when
    more than one checkpoint was given: it is the standard deviation of the
    per-training-seed mean QoE, i.e. how much the *learner* varies run to run.

    ``--backend ns3`` runs each cell in its own subprocess (see
    :func:`_run_cell_ns3`); ``mock`` stays in-process. Cells are sequential
    either way -- concurrent NS-3 jobs collide on the shared-memory segment.
    """
    # policy -> metric -> [per-cell scalar]
    collected: Dict[str, Dict[str, List[float]]] = {}
    # policy -> train_idx -> [qoe per eval seed]
    per_train_qoe: Dict[str, Dict[int, List[float]]] = {}
    percell_qoe: Dict[str, Dict[str, float]] = {}
    multi = len(app_ckpts) > 1

    for train_idx, (app_ckpt, path_ckpt) in enumerate(zip(app_ckpts, path_ckpts)):
        for seed in seeds:
            # Single-checkpoint layout stays "seed-<s>" so existing runs/ab-*/
            # directory trees remain readable.
            cell_name = f"seed-{seed}-t{train_idx}" if multi else f"seed-{seed}"
            cell_dir = os.path.join(out_dir, label, cell_name)
            tag = f" ckpt {train_idx} ({app_ckpt})" if multi else ""
            print(f"\n=== {label}: seed {seed}{tag} ===", flush=True)
            if backend == "ns3":
                res = _run_cell_ns3(
                    config_path=config_path,
                    profile=profile,
                    episodes=episodes,
                    seed=seed,
                    app_ckpt=app_ckpt,
                    path_ckpt=path_ckpt,
                    cell_dir=cell_dir,
                    use_learned_vmaf=use_learned_vmaf,
                )
            else:
                res = run_evaluation(
                    cfg,
                    backend=backend,
                    episodes=episodes,
                    seed=seed,
                    app_ckpt=app_ckpt,
                    path_ckpt=path_ckpt,
                    out_dir=cell_dir,
                    save_json=True,
                    use_learned_vmaf=use_learned_vmaf,
                    ablation=True,
                )
            for policy, s in res["summary"].items():
                pm = collected.setdefault(policy, {m: [] for m in _METRICS})
                for m, fn in _METRICS.items():
                    pm[m].append(float(fn(s)))
                qoe = float(s["qoe"]["mean"])
                percell_qoe.setdefault(policy, {})[_cell_key(train_idx, seed)] = qoe
                per_train_qoe.setdefault(policy, {}).setdefault(train_idx, []).append(qoe)

    aggregated: Dict[str, Dict[str, Dict[str, float]]] = {
        policy: {m: _agg(vals) for m, vals in metrics.items()}
        for policy, metrics in collected.items()
    }
    if multi:
        for policy, by_train in per_train_qoe.items():
            train_means = [statistics.fmean(v) for v in by_train.values()]
            aggregated[policy]["qoe"]["train_std"] = (
                statistics.stdev(train_means) if len(train_means) > 1 else 0.0
            )
    aggregated["__percell__"] = percell_qoe  # type: ignore[assignment]
    return aggregated


def _ranking_stability(percell_qoe: Dict[str, Dict[str, float]], cells: List[str]):
    """Check the by-QoE policy ordering is stable across cells (S5C).

    A *cell* is one (training checkpoint, evaluation seed) pair, so with several
    checkpoints this also catches a single diverged training run -- which an
    eval-seed-only check cannot. Returns (stable, verdict_lines). Flags: (a) the
    top policy differing across cells, (b) ``learned`` not ranking first, (c) an
    ablation beating the full ``learned`` system in any cell.
    """
    lines: List[str] = []
    stable = True

    tops = []
    for cell in cells:
        ranked = sorted(
            (p for p in percell_qoe if cell in percell_qoe[p]),
            key=lambda p: percell_qoe[p][cell],
            reverse=True,
        )
        tops.append(ranked[0] if ranked else None)
    if len(set(tops)) == 1:
        lines.append(f"  top policy stable across all cells: {tops[0]}")
    else:
        stable = False
        lines.append(f"  WARNING: top policy varies across cells: {tops}")

    if "learned" in percell_qoe:
        not_top = [c for c, t in zip(cells, tops) if t != "learned"]
        if not_top:
            stable = False
            lines.append(f"  WARNING: 'learned' not top for cells {not_top}")
        else:
            lines.append("  'learned' ranks first in every cell")
        for abl in ("app_only", "path_only_gcc"):
            if abl not in percell_qoe:
                continue
            beaten = [
                c for c in cells
                if c in percell_qoe[abl]
                and percell_qoe[abl][c] > percell_qoe["learned"].get(c, -math.inf)
            ]
            if beaten:
                stable = False
                lines.append(
                    f"  WARNING: ablation '{abl}' beats 'learned' for cells {beaten}"
                )
    return stable, lines


def _policy_order(agg: Dict) -> List[str]:
    """Policies present (excluding the private percell entry), by mean QoE desc."""
    policies = [p for p in agg if p != "__percell__"]
    return sorted(policies, key=lambda p: agg[p]["qoe"]["mean"], reverse=True)


def _has_train_std(agg: Dict) -> bool:
    """True when this arm had several training checkpoints (see ``_run_set``)."""
    return any("train_std" in agg[p]["qoe"] for p in agg if p != "__percell__")


def _print_table(label: str, agg: Dict, order: List[str]) -> None:
    show_tsd = _has_train_std(agg)
    width = 83 if show_tsd else 74
    print(f"\n{'=' * width}\nCROSS-SEED SUMMARY [{label}]\n{'=' * width}")
    print(
        f"{'policy':<16}{'QoE':>9}{'+/-95%':>9}"
        + (f"{'trainSD':>9}" if show_tsd else "")
        + f"{'VMAF':>8}{'lat(ms)':>9}{'loss':>8}{'miss%':>8}{'kbps':>9}"
    )
    print("-" * width)
    for p in order:
        a = agg[p]
        tsd = f"{a['qoe'].get('train_std', 0.0):>9.3f}" if show_tsd else ""
        print(
            f"{p:<16}{a['qoe']['mean']:>9.3f}{a['qoe']['ci95']:>9.3f}{tsd}"
            f"{a['vmaf']['mean']:>8.1f}{a['latency_ms']['mean']:>9.1f}"
            f"{a['loss']['mean']:>8.3f}{100 * a['deadline_miss_rate']['mean']:>8.1f}"
            f"{a['bitrate_kbps']['mean']:>9.0f}"
        )
    if show_tsd:
        print(
            "\ntrainSD = std of the per-training-seed mean QoE (learner run-to-run\n"
            "spread). A trainSD comparable to the QoE gap you are claiming means\n"
            "the claim rests on which training seed you picked."
        )


def _write_csv(path: str, sets: List[Tuple[str, Dict]]) -> None:
    # qoe_train_std is appended only when some arm has several training
    # checkpoints, so single-checkpoint runs keep the historical column set.
    show_tsd = any(_has_train_std(agg) for _, agg in sets)
    header = ["set", "policy", "n_cells"] + [
        f"{m}_{stat}" for m in _METRICS for stat in ("mean", "std", "ci95")
    ]
    if show_tsd:
        header.append("qoe_train_std")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for label, agg in sets:
            for p in _policy_order(agg):
                a = agg[p]
                row = [label, p, a["qoe"]["n"]]
                for m in _METRICS:
                    row += [f"{a[m][s]:.6g}" for s in ("mean", "std", "ci95")]
                if show_tsd:
                    row.append(f"{a['qoe'].get('train_std', 0.0):.6g}")
                w.writerow(row)


def _print_compare(label_a: str, agg_a: Dict, label_b: str, agg_b: Dict) -> Dict:
    """Print the per-policy A/B delta; return the per-policy paired statistics."""
    print(f"\n{'=' * 78}\nA/B DELTA  ({label_b} - {label_a})\n{'=' * 78}")
    print(
        f"{'policy':<16}{f'QoE[{label_a}]':>14}{f'QoE[{label_b}]':>14}"
        f"{'delta':>10}{'+/-95%':>9}{'win':>7}"
    )
    print("-" * 78)
    cells_a, cells_b = agg_a.get("__percell__", {}), agg_b.get("__percell__", {})
    paired_out: Dict[str, Dict[str, float]] = {}
    any_unpaired = False
    for p in [p for p in _policy_order(agg_b) if p in agg_a]:
        a, b = agg_a[p]["qoe"], agg_b[p]["qoe"]
        paired = _paired_delta(cells_a.get(p, {}), cells_b.get(p, {}))
        if paired is not None:
            delta, ci = paired["mean"], paired["ci95"]
            win = f"{paired['n_positive']}/{paired['n']}"
            paired_out[p] = paired
        else:
            # No shared cells: fall back to the difference of two independent
            # means (combined CI half-width).
            delta = b["mean"] - a["mean"]
            ci = math.sqrt(a["ci95"] ** 2 + b["ci95"] ** 2)
            win = "-"
            any_unpaired = True
        flag = "" if abs(delta) > ci else "  (n.s.)"
        print(
            f"{p:<16}{a['mean']:>14.3f}{b['mean']:>14.3f}"
            f"{delta:>+10.3f}{ci:>9.3f}{win:>7}{flag}"
        )
    print(
        "\n(delta is PAIRED per (checkpoint, eval-seed) cell where the two arms\n"
        " share cells; 'win' counts cells where B > A. n.s. = delta within its\n"
        " 95% CI; not significant at this cell count.)"
    )
    if any_unpaired:
        print(" NOTE: some policies had no shared cells -> unpaired combined-CI used.")
    return paired_out


def _check_arm(parser, label: str, app: List[str], path: List[str]) -> None:
    """The app/path checkpoint lists of one arm must pair up 1:1 by training seed."""
    if len(app) != len(path):
        parser.error(
            f"arm {label}: got {len(app)} app checkpoint(s) but {len(path)} path "
            "checkpoint(s) -- pass one of each per training seed, in the same order"
        )


# Everything that defines the *problem* rather than the *learner*. Two arms may
# differ freely outside this set (that is what --config-b is for); inside it they
# must agree, or the two arms are not comparable. `sac` and the run bookkeeping
# (`seed`, `episodes`, `out_dir`) are excluded by construction -- they are the
# learner side. `path_arch` is excluded too: it changes the policy network, not
# the environment, and W5 compares exactly that.
_ENV_FIELDS = (
    "paths", "video", "transport", "dynamics", "intent", "weights",
    "fps", "episode_seconds", "app_period_s", "warmup_s", "deadline_ms",
    "cap_mbps", "use_learned_vmaf", "learned_vmaf_model",
)
# ...with one carve-out inside `intent`. `obs_norm` selects which constant the
# *observation* divides sRTT by (`realtime_env._refresh_obs_norms`); it never
# touches the reward, the deadline or the dynamics, so like `path_arch` it is a
# learner-side choice and two arms may differ in it. The `obs_norm: fixed` arm
# (RESULTS.md §10.3) exists precisely to be A/B'd against the `profile` one, and
# each side must be evaluated under the normalizer it was trained with.
_ENV_FIELD_EXEMPT = {"intent": ("obs_norm",)}


def _env_repr(cfg, field: str) -> str:
    """``repr`` of one env field with its learner-side sub-fields blanked out."""
    value = getattr(cfg, field)
    exempt = _ENV_FIELD_EXEMPT.get(field)
    if not exempt:
        return repr(value)
    import copy

    value = copy.copy(value)
    for name in exempt:
        setattr(value, name, "<exempt>")
    return repr(value)


def _check_same_env(parser, cfg_a, cfg_b, name_a: str, name_b: str) -> None:
    """Refuse to compare two arms that were graded on different environments."""
    diffs = [
        f"  {f}:\n    {name_a}: {getattr(cfg_a, f)!r}\n    {name_b}: {getattr(cfg_b, f)!r}"
        for f in _ENV_FIELDS
        if _env_repr(cfg_a, f) != _env_repr(cfg_b, f)
    ]
    if diffs:
        parser.error(
            f"--config-b changes the environment, not just the learner, so the two arms "
            f"would not be measured on the same problem:\n" + "\n".join(diffs)
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/dynamic.yaml", help="YAML config path")
    p.add_argument("--config-b", default=None,
                   help="YAML config for arm B (default: same as --config). Needed when the "
                        "two arms differ in LEARNER architecture -- e.g. dynamic.yaml "
                        "(critic_layernorm: true) vs dynamic_plain.yaml (false) -- since a "
                        "checkpoint only loads into the network shape it was trained with. "
                        "The environment half of the two configs must match exactly, or the "
                        "arms would not be measured on the same problem and the paired delta "
                        "would be meaningless; that is enforced below.")
    p.add_argument("--profile", default=None,
                   help="role profile (interactive|presenter|passive); overrides config")
    p.add_argument("--backend", choices=["mock", "ns3"], default="mock")
    p.add_argument("--app", required=True, nargs="+",
                   help="App checkpoint(s), one per training seed (arm A)")
    p.add_argument("--path", required=True, nargs="+",
                   help="Path checkpoint(s), one per training seed (arm A)")
    p.add_argument("--app-b", default=None, nargs="+",
                   help="App checkpoint(s) for arm B (enables compare)")
    p.add_argument("--path-b", default=None, nargs="+",
                   help="Path checkpoint(s) for arm B")
    p.add_argument("--label-a", default="A", help="name for arm A")
    p.add_argument("--label-b", default="B", help="name for arm B")
    p.add_argument("--seeds", type=int, nargs="+", default=[1000, 2000, 3000],
                   help="EVALUATION seeds (env noise), not training seeds")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--out", default=None, help="output dir (default runs/ab-<ts>)")
    p.add_argument("--learned-vmaf", action="store_true",
                   help="score QoE with the learned QoS->VMAF surrogate")
    args = p.parse_args()

    if (args.app_b is None) != (args.path_b is None):
        p.error("--app-b and --path-b must be given together (compare mode)")
    _check_arm(p, "A", args.app, args.path)
    if args.app_b is not None:
        _check_arm(p, "B", args.app_b, args.path_b)

    cfg = load_config(args.config, profile=args.profile)
    cfg_b = cfg
    if args.config_b is not None and args.config_b != args.config:
        if args.app_b is None:
            p.error("--config-b is only meaningful in compare mode (--app-b/--path-b)")
        cfg_b = load_config(args.config_b, profile=args.profile)
        _check_same_env(p, cfg, cfg_b, args.config, args.config_b)
    out_dir = args.out or os.path.join("runs", "ab-" + time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    ulv = args.learned_vmaf or None

    sets: List[Tuple[str, Dict]] = []
    agg_a = _run_set(
        cfg, label=args.label_a, app_ckpts=args.app, path_ckpts=args.path,
        seeds=args.seeds, episodes=args.episodes, backend=args.backend,
        out_dir=out_dir, use_learned_vmaf=ulv,
        config_path=args.config, profile=args.profile,
    )
    sets.append((args.label_a, agg_a))
    if args.app_b is not None:
        agg_b = _run_set(
            cfg_b, label=args.label_b, app_ckpts=args.app_b, path_ckpts=args.path_b,
            seeds=args.seeds, episodes=args.episodes, backend=args.backend,
            out_dir=out_dir, use_learned_vmaf=ulv,
            config_path=args.config_b or args.config, profile=args.profile,
        )
        sets.append((args.label_b, agg_b))

    # Per-arm tables + ranking-stability verdicts, over the (ckpt, seed) cells.
    verdicts: Dict[str, Dict] = {}
    for label, agg in sets:
        _print_table(label, agg, _policy_order(agg))
        cells = sorted({c for per in agg["__percell__"].values() for c in per})
        stable, lines = _ranking_stability(agg["__percell__"], cells)
        print(f"\nRanking stability [{label}]: {'STABLE' if stable else 'UNSTABLE'}")
        for ln in lines:
            print(ln)
        verdicts[label] = {"stable": stable, "notes": lines}

    paired: Dict[str, Dict[str, float]] = {}
    if len(sets) == 2:
        paired = _print_compare(sets[0][0], sets[0][1], sets[1][0], sets[1][1])

    # Persist aggregated JSON + CSV. Strip the private percell entry from JSON.
    json_sets = {
        label: {p: a for p, a in agg.items() if p != "__percell__"}
        for label, agg in sets
    }
    summary_out = {
        "meta": {
            "config": args.config,
            # The evaluation objective. Load-bearing for the role-transfer matrix
            # and for any conditioned-policy grading, where the same checkpoints
            # are graded under several different intents.
            "profile": args.profile,
            "intent_conditioning": cfg.intent.conditioning,
            "deadline_ms": cfg.deadline_ms,
            "reward_weights": cfg.weights.to_dict(),
            "backend": args.backend,
            "seeds": args.seeds,
            "train_checkpoints": {
                args.label_a: len(args.app),
                **({args.label_b: len(args.app_b)} if args.app_b else {}),
            },
            "episodes": args.episodes,
            "learned_vmaf": bool(args.learned_vmaf),
            "compare": len(sets) == 2,
        },
        "sets": json_sets,
        "ranking_stability": verdicts,
    }
    if paired:
        summary_out["paired_delta"] = paired
    json_path = os.path.join(out_dir, "ab_summary.json")
    csv_path = os.path.join(out_dir, "ab_summary.csv")
    with open(json_path, "w") as fh:
        json.dump(summary_out, fh, indent=2)
    _write_csv(csv_path, sets)
    print(f"\nwrote {json_path}\nwrote {csv_path}")
    print(f"per-cell evaluation_results.json (with qoe_components) under {out_dir}/<arm>/seed-*/")


if __name__ == "__main__":
    main()
