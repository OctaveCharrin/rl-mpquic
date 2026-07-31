"""
Evaluate a trained dual-agent policy against split/bitrate baselines.

Runs each policy for several episodes on the chosen backend and records, per
method:

* aggregate QoE / VMAF / latency / jitter / loss / bitrate / throughput stats,
* the **decision (inference) time** of each agent call — App-bitrate and
  Path-split — so the learned controller's compute cost can be compared to
  the cheap heuristics,
* raw per-frame distributions (for box/CDF plots), and
* one representative per-frame time-series trace (for time-series/split plots).

Everything is dumped to ``<out_dir>/evaluation_results.json``, which
``evaluation/generate_figures.py`` turns into figures. The data plane is
backend-agnostic (mock or NS-3); the learned policy is only included when both
checkpoints are supplied, otherwise the report is baselines-only.

Baselines:

* ``even``        — split every frame equally across paths.
* ``single``      — send the whole frame on the highest-throughput path.
* ``proportional``— split in proportion to recent per-path throughput.
* ``minrtt``      — the MPTCP/MPQUIC default: fill paths in ascending smoothed
  RTT, each up to its congestion window.
* ``random``      — a fresh uniform-over-simplex split every frame (seeded).
* ``learned``     — the trained App + Path agents, acting deterministically.

Baselines use a reactive bitrate heuristic (90% of recent aggregate goodput) so
the comparison reflects scheduling quality, not a frozen bitrate.
"""

from __future__ import annotations

import json
import os
import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from ..ns3env.dataplane import FrameObs
from ..ns3env.intent import IntentSpec
from ..ns3env.realtime_env import HierarchicalRealtimeEnv
from ..rl.app_agent import AppAgent
from ..rl.path_agent import PathAgent
from .config import ExperimentConfig

BitrateFn = Callable[[FrameObs], float]
SplitFn = Callable[[FrameObs, float], np.ndarray]

# Per-frame trace fields collected for the representative episode.
_TRACE_SCALARS = ("t", "latency_ms", "loss", "jitter_ms", "bitrate_kbps", "throughput_mbps")
# Distribution fields aggregated across all episodes (for box/CDF plots).
_DIST_FIELDS = (
    "qoe", "vmaf", "latency_ms", "jitter_ms", "loss", "bitrate_kbps",
    "throughput_mbps", "app_decision_ms", "path_decision_ms",
    "active_paths", "split_entropy",
)


def _heuristic_bitrate(cfg: ExperimentConfig) -> BitrateFn:
    def fn(obs: FrameObs) -> float:
        target = 0.9 * obs.throughput_mbps * 1000.0  # 90% of recent goodput (kbps)
        return cfg.video.clamp_bitrate(max(cfg.video.min_bitrate_kbps, target))

    return fn


# GCC / WebRTC constants (canonical libwebrtc values, applied per decision tick
# since the App cadence ~ app_period_s ~ 1 s matches GCC's update period).
_GCC_INCREASE = 1.08        # multiplicative increase when the link looks clear
_GCC_LOSS_HI = 0.10         # loss above this -> loss-based decrease
_GCC_LOSS_LO = 0.02         # loss below this -> allowed to increase
_GCC_DELAY_BACKOFF = 0.85   # decrease target = 0.85 x received rate (delay overuse)
_GCC_QUEUE_THRESH_MS = 50.0  # queuing delay (RTT over min-RTT) flagged as overuse


class _GccBitrate:
    """WebRTC-style Google Congestion Control bandwidth estimator.

    A **stateful** AIMD controller — the realistic counterpart to the stateless
    goodput/capacity heuristics. It carries its own estimate ``est`` and ramps
    it up multiplicatively while the link looks clear, backing off only on
    congestion signals, so (unlike the goodput heuristic) it *probes* for
    capacity and never spirals to the floor when the current split under-uses
    the network. Each tick (one App decision) combines the two classic GCC
    controllers, taking the more conservative move:

    * **loss-based** — ``loss > 10%`` -> ``est *= (1 - 0.5*loss)``;
      ``loss < 2%`` -> eligible to increase.
    * **delay-based** — queuing delay (current RTT over the tracked min-RTT)
      above a threshold is treated as overuse -> back off to
      ``0.85 x received_rate`` (received rate is only read on this back-off
      branch, exactly as in WebRTC, so it cannot drive the estimate down when
      the app is merely under-sending).

    Otherwise the estimate increases by 8%. The received rate uses aggregate
    goodput (``throughput_mbps``); the delay signal uses aggregate RTT. Holds
    state across frames; :meth:`reset` re-arms it per episode.
    """

    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self._est = float(self.cfg.video.init_bitrate_kbps)
        self._min_rtt_ms = float("inf")

    def __call__(self, obs: FrameObs) -> float:
        rtt = float(obs.rtt_ms)
        if rtt > 0.0:
            self._min_rtt_ms = min(self._min_rtt_ms, rtt)
        loss = float(obs.loss)
        recv_kbps = float(obs.throughput_mbps) * 1000.0
        queue_ms = rtt - self._min_rtt_ms if np.isfinite(self._min_rtt_ms) else 0.0
        overuse = queue_ms > _GCC_QUEUE_THRESH_MS

        if loss > _GCC_LOSS_HI:                      # loss-based decrease
            self._est *= (1.0 - 0.5 * loss)
        elif overuse and recv_kbps > 0.0:            # delay-based decrease
            self._est = min(self._est, _GCC_DELAY_BACKOFF * recv_kbps)
        elif loss < _GCC_LOSS_LO and not overuse:    # increase (probe up)
            self._est *= _GCC_INCREASE
        # else: hold.

        self._est = self.cfg.video.clamp_bitrate(self._est)
        return self._est


def _active_mask(obs: FrameObs) -> np.ndarray:
    """Boolean-as-float live-path mask; all-ones when the backend reports none."""
    pa = obs.path_active
    if not pa:
        return np.ones(obs.num_paths, dtype=np.float64)
    m = (np.asarray(pa, dtype=np.float64) >= 0.5).astype(np.float64)
    return m if m.any() else np.ones(obs.num_paths, dtype=np.float64)


def _even_split(obs: FrameObs, target: float) -> np.ndarray:
    # Even split over the *active* paths (a dead path gets zero).
    m = _active_mask(obs)
    return (m / m.sum()).astype(np.float32)


def _single_best(obs: FrameObs, target: float) -> np.ndarray:
    n = obs.num_paths
    m = _active_mask(obs)
    thr = np.asarray(obs.path_throughput_mbps, dtype=np.float64) * m  # mask dead paths
    split = np.zeros(n, dtype=np.float32)
    split[int(np.argmax(thr))] = 1.0
    return split


def _proportional(obs: FrameObs, target: float) -> np.ndarray:
    m = _active_mask(obs)
    thr = np.clip(np.asarray(obs.path_throughput_mbps, dtype=np.float64), 0.0, None) * m
    if thr.sum() <= 0.0:
        return (m / m.sum()).astype(np.float32)
    return (thr / thr.sum()).astype(np.float32)


def _min_rtt(cfg) -> SplitFn:
    """minRTT: the default scheduler in Multipath TCP and Multipath QUIC.

    The reference rule is packet-level -- send the next packet on the lowest-sRTT
    path that has congestion-window space, and move to the next-lowest once that
    path's window is exhausted. Translated to a per-frame *split*, that is a
    greedy fill in ascending sRTT, each path taking up to its own available
    window until the frame's bytes are placed. This is the honest translation:
    collapsing it to "all bytes on the lowest-sRTT path" would make it a
    relabelled ``single`` and would understate it, because real minRTT does
    spread once the window binds.

    ``cwnd`` is a bandwidth-delay-product proxy in **bytes** on both backends
    (``dataplane.py`` for the mock, ``realtime_mpquic.cc`` for NS-3), so the rule
    reads the same quantity on either body.

    Degenerate cases follow the reference implementations: a frame larger than the
    total available window has its residue spread in proportion to the windows
    rather than dropped, because a real sender queues it.
    """
    fps = float(cfg.video.fps)

    def fn(obs: FrameObs, target: float) -> np.ndarray:
        n = obs.num_paths
        m = _active_mask(obs)
        srtt = np.asarray(obs.srtt_ms, dtype=np.float64)
        cwnd = np.clip(np.asarray(obs.cwnd, dtype=np.float64), 0.0, None) * m
        # Frame payload in bytes: kbit/s -> bytes per frame.
        frame_bytes = max(float(target), 0.0) * 1000.0 / 8.0 / max(fps, 1e-9)

        live = np.where(m >= 0.5)[0]
        if live.size == 0:
            return (np.ones(n, dtype=np.float64) / n).astype(np.float32)

        def _even_over_live() -> np.ndarray:
            out = np.zeros(n, dtype=np.float64)
            out[live] = 1.0 / live.size
            return out.astype(np.float32)

        if cwnd[live].sum() <= 0.0 or frame_bytes <= 0.0:
            return _even_over_live()

        # Greedy fill in ascending sRTT, each path up to its own window.
        order = live[np.argsort(srtt[live], kind="stable")]
        alloc = np.zeros(n, dtype=np.float64)
        remaining = frame_bytes
        for i in order:
            if remaining <= 0.0:
                break
            take = min(cwnd[i], remaining)
            alloc[i] = take
            remaining -= take

        if remaining > 0.0:  # frame exceeds the total window: queue, do not drop
            alloc[live] += remaining * cwnd[live] / cwnd[live].sum()

        total = alloc.sum()
        return (alloc / total).astype(np.float32) if total > 0.0 else _even_over_live()

    return fn


def _timed(fn, *args):
    """Call ``fn(*args)`` and return ``(result, elapsed_ms)`` (wall-clock)."""
    t0 = time.perf_counter()
    out = fn(*args)
    return out, (time.perf_counter() - t0) * 1000.0


def _random_split(seed: int) -> SplitFn:
    """A non-reactive baseline: draw a fresh split uniformly over the simplex
    each frame. Seeded so the evaluation stays reproducible."""
    rng = np.random.default_rng(seed)

    def fn(obs: FrameObs, target: float) -> np.ndarray:
        m = _active_mask(obs)
        idx = np.where(m >= 0.5)[0]
        out = np.zeros(obs.num_paths, dtype=np.float32)
        out[idx] = rng.dirichlet(np.ones(len(idx))).astype(np.float32)
        return out

    return fn


def _rollout(
    env: HierarchicalRealtimeEnv,
    bitrate_fn: BitrateFn,
    split_fn: SplitFn,
    *,
    seed: int,
    deadline_ms: float,
) -> Dict[str, object]:
    """One episode; returns aggregate metrics + per-frame trace + timings.

    Decision time is measured around the policy callables only (the App-bitrate
    and Path-split calls), so for the learned policy it captures the
    observation-build + network forward pass, and for the baselines the cheap
    heuristic compute — i.e. the real cost each method pays to make a decision.
    """
    obs = env.reset(seed=seed)
    # Stateful bitrate controllers (e.g. GCC) carry an estimate across frames;
    # re-arm per episode so state does not leak between rollouts. Stateless
    # heuristics have no reset() and are unaffected.
    if hasattr(bitrate_fn, "reset"):
        bitrate_fn.reset()
    target = obs.current_bitrate_kbps
    # Episode-relative time origin. The NS-3 sim clock is monotonic across
    # episodes/methods (it does not reset on ACT_RESET), so record time relative
    # to this episode's start to keep traces aligned at t=0 (no-op for the mock).
    t0 = float(obs.clock_s)

    # Per-frame trace (ordered).
    t_axis, lat, los, jit, br, thr = [], [], [], [], [], []
    split_tr: List[List[float]] = []
    pthr_tr: List[List[float]] = []
    psrtt_tr: List[List[float]] = []  # per-path sRTT (ms)
    ploss_tr: List[List[float]] = []  # per-path loss
    tdec: List[float] = []          # path decision ms (every frame)
    actpaths: List[float] = []      # number of live paths per frame
    spent: List[float] = []         # split entropy (nats) per frame
    # Per-window (App cadence). The full component tuple (vmaf/latency/jitter/loss)
    # is retained aligned with the scored QoE so offline reward calibration
    # (Phase 2.2) can correlate a linear-R-on-components against a QoE oracle.
    win_qoe, win_vmaf, app_dec = [], [], []
    win_lat, win_jit, win_loss = [], [], []

    have_window = False
    done = env.is_done()
    while not done:
        if obs.app_decision_due:
            if have_window:
                r, comps = env.pop_app_window_reward()
                win_qoe.append(r)
                win_vmaf.append(comps["vmaf"])
                win_lat.append(comps["latency_ms"])
                win_jit.append(comps["jitter_ms"])
                win_loss.append(comps["loss"])
            target, app_ms = _timed(bitrate_fn, obs)
            app_dec.append(app_ms)
            have_window = True

        split, t_ms = _timed(split_fn, obs, target)
        tdec.append(t_ms)
        next_obs, _p_r, done, info = env.step(target, split)

        # Dynamics diagnostics: how many paths are live, and how concentrated the
        # split is (entropy in nats; 0 = one path, ln(k) = even over k paths).
        actpaths.append(float(sum(obs.path_active)) if obs.path_active else float(obs.num_paths))
        sp = np.asarray(split, dtype=np.float64)
        sp = sp[sp > 0]
        spent.append(float(-(sp * np.log(sp)).sum()) if sp.size else 0.0)

        t_axis.append(float(obs.clock_s) - t0)
        lat.append(info.latency_ms)
        los.append(info.loss)
        jit.append(info.jitter_ms)
        br.append(float(target))
        thr.append(float(next_obs.throughput_mbps))
        split_tr.append([float(x) for x in np.atleast_1d(split)])
        pthr_tr.append([float(x) for x in obs.path_throughput_mbps])
        psrtt_tr.append([float(x) for x in obs.srtt_ms])
        ploss_tr.append([float(x) for x in obs.path_loss])
        obs = next_obs

    if have_window:
        r, comps = env.pop_app_window_reward()
        win_qoe.append(r)
        win_vmaf.append(comps["vmaf"])
        win_lat.append(comps["latency_ms"])
        win_jit.append(comps["jitter_ms"])
        win_loss.append(comps["loss"])

    los_arr = np.asarray(los, dtype=np.float64)
    return {
        "trace": {
            "t": t_axis,
            "latency_ms": lat,
            "loss": los,
            "jitter_ms": jit,
            "bitrate_kbps": br,
            "throughput_mbps": thr,
            "split": split_tr,
            "path_throughput_mbps": pthr_tr,
            "path_srtt_ms": psrtt_tr,
            "path_loss": ploss_tr,
            "path_decision_ms": tdec,
        },
        "dist": {
            "qoe": win_qoe,
            "vmaf": win_vmaf,
            "latency_ms": lat,
            "jitter_ms": jit,
            "loss": los,
            "bitrate_kbps": br,
            "throughput_mbps": thr,
            "app_decision_ms": app_dec,
            "path_decision_ms": tdec,
            "active_paths": actpaths,
            "split_entropy": spent,
        },
        # Per-App-window components aligned with the scored QoE (for Phase 2.2
        # reward calibration: correlate a candidate linear R against an oracle).
        "qoe_components": {
            "qoe": win_qoe,
            "vmaf": win_vmaf,
            "latency_ms": win_lat,
            "jitter_ms": win_jit,
            "loss": win_loss,
        },
        "deadline_miss_rate": float(np.mean(los_arr >= 0.999)) if los_arr.size else 0.0,
    }


def _learned_policies(env, app_path, path_ckpt, cfg):
    """Build deterministic bitrate/split fns from trained checkpoints."""
    import torch

    app = AppAgent(
        env.app_obs_dim,
        min_kbps=cfg.video.min_bitrate_kbps,
        max_kbps=cfg.video.max_bitrate_kbps,
        config=cfg.sac,
    )
    app.sac.load_state_dict(torch.load(app_path, map_location="cpu"))

    # The Path checkpoint dictates the architecture (a scoring agent tags its
    # state dict with "arch"); a legacy flat checkpoint has no such key.
    p_sd = torch.load(path_ckpt, map_location="cpu")
    arch = p_sd.get("arch", "flat") if isinstance(p_sd, dict) else "flat"
    if arch in ("scoring", "scoring_attn"):
        path_agent = PathAgent(
            env.path_obs_dim, env.num_paths, config=cfg.sac, arch=arch,
            global_dim=env.path_global_dim, path_dim=env.path_feat_dim,
        )
    else:
        path_agent = PathAgent(env.path_obs_dim, env.num_paths, config=cfg.sac)
    path_agent.sac.load_state_dict(p_sd)

    def bitrate_fn(obs: FrameObs) -> float:
        kbps, _ = app.select(env.build_app_obs(obs), deterministic=True)
        return kbps

    def split_fn(obs: FrameObs, target: float) -> np.ndarray:
        p_obs = (
            env.build_path_state(obs, target)
            if arch in ("scoring", "scoring_attn")
            else env.build_path_obs(obs, target)
        )
        split, _ = path_agent.select(p_obs, deterministic=True)
        return split

    return bitrate_fn, split_fn


def _stats(x) -> Dict[str, float]:
    a = np.asarray(x, dtype=np.float64)
    if a.size == 0:
        return {k: 0.0 for k in ("mean", "std", "p50", "p95", "min", "max")}
    return {
        "mean": float(a.mean()),
        "std": float(a.std()),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def run_evaluation(
    cfg: ExperimentConfig,
    *,
    backend: str = "mock",
    episodes: int = 5,
    seed: int = 1000,
    app_ckpt: Optional[str] = None,
    path_ckpt: Optional[str] = None,
    show_output: bool = False,
    out_dir: Optional[str] = None,
    save_json: bool = True,
    use_learned_vmaf: Optional[bool] = None,
    ablation: bool = False,
    intent: Optional[IntentSpec] = None,
    policies: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Evaluate baselines (+ learned policy if checkpoints given).

    Returns the full results dict (also written to
    ``<out_dir>/evaluation_results.json`` when ``save_json``), with keys
    ``meta`` / ``summary`` / ``distributions`` / ``qoe_components`` / ``traces``.
    ``qoe_components`` holds per-App-window ``(qoe, vmaf, latency_ms, jitter_ms,
    loss)`` arrays per policy, aligned with the scored QoE (for reward
    calibration). Prints a table.

    ``use_learned_vmaf`` (when not None) overrides ``cfg.use_learned_vmaf`` so
    QoE is scored with the learned QoS->VMAF surrogate, matching how you trained.

    ``ablation`` (requires both checkpoints) adds single-agent variants that
    disable one learned agent by swapping in its heuristic counterpart, to
    isolate each agent's contribution:

    * ``app_only``      -- Path agent disabled: learned bitrate + even split.
      Compare to ``even`` (same split, heuristic vs learned bitrate).
    * ``path_only_gcc`` -- App agent disabled: learned per-path split under a
      WebRTC-style GCC bitrate driver (:class:`_GccBitrate`, a stateful AIMD
      controller). Unlike the reactive goodput heuristic -- which self-collapses
      to the bitrate floor when a split under-utilizes the network
      (goodput -> bitrate -> goodput spiral) and so would mask the Path agent's
      scheduling skill -- GCC probes for capacity and holds a realistic load.
      Its matched proportional-split reference is the standalone ``webrtc``
      baseline (same driver + split), so the QoE gap reflects scheduling quality.

    A standalone ``webrtc`` baseline (GCC bitrate + proportional split) is always
    included, independent of ``ablation``.

    ``policies`` restricts which of the constructed policies are actually rolled
    out (order preserved). Every policy costs ``episodes`` rollouts, so a sweep
    that only needs ``learned`` plus one reference control runs ~2x faster by
    naming them. ``None`` (default) runs all of them, unchanged.

    ``intent`` overrides the evaluation objective (reward weights + deadline +,
    for a conditioned policy, the intent input) with an arbitrary point in the
    intent space. Leave it ``None`` to evaluate at the config's own operating
    point, which is what ``--profile`` selects; pass one to sweep the space
    between the named profiles (W3, zero-shot interpolation). Evaluation **never
    randomizes** the intent — one run, one objective.

    **NS-3 caveat:** the deadline reaches the C++ scenario as a process-start CLI
    argument, so an ``intent`` whose deadline differs from ``cfg.deadline_ms``
    changes only how Python *scores* the episode, not how the simulator drops
    late frames. Overriding the intent on ``--backend ns3`` is therefore rejected
    unless the deadline matches.
    """
    # Captured before the local `policies` dict shadows the parameter.
    _only = list(dict.fromkeys(policies)) if policies is not None else None
    if use_learned_vmaf is not None:
        cfg.use_learned_vmaf = bool(use_learned_vmaf)
    if (
        intent is not None
        and backend == "ns3"
        and abs(float(intent.deadline_ms) - float(cfg.deadline_ms)) > 1e-9
    ):
        raise ValueError(
            f"intent override deadline {intent.deadline_ms} ms != config "
            f"{cfg.deadline_ms} ms; the NS-3 body fixes the deadline at process "
            "start, so the override would only change the scoring, not the sim"
        )
    dp = cfg.make_dataplane(backend, seed=seed, show_output=show_output)
    env = HierarchicalRealtimeEnv(
        dp,
        video=cfg.video,
        weights=cfg.weights,
        episode_seconds=cfg.episode_seconds,
        vmaf_fn=cfg.build_vmaf_fn(),
        deadline_ms=cfg.deadline_ms,
        intent_conditioning=cfg.intent.conditioning,
        obs_norm=cfg.intent.obs_norm,
    )
    if intent is not None:
        env.set_intent(intent)
    env.reset(seed=seed)

    bitrate_heur = _heuristic_bitrate(cfg)
    policies: Dict[str, tuple] = {
        "even": (bitrate_heur, _even_split),
        "single": (bitrate_heur, _single_best),
        "proportional": (bitrate_heur, _proportional),
        # minRTT: what every deployed MPTCP/MPQUIC stack schedules with. The
        # comparison set otherwise contains only rules we wrote ourselves.
        "minrtt": (bitrate_heur, _min_rtt(cfg)),
        "random": (bitrate_heur, _random_split(seed)),
        # WebRTC-style baseline: GCC bandwidth estimate + proportional multipath
        # split (the closest standard scheduler to a real deployment). Each GCC
        # instance is stateful, so give every policy its own.
        "webrtc": (_GccBitrate(cfg), _proportional),
    }
    if app_ckpt and path_ckpt:
        learned_bitrate, learned_split = _learned_policies(
            env, app_ckpt, path_ckpt, cfg
        )
        policies["learned"] = (learned_bitrate, learned_split)
        if ablation:
            # Disable one agent at a time by substituting its heuristic.
            policies["app_only"] = (learned_bitrate, _even_split)  # Path off
            # Path-agent-only: the learned split under a WebRTC GCC bitrate
            # driver (stateful AIMD), which -- unlike the reactive goodput
            # heuristic -- does not spiral to the bitrate floor when the split
            # under-uses the network, so the split's scheduling contribution is
            # not masked. Its matched proportional-split reference is the
            # standalone ``webrtc`` baseline above (same driver + split).
            policies["path_only_gcc"] = (_GccBitrate(cfg), learned_split)

    if _only is not None:
        unknown = [n for n in _only if n not in policies]
        if unknown:
            raise ValueError(
                f"unknown policy name(s) {unknown}; available: {sorted(policies)}"
            )
        policies = {n: policies[n] for n in _only}

    summary: Dict[str, Dict] = {}
    distributions: Dict[str, Dict] = {}
    traces: Dict[str, Dict] = {}
    qoe_components: Dict[str, Dict] = {}  # per-window components for calibration
    flat: Dict[str, Dict[str, float]] = {}  # compact view for the printed table
    _COMP_FIELDS = ("qoe", "vmaf", "latency_ms", "jitter_ms", "loss")

    try:
        # Warm up each policy (stabilizes torch first-call timing).
        warm = env.reset(seed=seed)
        for bfn, sfn in policies.values():
            try:
                for _ in range(10):
                    tb = bfn(warm)
                    sfn(warm, tb)
            except Exception:  # pragma: no cover - warmup is best-effort
                pass

        for name, (bfn, sfn) in policies.items():
            rolls = [
                _rollout(env, bfn, sfn, seed=seed + e, deadline_ms=cfg.deadline_ms)
                for e in range(episodes)
            ]
            # Aggregate distributions across episodes.
            agg = {f: [] for f in _DIST_FIELDS}
            for r in rolls:
                for f in _DIST_FIELDS:
                    agg[f].extend(r["dist"][f])
            distributions[name] = {f: [float(v) for v in agg[f]] for f in _DIST_FIELDS}
            traces[name] = rolls[0]["trace"]  # representative episode

            comp_agg = {f: [] for f in _COMP_FIELDS}
            for r in rolls:
                for f in _COMP_FIELDS:
                    comp_agg[f].extend(r["qoe_components"][f])
            qoe_components[name] = {
                f: [float(v) for v in comp_agg[f]] for f in _COMP_FIELDS
            }

            summary[name] = {
                "qoe": _stats(agg["qoe"]),
                "vmaf": _stats(agg["vmaf"]),
                "latency_ms": _stats(agg["latency_ms"]),
                "jitter_ms": _stats(agg["jitter_ms"]),
                "loss": _stats(agg["loss"]),
                "bitrate_kbps": _stats(agg["bitrate_kbps"]),
                "throughput_mbps": _stats(agg["throughput_mbps"]),
                "app_decision_ms": _stats(agg["app_decision_ms"]),
                "path_decision_ms": _stats(agg["path_decision_ms"]),
                "active_paths": _stats(agg["active_paths"]),
                "split_entropy": _stats(agg["split_entropy"]),
                "deadline_miss_rate": float(
                    np.mean([r["deadline_miss_rate"] for r in rolls])
                ),
                "frames": len(agg["latency_ms"]),
                "app_decisions": len(agg["qoe"]),
                "episodes": episodes,
            }
            s = summary[name]
            flat[name] = {
                "qoe": s["qoe"]["mean"],
                "vmaf": s["vmaf"]["mean"],
                "latency_ms": s["latency_ms"]["mean"],
                "loss": s["loss"]["mean"],
                "bitrate_kbps": s["bitrate_kbps"]["mean"],
                "decision_ms": s["path_decision_ms"]["p50"],
            }
    finally:
        dp.close()

    results: Dict[str, object] = {
        "meta": {
            "backend": backend,
            "episodes": episodes,
            "seed": seed,
            "num_paths": env.num_paths,
            "fps": cfg.fps,
            "episode_seconds": cfg.episode_seconds,
            "app_period_s": cfg.app_period_s,
            # The env's, not the config's: an `intent` override retargets both.
            "deadline_ms": env.deadline_ms,
            "bitrate_kbps": [cfg.video.min_bitrate_kbps, cfg.video.max_bitrate_kbps],
            "reward_weights": env.weights.to_dict(),
            "path_arch": cfg.path_arch,
            "intent_conditioning": cfg.intent.conditioning,
            "intent": env.intent.to_dict() if cfg.intent.enabled else None,
            "dynamics_enabled": cfg.dynamics is not None,
            "paths": cfg.paths,
            "has_learned": "learned" in policies,
            "has_ablation": ablation and "learned" in policies,
        },
        "summary": summary,
        "distributions": distributions,
        "qoe_components": qoe_components,
        "traces": traces,
    }

    if save_json:
        out_dir = out_dir or os.path.join(cfg.out_dir, "eval-" + time.strftime("%Y%m%d-%H%M%S"))
        os.makedirs(out_dir, exist_ok=True)
        json_path = os.path.join(out_dir, "evaluation_results.json")
        with open(json_path, "w") as fh:
            json.dump(results, fh, indent=2)
        results["meta"]["out_dir"] = out_dir
        print(f"saved evaluation results to {json_path}")

    print(f"\n{'policy':<14}{'QoE':>8}{'VMAF':>8}{'lat(ms)':>10}{'loss':>8}{'kbps':>9}{'decide(ms)':>12}")
    print("-" * 69)
    for name, r in flat.items():
        print(
            f"{name:<14}{r['qoe']:>8.3f}{r['vmaf']:>8.1f}{r['latency_ms']:>10.1f}"
            f"{r['loss']:>8.3f}{r['bitrate_kbps']:>9.0f}{r['decision_ms']:>12.4f}"
        )
    return results
