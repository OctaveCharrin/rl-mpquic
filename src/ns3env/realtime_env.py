"""
Hierarchical real-time video environment.

Wraps a :class:`~src.ns3env.dataplane.DataPlane` and exposes the two timescales
the dual-agent controller needs:

* **Path agent (every frame):** observes per-path transport state + the
  App agent's current target bitrate; its action (a per-path split) is applied to
  the frame, and it is rewarded per frame for delivering that frame quickly and
  intact (:func:`compute_path_reward`).
* **App agent (every ``app_period_s``):** observes the aggregate app state; its
  action (a target bitrate) persists across frames, and it is rewarded over the
  *window* of frames it governed by the VMAF-based QoE
  (:func:`compute_qoe_reward`).

The env is a pure observation/reward builder + window accumulator; the training
loop (:mod:`src.train.hierarchical_train`) owns the agents and orchestrates the
two cadences. Observations are fixed-length numpy vectors (the path count is
fixed per run), normalized to roughly ``[0, 1]`` so the SAC networks see
well-scaled inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .dataplane import DataPlane, FrameObs, FrameResult, MockRealtimeDataPlane
from .intent import INTENT_DIM, IntentSpec, intent_features, resolve_conditioning
from .qoe import (
    QoEWeights,
    VmafFn,
    compute_qoe_reward,
    compute_path_reward,
    qoe_components,
)
from .video_source import VideoSourceConfig

# Per-path feature count in the (flat) path-agent observation.
_PATH_FEATURES = 5
# Global feature count prepended to the path-agent observation.
_TRANSPORT_GLOBAL = 4
# Per-path feature count in the *structured* (scoring) path state: the five
# flat per-path features plus the liveness flag.
_PATH_FEATURES_SCORING = _PATH_FEATURES + 1
# App observation feature count. The policy is horizon-agnostic: it sees only
# sender-observable state, never how far through the episode it is (a real call
# has unknown duration), and the fixed episode length is handled as a value
# bootstrap (truncation), not a terminal, in the training loop.
_APP_FEATURES = 5

# Normalization references (bytes) for cwnd / send-buffer occupancy.
_CWND_NORM = 200_000.0
_BUFFER_NORM = 200_000.0

# Standards-anchored *observation* scales used when `obs_norm="fixed"` decouples
# observation scaling from the reward's per-profile normalizers: G.114's 200 ms
# interactive delay budget and Y.1541's 50 ms IPDV. These are the `interactive`
# profile's values, i.e. the strictest and the only ones with a standards anchor.
_FIXED_LATENCY_OBS_NORM_MS = 200.0
_FIXED_JITTER_OBS_NORM_MS = 50.0


@dataclass
class StepInfo:
    """Per-frame diagnostics for logging."""

    latency_ms: float
    jitter_ms: float
    loss: float
    bytes_delivered: int
    path_reward: float


@dataclass
class PathState:
    """Structured (set-shaped) per-path observation for the scoring path agent.

    Unlike the flat ``build_path_obs`` vector, this keeps the per-path rows
    *separate* so a permutation-equivariant policy can score a variable / changing
    set of paths. ``glob`` is the same aggregate context the flat observation
    prepends; ``paths`` is one row per candidate path; ``mask`` is the liveness
    flag (1.0 = usable). Inactive rows are still present (fixed ``num_paths``
    width) but masked out by the model.
    """

    glob: np.ndarray   # (G,)
    paths: np.ndarray  # (N, F)
    mask: np.ndarray   # (N,)  1.0 active / 0.0 churned-out


class HierarchicalRealtimeEnv:
    """Observation/reward layer over a data-plane backend."""

    def __init__(
        self,
        dataplane: DataPlane,
        *,
        video: Optional[VideoSourceConfig] = None,
        weights: Optional[QoEWeights] = None,
        episode_seconds: float = 30.0,
        vmaf_fn: Optional[VmafFn] = None,
        deadline_ms: float = 180.0,
        intent_conditioning: str = "none",
        obs_norm: str = "profile",
    ):
        self.dp = dataplane
        self.video = video or VideoSourceConfig()
        self.weights = weights or QoEWeights()
        # Optional learned VMAF scorer; None => default bitrate-only log curve.
        self.vmaf_fn = vmaf_fn

        # -- intent conditioning (W1) --------------------------------------- #
        # "none" keeps every observation dimension and value exactly as it was
        # before W1, so pre-W1 checkpoints still load and D2b's specialists stay a
        # valid baseline. `deadline_ms` is tracked here (not just on the config)
        # because it is part of the intent and therefore varies per episode when
        # intent randomization is on.
        self.intent_conditioning = resolve_conditioning(intent_conditioning)
        self.deadline_ms = float(deadline_ms)
        # Width added to the *global* slots (app obs + path `glob`), and to each
        # per-path row. Per §3.2 of docs/THESIS_BRIEF.md, injecting only into the
        # global slot leaves the path agent's softmax split provably unchanged.
        self._intent_dim = INTENT_DIM if self.intent_conditioning != "none" else 0
        self._path_intent_dim = INTENT_DIM if self.intent_conditioning == "perpath" else 0
        self._intent_feat = intent_features(self.weights, self.deadline_ms)

        # -- observation scaling: `profile` (Variant A) or `fixed` (Variant B) -- #
        # `profile` (default, legacy) divides latency/jitter by the *reward's*
        # per-profile normalizers. That is Variant A, and it keeps every existing
        # feature's training distribution identical — which is what keeps the
        # matched-budget specialists a valid baseline.
        #
        # It also means the intent LEAKS into the per-path rows: `paths[:, 1]` is
        # sRTT / latency_norm_ms, so switching interactive -> passive rescales that
        # column by 4x even under `intent_conditioning="global"`. The T1 premise
        # ("nothing else routes the intent into the per-path rows") is therefore
        # *violated* under Variant A — the same feature-leak caveat Chapter 4
        # carries, reappearing here. `fixed` splits the two concerns: the reward
        # keeps its per-intent normalizers, the observation scale becomes global,
        # and global-only conditioning then cancels exactly, end to end.
        if obs_norm not in ("profile", "fixed"):
            raise ValueError(f"unknown obs_norm {obs_norm!r} (use 'profile' or 'fixed')")
        self.obs_norm = obs_norm
        self._refresh_obs_norms()
        # Retained for config compatibility/logging only; no longer fed to the
        # policy (the App observation is horizon-agnostic). The episode horizon is
        # enforced by the data plane and handled as a truncation in training.
        self.episode_seconds = float(episode_seconds)

        self._obs: Optional[FrameObs] = None
        # App-reward window accumulators (frames the current bitrate governed).
        self._win_latency: List[float] = []
        self._win_jitter: List[float] = []
        self._win_loss: List[float] = []
        self._win_bitrate: float = self.video.init_bitrate_kbps

    # -- dimensions --------------------------------------------------------- #

    @property
    def num_paths(self) -> int:
        return self.dp.num_paths

    @property
    def app_obs_dim(self) -> int:
        return _APP_FEATURES + self._intent_dim

    @property
    def path_obs_dim(self) -> int:
        return (_TRANSPORT_GLOBAL + self._intent_dim) + (
            _PATH_FEATURES + self._path_intent_dim
        ) * self.num_paths

    @property
    def path_global_dim(self) -> int:
        """Global-context width for the scoring (structured) path state."""
        return _TRANSPORT_GLOBAL + self._intent_dim

    @property
    def path_feat_dim(self) -> int:
        """Per-path feature width for the scoring (structured) path state."""
        return _PATH_FEATURES_SCORING + self._path_intent_dim

    @property
    def path_act_dim(self) -> int:
        return self.num_paths

    # -- intent ------------------------------------------------------------- #

    @property
    def intent(self) -> IntentSpec:
        """The objective currently being served (weights + deadline)."""
        return IntentSpec(
            weights=self.weights, deadline_ms=self.deadline_ms, name="current"
        )

    @property
    def intent_features(self) -> np.ndarray:
        """The intent feature vector as the policy sees it (always computed)."""
        return self._intent_feat

    def set_intent(self, spec: IntentSpec) -> None:
        """Retarget the env at a new intent: reward weights, deadline, features.

        This is the whole point of conditioning — an intent change is an input
        flip, not a policy swap. Called per episode by the training loop under
        ``intent.randomize``, and once up front by evaluation.

        The deadline decides which frames count as delivered, so it is pushed
        into the data plane too — but **only for the mock**. The NS-3 body takes
        ``deadlineMs`` as a process-start CLI argument, so mutating its config
        after launch would silently desynchronize Python's notion of the intent
        from the C++ scenario actually running. Intent randomization is therefore
        mock-only (the training loop enforces it), exactly like
        ``dynamics.randomize``.
        """
        self.weights = spec.weights
        self.deadline_ms = float(spec.deadline_ms)
        self._intent_feat = spec.features()
        self._refresh_obs_norms()
        if isinstance(self.dp, MockRealtimeDataPlane):
            self.dp.config.deadline_ms = self.deadline_ms

    def _refresh_obs_norms(self) -> None:
        """Re-derive the observation latency/jitter scales for the current intent."""
        if self.obs_norm == "fixed":
            self._obs_lat_norm = _FIXED_LATENCY_OBS_NORM_MS
            self._obs_jit_norm = _FIXED_JITTER_OBS_NORM_MS
        else:
            self._obs_lat_norm = self.weights.latency_norm_ms
            self._obs_jit_norm = self.weights.jitter_norm_ms

    # -- lifecycle ---------------------------------------------------------- #

    def reset(self, *, seed: Optional[int] = None) -> FrameObs:
        self._obs = self.dp.reset(seed=seed)
        self._win_latency.clear()
        self._win_jitter.clear()
        self._win_loss.clear()
        self._win_bitrate = self._obs.current_bitrate_kbps
        return self._obs

    @property
    def obs(self) -> FrameObs:
        if self._obs is None:
            raise RuntimeError("call reset() before using the env")
        return self._obs

    def is_done(self) -> bool:
        return self.dp.is_done()

    # -- observation builders ---------------------------------------------- #

    def build_app_obs(self, obs: Optional[FrameObs] = None) -> np.ndarray:
        o = obs or self.obs
        # No episode-progress feature on purpose: the policy must be deployable on
        # a call of unknown/unbounded duration, so it sees only sender-observable
        # state (bitrate it chose + measured RTT/jitter/loss/throughput).
        feats = np.array(
            [
                self._bitrate_norm(o.current_bitrate_kbps),
                _clip(o.rtt_ms / self._obs_lat_norm),
                _clip(o.jitter_ms / self._obs_jit_norm),
                _clip(o.loss),
                _clip(o.throughput_mbps / self.dp.cap_mbps),
            ],
            dtype=np.float32,
        )
        # The App action is a scalar bitrate, not a comparison between
        # alternatives, so the global slot is the right (and only) place for the
        # intent here — no cancellation issue. Appended under both "global" and
        # "perpath"; the two modes differ only in the *path* agent.
        return self._with_intent(feats)

    def build_path_obs(
        self, obs: Optional[FrameObs] = None, target_bitrate_kbps: Optional[float] = None
    ) -> np.ndarray:
        o = obs or self.obs
        br = o.current_bitrate_kbps if target_bitrate_kbps is None else target_bitrate_kbps
        feats: List[float] = [
            self._bitrate_norm(br),  # App agent's target -> hierarchy coupling
            _clip(o.rtt_ms / self._obs_lat_norm),
            _clip(o.loss),
            _clip(o.throughput_mbps / self.dp.cap_mbps),
        ]
        if self._intent_dim:
            feats.extend(float(x) for x in self._intent_feat)
        n = self.num_paths
        for i in range(n):
            feats.extend(
                [
                    _clip(_at(o.cwnd, i) / _CWND_NORM),
                    _clip(_at(o.srtt_ms, i) / self._obs_lat_norm),
                    _clip(_at(o.buffer_occ, i) / _BUFFER_NORM),
                    _clip(_at(o.path_throughput_mbps, i) / self.dp.cap_mbps),
                    _clip(_at(o.path_loss, i)),
                ]
            )
            if self._path_intent_dim:
                feats.extend(float(x) for x in self._intent_feat)
        return np.array(feats, dtype=np.float32)

    def build_path_state(
        self, obs: Optional[FrameObs] = None, target_bitrate_kbps: Optional[float] = None
    ) -> PathState:
        """Structured per-path observation for the scoring (dynamic-input) agent.

        Same normalized features as :meth:`build_path_obs`, but kept as a
        ``(glob, paths, mask)`` triple so a permutation-equivariant policy can
        handle a variable / changing path set. The per-path row carries the five
        flat features plus the liveness flag; ``mask`` mirrors that flag (1.0 when
        the path is usable). When the backend reports no ``path_active`` (static
        network), every path is treated as live.

        **Intent conditioning (W1).** Under ``"global"`` the intent is appended to
        ``glob`` only, which the shared per-path encoder broadcasts identically to
        every path — so it shifts every logit by the same constant and the masked
        softmax is invariant to it (the W2 control arm; see
        ``tests/test_intent_conditioning.py``). Under ``"perpath"`` it is *also*
        concatenated onto every path row, so the nonlinear scorer can let the
        intent interact with each path's own features. The intent is broadcast,
        never learned per path, so the parameter count stays independent of the
        path count.
        """
        o = obs or self.obs
        br = o.current_bitrate_kbps if target_bitrate_kbps is None else target_bitrate_kbps
        glob = self._with_intent(
            np.array(
                [
                    self._bitrate_norm(br),
                    _clip(o.rtt_ms / self._obs_lat_norm),
                    _clip(o.loss),
                    _clip(o.throughput_mbps / self.dp.cap_mbps),
                ],
                dtype=np.float32,
            )
        )
        n = self.num_paths
        paths = np.zeros((n, self.path_feat_dim), dtype=np.float32)
        mask = np.ones(n, dtype=np.float32)
        for i in range(n):
            active = _at(o.path_active, i) if o.path_active else 1.0
            mask[i] = 1.0 if active >= 0.5 else 0.0
            row = [
                _clip(_at(o.cwnd, i) / _CWND_NORM),
                _clip(_at(o.srtt_ms, i) / self._obs_lat_norm),
                _clip(_at(o.buffer_occ, i) / _BUFFER_NORM),
                _clip(_at(o.path_throughput_mbps, i) / self.dp.cap_mbps),
                _clip(_at(o.path_loss, i)),
                mask[i],
            ]
            if self._path_intent_dim:
                row.extend(float(x) for x in self._intent_feat)
            paths[i] = row
        return PathState(glob=glob, paths=paths, mask=mask)

    # -- stepping ----------------------------------------------------------- #

    def step(
        self, target_bitrate_kbps: float, split_ratio: Sequence[float]
    ) -> Tuple[FrameObs, float, bool, StepInfo]:
        """Apply one frame; return (next_obs, path_reward, done, info)."""
        result: FrameResult = self.dp.step_frame(target_bitrate_kbps, split_ratio)
        p_reward = compute_path_reward(
            latency_ms=result.latency_ms,
            jitter_ms=result.jitter_ms,
            loss=result.loss,
            weights=self.weights,
        )
        # Accumulate into the App-reward window.
        self._win_latency.append(result.latency_ms)
        self._win_jitter.append(result.jitter_ms)
        self._win_loss.append(result.loss)
        self._win_bitrate = target_bitrate_kbps

        self._obs = self.dp.current_obs()
        info = StepInfo(
            latency_ms=result.latency_ms,
            jitter_ms=result.jitter_ms,
            loss=result.loss,
            bytes_delivered=result.bytes_delivered,
            path_reward=p_reward,
        )
        return self._obs, p_reward, self.dp.is_done(), info

    # -- App-reward window -------------------------------------------------- #

    def pop_app_window_reward(self) -> Tuple[float, Dict[str, float]]:
        """QoE over the accumulated window; clears the window.

        Aggregates the frames the just-ended bitrate governed (mean latency,
        jitter and loss) and scores them with the VMAF-based QoE. Returns the
        reward and its unweighted components for logging.
        """
        if not self._win_latency:
            comps = qoe_components(
                bitrate_kbps=self._win_bitrate,
                latency_ms=0.0,
                jitter_ms=0.0,
                loss=0.0,
                vmaf_fn=self.vmaf_fn,
            )
            return 0.0, comps
        lat = float(np.mean(self._win_latency))
        jit = float(np.mean(self._win_jitter))
        los = float(np.mean(self._win_loss))
        reward = compute_qoe_reward(
            bitrate_kbps=self._win_bitrate,
            latency_ms=lat,
            jitter_ms=jit,
            loss=los,
            weights=self.weights,
            vmaf_fn=self.vmaf_fn,
        )
        comps = qoe_components(
            bitrate_kbps=self._win_bitrate,
            latency_ms=lat,
            jitter_ms=jit,
            loss=los,
            vmaf_fn=self.vmaf_fn,
        )
        self._win_latency.clear()
        self._win_jitter.clear()
        self._win_loss.clear()
        return reward, comps

    # -- helpers ------------------------------------------------------------ #

    def _with_intent(self, feats: np.ndarray) -> np.ndarray:
        """Append the intent vector to a global/context block (no-op when off)."""
        if not self._intent_dim:
            return feats
        return np.concatenate([feats, self._intent_feat]).astype(np.float32)

    def _bitrate_norm(self, kbps: float) -> float:
        lo, hi = self.video.min_bitrate_kbps, self.video.max_bitrate_kbps
        return _clip((kbps - lo) / max(hi - lo, 1e-6))


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(min(hi, max(lo, x)))


def _at(seq: Sequence[float], i: int) -> float:
    return float(seq[i]) if i < len(seq) else 0.0
