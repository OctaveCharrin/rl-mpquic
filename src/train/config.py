"""
Experiment configuration: parse ``configs/*.yaml`` into typed config objects and
build the data-plane backends.

One YAML drives both backends so the mock and NS-3 runs are comparable: the
``topology`` paths become NS-3 link attributes *and* the mock's per-path capacity
baselines (rate -> base Mbps, delay -> base RTT, cross_frac -> mean cross-traffic).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import yaml

from ..ns3env.dataplane import (
    DataPlane,
    DynamicsConfig,
    DynamicsRandomization,
    MockRealtimeConfig,
    MockRealtimeDataPlane,
    Ns3Config,
    Ns3DataPlane,
)
from ..ns3env.intent import IntentSpec, resolve_conditioning
from ..ns3env.qoe import QoEWeights, VmafFn
from ..ns3env.video_source import VideoSourceConfig
from ..rl.sac_agent import SACConfig

_RATE_UNITS = {"bps": 1e-6, "kbps": 1e-3, "mbps": 1.0, "gbps": 1e3}


def parse_rate_mbps(rate: str) -> float:
    """'8Mbps' -> 8.0, '500kbps' -> 0.5 (Mbps)."""
    m = re.fullmatch(r"\s*([0-9.]+)\s*([a-zA-Z]+)\s*", str(rate))
    if not m:
        raise ValueError(f"unparseable rate: {rate!r}")
    value, unit = float(m.group(1)), m.group(2).lower()
    if unit not in _RATE_UNITS:
        raise ValueError(f"unknown rate unit in {rate!r}")
    return value * _RATE_UNITS[unit]


def parse_delay_ms(delay: str) -> float:
    """'10ms' -> 10.0, '0.5s' -> 500.0 (one-way delay, milliseconds)."""
    m = re.fullmatch(r"\s*([0-9.]+)\s*(ms|s|us)?\s*", str(delay))
    if not m:
        raise ValueError(f"unparseable delay: {delay!r}")
    value = float(m.group(1))
    unit = (m.group(2) or "ms").lower()
    return {"ms": 1.0, "s": 1000.0, "us": 0.001}[unit] * value


@dataclass
class IntentConfig:
    """Intent-conditioning settings (the ``intent:`` YAML block; W1).

    ``conditioning`` selects *where* the intent vector is injected —
    ``none`` (legacy, byte-identical to pre-W1), ``global`` (context slot only:
    the W2 control arm, provably unable to move the split) or ``perpath``
    (context slot **and** every per-path row).

    ``randomize`` turns on per-episode intent sampling during **training only**,
    exactly like ``dynamics.randomize``: :mod:`src.train.evaluate` never resamples,
    so an evaluation always runs at the single intent the config/``--profile``
    names. It is also **mock-only** — the NS-3 body takes ``deadlineMs`` as a
    process-start CLI argument, so the deadline cannot vary per episode there.

    ``anchors`` names the profile fragments that seed the intent space; they are
    resolved to :class:`~src.ns3env.intent.IntentSpec` at config-load time (the
    config path is what makes ``configs/profiles/<name>.yaml`` resolvable).
    """

    conditioning: str = "none"
    randomize: bool = False
    # Observation scaling for latency/jitter: "profile" (Variant A, legacy — the
    # reward's per-intent normalizers double as observation scales) or "fixed"
    # (Variant B, scoped to observations — a global standards-anchored scale).
    # Variant A leaks the intent into the per-path rows through the sRTT column,
    # which is why the exact-cancellation control arm needs "fixed"; see
    # HierarchicalRealtimeEnv and docs/RESULTS.md §10.
    obs_norm: str = "profile"
    anchor_names: List[str] = field(
        default_factory=lambda: ["interactive", "presenter", "passive"]
    )
    anchors: List[IntentSpec] = field(default_factory=list)
    continuous: bool = True
    anchor_frac: float = 0.5

    @property
    def enabled(self) -> bool:
        return self.conditioning != "none"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "conditioning": self.conditioning,
            "randomize": self.randomize,
            "obs_norm": self.obs_norm,
            "anchors": [a.to_dict() for a in self.anchors],
            "continuous": self.continuous,
            "anchor_frac": self.anchor_frac,
        }


@dataclass
class ExperimentConfig:
    paths: List[Dict[str, Any]] = field(default_factory=list)
    video: VideoSourceConfig = field(default_factory=VideoSourceConfig)
    weights: QoEWeights = field(default_factory=QoEWeights)
    sac: SACConfig = field(default_factory=SACConfig)
    fps: float = 30.0
    episode_seconds: float = 30.0
    app_period_s: float = 1.0
    deadline_ms: float = 180.0
    warmup_s: float = 1.0
    episodes: int = 50
    seed: int = 1
    cap_mbps: float = 10.0
    out_dir: str = "runs"
    # Path-agent architecture: "flat" (legacy fixed-dim MLP SAC) or
    # "scoring" (permutation-equivariant, variable-path-count SAC). "flat" is the
    # default so existing configs/checkpoints are unaffected.
    path_arch: str = "flat"
    # Per-path transport backend for the NS-3 scenario: "tcp" (default) or "udp"
    # (explicit app-layer deadline-drop instead of TCP retransmission). Ignored
    # by the mock backend, which is already UDP-like.
    transport: str = "tcp"
    # Optional non-stationary mock dynamics (None => fully static mock network).
    # Ignored by the NS-3 backend.
    dynamics: Optional[DynamicsConfig] = None
    # Intent conditioning (W1). Default `conditioning: none` => the observation
    # contract is exactly what it was before W1, so pre-W1 checkpoints load.
    intent: IntentConfig = field(default_factory=IntentConfig)
    # Use the WebRTC-grounded learned QoS->VMAF surrogate for the App reward's
    # quality term instead of the default bitrate-only log curve.
    use_learned_vmaf: bool = False
    learned_vmaf_model: Optional[str] = None  # optional explicit model path

    # -- derived objects ---------------------------------------------------- #

    def intent_spec(self, name: str = "config") -> IntentSpec:
        """This config's own operating point as an :class:`IntentSpec`.

        After ``--profile passive`` this is the passive objective, so evaluating
        a conditioned policy under a profile automatically *tells* it which
        objective it is being graded on.
        """
        return IntentSpec(weights=self.weights, deadline_ms=self.deadline_ms, name=name)

    def build_vmaf_fn(self) -> Optional[VmafFn]:
        """Learned VMAF scorer if enabled, else None (default log curve)."""
        if not self.use_learned_vmaf:
            return None
        from ..ns3env.learned_vmaf import load_learned_vmaf_fn

        return load_learned_vmaf_fn(self.learned_vmaf_model)

    # -- derived backends --------------------------------------------------- #

    def mock_dataplane(self, seed: Optional[int] = None) -> MockRealtimeDataPlane:
        base_mbps = [parse_rate_mbps(p["rate"]) for p in self.paths]
        base_rtt = [2.0 * parse_delay_ms(p["delay"]) for p in self.paths]
        cross = [float(p.get("cross_frac", 0.4)) for p in self.paths]
        n = len(self.paths)
        # Per-path seasonality periods, cycled so any path count is covered
        # (truncating to [:n] under-fills when n exceeds the base list length).
        # The amp/period formulas here are duplicated by EnvelopeMult in
        # ns3/realtime_mpquic.cc (dynamics-only capacity envelope) — keep in sync.
        seasons = [12.0, 7.0, 20.0]
        cross_periods = [5.0, 3.0, 8.0]
        cfg = MockRealtimeConfig(
            base_mbps=base_mbps,
            base_rtt_ms=base_rtt,
            amp=[0.45 + 0.1 * (i % 3) for i in range(n)],
            period_s=[seasons[i % len(seasons)] for i in range(n)],
            cross_frac=cross,
            cross_period_s=[cross_periods[i % len(cross_periods)] for i in range(n)],
            fps=self.fps,
            episode_seconds=self.episode_seconds,
            app_period_s=self.app_period_s,
            deadline_ms=self.deadline_ms,
            video=self.video,
            seed=seed if seed is not None else self.seed,
            dynamics=self.dynamics,
        )
        return MockRealtimeDataPlane(cfg)

    def ns3_dataplane(
        self, seed: Optional[int] = None, show_output: bool = False
    ) -> Ns3DataPlane:
        cfg = Ns3Config(
            fps=self.fps,
            episode_seconds=self.episode_seconds,
            app_period_s=self.app_period_s,
            deadline_ms=self.deadline_ms,
            video=self.video,
            seed=seed if seed is not None else self.seed,
            dynamics=self.dynamics,
            topology=self.paths,
            transport=self.transport,
        )
        # Aggregate capacity cap ~ sum of nominal link rates (Mbps).
        cap = sum(parse_rate_mbps(p["rate"]) for p in self.paths) or self.cap_mbps
        return Ns3DataPlane(config=cfg, cap_mbps=cap, show_output=show_output)

    def make_dataplane(
        self, backend: str, seed: Optional[int] = None, show_output: bool = False
    ) -> DataPlane:
        if backend == "mock":
            return self.mock_dataplane(seed)
        if backend == "ns3":
            return self.ns3_dataplane(seed, show_output)
        raise ValueError(f"unknown backend {backend!r} (use 'mock' or 'ns3')")


def load_config(
    path: Optional[str] = None, *, profile: Optional[str] = None
) -> ExperimentConfig:
    """Load an ExperimentConfig from YAML (defaults if ``path`` is None).

    ``profile`` (or an in-file ``profile:`` key) selects a role/use-case bundle;
    the explicit ``profile`` argument (e.g. from ``--profile``) wins over the key.
    """
    cfg = ExperimentConfig()
    if path is None:
        cfg.paths = _DEFAULT_PATHS()
        return cfg

    with open(path, "r") as fh:
        data = yaml.safe_load(fh) or {}

    # Optional role/use-case profile (docs/REWARD_TUNING.md §7). A profile names a
    # fragment under `configs/profiles/` carrying reward weights + `deadline_ms`;
    # it is deep-merged so the profile *wins* for the keys it sets (the base config
    # supplies topology/video/sac/run). Absent => legacy path.
    profile_name = profile or data.get("profile")
    # Kept pre-merge: intent anchors are built by merging *each* profile onto the
    # unprofiled base, so an anchor is exactly the objective `--profile <name>`
    # would produce (the base supplies e_util/util_norm_kbps, which no profile sets).
    base_data = data
    if profile_name:
        data = _deep_merge(data, _load_profile(profile_name, base_config_path=path))

    topo = data.get("topology", {})
    cfg.paths = topo.get("paths", _DEFAULT_PATHS())

    vid = data.get("video", {})
    cfg.video = VideoSourceConfig(
        fps=float(vid.get("fps", 30.0)),
        min_bitrate_kbps=float(vid.get("min_bitrate_kbps", 300.0)),
        max_bitrate_kbps=float(vid.get("max_bitrate_kbps", 6000.0)),
        init_bitrate_kbps=float(vid.get("init_bitrate_kbps", 1500.0)),
        frame_size_jitter=float(vid.get("frame_size_jitter", 0.25)),
        keyframe_interval=int(vid.get("keyframe_interval", 30)),
    )
    cfg.fps = cfg.video.fps

    reward = data.get("reward", {})
    cfg.weights = QoEWeights.from_mapping(reward)
    cfg.use_learned_vmaf = bool(reward.get("use_learned_vmaf", False))
    model_path = reward.get("learned_vmaf_model")
    cfg.learned_vmaf_model = str(model_path) if model_path else None

    ep = data.get("episode", {})
    cfg.episode_seconds = float(ep.get("seconds", 30.0))
    cfg.app_period_s = float(ep.get("app_period_s", 1.0))
    cfg.warmup_s = float(ep.get("warmup_s", 1.0))
    # `deadline_ms` is the most role-sensitive knob (a profile bundles it with the
    # reward weights). Accepted top-level (profile convention) or under `episode:`;
    # defaults to the code-side 180 ms so legacy configs are unchanged.
    cfg.deadline_ms = float(data.get("deadline_ms", ep.get("deadline_ms", cfg.deadline_ms)))

    sac = data.get("sac", {})
    cfg.sac = SACConfig(
        hidden_dim=int(sac.get("hidden_dim", 256)),
        gamma=float(sac.get("gamma", 0.99)),
        tau=float(sac.get("tau", 0.005)),
        lr=float(sac.get("lr", 3e-4)),
        batch_size=int(sac.get("batch_size", 256)),
        buffer_size=int(sac.get("buffer_size", 200_000)),
        start_steps=int(sac.get("start_steps", 1_000)),
        update_after=int(sac.get("update_after", 1_000)),
        updates_per_step=int(sac.get("updates_per_step", 1)),
        auto_entropy=bool(sac.get("auto_entropy", True)),
        critic_layernorm=bool(sac.get("critic_layernorm", False)),
        critic_dropout=float(sac.get("critic_dropout", 0.0)),
        prioritized=bool(sac.get("prioritized", False)),
        per_alpha=float(sac.get("per_alpha", 0.6)),
        per_beta0=float(sac.get("per_beta0", 0.4)),
        per_beta_steps=int(sac.get("per_beta_steps", 100_000)),
        popart=bool(sac.get("popart", False)),
        popart_beta=float(sac.get("popart_beta", 1e-3)),
    )

    run = data.get("run", {})
    cfg.episodes = int(run.get("episodes", 50))
    cfg.seed = int(run.get("seed", 1))
    cfg.cap_mbps = float(run.get("cap_mbps", 10.0))
    cfg.out_dir = str(run.get("out_dir", "runs"))
    cfg.path_arch = str(run.get("path_arch", sac.get("path_arch", "flat")))
    cfg.transport = str(run.get("transport", "tcp"))

    cfg.dynamics = _parse_dynamics(data.get("dynamics"))
    cfg.intent = _parse_intent(
        data.get("intent"), base_data=base_data, base_config_path=path
    )
    return cfg


def _parse_intent(
    d: Optional[Dict[str, Any]],
    *,
    base_data: Dict[str, Any],
    base_config_path: str,
) -> IntentConfig:
    """Build an :class:`IntentConfig` from the optional ``intent:`` YAML block.

    Absent (or ``conditioning: none``) => the legacy unconditioned contract. The
    anchor profile names are resolved *here*, while the config path is still
    known, into fully-formed :class:`IntentSpec` objects.
    """
    if not d:
        return IntentConfig()
    cfg = IntentConfig(
        conditioning=resolve_conditioning(d.get("conditioning")),
        randomize=bool(d.get("randomize", False)),
        obs_norm=str(d.get("obs_norm", "profile")),
        anchor_names=[str(x) for x in (d.get("anchors") or IntentConfig().anchor_names)],
        continuous=bool(d.get("continuous", True)),
        anchor_frac=float(d.get("anchor_frac", 0.5)),
    )
    cfg.anchors = [
        _intent_anchor(name, base_data=base_data, base_config_path=base_config_path)
        for name in cfg.anchor_names
    ]
    return cfg


def _intent_anchor(
    name: str, *, base_data: Dict[str, Any], base_config_path: str
) -> IntentSpec:
    """One profile, resolved to the intent anchor ``--profile <name>`` would give.

    The fragment is deep-merged onto the *unprofiled* base config, so keys no
    profile sets (``e_util`` / ``util_norm_kbps``, which live in the scenario
    config) are inherited rather than silently reset to their dataclass defaults.
    Without that, a randomized-intent run would train against a subtly different
    reward than the specialists it is being compared to.
    """
    merged = _deep_merge(base_data, _load_profile(name, base_config_path=base_config_path))
    weights = QoEWeights.from_mapping(merged.get("reward", {}))
    ep = merged.get("episode", {}) or {}
    deadline = float(merged.get("deadline_ms", ep.get("deadline_ms", 180.0)))
    return IntentSpec(weights=weights, deadline_ms=deadline, name=name)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively overlay ``override`` onto ``base`` (override wins; dicts merge)."""
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _load_profile(name: str, *, base_config_path: str) -> Dict[str, Any]:
    """Resolve and load a role profile fragment.

    ``name`` is a preset name (resolved to ``<config_dir>/profiles/<name>.yaml``)
    or an explicit path ending in ``.yaml``. The `profile:` key itself is stripped
    so it does not recurse.
    """
    if name.endswith(".yaml") or os.path.sep in name:
        prof_path = name
    else:
        config_dir = os.path.dirname(os.path.abspath(base_config_path))
        prof_path = os.path.join(config_dir, "profiles", f"{name}.yaml")
    with open(prof_path, "r") as fh:
        prof = yaml.safe_load(fh) or {}
    prof.pop("profile", None)
    return prof


def _parse_dynamics(d: Optional[Dict[str, Any]]) -> Optional[DynamicsConfig]:
    """Build a :class:`DynamicsConfig` from the optional ``dynamics:`` YAML block.

    Returns None when the block is absent or ``enabled: false`` so the mock stays
    fully static (legacy behavior). Unknown keys are ignored.
    """
    if not d or not bool(d.get("enabled", False)):
        return None
    groups = d.get("corr_groups", []) or []
    return DynamicsConfig(
        enabled=True,
        churn=bool(d.get("churn", False)),
        churn_up_rate=float(d.get("churn_up_rate", 0.10)),
        churn_down_rate=float(d.get("churn_down_rate", 0.05)),
        min_active=int(d.get("min_active", 1)),
        regime=bool(d.get("regime", False)),
        regime_rate=float(d.get("regime_rate", 0.20)),
        regime_lo=float(d.get("regime_lo", 0.35)),
        regime_hi=float(d.get("regime_hi", 1.30)),
        burst=bool(d.get("burst", False)),
        burst_rate=float(d.get("burst_rate", 0.15)),
        burst_intensity=float(d.get("burst_intensity", 0.25)),
        burst_duration_s=float(d.get("burst_duration_s", 0.5)),
        corr_groups=[[int(x) for x in grp] for grp in groups],
        corr_rate=float(d.get("corr_rate", 0.05)),
        corr_intensity=float(d.get("corr_intensity", 0.30)),
        corr_duration_s=float(d.get("corr_duration_s", 1.0)),
        randomize=_parse_dynamics_randomization(d.get("randomize")),
    )


def _parse_dynamics_randomization(r: Optional[Dict[str, Any]]) -> Optional[DynamicsRandomization]:
    """Build a :class:`DynamicsRandomization` from the ``dynamics.randomize:`` block.

    Returns None when absent or ``enabled: false`` (fixed dynamics). Each key is an
    optional ``[lo, hi]`` pair; keys left out are not randomized.
    """
    if not r or not bool(r.get("enabled", False)):
        return None

    def rng(key):
        v = r.get(key)
        return (float(v[0]), float(v[1])) if v else None

    return DynamicsRandomization(
        enabled=True,
        churn_up_rate=rng("churn_up_rate"),
        churn_down_rate=rng("churn_down_rate"),
        regime_rate=rng("regime_rate"),
        regime_lo=rng("regime_lo"),
        regime_hi=rng("regime_hi"),
        burst_rate=rng("burst_rate"),
        burst_intensity=rng("burst_intensity"),
        corr_rate=rng("corr_rate"),
        corr_intensity=rng("corr_intensity"),
    )


def _DEFAULT_PATHS() -> List[Dict[str, Any]]:
    return [
        {"rate": "8Mbps", "delay": "10ms", "cross_frac": 0.45},
        {"rate": "4Mbps", "delay": "17ms", "cross_frac": 0.65},
        {"rate": "2Mbps", "delay": "30ms", "cross_frac": 0.35},
    ]
