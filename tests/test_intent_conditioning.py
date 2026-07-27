"""
W2 — the softmax cancellation result, verified numerically.

This is the empirical companion to the thesis's Proposition T1
(``docs/THESIS_BRIEF.md`` §2/T1, §4.1). Chapter 4 proves the discrete form —
conditioning that reaches only terms shared by every candidate cancels under the
``argmax`` and provably cannot change the choice. The transport agent here does
not ``argmax``; it **softmaxes** per-path logits into a continuous split. The
same result holds, and holds strictly more strongly:

.. math::
    \\operatorname{softmax}(z + c\\mathbf{1}) = \\operatorname{softmax}(z)

* Discrete: "the ranking cannot change." Continuous: "**every component of the
  split is numerically identical**."
* The discrete case has caveats (ties; Chapter 4's trust feature leaks the intent
  weights into the per-candidate terms, mildly violating the premise). Neither
  applies here: with ``intent_conditioning="global"`` nothing else routes the
  intent into the per-path rows, so the premise holds exactly.
* It is verifiable to floating-point tolerance rather than behaviorally.

These tests are a *property*, not an experiment — they cannot fail for a
correctly wired model, at any weights, trained or not. That is precisely why they
belong in the test suite: the thesis cites the measured tolerance, and this is
what keeps that citation true as the code moves. The tolerances asserted here are
the ones the thesis quotes; ``scripts/intent_probe.py`` reproduces the same
measurement on trained checkpoints over on-distribution states.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.ns3env.intent import (
    INTENT_DIM,
    IntentSpec,
    intent_features,
    lerp_intent,
    split_divergence,
    stratified_intent_schedule,
)
from src.ns3env.qoe import QoEWeights
from src.ns3env.realtime_env import HierarchicalRealtimeEnv, PathState
from src.rl.path_agent import PathAgent
from src.train.config import load_config

# The tolerance the thesis quotes for the exact-cancellation claim. Chapter 4's
# analogous discrete check reports 1e-5; the continuous case is far tighter
# because the quantity is an identity, not a preserved ordering.
CANCELLATION_TOL = 1e-7

# The three named profiles, spanning the intent space corners.
_PROFILES = ("interactive", "presenter", "passive")


# --------------------------------------------------------------------------- #
# fixtures / helpers
# --------------------------------------------------------------------------- #


def _anchors():
    """The three named profiles as IntentSpecs (resolved through the loader)."""
    cfg = load_config("configs/dynamic_intent.yaml")
    assert [a.name for a in cfg.intent.anchors] == list(_PROFILES)
    return cfg.intent.anchors


def _sweep_specs(n: int = 9):
    """A dense sweep across the whole intent range, anchors included."""
    a, p, q = _anchors()
    specs = [a, p, q]
    for lam in np.linspace(0.0, 1.0, n):
        specs.append(lerp_intent(a, q, float(lam)))
        specs.append(lerp_intent(p, q, float(lam)))
    return specs


def _env(mode: str, seed: int = 7, obs_norm: str = "profile"):
    """A dynamic-scenario env with the given conditioning mode, reset and warm."""
    cfg = load_config("configs/dynamic_intent.yaml")
    cfg.intent.conditioning = mode
    cfg.intent.obs_norm = obs_norm
    env = HierarchicalRealtimeEnv(
        cfg.mock_dataplane(seed=seed),
        video=cfg.video,
        weights=cfg.weights,
        episode_seconds=cfg.episode_seconds,
        deadline_ms=cfg.deadline_ms,
        intent_conditioning=mode,
        obs_norm=obs_norm,
    )
    env.reset(seed=seed)
    return cfg, env


def _agent(cfg, env, seed: int = 0):
    """A scoring path agent sized to this env (untrained; the property is
    weight-independent, and a fixed seed keeps the numbers reproducible)."""
    torch.manual_seed(seed)
    return PathAgent(
        env.path_obs_dim,
        env.num_paths,
        config=cfg.sac,
        arch="scoring",
        global_dim=env.path_global_dim,
        path_dim=env.path_feat_dim,
    )


def _warm(env, steps: int = 40):
    """Step in a little way so the transport state is non-degenerate — an
    on-distribution context rather than the all-zeros reset state."""
    obs = env.obs
    for _ in range(steps):
        obs, _r, done, _i = env.step(2000.0, np.full(env.num_paths, 1.0 / env.num_paths))
        if done:
            break
    return obs


def _splits_over_intents(
    mode: str,
    specs,
    *,
    steps: int = 40,
    seed: int = 7,
    obs_norm: str = "profile",
    freeze_context: bool = False,
):
    """Hold one decision context fixed, sweep the intent, collect the splits.

    ``freeze_context=False`` rebuilds the whole ``PathState`` from the same
    ``FrameObs`` after each ``set_intent``. That is the *end-to-end* question —
    "does changing the intent change the split in the deployed system" — and
    under Variant A it also carries the normalizer leak (see
    :func:`test_variant_a_normalizer_leaks_intent_into_the_path_rows`).

    ``freeze_context=True`` builds the state **once** and then overwrites only
    the intent slots, so the non-intent features are bit-identical across the
    sweep. That isolates the *conditioning channel* and is the exact setting the
    proposition is about (``docs/THESIS_BRIEF.md`` §4.1: "fix a PathState, sweep
    the intent vector, injecting it only into ``glob``").

    The agent acts deterministically (policy mean): the claim is about the
    policy, not about sampling noise.
    """
    cfg, env = _env(mode, seed=seed, obs_norm=obs_norm)
    obs = _warm(env, steps)
    agent = _agent(cfg, env)

    base_state = env.build_path_state(obs, 2000.0) if freeze_context else None
    splits, globs, rows = [], [], []
    for spec in specs:
        env.set_intent(spec)
        if freeze_context:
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
        else:
            state = env.build_path_state(obs, 2000.0)
        split, _raw = agent.select(state, deterministic=True)
        splits.append(np.asarray(split, dtype=np.float64))
        globs.append(state.glob.copy())
        rows.append(state.paths.copy())
    return splits, globs, rows, env


# --------------------------------------------------------------------------- #
# T1, part 0: the bare algebraic fact the proposition rests on
# --------------------------------------------------------------------------- #


def test_softmax_is_invariant_to_a_constant_logit_shift():
    """``softmax(z + c*1) == softmax(z)`` — over the split mapping actually used.

    ``PathAgent.to_split`` already *depends* on this: it computes
    ``logits -= logits.max()`` before exponentiating, which is only correct
    because subtracting a constant from every logit leaves the softmax unchanged.
    The proposition turns that same fact into a statement about conditioning.
    """
    rng = np.random.default_rng(0)
    agent = PathAgent(obs_dim=10, num_paths=6, arch="flat")
    z = rng.uniform(-1.0, 1.0, size=6)
    base = agent.to_split(z)
    for c in (-5.0, -0.3, 1e-6, 0.7, 12.0):
        shifted = agent.to_split(np.clip(z + c, -1e6, 1e6))
        assert np.max(np.abs(shifted - base)) < CANCELLATION_TOL

    # ... and with a liveness mask, since that is the form the scoring agent uses.
    mask = np.array([1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    base_m = agent.to_split(z, mask)
    for c in (-2.0, 0.5, 4.0):
        assert np.max(np.abs(agent.to_split(z + c, mask) - base_m)) < CANCELLATION_TOL
    assert base_m[2] == 0.0 and base_m[4] == 0.0


# --------------------------------------------------------------------------- #
# T1, part 1 — the proposition, on the class of scorers it actually covers
# --------------------------------------------------------------------------- #


class _SeparableScorer(nn.Module):
    """A per-path scorer of the exact form the proposition assumes.

    ``z_i = f(path_i) + c(glob)`` — a per-path stream and a common stream, summed.
    **Both streams are nonlinear**: separability is a statement about the
    *decomposition*, not about linearity, and this is precisely Chapter 4's
    ``Q_i(s, w) = f(s, f_i) + c(s, w)`` carried into the continuous case.
    """

    def __init__(self, global_dim: int, path_dim: int, hidden: int = 64):
        super().__init__()
        self.common = nn.Sequential(
            nn.Linear(global_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )
        self.per_path = nn.Sequential(
            nn.Linear(path_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )

    def forward(self, glob: torch.Tensor, paths: torch.Tensor) -> torch.Tensor:
        # glob: (G,); paths: (N, F) -> logits (N,)
        return self.per_path(paths).squeeze(-1) + self.common(glob)


def _sep_splits(scorer, agent, state, specs, *, where: str, squash: bool = False):
    """Splits from a separable scorer with the intent routed to ``glob`` or the rows.

    ``squash`` reproduces the deployed pipeline's tanh before the softmax; leave
    it off to score the raw logits, which is the object the proposition is about.
    """
    out = []
    for spec in specs:
        glob, paths = state.glob.copy(), state.paths.copy()
        if where == "global":
            glob[-INTENT_DIM:] = spec.features()
        else:
            paths[:, -INTENT_DIM:] = spec.features()
        with torch.no_grad():
            z = scorer(torch.as_tensor(glob), torch.as_tensor(paths)).numpy()
        if squash:
            z = np.tanh(z)
        out.append(np.asarray(agent.to_split(z, state.mask), dtype=np.float64))
    return out


def test_separable_scorer_cancels_global_only_intent_exactly():
    """**The proposition.** For an additively separable scorer, global-only intent
    conditioning cannot change the split — every component, exactly.

    This is the continuous strengthening of Chapter 4's result. In the discrete
    case the conclusion is "the ranking cannot change"; here it is "the output is
    numerically identical", verifiable to floating-point tolerance rather than
    behaviourally. Measured deviation is at float32 noise (~4e-9), four orders
    inside ``CANCELLATION_TOL``.

    The premise is the **separability of the logits fed to the softmax** — not
    linearity (both streams here are nonlinear MLPs). This test is what pins down
    which architectures the claim is licensed for; parts 2-4 measure the three
    independent ways the deployed policy fails to be one of them.
    """
    torch.manual_seed(0)
    _cfg, env = _env("perpath")
    obs = _warm(env)
    state = env.build_path_state(obs, 2000.0)
    scorer = _SeparableScorer(env.path_global_dim, env.path_feat_dim)
    agent = PathAgent(obs_dim=1, num_paths=env.num_paths, arch="flat")
    specs = _sweep_specs()

    gl = _sep_splits(scorer, agent, state, specs, where="global")
    dev = max(float(np.max(np.abs(x - gl[0]))) for x in gl)
    assert dev < CANCELLATION_TOL, f"separable scorer moved the split by {dev:.3e}"
    # Bottoms out at *exactly* the theoretical prediction — far stronger evidence
    # than merely scoring low.
    assert split_divergence(gl) < CANCELLATION_TOL

    # ... and the same scorer with the intent in the per-path rows does move,
    # by ~5 orders of magnitude more. The contrast is the design principle: any
    # comparison-based selector, argmax or softmax, must route its conditioning
    # into the per-alternative terms or the conditioning is inert.
    pp = _sep_splits(scorer, agent, state, specs, where="perpath")
    assert split_divergence(pp) > 1e-4
    assert split_divergence(pp) / max(split_divergence(gl), 1e-12) > 1e4


def test_tanh_squash_alone_breaks_the_exact_cancellation():
    """**Breaker #1 of 3.** The deployed pipeline squashes the per-path latent with
    ``tanh`` *before* the softmax, and ``tanh`` does not commute with an additive
    shift: ``tanh(z_i + c) - tanh(z_i)`` depends on ``z_i``.

    So even a perfectly separable pre-squash scorer loses exact invariance once the
    SAC action mapping is applied. The premise is not "the intent is additive
    somewhere upstream" but "the intent is additive **on the logits the softmax
    consumes**" — a materially narrower condition than the brief assumes, and one
    no tanh-Gaussian policy satisfies.

    Measured here at ~2.6e-5: small, but four orders above the exact case.
    """
    torch.manual_seed(0)
    _cfg, env = _env("perpath")
    obs = _warm(env)
    state = env.build_path_state(obs, 2000.0)
    scorer = _SeparableScorer(env.path_global_dim, env.path_feat_dim)
    agent = PathAgent(obs_dim=1, num_paths=env.num_paths, arch="flat")
    specs = _sweep_specs()

    raw = split_divergence(_sep_splits(scorer, agent, state, specs, where="global"))
    squashed = split_divergence(
        _sep_splits(scorer, agent, state, specs, where="global", squash=True)
    )
    assert raw < CANCELLATION_TOL
    assert squashed > CANCELLATION_TOL, "tanh unexpectedly preserved the invariance"
    assert squashed < 1e-3  # still small: a degenerate channel, not a real one


# --------------------------------------------------------------------------- #
# T1, part 2 — breaker #2: the DEPLOYED scorer is not separable at all
#
# `ScoringGaussianPolicy` is a shared MLP over `glob (+) path_i`, which is NOT
# additively separable, so the proposition's premise does not hold of it. These
# tests measure exactly where it holds and where it stops holding.
# --------------------------------------------------------------------------- #


def test_intent_enters_the_shared_encoder_exactly_common_mode():
    """Up to the first nonlinearity, the deployed scorer *does* satisfy the premise.

    The encoder's first layer is affine on the concatenation, so it decomposes
    exactly::

        W [g ; p_i] + b  =  (W_g g + b)  +  W_p p_i
                            \\___common___/   \\_per-path_/

    A global-only intent therefore shifts every path's pre-activation by the
    *identical* vector — verified here to float32 epsilon. Everything downstream
    of the first ReLU is where the invariance is lost, which is what the next test
    measures.
    """
    torch.manual_seed(0)
    cfg, env = _env("global")
    obs = _warm(env)
    state = env.build_path_state(obs, 2000.0)
    agent = _agent(cfg, env)
    first_linear = agent.sac.policy.body[0]

    pre = []
    for spec in _anchors():
        glob = state.glob.copy()
        glob[-INTENT_DIM:] = spec.features()
        g = torch.as_tensor(glob).view(1, 1, -1).expand(1, env.num_paths, -1)
        p = torch.as_tensor(state.paths).unsqueeze(0)
        with torch.no_grad():
            pre.append(first_linear(torch.cat([g, p], dim=-1))[0].numpy())

    delta = np.asarray(pre) - pre[0]
    assert np.abs(delta).max() > 0.1, "the intent did not reach the encoder at all"
    across_paths = float(np.abs(delta - delta.mean(axis=1, keepdims=True)).max())
    assert across_paths < 1e-6, (
        f"first-layer shift was not common-mode ({across_paths:.3e}) — the encoder "
        "is no longer affine on the concatenation"
    )


def test_deep_encoder_cancels_only_approximately():
    """**The correction the thesis needs.** The deployed policy is NOT exactly invariant.

    ``docs/THESIS_BRIEF.md`` §3.2 asserts that "a policy conditioned only through
    ``glob`` will consume the intent and produce a bit-identical split". That is
    true of a separable scorer (part 1) and **false** of ``ScoringGaussianPolicy``:
    the shared MLP mixes ``glob`` with each path's own features through its ReLUs,
    so the logit perturbation is only *approximately* common-mode and the split
    does move — by a small but firmly nonzero amount.

    Measured here with the decision context frozen, so this is the nonlinearity
    alone (the Variant A normalizer leak is a second, independent channel; see
    the next section). The residual is dominated by the common-mode part — the
    global-only channel is degenerate, not absent, and structurally cannot
    express an intent x path interaction. That is the honest form of the claim,
    and it is what makes per-path injection necessary rather than merely tidier.
    """
    splits, _globs, rows, _env_ = _splits_over_intents(
        "global", _sweep_specs(), freeze_context=True
    )
    assert float(np.max(np.abs(np.asarray(rows) - rows[0]))) == 0.0  # context frozen

    dev = max(float(np.max(np.abs(s - splits[0]))) for s in splits)
    div = split_divergence(splits)
    # Nonzero: the exact-cancellation claim does not survive the nonlinearity.
    assert div > CANCELLATION_TOL, (
        "the deep encoder cancelled exactly — if the architecture became "
        "separable, promote this to an exact claim and update the thesis"
    )
    # ... but small: well under 1% of an even split over six paths (0.167).
    assert dev < 1e-2, f"global-only deviation unexpectedly large ({dev:.3e})"


def test_deep_encoder_logit_shift_is_mostly_common_mode():
    """Quantifies 'degenerate': most of the global-only logit perturbation is the
    common-mode component the softmax discards.

    Reported as a ratio so the thesis can state how much of the channel survives
    the softmax rather than just asserting "a bit".
    """
    torch.manual_seed(0)
    cfg, env = _env("global")
    obs = _warm(env)
    state = env.build_path_state(obs, 2000.0)
    agent = _agent(cfg, env)

    raws = []
    for spec in _anchors():
        st = PathState(state.glob.copy(), state.paths.copy(), state.mask.copy())
        st.glob[-INTENT_DIM:] = spec.features()
        _split, raw = agent.select(st, deterministic=True)
        raws.append(np.asarray(raw, dtype=np.float64))

    delta = np.asarray(raws) - raws[0]
    total = float(np.abs(delta).max())
    residual = float(np.abs(delta - delta.mean(axis=1, keepdims=True)).max())
    assert total > 1e-3
    assert residual / total < 0.5, (
        f"only {1 - residual / total:.1%} of the logit shift was common-mode; "
        "expected the great majority"
    )


# --------------------------------------------------------------------------- #
# T1, part 3 — breaker #3: Variant A's per-profile observation normalizer
# --------------------------------------------------------------------------- #


def test_variant_a_normalizer_leaks_intent_into_the_path_rows():
    """A channel the brief does not account for at all.

    ``docs/THESIS_BRIEF.md`` §2/T1 says Chapter 4's feature-leak caveat "does not
    apply here, because nothing else routes [the intent] into the per-path rows."
    Under Variant A it does: ``build_path_state`` divides each path's sRTT by
    ``weights.latency_norm_ms``, which is itself part of the intent
    (200 / 400 / 800 ms across the profiles). Switching ``interactive -> passive``
    rescales that column by 4x with ``intent_conditioning="global"``.

    So the same feature leak Chapter 4 carries reappears here, through the
    observation normalizer rather than through a trust feature.
    """
    splits, _globs, rows, _env_ = _splits_over_intents(
        "global", _sweep_specs(), freeze_context=False
    )
    row_span = float(np.max(np.abs(np.asarray(rows) - rows[0])))
    assert row_span > 0.01, "expected the normalizer leak; did the scaling change?"
    assert split_divergence(splits) > CANCELLATION_TOL


def test_fixed_obs_norm_removes_the_normalizer_leak():
    """``obs_norm="fixed"`` closes leak #2 (but not the nonlinearity, leak #1).

    This is the brief's Variant B scoped to *observations only* — the reward keeps
    its per-intent normalizers, the observation scale becomes global and
    standards-anchored. The per-path rows then do not move at all when the intent
    changes, so the only remaining channel is the encoder's nonlinearity.

    It is **not** the W1 default: it changes what every latency/jitter feature
    means, and Variant A is what keeps D2b's specialists a valid baseline.
    """
    splits, globs, rows, _env_ = _splits_over_intents(
        "global", _sweep_specs(), freeze_context=False, obs_norm="fixed"
    )
    assert float(np.max(np.abs(np.asarray(globs) - globs[0]))) > 0.1  # intent varied
    assert float(np.max(np.abs(np.asarray(rows) - rows[0]))) == 0.0  # rows now frozen

    # What remains is exactly the frozen-context deviation: the nonlinearity.
    frozen, _g, _r, _e = _splits_over_intents(
        "global", _sweep_specs(), freeze_context=True, obs_norm="fixed"
    )
    assert split_divergence(splits) == pytest.approx(
        split_divergence(frozen), abs=1e-9
    )


def test_global_only_cancellation_holds_under_churn_masks():
    """The masked softmax does not change the picture.

    The masked form fills dead logits with a large negative constant, so a reader
    may reasonably ask whether the (approximate) invariance survives masking. It
    does, at the same order: the shift is common to the *live* logits and the dead
    ones are pinned to zero share.
    """
    specs = _sweep_specs(n=5)
    cfg, env = _env("global")
    obs = _warm(env)
    agent = _agent(cfg, env)
    base_state = env.build_path_state(obs, 2000.0)

    for dead in ([0], [2, 5], [1, 3, 4]):
        splits = []
        for spec in specs:
            state = PathState(
                glob=base_state.glob.copy(),
                paths=base_state.paths.copy(),
                mask=base_state.mask.copy(),
            )
            state.glob[-INTENT_DIM:] = spec.features()
            state.mask[dead] = 0.0
            state.paths[dead, 5] = 0.0  # column 5 is the liveness flag
            split, _ = agent.select(state, deterministic=True)
            splits.append(np.asarray(split, dtype=np.float64))
        assert split_divergence(splits) < 1e-2
        for s in splits:
            assert np.allclose(s[dead], 0.0)
            assert s.sum() == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# T1, part 4: per-path conditioning gives a first-order channel
# --------------------------------------------------------------------------- #


def test_perpath_intent_reaches_the_rows_and_moves_the_split():
    """The arm that can actually work.

    Note what is *not* asserted: that the untrained per-path arm diverges more
    than the untrained global arm. At random initialization both are ~1e-4 and
    the ordering is seed noise — the architectural difference is a difference in
    *representable* functions, which only shows up once the policy is trained.
    The trained magnitudes are the measured quantity, produced by
    ``scripts/intent_probe.py`` over on-distribution states (W2 §4.2).
    """
    splits, _globs, rows, _env_ = _splits_over_intents(
        "perpath", _sweep_specs(), freeze_context=True
    )
    row_span = float(np.max(np.abs(np.asarray(rows) - rows[0])))
    assert row_span > 0.1, "intent did not reach the per-path rows"
    assert split_divergence(splits) > CANCELLATION_TOL


def test_named_profiles_alone_already_separate_under_perpath():
    """The exact ``K = 3`` setting of the §4.2 divergence metric, on the separable
    scorer where the contrast is exact rather than seed-dependent."""
    torch.manual_seed(0)
    anchors = _anchors()
    _cfg, env = _env("perpath")
    obs = _warm(env)
    state = env.build_path_state(obs, 2000.0)
    scorer = _SeparableScorer(env.path_global_dim, env.path_feat_dim)
    agent = PathAgent(obs_dim=1, num_paths=env.num_paths, arch="flat")

    gl = _sep_splits(scorer, agent, state, anchors, where="global")
    pp = _sep_splits(scorer, agent, state, anchors, where="perpath")
    assert split_divergence(gl) < CANCELLATION_TOL
    assert split_divergence(pp) > 1e-4


# --------------------------------------------------------------------------- #
# The observation contract (W1 Variant A)
# --------------------------------------------------------------------------- #


def test_none_conditioning_is_byte_identical_to_the_legacy_contract():
    """`conditioning: none` must not perturb a single dimension or value.

    This is what keeps D2b's matched-budget specialists (``runs/prof2-*``) a valid
    baseline for the conditioned policy — Variant A's entire reason for existing.
    """
    cfg, env = _env("none")
    assert env.app_obs_dim == 5
    assert env.path_global_dim == 4
    assert env.path_feat_dim == 6
    assert env.path_obs_dim == 4 + 5 * env.num_paths

    state = env.build_path_state()
    assert state.glob.shape == (4,)
    assert state.paths.shape == (env.num_paths, 6)
    assert env.build_app_obs().shape == (5,)

    # No intent features are appended anywhere, at any intent. (The rows still
    # rescale with `latency_norm_ms` — that is the pre-W1 `--profile` behaviour,
    # deliberately unchanged, and is exactly the Variant A leak documented above.)
    for spec in _anchors():
        env.set_intent(spec)
        assert env.build_path_state().paths.shape == (env.num_paths, 6)
        assert env.build_path_state().glob.shape == (4,)
        assert env.build_app_obs().shape == (5,)

    # With the *same* normalizers, an intent change is fully inert on the
    # observation: only the reward weights move.
    before = env.build_path_state().paths.copy()
    relaxed = IntentSpec(
        weights=QoEWeights(**{**env.weights.to_dict(), "b_latency": 0.9}),
        deadline_ms=env.deadline_ms,
        name="same-norms",
    )
    env.set_intent(relaxed)
    assert np.array_equal(env.build_path_state().paths, before)
    assert env.weights.b_latency == 0.9


@pytest.mark.parametrize(
    "mode,expect_glob,expect_row",
    [("none", 0, 0), ("global", INTENT_DIM, 0), ("perpath", INTENT_DIM, INTENT_DIM)],
)
def test_conditioning_widths(mode, expect_glob, expect_row):
    _cfg, env = _env(mode)
    assert env.path_global_dim == 4 + expect_glob
    assert env.path_feat_dim == 6 + expect_row
    assert env.app_obs_dim == 5 + expect_glob
    assert env.path_obs_dim == (4 + expect_glob) + (5 + expect_row) * env.num_paths
    state = env.build_path_state()
    assert state.glob.shape == (env.path_global_dim,)
    assert state.paths.shape == (env.num_paths, env.path_feat_dim)


def test_intent_is_broadcast_identically_to_every_path_row():
    """Broadcast, never learned per path — the scalability property the thesis
    leans on (parameter count independent of the path count)."""
    _cfg, env = _env("perpath")
    env.set_intent(_anchors()[1])
    rows = env.build_path_state().paths
    tail = rows[:, -INTENT_DIM:]
    assert np.allclose(tail, tail[0])
    assert np.allclose(tail[0], env.intent_features)


def test_intent_features_disclose_the_normalizer_variant_a():
    """The Variant A confound fix: the latency normalizer is *in* the vector.

    ``build_path_state`` divides sRTT by ``latency_norm_ms``, which is itself
    per-profile — so the same 90 ms presents as 0.45 to `interactive` and 0.11 to
    `passive`. Handing the divisor to the network lets it recover the raw
    quantity as ``normalized x norm`` instead of confusing "high latency" with
    "relaxed role".
    """
    inter, presenter, passive = _anchors()
    assert inter.weights.latency_norm_ms == 200.0
    assert passive.weights.latency_norm_ms == 800.0

    f = inter.features()
    assert f.shape == (INTENT_DIM,)
    assert f[0] == pytest.approx(0.25)          # b_latency
    assert f[1] == pytest.approx(0.25)          # c_jitter
    assert f[2] == pytest.approx(1.0)           # d_loss / 2
    assert f[3] == pytest.approx(180.0 / 800.0)  # deadline
    assert f[4] == pytest.approx(0.25)          # latency_norm / 800

    # The three profiles must be distinguishable, and every component in a sane
    # range comparable to the [0, 1] path features.
    feats = np.array([s.features() for s in (inter, presenter, passive)])
    assert len({tuple(np.round(x, 6)) for x in feats}) == 3
    assert feats.min() >= 0.0 and feats.max() <= 1.0

    # The deadline axis is what makes W3's interpolation continuous & monotone.
    assert feats[0, 3] < feats[1, 3] < feats[2, 3]


def test_anchors_inherit_scenario_keys_no_profile_sets():
    """An anchor must equal what ``--profile <name>`` produces, e_util included.

    If it did not, a randomized-intent run would silently train against a
    different reward than the specialists it is compared against.
    """
    cfg = load_config("configs/dynamic_intent.yaml")
    for anchor in cfg.intent.anchors:
        ref = load_config("configs/dynamic_intent.yaml", profile=anchor.name)
        assert anchor.weights.to_dict() == ref.weights.to_dict()
        assert anchor.deadline_ms == ref.deadline_ms
        assert anchor.weights.e_util == 0.25  # from the scenario, not the profile


# --------------------------------------------------------------------------- #
# Intent sampling (W1 §3.4)
# --------------------------------------------------------------------------- #


def test_schedule_is_stratified_and_reproducible():
    anchors = _anchors()
    rng = lambda: np.random.default_rng(1234)  # noqa: E731
    sched = stratified_intent_schedule(99, anchors, rng(), anchor_frac=1.0)
    names = [s.name for s in sched]
    # anchor_frac=1.0 => every episode sits exactly on an anchor, equally often.
    assert {n for n in names} == set(_PROFILES)
    for p in _PROFILES:
        assert names.count(p) == 33
    # Same seed, same schedule.
    assert [s.name for s in stratified_intent_schedule(99, anchors, rng(), anchor_frac=1.0)] == names


def test_continuous_schedule_covers_the_interior_without_losing_balance():
    anchors = _anchors()
    sched = stratified_intent_schedule(
        300, anchors, np.random.default_rng(7), anchor_frac=0.5, continuous=True
    )
    exact = [s for s in sched if s.name in _PROFILES]
    interior = [s for s in sched if s.name not in _PROFILES]
    assert 0.35 < len(exact) / len(sched) < 0.65
    assert interior, "continuous schedule produced no interior points"

    # Interior points are genuinely interior: strictly between the extreme
    # deadlines, and never coincident with a named profile's feature vector.
    named = [tuple(np.round(a.features(), 9)) for a in anchors]
    for s in interior:
        assert 180.0 <= s.deadline_ms <= 800.0
        assert tuple(np.round(s.features(), 9)) not in named

    # Balance survives: each anchor still dominates ~1/3 of the episodes (an
    # interior point is capped at lambda <= 0.5, so it stays nearest its anchor).
    deadlines = np.array([s.deadline_ms for s in sched])
    nearest = np.argmin(
        np.abs(deadlines[:, None] - np.array([a.deadline_ms for a in anchors])[None, :]),
        axis=1,
    )
    counts = np.bincount(nearest, minlength=3) / len(sched)
    assert counts.min() > 0.2, f"stratification dissolved: {counts}"


def test_lerp_endpoints_and_monotonicity():
    a, _p, q = _anchors()
    assert lerp_intent(a, q, 0.0).features() == pytest.approx(a.features())
    assert lerp_intent(a, q, 1.0).features() == pytest.approx(q.features())
    mid = lerp_intent(a, q, 0.5)
    assert mid.deadline_ms == pytest.approx((180.0 + 800.0) / 2)
    # Monotone along the segment on every component that differs between ends.
    lams = np.linspace(0, 1, 11)
    feats = np.array([lerp_intent(a, q, l).features() for l in lams])
    for j in range(INTENT_DIM):
        d = np.diff(feats[:, j])
        assert np.all(d >= -1e-7) or np.all(d <= 1e-7)


def test_intent_features_match_the_env_the_policy_sees():
    """A guard against the two paths (spec -> features, env -> observation)
    drifting apart, which would silently condition the policy on stale weights."""
    _cfg, env = _env("perpath")
    for spec in _sweep_specs(n=4):
        env.set_intent(spec)
        assert env.intent_features == pytest.approx(spec.features())
        assert env.intent_features == pytest.approx(
            intent_features(env.weights, env.deadline_ms)
        )
        assert env.build_path_state().glob[-INTENT_DIM:] == pytest.approx(spec.features())
        assert env.build_app_obs()[-INTENT_DIM:] == pytest.approx(spec.features())


def test_set_intent_retargets_the_reward_and_the_mock_deadline():
    """An intent change is an input flip, not a policy swap — and it must move the
    *objective* too, or the conditioned policy would be told one thing and graded
    on another."""
    _cfg, env = _env("perpath")
    inter, _p, passive = _anchors()

    env.set_intent(inter)
    assert env.weights.b_latency == 0.25
    assert env.deadline_ms == 180.0
    assert env.dp.config.deadline_ms == 180.0

    env.set_intent(passive)
    assert env.weights.b_latency == 0.1
    assert env.deadline_ms == 800.0
    assert env.dp.config.deadline_ms == 800.0  # pushed into the mock data plane
    assert env.intent.to_dict()["weights"] == passive.weights.to_dict()


# --------------------------------------------------------------------------- #
# divergence metric
# --------------------------------------------------------------------------- #


def test_split_divergence_bounds():
    n = 4
    even = np.full(n, 1.0 / n)
    assert split_divergence([even, even, even]) == 0.0
    assert split_divergence([even]) == 0.0
    # Two disjoint one-hot splits => maximal TV distance of 1.
    a, b = np.eye(n)[0], np.eye(n)[1]
    assert split_divergence([a, b]) == pytest.approx(1.0)
    # Bounded in [0, 1] for arbitrary simplex points.
    rng = np.random.default_rng(3)
    for _ in range(20):
        sp = [rng.dirichlet(np.ones(n)) for _ in range(3)]
        assert 0.0 <= split_divergence(sp) <= 1.0


def test_randomize_without_conditioning_is_rejected():
    """Randomizing the objective without telling the policy which one it is
    serving trains a single compromise policy — a silently wrong experiment."""
    from src.train.hierarchical_train import run_training

    cfg = load_config("configs/dynamic_intent.yaml")
    cfg.intent.conditioning = "none"
    with pytest.raises(ValueError, match="intent.randomize requires"):
        run_training(cfg, backend="mock", episodes=1, out_dir="/tmp/should-not-exist")


def test_randomize_is_rejected_on_ns3():
    """The NS-3 body fixes deadlineMs at process start, so a per-episode intent
    would desynchronize the scenario from the objective being scored."""
    from src.train.hierarchical_train import run_training

    cfg = load_config("configs/dynamic_intent.yaml")
    with pytest.raises(ValueError, match="mock-only"):
        run_training(cfg, backend="ns3", episodes=1, out_dir="/tmp/should-not-exist")
