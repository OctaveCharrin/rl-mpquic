# Project Map — `rl-mpquic`

A bird's-eye inventory of **everything in this repository**: what each file/folder
is and why it exists. For the *how it works* narrative see `docs/ARCHITECTURE.md`;
for working conventions see `CLAUDE.md`.

## Mental model (read this first)

The system is a **"brain" (Python) driving a "body" (network simulator)**:

- **Body** — a packet-level network + video source. Two interchangeable
  implementations behind one interface: a pure-Python **mock** (fast, for
  iteration/tests) and an **NS-3 C++** scenario (realistic, via the `ns3-ai`
  shared-memory bridge).
- **Brain** — two cooperating **SAC** reinforcement-learning agents on two
  timescales: the **App agent** sets the encoder **bitrate** (every ~1 s) and the
  **Path agent** sets the per-path **traffic split** (every video frame ~33 ms).
- **Glue** — an observation/reward layer translates raw transport state into agent
  inputs and a QoE reward.

Data flow each frame: `body → FrameObs → observation builders → agents → actions
(bitrate, split) → body → FrameResult → reward`.

Layering (top = closest to the learning logic):
`src/rl` (agents) → `src/train` (loop/config/eval) → `src/ns3env` (env + reward) →
`ns3/` (C++ body) — with `configs/` parameterizing all of it.

---

## Repository root

- **`README.md`** — public-facing intro: the two-agent idea, the observation/action
  table, and a quickstart.
- **`CLAUDE.md`** — the canonical developer guide: where logic lives, the
  two-timescale contract, the mock↔C++ parity rules, the dev loop, and gotchas.
  Authoritative for conventions.
- **`OVERVIEW.md`** — *this file*: the whole-repo inventory.
- **`train.py`** — thin CLI entry point to launch training (`--config`, `--profile`,
  `--backend`, `--episodes`, `--resume`, …). Delegates to `src/train/hierarchical_train.py`.
- **`evaluate.py`** — thin CLI entry point to evaluate a trained model against
  baselines/ablations. Delegates to `src/train/evaluate.py`.
- **`pyproject.toml`** — package metadata and dependencies (numpy, torch, pyyaml,
  psutil). Pins Python `>=3.12,<3.13` to match the `ns3-ai` pybind ABI.
- **`uv.lock`** — fully resolved dependency lockfile for the `uv` package manager.
- **`.python-version`** — pins the interpreter to `3.12` (required by the NS-3 `.so`).
- **`.gitignore`** — excludes the venv, caches, built `.so`, and all training output
  (`runs*/`, `*.pth`, `*.log`).

---

## `src/` — the Python "brain" and glue

Package markers: **`src/__init__.py`**, **`src/ns3env/__init__.py`**,
**`src/rl/__init__.py`**, **`src/train/__init__.py`** — mark the directories as
importable packages (the last two carry a one-line package docstring).

### `src/ns3env/` — environment, observations, reward (the "translation" layer)

- **`dataplane.py`** — the heart of the body interface. Defines the `DataPlane` ABC
  and the shared `FrameObs`/`FrameResult` types (mirroring the C++ structs), plus
  the two backends: `MockRealtimeDataPlane` (pure-Python, trace-driven) and
  `Ns3DataPlane` (the shared-memory bridge to C++). Also holds `MockRealtimeConfig`,
  `Ns3Config`, `DynamicsConfig` (churn/regime/burst/correlated-failure dynamics) and
  `DynamicsRandomization` (per-episode domain randomization).
- **`realtime_env.py`** — `HierarchicalRealtimeEnv`: builds the agent observations
  (`build_app_obs`, the flat `build_path_obs`, and the structured `build_path_state`
  with `glob`/`paths`/`mask`), runs `step`, and accumulates the App-agent reward over
  its decision window. No torch.
- **`qoe.py`** — the reward math: `QoEWeights` (coefficients + normalizers),
  `compute_qoe_reward` (App), `compute_path_reward` (Path), the `vmaf_for_kbps` log
  quality curve, and `qoe_components` (unweighted logging for calibration).
- **`video_source.py`** — the WebRTC-like frame-size model (`VideoSourceConfig`,
  `frame_bytes`): bitrate → per-frame byte size with I-frame bursts and jitter.
  Mirrors `RealtimeController::GenerateFrame` in the C++ body.
- **`g1070.py`** — the **ITU-T G.1070** opinion-model QoE **oracle** (video quality
  `Vq` + multimedia-integration delay term). Used **only to calibrate** the reward
  weights, never in the live reward path. Includes a dormant learned-surrogate
  jitter composite.
- **`learned_vmaf.py`** — adapter that loads the learned WebRTC QoS→VMAF surrogate and
  exposes it as a `vmaf_fn` the reward can plug in (an alternative quality model to
  the default log curve).
- **`qos_vmaf_reward.py`** — the vendored, numpy-only multilinear-interpolant model
  (`QoSVmafReward`) backing `learned_vmaf.py`. Self-contained; no external deps.
- **`reward_model.npz`** — the shipped weights (a small measured grid) for the above
  surrogate. *(The shipped grid is degenerate on delay/jitter — see `g1070.py`.)*

### `src/rl/` — the reinforcement-learning agents

- **`sac_agent.py`** — the generic Soft Actor-Critic: `GaussianPolicy`, twin
  `QNetwork` (with the optional, *parked* **PopArt** return-scaling head), `SACConfig`
  (all hyperparameters + the DroQ/PER/PopArt knobs), and `SACAgent`. Operates in a
  normalized `[-1,1]` action space. `load_critic_state_dict` translates a checkpoint
  across the PopArt on/off boundary (folding or injecting the running stats) so
  checkpoints stay mutually loadable whatever the flag says.
- **`scoring_sac_agent.py`** — the permutation-equivariant SAC for a *variable* path
  set: `ScoringGaussianPolicy`, the DeepSets `ScoringQNetwork`, the `_MaskedSAB`
  Set-Transformer attention block, `ScoringSACAgent` (masked-mean pool), and
  `ScoringAttnSACAgent` (attention pool). Handles churn/masking.
- **`app_agent.py`** — `AppAgent`: thin wrapper over `SACAgent` mapping the 1-D
  normalized action to a target bitrate (`to_kbps`).
- **`path_agent.py`** — `PathAgent`: wrapper that dispatches on `arch`
  (`flat` | `scoring` | `scoring_attn`) and maps the raw action to a softmax traffic
  split over the active paths.
- **`replay_buffer.py`** — the off-policy replay buffers: `ReplayBuffer` and the
  sum-tree `PrioritizedReplayBuffer` (flat), plus `StructuredReplayBuffer` and
  `PrioritizedStructuredReplayBuffer` (for the scoring agent's structured state).
  Support save/load for `--resume`.

### `src/train/` — orchestration

- **`config.py`** — loads a YAML into typed `ExperimentConfig`/`SACConfig`/… objects,
  builds the mock or NS-3 dataplane, parses the `dynamics:` block and the `profile:`
  selector, and threads `deadline_ms`/reward weights through. The single place YAML
  becomes runtime objects.
- **`hierarchical_train.py`** — the dual-cadence **training loop** (`run_training`,
  `_run_episode`): runs the Path agent every frame and the App agent every window,
  credits the windowed App reward, checkpoints each episode, supports `--resume`
  (+ buffer persistence), and applies per-episode domain randomization.
- **`evaluate.py`** — `run_evaluation`: rolls out the learned policies and the
  **baselines** (`even`, `single`, `proportional`, `random`, `webrtc` GCC) and the
  **ablations** (`app_only`, `path_only_gcc`), collecting metrics, per-frame traces,
  and the `qoe_components` dump used for calibration.

---

## `ns3/` — the NS-3 C++ "body" (vendored, symlinked into the NS-3 tree)

- **`realtime_mpquic.h`** — the shared-memory **wire format**: `EnvStruct` (C++→Python
  observation) and `ActStruct` (Python→C++ action). Included by both the scenario and
  the binding so the layout is identical on both sides.
- **`realtime_mpquic.cc`** — the NS-3 scenario: topology, per-frame frame generation +
  split, transport-state reporting, and the C++ mirror of the mock's dynamics
  (churn/regime/burst/correlated failures). Deliberately **thin** — no RL logic.
- **`realtime_mpquic_py.cc`** — the pybind11 binding exposing the two structs to
  Python (imported by `Ns3DataPlane`).
- **`CMakeLists.txt`** — build registration so the `ns3-ai` build system compiles the
  example (`ns3ai_realtime_mpquic`).

---

## `configs/` — experiment definitions (YAML)

- **`default.yaml`** — the base scenario: static 3-path topology, `flat` path agent,
  provisional reward weights. The simplest runnable config.
- **`calibrated.yaml`** — `default.yaml` with **G.1070-calibrated** reward weights
  (loss weighted up, delay down). For A/B against the provisional reward.
- **`dynamic.yaml`** — the **headline** scenario: 6-path non-stationary network
  (churn/regime/burst/correlated failures), the `scoring` path agent, and the DroQ +
  PER sample-efficiency recipe.
- **`dynamic_dr.yaml`** — `dynamic.yaml` + per-episode **domain randomization** of the
  dynamics.
- **`dynamic_attn.yaml`** — `dynamic.yaml` with the **`scoring_attn`** attention-pool
  critic.
- **`dynamic_plain.yaml`** — `dynamic.yaml` with the Tier-1 knobs **off** (`UTD 1`, no
  critic LayerNorm, no PER): the control arm for the DroQ/PER ablation. Differs from
  `dynamic.yaml` in exactly three `sac:` keys, guarded by a test in
  `tests/test_critic_layernorm.py`.
- **`dynamic_popart.yaml`** — `dynamic.yaml` + **PopArt** return scaling. *Parked
  optional exploration — implemented but never cleanly run; see `ROADMAP.md` 4.2.*
- **`four_path.yaml`** — a 4-path static variant (an intermediate scenario).
- **`smoke.yaml`** — 2 episodes × 4 s; the end-to-end Python⇄shm⇄NS-3 bridge check
  run as preflight in `RUNBOOK.md` Step 0.
- **`profiles/`** — role/use-case reward+deadline bundles, selected via `profile:` or
  `--profile` (deep-merged over a base config):
  - **`interactive.yaml`** — two-way conversational video (most delay-sensitive).
  - **`presenter.yaml`** — one-way screen-share (delay relaxed, loss still dominant).
  - **`passive.yaml`** — low-priority view-only stream (delay/loss both relaxed).

---

## `scripts/` — tooling (run directly, not imported)

- **`ab_eval.py`** — the multi-seed **A/B "ruler"**: wraps evaluation over a
  (training-checkpoint × evaluation-seed) grid, aggregates metrics with confidence
  intervals, reports the per-training-seed spread (`trainSD`), checks ranking stability
  per cell, and supports a **paired** before/after compare (`--app-b/--path-b`). The
  judge for every experiment — pass one checkpoint per training seed.
- **`calibrate_reward.py`** — fits the reward weights `(b, d)` (with `c` pinned) by
  correlating the linear reward against the **G.1070** MOS oracle over a corpus; writes
  a report + a ready-to-paste `reward:` block. Non-destructive.
- **`parity_check.py`** — the mock↔NS-3 **parity guard**: runs the same neutral policy
  through both backends and asserts matching loss regimes (catches drift between the
  two bodies).
- **`install_ns3_example.sh`** — wires the vendored `ns3/` scenario into an NS-3 tree
  (symlink + registration) and builds it.
- **`wedge_repro.py`** — a diagnostic that reproduces the historical TCP "episode-wedge"
  bug without the RL agents (neutral policy + churn logging).

---

## `tests/` — the pytest suite (mock-only, no NS-3 required)

- **`test_qoe.py`** — the VMAF curve and QoE reward shaping/bounds.
- **`test_g1070.py`** — the G.1070 oracle (monotonicity, bounds, dormant composite).
- **`test_calibrate.py`** — the calibration script (corpus, fit constraints, config).
- **`test_profiles.py`** — the role profiles and the `profile:` selector / merge.
- **`test_mock_dataplane.py`** — the trace-driven mock body (shapes, determinism, queueing).
- **`test_dynamics.py`** — the non-stationary dynamics (churn/regime/burst/corr).
- **`test_domain_randomization.py`** — per-episode domain randomization (Phase 4.1).
- **`test_env_and_train.py`** — observation/reward wiring + a mock end-to-end training smoke.
- **`test_sac_agent.py`** — the SAC agent and App/Path wrappers (shapes, simplex).
- **`test_scoring_agent.py`** — the scoring agent + structured buffer (permutation invariance).
- **`test_scoring_attn.py`** — the Set-Transformer attention-pool critic (Phase 4.4).
- **`test_critic_layernorm.py`** — the DroQ critic LayerNorm/UTD knobs + flags-off parity (P1),
  and that `dynamic_plain.yaml` stays a clean control arm for the ablation.
- **`test_ab_eval.py`** — the A/B harness statistics: paired per-cell delta, per-cell
  ranking stability (catches a diverged training seed), checkpoint-list validation.
- **`test_per.py`** — Prioritized Experience Replay buffers + integration (P2).
- **`test_popart.py`** — PopArt return scaling + flags-off parity (Phase 4.2).
- **`test_buffer_persistence.py`** — replay-buffer save/restore across `--resume` (P3).

---

## `docs/` — design documentation

Eleven files, each canonical for exactly one thing. If two of them disagree, the one
named here for that topic wins.

| File | Canonical for |
|---|---|
| **`RESULTS.md`** | **The evidence ledger** — every measured number, with the artifact it came from, plus what each claim does and does not support (§8) and the experiment queue (§9). Read before quoting any result. |
| **`THESIS_BRIEF.md`** | **Why any of this matters** — how the repo maps onto the thesis's Chapter 5, the three claims that chapter must license, the work items (W1–W5) that would license them, and the priority order that follows. Canonical when `RUNBOOK.md`'s evidence-per-hour ordering and the thesis's needs disagree. |
| **`RUNBOOK.md`** | **The ordered commands** for the outstanding experiments (D2b → D3 → D6 → D4 → D5), with measured wall-clock and per-backend concurrency rules. Its appendix preserves the completed 2026-07 batch that `RESULTS.md` §1 cites as provenance. |
| **`ARCHITECTURE.md`** | **The system document** — rationale *and* implementation spec: topology, bridge, observations, rewards, agents, training loop, exact shapes/constants/file map. (Absorbed the former `IMPLEMENTATION.md`.) |
| **`REWARD_TUNING.md`** | Why the reward coefficients are what they are, the calibration protocol (§5), and the role-profile design (§7). |
| **`RL_AGENT_DESIGN.md`** | Why the agent architecture is what it is, plus the prioritized improvement tiers with done-markers. |
| **`ROADMAP.md`** | The sequenced plan across Phases 0–6 and what order to do it in. |
| **`EXPERIMENTS.md`** | The *space* of runnable experiments — the axes, the config preset matrix, the baselines/ablations catalogue. |
| **`TUNING_DYNAMICS.md`** | How to move the network along the axis where the Path agent starts to matter. |
| **`SLIDES.md`** | A Marp deck for the lab. **Frozen at 2026-07-10** — its numbers predate `RESULTS.md` and its figure links are dead; kept as a historical artifact, not a current summary. |

The ITU-T G.1070 standard PDF, the reference behind `src/ns3env/g1070.py`, is *not*
vendored here — it is copyrighted. Obtain it from the ITU if you need the source
tables; the coefficients actually used are transcribed in `g1070.py`.

---

## `evaluation/` — figure generation

- **`generate_figures.py`** — renders an exhaustive comparison figure set (PNG) from an
  `evaluation_results.json` produced by `evaluate.py`.
- **`README.md`** — how to evaluate the controller vs. baselines and produce the figures.

---

## Generated / environment (not source; git-ignored)

- **`runs/`, `runs.old/`** — training and evaluation outputs: checkpoints (`app.pth`,
  `path.pth`), replay buffers, stats manifests, and `ab_summary.{json,csv}`.
- **`.venv/`** — the `uv`-managed virtual environment (Python 3.12).
- **`.pytest_cache/`** — pytest's cache.
- **`.claude/`** — local Claude Code project settings.
- **`.git/`** — the git repository.

---

## Quick "where do I look for…?"

| I want to… | Go to |
|---|---|
| Change the reward math | `src/ns3env/qoe.py` |
| Change what the agent observes | `src/ns3env/realtime_env.py` |
| Change the network model (mock) | `src/ns3env/dataplane.py` |
| Change the NS-3 body | `ns3/*.cc` (then `scripts/install_ns3_example.sh`) |
| Change the SAC algorithm | `src/rl/sac_agent.py` / `scoring_sac_agent.py` |
| Change the training loop | `src/train/hierarchical_train.py` |
| Add/adjust a scenario | `configs/*.yaml` |
| Judge whether a change helped | `scripts/ab_eval.py` (one checkpoint per training seed) |
| Calibrate reward weights | `scripts/calibrate_reward.py` + `src/ns3env/g1070.py` |
| Know what a change *did* help, historically | `docs/RESULTS.md` |
| Find the next thing worth doing | `docs/RESULTS.md` §9, `docs/ROADMAP.md` |
| Actually run it | `docs/RUNBOOK.md` |
| Understand the *why* | `docs/ARCHITECTURE.md`, `docs/RL_AGENT_DESIGN.md`, `docs/REWARD_TUNING.md` |
