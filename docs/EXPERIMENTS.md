# Experiment Overview — what can be trained, and how

A map of the **experiment space**: the agent architectures, the environments, the
reward configurations, and the training/evaluation pipelines — so you can see the
full range of what this project can explore. Companion to `OVERVIEW.md` (the file
inventory) and the design docs in `docs/`.

This file is the *space*; **`docs/RESULTS.md` is the record of which points in it
have actually been visited, and what they scored.** Several composable knobs below
are implemented but never measured — `RESULTS.md` §8 says which.

## How to read this

Every experiment is a point in a product space:

```
experiment = environment  ×  reward  ×  agent-architecture  ×  learning-knobs  ×  pipeline
```

A **config file** (`configs/*.yaml`) fixes a point in that space; the **CLIs**
(`train.py`, `evaluate.py`, `scripts/*`) let you sweep individual axes. Almost all
learning knobs are **off by default and independently composable**, so the space is
large — the shipped configs are curated presets, not the only possibilities.

---

## 1. The exploration axes (at a glance)

| Axis | Options | Where set |
|---|---|---|
| **Backend (body)** | `mock` (pure-Python) · `ns3` (C++ simulator) | `--backend` |
| **Topology** | 3-path static · 4-path static · 6-path dynamic (or any `paths:` list) | `topology.paths` |
| **Network dynamics** | off · churn · regime · burst · correlated-failure (any subset) | `dynamics:` block |
| **Domain randomization** | off · per-episode resampling of dynamics | `dynamics.randomize:` |
| **Transport (ns3 only)** | `tcp` · `udp` | `--ns3-transport` / `run.transport` |
| **Reward quality model** | log-VMAF curve · learned QoS→VMAF surrogate · (G.1070 = calibration only) | `reward.use_learned_vmaf`, `--learned-vmaf` |
| **Reward weights** | provisional · G.1070-calibrated · per-role profile | `reward:` / `configs/calibrated.yaml` / `--profile` |
| **App agent** | one architecture (SAC, 1-D bitrate) | fixed |
| **Path agent architecture** | `flat` · `scoring` · `scoring_attn` | `run.path_arch` |
| **Sample-efficiency (DroQ)** | critic LayerNorm + higher UTD | `sac.critic_layernorm`, `sac.updates_per_step` |
| **Replay prioritization (PER)** | uniform · prioritized | `sac.prioritized` |
| **Return scaling (PopArt)** *(parked)* | off · on | `sac.popart` |
| **Entropy temperature** | auto-tuned · fixed | `sac.auto_entropy` |
| **Run length / seeds** | episodes, seed, resume, buffer persistence | `--episodes/--seed/--resume/--persist-buffer` |

---

## 2. Models & architectures (what learns)

The controller is **hierarchical**: two SAC agents on two timescales. The App agent
has a single architecture; the **Path agent** is where architectural exploration lives.

### 2.1 App agent (fixed)
- **`AppAgent`** (`src/rl/app_agent.py`) — SAC with a **1-D** action mapped to a target
  encoder bitrate `[min_kbps, max_kbps]`. Acts every `app_period_s` (~1 s). Rewarded on
  the QoE accumulated over its decision window. No architectural variants.

### 2.2 Path agent architectures (`run.path_arch`)
| `path_arch` | Class | What it is | Handles | Checkpoint tag |
|---|---|---|---|---|
| **`flat`** *(default)* | `SACAgent` | Fixed-dim MLP; `N`-D action softmaxed into a split | fixed path count | *(none → "flat")* |
| **`scoring`** | `ScoringSACAgent` | Permutation-equivariant DeepSets (shared per-path encoder + masked-softmax split + masked-mean critic) | **variable/changing** path set (churn) | `"scoring"` |
| **`scoring_attn`** | `ScoringAttnSACAgent` | `scoring` + a masked **Set-Transformer** self-attention block before pooling | variable path set **+ inter-path structure** (correlated failures) | `"scoring_attn"` |

Checkpoints are **self-describing** (the arch is stored in the state dict), so
`evaluate.py`/`--resume` auto-select the right architecture. Old `flat`/`scoring`
checkpoints keep loading unchanged.

### 2.3 SAC learning variants (composable knobs, same agents)
These are algorithmic options layered on the SAC core (`src/rl/sac_agent.py`,
`scoring_sac_agent.py`). All **off by default → byte-identical to plain SAC**.

| Knob | Config key | Purpose |
|---|---|---|
| **Baseline SAC** | — | Twin critics, Polyak targets, tanh-Gaussian actor, normalized actions |
| **Auto entropy** | `sac.auto_entropy` *(on by default)* | Self-tunes the exploration temperature |
| **DroQ recipe** | `sac.critic_layernorm` (+ `critic_dropout`) with high `sac.updates_per_step` | Critic normalization enabling a high update-to-data ratio → sample efficiency |
| **Prioritized Experience Replay (PER)** | `sac.prioritized` (+ `per_alpha/per_beta0/per_beta_steps`) | Focus learning on rare events (churn/regime/corr) |
| **PopArt return scaling** *(parked)* | `sac.popart` (+ `popart_beta`) | Normalize critic targets so App (windowed) & Path (per-frame) reward magnitudes coexist. Optional exploration, never cleanly run — see `ROADMAP.md` 4.2 |
| **Buffer persistence** | `--persist-buffer` | Save/restore replay buffers across `--resume` (warm resume) |

---

## 3. Environments (what the agents act in)

### 3.1 Backends (bodies)
- **`mock`** — pure-Python, trace-driven analytical queue (`MockRealtimeDataPlane`).
  Fast, deterministic per seed, no build. All dynamics + domain randomization live here.
- **`ns3`** — the C++ NS-3 scenario over the `ns3-ai` shared-memory bridge. Realistic
  transport; mirrors the mock's dynamics. Requires a built NS-3 tree
  (`scripts/install_ns3_example.sh`). Adds the **transport** axis (`tcp`/`udp`).

The two backends share the observation/reward contract, so a policy trains on one and
evaluates on the other; `scripts/parity_check.py` guards that they stay behaviorally matched.

### 3.2 Topologies
- **3-path static** (`default.yaml`, `calibrated.yaml`) — asymmetric wired/Wi-Fi/LTE-like.
- **4-path static** (`four_path.yaml`) — intermediate scenario.
- **6-path non-stationary** (`dynamic*.yaml`) — the headline; none individually sufficient.
- Any `topology.paths` list works on both backends.

### 3.3 Network dynamics (`dynamics:` block, mock-mirrored in C++)
Each mechanism is an independent toggle; combine any subset:
- **churn** — paths appear/disappear (variable active count; bytes to a dead path are lost).
- **regime** — abrupt best-path swaps (piecewise-constant capacity multipliers).
- **burst** — transient per-path congestion collapses.
- **correlated failure** — `corr_groups` that degrade together (shared bottleneck).
- **domain randomization** (`dynamics.randomize:`) — resample the hazard rates/intensities
  **per episode** (seeded), training robustness to a *distribution* of networks. Mock-only.

Off by default → the network is a static seasonal-capacity model (legacy behavior).

---

## 4. Reward configurations (what "good" means)

- **Quality model** — default **log-VMAF curve** (bitrate→quality), or the **learned
  WebRTC QoS→VMAF surrogate** (`reward.use_learned_vmaf` / `--learned-vmaf`), plus an
  optional delivered-bitrate **utilization** term (`reward.e_util`, used in `dynamic.yaml`).
- **Weights** — `a·VMAF − b·latency − c·jitter − d·loss`:
  - **provisional** `b=c=0.5, d=1.0` (`default.yaml`, `dynamic*.yaml`).
  - **G.1070-calibrated** `b=c=0.25, d=2.0` (`calibrated.yaml`) — fit by
    `scripts/calibrate_reward.py` against the `g1070.py` oracle.
- **Role profiles** (`--profile` / `profile:` key) — reward + `deadline_ms` bundles keyed
  on flow use-case: **`interactive`** (delay-strict), **`presenter`** (delay-relaxed,
  loss-strict), **`passive`** (delay/loss both relaxed). See `configs/profiles/`.

---

## 5. Ready-made configs (the preset matrix)

| Config | Backend focus | Topology | Dynamics | Path arch | Reward | SAC recipe | Purpose |
|---|---|---|---|---|---|---|---|
| **`default.yaml`** | mock/ns3 | 3-path static | off | `flat` | provisional | plain (UTD 1) | The simplest baseline scenario |
| **`calibrated.yaml`** | mock/ns3 | 3-path static | off | `flat` | **G.1070-calibrated** | plain | A/B the calibrated reward vs provisional |
| **`four_path.yaml`** | mock/ns3 | 4-path static | off | `flat` | provisional | plain | Intermediate static scenario |
| **`dynamic.yaml`** | mock/ns3 | 6-path | churn+regime+burst+corr | `scoring` | provisional + `e_util` | **DroQ + PER** (UTD 2) | The headline non-stationary scenario |
| **`dynamic_plain.yaml`** | mock/ns3 | 6-path | full | `scoring` | provisional + `e_util` | **plain SAC** (UTD 1, no LN, no PER) | The flags-off **control arm** for the DroQ/PER ablation (1.3). Differs from `dynamic.yaml` in exactly three `sac:` keys — guarded by a test |
| **`dynamic_dr.yaml`** | mock | 6-path | + **domain randomization** | `scoring` | provisional + `e_util` | DroQ + PER | Robustness to a family of networks (4.1) — *measured negative* |
| **`dynamic_attn.yaml`** | mock/ns3 | 6-path | full | **`scoring_attn`** | provisional + `e_util` | DroQ + PER | Attention pool vs mean pool on corr-failures (4.4) — *measured n.s.* |
| **`dynamic_popart.yaml`** | mock/ns3 | 6-path | full | `scoring` | provisional + `e_util` | DroQ + PER + **PopArt** | PopArt return scaling ablation (4.2) — *parked, never cleanly run* |
| **`smoke.yaml`** | mock | tiny | off | `flat` | provisional | plain | Fast smoke / CI |
| **`profiles/{interactive,presenter,passive}.yaml`** | — | — | — | — | **role reward + deadline** | — | Merged onto a base via `--profile` |

---

## 6. Training & experiment pipelines (how you run it)

### 6.1 Main training — hierarchical dual-cadence RL
- **`train.py` → `src/train/hierarchical_train.py`**. Runs the Path agent every frame and
  the App agent every window, credits the windowed App reward (semi-MDP), checkpoints each
  episode. Flags: `--config --profile --backend --episodes --seed --out-dir
  --ns3-transport --resume --persist-buffer --learned-vmaf --show-output`.
- **Chunked/long runs**: `--resume` continues from the latest checkpoints;
  `--persist-buffer` restores replay buffers for a warm resume.
- **Multi-seed**: vary `--seed` (loop) for statistically meaningful comparisons.

### 6.2 Reward calibration
- **`scripts/calibrate_reward.py`** — fit `(b,d)` (with `c` pinned) by correlating the
  linear reward against the **G.1070** MOS oracle (`src/ns3env/g1070.py`) over a synthetic
  or trace-derived corpus. Emits a report + a paste-ready `reward:` block. Non-destructive.

### 6.3 Evaluation — policies vs baselines vs ablations
- **`evaluate.py` → `src/train/evaluate.py`**. Rolls out the learned model plus baselines
  and (with `--ablation`) the single-agent ablations, collecting metrics, traces, and the
  `qoe_components` calibration dump. Flags: `--config --profile --app --path --ablation
  --backend --episodes --seed --figures --learned-vmaf`.

### 6.4 A/B ruler — the judge for every change
- **`scripts/ab_eval.py`** — evaluation over a **(training checkpoint × evaluation
  seed)** grid, with confidence intervals, per-cell ranking-stability checks, and a
  before/after compare (`--app-b/--path-b`). Supports `--profile`. This is how you
  decide whether a config/architecture actually helped.
- **Pass one checkpoint per training seed** (`--app a1 a2 a3 --path p1 p2 p3`). With a
  single checkpoint the reported CI varies only the *environment*, which says nothing
  about whether the learner reliably produces a good policy — and it demonstrably
  misses a diverged run (`RESULTS.md` §5, §8.1). Multi-checkpoint mode adds a
  `trainSD` column (spread of the per-training-seed means) and makes the A/B delta
  **paired** per cell, which cancels the env noise both arms share.

### 6.5 Supporting pipelines
- **`scripts/parity_check.py`** — mock↔NS-3 loss-regime parity guard.
- **`evaluation/generate_figures.py`** — render the comparison figure set from results.
- **`scripts/wedge_repro.py`** — NS-3 diagnostic (reproduce the historical TCP wedge).
- **`scripts/install_ns3_example.sh`** — build the C++ body into an NS-3 tree.

---

## 7. Baselines & ablations (what you measure against)

Provided by `evaluate.py` (no training needed for the heuristics):

- **Scheduling baselines** — `even` (uniform split), `single` (best single path),
  `proportional` (split ∝ capacity), `random`, and **`webrtc`** (a GCC AIMD bitrate
  estimator + proportional split). Each uses a 90%-of-goodput heuristic bitrate.
- **Learned** — the trained App+Path policies (deterministic).
- **Hierarchy ablations** (`--ablation`, needs both checkpoints) — **`app_only`** (learned
  bitrate + even split) and **`path_only_gcc`** (GCC bitrate + learned split). These isolate
  the contribution of each agent — the test that showed the Path agent matters *only* under
  dynamics.

---

## 8. The capability frontier (how far this reaches)

**Implemented and composable today** — you can train any combination of:
`{mock|ns3} × {static|dynamic ± domain-randomization} × {tcp|udp} × {log-VMAF|learned} ×
{provisional|calibrated|profile} × {flat|scoring|scoring_attn} × {±DroQ, ±PER, ±PopArt}`
(PopArt is implemented but *parked and unvalidated* — see `ROADMAP.md` 4.2).

Concretely, the project explores:
- **Two-timescale hierarchical control** (App bitrate over Path split) — the core thesis.
- **Three path-agent architectures** from a fixed-count MLP up to a permutation-equivariant
  Set-Transformer critic — spanning *fixed*, *variable-count*, and *inter-path-structured*
  regimes.
- **A non-stationarity ladder** (static → churn/regime/burst/corr → domain-randomized) that
  makes the split decision progressively more informative — the axis mapped in
  `docs/TUNING_DYNAMICS.md`.
- **Standards-grounded reward** — G.1070/G.114/Y.1541-anchored weights with an actual
  calibration pipeline, plus **G.1010 role profiles**.
- **Sample-efficiency research knobs** — DroQ, PER (and PopArt, parked) — each
  independently ablatable.
- **Two bodies** (mock + NS-3) with a parity guard, so results transfer.

**Measured over 3 training seeds, and it did not pay off** (`RESULTS.md` §4–§5):
domain randomization (4.1) costs 0.027 QoE and loses 9/9 evaluation cells on the
nominal env — though its intended *benefit* on held-out envs has never been tested,
because `dynamics.randomize` applies during training only (D6). The attention pool
(4.4) is not significant in mean and has a trainSD of 0.151 against plain `scoring`'s
0.013. Both remain in the codebase, off by default — they are results, not dead code.

**Implemented but never measured** — the honest gap in the above matrix:
- **DroQ (`critic_layernorm` + UTD) and PER** are enabled in every dynamic config but
  have **no flags-off comparison**. `dynamic_plain.yaml` is the control; the experiment
  is `ROADMAP.md` 1.3.
- **PopArt** — parked, no clean run.
- The **learned-VMAF quality model** (`reward.use_learned_vmaf`) — every result to date
  uses the log curve.
- The **`ns3` backend as a training environment** — all 20 training runs are `mock`.
  NS-3 has only ever been evaluated (and a mock-trained policy does transfer to it and
  still rank first, `RESULTS.md` §7).

**Sketched / not yet built** (the next frontier, per `docs/ROADMAP.md`):
- **4.3 Role-conditioned single policy** — feed the profile into the observation so one
  agent serves all roles (handles mid-call role changes). **Does not depend on 4.1/4.2**
  (both since measured/parked); its real prerequisite is fixing the per-profile
  observation normalizers — see the `ROADMAP.md` 4.3 note.
- **4.5 Recurrence / history (POMDP)** and **HIRO** manager off-policy correction.
- **5.1 Mortise-style online tradeoff inference** — infer the QoS tradeoff from live QoE
  gradients instead of fixed weights.

**Known scope limits:**
- Domain randomization and the `dynamics.randomize:` sweep are **mock-only** (NS-3 receives
  dynamics at process start).
- The learned VMAF surrogate's shipped grid is degenerate on delay/jitter (hence the
  G.1070 oracle for delay, and jitter pinned in calibration).
- The App agent has a single architecture; architectural exploration is on the Path side.
- The mock's failure model is **optimistic** relative to NS-3: its unbounded sender
  queue lets an overloaded single path limp along where real TCP collapses (`single`
  is mid-table on the mock, worst-of-eight on NS-3). See `TUNING_DYNAMICS.md` §4.

---

## 9. Minimal recipes (pointers)

```bash
# Baseline (static, flat):           uv run python train.py --config configs/default.yaml
# Headline (dynamic, scoring+DroQ+PER): uv run python train.py --config configs/dynamic.yaml
# DroQ/PER control arm:              uv run python train.py --config configs/dynamic_plain.yaml
# + attention pool:                  uv run python train.py --config configs/dynamic_attn.yaml
# + PopArt:                          uv run python train.py --config configs/dynamic_popart.yaml
# + domain randomization:            uv run python train.py --config configs/dynamic_dr.yaml
# role profile:                      uv run python train.py --config configs/dynamic.yaml --profile presenter
# NS-3 body, UDP:                    uv run python train.py --config configs/dynamic.yaml --backend ns3 --ns3-transport udp
# calibrate reward vs G.1070:        uv run python scripts/calibrate_reward.py
# judge a change (A/B):              uv run python scripts/ab_eval.py --config <cfg> --app … --path … --app-b … --path-b …
```

(For the full seed-swept command matrix, see the training/comparison command list
maintained separately.)
