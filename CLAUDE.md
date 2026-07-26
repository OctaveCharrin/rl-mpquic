# CLAUDE.md

Guidance for working in this repository.

## What this is

Dual-agent hierarchical RL (PyTorch SAC) controlling real-time video over
abstracted multipath QUIC in NS-3, bridged by `ns3-ai` shared memory. The Python
side is the "brain"; the C++ NS-3 scenario is a thin "body".

## Layering (where logic lives)

- `ns3/` — **canonical** C++ scenario (`realtime_mpquic.{h,cc}`, pybind
  `realtime_mpquic_py.cc`, `CMakeLists.txt`). Vendored here, symlinked into
  `$NS3_DIR/contrib/ai/examples/rl-mpquic` by `scripts/install_ns3_example.sh`.
  Keep C++ thin: topology, per-frame push + split, transport-state reporting. No
  RL logic. It runs **one Env/Act bridge exchange per video frame**.
- `src/ns3env/dataplane.py` — `DataPlane` ABC + two interchangeable backends:
  `MockRealtimeDataPlane` (pure Python, trace-driven, for tests/iteration) and
  `Ns3DataPlane` (the bridge). They share the `FrameObs` / `FrameResult` types,
  which mirror the C++ `EnvStruct`. **Edit both backends together** when changing
  the observation/action contract, and keep `EnvStruct`/`ActStruct` (in
  `ns3/realtime_mpquic.h`) and the pybind binding in sync. The mock also carries
  an optional `DynamicsConfig` (churn/regime/burst/correlated failures) and a
  per-path `FrameObs.path_active` liveness mask (see below).
- `src/ns3env/realtime_env.py` — observation builders + reward window. No torch.
  Builds both the flat path-agent vector (`build_path_obs`) and the structured
  `PathState` (`build_path_state`, `glob`/`paths`/`mask`) for scoring.
- `src/ns3env/qoe.py`, `video_source.py` — reward math and the frame-size model
  (the latter mirrors `RealtimeController::GenerateFrame` in C++).
- `src/ns3env/g1070.py` — ITU-T G.1070 opinion-model **oracle** (video quality
  `Vq(bitrate,loss)` + multimedia-integration delay term) used only to *calibrate*
  the reward, not in the reward path. `scripts/calibrate_reward.py` fits `(b,d)`
  (with `c` pinned = `b`) by correlating the linear reward vs G.1070 MOS over a
  corpus; results land in `configs/calibrated.yaml` (`default.yaml` keeps the
  provisional weights). G.1070 has no jitter axis — a dormant surrogate-jitter
  composite auto-activates only if `reward_model.npz` is refit. See
  `docs/REWARD_TUNING.md` §5B.
- **Role/use-case profiles** (`docs/REWARD_TUNING.md` §7): `configs/profiles/{interactive,
  presenter,passive}.yaml` bundle reward weights + `deadline_ms`, selected by a
  `profile:` YAML key or `--profile` (deep-merged, profile wins). Absent =>
  legacy. `deadline_ms` is now YAML-readable (was a code-global).
- `src/rl/` — generic flat `SACAgent` and permutation-equivariant
  `ScoringSACAgent` (both in normalized `[-1,1]` action space), plus the
  `AppAgent` / `PathAgent` wrappers that map to bitrate / split. The Path
  wrapper dispatches on `arch` (`"flat"` | `"scoring"`). Sample-efficiency knobs
  (all off by default → byte-identical to plain SAC; enabled in `dynamic.yaml`):
  the **DroQ recipe** (`critic_layernorm`/`critic_dropout` + higher
  `updates_per_step` UTD — LayerNorm goes to the critic only, never the policy
  body) and **Prioritized Experience Replay** (`prioritized: true`, sum-tree
  buffers in `replay_buffer.py`, IS-weighted critic loss, beta annealed via
  `per_beta0`/`per_beta_steps`). Replay buffers persist across `--resume` (P3).
  Two more off-by-default knobs: **PopArt** return scaling (`popart: true`;
  running-stat critic-target normalization with output preservation, in both
  `QNetwork`/`ScoringQNetwork` — identity when off) and a **Set-Transformer
  attention-pool** scoring critic (`path_arch: scoring_attn`, `ScoringAttnSACAgent`;
  masked self-attention across paths before the mean pool, targeting `corr_groups`).
  **PopArt is parked**: implemented and correct as far as it is tested, but never
  cleanly trained end-to-end, so it carries no result either way. Leave it off; treat
  it as an optional exploration for after the rest of the roadmap is tested
  (`docs/ROADMAP.md` 4.2). `load_critic_state_dict` (in `sac_agent.py`) translates
  checkpoints across the PopArt on/off boundary, so a `popart` config and a plain one
  can load each other's checkpoints — that is what lets `scripts/ab_eval.py` compare
  the two arms under a single config.
  **Measured status of these knobs** (`docs/RESULTS.md`): DroQ and PER are enabled
  everywhere but have **never been ablated** — `configs/dynamic_plain.yaml` is the
  flags-off control for that experiment, and note `dynamic.yaml` ships `UTD 2`, not
  the 10–20 the DroQ recipe is about. Graded over 3 training seeds, the attention pool
  measured **not significant** (trainSD 0.151 vs 0.013 — one seed of three collapsed)
  and domain randomization measured **negative** (−0.027, 9/9 cells). All stay in the
  tree as results, off by default.
- **`dynamics.randomize` is training-only.** It is read in `hierarchical_train.py`;
  `evaluate.py` never resamples, so `dynamic_dr.yaml` and `dynamic.yaml` denote the
  same *evaluation* env. Grading a DR arm against `--config configs/dynamic_dr.yaml`
  does not test generalization — that needs separate held-out env configs.
- `src/train/` — config loader, the dual-cadence training loop, evaluation+baselines.
- `train.py` / `evaluate.py` — thin CLIs only.

## Two-timescale contract (important)

The bridge is **synchronous lockstep, one exchange per frame**, C++ leads with a
send. The Path agent acts every frame. The App agent acts only when
`FrameObs.app_decision_due` is set (every `app_period_s`); its target bitrate
persists in `ActStruct` between app decisions, and the Path agent's
observation includes that bitrate (the hierarchy). The App reward is the QoE
accumulated over the *window* of frames its bitrate governed
(`env.pop_app_window_reward()`), credited to the previous app action.

## Dynamic network state + dynamic-input model

Two coupled, **mock-only** features make *which path to send on* an informative,
time-varying decision (on `four_path.yaml` an App-only policy reaches ~98% of the
full system; on the dynamic scenario the same App-only ablation *collapses*).

> Careful with that framing: the variable is **per-path headroom homogeneity**, not
> staticness. `four_path.yaml` is static with four near-equal paths, so an even split
> is near-optimal by symmetry. On the equally static but asymmetric `default.yaml`
> (8/4/2 Mbps) App-only scores −0.79 against learned's +0.72. Dynamics is the
> convenient way to destroy homogeneity, not the only one.
> See `docs/TUNING_DYNAMICS.md` and `docs/RESULTS.md` §2.

- **Non-stationary dynamics** (`DynamicsConfig` in `dataplane.py`, wired via the
  `dynamics:` YAML block, off by default): path **churn** (appear/disappear →
  variable active count; bytes onto a dead path = loss), **regime shifts**
  (abrupt best-path swaps), **congestion bursts**, **correlated failures**.
  `FrameObs.path_active` is the liveness mask. Deterministic per seed; static
  behavior is byte-identical when disabled. Optional per-episode **domain
  randomization** (`DynamicsRandomization`, `dynamics.randomize:` block) resamples
  the hazard rates/intensities each episode (mock-only, seeded, off by default;
  `configs/dynamic_dr.yaml`).
- **Scoring Path agent** (`path_arch: scoring`): consumes the structured
  `(glob, paths, mask)` state, shared per-path actor + masked-softmax split,
  DeepSets masked-mean critic — handles a variable/changing path set. `"flat"`
  (legacy fixed-dim MLP) is the default. Checkpoints are arch-tagged; eval/`resume`
  read the tag. `configs/dynamic.yaml` is the headline scenario.

**CONTRACT:** the NS-3 body now mirrors these dynamics. `EnvStruct.pathActive[kMaxPaths]`
carries the liveness mask (bound as `e.pathActive(i)`), and `RealtimeController`
implements churn/regime/burst/correlated failures off the same `DynamicsConfig`
parameters (forwarded via the `setting` dict → C++ CLI; **off by default** so the
static NS-3 scenario is byte-identical). Churn is implemented as drop-all receive
error models on both directions of the link (bytes vanish, like the mock) — NOT
by collapsing the link `DataRate`, which would strand a packet mid-serialization
and zombify the path for ~10 s after revival; the TCP subflow is torn down on
churn-out (queued shares written off as dropped) and reconnected on revival.
Regime/burst/corr scale the per-path bottleneck `DataRate` **and the cross-traffic
rate** proportionally (multiplicative semantics, like the mock). Under dynamics the
C++ also mirrors the mock's *seasonal capacity envelope + noise* (`EnvelopeMult`,
folded into `ApplyPathRate`; amp/period/phase formulas duplicated from
`ExperimentConfig.mock_dataplane` in `src/train/config.py` — keep them in sync).
Without it, NS-3 per-path headroom never dips near an even-split share and the
app-only ablation trivially matches the full system. App bytes routed
onto a dead path are dropped at generation (loss). Keep the mock and C++ in sync
when either side changes; `uv run python scripts/parity_check.py` is the guard —
it runs the same neutral even-split policy through both backends (mock in-process,
NS-3 via `--selftest`) and asserts the loss regimes match.
The `topology:` path list is forwarded too (`Ns3Config.topology` → `paths` CLI
arg), so a YAML like `configs/dynamic.yaml` drives the same 6-path count on both
backends and its `corr_groups: [[4,5]]` is in-range under `--backend ns3` (an
empty `paths` arg keeps the C++ built-in default topology). Approximation vs. the
mock: the two backends draw from different RNG streams, so they are behaviorally
equivalent but *not* frame-identical, and per-path throughput/RTT evolve through
NS-3's real transport rather than the mock's analytical queue.

## Dev loop

```bash
uv sync --extra dev
uv run pytest                                  # fast, mock-only, no NS-3
uv run python train.py --backend mock --episodes 50
# dynamic scenario + scoring (dynamic-input) path agent:
uv run python train.py --config configs/dynamic.yaml --backend mock --episodes 50
uv run python evaluate.py --config configs/dynamic.yaml --backend mock \
    --app runs/<run>/app.pth --path runs/<run>/path.pth --ablation
# A/B "ruler" — pass ONE CHECKPOINT PER TRAINING SEED, not just one checkpoint.
# --seeds are EVALUATION seeds (env noise); the training-seed spread is what
# decides whether a result is real, and it shows up as the trainSD column.
# Add --app-b/--path-b for a before/after compare (delta is then paired per cell):
uv run python scripts/ab_eval.py --config configs/dynamic.yaml \
    --app  runs/<run>-s{1,2,3}/app.pth --path runs/<run>-s{1,2,3}/path.pth \
    --seeds 1000 2000 3000
```

Training checkpoints every episode; `train.py --resume` continues from the latest
(useful for interruptible/chunked runs). Add `--persist-buffer` to save/restore
the replay buffers too, so resumed updates continue instead of refilling cold.

A 100-episode mock run takes ~4 h on this box (16 cores, CPU-only); seeds are
independent processes, so run an arm's seeds concurrently under `OMP_NUM_THREADS=4`
rather than sequentially. **All training to date has been `--backend mock`** — NS-3
has only ever been *evaluated* (a mock-trained policy transfers and still ranks
first there). `docs/RESULTS.md` is the record of every experiment run so far, what
it does and does not support, and what to run next.

NS-3 changes require a rebuild: `scripts/install_ns3_example.sh` then
`./ns3 run "ns3ai_realtime_mpquic --selftest"` to validate C++ alone before
running `--backend ns3`.

## Gotchas

- The venv **must be Python 3.12** — the `ns3-ai` pybind `.so` is `cpython-312`.
- `ns3-ai` allows only one shared-memory creator per process: use a single
  long-lived `Ns3DataPlane`; episodes reset in-band (`ACT_RESET`).
- Always `dp.close()` (or let training's `finally` do it) to send `ACT_TERMINATE`
  and free the shared memory.
