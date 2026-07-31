# Experiment runbook — what to run next, in order

Everything below is the **remaining** queue: D2b → D3 → D6 → D4 → D5, ordered by
evidence per hour. The commands that produced the *completed* 2026-07-24…26 batch are
kept in the appendix at the end of this file, since `RESULTS.md` §1 cites them as the
provenance of every result.

> **Steps 1–4 are done** (see `RESULTS.md` §3.2, §13, §4.1, §7.1). **Step 5 (D5) ran but
> is 2 of 3 seeds** — `runs/ns3train-s3` was interrupted at episode 14. A later batch
> (**Appendix B**, 2026-07-31) added the path-count study, the `obs_norm: fixed` arm, W3
> at six seeds and the W4 regime map; its commands are at the end of this file.

Run from the repo root. Each step is self-contained; you can stop between steps.
After each step, `docs/RESULTS.md` names the section its result belongs in.

**Scheduling facts (measured on this 16-core, GPU-less box):**

| | cost |
|---|---|
| mock training, 100 episodes | ~4–4.5 h per seed; **3 seeds run concurrently** under `OMP_NUM_THREADS=4` |
| NS-3 training, 100 episodes | **~4 h — same as mock** (5-ep probe: 441 s vs 436 s). But **strictly sequential**, see below |
| `ab_eval` 3 checkpoints × 3 seeds × 5 episodes (mock) | ~15 min |
| `ab_eval` 3 checkpoints × 3 seeds × 5 episodes (ns3) | ~20 min (measured: 29 s per 1-episode cell, sequential) |

> **NS-3 cannot be parallelized.** `ns3ai_utils.Experiment` and
> `ns3-ai-msg-interface.h` both default the shared-memory segment to `"My Seg"` and
> nothing overrides it, so two concurrent `--backend ns3` processes collide (verified:
> one completes, the other hangs). Never background more than one NS-3 job.
> `export NS3_DIR=/home/ubuntu/ns-3-dev` before any NS-3 step.
>
> **One segment per *process*, too.** The segment is a function-local `static` in
> `Ns3AiMsgInterfaceImpl`'s constructor, so a second `Experiment` in the same
> interpreter unlinks the shm file, silently reuses the already-initialized static
> segment, and dies with `boost::interprocess_exception::library_error` when it
> re-constructs the message objects. (`Experiment`'s own singleton guard misses
> this — it sets `self._created`, an *instance* attribute, so the class attribute
> stays `False`.) `ab_eval --backend ns3` therefore runs **each cell in its own
> subprocess** (`_run_cell_ns3`); anything else that sweeps a grid on NS-3 must do
> the same. This is also why `--seeds` only works that way: the seed is a
> process-start CLI argument, not something an in-band `ACT_RESET` can change.

Total: **~22 h of compute**, of which ~13 h is mock training (steps 1–2), ~1 h is
evaluation (steps 3–4) and ~8 h is NS-3 (step 5).

---

## Step 0 — preflight (2 min)

```bash
cd /home/ubuntu/rl-mpquic
uv run pytest -q                      # expect all green
git status --short                    # commit or stash before a 13 h run
```

NS-3 only (skip unless you intend to reach steps 4–5):

```bash
export NS3_DIR=/home/ubuntu/ns-3-dev
bash scripts/install_ns3_example.sh              # rebuilds if C++ changed
(cd $NS3_DIR && ./ns3 run "ns3ai_realtime_mpquic --selftest")   # C++ alone; must exit 0
uv run python scripts/parity_check.py            # mock vs NS-3 loss-regime guard

# End-to-end bridge check: 2 episodes of 4 s through the real shared-memory loop.
# The selftest above exercises C++ only and parity_check uses a fixed policy, so this
# is the only preflight step that runs the actual Python->shm->NS-3->Python round trip
# with a learner attached. ~1 min.
uv run python train.py --config configs/smoke.yaml --backend ns3 \
    --out-dir /tmp/rl-mpquic-smoke && echo "bridge OK"
```

---

## Step 1 — D2b: matched-budget role training (~13 h, mock)

**Why first.** The headline result (`RESULTS.md` §3) and the whole role-transfer
matrix (§3.1) rest on **one training seed per role**, and `prof-interactive-s1` was
trained for 200 episodes against the others' 100. Measured `trainSD` elsewhere ranges
0.013–0.151, so §3's 10–20% margins are safe but §3.1's ~1% interactive diagonal is
not. This is the last major claim standing on a single seed.

Three roles, three seeds each, **3-up per role** (9 runs, ~4.5 h per role):

```bash
for prof in interactive presenter passive; do
  for s in 1 2 3; do
    OMP_NUM_THREADS=4 uv run python train.py --config configs/dynamic.yaml \
        --profile "$prof" --backend mock --episodes 100 --seed "$s" \
        --out-dir "runs/prof2-$prof-s$s" > "runs/prof2-$prof-s$s.log" 2>&1 &
  done
  wait
done
```

# TODO: Done till here

Then re-grade §3 (per-role baselines, now with `trainSD`):

```bash
for prof in interactive presenter passive; do
  uv run python scripts/ab_eval.py --config configs/dynamic.yaml --profile "$prof" \
      --app  runs/prof2-$prof-s{1,2,3}/app.pth \
      --path runs/prof2-$prof-s{1,2,3}/path.pth \
      --seeds 1000 2000 3000 --out "runs/ab-prof2-$prof"
done
```

And re-grade §3.1 (the role-transfer matrix, de-confounded). One `ab_eval` per
*evaluation* role, with the three role-*trained* checkpoints in the training-seed
slots — the per-cell dirs are the matrix. Run it once per training seed `s`:

```bash
for s in 1 2 3; do
  for ev in interactive presenter passive; do
    uv run python scripts/ab_eval.py --config configs/dynamic.yaml --profile "$ev" \
        --app  runs/prof2-{interactive,presenter,passive}-s$s/app.pth \
        --path runs/prof2-{interactive,presenter,passive}-s$s/path.pth \
        --label-a trainedrole --seeds 1000 2000 3000 \
        --out "runs/xrole2-s$s-eval-$ev"
  done
done
```

**Read:** `trainSD` in each `ab-prof2-*` table (is the role margin bigger than the
learner's spread?), and whether the passive column's diagonal loss reproduces across
training seeds. Matrix cell = `runs/xrole2-s$s-eval-$ev/trainedrole/seed-<eseed>-t<t>/evaluation_results.json`
→ `summary.learned`, with `t0/t1/t2` = interactive/presenter/passive.
→ `RESULTS.md` §3, §3.1.

---

## Step 2 — D3: DroQ/PER ablation (~5 h, mock)

**Why.** DroQ (`critic_layernorm` + UTD) and PER are enabled in every dynamic config
and have **never been ablated**. It is the largest unevidenced claim left in the repo.

```bash
for s in 1 2 3; do
  OMP_NUM_THREADS=4 uv run python train.py --config configs/dynamic_plain.yaml \
      --backend mock --episodes 100 --seed "$s" \
      --out-dir "runs/dyn-plain-s$s" > "runs/dyn-plain-s$s.log" 2>&1 &
done
wait

uv run python scripts/ab_eval.py --config configs/dynamic.yaml \
    --app    runs/dyn-s{1,2,3}/app.pth       --path   runs/dyn-s{1,2,3}/path.pth \
    --label-a droq_per \
    --app-b  runs/dyn-plain-s{1,2,3}/app.pth --path-b runs/dyn-plain-s{1,2,3}/path.pth \
    --label-b plain --seeds 1000 2000 3000 --out runs/ab-droq-per
```

**Read:** the paired delta and its win count. `dynamic_plain.yaml` differs from
`dynamic.yaml` in exactly three `sac:` keys (`critic_layernorm`, `prioritized`,
`updates_per_step`), guarded by `tests/test_critic_layernorm.py`, so the scenario and
reward are identical and only the learner changes.

**Caveat worth designing around:** `dynamic.yaml` ships **UTD 2**, not the 10–20 the
DroQ recipe is actually about, so this ablation tests a weak version of the claim. If
you have the budget, add a third arm at UTD 10 — it is the arm most likely to show a
real effect, and it is what `PATCH_TIER1` §Acceptance originally specified:

```bash
# optional third arm: copy dynamic.yaml, set sac.updates_per_step: 10, keep LN+PER on
sed 's/^  updates_per_step: 2$/  updates_per_step: 10/' configs/dynamic.yaml \
    > configs/dynamic_utd10.yaml
for s in 1 2 3; do
  OMP_NUM_THREADS=4 uv run python train.py --config configs/dynamic_utd10.yaml \
      --backend mock --episodes 50 --seed "$s" \
      --out-dir "runs/dyn-utd10-s$s" > "runs/dyn-utd10-s$s.log" 2>&1 &
done
wait   # NOTE: ~5x the updates per step -> budget well beyond 5 h; consider 50 episodes
```

→ `RESULTS.md` new section; `ROADMAP.md` 1.3; `PATCH_TIER1_SAMPLE_EFFICIENCY.md`
Verification step 3.

---

## Step 3 — D6: does domain randomization generalize? (~30 min, eval only)

**Why.** `RESULTS.md` §4 measured DR's *cost* on the nominal environment, because
`dynamics.randomize` is read only by the training loop — `evaluate.py` never
resamples, so `dynamic_dr.yaml` and `dynamic.yaml` denote the same evaluation env.
DR's actual purpose, generalization to unseen networks, has never been tested. The two
held-out configs put every hazard **outside** the ranges the DR arm trained over
(guarded by `tests/test_critic_layernorm.py::test_ood_configs_are_held_out_eval_envs`).

```bash
for env in harsh mild; do
  uv run python scripts/ab_eval.py --config "configs/dynamic_ood_$env.yaml" \
      --app    runs/dyn-dr-s{1,2,3}/app.pth --path   runs/dyn-dr-s{1,2,3}/path.pth \
      --label-a DR \
      --app-b  runs/dyn-s{1,2,3}/app.pth    --path-b runs/dyn-s{1,2,3}/path.pth \
      --label-b noDR --seeds 1000 2000 3000 --out "runs/ab-dr-ood-$env"
done
```

**Read:** on the nominal env DR loses by 0.027 across 9/9 cells. If it *wins* the
harsh env, the story becomes "DR trades nominal performance for robustness" — a
genuinely different and more publishable claim than "DR is negative". If it loses
both, §4's verdict is final and DR is simply not worth its cost here.
→ `RESULTS.md` §4.

---

## Step 4 — D4: multi-seed NS-3 evaluation (eval only, sequential)

**Why.** §7 (zero-shot mock→NS-3 transfer, the sim-to-sim result) rests on one seed
and 5 episodes. This makes it citable. **Time this step** — it is also the probe for
how expensive step 5's evaluation will be.

```bash
export NS3_DIR=/home/ubuntu/ns-3-dev
/usr/bin/time -f "WALL=%e" uv run python scripts/ab_eval.py \
    --config configs/dynamic.yaml --backend ns3 \
    --app  runs/dyn-s{1,2,3}/app.pth --path runs/dyn-s{1,2,3}/path.pth \
    --seeds 1000 2000 3000 --out runs/ab-ns3-3seed
```

**Read:** whether `learned` still ranks first in every cell on the real transport
stack, and whether `single` still collapses (it is mid-table on mock and worst-of-eight
on NS-3 — the clearest evidence the mock's failure model is optimistic).
→ `RESULTS.md` §7.

---

## Step 5 — D5: NS-3-native training (~4 h/seed, **sequential**)

**Why.** All 20 training runs to date are `backend=mock`. "A mock-trained policy
transfers to NS-3" is established (§7); "the system *learns* on the realistic body" is
not. Now known to be affordable: NS-3 training costs the same as mock per episode.

Start with **one seed**, confirm it learns, and only then decide on seeds 2–3
(~8 more hours, sequential):

```bash
export NS3_DIR=/home/ubuntu/ns-3-dev
OMP_NUM_THREADS=8 uv run python train.py --config configs/dynamic.yaml \
    --backend ns3 --episodes 100 --seed 1 \
    --out-dir runs/ns3-train-s1 2>&1 | tee runs/ns3-train-s1.log
```

Sanity check before committing more time — the QoE trend over episodes:

```bash
uv run python -c "
import json; h=json.load(open('runs/ns3-train-s1/stats.json'))['history']
for i in range(0,len(h),10): print(i, round(h[i]['app_reward_mean'],3), round(h[i]['loss_mean'],3))
print('last5', round(sum(e['app_reward_mean'] for e in h[-5:])/5,3))"
```

A 5-episode probe reached `QoE +0.20 / loss 0.27` while still in the random-action
warm-up, so a healthy 100-episode run should end well above that. If it plateaus near
zero, stop — that is itself a result (the NS-3 body may need a different learning rate
or a longer warm-up than the mock), and worth reporting rather than brute-forcing.

Then seeds 2 and 3, **one at a time**:

```bash
for s in 2 3; do
  OMP_NUM_THREADS=8 uv run python train.py --config configs/dynamic.yaml \
      --backend ns3 --episodes 100 --seed "$s" \
      --out-dir "runs/ns3-train-s$s" 2>&1 | tee "runs/ns3-train-s$s.log"
done
```

Finally, NS-3-trained vs mock-trained, both graded on NS-3 — the question that makes
the whole two-body design pay off:

```bash
uv run python scripts/ab_eval.py --config configs/dynamic.yaml --backend ns3 \
    --app    runs/ns3-train-s{1,2,3}/app.pth --path   runs/ns3-train-s{1,2,3}/path.pth \
    --label-a ns3trained \
    --app-b  runs/dyn-s{1,2,3}/app.pth       --path-b runs/dyn-s{1,2,3}/path.pth \
    --label-b mocktrained --seeds 1000 2000 3000 --out runs/ab-ns3-vs-mock
```

**Read:** if `mocktrained` holds its own, the mock is a validated cheap surrogate and
that is a strong methodological result in its own right. If `ns3trained` wins clearly,
the sim-to-sim gap is real and quantified. Either outcome is publishable; the current
state — never having trained on NS-3 — is not.
→ `RESULTS.md` §7 + a new section; `ROADMAP.md` Phase 6.

---

## How to read any `ab_eval` output

- **`trainSD`** — std of the per-training-seed mean QoE. *If it is comparable to the
  gap you want to claim, the claim rests on which training seed you picked.* This is
  the column that overturned three of four verdicts in D1.
- **paired delta + `win` count** — `n_positive/n` cells where arm B beat arm A. A
  delta inside its own CI prints `(n.s.)`. 9/9 or 0/9 is a real effect; 4/9 is noise.
- **Ranking stability** — warns per *cell*, naming e.g. `t2/s1000`. A warning that
  `app_only` or a heuristic beats `learned` in some cells means a training seed
  collapsed; look at that run's `stats.json` before believing the arm's mean.
- Artifacts: `ab_summary.csv` (flat table), `ab_summary.json` (`sets`,
  `paired_delta`, `ranking_stability`, `meta.train_checkpoints`), and per-cell
  `<arm>/seed-<eseed>[-t<i>]/evaluation_results.json` with full distributions.

---

## Appendix A — the completed 2026-07-24…26 batch (historical)

The commands that produced every result in `docs/RESULTS.md`, kept verbatim because
§1 of that file cites them as provenance. **Do not re-run these** — the outputs are on
disk under `runs/` and the queue above supersedes them. Preserved here rather than in
`runs/train_and_compare_cmd.md` because `.gitignore` excludes `runs*/`, which left the
cited provenance record outside version control.

Two things in this batch are now known to be wrong, and are corrected in place below:
the DR A/B does **not** evaluate on a randomized env (`randomize` is training-only —
`RESULTS.md` §4), and `--runs runs/ab-reward` pointed at a directory no step created,
so the "real trace" calibration silently produced the synthetic fit (`REWARD_TUNING`
§6). The `ab_eval.py` invocations here pass a single checkpoint per arm; the
multi-training-seed form that superseded them is in `RESULTS.md` §9.

```bash
cd ~/rl-mpquic
uv sync --extra dev
uv run pytest -q

# --- 0. G.1070 calibration -------------------------------------------------
uv run python scripts/calibrate_reward.py --out runs/calib_synth.json
# Against real visited traces -- point --runs at an eval output that EXISTS
# (this originally named runs/ab-reward, which was never created):
uv run python scripts/calibrate_reward.py --runs runs/ab-default --out runs/calib_real.json

# --- 1. Phase 2: provisional vs G.1070-calibrated reward (static, flat) ----
for s in 1 2 3; do
  uv run python train.py --config configs/default.yaml    --seed $s --out-dir runs/default-s$s
  uv run python train.py --config configs/calibrated.yaml --seed $s --out-dir runs/calibrated-s$s
done
# Each evaluated UNDER ITS OWN reward; compare physical metrics, not QoE:
uv run python scripts/ab_eval.py --config configs/default.yaml \
    --app runs/default-s1/app.pth --path runs/default-s1/path.pth \
    --seeds 1000 2000 3000 --out runs/ab-default
uv run python scripts/ab_eval.py --config configs/calibrated.yaml \
    --app runs/calibrated-s1/app.pth --path runs/calibrated-s1/path.pth \
    --seeds 1000 2000 3000 --out runs/ab-calibrated

# --- 2. Phase 3: role profiles --------------------------------------------
for prof in interactive presenter passive; do
  uv run python train.py --config configs/dynamic.yaml --profile $prof \
      --seed 1 --out-dir runs/prof-$prof-s1
  uv run python scripts/ab_eval.py --config configs/dynamic.yaml --profile $prof \
      --app runs/prof-$prof-s1/app.pth --path runs/prof-$prof-s1/path.pth \
      --seeds 1000 2000 3000 --out runs/ab-prof-$prof
done
uv run python evaluate.py --config configs/dynamic.yaml --profile presenter \
    --app runs/prof-presenter-s1/app.pth --path runs/prof-presenter-s1/path.pth \
    --ablation --out runs/eval-presenter

# --- 3. Phase 4.1: domain randomization -----------------------------------
for s in 1 2 3; do
  uv run python train.py --config configs/dynamic.yaml    --seed $s --out-dir runs/dyn-s$s
  uv run python train.py --config configs/dynamic_dr.yaml --seed $s --out-dir runs/dyn-dr-s$s
done
# NOTE: despite --config dynamic_dr.yaml this grades both arms on the NOMINAL env.
uv run python scripts/ab_eval.py --config configs/dynamic_dr.yaml \
    --app   runs/dyn-dr-s1/app.pth --path   runs/dyn-dr-s1/path.pth --label-a DR \
    --app-b runs/dyn-s1/app.pth    --path-b runs/dyn-s1/path.pth    --label-b noDR \
    --seeds 1000 2000 3000 --out runs/ab-dr

# --- 4. Phase 4.2: PopArt (parked -- never converged) ----------------------
for s in 1 2; do
  uv run python train.py --config configs/dynamic_popart.yaml --seed $s --out-dir runs/popart-smoke-s$s
done
# Evaluate a PopArt model under a PopArt config so the critic shape matches.

# --- 5. Phase 4.4: attention pool vs masked mean ---------------------------
for s in 1 2 3; do
  uv run python train.py --config configs/dynamic_attn.yaml --seed $s --out-dir runs/dyn-attn-s$s
done
uv run python scripts/ab_eval.py --config configs/dynamic.yaml \
    --app   runs/dyn-attn-s1/app.pth --path   runs/dyn-attn-s1/path.pth --label-a attn \
    --app-b runs/dyn-s1/app.pth      --path-b runs/dyn-s1/path.pth      --label-b mean \
    --seeds 1000 2000 3000 --out runs/ab-attn

# --- 6. NS-3 spot-check ----------------------------------------------------
uv run python scripts/parity_check.py --config configs/dynamic.yaml
uv run python evaluate.py --config configs/dynamic.yaml --backend ns3 \
    --app runs/dyn-s1/app.pth --path runs/dyn-s1/path.pth --ablation --out runs/eval-ns3
```

Batch notes worth keeping: a real A/B needs ≥2–3 seeds per config; compare mode
(`--app-b`/`--path-b`) grades both policy sets under **one** `--config` reward, which
is fair for architecture ablations but not for reward ablations; and each checkpoint
self-tags its arch, so evaluation auto-detects `flat`/`scoring`/`scoring_attn` —
PopArt is the exception and needs a PopArt config to rebuild matching critic heads.

---

## Appendix B — the 2026-07-31 batch (path count, `obs_norm`, W3@6, W4)

Executed 2026-07-30 23:35 → 2026-07-31 03:29. Results in `RESULTS.md` §14 (path count),
§15 (`obs_norm: fixed`), §10.4.6 (W3 at six seeds) and §16 (the regime map).

**Measurement hygiene that mattered.** §14's decision-time numbers are wall-clock and the
box is shared: an earlier pass had to be discarded because monitoring commands ran during
three of the twelve sweep points, inflating their p99 by 4–13×. QoE is deterministic per
seed (verified: the re-run reproduced all eight policies to 0.000e+00), so **only the
timings are at risk** — but if you re-run this, keep the box idle, or read only the
micro-benchmark.

```bash
# --- A. Path-count scaling (~50 min quiet + 6 min bench, eval only) ---------
uv run python scripts/make_pathcount_configs.py       # -> configs/pathcount/*.yaml
for mode in fixed_total fixed_perpath; do
  for n in 02 03 04 06 08 12; do
    uv run python scripts/ab_eval.py \
      --config configs/pathcount/${mode}_n${n}.yaml --backend mock \
      --app  runs/dyn-s{1,2,3}/app.pth --path runs/dyn-s{1,2,3}/path.pth \
      --seeds 1000 2000 3000 --episodes 5 --label-a learned \
      --out runs/pc-${mode}-n${n}
  done
done
# Isolated decision-time benchmark -- RUN ON A QUIET BOX.
uv run python scripts/decision_time_bench.py \
    --path runs/dyn-s{1,2,3}/path.pth --out runs/pc-decision-bench.json
uv run python scripts/pathcount_report.py            # -> runs/pc-report.json + tables
uv run --extra viz python scripts/thesis_figures.py pathcount
uv run --extra viz python scripts/thesis_figures.py pathcount --mode fixed_perpath \
    --out ~/thesis-report/figures/p2eval_pathcount_perpath.png

# --- C. obs_norm: fixed (3 h 07 train 3-up + 13 min grade) ------------------
for s in 1 2 3; do
  OMP_NUM_THREADS=4 uv run python train.py --config configs/dynamic_intent_fixednorm.yaml \
      --backend mock --episodes 100 --seed "$s" \
      --out-dir "runs/intent-fx-s$s" > "runs/intent-fx-s$s.log" 2>&1 &
done
wait
# The two arms need different configs: each side must be evaluated under the
# normalizer it was TRAINED with. ab_eval's env guard exempts intent.obs_norm
# for exactly this reason (_ENV_FIELD_EXEMPT) -- it feeds only the observation.
for prof in interactive presenter passive; do
  uv run python scripts/ab_eval.py \
      --config   configs/dynamic_intent.yaml \
      --config-b configs/dynamic_intent_fixednorm.yaml \
      --profile "$prof" --backend mock --seeds 1000 2000 3000 --episodes 5 \
      --app   runs/intent-pp-s{1,2,3}/app.pth --path   runs/intent-pp-s{1,2,3}/path.pth \
      --app-b runs/intent-fx-s{1,2,3}/app.pth --path-b runs/intent-fx-s{1,2,3}/path.pth \
      --label-a perpath_profilenorm --label-b perpath_fixednorm \
      --out "runs/ab-intentfx-$prof"
done
# Divergence, 2x2 over arm x probe mode. Under obs_norm: fixed the two modes must
# coincide exactly; under `profile` they must not. That IS the leak measurement.
uv run python scripts/intent_probe.py --config configs/dynamic_intent_fixednorm.yaml \
    --path runs/intent-fx-s{1,2,3}/path.pth --app runs/intent-fx-s{1,2,3}/app.pth \
    --label perpath_fixednorm --out runs/probe-intent-fx
uv run python scripts/intent_probe.py --config configs/dynamic_intent_fixednorm.yaml --rebuild \
    --path runs/intent-fx-s{1,2,3}/path.pth --app runs/intent-fx-s{1,2,3}/app.pth \
    --label perpath_fixednorm_rebuild --out runs/probe-intent-fx-rebuild
uv run python scripts/intent_probe.py --config configs/dynamic_intent.yaml --rebuild \
    --path runs/intent-pp-s{1,2,3}/path.pth --app runs/intent-pp-s{1,2,3}/app.pth \
    --label perpath_profilenorm_rebuild --out runs/probe-intent-pp-rebuild

# --- W3 at six training seeds (~12 min, eval only) -------------------------
uv run python scripts/intent_sweep.py --config configs/dynamic_intent.yaml \
    --app runs/intent-pp-s{1,2,3,4,5,6}/app.pth \
    --path runs/intent-pp-s{1,2,3,4,5,6}/path.pth --out runs/sweep6-intent-pp
uv run python scripts/intent_sweep.py --config configs/dynamic_intent_glob.yaml \
    --app runs/intent-gl-s{1,2,3,4,5,6}/app.pth \
    --path runs/intent-gl-s{1,2,3,4,5,6}/path.pth --out runs/sweep6-intent-gl
uv run --extra viz python scripts/thesis_figures.py intent-sweep \
    --pp runs/sweep6-intent-pp/intent_sweep.json --gl runs/sweep6-intent-gl/intent_sweep.json

# --- W4. Regime x intent map (~1 h, eval only) -----------------------------
# NOTE: the generated configs live FLAT in configs/, not a subdirectory --
# `--profile` resolves configs/profiles/<name>.yaml relative to the config's own
# directory, so a nested config cannot be graded per role.
uv run python scripts/make_regime_configs.py         # -> configs/regime_r*.yaml
for row in r0_mild r1_mildnom r2_nominal r3_nomharsh r4_harsh; do
  for prof in interactive presenter passive; do
    OMP_NUM_THREADS=4 uv run python scripts/ab_eval.py \
      --config "configs/regime_${row}.yaml" --profile "$prof" --backend mock \
      --app  runs/prof2-${prof}-s{1,2,3}/app.pth \
      --path runs/prof2-${prof}-s{1,2,3}/path.pth \
      --seeds 1000 2000 3000 --episodes 5 --label-a "$prof" \
      --out "runs/w4-${row}-${prof}"
  done
done
uv run --extra viz python scripts/thesis_figures.py regime-map

# --- The other Chapter 5 figures (no new runs) -----------------------------
uv run --extra viz python scripts/thesis_figures.py qoe-bars
uv run --extra viz python scripts/thesis_figures.py training-curves
uv run --extra viz python evaluation/generate_figures.py \
    runs/ab-prof2-evinteractive-trinteractive/interactive/seed-1000-t1
cp runs/ab-prof2-evinteractive-trinteractive/interactive/seed-1000-t1/figures/\
figure4_decision_time.png ~/thesis-report/figures/p2eval_decision_time.png
```

## §17 — the five evaluation-only closures

All read artifacts already on disk except the parity check, which runs the NS-3 self-test.
Safe to run in any order; none needs a GPU or a training run.

```bash
# 17.1 reallocation: is the churn-reallocation claim a measurement? -> runs/reallocation.json
uv run python scripts/reallocation_check.py

# 17.2 permutation equivariance, 36k trials on trained nets -> runs/perm-equivariance.json
uv run python scripts/perm_equivariance.py \
    --path runs/dyn-s{1,2,3}/path.pth --app runs/dyn-s{1,2,3}/app.pth

# 17.3 mock <-> NS-3 parity, with the per-mechanism decomposition (needs a built NS-3)
uv run python scripts/parity_check.py --config configs/dynamic.yaml --mechanisms

# 17.4 minimum detectable effect behind the conditioning null -> runs/mde.json
uv run python scripts/mde.py

# 17.5 mid-call intent switch. ONE DIRECTION PER INVOCATION: `--spec-*` is the
#      specialist for the PRE-switch intent and `--oracle-*` for the POST-switch
#      one, so they swap when the direction reverses.
uv run python scripts/intent_switch.py --config configs/dynamic_intent_glob.yaml \
    --from-anchor interactive --to-anchor passive \
    --cond-app runs/intent-gl-s{1,2,3}/app.pth --cond-path runs/intent-gl-s{1,2,3}/path.pth \
    --spec-app runs/prof2-interactive-s{1,2,3}/app.pth \
    --spec-path runs/prof2-interactive-s{1,2,3}/path.pth \
    --oracle-app runs/prof2-passive-s{1,2,3}/app.pth \
    --oracle-path runs/prof2-passive-s{1,2,3}/path.pth \
    --out runs/intent-switch-i2p.json
uv run python scripts/intent_switch.py --config configs/dynamic_intent_glob.yaml \
    --from-anchor passive --to-anchor interactive \
    --cond-app runs/intent-gl-s{1,2,3}/app.pth --cond-path runs/intent-gl-s{1,2,3}/path.pth \
    --spec-app runs/prof2-passive-s{1,2,3}/app.pth \
    --spec-path runs/prof2-passive-s{1,2,3}/path.pth \
    --oracle-app runs/prof2-interactive-s{1,2,3}/app.pth \
    --oracle-path runs/prof2-interactive-s{1,2,3}/path.pth \
    --out runs/intent-switch-p2i.json
uv run --extra viz python scripts/thesis_figures.py intent-switch
```

## §18 — minRTT in the comparison set

`minrtt` is registered in `run_evaluation`'s policy table, so it appears in every *new*
evaluation automatically. Existing `ab_summary.json` files predate it and must be re-graded
to contain it; only the three D2b diagonal cells behind §3.2's table were re-run.

```bash
uv run python -m pytest tests/test_minrtt.py -q       # the rule's four defining properties
for p in interactive presenter passive; do
  uv run python scripts/ab_eval.py --config configs/dynamic.yaml --profile "$p" \
      --app  runs/prof2-$p-s{1,2,3}/app.pth \
      --path runs/prof2-$p-s{1,2,3}/path.pth \
      --label-a "$p" --seeds 1000 2000 3000 --episodes 5 \
      --out "runs/ab-prof2-ev$p-tr$p"
done
uv run --extra viz python scripts/thesis_figures.py qoe-bars
uv run --extra viz python evaluation/generate_figures.py \
    runs/ab-prof2-evinteractive-trinteractive/interactive/seed-1000-t1
cp runs/ab-prof2-evinteractive-trinteractive/interactive/seed-1000-t1/figures/\
figure4_decision_time.png ~/thesis-report/figures/p2eval_decision_time.png
```

**Not re-graded, deliberately:** the intent arms (`ab-intent6-*`), the regime map (`w4-*`),
the path-count sweep (`pc-*`) and the NS-3 arms. None of their tables or figures shows a
fixed rule other than the ones they already carry, so re-running them would cost hours and
change no reported number.

**Still open after this batch:** D5's third seed (`runs/ns3train-s3` was interrupted at
episode 14 — **~25 h**, strictly sequential, and it is what makes §9's D5 row reportable),
D7b, and the two items that need code rather than compute: a minRTT baseline in the
fixed-rule harness, and an `anchor_frac: 1.0` arm for the strong zero-shot claim.
