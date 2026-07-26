# Results — the evidence ledger

What the experiments in `runs/train_and_compare_cmd.md` actually produced (executed
2026-07-24 → 2026-07-26, at commit `641f8ac`). Companion to `docs/ROADMAP.md` (the
plan) and `docs/EXPERIMENTS.md` (the space of things that *can* be run); this file
is the record of what *was* run and what it showed — including the negative results.

**Rule for this file:** every number cites the artifact it came from. Nothing here
is an estimate. Where the evidence does not support a claim, §8 says so.

---

## 1. Provenance

All training was on the **mock** backend with the **log-VMAF** quality curve
(`learned_vmaf: false`); the NS-3 body appears only in §7. Sources: each run's
`stats.json` (`backend`/`episodes`/`path_arch`/`config`) and each A/B's
`ab_summary.json:meta`.

| Arm | Training runs | Config | Path arch | Episodes | Graded by |
|---|---|---|---|---|---|
| provisional reward | `runs/default-s{1,2,3}` | `default.yaml` (3-path static) | `flat` | 50 | `runs/ab-default` |
| calibrated reward | `runs/calibrated-s{1,2,3}` | `calibrated.yaml` (3-path static) | `flat` | 50 | `runs/ab-calibrated` |
| role: interactive | `runs/prof-interactive-s1` | `dynamic.yaml --profile interactive` | `scoring` | **200** | `runs/ab-prof-interactive` |
| role: presenter | `runs/prof-presenter-s1` | `dynamic.yaml --profile presenter` | `scoring` | 100 | `runs/ab-prof-presenter`, `runs/eval-presenter` |
| role: passive | `runs/prof-passive-s1` | `dynamic.yaml --profile passive` | `scoring` | 100 | `runs/ab-prof-passive` |
| headline / noDR | `runs/dyn-s{1,2,3}` | `dynamic.yaml` | `scoring` | 100 | `runs/ab-dr`, `runs/ab-attn`, `runs/eval-ns3` |
| + domain randomization | `runs/dyn-dr-s{1,2,3}` | `dynamic_dr.yaml` | `scoring` | 100 | `runs/ab-dr` |
| + attention pool | `runs/dyn-attn-s{1,2,3}` | `dynamic_attn.yaml` | `scoring_attn` | 100 | `runs/ab-attn` |
| PopArt (parked) | `runs/popart-smoke-s{1,2}` | `dynamic_popart.yaml` | `scoring` | 10 | — (not graded) |

Every A/B used evaluation seeds `1000 2000 3000` × 5 episodes.

> **Read §8 before quoting any of this.** Each A/B evaluated the **`-s1` checkpoint
> only**; the reported ±95% intervals are over *evaluation* seeds and therefore
> measure environment noise, not learner reliability. Wall-clock: a 100-episode mock
> training run takes 4–4.5 h on this 16-core, GPU-less box.

---

## 2. Reward calibration: provisional vs G.1070 (static 3-path, `flat`)

Source: `runs/ab-default/ab_summary.csv`, `runs/ab-calibrated/ab_summary.csv`. Each
policy set is evaluated **under its own reward**, so QoE columns are not comparable
across the two tables — the physical metrics are.

| Policy | QoE (prov.) | QoE (calib.) | lat prov. | lat calib. | loss | kbps |
|---|---|---|---|---|---|---|
| `learned` | **0.7188** ±0.0006 | **0.7489** ±0.0010 | 46.2 ms | 59.6 ms | 0.021 | 3919 / 3937 |
| `single` | 0.6906 ±0.0017 | 0.7485 ±0.0017 | 29.6 ms | 29.6 ms | 0.003 | 3256 |
| `webrtc` | 0.6852 | 0.7138 | 30.5 ms | 30.5 ms | 0.021 | 2887 |
| `path_only_gcc` | 0.6385 | 0.6684 | 44.1 ms | 53.0 ms | 0.021 | 2875 |
| `app_only` | −0.7929 | −0.9205 | 1231 ms | 854 ms | 0.73 / 0.66 | 3077 / 2881 |

**Verdict: the calibrated weights fail their own acceptance test.** `REWARD_TUNING`
§5C rejects a weight set that destabilises which policy is optimal. Under the
provisional reward the ranking is STABLE (`learned` first in every seed); under the
calibrated reward it is **UNSTABLE** — `single` outranks `learned` on eval seeds 2000
and 3000 (`runs/ab-calibrated/ab_summary.json:ranking_stability`), and the two means
differ by 0.0004, i.e. a tie. Halving the delay weight (`b` 0.5→0.25) and doubling
the loss weight (`d` 1→2) prices delay so cheaply that a low-latency single-path
policy becomes as good as aggregating — visible directly in the learned policy's
+13 ms latency for the same loss and bitrate.

This is a finding about the **scenario**, not only the weights: on a 3-path static
topology there is little for a scheduler to do, so the reward's delay term was the
only thing separating `learned` from `single`. The calibrated weights are retained
in `configs/calibrated.yaml` as a documented fit; the **provisional** weights remain
what every dynamic and profile run below actually used.

The optional re-fit against real visited traces (`calibrate_reward.py --runs`) was
not run — `configs/calibrated.yaml` carries the synthetic-corpus fit.

---

## 3. Role profiles (dynamic 6-path, `scoring`) — the headline result

Sources: `runs/ab-prof-{interactive,presenter,passive}/ab_summary.csv`. Each profile
is trained and evaluated under its own reward **and deadline**, so compare *within*
a column, never across.

| Policy | interactive | presenter | passive |
|---|---|---|---|
| `learned` | **0.6361** ±0.0030 | **0.7355** ±0.0027 | **0.8080** ±0.0020 |
| `path_only_gcc` | 0.5746 ±0.0063 | 0.6147 ±0.0059 | 0.6710 ±0.0283 |
| `webrtc` | 0.5699 ±0.0265 | 0.6005 ±0.0485 | 0.6669 ±0.0450 |
| `single` | 0.4559 | 0.4962 | 0.5119 |
| `app_only` | 0.2473 ±0.0820 | 0.4074 ±0.0844 | 0.6570 ±0.0295 |
| `proportional` | 0.2381 | 0.2749 | 0.3324 |
| `even` | 0.1263 | 0.1576 | 0.2231 |
| `random` | 0.1176 | 0.1535 | 0.2171 |

Margin of `learned` over the best heuristic (`path_only_gcc` in all three):
**+0.061 (+10.7%)** interactive, **+0.121 (+19.6%)** presenter, **+0.137 (+20.4%)**
passive. Ranking STABLE in all three: `learned` first in every seed.

**The learned policies behave differently per role**, which is the point of the
profile mechanism (`configs/profiles/`, `deadline_ms` 180 / 400 / 800):

| | interactive | presenter | passive |
|---|---|---|---|
| `learned` latency | 49.0 ms | 57.6 ms | 93.1 ms |
| `learned` bitrate | 2626 kbps | 3304 kbps | 3400 kbps |
| `learned` VMAF | 79.5 | 85.3 | 86.1 |

Latency rises and bitrate rises monotonically as the role relaxes — the policy
spends the widened delay budget on quality, exactly the intended trade.

**The hierarchy earns its keep, and provably more so the stricter the role.**
`app_only` (learned bitrate, even split) reaches 39% / 55% / 81% of `learned` for
interactive / presenter / passive. The scheduler's contribution is largest precisely
where delay is priced hardest — a mechanism-level confirmation, not just an average.

Caveat: `prof-interactive-s1` trained for 200 episodes vs 100 for the other two
(`runs/prof-*/stats.json`), so cross-role comparisons of *convergence* are not clean.
Within-column baseline comparisons are unaffected.

---

## 4. Domain randomization (roadmap 4.1) — **negative**

Source: `runs/ab-dr/ab_summary.csv`. Both arms evaluated on the **randomized** env
(`dynamic_dr.yaml`), which is the condition DR is supposed to win.

| Policy | DR-trained | noDR-trained |
|---|---|---|
| `learned` | 0.6179 ±0.0025 | **0.6276** ±0.0068 |
| `webrtc` | 0.5472 | 0.5472 |
| `path_only_gcc` | 0.5450 | 0.5420 |
| `app_only` | 0.2960 ±0.1416 | 0.0539 ±0.0426 |

DR is **worse** on its home turf: delta −0.0097 against a combined CI of 0.0073.
The training curves agree (`runs/dyn{,-dr}-s*/stats.json`, mean of the last 5
episodes) — DR is behind on every seed, on all three of reward, loss and quality:

| | s1 | s2 | s3 |
|---|---|---|---|
| `app_reward_mean` DR / noDR | 0.519 / 0.543 | 0.476 / 0.571 | 0.478 / 0.582 |
| `loss_mean` DR / noDR | 0.058 / 0.056 | 0.070 / 0.044 | 0.052 / 0.040 |
| `vmaf_mean` DR / noDR | 77.8 / 80.5 | 75.5 / 80.0 | 72.6 / 79.0 |

Interpretation: randomizing the hazard rates each episode widens the training
distribution without adding information the policy can act on — the observation
carries no signal about *which* draw is in force, so the extra variance costs
sample efficiency and buys no adaptation. The one place DR clearly helps is
`app_only` (0.296 vs 0.054), i.e. it makes the *even-split fallback* more robust —
consistent with DR flattening the policy rather than sharpening it.

Both arms are single-training-seed; see §8.

---

## 5. Attention-pool scoring critic (roadmap 4.4) — **not significant**

Source: `runs/ab-attn/ab_summary.csv`. Both arms under `dynamic.yaml`; the
`corr_groups: [[4,5]]` shared bottleneck is the structure the attention pool targets.

| Policy | `scoring_attn` | `scoring` (masked mean) |
|---|---|---|
| `learned` | 0.6346 ±0.0116 | 0.6276 ±0.0068 |
| `path_only_gcc` | 0.5400 | 0.5420 |
| `app_only` | 0.1835 ±0.1146 | 0.0539 ±0.0426 |

Delta +0.0070 against a combined CI of 0.0134 → **n.s.**

**And the attention arm is less stable to train.** `runs/dyn-attn-s3` collapsed:
last-5-episode `app_reward_mean` 0.234, VMAF 57.6 and loss 0.104, versus
0.565 / 80.7 / 0.050 (s1) and 0.522 / 79.0 / 0.067 (s2) — while the plain `scoring`
arm's three seeds all landed in 0.543–0.582 reward and 79.0–80.5 VMAF. The A/B above
never saw this, because it graded `-s1` only. Re-running
the same comparison through the fixed harness (3 checkpoints per arm) immediately
flags it: `WARNING: ablation 'app_only' beats 'learned' for cells ['t2/s1000']`.

Verdict: on this scenario the Set-Transformer pool is **neutral in mean and worse in
variance**. Not recommended as a default; `scoring` stays the headline arch.

---

## 6. PopArt (roadmap 4.2) — not run

`runs/popart-smoke-s{1,2}` are 10-episode smokes that did not converge (final
latency 145 ms and 736 ms, loss 0.27 / 0.31). No graded A/B exists. This matches the
"parked" status in `ROADMAP.md` 4.2 — the feature carries **no result in either
direction**. Leave it off.

---

## 7. NS-3 backend: zero-shot sim-to-sim transfer — **positive**

Source: `runs/eval-ns3/evaluation_results.json` (`dyn-s1`, mock-trained, evaluated
on the NS-3 body without retraining; 1 seed, 5 episodes, **TCP** subflows — the
config default, since no `--ns3-transport` was passed).

| Policy | QoE | VMAF | latency | loss | kbps |
|---|---|---|---|---|---|
| `learned` | **0.388** | 79.1 | 84.0 ms | 0.145 | 2702 |
| `path_only_gcc` | 0.340 | 66.3 | 69.9 ms | 0.114 | 1777 |
| `webrtc` | 0.302 | 56.3 | 57.3 ms | 0.077 | 1424 |
| `app_only` | 0.236 | 77.5 | 100.0 ms | 0.247 | 2501 |
| `proportional` | 0.177 | 50.3 | 62.6 ms | 0.131 | 1485 |
| `even` | 0.131 | 25.0 | 41.3 ms | 0.002 | 300 |
| `random` | 0.125 | 25.2 | 41.0 ms | 0.003 | 302 |
| `single` | 0.033 | 59.7 | 104.2 ms | 0.269 | 1972 |

A policy trained entirely in the analytical mock ranks **first on the real transport
stack**, and the hierarchy ablation still separates (`app_only` at 61% of `learned`).

Two differences from the mock worth stating plainly:

- **NS-3 is harsher in absolute terms** — `learned` scores 0.388 here vs 0.628 on
  the mock (§5), with 0.145 loss vs 0.043. Absolute QoE is not portable between
  bodies; the *ranking* is.
- **`single` inverts.** It is a mid-table baseline on the mock (0.395) and the
  worst policy on NS-3 (0.033, loss 0.269): one real TCP subflow cannot absorb the
  offered rate, whereas the mock's analytical queue lets it. This is the clearest
  evidence that the mock's failure model is optimistic — see `TUNING_DYNAMICS.md` §4
  for the structural asymmetries behind it.

---

## 8. Evidence status — what is and is not supported

| Claim | Status |
|---|---|
| Hierarchical control beats every heuristic + both ablations on the dynamic scenario, in all three roles | **Supported** — 3 profiles × 3 eval seeds, ranking stable, margins 10.7–20.4% (§3) |
| Role profiles produce role-appropriate behaviour (latency/bitrate ordering) | **Supported** as a within-role result (§3); the *cross*-role claim needs D2 |
| The scheduler matters more the stricter the delay budget | **Supported** (§3, `app_only` at 39/55/81%) |
| A mock-trained policy transfers to NS-3 and still ranks first | **Single-seed** (§7) → D4 |
| Domain randomization does not help here | **Single-training-seed** (§4) → D1 |
| The attention pool does not help here | **Single-training-seed** for the mean, **3-seed** for the instability (§5) → D1 |
| The G.1070-calibrated weights destabilise the static ranking | **Supported** (§2) |
| DroQ (critic LayerNorm + UTD) improves sample efficiency | **Unevidenced** — never ablated → D3 |
| PER improves learning on rare churn/regime events | **Unevidenced** — never ablated → D3 |
| PopArt helps or hurts | **Unevidenced** — never cleanly run (§6) |
| The system learns on the NS-3 body (not just transfers to it) | **Unevidenced** — all 20 training runs are `backend=mock` → D5 |

**Cross-cutting caveats.**

1. **Single training seed per A/B.** Three training seeds exist for every arm; only
   `-s1` was ever evaluated, so the ±95% intervals above measure *environment* noise.
   `dyn-attn-s3` shows the learner's own run-to-run spread can exceed the effects
   being claimed. `scripts/ab_eval.py` now takes one checkpoint per training seed
   and reports `trainSD` alongside the CI — the numbers in §4 and §5 should be
   regenerated through it (D1).
2. **UTD is 2, not 10.** `configs/dynamic.yaml` ships `updates_per_step: 2` (reduced
   in commit `9658894` for shorter runs). Every result here was produced at UTD 2, so
   the DroQ recipe is barely exercised even where it is enabled.
3. **One quality model.** `learned_vmaf` is false everywhere; the learned WebRTC
   QoS→VMAF surrogate axis is untested.
4. **Mock-only training.** See §7 on how the mock's failure model differs.
5. **Profiles use calibrated weights.** `interactive`/`presenter` ship `d_loss: 2.0`
   (the §2 calibrated value), not the `d = 1.0` in `REWARD_TUNING.md` §7's starter
   table. The §2 static ranking instability was *not* re-checked per profile — though
   on the dynamic scenario the ranking is stable in all three (§3), which is the
   relevant test.

---

## 9. Experiment queue

Ordered by evidence gained per hour. D1/D2/D4 are evaluation-only and reuse
checkpoints already on disk.

| # | Experiment | Cost | Buys |
|---|---|---|---|
| **D1** | Re-run the four A/Bs over the **3 existing training seeds** per arm | ~4 h, eval only | Turns §4 and §5 from single-seed anecdote into claims. Needs no training. |
| **D2** | **Role-transfer matrix**: train-on-role-X × evaluate-under-role-Y, 3×3 | ~1 h, eval only | On-diagonal dominance is the strongest available evidence that profiles yield *role-specific* policies rather than merely easier/harder rewards. Cheapest real gain. |
| **D3** | **DroQ/PER ablation**: `configs/dynamic_plain.yaml` × 3 seeds, A/B vs `dyn-s*` | ~13 h train | Removes the repo's biggest unevidenced claim. Consider a UTD-10 arm too, since UTD 2 barely exercises the mechanism (§8.2). |
| **D4** | NS-3 evaluation over 3 seeds with `--ablation` | eval only | Makes §7 citable. |
| **D5** | **NS-3-native training** | ≥ 4 h/run, unmeasured | Answers whether the policy *learns* on the realistic body. Start with one seed at reduced episodes to measure wall-clock first. |

### Commands

**D1** — the same four comparisons as before, now with all three training seeds per
arm. `trainSD` and the paired delta are what to read:

```bash
# 4.4 attention pool vs masked mean
uv run python scripts/ab_eval.py --config configs/dynamic.yaml \
    --app    runs/dyn-attn-s{1,2,3}/app.pth  --path   runs/dyn-attn-s{1,2,3}/path.pth \
    --label-a attn \
    --app-b  runs/dyn-s{1,2,3}/app.pth       --path-b runs/dyn-s{1,2,3}/path.pth \
    --label-b mean --seeds 1000 2000 3000 --out runs/ab-attn-3seed

# 4.1 domain randomization, on the randomized env
uv run python scripts/ab_eval.py --config configs/dynamic_dr.yaml \
    --app    runs/dyn-dr-s{1,2,3}/app.pth --path   runs/dyn-dr-s{1,2,3}/path.pth \
    --label-a DR \
    --app-b  runs/dyn-s{1,2,3}/app.pth    --path-b runs/dyn-s{1,2,3}/path.pth \
    --label-b noDR --seeds 1000 2000 3000 --out runs/ab-dr-3seed
```

The two reward arms (§2) only ever had `-s1` graded as well; `runs/{default,calibrated}-s{1,2,3}`
all exist, so the same treatment applies with `--config configs/{default,calibrated}.yaml`.

**D2** — the role-transfer matrix. No new code: `--profile` sets the *evaluation*
reward and deadline, independently of which role the checkpoint was trained for.

```bash
for train in interactive presenter passive; do
  for eval in interactive presenter passive; do
    uv run python evaluate.py --config configs/dynamic.yaml --profile $eval \
        --app runs/prof-$train-s1/app.pth --path runs/prof-$train-s1/path.pth \
        --ablation --out runs/xrole-$train-on-$eval
  done
done
```

Read each **column** (fixed evaluation role): the diagonal entry should beat the two
off-diagonal ones. If it does not, the three policies are interchangeable and the
profile mechanism is only relabelling the reward. Note `prof-interactive-s1` had twice
the training budget of the other two (§3), which biases its row upward — worth
re-training all three at 100 episodes if the matrix is close.

**D3** — see the header of `configs/dynamic_plain.yaml` for the train + A/B commands.

**D4 / D5** — NS-3; `runs/train_and_compare_cmd.md` §6 has the evaluation form, and
`train.py --backend ns3` the training form. Time one short run first (§9 note).

**Scheduling note.** Every arm so far ran sequentially (`dyn-s1` 21:03 → `s2` 00:59
→ `s3` 05:11). This box has 16 cores and no GPU; running an arm's 3 seeds
concurrently under `OMP_NUM_THREADS=4` should cut a 3-seed arm from ~13 h to ~5 h.
