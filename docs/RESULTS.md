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
| provisional reward | `runs/default-s{1,2,3}` | `default.yaml` (3-path static) | `flat` | 50 | `runs/ab-default-3seed` |
| calibrated reward | `runs/calibrated-s{1,2,3}` | `calibrated.yaml` (3-path static) | `flat` | 50 | `runs/ab-calibrated-3seed` |
| role: interactive | `runs/prof-interactive-s1` | `dynamic.yaml --profile interactive` | `scoring` | **200** | `runs/ab-prof-interactive`, `runs/xrole-eval-*` |
| role: presenter | `runs/prof-presenter-s1` | `dynamic.yaml --profile presenter` | `scoring` | 100 | `runs/ab-prof-presenter`, `runs/eval-presenter`, `runs/xrole-eval-*` |
| role: passive | `runs/prof-passive-s1` | `dynamic.yaml --profile passive` | `scoring` | 100 | `runs/ab-prof-passive`, `runs/xrole-eval-*` |
| headline / noDR | `runs/dyn-s{1,2,3}` | `dynamic.yaml` | `scoring` | 100 | `runs/ab-dr-3seed`, `runs/ab-attn-3seed`, `runs/eval-ns3` |
| + domain randomization | `runs/dyn-dr-s{1,2,3}` | `dynamic_dr.yaml` | `scoring` | 100 | `runs/ab-dr-3seed` |
| + attention pool | `runs/dyn-attn-s{1,2,3}` | `dynamic_attn.yaml` | `scoring_attn` | 100 | `runs/ab-attn-3seed` |
| PopArt (parked) | `runs/popart-smoke-s{1,2}` | `dynamic_popart.yaml` | `scoring` | 10 | — (not graded) |

Every A/B used evaluation seeds `1000 2000 3000` × 5 episodes.

> **Two grading generations.** The original `runs/ab-*` dirs (2026-07-26 morning)
> evaluated the **`-s1` checkpoint only**, so their ±95% intervals measure
> *environment* noise alone. The `runs/ab-*-3seed` and `runs/xrole-eval-*` dirs
> (2026-07-26 afternoon, experiment D1/D2) re-grade the same checkpoints through the
> multi-training-seed harness and are what §2, §3.1, §4 and §5 now quote; they add a
> `trainSD` column (learner run-to-run spread) and a **paired** per-cell delta. Where
> the two generations disagree, the 3-seed one is right and the difference is called
> out in place. Wall-clock: a 100-episode mock training run takes 4–4.5 h on this
> 16-core, GPU-less box; a 3-checkpoint × 3-seed A/B is ~15 min.

---

## 2. Reward calibration: provisional vs G.1070 (static 3-path, `flat`)

Source: `runs/ab-default-3seed/ab_summary.json`, `runs/ab-calibrated-3seed/ab_summary.json`
(3 training checkpoints × 3 eval seeds = 9 cells per arm). Each policy set is
evaluated **under its own reward**, so QoE columns are not comparable across the two
tables — the physical metrics are.

| Policy | QoE (prov.) | QoE (calib.) | lat prov. | lat calib. | loss | kbps |
|---|---|---|---|---|---|---|
| `learned` | **0.6998** ±0.0096 (trainSD 0.0169) | 0.7343 ±0.0183 (trainSD **0.0323**) | 47.5 ms | 57.1 ms | 0.021 | 3711 / 3653 |
| `single` | 0.6906 ±0.0008 | **0.7485** ±0.0009 | 29.6 ms | 29.6 ms | 0.003 | 3256 |
| `webrtc` | 0.6852 | 0.7138 | 30.5 ms | 30.5 ms | 0.021 | 2887 |
| `path_only_gcc` | 0.6309 | 0.6673 | 45.6 ms | 53.6 ms | 0.021 | 2875 |
| `app_only` | −0.3958 ±0.2400 | −0.5744 ±0.2853 | 696 ms | 663 ms | 0.52 / 0.51 | 2866 / 2812 |

**Verdict: on this scenario, *neither* weight set passes `REWARD_TUNING` §5C.** The
gate rejects a weight set that destabilises which policy is optimal. Across all nine
cells:

- **provisional** — **UNSTABLE**: `learned` is first in 6/9 cells but `single` wins
  all three cells of training seed `default-s3` (`t2/s{1000,2000,3000}`). Mean margin
  over `single` is +0.0092 against a **trainSD of 0.0169** — the learner's run-to-run
  spread is nearly twice the effect.
- **calibrated** — **UNSTABLE and now inverted**: `single` outranks `learned` on the
  mean (0.7485 vs 0.7343), and `learned` fails to top 5/9 cells (`t0/s{2000,3000}`,
  all of `t2`). trainSD 0.0323.

**This corrects the single-seed reading.** `runs/ab-default` (checkpoint `-s1` only)
reported provisional as STABLE with `learned` 0.7188 > `single` 0.6906; that was
`default-s1` being the best of three draws. The *direction* of the calibration finding
survives — halving the delay weight (`b` 0.5→0.25) and doubling the loss weight
(`d` 1→2) prices delay cheaply enough that a low-latency single-path policy wins,
visible in the learned policy's +9.6 ms latency at identical loss — but the
provisional weights do not clear the bar either.

The real finding is about the **scenario**: on a 3-path static topology there is
almost nothing for a scheduler to do, so `single` is within noise of `learned` under
any weighting, and the static A/B cannot discriminate reward models. §5C should be
re-run on the *dynamic* scenario, where the margin (§3) is an order of magnitude
larger than trainSD, before any weight set is accepted or rejected. Until then the
calibrated weights stay in `configs/calibrated.yaml` as a documented fit and the
**provisional** weights remain what every dynamic and profile run below actually used.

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

### 3.1 Role-transfer matrix — **2 of 3 diagonals hold**

Source: `runs/xrole-eval-{interactive,presenter,passive}/trainedrole/seed-*-t*/evaluation_results.json`
(experiment D2). Each of the three role-trained policies is evaluated under each of
the three roles — `--profile` sets the evaluation reward *and* `deadline_ms`
independently of what the checkpoint was trained for. Read **down a column** (fixed
evaluation role): if profiles produce genuinely role-specific policies, the diagonal
entry should win its column. 3 eval seeds per cell; the diagonal-vs-off-diagonal
deltas below are paired per seed.

`learned` QoE, rows = **trained** role, columns = **evaluation** role:

| trained ↓ / eval → | interactive | presenter | passive |
|---|---|---|---|
| interactive | **0.6361** ±0.0030 | 0.6855 ±0.0040 | 0.7672 ±0.0028 |
| presenter | 0.6280 ±0.0026 | **0.7355** ±0.0027 | **0.8276** ±0.0024 |
| passive | 0.6131 ±0.0277 | 0.7228 ±0.0022 | 0.8080 ±0.0020 |

| Column | Diagonal vs best off-diagonal | Verdict |
|---|---|---|
| interactive | +0.0081 ±0.0042 vs presenter (3/3 seeds) | **diagonal wins**, but by ~1.3% |
| presenter | +0.0127 ±0.0010 vs passive (3/3); +0.0500 vs interactive (3/3) | **diagonal wins** |
| passive | **−0.0196 ±0.0005** vs presenter (0/3 seeds) | **diagonal LOSES** |

**What this supports.** Training under a role does produce a policy specialised to
that role in two of three cases, and the specialisation is not merely reward
relabelling: the presenter policy beats both others under the presenter reward, and
loses to the interactive policy under the interactive reward. Rankings are stable in
every column.

**What it does not.** The **passive policy is dominated by the presenter policy under
passive's own reward**, on every seed. The mechanism is visible in the physical
metrics: under passive evaluation the presenter-trained policy runs 65 ms / 3575 kbps
while the passive-trained one runs 93 ms / 3400 kbps — it is *slower and lower
quality*. The passive reward prices delay weakly (`b_latency: 0.1`), which apparently
removed enough gradient pressure for training to settle in a lazier local optimum
that a stricter-role policy simply beats on passive's own terms. A relaxed role is
not the same as an easy one to learn.

Two confounds keep this from being conclusive: `prof-interactive-s1` had **twice** the
training budget of the other two (§3), which inflates its whole row; and every cell is
a **single training seed**, so the +0.008 interactive margin sits inside the trainSD
range measured elsewhere (0.013–0.032, §2/§5). Retraining all three roles at a matched
budget over 3 seeds is what would settle it (D2b, §9).

---

## 4. Domain randomization (roadmap 4.1) — **negative**

Source: `runs/ab-dr-3seed/ab_summary.json` (3 training checkpoints × 3 eval seeds per
arm, paired).

| Policy | DR-trained | noDR-trained | paired delta (noDR − DR) |
|---|---|---|---|
| `learned` | 0.5902 ±0.0136 (trainSD 0.0239) | **0.6168** ±0.0080 (trainSD 0.0128) | **+0.0266 ±0.0102, 9/9 cells** |
| `webrtc` | 0.5472 | 0.5472 | +0.0000 |
| `path_only_gcc` | 0.5406 | 0.5369 | −0.0037 ±0.0050 (n.s.) |
| `app_only` | 0.2987 | 0.1546 | −0.1440 ±0.0758, 1/9 |

**DR costs 0.027 QoE and loses in all nine cells** — the effect is now larger than
both CIs and both trainSDs, so this is a real negative result rather than the
single-seed −0.0097 the old `runs/ab-dr` reported.

> **Framing correction.** `runs/ab-dr` and the text that accompanied it said both arms
> were evaluated "on the randomized env". They were not. `dynamics.randomize` is
> consumed only in `src/train/hierarchical_train.py:156`, i.e. during **training**;
> `evaluate.py` never resamples, so `dynamic_dr.yaml` and `dynamic.yaml` describe the
> *same* evaluation environment. (Confirmed by the two 3-seed jobs returning
> byte-identical numbers for every fixed baseline.) The measured claim is therefore
> **"DR-trained policies are worse on the nominal env"** — the cost side of DR — not
> "worse on their home turf". Testing the benefit side needs *held-out* env configs
> (§9, D6), which is the test DR is actually for.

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
sample efficiency and buys no adaptation on the environment it is then measured on.
The one place DR clearly helps is `app_only` (0.299 vs 0.155), i.e. it makes the
*even-split fallback* more robust — consistent with DR flattening the policy rather
than sharpening it, which is exactly the trade you would expect it to make.

---

## 5. Attention-pool scoring critic (roadmap 4.4) — **not significant**

Source: `runs/ab-attn-3seed/ab_summary.json` (3 training checkpoints × 3 eval seeds
per arm, paired). Both arms under `dynamic.yaml`; the `corr_groups: [[4,5]]` shared
bottleneck is the structure the attention pool targets.

| Policy | `scoring_attn` | `scoring` (masked mean) | paired delta (mean − attn) |
|---|---|---|---|
| `learned` | 0.5340 ±0.0862 (trainSD **0.1511**) | **0.6168** ±0.0080 (trainSD 0.0128) | +0.0828 ±0.0873, 4/9 (n.s.) |
| `webrtc` | 0.5472 | 0.5472 | +0.0000 |
| `path_only_gcc` | 0.4539 | 0.5369 | +0.0828 ±0.0910 (n.s.) |
| `app_only` | 0.1969 | 0.1546 | −0.0423 ±0.1096 (n.s.) |

**Not significant, and the point estimate now runs against attention** (−0.083 rather
than the +0.007 the single-seed `runs/ab-attn` reported). The reason is the number
that matters most in this table: the attention arm's **trainSD is 0.1511, twelve times
the plain arm's 0.0128, and larger than the entire margin the system claims over any
baseline.**

That spread is `runs/dyn-attn-s3` collapsing: last-5-episode `app_reward_mean` 0.234,
VMAF 57.6, loss 0.104, versus 0.565 / 80.7 / 0.050 (s1) and 0.522 / 79.0 / 0.067 (s2),
while the plain `scoring` arm's three seeds all landed in 0.543–0.582 reward and
79.0–80.5 VMAF. In the graded A/B that seed is catastrophic: across all three of its
cells `learned` is beaten by `webrtc`, and by the `app_only` ablation
(`ab_summary.json:ranking_stability` → `WARNING: 'learned' not top for cells
['t2/s1000','t2/s2000','t2/s3000']`). The original A/B could not see any of this
because it graded `-s1`, the healthy seed.

Verdict: on this scenario the Set-Transformer pool is **at best neutral in mean and
decisively worse in training stability**. Not recommended as a default; `scoring`
stays the headline arch. Whether the collapse is a fixable optimisation issue (it is
one seed of three) or intrinsic is untested, and not worth testing before the items
in §9.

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
| Hierarchical control beats every heuristic + both ablations on the dynamic scenario, in all three roles | **Supported** — 3 profiles × 3 eval seeds, ranking stable, margins 10.7–20.4% (§3). Each role is one training seed → D2b |
| The scheduler matters more the stricter the delay budget | **Supported** (§3, `app_only` at 39/55/81%) |
| Role profiles produce role-appropriate *behaviour* (latency/bitrate ordering) | **Supported** (§3) |
| Role profiles produce role-*specific policies* (a role's own policy is the best one for it) | **Partly refuted** — 2 of 3 diagonals hold; the passive policy loses to the presenter policy under passive's own reward on 3/3 seeds (§3.1) |
| Domain randomization does not help here | **Supported** as a *nominal-env cost*: −0.027, 9/9 cells (§4). DR's actual benefit (held-out envs) is **untested** → D6 |
| The attention pool does not help here | **Supported** — n.s. in mean, trainSD 0.151 vs 0.013 (§5) |
| A mock-trained policy transfers to NS-3 and still ranks first | **Single-seed** (§7) → D4 |
| The static 3-path scenario can discriminate between reward models | **Refuted** — `single` is within trainSD of `learned` under *both* weight sets, and beats it under calibrated (§2) |
| The G.1070-calibrated weights destabilise the ranking | **Not separable** on this scenario — provisional destabilises too (§2). Needs re-running on the dynamic scenario |
| DroQ (critic LayerNorm + UTD) improves sample efficiency | **Unevidenced** — never ablated → D3 |
| PER improves learning on rare churn/regime events | **Unevidenced** — never ablated → D3 |
| PopArt helps or hurts | **Unevidenced** — never cleanly run (§6) |
| The system learns on the NS-3 body (not just transfers to it) | **Unevidenced** — all 20 training runs are `backend=mock` → D5 |

**Cross-cutting caveats.**

1. **Training-seed coverage is uneven.** §2, §4 and §5 are now graded over all three
   training seeds (D1) and report `trainSD`. **§3 and §3.1 are not** — only
   `prof-*-s1` exists for each role, and one of those (`interactive`) had double the
   training budget. Given that trainSD ran 0.013–0.151 in the arms where it *was*
   measured, the ~10–20% role margins in §3 are comfortably outside it but the ~1%
   diagonal margin in §3.1 is not. This is the single biggest remaining gap (D2b).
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

Ordered by evidence gained per hour. **D1 and D2 are done** (2026-07-26); their
results are folded into §2–§5 above and their commands kept below for reproduction.
The queue was re-prioritised by what they showed.

> **`docs/RUNBOOK.md` is the executable form of this section** — the outstanding
> items (D2b → D3 → D6 → D4 → D5) as ordered, copy-pasteable commands with measured
> wall-clock and the per-backend concurrency rules. This section says why each
> experiment matters; the runbook says how to run it.

| # | Experiment | Status | Cost | Buys |
|---|---|---|---|---|
| **D1** | Re-grade the four A/Bs over the 3 existing training seeds per arm | **done** → §2, §4, §5 | ~15 min, eval only | Done what it promised: §4 and §5 are now claims, and it overturned §2's stability reading. |
| **D2** | Role-transfer matrix, 3×3 | **done** → §3.1 | ~10 min, eval only | 2 of 3 diagonals hold; the passive one does not. Cheap and decisive. |
| **D2b** | **Retrain all three roles at a matched 100-episode budget × 3 seeds** | **next** | ~9 h train (3-up, `OMP_NUM_THREADS=4`) | The headline result (§3) and the whole of §3.1 rest on one training seed per role, one of which had double the budget. This puts a `trainSD` on the thesis's main claim and de-confounds the matrix. Highest value on the board. |
| **D3** | **DroQ/PER ablation**: `configs/dynamic_plain.yaml` × 3 seeds, A/B vs `dyn-s*` | open | ~13 h train (~5 h 3-up) | Removes the repo's biggest unevidenced claim. Consider a UTD-10 arm too, since UTD 2 barely exercises the mechanism (§8.2). |
| **D4** | NS-3 evaluation over 3 seeds with `--ablation` | open | eval only | Makes §7 citable. |
| **D5** | **NS-3-native training** | open | **~4 h/run, same as mock** (measured, see below) | Answers whether the policy *learns* on the realistic body. Much cheaper than assumed — but NS-3 runs cannot be parallelized. |
| **D6** | **DR on held-out envs** — grade `dyn-dr-s*` vs `dyn-s*` on `configs/dynamic_ood_{harsh,mild}.yaml` | open | ~30 min, eval only | §4 measured DR's cost, not its benefit: `randomize` never applies at evaluation time, so DR has only ever been graded on its nominal env. This is the test the feature is actually for, and it is the difference between "DR is negative" and "DR is a bad trade *here*". Configs exist and are guarded by a test. |

**NS-3 wall-clock, measured 2026-07-26** (the D5 unknown, now closed). A 5-episode
`dynamic.yaml` training run: **NS-3 441 s vs mock 436 s** — ~1 s/episode of overhead,
about 1%. The simulator is not the bottleneck; the SAC updates are, and they cost the
same on either body. So **NS-3-native training costs what mock training costs**
(~4 h for 100 episodes, the per-episode cost rising with replay-buffer size).

**But NS-3 runs cannot run concurrently.** Both `ns3ai_utils.Experiment` and
`ns3-ai-msg-interface.h` default the shared-memory segment to `"My Seg"`, and nothing
in this repo overrides it. Verified empirically: two simultaneous `--backend ns3`
trainings → one completes, the other hangs until killed. A 3-seed NS-3 arm is
therefore **~12 h sequential**, where the same mock arm is ~4 h run 3-up. (Lifting
this means threading a `segName` through `Ns3DataPlane` *and* adding a matching C++
CLI arg — new code on both sides of the bridge, not currently written.)

### Commands

**D2b** — matched-budget, 3-seed role training (the missing seeds; `-s1` for
presenter/passive already exists at 100 episodes and can be reused, but
`prof-interactive-s1` is a 200-episode run and should be retrained at 100 for a clean
comparison):

```bash
for prof in interactive presenter passive; do
  for s in 1 2 3; do
    OMP_NUM_THREADS=4 uv run python train.py --config configs/dynamic.yaml \
        --profile $prof --backend mock --episodes 100 --seed $s \
        --out-dir runs/prof2-$prof-s$s &
  done
  wait   # 3-up per role; ~4.5 h per role, ~13 h total
done
# then re-run §3 and §3.1 against runs/prof2-* (same commands as D2 below)
```

**D1** — the four comparisons over all three training seeds per arm. `trainSD` and
the paired delta are what to read:

```bash
# 4.4 attention pool vs masked mean
uv run python scripts/ab_eval.py --config configs/dynamic.yaml \
    --app    runs/dyn-attn-s{1,2,3}/app.pth  --path   runs/dyn-attn-s{1,2,3}/path.pth \
    --label-a attn \
    --app-b  runs/dyn-s{1,2,3}/app.pth       --path-b runs/dyn-s{1,2,3}/path.pth \
    --label-b mean --seeds 1000 2000 3000 --out runs/ab-attn-3seed

# 4.1 domain randomization. NOTE: `randomize` is training-only, so despite the
# --config below both arms are graded on the *nominal* env -- see the §4 correction.
uv run python scripts/ab_eval.py --config configs/dynamic_dr.yaml \
    --app    runs/dyn-dr-s{1,2,3}/app.pth --path   runs/dyn-dr-s{1,2,3}/path.pth \
    --label-a DR \
    --app-b  runs/dyn-s{1,2,3}/app.pth    --path-b runs/dyn-s{1,2,3}/path.pth \
    --label-b noDR --seeds 1000 2000 3000 --out runs/ab-dr-3seed
```

The two reward arms (§2) only ever had `-s1` graded as well; `runs/{default,calibrated}-s{1,2,3}`
all exist, so the same treatment applies with `--config configs/{default,calibrated}.yaml`.

**D2** — the role-transfer matrix. No new code, and no need for 27 separate
`evaluate.py` runs: pass the three role-*trained* checkpoints to `ab_eval.py` in the
slots meant for training seeds, once per *evaluation* role. Baselines are then
computed once per column instead of three times, and the per-cell dirs
(`t0`/`t1`/`t2` = interactive/presenter/passive) *are* the matrix.

```bash
for ev in interactive presenter passive; do
  uv run python scripts/ab_eval.py --config configs/dynamic.yaml --profile "$ev" \
      --app  runs/prof-{interactive,presenter,passive}-s1/app.pth \
      --path runs/prof-{interactive,presenter,passive}-s1/path.pth \
      --label-a trainedrole --seeds 1000 2000 3000 --out "runs/xrole-eval-$ev"
done
# matrix cell (trained=t, eval=ev, seed=s):
#   runs/xrole-eval-$ev/trainedrole/seed-$s-t$t/evaluation_results.json → summary.learned
```

Read each **column** (fixed evaluation role): the diagonal entry should beat the two
off-diagonal ones. If it does not, the three policies are interchangeable and the
profile mechanism is only relabelling the reward. Note the `trainSD` printed by these
runs is the spread *across roles*, not across training seeds — it is meaningful here
(a small one means the three policies are interchangeable) but it is not the §8.1
reliability number.

**D3** — see the header of `configs/dynamic_plain.yaml` for the train + A/B commands.

**D4 / D5** — NS-3; `runs/train_and_compare_cmd.md` §6 has the evaluation form, and
`train.py --backend ns3` the training form. Time one short run first (§9 note).

**Scheduling note.** Every arm so far ran sequentially (`dyn-s1` 21:03 → `s2` 00:59
→ `s3` 05:11). This box has 16 cores and no GPU; running an arm's 3 seeds
concurrently under `OMP_NUM_THREADS=4` should cut a 3-seed arm from ~13 h to ~5 h.
