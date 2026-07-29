# Results — the evidence ledger

What the experiments in the `RUNBOOK.md` appendix actually produced (executed
2026-07-24 → 2026-07-28). Companion to `docs/ROADMAP.md` (the plan) and
`docs/EXPERIMENTS.md` (the space of things that *can* be run); this file is the record
of what *was* run and what it showed — including the negative results, of which there
are now more than positive ones.

**Rule for this file:** every number cites the artifact it came from. Nothing here
is an estimate. Where the evidence does not support a claim, §8 says so.

**Start here.** §8 is the one-screen evidence ledger — every claim with its current
status. Two sections carry findings that are not about any single feature:

* **§11** — the methodological finding that emerged from writing the rest: four results
  in this file were retracted or narrowed once they were re-run over three training
  seeds instead of one, and two of the four had originally been reported from the most
  favourable cell available.
* **§7.2 / §7.3** — mock QoE and NS-3 QoE are **uncorrelated across training seeds**
  (ρ = −0.086, n = 6), and §7.3 says why: the variable that decides the NS-3 outcome is
  delay-weighted allocation, which the mock's queue model compresses to a 1.9 ms band.
  This bounds what every mock-only result in this file can claim.

The largest *positive* effect measured anywhere is **§12** (the `scoring` path head:
+0.231 paired, 9/9 cells), not any of the tuning knobs.

---

## 1. Provenance

All training was on the **mock** backend with the **log-VMAF** quality curve
(`learned_vmaf: false`); the NS-3 body appears only in §7 (and §7.2, which is where that choice is shown to matter most). Sources: each run's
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
| headline seeds 4–6 | `runs/dyn-s{4,5,6}` | `dynamic.yaml` | `scoring` | 100 | `runs/ab-ns3-6seed`, `runs/ab-mock-6seed` |
| flat path head (W5) | `runs/flat-s{1,2,3}` | `dynamic_flat.yaml` | **`flat`** | 100 | `runs/ab-w5-arch` |
| DroQ/PER off (D3) | `runs/plain-s{1,2,3}` | `dynamic_plain.yaml` | `scoring` | 100 | `runs/ab-d3-flags` |
| intent, per-path (W1) | `runs/intent-pp-s{1..6}` | `dynamic_intent.yaml` | `scoring` | 100 | `runs/ab-intent-pp-*`, `runs/ab-intent6-pp-*` |
| intent, global (W1) | `runs/intent-gl-s{1..6}` | `dynamic_intent_glob.yaml` | `scoring` | 100 | `runs/ab-intent-gl-*`, `runs/ab-intent6-gl-*` |
| roles @ matched budget (D2b) | `runs/prof2-{interactive,presenter,passive}-s{1,2,3}` | `dynamic.yaml --profile <role>` | `scoring` | 100 | `runs/ab-prof2-ev*-tr*` |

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

**On the "re-fit against real visited traces".** It was *attempted* in the original
batch and silently produced the synthetic answer: `--runs` pointed at `runs/ab-reward`,
a directory no step ever created, and `corpus_from_runs` globbed nothing and returned
an empty corpus — leaving a report byte-identical to the synthetic one. That failure
mode is now a hard error (`calibrate_reward.py` exits non-zero if `--runs` yields no
samples). Re-run against real traces (1200 samples from
`runs/ab-attn-3seed/attn/seed-1000-t0`), the fit lands on the **same** `b = c = 0.25,
d = 2.0` as the synthetic corpus — so the fit itself is not corpus-sensitive, and
`configs/calibrated.yaml` stands either way. The §5C problem above is about the
*scenario*, not the corpus.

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

### 3.2 D2b confirms the headline at three training seeds

Source: the diagonal cells of `runs/ab-prof2-ev{role}-tr{role}/ab_summary.json`
(3 training seeds × 3 eval seeds each). §3 above is one training seed per role, with a
doubled budget on `interactive`; this is the matched-budget, seed-honest version of the
same table. `learned` QoE `[trainSD]`:

| Policy | interactive | presenter | passive |
|---|---|---|---|
| `learned` | **0.6352** [0.019] | **0.7192** [0.018] | **0.8095** [0.023] |
| `path_only_gcc` (ablation) | 0.5737 [0.000] | 0.6074 [0.009] | 0.6770 [0.006] |
| `webrtc` (best pure heuristic) | 0.5699 [0.000] | 0.6005 [0.000] | 0.6669 [0.000] |
| `single` | 0.4559 | 0.4962 | 0.5119 |
| `app_only` (ablation) | 0.2200 [0.044] | 0.4410 [0.033] | 0.6822 [0.018] |
| `proportional` | 0.2381 | 0.2749 | 0.3324 |
| `even` | 0.1263 | 0.1576 | 0.2231 |
| `random` | 0.1176 | 0.1535 | 0.2171 |

**The headline result survives.** Margin of `learned` over the best pure heuristic
(`webrtc`): **+11.5% / +19.8% / +21.4%** — within a point of §3's single-seed
+10.7% / +19.6% / +20.4%. Over the stronger `path_only_gcc` *ablation*:
+10.7% / +18.4% / +19.6%. Every margin is an order of magnitude above the 0.018–0.023
trainSD. `learned` is first in **9/9** presenter and passive cells and **8/9**
interactive cells (`path_only_gcc` wins `t2/s3000`).

The scheduler-value trend also survives: `app_only` reaches **35% / 61% / 84%** of
`learned` as the deadline relaxes (§3 reported 39 / 55 / 81 at one seed) — same
monotone ordering, same interpretation.

> **Terminology fix.** §3 calls `path_only_gcc` "the best heuristic". It is not a
> heuristic — it is an *ablation* containing the learned Path agent under a GCC bitrate
> driver. The best genuinely hand-written policy is `webrtc`. Both margins are given
> above so the claim can be stated either way without ambiguity; the thesis should quote
> the `webrtc` margin when it says "beats every heuristic" and the `path_only_gcc`
> margin when it says "beats both ablations".

---

### 3.1 Role-transfer matrix — **2 of 3 diagonals hold** (SUPERSEDED by §10.4.1)

> **Stale.** This is experiment D2: one training seed per cell, with a doubled budget
> on `prof-interactive-s1`. D2b (3 seeds, matched 100-episode budget) has now run and
> **overturns it** — see §10.4.1. The numbers below are kept because the old T2 bar
> (0.6361 / 0.7355 / 0.8276) is quoted in `THESIS_BRIEF.md` §2 and needs a traceable
> origin. Do not cite them as current.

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

### 4.1 D6 — the benefit side, on **held-out** environments: still negative

Source: `runs/ab-d6-dynamic_ood_{mild,harsh}/ab_summary.json` (3 training checkpoints ×
3 eval seeds per arm, paired, 5 episodes). Both arms are evaluated on env configs
neither was trained on — the test the caveat above says DR is actually for.

| held-out env | DR-trained [trainSD] | noDR-trained [trainSD] | paired delta (noDR − DR) | cells |
|---|---|---|---|---|
| `dynamic_ood_mild` | 0.6340 ±0.0143 [0.025] | **0.6673** ±0.0045 [0.008] | **+0.0333 ±0.0132** | **9/9** |
| `dynamic_ood_harsh` | −0.2855 ±0.2864 [**0.445**] | −0.1821 ±0.0862 [0.032] | +0.1033 ±0.2830 | 3/9 — **n.s.** |

**On the mild held-out env, DR loses in all nine cells by 0.033 — larger than both CIs
and both trainSDs.** This is the same sign and roughly the same size as the nominal-env
cost (§4, +0.027, 9/9). DR does not recover its cost when it is finally measured on the
generalization axis it exists to serve.

The harsh env settles nothing and should not be quoted as a DR result: both arms score
*negative* QoE, ranking stability is `False` in both, and DR's trainSD is **0.445** —
one training seed collapsed entirely. The honest statement is that `dynamic_ood_harsh`
is past the point where this measurement discriminates between policies at all. It is
still useful as the extreme row of the regime map (W4), just not as an A/B.

> **Strengthens thesis claim 6** (brief §1.3: "domain randomization is negative on the
> nominal env"). It can now read: *negative on the nominal env (−0.027, 9/9) and on a
> held-out env (−0.033, 9/9); on a harsher held-out env the comparison is
> uninformative and DR additionally shows a seed collapse.* This closes the "DR's
> actual benefit is untested" caveat in §8 — it was tested, and there isn't one.
> No claim is overturned; the existing one gets stronger and better scoped.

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

## 7. NS-3 backend: zero-shot sim-to-sim transfer — **positive** (SUPERSEDED by §7.1)

> **Stale.** This is one cell — `dyn-s1` at eval seed 1000 — and D4 (§7.1) now shows it
> is the single most favourable of the nine. `learned` does **not** rank first on NS-3
> at 3 training seeds × 3 eval seeds. Kept for provenance; do not cite as current.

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

### 7.1 D4 — at 3 training seeds, the ranking does **not** transfer

Source: `runs/ab-ns3-3seed/ab_summary.json` (3 training checkpoints × 3 eval seeds =
9 NS-3 cells, 5 episodes, TCP). Each cell is its own NS-3 process — see the runbook
note on why a single-process grid is impossible.

| policy | QoE | ±95% | trainSD | VMAF | lat (ms) | loss | kbps |
|---|---|---|---|---|---|---|---|
| `path_only_gcc` | **0.372** | 0.020 | **0.015** | 70.8 | 73.2 | 0.110 | 2023 |
| `learned` | 0.328 | 0.065 | **0.092** | 77.5 | 89.1 | 0.174 | 2540 |
| `webrtc` | 0.298 | 0.011 | 0.000 | 57.2 | 57.9 | 0.089 | 1404 |
| `app_only` | 0.285 | 0.031 | 0.022 | 76.0 | 94.8 | 0.192 | 2398 |
| `proportional` | 0.146 | 0.016 | 0.000 | 46.1 | 62.2 | 0.124 | 1276 |
| `even` | 0.132 | 0.001 | 0.000 | 25.0 | 40.9 | 0.003 | 301 |
| `random` | 0.127 | 0.001 | 0.000 | 25.2 | 40.2 | 0.002 | 303 |
| `single` | **−0.131** | 0.080 | 0.000 | 67.3 | 145.1 | 0.407 | 2848 |

Ranking **UNSTABLE**. `learned` tops only **4 of 9** cells; `path_only_gcc` beats it in
5 and `app_only` in 3. The mean gap to `path_only_gcc` is −0.044 against a combined
training-seed spread of ~0.093, so the correct statement is not "the heuristic wins" —
it is that **`learned` is no longer distinguishable from the best heuristic on NS-3.**

The variance is almost entirely *between training seeds*, and it is not subtle:

| | eval 1000 | eval 2000 | eval 3000 | mean | cells won |
|---|---|---|---|---|---|
| `dyn-s1` (t0) | **0.388** | 0.189 | 0.208 | 0.262 | 1/3 |
| `dyn-s2` (t1) | 0.333 | 0.290 | 0.245 | 0.289 | 0/3 |
| `dyn-s3` (t2) | **0.449** | **0.429** | **0.423** | **0.434** | 3/3 |
| `path_only_gcc` (all cells) | 0.340–0.404 | 0.330–0.349 | 0.380–0.411 | 0.372 | — |

**One training seed transfers cleanly (`dyn-s3`, wins 3/3); the other two do not.**
`path_only_gcc` meanwhile lands in 0.330–0.411 in every one of the nine cells — the
heuristic is robust across the sim-to-sim gap in a way the learned policy is not.

> **Overturns thesis claim 4** (brief §1.3: "Ranking transfers zero-shot to NS-3;
> absolute QoE does not; `single` inverts"). Split it in three:
> * **`single` inverts — CONFIRMED and stronger.** −0.131 at 3×3 (worst of eight, loss
>   0.407), vs +0.033 in the single-cell §7. The mock's optimistic failure model is the
>   best-supported finding in this section.
> * **Absolute QoE does not transfer — CONFIRMED.** 0.328 on NS-3 vs 0.628 on mock.
> * **Ranking transfers — REFUTED as stated.** It transferred for the one checkpoint
>   originally tested, at the one eval seed originally tested. The prose must become:
>   *sim-to-sim transfer is training-seed dependent; of three seeds, one retains its
>   first-place ranking on NS-3 and two fall to a GCC-driven heuristic scheduler.*
>
> Note the provenance: §7's cell is `seed-1000-t0` — `dyn-s1`'s **best** eval seed by a
> wide margin (0.388 vs 0.189 / 0.208). This is the third single-seed artifact this
> file has had to retract (§2's `default-s1`, §3.1's `prof-*-s1`, now §7's `dyn-s1`),
> and the pattern is consistent enough to be worth stating as a methodological finding
> in its own right rather than three separate corrections.

### 7.2 D4b — six training seeds: the refutation holds, and **mock rank does not predict NS-3 rank**

Source: `runs/ab-ns3-6seed/ab_summary.json` (6 training checkpoints × 3 eval seeds = 18
NS-3 cells) and its mock companion `runs/ab-mock-6seed/ab_summary.json` (same six
checkpoints, same eval seeds, mock backend). `dyn-s{4,5,6}` are `dynamic.yaml` at seeds
4/5/6, identical budget to `dyn-s{1,2,3}`.

| policy | QoE | ±95% | trainSD | VMAF | lat (ms) | loss | kbps |
|---|---|---|---|---|---|---|---|
| `path_only_gcc` | **0.380** | 0.018 | **0.024** | 71.3 | 73.0 | 0.107 | 2079 |
| `learned` | 0.348 | 0.044 | **0.081** | 77.0 | 86.4 | 0.155 | 2546 |
| `webrtc` | 0.298 | 0.008 | 0.000 | 57.2 | 57.9 | 0.089 | 1404 |
| `app_only` | 0.279 | 0.021 | 0.033 | 76.1 | 94.0 | 0.190 | 2401 |
| `proportional` | 0.146 | 0.011 | 0.000 | 46.1 | 62.2 | 0.124 | 1276 |
| `even` | 0.132 | 0.001 | 0.000 | 25.0 | 40.9 | 0.003 | 301 |
| `random` | 0.127 | 0.001 | 0.000 | 25.2 | 40.2 | 0.002 | 303 |
| `single` | **−0.131** | 0.055 | 0.000 | 67.3 | 145.1 | 0.407 | 2848 |

Doubling the training seeds moved every number by less than 0.02 and changed no verdict.
`learned` now tops **8 of 18** cells (4/9 at three seeds); the gap to `path_only_gcc` is
−0.032 against a `learned` trainSD of 0.081. §7.1 stands as written.

**The seed split is 3–3, and it is bimodal, not a spread.** Per training seed, mean QoE
over the three eval seeds, on both backends:

| checkpoint | mock QoE | NS-3 QoE | NS-3 cells won | transfers? |
|---|---|---|---|---|
| `dyn-s1` | 0.6276 (**best of 6**) | 0.262 (**worst of 6**) | 1/3 | no |
| `dyn-s2` | 0.6026 (worst of 6) | 0.289 | 0/3 | no |
| `dyn-s3` | 0.6203 | **0.434** | 3/3 | yes |
| `dyn-s4` | 0.6210 | **0.402** | 3/3 | yes |
| `dyn-s5` | 0.6150 | 0.273 | 0/3 | no |
| `dyn-s6` | 0.6170 | **0.426** | 1/3 | yes (mean) |
| — | mean 0.617, **SD 0.008** | mean 0.348, **SD 0.081** | 8/18 | 3 of 6 |

The NS-3 column is two clusters — {0.262, 0.273, 0.289} and {0.402, 0.426, 0.434} — with
nothing in between and `path_only_gcc` (0.380) sitting in the gap. That is what decides
each seed's verdict: the low cluster loses to the heuristic, the high cluster beats it.

**On the mock the same six policies are indistinguishable** (SD 0.008, range 0.025 —
smaller than a single arm's eval-seed CI). The 10× variance inflation appears only on
NS-3, and it is not a rescaling of the same ordering:

> **Spearman ρ(mock rank, NS-3 rank) = −0.086 over six seeds** (Pearson r = 0.170).
> Mock ranks `[6,1,4,5,2,3]`, NS-3 ranks `[1,3,6,4,2,5]`. The **best** mock checkpoint
> (`dyn-s1`) is the **worst** on NS-3; the worst mock checkpoint (`dyn-s2`) is mid-table.

This is the strongest form of the sim-to-real caveat this file can state, and it is a
new claim, not a restatement of §7.1:

> **Mock evaluation cannot be used to select a checkpoint for NS-3.** The correlation is
> not weak, it is absent. Any procedure that trains N seeds on the mock, picks the best
> by mock QoE, and reports it on NS-3 is — on this evidence — picking at random, and in
> the one case tested would have picked the worst of six. §7's original single-cell
> positive is exactly that failure mode caught in the act.

Two consequences for the chapter:
* Checkpoint selection must be done **on the target backend**, or not at all. Reporting a
  distribution over seeds (as §7.1/§7.2 do) is the honest alternative.
* The mock's low variance is itself the tell. An 0.008 spread across six independent
  learners is not a sign that training is reliable; it is a sign the mock does not
  resolve the differences between the policies that NS-3 does. Whatever separates
  `dyn-s3` from `dyn-s1` — 0.17 of QoE on NS-3 — the mock scores at 0.007.

**Not established:** *why* the split happens. The high cluster runs the higher bitrate
(2546 kbps mean vs `path_only_gcc`'s 2079) and pays for it in loss (0.155 vs 0.107), so
the plausible story is that half the seeds learn a split that survives real transport
queueing and half learn one tuned to the mock's analytical queue. That is a hypothesis,
and the cheapest test of it **fails to support it**.

`split_entropy` and `active_paths` are already recorded per cell, so no new runs were
needed. Mean split entropy (nats) of `learned`, per training seed, over the same 18 NS-3
cells — transferring seeds in bold:

| | `dyn-s1` | `dyn-s2` | **`dyn-s3`** | **`dyn-s4`** | `dyn-s5` | **`dyn-s6`** |
|---|---|---|---|---|---|---|
| NS-3 | 1.460 | 1.357 | **1.431** | **1.416** | 1.459 | **1.432** |
| mock | 1.449 | 1.429 | **1.414** | **1.467** | 1.459 | **1.444** |

`active_paths` is 4.87 for all six on NS-3 (4.75 on mock) — identical to three digits.
**The two clusters are not separated by how concentrated the split is.** The three
transferring seeds sit at 1.416–1.432, but so does nothing distinctive: the lowest
entropy of all six (`dyn-s2`, 1.357) does *not* transfer, and the two highest (`dyn-s1`,
`dyn-s5`) do not either. Aggregate concentration is a dead end, on both backends.

So the difference is not *how much* the policies spread traffic but *where and when* they
put it — which is a per-frame question the aggregates cannot reach. §7.3 asks it of the
per-frame traces and answers it: the axis is **queueing delay, not loss**, so the
"loss-tolerant split" hypothesis above is stated here only to be refuted below.


### 7.3 D7 — the mechanism: the transferring seeds are the ones that keep the network out of queue

Source: `scripts/split_forensics.py` over the per-frame `traces.learned` already stored in
the 18 NS-3 cells of `runs/ab-ns3-6seed/` and the 18 mock cells of `runs/ab-mock-6seed/`
(`runs/d7_split_forensics.json`). **No simulation was run** — this is a re-read of D4b's
artifacts.

Per training seed, mean over its three NS-3 eval cells. `srtt_alloc` is the
delay-weighted allocation Σᵢ splitᵢ·srttᵢ (ms) — where the bytes actually go, priced by
what that path costs at the time:

| seed | `srtt_alloc` | mean path SRTT | ratio | NS-3 QoE | lat (ms) | transfers? |
|---|---|---|---|---|---|---|
| `dyn-s3` | **67.3** | 67.4 | 0.999 | **0.434** | 77.0 | **yes** |
| `dyn-s6` | **67.8** | 71.0 | 0.955 | **0.426** | 79.0 | **yes** |
| `dyn-s4` | **75.7** | 73.0 | 1.038 | **0.402** | 79.3 | **yes** |
| `dyn-s5` | 78.3 | 73.6 | 1.064 | 0.273 | 92.7 | no |
| `dyn-s2` | 79.8 | 77.1 | 1.035 | 0.289 | 92.8 | no |
| `dyn-s1` | 82.4 | 76.7 | 1.074 | 0.262 | 97.4 | no |

**`srtt_alloc` rank-separates the two clusters perfectly** — the three transferring seeds
are the three lowest, the three non-transferring the three highest, no overlap. That is
the strongest separation obtainable from six points: exact one-tailed permutation
p = 1/20 = **0.050**. And it is not a weak monotone trend, it is nearly the whole story:
**Pearson r(`srtt_alloc`, NS-3 QoE) = −0.918** across the six seeds, i.e. delay-weighted
allocation accounts for ~84% of the between-seed QoE variance that §7.2 could not explain.

**Two components, both pointing the same way.** `srtt_alloc` factors as (mean path SRTT) ×
(ratio), separating *how congested the policy makes the network* from *how well it aims
within it*:
* **Mean path SRTT** — 70.5 ms for the transferring cluster vs 75.8 ms (p = 0.050). The
  non-transferring seeds queue up *every* path, not just the ones they load. This is
  self-inflicted: they run the higher bitrate (§7.2, 2546 kbps mean) into real transport.
* **Ratio (weighted ÷ unweighted)** — 0.997 vs 1.058 (p = 0.100, 5 of 6 ranks clean).
  Above 1.0 means the split puts *more* weight on paths that are slower than the current
  average. The transferring cluster is delay-neutral-to-better; the other three actively
  aim at the slow paths.

**The loss hypothesis is refuted.** §7.2 guessed that the clusters differed in loss
tolerance. Loss-weighted allocation Σᵢ splitᵢ·lossᵢ is **0.0137 vs 0.0162** — a 0.28 SD
gap, i.e. nothing, and in the *opposite* direction to the QoE ordering for two of the six
seeds. Split entropy, active-path count (§7.2) and split volatility (0.062 vs 0.068,
0.33 SD) are all flat too. Of the six behavioural statistics measured, only the two
delay-weighted ones separate.

**And this is exactly why the mock cannot predict NS-3.** Running the identical analysis
on the mock cells:

| statistic | mock: transfers vs not | exact p | NS-3: exact p |
|---|---|---|---|
| `srtt_alloc` | 44.3 vs 45.4 | 0.45 | **0.050** |
| mean path SRTT | 48.0 vs 48.5 | 0.25 | **0.050** |
| ratio | 0.922 vs 0.935 | 0.45 | 0.100 |

On the mock, mean path SRTT is 48 ms for all six seeds (range 47.5–49.4, **1.9 ms**); on
NS-3 the same six policies span 67.4–77.1 (**9.7 ms**). The mock's analytical queue does
not charge these policies differently for the queueing they cause, so the one variable
that decides the NS-3 outcome is invisible in mock evaluation — and a mock ranking is
therefore free to order the seeds any way noise happens to.

> **This closes §7.2's open question and explains its headline.** ρ(mock, NS-3) = −0.086
> is not a mysterious variance problem; it is the mock's queueing model. The discriminating
> variable is delay-weighted allocation under real transport queueing, the mock compresses
> that variable to a 1.9 ms band, and so mock rank carries no information about NS-3 rank.
> The fix is a higher-fidelity queue model in the mock, not more mock seeds.

**Limits, stated.** (1) n = 3 seeds per cluster; p = 0.050 is the floor for a 3/3 split
and rests on the *perfect* rank separation, so one added seed that breaks it would drop
the result to p ≈ 0.10 — this needs `dyn-s{7,8}` before it is load-bearing in a thesis
chapter. (2) SRTT is partly endogenous (loading a path lengthens its queue), which is why
it is decomposed rather than quoted alone — but the ratio term, the least endogenous of
the three, is also the weakest (p = 0.100). (3) This is a behavioural correlation across
six policies, not an intervention. It says the clusters differ in delay-weighted
allocation and that this tracks QoE at r = −0.918; it does not prove that forcing a lower
`srtt_alloc` would make `dyn-s1` transfer. The intervention that would (retrain with a
delay-aware split prior, or raise `b_latency` and re-run D4b) is not run here.

---

## 8. Evidence status — what is and is not supported

| Claim | Status |
|---|---|
| Hierarchical control beats every heuristic + both ablations on the dynamic scenario, in all three roles | **Supported at 3 training seeds** (§3.2, D2b) — +11.5 / +19.8 / +21.4% over the best pure heuristic (`webrtc`), +10.7 / +18.4 / +19.6% over the `path_only_gcc` ablation, against trainSD 0.018–0.023. `learned` first in 9/9, 9/9 and 8/9 cells. This is the load-bearing claim and it is the best-evidenced one |
| The scheduler matters more the stricter the delay budget | **Supported at 3 training seeds** — `app_only` at 35 / 61 / 84% of `learned` as the deadline relaxes (§3.2; 39/55/81 at one seed, §3) |
| Role profiles produce role-appropriate *behaviour* (latency/bitrate ordering) | **Supported** (§3); the conditioned policy reproduces the same ordering continuously rather than in three steps (§10.4.5) |
| Role profiles produce role-*specific policies* (a role's own policy is the best one for it) | **Refuted** — at 3 training seeds and matched budget the diagonal wins 1 of 3 columns and loses 2, **every margin inside trainSD** (§10.4.1, D2b). Supersedes §3.1's single-seed "2 of 3" |
| Domain randomization does not help here | **Supported on both axes** — nominal-env cost −0.027 (9/9, §4) *and* held-out cost −0.033 (9/9, §4.1, D6). The harsh held-out env is uninformative (both arms negative, ranking unstable, DR trainSD 0.445) and is not evidence either way |
| The attention pool does not help here | **Supported** — n.s. in mean, trainSD 0.151 vs 0.013 (§5) |
| The permutation-equivariant (`scoring`) path head is what makes the system work under churn | **Supported, and it is the largest effect in this file** — +0.231 ±0.028 paired, 9/9 cells, vs the legacy `flat` MLP; with `flat` the headline claim is false (`learned` first in **0/9** cells, beaten by `webrtc` and `single`) (§12, W5) |
| A mock-trained policy transfers to NS-3 and still ranks first | **Refuted at 6 training seeds** (§7.2, D4b; §7.1, D4) — `learned` tops 8/18 cells, −0.032 behind `path_only_gcc` against trainSD 0.081. **3 of 6** seeds transfer, in two clean clusters. §7's positive was one seed's best eval cell |
| Mock QoE predicts which checkpoint will transfer to NS-3 | **Refuted** — Spearman ρ = **−0.086** over 6 seeds (Pearson 0.170); the best mock checkpoint is the worst on NS-3. Mock SD 0.008 vs NS-3 SD 0.081 (§7.2). Checkpoint selection must happen on the target backend |
| The mock↔NS-3 decorrelation is explained, not just observed | **Supported** — the variable that decides NS-3 outcome is delay-weighted allocation (`srtt_alloc`), which rank-separates the two clusters perfectly on NS-3 (p = 0.050, r = −0.918 with QoE) and not at all on mock (p = 0.45). The mock compresses mean path SRTT to a 1.9 ms band where NS-3 spans 9.7 ms (§7.3, D7). n = 3/cluster |
| The seed clusters differ in loss tolerance | **Refuted** — loss-weighted allocation 0.0137 vs 0.0162 (0.28 SD, wrong sign for 2 of 6). Split entropy, active paths and volatility are flat too; only the delay-weighted statistics separate (§7.3) |
| `single` inverts on NS-3 (mock failure model is optimistic) | **Supported, strengthened** — −0.131 at 3×3, worst of eight, loss 0.407 (§7.1) |
| Absolute QoE transfers mock→NS-3 | **Refuted** — 0.328 vs 0.628 (§7.1). Only ever claimed as a negative; it holds |
| The static 3-path scenario can discriminate between reward models | **Refuted** — `single` is within trainSD of `learned` under *both* weight sets, and beats it under calibrated (§2) |
| The G.1070-calibrated weights destabilise the ranking | **Not separable** on this scenario — provisional destabilises too (§2). Needs re-running on the dynamic scenario |
| DroQ (critic LayerNorm + UTD) improves sample efficiency | **Refuted at final performance, transient in the curve** — paired delta −0.005 ±0.010 n.s. at 100 episodes (§13, D3); ahead by +0.138 for episodes 0–10 only, gone by episode 25 (§13.1, D3b). Not tested at the recipe's intended UTD 10–20 |
| PER improves learning on rare churn/regime events | **No effect measured** — ablated jointly with DroQ, not separably (§13). The combined arm is n.s. at every threshold above the first ~10 episodes |
| PopArt helps or hurts | **Unevidenced** — never cleanly run (§6) |
| The system learns on the NS-3 body (not just transfers to it) | **Unevidenced** — all 20 training runs are `backend=mock` → D5 |
| Global-only intent conditioning leaves the softmax split bit-identical | **Refuted for the deployed architecture** — three independent premise violations, 2.7e-05 / 6.8e-04 / row-span 0.300 (§10.2). Holds **exactly** (3.8e-09) for a separable scorer, which is the form that ships |
| One intent-conditioned policy replaces the three role specialists (T2) | **Supported, as parity, at 6 training seeds** — global-only arm matches the D2b bar on 3/3 roles (max \|Δ\| 0.042, all within 1σ); per-path arm on 2/3 with a persistent −0.048 on interactive (§10.4.2, §10.4.4). It does **not** beat the specialists, and "parity" here means *no difference detected*, not equivalence demonstrated |
| The conditioned policy adapts across a *continuum* of intents, not just the 3 anchors | **Supported** — 17–24× the mechanical control's span on bitrate/VMAF, graded (max step 0.18–0.31), consistent trend direction across training seeds (§10.4.5, W3). Interior λ are in-distribution, so this is continuum generalization, **not** zero-shot |
| Per-path intent conditioning outperforms global-only conditioning | **Refuted on every axis measured** — global scores equal-or-better QoE at all three roles at both 3 and 6 seeds (§10.4.2, §10.4.4), equal behavioural divergence (0.146 vs 0.157, inside trainSD, §10.4.3), and smoother interpolation (latency ρ 0.964 vs 0.409, §10.4.5) — for 30 fewer input dims |
| A global-only conditioned policy is behaviourally degenerate | **Refuted empirically** — divergence 0.146 (predicted ≈0); only 29% of its logit perturbation is the common mode the softmax discards (predicted ~100%). A trained nonlinear encoder routes around the cancellation (§10.4.3, W2) |

**Cross-cutting caveats.**

1. **Training-seed coverage** is now complete for every claim the thesis makes: §2, §3.2,
   §4, §4.1, §5, §7.1, §7.2, §10.4, §12 and §13 all grade over ≥3 training seeds
   (§7.2 over six) and report `trainSD`.
   §3, §3.1 and §7 are the surviving single-seed sections and are all marked superseded
   in place. See §11 for what the retractions had in common.
   **The trainSD floor is the binding constraint on this chapter.** The intent arms
   carry trainSD up to 0.087 (§10.4.2) against effects of order 0.02–0.05, so W1's
   parity result is a *failure to detect a difference*, not a demonstration of
   equivalence — and six seeds did not shrink it (§10.4.4). State that as a property of
   the learner, not as a gap in the experiment.
2. **UTD is 2, not 10.** `configs/dynamic.yaml` ships `updates_per_step: 2` (reduced
   in commit `9658894` for shorter runs). Every result here was produced at UTD 2, so
   the DroQ recipe is barely exercised even where it is enabled. §13 now shows this costs
   nothing — turning the flags off entirely is n.s. — but it also means §13 is not a test
   of DroQ as published.
3. **One quality model.** `learned_vmaf` is false everywhere; the learned WebRTC
   QoS→VMAF surrogate axis is untested.
4. **Mock-only training.** See §7.1 on how the mock's failure model differs and §7.2 for
   the sharper version: transfer to NS-3 is training-seed dependent (3 of 6), and mock QoE
   is **uncorrelated** with NS-3 QoE across seeds (ρ = −0.086). Every mock number in this
   file should be read as measuring the mock, with transfer an open question per claim.
5. **Profiles use calibrated weights.** `interactive`/`presenter` ship `d_loss: 2.0`
   (the §2 calibrated value), not the `d = 1.0` in `REWARD_TUNING.md` §7's starter
   table. The §2 static ranking instability was *not* re-checked per profile — though
   on the dynamic scenario the ranking is stable in all three (§3.2), which is the
   relevant test.

---

## 9. Experiment queue

Ordered by evidence gained per hour. **D1, D2, D2b, D3, D3b, D4, D4b, D6, W5 and the
whole W-series (W1–W3) are done**; their results are folded into §2–§5, §7.1, §7.2, §10,
§7.3, §12 and §13 above and their commands kept below for reproduction. **D5 is the only
originally-planned experiment still open** (and is running as of 2026-07-29); the one
open addition is **D7b**, which D7 raised by landing at the minimum p its seed count
allows.

> **`docs/RUNBOOK.md` is the executable form of this section.** This section says why
> each experiment matters; the runbook says how to run it.

| # | Experiment | Status | Cost | Buys |
|---|---|---|---|---|
| **D1** | Re-grade the four A/Bs over the 3 existing training seeds per arm | **done** → §2, §4, §5 | ~15 min, eval only | Done what it promised: §4 and §5 are now claims, and it overturned §2's stability reading. |
| **D2** | Role-transfer matrix, 3×3 | **done** → §3.1 | ~10 min, eval only | 2 of 3 diagonals hold; the passive one does not. Cheap and decisive. |
| **D2b** | Retrain all three roles at a matched 100-episode budget × 3 seeds | **done** → §3.2, §10.4.1 | ~9 h train | Delivered both ways: it **confirmed** the headline (§3.2, margins within a point of the single-seed figures) and **overturned** role specialization (§10.4.1). Also re-derived the T2 bar used by W1. |
| **D3** | **DroQ/PER ablation**: `configs/dynamic_plain.yaml` × 3 seeds, A/B vs `dyn-s*` | **done** → §13 | ~4.5 h train (3-up) + 15 min | Delivered a clean negative: −0.005 ±0.010, n.s. Both knobs are on in every headline result and no headline result depends on them. A UTD-10 arm is still untested (caveat 2). |
| **D3b** | Learning-curve read of the same two arms from `stats.json` | **done** → §13.1 | **free** (no new runs) | The sample-efficiency claim proper, which D3's endpoint comparison cannot see. Answer: a +0.138 advantage over episodes 0–10 that is gone by episode 25. |
| **W5** | **Architecture ablation**: `configs/dynamic_flat.yaml` × 3 seeds, A/B vs `dyn-s*` | **done** → §12 | ~4.5 h train (3-up) + 15 min | The best return of any experiment in this table: +0.231 ±0.028 paired, 9/9, and with the flat head `learned` wins **0/9** cells. Turned the architecture from an unevidenced design choice into the chapter's largest measured effect. |
| **D4b** | Re-grade D4 with 6 training seeds (`dyn-s{1..6}`) | **done** → §7.2 | ~4.5 h train + ~40 min NS-3 | Settled it: **3 of 6** transfer, in two clean clusters — "roughly half", not "one lucky run". Then over-delivered by exposing ρ = −0.086 between mock and NS-3 rank, which is a stronger result than the one it was run to check. |
| **D7** | **Why the 3–3 split?** Trace-level forensics over the existing 18 NS-3 + 18 mock cells (`scripts/split_forensics.py`) | **done** → §7.3 | **free** (no new runs) | Delivered the mechanism and refuted the hypothesis it was written to test. Delay-weighted allocation separates the clusters perfectly on NS-3 (p = 0.050, r = −0.918 with QoE) and not at all on mock; loss-weighted allocation does nothing. Explains §7.2's ρ = −0.086 as a property of the mock's queue model. |
| **D7b** | Two more seeds (`dyn-s{7,8}`): train on mock, grade on NS-3, re-run `split_forensics` | open | ~9 h train (2-up) + ~15 min NS-3 | §7.3's p = 0.050 is the floor for a 3/3 split and rests on *perfect* rank separation; one seed breaking it drops the result to p ≈ 0.10. Two seeds is what makes the chapter's mechanism claim robust rather than suggestive. Also extends §7.2's cluster count from 6 to 8. |
| **D4** | NS-3 evaluation over 3 seeds with `--ablation` | **done** → §7.1 | ~20 min eval (sequential, one process per cell) | Did not make §7 citable — it **refuted** it. `learned` tops 4/9 cells; transfer is training-seed dependent. |
| **D5** | **NS-3-native training** | open | **~4 h/run, same as mock** (measured, see below) | Answers whether the policy *learns* on the realistic body. Much cheaper than assumed — but NS-3 runs cannot be parallelized. |
| **D6** | DR on held-out envs — grade `dyn-dr-s*` vs `dyn-s*` on `configs/dynamic_ood_{harsh,mild}.yaml` | **done** → §4.1 | ~30 min, eval only | §4 measured DR's cost, not its benefit: `randomize` never applies at evaluation time, so DR has only ever been graded on its nominal env. This is the test the feature is actually for, and it is the difference between "DR is negative" and "DR is a bad trade *here*". Configs exist and are guarded by a test. |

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

**D3 / D4b / W5** — the three experiments added 2026-07-28:

```bash
# W5 (S12) -- scoring vs flat path head. Same env, different policy network.
uv run python scripts/ab_eval.py --config configs/dynamic.yaml --backend mock \
    --app    runs/dyn-s{1,2,3}/app.pth   --path   runs/dyn-s{1,2,3}/path.pth \
    --label-a scoring \
    --app-b  runs/flat-s{1,2,3}/app.pth  --path-b runs/flat-s{1,2,3}/path.pth \
    --label-b flat --seeds 1000 2000 3000 --out runs/ab-w5-arch

# D3 (S13) -- DroQ+PER vs off. The two arms need DIFFERENT configs: a checkpoint
# only loads into the critic shape it was trained with (LayerNorm changes it), so
# --config-b is required. ab_eval refuses if the two configs differ in anything
# environment-side, which is what keeps the paired delta meaningful.
uv run python scripts/ab_eval.py --backend mock \
    --config   configs/dynamic.yaml       --config-b configs/dynamic_plain.yaml \
    --app      runs/dyn-s{1,2,3}/app.pth  --path     runs/dyn-s{1,2,3}/path.pth \
    --label-a  droq_per \
    --app-b    runs/plain-s{1,2,3}/app.pth --path-b  runs/plain-s{1,2,3}/path.pth \
    --label-b  plain --seeds 1000 2000 3000 --out runs/ab-d3-flags

# D4b (S7.2) -- six seeds on NS-3, then the SAME six on mock. Both grades are
# needed: the pair is what yields the rank correlation, and it is the correlation
# (not either column alone) that is the finding.
uv run python scripts/ab_eval.py --config configs/dynamic.yaml --backend ns3 \
    --app runs/dyn-s{1,2,3,4,5,6}/app.pth --path runs/dyn-s{1,2,3,4,5,6}/path.pth \
    --seeds 1000 2000 3000 --episodes 5 --out runs/ab-ns3-6seed
uv run python scripts/ab_eval.py --config configs/dynamic.yaml --backend mock \
    --app runs/dyn-s{1,2,3,4,5,6}/app.pth --path runs/dyn-s{1,2,3,4,5,6}/path.pth \
    --seeds 1000 2000 3000 --episodes 5 --label-a mock6 --out runs/ab-mock-6seed
```

**D7** — free, and safe to run beside an NS-3 job (it only reads JSON):

```bash
uv run python scripts/split_forensics.py --json runs/d7_split_forensics.json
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

**D2b, D3, D6, D4, D5** — see `docs/RUNBOOK.md`, which is the executable form of this
queue and carries the measured wall-clock and the per-backend concurrency rules.

Wall-clock and concurrency facts for planning any of these live in one place —
`RUNBOOK.md`'s "Scheduling facts" table — including the measured NS-3 training cost
and the fact that NS-3 runs cannot be parallelized.

---

## 10. W1 / W2 — intent conditioning (implemented 2026-07-27, at commit `ff8c096`)

Feature work for `THESIS_BRIEF.md` W1 (the intent-conditioned single policy) and W2
(the softmax cancellation result). **No training has been run yet** — this section
records what the code now does and, separately, a set of *numerical* results that
required no training. The trained-policy numbers (T2's bar, the two-arm behavioural
comparison) are still open; see §11.

### 10.1 What was implemented

| Piece | Where | Note |
|---|---|---|
| Intent vector, `k = 5` | `src/ns3env/intent.py` | `[b, c, d/2, deadline/800, latency_norm/800]` — **Variant A** (§3.1 of the brief): existing features untouched, the normalizer disclosed instead. D2b's `runs/prof2-*` therefore stay a valid baseline. |
| Conditioning modes | `realtime_env.py`, `intent_conditioning=` | `none` (legacy, **byte-identical**) / `global` (context slot only) / `perpath` (context slot + every per-path row, broadcast). |
| Per-episode intent randomization | `hierarchical_train.py` | Stratified over the three anchors + continuous interior (λ ~ U(0, 0.5) toward another anchor). **Training-only and mock-only**, like `dynamics.randomize` — the NS-3 body fixes `deadlineMs` at process start. Rejected loudly on `--backend ns3` and when `conditioning: none`. |
| Observation-scale split | `intent.obs_norm: profile \| fixed` | `profile` (default) = Variant A. `fixed` = Variant B scoped to observations only (200 ms / 50 ms, G.114 / Y.1541). See 10.3. |
| Eval intent override | `evaluate.py`, `run_evaluation(intent=…)` | For W3's continuous sweep. Evaluation **never** randomizes. Rejected on `--backend ns3` when the deadline differs from the config's. |
| Configs | `configs/dynamic_intent.yaml` (perpath), `configs/dynamic_intent_glob.yaml` (global control) | Identical to `dynamic.yaml` apart from the `intent:` block. |
| Probe | `scripts/intent_probe.py` | Divergence / deviation / common-mode fraction on trained checkpoints over on-distribution contexts. |

Guarded by `tests/test_intent_conditioning.py` (26 tests). Full suite: **133 passed**.

### 10.2 T1 is narrower than the brief states — three measured premise violations

**This overturns a claim the thesis has already made.** `THESIS_BRIEF.md` §2/T1 and
§3.2 assert that a policy conditioned only through the global slot "will consume the
intent and produce a bit-identical split", and that Chapter 4's feature-leak caveat
"does not apply here". Both are **false for the deployed architecture**. The softmax
identity itself is untouched; what fails is the *antecedent* — that global-only
conditioning shifts every logit by the same constant.

Source: `tests/test_intent_conditioning.py`, reproduced at `torch.manual_seed(0)` on
`configs/dynamic_intent.yaml`, 6 paths, 21-point intent sweep, decision context frozen
unless stated. Metric is the §4.2 behavioural divergence (mean pairwise TV distance,
∈ [0, 1]).

| # | Scorer / pipeline | Intent routed to | Divergence |
|---|---|---|---|
| A | **Separable**, raw logits (`f(pathᵢ) + c(glob)`, both streams nonlinear) | `glob` only | **3.8e-09** — exact cancellation |
| B | Separable, raw logits | per-path rows | 9.5e-04 |
| C | Separable, **+ tanh squash** (the deployed action mapping) | `glob` only | **2.7e-05** — breaker #1 |
| D | **Deployed** `ScoringGaussianPolicy` (shared MLP over `glob ⊕ pathᵢ`) | `glob` only | **6.8e-04** — breaker #2 |
| E | Deployed | per-path rows | 3.7e-04 |
| F | Deployed, observation rebuilt (Variant A) | `glob` only | 4.0e-04 — breaker #3, per-path row span **0.300** |
| G | Deployed, observation rebuilt, `obs_norm: fixed` | `glob` only | 6.8e-04 — row span **0.000** |

The three independent violations, in the order they bite:

1. **The tanh squash** (row C). The per-path latent is `tanh`-squashed *before* the
   softmax, and `tanh(z + c) − tanh(z)` depends on `z`. So the premise is not "the
   intent is additive somewhere upstream" but "the intent is additive **on the logits
   the softmax consumes**" — a materially narrower condition that **no tanh-Gaussian
   policy satisfies**. This is the sharpest of the three and it is architectural, not
   incidental.
2. **The shared encoder is not separable** (row D). `ScoringGaussianPolicy` is an MLP
   over the *concatenation* `glob ⊕ pathᵢ`, so `glob` mixes with each path's own
   features through the ReLUs. Its first layer *is* affine on the concatenation, so
   the intent enters the first pre-activation **exactly common-mode — verified to
   1.2e-07, float32 epsilon**; everything after the first ReLU is where invariance is
   lost. The surviving perturbation stays majority common-mode (the fraction the
   softmax discards is reported per-context by `scripts/intent_probe.py`).
3. **The Variant A normalizer** (row F). `build_path_state` divides each path's sRTT
   by `weights.latency_norm_ms`, which is *itself part of the intent* (200/400/800 ms).
   Switching `interactive → passive` rescales that column by 4× even under
   `conditioning: global` — row span **0.300**. This is precisely Chapter 4's
   feature-leak caveat reappearing, via the observation normalizer instead of a trust
   feature. `obs_norm: fixed` closes it exactly (row G: span 0.000, and the residual
   divergence collapses onto the frozen-context value, i.e. only breaker #2 remains).

**What still holds, and it is the publishable form.** Row A is exact and is the real
proposition: *for an additively separable scorer, global-only conditioning cannot
change the softmax split — every component, to 3.8e-09.* Separability is about the
decomposition, not linearity (both streams in row A are nonlinear MLPs). Rows B vs A
give the design principle in its portable form: **any comparison-based selector,
`argmax` or `softmax`, must route conditioning into the per-alternative terms** — and
the corrected version says *more*, namely that a global slot is not even reliably
inert, so per-path injection is the only construction with a guarantee in either
direction.

> **Thesis action required.** The related-work chapter's "argmax **or** softmax"
> assertion is discharged **only for separable scorers**. §2/T1's "neither caveat
> applies here" must be deleted; §3.2's "bit-identical split" must be weakened to
> "degenerate, majority-common-mode channel". None of the seven §1.3 claims move — they
> are all measured-QoE claims — but the Chapter 5 *theory* section changes shape, and
> it changes for the better: an exact proposition plus three measured architectural
> violations is a stronger contribution than an exact proposition alone.

**Consequence for W2's experiment design.** The `global` arm's divergence will **not**
be exactly 0 on a trained policy, so "bottoms out at the theoretical prediction" is no
longer available as evidence. The two-arm comparison is now a *magnitude* comparison
(measured, `scripts/intent_probe.py`), and the exact claim lives in row A. Running the
`global` arm with `obs_norm: fixed` isolates breakers #1+#2 from #3; the default keeps
all three, which is what the deployed system actually has.

### 10.3 Cost of the Variant A trade, stated

Variant A was chosen so `runs/prof2-*` remain a valid baseline (Variant B would owe a
~13 h retrain of all three specialists). The price is breaker #3 above: the intent has
an *uncontrolled* second channel into the per-path rows. If the conditioned policy
underperforms, this is the first thing to suspect — the brief already flags the
"network must learn a product" trade, and this adds a concrete second reason.
`obs_norm: fixed` is implemented and tested and is the fallback.

### 10.4 Measured — D2b, W1 and W2 (2026-07-27)

All three arms are trained (3 seeds × 100 episodes each) and graded on the **same**
grid: eval seeds `1000 2000 3000`, 5 episodes, `dynamic*.yaml`, `--profile` setting the
evaluation reward and `deadline_ms`. Verified identical across arms from the
`ab_summary.json` `meta` blocks (`reward_weights`, `deadline_ms`, `seeds`, `episodes`),
so every comparison below is like-for-like.

#### 10.4.1 D2b — role specialization is **not detectable** at 3 seeds (overturns §3.1)

Source: `runs/ab-prof2-ev{eval}-tr{trained}/ab_summary.json` (9 cells × 3 train seeds ×
3 eval seeds). `learned` QoE, **rows = evaluation** role, **columns = trained** role,
`[trainSD]` in brackets:

| eval ↓ / trained → | interactive | presenter | passive |
|---|---|---|---|
| interactive | **0.6352** [0.019] | 0.6105 [0.012] | 0.5516 [0.076] |
| presenter | **0.7348** [0.021] | 0.7192 [0.018] | 0.7043 [0.040] |
| passive | **0.8182** [0.017] | 0.8032 [0.023] | 0.8095 [0.023] |

**The interactive-trained policy wins every column.** Only the interactive diagonal
holds; presenter and passive both lose to an off-diagonal policy under their own reward.

But read the margins against trainSD before concluding anything strong:

| eval role | diagonal | best off-diagonal | margin | trainSD (both arms) | verdict |
|---|---|---|---|---|---|
| interactive | 0.6352 | 0.6105 (presenter) | **+0.0247** | 0.019 / 0.012 | diagonal wins, ~1.1σ — **n.s.** |
| presenter | 0.7192 | 0.7348 (interactive) | **−0.0156** | 0.018 / 0.021 | diagonal loses, ~0.6σ — **n.s.** |
| passive | 0.8095 | 0.8182 (interactive) | **−0.0087** | 0.023 / 0.017 | diagonal loses, ~0.3σ — **n.s.** |

**Every cell in that column is inside the training-seed spread.** The honest reading is
not "the interactive specialist is best at everything" — it is that at 3 seeds and this
budget, **which role a policy was trained for does not measurably determine which role
it is best at.** D2's apparently clean specialization (§3.1) was a single-seed artifact,
and its one loud negative (the passive diagonal failing) survives only as one of three
statistically indistinguishable outcomes.

> **Moves thesis claim 5** (brief §1.3: "Intent-transfer diagonal fails for `passive`").
> That claim is now too specific *and* too confident. The passive diagonal does still
> lose, but so does presenter's, and neither loss clears noise. The prose must become:
> *role specialization is not detectable at three training seeds; the diagonal wins in
> one of three columns and loses in two, all within trainSD.* This is a weaker claim
> than the thesis makes and it weakens the motivation for per-role specialists — which
> **helps** the W1 narrative (a single conditioned policy loses nothing, because there
> was less to lose than D2 suggested).

**New T2 bar.** The bar a conditioned policy must clear is the best specialist per
evaluation role — i.e. the column maxima above: **interactive 0.6352 [0.019],
presenter 0.7348 [0.021], passive 0.8182 [0.017]**. This supersedes the brief's
0.6361 / 0.7355 / 0.8276. The new bar is *marginally lower* on all three, and is now
seed-honest.

#### 10.4.2 W1 — the conditioned single policy reaches **parity**, and does not beat the bar

Sources: `runs/ab-intent-pp-{profile}/ab_summary.json` (per-path, `dynamic_intent.yaml`)
and `runs/ab-intent-gl-{profile}/ab_summary.json` (global-only,
`dynamic_intent_glob.yaml`). One conditioned policy per arm, graded at all three
anchors. Bar = §10.4.1 column maxima.

| eval role | bar [trainSD] | per-path (pp) [trainSD] | Δ vs bar | global (gl) [trainSD] | Δ vs bar |
|---|---|---|---|---|---|
| interactive | 0.6352 [0.019] | 0.5939 [0.041] | **−0.0413** (~0.9σ) | 0.6443 [0.062] | **+0.0091** (~0.1σ) |
| presenter | 0.7348 [0.021] | 0.6866 [0.020] | **−0.0482** (~1.7σ) | 0.6787 [0.087] | **−0.0561** (~0.6σ) |
| passive | 0.8182 [0.017] | 0.8100 [0.054] | **−0.0082** (~0.1σ) | 0.8367 [0.055] | **+0.0185** (~0.3σ) |

σ = the pooled training-seed spread of the two arms being differenced
(`sqrt(sd_bar² + sd_arm²)`), which is the relevant scale: both sides are *learner*
means over 3 training seeds.

**Verdict against W1's acceptance bar ("matches or beats the specialists"):**

* **Global-only arm: PASS on all three roles.** No margin is distinguishable from zero;
  two are nominally positive. A single intent-conditioned policy does the work of three
  specialists at no measurable cost.
* **Per-path arm: PASS on interactive and passive, marginal shortfall on presenter**
  (−0.048 at ~1.7σ — not significant at 3 seeds, but the largest deficit in the table
  and the only one with a tight trainSD on both sides).

This clears the **2026-08-08 gate**: the intent-conditioned narrative is supported, and
the fallback to co-optimization is not needed. It is a **parity** result, not a
superiority result — the thesis should claim *"one conditioned policy replaces three
specialists without measurable loss"*, not *"and outperforms them."*

> **Does not move any of the seven claims** — it is a new claim, not a revision. But it
> is only as strong as §10.4.1's bar, which is itself noise-limited. Both facts should
> be stated together: the conditioned policy matches the specialists, *and* the
> specialists were not measurably specialized in the first place.

#### 10.4.3 W2 — global-only conditioning does **not** collapse (refutes the practical prediction)

Source: `runs/probe-intent-{pp,gl}/intent_probe.json`, `--freeze-context` (intent slots
varied, everything else held), 200 on-distribution decision contexts per training seed,
K = 3 anchors.

| arm | conditioning | divergence (mean over 3 train seeds) | trainSD | common-mode fraction |
|---|---|---|---|---|
| pp | per-path | **0.1569** | 0.0478 | 0.19 (0.10 / 0.19 / 0.29) |
| gl | **global-only** | **0.1459** | 0.0151 | 0.29 (0.26 / 0.29 / 0.32) |

**The control arm did not behave like a control.** The brief (§3.2) predicted a
glob-only policy "will consume the intent and produce a bit-identical split", so this
row should have read ≈ 0. It reads 0.146 — within pp's trainSD (0.048) of the treatment
arm. Only **29%** of the global arm's logit perturbation is the common mode the softmax
discards; the predicted figure was ~100%.

This is the empirical completion of §10.2's breaker #2. The exact cancellation holds
only for **additively separable** scorers (proven to 3.8e-09 in
`tests/test_intent_conditioning.py`); the deployed `ScoringGaussianPolicy` is a
nonlinear MLP over the *concatenation* of `glob` and each path row, so the intent enters
the first pre-activation exactly common-mode (1.19e-07) and then the ReLU breaks it. At
random initialization that leak is ~6e-4 and looks negligible. **Training turns it into
the primary channel**: a trained network learns to route the intent through the
nonlinearity, and the softmax's shift-invariance stops being a constraint at all.

> **Moves the chapter's theory contribution.** The mathematical proposition survives
> unchanged and is worth stating — but its scope must be stated with it:
> * **Keep:** softmax shift-invariance means an additively separable scorer
>   `z_i = f(s, path_i) + c(s, w)` cannot express intent-dependent routing. Exact,
>   verified, and it does discharge the "argmax **or** softmax" claim in related work
>   *for that function class*.
> * **Delete:** brief §2/T1's "neither caveat applies here" and §3.2's "bit-identical
>   split". They are false for the architecture actually deployed.
> * **Add:** the measured result that a *non*-separable encoder defeats the
>   cancellation in practice, and that this is why the global arm is a usable policy
>   (§10.4.2) rather than a degenerate one. This is a more interesting finding than the
>   one that was planned: the theory says *where* conditioning must enter for a
>   guarantee, and the experiment says a deep encoder gets there anyway without one.
>
> The practical consequence for the chapter: **per-path conditioning is not empirically
> justified.** It costs 30 extra input dims (§10.1), scored no better on divergence
> (+0.011, inside trainSD), and scored *worse* on QoE at two of three roles. The
> architectural argument for it is now a statement about guarantees, not performance.

#### 10.4.4 W1 at six training seeds — the parity result holds

Sources: `runs/ab-intent6-{pp,gl}-{profile}/ab_summary.json` (6 training checkpoints ×
3 eval seeds per cell). Same bar as §10.4.1 (still 3-seed).

| eval role | bar [trainSD] | per-path @6 [trainSD] | Δ | global @6 [trainSD] | Δ |
|---|---|---|---|---|---|
| interactive | 0.6352 [0.019] | 0.5872 [0.028] | **−0.0480** (−1.4σ) | 0.6394 [0.041] | +0.0042 (+0.1σ) |
| presenter | 0.7348 [0.021] | 0.7068 [0.030] | −0.0280 (−0.8σ) | 0.6926 [0.057] | −0.0422 (−0.7σ) |
| passive | 0.8182 [0.017] | 0.8162 [0.035] | −0.0020 (−0.1σ) | 0.8228 [0.059] | +0.0046 (+0.1σ) |

**Doubling the training seeds did not change the verdict.** The global arm is at parity
on all three roles (max |Δ| 0.042, all inside 1σ); the per-path arm is at parity on
passive and presenter and carries a persistent −0.048 on interactive that still does
not clear noise (−1.4σ).

Two things are worth stating precisely, because they cut in opposite directions:

* **The per-path deficit is consistent, not random.** It was −0.041 / −0.048 / −0.008 at
  three seeds and −0.048 / −0.028 / −0.002 at six. The sign is negative in all six
  cells across both seed counts. A consistent sub-threshold effect is what an
  underpowered test looks like when there *is* a real effect — it is weak evidence
  that per-path conditioning genuinely costs a little, not evidence of no effect.
* **More seeds did not shrink trainSD.** The global arm's spread went *up*
  (0.041/0.057/0.059 at six vs 0.062/0.087/0.055 at three — noisy in both directions,
  not converging). This arm's run-to-run variance is a property of the learner on this
  scenario, not a sampling artifact that more seeds will average away. Six seeds buys a
  better *estimate* of the mean; it does not make the learner more reliable, and the
  chapter should say the latter out loud.

#### 10.4.5 W3 — intent interpolation is smooth and graded, and the control ratio matters

Sources: `runs/sweep-intent-{pp,gl}/intent_sweep.json`. λ from `interactive` (0) to
`passive` (1) in 11 steps plus λ = −0.2 / 1.2, 3 training seeds, eval seed 1000,
5 episodes. `adapt ×` = learned span / `webrtc` control span, run through the same
rollouts — the de-confounded statistic, because the intent carries `deadline_ms` and so
moves the raw metrics for a policy that ignores it entirely.

| metric | pp ρ | pp adapt × | gl ρ | gl adapt × | control ρ |
|---|---|---|---|---|---|
| `latency_ms` | 0.409 | 69.3 | **0.964** | 40.1 | −0.500 |
| `bitrate_kbps` | 0.736 | 22.1 | **0.800** | 23.9 | 0.500 |
| `vmaf` | 0.745 | 16.9 | 0.709 | 18.3 | 0.500 |
| `qoe` | 0.973 | 1.85 | 0.964 | 1.73 | 1.000 |

**Both arms adapt, by 17–24× the mechanical control on bitrate and quality**, with
`max_step_fraction` 0.18–0.31 (no single λ step carries the trend — it is graded, not a
switch). Bitrate rises from ~2500 → ~3440 kbps (pp) and ~2890 → ~3830 (gl) across the
sweep. This is the cleanest behavioural evidence in the chapter that the intent input is
actually used.

**The global arm interpolates better**, continuing §10.4.3's and §10.4.4's pattern:
latency ρ 0.964 vs 0.409. The per-path latency curve is non-monotone — it climbs
54→92 ms by λ=0.5, then falls back to 64 ms by λ=0.9 — whereas the global arm's rises
monotonically 50→73 ms. Per-path conditioning has now scored equal-or-worse on QoE
(§10.4.2, §10.4.4), divergence (§10.4.3) and interpolation smoothness.

**Extrapolation fails asymmetrically.** At λ=1.2 (deadline 924 ms) both arms hold QoE
(0.821 / 0.828) but latency jumps to ~163 ms. At λ=−0.2 (deadline 56 ms) both collapse
(QoE 0.155 / 0.172, bitrate down to ~1600–1770 kbps). Read plainly: the policies
generalize outward toward *looser* intents and not toward *stricter* ones — which is
the expected direction, since λ<0 asks for a deadline below anything the network can
deliver, not merely an unseen one.

**Scope, stated.** `meta.interior_regime` records it in the artifact: with
`continuous: true, anchor_frac: 0.5`, training *sampled* the interior continuously, so
interior λ are **in-distribution**. This licenses *"the policy generalizes across a
continuum of intents rather than memorizing three operating points"* — a real claim,
and the one to make. It does **not** license a zero-shot claim about the interior; only
λ = −0.2 and 1.2 are genuinely unseen, and one of those two fails. `trend_stability`
carries per-training-seed Spearman with trainSD (e.g. pp `bitrate_kbps` ρ = 0.48 / 1.00
/ 0.75, trainSD 0.259) — the trend direction is consistent across seeds, its steepness
is not.

### 10.5 Still not measured

| Claim | Status |
|---|---|
| Zero-shot intent interpolation is monotone (W3) | **Not measured** — `scripts/intent_sweep.py` exists and is smoke-tested; W1 checkpoints now exist, so this is the one open eval (~28 min). Note the sweep's own confound: the intent carries `deadline_ms`, so raw latency rises and normalized latency falls *for a policy that does nothing*. The de-confounded statistic is `adaptation_margin` (learned span / non-learning-control span) — a Spearman ρ of ±1.000 is achievable mechanically and proves nothing alone. Under `dynamic_intent.yaml`'s `continuous: true, anchor_frac: 0.5`, interior λ are **in-distribution**, not unseen; only λ<0 and λ>1 are genuinely zero-shot. An `anchor_frac: 1.0` arm would be needed for the strong claim. |
| The T2 bar (0.6361 / 0.7355 / 0.8276) | **Superseded** — re-derived from D2b as 0.6352 / 0.7348 / 0.8182 (§10.4.1). Quote the new one. |
| `learned` still ranks first per-cell on NS-3 at 3 seeds (D4) | **In progress** — `runs/ab-ns3-1seed` is a 1-cell timing probe; the 3×3 grid is ~20 min (`RUNBOOK.md` step 4). Requires the multi-cell NS-3 fix below. |
| Whether the pp-vs-gl QoE gap is the Variant A normalizer leak (§10.3) | **Not measured** — `obs_norm: fixed` is implemented and tested but no arm has been trained with it. This is the natural follow-up to §10.4.2's presenter shortfall, ~4.5 h for 3 seeds. |

## 11. The single-seed artifact — a finding, not four corrections

This file has now retracted or narrowed **four** results that looked clean when read
from one training run and did not survive three. They are listed together here because
the pattern is more informative than any of them individually, and because it is the
one contribution of this chapter that generalizes beyond multipath scheduling.

| § | Claim as first reported (1 training seed) | What 3 seeds showed |
|---|---|---|
| §2 | Provisional reward is STABLE; `learned` 0.7188 > `single` 0.6906 | UNSTABLE; `single` wins all of `default-s3`. Margin +0.0092 vs trainSD 0.0169 |
| §3.1 | Role specialization holds in 2 of 3 columns | Diagonal wins 1 of 3; **every** margin inside trainSD (§10.4.1) |
| §7 | Mock-trained policy ranks **first** on NS-3 | First in 4/9 cells; tied with `path_only_gcc` (§7.1) |
| §10.2 | Global-only conditioning leaves the split bit-identical (predicted) | Divergence 0.146, only 29% common-mode (§10.4.3) |

**Two of the four were not merely optimistic — they were the most favourable cell
available.** §2's `default-s1` was the best of three draws. §7's reported cell is
`seed-1000-t0`, which is `dyn-s1`'s best eval seed by a wide margin (0.388 vs 0.189 and
0.208) *and* one of only four cells out of nine where `learned` ranks first. Neither was
cherry-picked deliberately; both are what you get when you run one configuration, look
at the number, and write it down.

**The mechanism.** Evaluation-seed error bars and training-seed spread measure different
things, and on this problem they differ by an order of magnitude. Measured `trainSD`
ranges 0.012–0.151 across the arms in this file; the ±95% intervals over evaluation
seeds are routinely ±0.001–0.01 for fixed baselines. A result reported with the second
and not the first will look significant at roughly ten times its true resolution. Every
claim above that broke, broke inside that gap.

**The recommendation, stated for the chapter.** Report the spread over *training* runs,
not only over evaluation episodes; a policy is a draw from a learner, and the learner is
the thing under test. `scripts/ab_eval.py` makes this the default path — pass one
checkpoint per training seed and the `trainSD` column appears — precisely because the
first generation of results in this file was produced without it.

**The uncomfortable corollary, which should also be stated.** Doubling from three to six
training seeds (§10.4.4) improved the *estimates* and did not reduce the *spread*: the
global-only arm's trainSD moved 0.062/0.087/0.055 → 0.041/0.057/0.059, i.e. noisily and
in both directions. More seeds buy resolution, not reliability. On this problem the
learner is genuinely inconsistent run to run, and §7.1 shows what that costs where it
matters most — one training run of three keeps its first-place ranking when moved to the
realistic transport stack, and two do not. That is a finding about deep RL on
non-stationary networks, not a defect in the measurement.

Since this section was written, D4b (§7.2) added the sharpest instance yet — and it is a
different failure from the four in the table above. Those were *insufficient sampling*:
one seed reported where three would have told a different story, fixable by sampling
more. §7.2 is not fixable that way. Over six seeds the mock's own spread is 0.008 and
the mock↔NS-3 rank correlation is **−0.086**, so no amount of mock evaluation identifies
which checkpoint transfers. The lesson upgrades accordingly: seeds must be sampled *and
graded on the backend the claim is about*.

---

## 12. W5 — the dynamic-input (`scoring`) path head is load-bearing

Source: `runs/ab-w5-arch/ab_summary.json` — `runs/flat-s{1,2,3}`
(`configs/dynamic_flat.yaml`) vs `runs/dyn-s{1,2,3}` (`configs/dynamic.yaml`), 3 training
seeds × 3 eval seeds, 5 episodes, mock. The two configs are field-identical except
`path_arch` (verified by config-object diff), so this isolates the permutation-equivariant
scoring head against the legacy fixed-dim flat MLP on the dynamic 6-path scenario.

| arm | `learned` QoE | ±95% | trainSD | ranking verdict |
|---|---|---|---|---|
| `scoring` (`dyn-s*`) | **0.6168** | 0.008 | 0.013 | **STABLE** — `learned` first in 9/9 cells |
| `flat` (`flat-s*`) | 0.3858 | 0.023 | 0.037 | **UNSTABLE** — `learned` first in **0/9** cells |

Paired per-cell delta (scoring − flat): **+0.2310 ±0.0285, positive in 9/9 cells** — an
order of magnitude larger than trainSD and the largest effect measured anywhere in this
file. The `path_only_gcc` ablation moves by even more (+0.4006 ±0.0392, 9/9), which is
the cleaner reading of the mechanism: that ablation *is* the path head with a fixed GCC
app policy, so it isolates the scheduler.

**The flat arm does not merely score lower — it stops winning.** At 0.3858 it is beaten
by `webrtc` (0.5472) and by `single` (0.3953) in every one of the nine cells. With the
flat head, the headline claim of this chapter is false.

> **New supported claim.** The dynamic-input architecture is not a convenience for
> handling a variable path count; it is what makes the system work at all on the dynamic
> scenario. Flat: −0.231 QoE, first place in 0/9 cells.

Two honest limits on it:
* **This is the architecture's home turf.** `dynamic.yaml` has churn, so the active path
  set changes within an episode and the flat MLP must encode a varying-cardinality set
  into fixed slots. The result says the scoring head is necessary *under churn* — it is
  not evidence about the static scenarios of §2.
* The flat arm's own trainSD (0.037) is ~3× the scoring arm's, so part of the gap is that
  the flat learner is also less consistent, not only worse on average. With 3 seeds these
  are not separable.

---

## 13. D3 — DroQ + PER ablation: **no measurable effect**

Source: `runs/ab-d3-flags/ab_summary.json` — `runs/dyn-s{1,2,3}` (`dynamic.yaml`:
`critic_layernorm: true`, `prioritized: true`, `updates_per_step: 2`) vs
`runs/plain-s{1,2,3}` (`dynamic_plain.yaml`: all three off / UTD 1). Env halves of the two
configs are identical — enforced by `ab_eval.py`'s `--config-b` guard, added for this
experiment (a checkpoint only loads into the critic shape it was trained with, so the two
arms genuinely need different configs and the guard is what keeps the comparison
like-for-like).

| arm | `learned` QoE | ±95% | trainSD | per-seed | kbps | lat (ms) | ranking |
|---|---|---|---|---|---|---|---|
| `droq_per` (`dyn-s*`) | 0.6168 | 0.008 | 0.013 | 0.628 / 0.603 / 0.620 | 3016 | 52.0 | STABLE, 9/9 |
| `plain` (`plain-s*`) | 0.6115 | 0.011 | 0.014 | 0.608 / 0.599 / 0.627 | 3417 | 60.4 | STABLE, 9/9 |

Paired delta (plain − droq_per): **−0.005 ±0.010, not significant**, 2/9 cells positive.
Both arms rank `learned` first in every cell. The two per-seed triples interleave
(0.599 < 0.603 < 0.608 < 0.620 < 0.627 < 0.628) — three seeds from each arm, in
alternating order, which is what "no effect" looks like.

> **Closes the repo's two biggest unevidenced claims, negatively.** Neither DroQ's critic
> LayerNorm nor PER changes final performance on this scenario at this budget. They are
> enabled in every headline result and, on this evidence, none of those results depends
> on them. `plain` also does it at half the update cost (UTD 1 vs 2), so the flags are a
> ~2× compute cost for a null effect.

### 13.1 D3b — the sample-efficiency claim proper, from the training curves

DroQ and PER are *sample-efficiency* mechanisms, and §13 measures *final* performance at
100 episodes, by which point both arms have converged. The efficiency claim is testable at
zero extra compute from the existing `runs/{dyn,plain}-s*/stats.json`. Mean
`path_reward_mean` over episode windows, 3 seeds per arm (SD across seeds in parens):

| episodes | `droq_per` | `plain` | delta |
|---|---|---|---|
| 0–10 | **+0.229** (0.065) | +0.091 (0.114) | **+0.138** |
| 10–25 | +0.591 (0.058) | **+0.684** (0.033) | −0.093 |
| 25–50 | +0.673 (0.013) | +0.684 (0.009) | −0.011 |
| 50–75 | **+0.743** (0.010) | +0.721 (0.008) | +0.022 |
| 75–100 | +0.735 (0.008) | +0.717 (0.028) | +0.018 |

Episodes to reach a 3-episode mean of 0.4: `droq_per` **4–6**, `plain` 6–7. At 0.5:
9/4/7 vs 7/7/7. At 0.55: 9/16/7 vs 8/11/9.

**A real but transient early advantage that does not become a sample-efficiency win.**
The flags are clearly ahead for the first ~10 episodes and reach the 0.4 threshold 1–3
episodes sooner; by episode 10–25 `plain` is ahead, and at every threshold above 0.4 the
two are interleaved. Note the 0–10 gap (+0.138) is barely larger than `plain`'s own
across-seed SD there (0.114), so even the early advantage rests on 3 seeds.

Two caveats on this table specifically: it is *training* reward, not evaluated QoE, so it
includes exploration noise and is not directly comparable to the QoE numbers elsewhere in
this file; and per caveat 2, at UTD 2 the DroQ recipe is barely exercised, so none of this
is a test of DroQ at its intended UTD 10–20.
