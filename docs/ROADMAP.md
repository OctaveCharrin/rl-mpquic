# Implementation Roadmap

Sequenced code plan tying together the reward, agent-architecture, and role-profile
work.

**Status (2026-07-26 — everything through Phase 4 is *implemented*; what changed is
that most of it has now been *measured*).** Phases 0–1 done; Phase 2 (G.1070
calibration), Phase 3 (role profiles) and the executable parts of Phase 4 (4.1 domain
randomization, 4.2 PopArt, 4.4 attention pool) all ship, off by default / additive.
2.1 (deadline softening) was skipped by decision; 4.3 and 4.5 remain sketched. The
measured outcomes — see **`docs/RESULTS.md`**, which is now the authority on what any
of this bought:

| | outcome |
|---|---|
| Phase 3 role profiles | **positive**, the headline result (+10.7…20.4% over the best heuristic, ranking stable in all three roles). But the *cross-role* matrix (D2) holds only 2 of 3 diagonals — the passive policy loses to the presenter policy under passive's own reward |
| Phase 2 calibrated reward | **the static scenario cannot judge it.** Graded over 3 training seeds, `single` is within trainSD of `learned` under the provisional weights too, so *both* sets fail §5C there. The fit is kept, the provisional weights stay the default |
| 4.1 domain randomization | **negative** — costs 0.027 QoE on the nominal env, losing 9/9 cells, and worse to train. Its *benefit* (held-out envs) has never been tested: `randomize` applies only during training |
| 4.4 attention pool | **not significant** in mean (paired delta runs against it), and trainSD 0.151 vs 0.013 — one training seed of three collapsed |
| 4.2 PopArt | **still unmeasured** — parked, see the note under Phase 4 |
| 1.1 / 1.2 DroQ + PER | **still unmeasured** — the ablation was never run; see 1.3 |

Two Phase-0/1 gaps opened by that audit are tracked below as **0.3** and **1.3**;
they matter more than any remaining feature, because they are what make the existing
results defensible.

Companion docs (the "what" and "why"; this file is the "in what order"):
- `docs/RESULTS.md` — **what the runs actually showed**, and the D1–D5 experiment queue.
- `docs/REWARD_TUNING.md` — reward coefficient justification, calibration
  protocol (§5), role/use-case profiles (§7).
- `docs/RL_AGENT_DESIGN.md` — agent-architecture justification + improvement tiers.
- `docs/PATCH_TIER1_SAMPLE_EFFICIENCY.md` — concrete patch plan for P1/P2/P3.

## Ordering principle

Build the **measurement + speed** foundation first, so every later change is
judgeable and cheap to iterate; then calibrate the reward; then add the role
feature; then the research-grade architecture work.

**Critical path:** buffer persistence + A/B harness → sample-efficiency (P1, P2)
→ reward calibration → static role profiles → domain-randomization / return-scaling
→ role-conditioned policy & other architecture upgrades → online tradeoff inference.

## Phase 0 — Foundations (unblocks everything, low risk)

| # | Task | Why first | Effort | Source |
|---|------|-----------|--------|--------|
| 0.1 | **Replay-buffer persistence across `--resume`** (P3) | Every later phase needs long/chunked training; resume currently discards the buffer | S | `PATCH_TIER1` P3 |
| 0.2 | **Multi-seed A/B eval script** — wrap `evaluate.py --ablation`, dump `qoe_components`, compare across seeds | The ruler for all of Phase 1–3; no reward/algorithm change is judgeable without it | S–M | `REWARD_TUNING` §5B, `RL_AGENT_DESIGN` §4 |
| 0.3 | **Aggregate the A/B over *training* seeds, not just eval seeds** *(done)* — `scripts/ab_eval.py` takes one checkpoint per training seed, runs the (checkpoint × eval-seed) cell grid, reports `trainSD` and a **paired** per-cell delta | 0.2 shipped a ruler that only varied the *environment*. Every Phase-2/3/4 result was graded on one training seed, and `runs/dyn-attn-s3` shows the learner's run-to-run spread can exceed the effects being claimed (`RESULTS.md` §5, §8.1) | S | this audit |

Together 0.2 + 0.3 are the ruler. **Re-grade 4.1 and 4.4 through it** before either
verdict is quoted — that is queue item D1 in `RESULTS.md` §9, and it needs no training.

## Phase 1 — Sample efficiency (makes all later experiments faster & better)

| # | Task | Why here | Effort | Source |
|---|------|----------|--------|--------|
| 1.1 | **Critic LayerNorm + higher UTD** (P1) | Biggest single win; accelerates every subsequent run. Must precede 1.2 (shared `_update_once`) | M | `PATCH_TIER1` P1 |
| 1.2 | **Prioritized Experience Replay** (P2) | Focuses learning on rare churn/regime/corr events; depends on P1's loss structure | M–L | `PATCH_TIER1` P2 |
| 1.3 | **Run the P1/P2 ablation** — `configs/dynamic_plain.yaml` (flags-off control) × 3 seeds, A/B vs `runs/dyn-s*` | 1.1/1.2 are implemented and enabled but **never ablated**, so "biggest single win" is an untested claim. `PATCH_TIER1` §Acceptance always asked for this; the control config now exists. Also note `dynamic.yaml` ships **UTD 2**, not the 10 the patch plan assumed — consider a UTD-10 arm, since at 2 the DroQ mechanism has little to do | M (~13 h train) | this audit, `RESULTS.md` D3 |

Do these before touching the reward: a faster, more stable learner shortens the
Phase-2 calibration loop.

## Phase 2 — Reward calibration (now that training is fast + measurable)

| # | Task | Why here | Effort | Source |
|---|------|----------|--------|--------|
| 2.1 | *(optional)* **Soften the deadline→loss cliff** (step→ramp near `deadline_ms` in `step_frame`) | It's a reward-*shape* change; decide it **before** fitting numbers, or you calibrate the wrong function | S | reward `loss` semantics |
| 2.2 | **Implement §5A/§5B calibration** — pick oracle (repo learned-VMAF, or ITU P.1203/G.1070), fit `(b, c, d)` by correlation over the trace corpus; replace provisional `b=c=0.5` | Needs the Phase-0.2 harness + Phase-1 speed | M | `REWARD_TUNING` §5 |

**Measured (2026-07-24).** The fit succeeded but **failed the §5C robustness gate**:
under the calibrated weights the static-scenario ranking is unstable (`single`
outranks `learned` on 2 of 3 eval seeds; the means are tied). Cheap delay + dominant
loss removes the multipath incentive on a 3-path static topology.
`configs/calibrated.yaml` is retained as a documented fit and the **provisional
weights remain the default**, including for every dynamic/profile run. Details:
`RESULTS.md` §2. Not yet done: the re-fit against real visited traces
(`calibrate_reward.py --runs`), and a per-profile §5C re-check.

## Phase 3 — Role / use-case profiles (level 1)

| # | Task | Why here | Effort | Source |
|---|------|----------|--------|--------|
| 3.1 | **Refactor `deadline_ms` into the profile bundle** (global today; most role-sensitive knob) | Prerequisite for real profiles | S–M | `REWARD_TUNING` §7 |
| 3.2 | **Static named profiles** `configs/profiles/{interactive,presenter,passive}.yaml` (+ `profile:` selector); calibrate each via the Phase-2 harness | Standards-backed (G.1010), low risk, immediately useful; reuses the calibration just built | M | `REWARD_TUNING` §7 |

**Measured (2026-07-24) — the project's headline result.** `learned` ranks first in
all three roles across all eval seeds, beating the best heuristic by +10.7% / +19.6%
/ +20.4% (interactive / presenter / passive), and the policies behave
role-appropriately: latency 49 → 58 → 93 ms and bitrate 2626 → 3304 → 3400 kbps as
the role relaxes. The `app_only` ablation reaches 39% / 55% / 81% of the full system,
i.e. the scheduler contributes most where delay is priced hardest. `RESULTS.md` §3.

**Cross-role validation (D2, 2026-07-26) — partly positive.** Evaluating every
role-trained policy under every role: the diagonal wins the **interactive** column
(+0.008, 3/3 seeds) and the **presenter** column (+0.013 over the next best, 3/3),
but **loses the passive column** — the presenter-trained policy beats the
passive-trained one under passive's own reward on all three seeds (−0.020), while
running *faster and at higher bitrate* (65 ms / 3575 kbps vs 93 ms / 3400 kbps).
Reading: `b_latency: 0.1` removes enough gradient pressure that passive training
settles in a lazier local optimum. A relaxed role is not an easy one to learn.
`RESULTS.md` §3.1. **Remaining gap:** each role is still one training seed, and
`prof-interactive-s1` had double the budget — D2b in `RESULTS.md` §9 is the fix and
is now the highest-value run on the board.

## Phase 4 — Architecture upgrades enabling level-2 profiles (research-grade)

| # | Task | Why here | Effort | Source |
|---|------|----------|--------|--------|
| 4.1 | **Domain randomization over `DynamicsConfig`** per episode — *implemented; measured **negative***  | Was expected to be needed for robust and role-conditioned policies | S–M | `RL_AGENT_DESIGN` Tier-2 #7 |
| 4.2 | **Return/reward scaling (PopArt)** — *implemented, parked, still unmeasured* | Profiles have different reward magnitudes → *might* be needed before mixing them in one policy | M | Tier-3 #9 |
| 4.3 | **Role-conditioned single policy** (feed profile into obs) — profiles **level 2**. *Next feature; see the note below* | Handles mid-call presenter hand-off natively; the natural sequel to the Phase-3 result | L | `REWARD_TUNING` §7 level 2 |
| 4.4 | **Set-Transformer attention pool in scoring critic** — *implemented; measured **not significant***  | Targeted `corr_groups` (mean-pool is blind to it); *independent* — slot in any time after Phase 1 | M | Tier-2 #5 |
| 4.5 | Recurrence/history (POMDP); HIRO manager off-policy correction | Diminishing returns; only if 4.1–4.4 leave gaps | L | Tier-2 #4/#6 |

**Note on 4.1 (domain randomization) — measured negative, but read what was
measured.** Graded over 3 training seeds (D1): the DR policy scores 0.5902 ±0.0136
against 0.6168 ±0.0080, a **paired −0.027 losing all 9 cells**, and DR trains worse
(lower reward, higher loss on all three seeds). Reading: the observation carries no
signal about *which* dynamics draw is in force, so widening the training distribution
costs sample efficiency and buys no adaptation. DR *does* make the even-split
`app_only` fallback more robust (0.299 vs 0.155), consistent with it flattening the
policy rather than sharpening it.
**Caveat that changes the claim's scope:** `dynamics.randomize` is consumed only in
`hierarchical_train.py` — `evaluate.py` never resamples, so both arms were graded on
the *nominal* env, not a randomized one. What is measured is DR's **cost**; its
intended **benefit** (generalising to unseen networks) needs held-out env configs and
has never been tested. That is D6 in `RESULTS.md` §9. `RESULTS.md` §4.

**Note on 4.4 (attention pool) — measured not significant.** Over 3 training seeds
(D1) the paired delta is +0.083 ±0.087 *in favour of plain `scoring`*, i.e. n.s. with
the point estimate against attention. The decisive number is **trainSD 0.151 vs
0.013** — larger than the margin the system claims over any baseline. It comes from
`runs/dyn-attn-s3` collapsing (last-5-episode `app_reward_mean` 0.234 / VMAF 57.6,
where all three plain-`scoring` seeds landed in 0.543–0.582 / 79.0–80.5); in all
three of that seed's cells `learned` is beaten by `webrtc` and by the `app_only`
ablation. Neutral in mean, decisively worse in training stability; `scoring` stays
the default. `RESULTS.md` §5.

**Note on 4.3 (role-conditioned policy) — the next feature, with one prerequisite
that is *not* what this table used to say.** The old dependency ("depends on 4.1,
4.2 if measurement says so") is void: 4.1 measured negative and 4.2 is unmeasured, so
neither gates this. The real prerequisites are:

1. **Fix the normalizer confound first.** `build_app_obs` and `build_path_state`
   (`src/ns3env/realtime_env.py:164-241`) normalize latency/jitter by
   `weights.latency_norm_ms` / `jitter_norm_ms` — which are *themselves* per-profile
   (200 / 400 / 800 ms). So today the role is already encoded implicitly, and
   inconsistently, in the observation *scale*. A role-conditioned policy needs
   **fixed** normalizers plus an **explicit** role input, or it cannot distinguish
   "genuinely high latency" from "relaxed role". This is a real (small) refactor of
   the observation contract, not a pure addition — and it changes observation
   semantics, so old checkpoints will not transfer.
2. **A baseline to beat: the role-transfer matrix.** D2 has now measured it
   (`RESULTS.md` §3.1), so the target exists: a single role-conditioned policy must
   beat 0.6361 / 0.7355 / **0.8276** on interactive / presenter / passive. Note the
   third number is the *presenter* specialist, not the passive one — the bar in the
   passive column is already held by an off-diagonal policy, which also means 4.3 has
   a plausible easy win there. Re-derive these against D2b's matched-budget matrix
   before treating them as final.
3. **Per-episode role randomization** during training — reuse the existing
   per-episode `DynamicsRandomization` plumbing in `hierarchical_train.py`.

The role vector itself lands in the slot `REWARD_TUNING` §7 already anticipates: a
few extra features on `build_app_obs`'s vector and on `build_path_state`'s `glob`.

**Note on 4.2 (PopArt) — parked.** The code exists, is off by default, and is
identity-when-off, but **no clean PopArt run has ever been completed**, so it has
neither a positive nor a negative result behind it. Treat it as an optional
exploration to revisit only after the rest of the roadmap is tested. Two reasons it
sits low on the priority list:

- *The motivating premise is weak here.* PopArt targets return scales spanning
  orders of magnitude (raw Atari scores). In this project γ=0.99 over a roughly
  `[-1, 1]` per-frame reward bounds returns at ~100, and the profile reward-weight
  sums span only ~1.7x (interactive 3.5, presenter 3.4, passive 2.1). A standard
  critic handles that range unaided.
- *It is therefore a conditional, not an automatic, prerequisite for 4.3.* When
  role-conditioning is built, first **measure** whether the return scale actually
  differs across profiles (train one profile per seed, compare the critics' target
  scale). Turn PopArt on only if that measurement justifies it.

If it is ever revisited: watch `popart_mu`/`popart_nu` on the **path** critic during
training (readable from the checkpoint's `["critic"]` dict). They must stay well
under ~100; a runaway there is the known failure mode (fixed 2026-07-25 by
denormalizing TD targets with the *target* critic's own Polyak-lagged stats instead
of the online critic's, which had fed the online mean back into the bootstrap).

## Phase 5 — Capstone (optional)

| # | Task | Effort | Source |
|---|------|--------|--------|
| 5.1 | **Mortise-style online tradeoff inference** — weights = normalized QoE gradient, per regime/role | L | `REWARD_TUNING` §5D |

## Phase 6 — The NS-3 body as a first-class training environment

| # | Task | Why | Effort | Source |
|---|------|-----|--------|--------|
| 6.1 | **Train on `--backend ns3`** | All 20 training runs to date are `backend=mock` — the NS-3 body has only ever been *evaluated*. A mock-trained policy does transfer and still ranks first there (`RESULTS.md` §7), but "the system learns on the realistic body" is currently unevidenced. Measure wall-clock with one short seed before committing | M–L | `RESULTS.md` D5 |
| 6.2 | **Multi-seed NS-3 evaluation** (3 seeds × `--ablation`) | §7 rests on one seed / 5 episodes | S | `RESULTS.md` D4 |

`RESULTS.md` §7 also flags the substantive finding to chase here: `single` is
mid-table on the mock and the **worst** policy on NS-3 (loss 0.269) — the mock's
analytical queue is more forgiving of a single overloaded subflow than real TCP is.
Any claim that depends on the mock's failure model should be checked on NS-3.

## Dependencies & notes

- **Hard ordering:** 0.2 + 0.3 before any Phase 1–4 *verdict* (need the ruler; 0.3 is
  why 4.1/4.4 must be re-graded); 1.1 before 1.2 (shared loss); 2.2 before 3.2
  (calibrate, then profile). **4.1/4.2 no longer gate 4.3** — see the 4.3 note above.
- **Parallelizable / independent:** 4.4 (attention pool) and 2.1 (deadline
  softening) can be done almost anytime after Phase 1. D1/D2/D4 are evaluation-only
  and can run against checkpoints already on disk.
- **Docs step per code phase:** end each phase with the documentation-update step
  from `PATCH_TIER1` (flip the relevant `RL_AGENT_DESIGN` §3 items to "done";
  update `CLAUDE.md` / `IMPLEMENTATION.md` / `ARCHITECTURE.md`) **and record the
  measured outcome in `docs/RESULTS.md`** — implementing a feature is not a result.
- **Natural stopping points:** after Phase 1 you have a materially better learner;
  after Phase 3 you have the calibrated, role-aware system that motivated this
  work. Phases 4–6 are upside, not table stakes.
- **Highest-value work right now is not a feature.** D1 and D2 are done (2026-07-26)
  and between them re-graded four A/Bs, overturned the Phase-2 stability reading and
  qualified the Phase-3 headline. What is left in that vein — and still ahead of any
  feature — is **D2b** (matched-budget 3-seed role training: the headline result is
  the last major claim standing on a single training seed) and **1.3** (the P1/P2
  ablation). 4.3 is the next feature after those.

## Effort key

S = hours · M = a day or two · L = multi-day / research-grade.
