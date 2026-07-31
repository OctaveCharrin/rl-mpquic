# Thesis brief — what this repo has to prove, and in what order

**Audience:** a coding agent working in `rl-mpquic` that has the code but not the thesis.
**Companion of:** `RESULTS.md` (what is measured), `RUNBOOK.md` (how to run it), `ROADMAP.md`
(what is planned). This file is canonical for exactly one thing: **why** any of it matters
to the thesis, and therefore how to prioritize when the runbook and the thesis disagree.

**Status:** written 2026-07-26 against commit `36fcc89`. Thesis submission is **2026-08-25**
— 30 days. Every number quoted here is copied from `RESULTS.md` with its artifact; nothing
here is a new measurement.

---

## 0. TL;DR

The thesis is *Intent-Conditioned Reinforcement Learning for Path Selection and Multipath
Optimization in SCION*. Its Chapter 5 is this repo, and Chapter 5 is supposed to be the
**core** of the thesis. It currently is not, for one structural reason:

> **This repo has no intent conditioning.** It has *intents* — the three role profiles —
> but it serves them with three separately trained policies. The thesis's central claim,
> proved and measured in Chapter 4, is that **one** policy should take the objective as an
> input. Chapter 5 is the chapter where that claim is supposed to get bigger, and instead it
> is the chapter where it disappears.

Everything else in this brief is secondary to fixing that. The single highest-value change
in the repo is `ROADMAP.md` **4.3, the role-conditioned single policy** — already scoped,
already prerequisite-analyzed, and currently sitting below five experiments in the queue. It
should be first.

Priority order for the thesis, which differs from `RUNBOOK.md`'s order:

| | Work | Kind | Thesis claim it unblocks |
|---|---|---|---|
| **W1** | Role-conditioned single policy | feature + training | The thesis's central claim, in Chapter 5 |
| **W2** | Softmax cancellation experiment | small feature + eval | Chapter 5's missing *theory* |
| **D2b** | Matched-budget role retrain (**running now**) | training | Puts `trainSD` on the headline table |
| **W3** | Zero-shot intent interpolation | eval only | Generalization over the intent *space* |
| **W4** | The 2-D regime map | eval only | Chapter 5's headline finding, correctly framed |
| **W5** | Flat vs scoring + invariance evidence | training + eval | Justifies the architecture |
| **D4** | Multi-seed NS-3 evaluation | eval only, sequential | Makes the packet-level result citable |
| **F** | Figures | eval only | Chapter 5 currently has **zero** figures |
| **D3** | DroQ/PER ablation | training | Removes the biggest unevidenced claim |
| **D6** | DR on held-out envs | eval only | Turns a negative into a trade-off |
| **D5** | NS-3-native training | training, sequential | "It learns on the real body" |

W1+W2+W3 together are what make Chapter 5 the core. D2b/D4/D3/D6/D5 make the existing
chapter *rigorous*, which is necessary but not sufficient.

**There is a fallback, and it is already evidenced** — if the conditioning work does not land,
the chapter leads with *joint application–network co-optimization* instead, which the two-sided
ablation already supports on both bodies. See §2, "If T2 does not land". The go/no-go date is
**2026-08-08**. Run the fallback backbone (D2b, W4, D4, W5, figures) unconditionally in the
meantime — it is needed under either narrative, so the decision is cheap.

---

## 1. Where this repo sits in the thesis

### 1.1 The narrative arc

- **Chapter 4 — single-path selection (the "motivating study").** A DQN path selector for
  SCION, upgraded two ways: a permutation-equivariant *scoring* head that handles a variable
  candidate set, and an *intent vector* routed into the per-path comparison. Its central
  result is a proposition: **conditioning that reaches only terms shared by every candidate
  cancels under the `argmax` and provably cannot change the choice**. Its closing result is
  the *single-path ceiling* — even a near-optimal selector loses ~24% of its goodput under
  heavy congestion, because one path is a hard capacity bound.
- **Chapter 5 — this repo.** Breaks that ceiling by using several paths at once and
  optimizing the application alongside the network. Supposed to carry the intent principle
  one layer deeper: intent shapes not only *which path*, but *how the paths are used* and
  *what the application produces*.

Chapter 4 is finished to a high standard: 1059 lines, 6 tables, 5 figures, 5 training seeds
with disjoint confidence intervals, a proposition with proof, a per-context oracle, and a
32256-trial permutation-invariance test. **That is the bar.** Chapter 5 was 325 lines with
one table and no figures. It is now ~670 lines and carries 14 explicit gap markers, most of
which this document is the answer to.

### 1.2 Vocabulary map

The thesis and the repo use different words for the same things. When writing anything that
will be read from the thesis side, translate:

| Repo | Thesis | Note |
|---|---|---|
| role profile (`interactive`/`presenter`/`passive`) | **application intent** $g$ or $\mathbf{w}$ | Same concept. The thesis's whole argument is about this object. |
| `path agent` | **transport agent** | |
| `app agent` | **application agent** | |
| `deadline_ms` | part of the intent vector | Important: the thesis treats the deadline as *intent*, not as a scenario constant. It varies 180/400/800 across profiles. |
| `QoEWeights` | the intent-weighted objective | |
| `scoring` arch | permutation-equivariant scoring head | Chapter 4 uses the identical idea for `argmax`; Chapter 5 for `softmax`. |
| `trainSD` | training-seed spread | Chapter 5 now states this as a methodological position, not a footnote. |
| mock / NS-3 backend | analytical / packet-level body | |

### 1.3 What the thesis currently claims about this repo

So you can tell when a change invalidates prose that already exists:

So you can tell when a change invalidates prose that already exists. **Statuses updated
2026-07-29**, after the W-series and D4b/D7 landed; the thesis prose has been edited to match,
so the "now" column is what Chapter 5 currently says.

1. The learned pair beats every baseline under all three intents, ranking stable, margins
   10.7–20.4% (§3). → **Holds, re-derived at 3 seeds** (§3.2). Thesis now quotes the `webrtc`
   margin (11.5/19.8/21.4%) for "beats every heuristic" and the `path_only_gcc` margin
   (10.7/18.4/19.6%) for "beats both ablations", since `path_only_gcc` is an ablation.
2. Policies behave differently per intent — latency and bitrate rise monotonically as the
   role relaxes. → **Holds** (§3), and the conditioned policy reproduces the ordering
   *continuously* (§10.4.5).
3. The scheduler's value scales with intent strictness (`app_only` at 39/55/81%). → **Holds**;
   thesis now quotes the 3-seed figures **35/61/84%** (§3.2).
4. Ranking transfers zero-shot to NS-3; absolute QoE does not; `single` inverts (§7).
   → **Split three ways** (§7.1, §7.2). Transfer **REFUTED** — 3 of 6 seeds, and mock rank is
   uncorrelated with NS-3 rank (ρ = −0.086). The other two halves confirmed and strengthened.
   Chapter 5's NS-3 section was rewritten around this; it is now one of the chapter's stronger
   results rather than a caveat.
5. Intent-transfer diagonal fails for `passive` (§3.1). → **REFUTED as stated** (§10.4.1). The
   passive diagonal still loses, but so does presenter's and neither clears `trainSD`. Thesis
   now says role specialization is *not detectable* at three seeds.
6. Domain randomization is negative on the nominal env; attention pool is n.s. with a seed
   collapse. → **Holds, and DR is now negative on the held-out axis too** (−0.033, 9/9, §4.1).
7. The governing quantity is headroom heterogeneity, not staticness (`TUNING_DYNAMICS.md`).
   → **Holds.**

Three claims were **added** to the thesis from this repo since the list was written: one
conditioned policy reaches parity with the specialists (§10.4.2/§10.4.4); the `scoring` path
head is load-bearing, with `flat` scoring first in 0/9 cells (§12); and DroQ/PER have no
measurable effect (§13, §13.1).

If you overturn any of these, say so loudly; the thesis text will need editing.

---

## 2. The three claims Chapter 5 must license

### T1 — The cancellation result extends to the continuous case, and more sharply

Chapter 4's Proposition (common-mode cancellation): if path $i$'s score is
$Q_i(s,\mathbf{w}) = f(s, f_i) + c(s,\mathbf{w})$ with $c$ independent of $i$, then
$\arg\max_i Q_i$ is independent of $\mathbf{w}$.

The transport agent does not `argmax` — it **softmaxes** per-path logits into a split. And:

$$\operatorname{softmax}(z + c\mathbf{1}) = \operatorname{softmax}(z) \quad \text{for any } c$$

So the same result holds here, and holds **strictly more strongly**:

- In the discrete case the conclusion is "the ranking cannot change." Here it is "the output
  is **numerically identical**" — every component of the split, exactly.
- The discrete case has caveats: ties, and a feature leak (Chapter 4's trust feature is
  computed from intent weights, so the proposition's premise is mildly violated in the
  deployed system). **Neither applies here** if the intent is injected only into the global
  block, because nothing else routes it into the per-path rows.
- It is verifiable to floating-point tolerance rather than behaviorally.

The implementation already depends on this invariance, which is a pleasingly concrete anchor
for the proof: `PathAgent.to_split` (`src/rl/path_agent.py`) computes `logits -= logits.max()`
before exponentiating. That line is only correct *because* subtracting a constant from every
logit leaves the softmax unchanged — the same fact the proposition turns into a statement
about conditioning.

**Why it matters beyond elegance:** the thesis's related-work chapter already asserts the
result for "argmax **or softmax**" selectors. Nothing in the document currently proves the
softmax half. W2 discharges a debt the thesis has already taken on.

**Evidence required:** a proposition + one-line proof (thesis side), plus a numerical check
and a two-arm behavioral experiment (this repo, W2).

### T2 — One conditioned policy replaces the intent zoo

**Evidence required:** a single policy, conditioned on the intent bundle, that matches or
beats the per-intent specialists on all three intents. The bar is **not the diagonal** of the
transfer matrix — it is the **best entry in each column** (`RESULTS.md` §3.1):

> **SUPERSEDED 2026-07-29 — see `RESULTS.md` §10.4.1.** The bar below came from single-seed
> cells, one of which had double the training budget. The current bar, re-derived from D2b at
> three matched-budget seeds, is **0.6352 / 0.7348 / 0.8182**, all three held by the
> `interactive`-trained policy. Quote that one. The reasoning about *which* entry is the bar
> (column maximum, not diagonal) is unchanged and is the part that matters.
>
> The "plausible free win on `passive`" argument below is **also gone**. At three seeds no
> margin in the transfer matrix clears `trainSD`, so role specialization is not detectable at
> all and the `b_latency: 0.1` story was a single-seed artifact. This *helps* W1 — a
> conditioned policy has less to lose than the matrix suggested — but the result must be
> claimed as **parity**, not superiority. W1 has since landed exactly there (`RESULTS.md`
> §10.4.2, §10.4.4).

| Evaluation intent | Bar | Held by |
|---|---|---|
| `interactive` | **0.6361** | the `interactive` specialist |
| `presenter` | **0.7355** | the `presenter` specialist |
| `passive` | **0.8276** | the **`presenter`** specialist — *not* the passive one |

### T3 — Value obeys a mechanistic law, not a scenario label

The thesis previously claimed "learned multipath scheduling matters when the network is
volatile." That framing is wrong, and `TUNING_DYNAMICS.md` §1 already says why: the governing
quantity is **the even-split share versus the weakest path's residual capacity** — headroom
homogeneity, not staticness. Two facts in this repo kill the simpler story:

- Static-**asymmetric** `default.yaml` (8/4/2 Mbps): `app_only` scores **−0.79** against
  `learned` +0.72. Staticness bought it nothing.
- Static-**near-equal** `four_path.yaml`: `app_only` is within ~2% of `learned`.

And a second axis exists that the thesis cares about far more, because it is the intent axis:
`app_only` recovers **39% / 55% / 81%** under `interactive` / `presenter` / `passive`. Holding
the network fixed and varying only what the application asks for, the scheduler's contribution
more than doubles.

**Evidence required:** a measured 2-D map — headroom heterogeneity × intent strictness, cell
value = `app_only`/`learned` recovery ratio (W4).

### If T2 does not land — the fallback narrative, and when to call it

T2 is the ambitious claim and it is the one that can fail. The chapter has a fallback that is
already evidenced, and knowing this in advance should make W1 *less* fraught, not more: the
backbone does not depend on it.

**The fallback contribution is joint application–network co-optimization**, not "multipath
beats single-path." The latter is thirteen years old (MPTCP, MPQUIC) and the thesis's own
Chapter 4 already argues it more rigorously via the single-path ceiling. The former is a real
gap in the literature and the repo already closes it: the ABR line of work (Pensieve) adapts
rate over one exogenous path; the multipath-scheduling line (ReLeS, Peekaboo, RFC 8684)
schedules a given, exogenous load. **Nobody co-optimizes both.**

The evidence is on disk and the effect sizes are large — the two-sided ablation is the crux,
and no prior system has one:

| | `learned` | `app_only` (rate only) | `path_only` (split only) |
|---|---|---|---|
| `interactive` | 0.636 | 0.247 — **39%** | 0.575 — 90% |
| `presenter` | 0.736 | 0.407 — **55%** | 0.615 — 84% |
| `passive` | 0.808 | 0.657 — 81% | 0.671 — 83% |
| NS-3 (zero-shot) | 0.388 | 0.236 — 61% | 0.340 — 88% |

Both halves lose, on both bodies, under every intent. Supporting contributions that stand
regardless of T2: the headroom-heterogeneity law (T3), the `trainSD` methodology, and the
validated mock↔NS-3 surrogate with its honest failure mode (`single` inverting).

The thesis's printed subtitle is already *"From Single-Path Selection to Joint
Application-Multipath Co-Optimization"* — the fallback is not a retreat, it is what the title
page already promises.

**Decision schedule.** Today is 2026-07-26; submission is 2026-08-25.

| Date | Gate |
|---|---|
| **2026-08-08** | **W1 go/no-go.** Has the conditioned policy cleared the §3.6 bar on at least one intent column at 3 seeds? If not, stop W1 and lead with co-optimization. |
| **2026-08-18** | **Experiments frozen.** Whatever is measured is what ships. Remaining time is writing, figures, and compile. |
| **2026-08-25** | Submission. |

**Run the fallback backbone unconditionally and immediately** — D2b (running), W4+D6, D4, W5,
figures. It is mostly evaluation-only, it is needed under *both* narratives, and it must not
be gated on the W1 decision. The 08-08 gate therefore decides only **which claim the chapter
leads with**, never which experiments get run. That is what makes it a cheap decision.

Three outcomes, all publishable:

1. **W1 clears the bar** → conditioning is the chapter's headline; co-optimization is the
   design that makes it possible. Best case.
2. **W1 ties the specialists** → still a result. One model replaces three and handles mid-call
   intent changes natively (§3.7), which the specialists structurally cannot. Report it as
   parity plus a capability the baseline lacks.
3. **W1 loses** → lead with co-optimization, and report the conditioning attempt as a finding
   rather than a failure. You already have the mechanism from `RESULTS.md` §3.1: an objective
   can price a term too weakly to generate the gradient that would train against it
   (`b_latency: 0.1` on `passive`). "Intent conditioning is harder in the continuous,
   multi-objective setting than in the discrete one, and here is why" is a coherent negative
   result that pairs with Chapter 4's positive one.

In every branch, **W2's proposition still ships** (§4). It is mathematics, not an experiment,
it costs an afternoon, and it discharges a claim the thesis has already made in its
related-work chapter. Do it regardless.

---

## 3. W1 — Role-conditioned single policy

This is `ROADMAP.md` 4.3 and `REWARD_TUNING.md` §7 level 2. Both already scope it; this
section adds the thesis-side acceptance criteria and one design constraint they do not state.

### 3.1 The prerequisite: the normalizer confound — and how to avoid paying for it

`build_app_obs` and `build_path_state` (`src/ns3env/realtime_env.py:164–241`) divide latency
and jitter by `weights.latency_norm_ms` / `jitter_norm_ms` — **which are themselves
per-profile** (200/400/800 and 50/100/150 ms). So the role is *already* encoded in the
observation, implicitly and inconsistently: the same 90 ms of measured latency presents as
0.45 to an interactive agent and 0.11 to a passive one. A conditioned policy cannot
distinguish "genuinely high latency" from "relaxed role" under that scheme.

There are two ways to fix it, and they differ in cost far more than in cleanliness.

#### Variant A — additive (recommended: try this first)

**Leave the existing features untouched and append the normalizer to the intent vector.** The
network can then recover the raw quantity as `normalized × norm`, so the information is
present and the confound is resolvable without changing what any existing feature *means*.

Most of it comes free: the deadline is already in the intent vector (§3.3) and tracks the
latency normalizer almost exactly across the three profiles — 180/200, 400/400, 800/800. Add
`latency_norm_ms / 800` explicitly anyway ($k = 5$ rather than 4); it costs one input weight
per hidden unit and removes the ambiguity entirely.

**Why this is the right default:** it keeps the training distribution of every existing
feature identical, which means **D2b's matched-budget specialists remain a valid baseline**.
Under Variant B they do not, and you would owe a retrain of all three specialists (~13 h) just
to have something fair to compare against. That is the difference between conditioning being
an *addition* to the chapter and conditioning being a *fork* in the evidence.

The observation *dimension* still changes, so old checkpoints will not load — that is true of
both variants and is unavoidable. The point is that the *semantics* of the retained features
are unchanged.

**The trade, stated honestly:** you are asking the network to learn a product rather than
handing it a consistent scale. Optimization is marginally harder, and if the conditioned
policy underperforms this is the first thing to suspect.

#### Variant B — fixed normalizers (the roadmap's approach; fall back to it)

Introduce observation normalizers independent of the profile — keep the interactive values
(200 ms / 50 ms) as the fixed scale and clip wider, since they are the standards-anchored ones
(G.114, Y.1541). Do **not** reuse `QoEWeights.latency_norm_ms` for observation scaling; split
the two concerns, so the reward keeps its per-intent normalizers and only the observation
scale becomes global.

Cleaner in principle, and if Variant A shows signs of struggling to separate the two effects
this is the answer. But budget for retraining the specialists under the new contract before
quoting any comparison against them.

#### Either way

Add the intent as an **explicit** input (§3.2) — the normalizer fix alone does not condition
anything, it only removes an ambiguity.

### 3.2 The design constraint the roadmap does not state — and it is the whole point

`REWARD_TUNING.md` §7 says the role vector lands in "`build_path_state`'s `glob` slot." **For
the app agent that is correct. For the path agent it is, on its own, provably useless** — this
is exactly T1.

The path agent's actor is a shared per-path encoder producing one logit per path, softmaxed
into the split. Anything appended to `glob` alone is broadcast identically to every path, so
it shifts every logit by the same amount, and the softmax is invariant to that. **A policy
conditioned only through `glob` will consume the intent and produce a bit-identical split.**

> **CORRECTED 2026-07-29 — the sentence in bold above is false for the deployed architecture.
> See `RESULTS.md` §10.2 (three measured premise violations) and §10.4.3 (the trained-policy
> measurement).** The softmax identity is untouched; what fails is its *antecedent*, that
> global-only conditioning shifts every logit by the same constant. Three things break it: the
> `tanh` squash before the softmax, the shared encoder being an MLP over the *concatenation*
> `glob ⊕ pathᵢ` rather than an additively separable scorer, and the Variant A normalizer
> (§3.1), which is itself part of the intent and divides a per-path column. Measured on trained
> policies the `glob`-only arm's divergence is **0.146**, not 0, with only 29% of its logit
> perturbation in the common mode the softmax discards.
>
> **Do not treat the `glob`-only arm as a null control.** It is a working policy — it matched
> the specialists on 3/3 roles and *outscored* the per-path arm at two of three (§10.4.2). The
> exact claim survives only for **additively separable** scorers, where it holds to 3.8e-09.
> Everything below about routing the intent into the per-path rows still stands, but as an
> argument about which routing carries a *guarantee*, not about which one performs better —
> per-path conditioning costs 30 input dims and has not paid for them on any axis measured.

So W1 must inject the intent in **both** places:

- **App agent** (`build_app_obs`): append the intent features. The app agent's action is a
  scalar bitrate, not a comparison, so the global slot is the right and only place. No
  cancellation issue here.
- **Path agent** (`build_path_state`): append the intent to `glob` **and** concatenate it onto
  **each per-path row** before the shared encoder — mirroring Chapter 4's `Two-Stream-Concat`
  design, where the intent is broadcast into the per-candidate feature rows so the nonlinear
  scorer can let it interact with each path's own features.

Concretely, in `build_path_state`, per-path rows go from 6 features to $6 + k$ where $k$ is
the intent width, and `glob` from 4 to $4 + k$. Keep the intent *broadcast* rather than
learned per path, so the parameter count stays independent of the path count — that property
is load-bearing for the thesis's scalability claim.

> Build the `glob`-only variant too. It is not wasted work — it is the control arm for W2, and
> it is the arm that should produce an *exactly* constant split. Make it a config flag, e.g.
> `intent_conditioning: none | global | perpath`.

### 3.3 What to put in the intent vector

Keep it small and make it the thing the reward actually uses. Suggested $k = 4$:

| Feature | Source | Normalization |
|---|---|---|
| $b$ (delay weight) | `QoEWeights.b_latency` | as-is; range ~0.1–0.5 |
| $c$ (jitter weight) | `QoEWeights.c_jitter` | as-is |
| $d$ (loss weight) | `QoEWeights.d_loss` | $/2$; range ~0.7–2.0 |
| deadline | `deadline_ms` | $/800$; range 180–800 |
| latency normalizer | `QoEWeights.latency_norm_ms` | $/800$; range 200–800 — **Variant A only** (§3.1); drop it under Variant B, where the observation scale is already fixed |

Rationale for including the deadline explicitly: it is not in the reward weights, but it
changes what counts as a delivered frame, so a policy that cannot see it cannot know how much
delay it is allowed to spend. It is also the feature that makes **zero-shot interpolation**
(W3) meaningful and continuous.

Rescale the vector so its components are on a comparable scale to the path features — Chapter
4 does the same and calls it out.

### 3.4 Per-episode intent randomization

Reuse the per-episode `DynamicsRandomization` plumbing in `hierarchical_train.py` (the hook
around line 156). Sample the intent per episode. **Use a stratified schedule, not i.i.d.
uniform** — repeat each profile to fill the episode budget, then shuffle, so every intent gets
an equal number of episodes. Chapter 4 does exactly this and the thesis describes it; matching
the protocol makes the two chapters comparable.

Sample from a **continuous** region, not just the three named points: interpolate the four
features between profiles, and include the three named profiles as anchors. This is what makes
W3 test generalization over the intent *space* rather than across three memorized points.

### 3.5 Reward-scale concern (probably a non-issue — measure, do not pre-empt)

`ROADMAP.md` 4.2 flags that mixing profiles in one policy might need PopArt because the
profiles have different reward magnitudes. The premise is weak: the profile weight sums span
only ~1.7× (3.5 / 3.4 / 2.1), and with $\gamma = 0.99$ over a roughly $[-1,1]$ per-frame
reward, returns are bounded around 100. A standard critic handles that.

**Measure before reaching for PopArt:** train one profile per seed and compare the critics'
target scale. Only enable PopArt if that measurement justifies it. PopArt has never had a
clean run in this repo and carries no result in either direction.

### 3.6 Acceptance criteria

W1 succeeds if, on the dynamic scenario with 3 training seeds:

1. **Beats the bar** of §2/T2 — **0.6352 / 0.7348 / 0.8182**, as re-derived from D2b
   (`RESULTS.md` §10.4.1) — or comes within `trainSD` of it. The original text required a
   *win* on `passive`; that requirement is dropped, because the specialist there is not
   measurably weaker than the others (see the superseded note in §2/T2). Parity on all three
   is the criterion, and it is met (§10.4.2, §10.4.4).
2. **Ranking stable**: `learned` first in every evaluation cell, in every intent column.
3. **Behaves like the specialists**: latency and bitrate rise monotonically as the intent
   relaxes, matching the 49/58/93 ms and 2626/3304/3400 kbps pattern of `RESULTS.md` §3.
4. Reports `trainSD` alongside every margin.

A conditioned policy that *ties* the specialists is already a thesis result — it replaces
three models with one and handles mid-call intent changes natively. It does not need to win.

### 3.7 The bonus the thesis wants: mid-call intent change

Once conditioned, an intent change is just an input flip — no policy swap. A single evaluation
episode that switches `interactive → presenter` at $t = 15$ s and shows the policy retargeting
latency/bitrate within a second or two is a **strong, cheap figure** and something the
specialist design structurally cannot do. Run it; the thesis will use it.

---

## 4. W2 — The softmax cancellation experiment

The empirical companion to T1. Two parts, one cheap and one moderate.

### 4.1 The numerical check (minutes, no training)

With any trained scoring policy:

1. Fix a `PathState` (`glob`, `paths`, `mask`).
2. Sweep the intent vector across its whole range, injecting it **only** into `glob`.
3. Assert the resulting split is identical across the sweep to ~1e-7.
4. Repeat with the intent concatenated onto the per-path rows; assert the split **moves**, and
   report by how much.

Make this a **test** (`tests/test_intent_conditioning.py`), not just a script — it is a
property, it is cheap, and Chapter 4 has the analogous check ("holding path features fixed and
varying only $\mathbf{w}$ leaves every pairwise $Q$-difference constant to within $10^{-5}$").
The thesis will cite the tolerance, so report the actual number you measure.

### 4.2 The behavioral experiment (one training arm)

Train the `global`-only-conditioned arm and the `perpath`-conditioned arm, 3 seeds each, on
the dynamic scenario with intent randomization. Report:

- **QoE per intent** for both arms. Prediction: the global-only arm converges to a single
  intent-agnostic compromise policy and is beaten in every column.
- **Behavioral divergence.** Chapter 4 defines it for a discrete choice: with $d$ distinct
  paths chosen across $K$ intents in a fixed context and $N$ candidates,
  $\mathrm{div} = (d-1)/(\min(K,N)-1) \in [0,1]$. **Adapt it to a continuous split** — hold the
  decision context fixed, vary the intent across the $K$ profiles, and take the mean pairwise
  total-variation distance between the resulting splits, normalized to $[0,1]$:

  $$\mathrm{div} = \frac{2}{K(K-1)} \sum_{i<j} \tfrac{1}{2}\lVert w^{(i)} - w^{(j)} \rVert_1$$

  The global-only arm must score **exactly 0** by T1. That is the point: the metric bottoms
  out at the theoretical prediction, which is much stronger evidence than "it scores low."

Sample contexts from evaluation rollouts so the states are on-distribution.

### 4.3 Why this is worth a training arm

It converts an architectural assertion into a *measured* design principle that generalizes
beyond this system: any comparison-based selector — `argmax` or `softmax` — must route its
conditioning into the per-alternative terms. That is the most portable thing either chapter
produces, and Chapter 5 currently contributes nothing to it.

---

## 5. W3 — Zero-shot intent interpolation

The direct analog of Chapter 4's zero-shot section, which reports monotone behavior along an
unseen intent segment with a Spearman $\rho = -1.000$. Chapter 5 has no counterpart.

**Evaluation only, once W1 exists.** Take the conditioned policy and sweep the intent along a
continuous segment between two trained anchors — the cleanest axis is the deadline, 180 → 800
ms, with the weight vector interpolated alongside it:

$$g(\lambda) = (1-\lambda)\, g_{\texttt{interactive}} + \lambda\, g_{\texttt{passive}}, \quad \lambda \in [0,1]$$

Sample ~11 points, evaluate each over 3 seeds × 5 episodes, and report:

- Delivered **latency** against $\lambda$ — must rise monotonically. Report Spearman $\rho$.
- Delivered **bitrate** and **VMAF** against $\lambda$ — must rise monotonically.
- **No single step** should carry a disproportionate share of the span (Chapter 4 reports "no
  step more than a quarter of the span"); a step function means the policy memorized three
  points rather than learning the space.
- **Modest extrapolation** beyond both endpoints ($\lambda = -0.2$, $1.2$) — does the trend
  continue or does it break? Chapter 4 reports that it continues; either answer is publishable.

Exclude the intent points used as training anchors from the "unseen" claim, and say which
$\lambda$ values were trained on. If §3.4's continuous sampling is used, *no* interior point
was trained on and the claim is stronger — say so explicitly.

---

## 6. W4 — The two-dimensional regime map

This is Chapter 5's headline figure and it is **evaluation-only against checkpoints already on
disk**. Highest evidence-per-hour item on this list.

**Rows — headroom heterogeneity.** Sweep the axis `TUNING_DYNAMICS.md` identifies as governing:
the even-split share versus the weakest path's residual capacity. Move it with (a) per-path
capacity spread in `topology:` and (b) the hazard rates in `dynamics:`. Use the existing
`configs/dynamic_ood_{harsh,mild}.yaml` as the extreme rows — they are already guarded as
held-out envs by `tests/test_critic_layernorm.py::test_ood_configs_are_held_out_eval_envs`,
which means this run **doubles as D6**.

Define the row coordinate quantitatively so the figure has a real x-axis, not a set of labels.
Suggested: $\min_i (\text{residual}_i) / (\text{offered rate} / N)$, averaged over the episode
— a value below 1 means the even split overdrives the weakest path.

**Columns — intent strictness.** The three profiles of `configs/profiles/`. If W1 lands, use
the conditioned policy and sweep the deadline continuously instead, which makes it a genuine
2-D surface rather than a 3-column grid.

**Cell value — `app_only` / `learned` recovery ratio.** The cleanest scalar for "how much did
the scheduler contribute here." Nine reference points already exist in `TUNING_DYNAMICS.md`
§4 (ranging 0.09 to ~0.98) and can seed the grid.

**What it should show, and what to do if it does not:** the ratio should fall as headroom gets
more heterogeneous and as the intent gets stricter. If it turns out the two axes are not
separable — if intent strictness only matters when headroom is tight — that is a *better*
finding than the additive one, and the thesis should say so. Report the interaction, not just
the marginals.

---

## 7. W5 — Flat vs scoring, and the invariance evidence

The ablation that justifies this repo's architecture, and it has never been run. Chapter 4
carries the discrete counterpart in full; Chapter 5 asserts the expectation in prose.

1. **Flat vs scoring.** Train `path_arch: flat` on the dynamic scenario, 3 seeds, and grade
   against `scoring` under all three intents. Expected: only the mask-aware scoring agent
   handles a changing live-path count, because the flat agent has no representation for a path
   appearing or disappearing. *Expected is the word Chapter 4 does not have to use.*
   - **Watch for a confound.** The flat action arrives tanh-squashed from the Gaussian policy
     and is *then* softmaxed by `PathAgent.to_split`, while the entropy target is $-N$ in raw
     action space — a documented mild mismatch (`RL_AGENT_DESIGN.md`, correctness notes). If
     flat loses badly, rule this out before attributing the loss to architecture; a reviewer
     will ask whether the baseline was crippled.
2. **Permutation invariance.** `tests/test_scoring_agent.py` already verifies it as a property.
   Report it as an *experiment*: sample held-out contexts, permute the path order many times,
   and report the maximum deviation in the resulting split. Chapter 4 reports exact invariance
   over 32256 trials; match the form.
3. **QoE against live-path count.** The continuous counterpart of Chapter 4's regret-vs-$N$
   figure. Vary `min_active` and the churn rates to sweep the live-path count, and plot QoE (or
   the recovery ratio) against it for flat vs scoring. This is where the flat agent should
   visibly fail and the scoring agent should stay flat.

---

## 8. The existing queue, re-prioritized

`RUNBOOK.md`'s order is D2b → D3 → D6 → D4 → D5, ordered by evidence per hour. From the
thesis's side the order changes, because two of these unblock *load-bearing claims* and two do
not unblock any claim the thesis makes.

| Item | Thesis value | Verdict |
|---|---|---|
| **D2b** — matched-budget role retrain, 3×3 | **High.** §3 and §3.1 are the thesis's headline multipath table and its intent-transfer matrix, and both rest on one seed per role with one double-budget confound. | **Running now.** Let it finish. Then re-grade and update `RESULTS.md` §3/§3.1 *and* tell the thesis, because Chapter 5 quotes those numbers. |
| **D4** — multi-seed NS-3 eval | **High.** §7 is Chapter 5's *only* packet-level evidence and it is one seed, five episodes. Eval-only. | Promote above D3. Cheap, and it hardens the claim most exposed to a reviewer. |
| **D3** — DroQ/PER ablation | **Medium.** The thesis does not currently claim DroQ or PER help; it just uses them. An ablation converts an unstated assumption into a stated one. | Keep, but below the intent work. Note the UTD-2-vs-10 caveat: a null result bounds a weak version of the claim. Say so rather than over-reading it. |
| **D6** — DR on held-out envs | **Medium.** Turns "DR is negative" into "DR trades nominal performance for robustness," which is a genuinely different and more useful claim. Chapter 6's generalization section has a gap pointing at exactly this. | **Fold into W4** — same configs, same eval run. Nearly free if done together. |
| **D5** — NS-3-native training | **Medium-low for the thesis, high for the repo.** The thesis's claim is that a mock-trained policy *transfers*, which §7 supports. "It learns on the real body" is a stronger claim the thesis does not need to make. | Last. ~12 h sequential for 3 seeds. If time is short, this is the one to cut. |

**One thing to add to D2b when it completes:** the runbook's re-grade commands produce the
tables, but nothing currently regenerates **figures** from them. See §9.

---

## 9. Figures — the thesis has none

**No figure exists for any result in `RESULTS.md`.** The 147 PNGs on disk are all in
`runs.old/` and predate the entire measurement campaign by 16+ days. `--figures` was never
passed on any current run. Chapter 5 has zero figures against Chapter 4's five.

`evaluation/generate_figures.py` renders from any `evaluation_results.json`:

```bash
uv run --extra viz python evaluation/generate_figures.py <eval_dir>
```

What the thesis needs, in priority order:

| # | Figure | Renders from | Why |
|---|---|---|---|
| **F1** | **Within-episode split trace**: per-path split, path liveness, per-path capacity on a shared time axis | `figure7_split_behavior` + `figure6_timeseries`, any dynamic eval dir | **The single most important figure in the chapter.** The whole mechanism claim — "the agent reallocates away from a churning path" — is currently asserted in prose and never shown. |
| **F2** | The 2-D regime map | W4 output; new plotting code | Chapter 5's headline finding. Counterpart to Chapter 4's ceiling figure. |
| **F3** | QoE by policy × intent | `figure1_qoe`, the three `ab-prof2-*` dirs | The 8-row table reads poorly; a grouped bar or slope chart is far better. |
| **F4** | Zero-shot intent sweep (latency/bitrate vs $\lambda$) | W3 output | Direct counterpart to Chapter 4's zero-shot figure. |
| **F5** | Training curves per intent, incl. the collapsed attention seed | `history` array in every `runs/*/stats.json` | Appendix. A training curve is the most direct evidence that a `trainSD` is a *collapse* rather than noise. |
| **F6** | Decision time distribution | `figure4_decision_time` | Answers the per-frame inference gap in Chapter 6 §6.2.1. **No run needed** — already recorded. |

Ship figures as PNG at a resolution that survives print. The thesis puts them in
`thesis-report/figures/` with a `p2` prefix (Chapter 4's are `p1eval_*`, `p1app_*`), so name
them `p2eval_split_trace.png`, `p2eval_regime_map.png`, and so on.

---

## 10. Reporting contract

`RESULTS.md` already states its own rule — "every number cites the artifact it came from,
nothing here is an estimate" — and it is the best thing about this repo. Extend it:

1. **Cite the artifact path for every number.** The thesis copies numbers out of `RESULTS.md`
   verbatim; a number without provenance cannot be defended in a defense.
2. **`trainSD` accompanies every margin, always.** Measuring it overturned three of four
   verdicts in D1. A margin smaller than `trainSD` is a statement about which seed was drawn,
   not about the method — and the thesis now says exactly that, in print, as a methodological
   position. Do not let a number into `RESULTS.md` without it.
3. **Ranking stability per cell, not just on the mean.** "First in 9/9 cells" and "first on
   average" are different claims.
4. **Negative results are wanted.** The DR and attention-pool results are *in* the thesis as
   ablations, and the attention-pool seed collapse is used to make a methodological point.
   `RESULTS.md` §8's "what is and is not supported" table is a model. Do not quietly drop an
   arm that did not work.
5. **When a result changes, say which thesis claim it touches.** §1.3 above lists the seven
   claims the thesis currently makes from this repo. If a rerun moves one, flag it — the prose
   quotes the numbers.
6. **Distinguish "not measured" from "measured null."** `RESULTS.md` §8 does this well
   (unevidenced vs. refuted vs. supported). Keep it.

---

## 11. Budget and scheduling

**30 days to submission (2026-08-25).** Measured facts from `RUNBOOK.md`:

| | Cost |
|---|---|
| Mock training, 100 episodes | ~4–4.5 h per seed; **3 seeds concurrently** under `OMP_NUM_THREADS=4` |
| NS-3 training, 100 episodes | ~4 h — same as mock — but **strictly sequential** |
| `ab_eval`, 3 checkpoints × 3 seeds × 5 episodes (mock) | ~15 min |
| `ab_eval` on `--backend ns3` | slower and sequential; time it before scaling |

**Two hard constraints:**

- **D2b is running right now** (`runs/prof2-interactive-s{1,2,3}`, started 19:31 on 2026-07-26,
  ~episode 13/100, six live `train.py` processes; `RUNBOOK.md:78` marks the progress point).
  The presenter and passive loops have not started. **Do not launch competing training** — the
  box is 16-core and GPU-less, and three concurrent runs already saturate it.
- **NS-3 cannot be parallelized.** `ns3ai_utils.Experiment` and `ns3-ai-msg-interface.h` both
  default the shared-memory segment to `"My Seg"` and nothing overrides it; two concurrent
  `--backend ns3` processes collide (one completes, the other hangs). Lifting this means
  threading a `segName` through `Ns3DataPlane` *and* adding a matching C++ CLI argument — new
  code on both sides of the bridge, not currently written. Probably not worth it inside 30
  days unless D5 becomes critical.

**Suggested schedule.** W1's code change is small and can be written *while D2b runs*; that is
the best use of the next ~9 hours. Then, in order: W1 training (3 seeds, ~4.5 h), W2's second
arm (~4.5 h), W5's flat arm (~4.5 h), D3 (~5 h). Evaluation-only items (W3, W4+D6, D4,
figures) fill the gaps and cost well under an hour each. D5 last, or not at all.

**Two dates gate this** (full rationale and the three outcomes in §2, "If T2 does not land"):

- **2026-08-08 — W1 go/no-go.** If the conditioned policy has not cleared its §3.6 bar on at
  least one intent column at 3 seeds, stop and lead with co-optimization.
- **2026-08-18 — experiments frozen.** Remaining week is writing, figures, and compile.

The fallback backbone — D2b, W4+D6, D4, W5, figures — is needed under **either** narrative, so
run it unconditionally and never gate it on the 08-08 decision. Because of that, W1 slipping
costs the chapter its crown but not its spine.

**If everything slips**, the minimum that still makes Chapter 5 the core is **W2's numerical
check plus W1 at one seed** — the proposition plus one demonstration that a conditioned policy
works. Both fit in a day. Everything else hardens a chapter that would already have its
theory and its central claim.

---

## 12. Repo hygiene worth fixing while you are in here

Small, found while auditing. None affect results.

- **Dangling doc references.** `docs/IMPLEMENTATION.md` and
  `docs/PATCH_TIER1_SAMPLE_EFFICIENCY.md` are staged as deleted, but `RUNBOOK.md` Step 2 still
  cites "`PATCH_TIER1` §Acceptance" and "`PATCH_TIER1_SAMPLE_EFFICIENCY.md` Verification step
  3", and `SLIDES.md`'s header still names `IMPLEMENTATION.md` as its source of truth.
- **`OVERVIEW.md` says "Nine files"** for a `docs/` that now holds ten — eleven with this one.
  Add a row for this file to its canonical-for table: *"THESIS_BRIEF.md — why the work matters
  to the thesis, and the priority order that follows from it."*
- **`SLIDES.md` is frozen at 2026-07-10** and its numbers contradict `RESULTS.md`. It says so
  itself, but anyone skimming will still quote it. Consider a one-line banner at the very top.
- **Stale bytecode:** `src/rl/__pycache__/transport_agent.cpython-312.pyc` has no corresponding
  `.py` — a removed module. Harmless, but confusing to a grep.
- **`RUNBOOK.md:78`** carries `# TODO: Done till here` inside a bash block. Fine as a progress
  marker; just remember to move it as D2b advances.
