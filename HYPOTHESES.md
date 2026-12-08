# Hypotheses

Each hypothesis has a **prediction**, a **falsification criterion**, and a **status**. Status vocabulary:

- `UNTESTED` — no data
- `PILOT` — tested on dev tasks only, preliminary
- `SUPPORTED` / `REFUTED` — tested on the frozen test set with the preregistered analysis
- `ABANDONED` — dropped, with reason recorded in [FAILURES.md](FAILURES.md)

Notation: $f(S)$ = expected success of the agent on the task distribution with the exact skill subset $S$ injected into a fixed slot of the system prompt (fixed canonical order, same position for every condition). $m(A)$ = Möbius coefficient of $A$ (see [THEORY.md](THEORY.md) §2). Effects are in percentage points (pp) of pass rate. Scale: additive in **pp** (linear probability), with log-odds reported as a secondary check, because near-ceiling tasks manufacture spurious negative pp interactions.

---

## H0 — semantic content vs. length (the gate)

**Claim.** A real skill's effect on success is not explained by its length or its "sounds like an instruction" genre.

**Prediction.** Define the ladder effect contrasts
$\Delta_{\text{len}} = f(L_1) - f(L_0)$,
$\Delta_{\text{genre}} = f(L_2) - f(L_1)$,
$\Delta_{\text{sem}} = f(L_3) - f(L_2)$,
and the direction test $\Delta_{\text{inv}} = f(L_4) - f(L_2)$ for the *inverted* skill (same length, structure and register, directives flipped).
Then $\Delta_{\text{sem}} > 0$ for most skills, and $\operatorname{sign}(\Delta_{\text{sem}}) = -\operatorname{sign}(\Delta_{\text{inv}})$ with both beyond the equivalence margin.

**Falsified if.** $|\Delta_{\text{sem}}|$ lies within the equivalence margin (±3 pp, TOST) for the pooled skill random effect — i.e. real skills are indistinguishable from length-matched generic advice — **while behavioral probes show the skills were actually followed**. That outcome is not a bug: it is the "words don't matter, tokens do" paper, and it must be reported as such.

**Status:** `UNTESTED`

---

## H1 — interaction magnitude

**Claim.** Skills compose approximately additively: pairwise interaction terms are small compared to single-skill effects.

**Prediction.** In a random-effects model with per-pair interactions $m_{ij} \sim \mathcal{N}(\mu_\tau, \tau^2)$, the estimated variance component satisfies $\tau \le 2$ pp, and the share of variance in $f$ explained by all $\binom{k}{2}$ interaction terms is below ~10%.

**Falsified if.** $\tau > 2$ pp with a lower confidence bound above 2 pp (bootstrap over tasks), or if the interaction block explains a materially larger share (preregistered threshold: 20%).

**Why it matters.** If $\tau$ is small, every method paper that tunes skill *combinations* is chasing noise, and the field should stop. If $\tau$ is large, combination choice is a real optimization problem and the predictability question (H3) is the useful one.

**Status:** `UNTESTED`

---

## H2 — submodularity / diminishing returns

**Claim.** The success set function is submodular in expectation: adding a skill to a larger set helps no more than adding it to a smaller set.

**Prediction.** $\mathbb{E}[m_{ij}] \le 0$ (equivalently, $f$ has non-positive pairwise coefficients in the pp model), and the marginal gain of a skill decreases monotonically in subset size, so greedy selection is near-optimal and the Pareto frontier of $(f, c)$ is concave.

**Falsified if.** $\mathbb{E}[m_{ij}] > 0$ with a CI excluding 0 (supermodular — synergy dominates, greedy is provably bad and combinatorial selection matters), or if the marginal-gain curve is non-monotone.

**Status:** `UNTESTED`

---

## H3 — text-predictable interactions

**Claim.** Whether two skills interfere is predictable from their text alone, so a harness can anticipate conflicts without running the pair.

**Prediction.** In a hierarchical model $m_{ij} = \gamma^\top z_{ij} + \varepsilon_{ij}$ with $z_{ij}$ built from (i) *directive conflict* — pairs whose instructions oppose each other ($-$), (ii) *semantic redundancy* — high embedding similarity, expected to waste budget ($-$), (iii) *complementarity* — one skill's output is the other's input, e.g. write-test → run-test ($+$), and (iv) combined length, the coefficient vector $\gamma$ is estimable and out-of-sample $R^2 > 0$ at the pair level, with the conflict feature carrying a negative coefficient.

**Falsified if.** No text feature predicts interaction sign out-of-sample better than chance (AUC ≤ 0.5 + margin) — meaning composition is an empirical black box that must be measured, not read off the documents.

**Status:** `UNTESTED`

---

## Secondary / exploratory (not preregistered, reported as such)

- **S1 — reliability.** Skills reduce *variance* across seeds even when they do not move the mean (pass^k, seed-to-seed standard deviation). Cheap to measure: extra seeds on a task subsample.
- **S2 — declared graph vs. measured sign.** pstack's README declares a dependency graph (e.g. `teach` → `how`,`why`). Do declared dependencies coincide with measured synergies ($m_{ij} > 0$)?
- **S3 — negative skills.** Some skills may be reliably harmful. Which, and do they share text features?
- **S4 — context-budget dose–response.** Is there an optimal amount of injected skill text at fixed task, and does the optimum depend on model capability (8B vs 30B)?

## Provenance of this document

Written 2026-12-07 from the research design review in [RESEARCH_LOG.md](RESEARCH_LOG.md) (2026-12-07, opus-5-5 consultation) plus the literature in [LITERATURE.md](LITERATURE.md). No hypothesis here is derived from data; all statuses are `UNTESTED`.

## Status as of round 12 (2026-12-08)

Nothing in this file has been tested on the test split yet. The statuses below record **what the instrument
development established**, which is itself evidence and is labelled as such.

| Hypothesis | Status | Evidence so far |
|---|---|---|
| **H0** (semantic vs length) | `UNTESTED` | The apparatus exists and is validated: three real skills have hand-written, length-matched L2/L4 controls (≤0.81 % token deviation, matched structure), the ladder runs at `--layer generic` / `--layer inverted`, and `single_block_contrasts` computes the real-vs-control difference within task. The main factorial (1200 rollouts) is running; the placebo/inverted arms are queued. **No outcome has been read.** |
| **H1** (interaction magnitude) | `UNTESTED` | The confirmatory question was **narrowed** before data: with 25 test tasks the study tests the *pooled average marginal effect* of adding a skill, not interaction structure. The factorial still estimates all pairwise terms as exploratory contrasts, but a confirmatory interaction claim would need either many more tasks or a wider margin, and is not claimed. |
| **H2** (submodularity) | `DEFERRED` | Same reason as H1: at 25 tasks the pair-level intervals are ≈±12 pp, so a submodularity verdict would be uninformative in either direction. The estimator (`submodularity_test`, Wald homogeneity) is implemented and tested; it is not being spent on an underpowered question. |
| **H3** (text-predictability) | `DEFERRED` | Unchanged from the original statement: 4 factors give 6 real×real pairs, which cannot support a fitted feature model. Requires the larger design. |
| S1 (reliability), S2 (declared graph), S3 (negative skills), S4 (dose–response) | `UNTESTED` | Exploratory; S2 and S4 need designs not yet run. S3 comes free from the per-skill table. |

**What was established instead (instrument work, not hypothesis tests):**

1. A verifier self-check that rejects any task whose reference solution fails or whose stub passes: 33/34 polyglot Python tasks valid, 155/158 HumanEval (the latter demoted to a secondary stratum and then dropped at freeze).
2. Three distinct serving failure modes on this hardware, each diagnosed and recorded ([FAILURES.md](FAILURES.md)): a 30B MoE quantisation incompatibility, a vLLM engine deadlock (`running=3`, `0.0 tok/s`), and KV exhaustion at long context (concurrency 1.29× at 32 k).
3. Four protocol failures that would have silently corrupted any measurement, each caught by a test or a trajectory dump: truncated thinking with no action, turn-1 submit on an untouched workspace, signature rewriting that breaks collection, and two concurrent runners double-writing a run directory.
4. A workable instrument: Qwen3-14B-AWQ, thinking off, frozen caps, 30.4 % baseline success on the dev split with 4 of 8 tasks contributing and zero infrastructure errors.
5. The confirmatory estimator's arithmetic corrected twice — the factorial contrast has Σa_c² = 1/16, not the single-cell 1.25, which is the difference between "infeasible at 25 tasks" and "≈±2–4 pp".

---

## Status after the confirmatory run (2026-12-08)

The pre-registered hypothesis was a **directional test of the pooled per-document main effect** (PREREGISTRATION §3.1), with a pre-registered equivalence test at ±5 pp alongside it. Its outcome is now known.

### Confirmatory hypothesis — RESULT: equivalence supported, difference not significant

| | |
|---|---|
| Estimate | **+1.17 pp** |
| 90 % CI ($t_{24}$) | [−0.07, +2.40] pp |
| 95 % CI ($t_{24}$) | [−0.32, +2.66] pp |
| Test of Δ̄ ≠ 0 | **not rejected** (p = 0.12) |
| TOST, ±5 pp margin | **equivalence declared** (p < 0.001) |
| MDE at 80 % power | ≈2.1 pp |
| Status | **SUPPORTED for equivalence; NOT SUPPORTED for a non-zero effect** |

Read together: any average per-document effect of these four skills is smaller than the pre-registered 5 pp margin, and the design had essentially full power to detect a 5 pp effect. See [RESULTS.md](RESULTS.md).

### What happened to the original H0–H3

| Hypothesis | Status | Why |
|---|---|---|
| **H0** (semantic content vs length) | **`INCONCLUSIVE — the arms are confounded`** | Both arms ran (300 rollouts each). The no-document baseline differs by 5–8 pp between the factorial run and the arm runs (4.0 % vs 12.0 % and 9.3 %), so a raw cross-run comparison is confounded with that shift, and all six difference-in-differences estimates flip sign against it (+1.3 to +9.3 pp, none significant). The arms cannot answer H0 in either direction; a control loop must sit **inside** the factorial. See [RESULTS.md §7](RESULTS.md). |
| **H1** (interaction magnitude τ) | `DEFERRED` | With 25 tasks the pair-level 90 % intervals are ≈±12 pp. The factorial estimates every pairwise contrast as exploratory, but a τ or additivity verdict would be uninformative in either direction. Not spent. |
| **H2** (submodularity) | `DEFERRED` | Same power argument as H1. |
| **H3** (text-predictability) | `DEFERRED` | 4 factors give 6 real×real pairs; a fitted feature model needs the larger design. |
| S1–S4 | `UNTESTED` | Exploratory; S3 (negative skills) is partially answerable from the per-skill table but no document reaches significance after correction. |

### A pre-registered secondary that did *not* rescue anything

D6 (non-degenerate tasks, pre-specified) gave +2.43 pp on 12 tasks, 90 % CI [−0.17, +5.03], and **failed** equivalence at ±5 pp (p_upper = 0.052). That is its only substantive content: the pooled equivalence result is partly carried by 13 of 25 tasks on which no effect was expressible. It is **arithmetic**, not a finding — D6/pooled = 25/12 exactly.

### A tempting narrative that the data refused

The four per-skill estimates span ≈8 pp (`root` +5.67, `subtract` −2.67), which invites "the interesting variance is between documents". A **selection-free** Hotelling $T^2$ test of equality across the four found **no evidence of heterogeneity** ($F(3,22)=2.19$, $p=0.118$). The spread is consistent with noise. This is recorded here rather than in a footnote because it is the second claim in this project that a pre-specified check killed after the analysis looked promising.

### The bundle hypothesis — RESULT: `REFUTED` by its own pre-registered replication

An apparent all-four-versus-none difference of **+8.00 pp** (p = 0.031) appeared in the confirmatory run and was stable across a turn-budget change. It was then tested under a pre-registered one-sided hypothesis with **fresh seeds**:

| analysis | $c0000$ | $c1111$ | difference | one-sided p |
|---|---|---|---|---|
| **pre-registered, seeds 3–5 (fresh)** | 13.33 % | 8.00 % | **−5.33 pp** | **0.88** |
| sensitivity, seeds 0–2 (reused draws) | 6.67 % | 10.67 % | +4.00 pp | 0.20 |
| all 6 seeds | 10.00 % | 9.33 % | −0.67 pp | 0.57 |

Pooled over every measurement of those two cells (900 rollouts): **+3.68 pp, Fisher p = 0.157** — indistinguishable from zero and exactly consistent with four documents contributing +1.2 pp each. The original +8.00 was a low draw of the no-document baseline, which across five independent measurements took the values **4.05 %, 5.33 %, 6.67 %, 10.00 %, 13.33 %**.

Two lessons recorded here because they generalise: **the no-document cell is the least stable quantity in this design**, so any contrast anchored on it inherits that variance; and **a re-measurement that reuses the same seed indices is not a replication**, even when it reproduces the number to two decimals — which the turn-budget run did (+8.00 against +8.00), and which should have been read as a warning rather than as confirmation.
