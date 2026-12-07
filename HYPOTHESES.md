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
