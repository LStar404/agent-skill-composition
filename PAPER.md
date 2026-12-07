# Draft: Do prompt-only agent skills change task success? A pre-registered factorial test

**Status: SKELETON.** Sections that depend on data are marked `PENDING DATA` and must not be filled from memory or expectation. Everything below is either fixed by the design or measured and cited to the file that holds it.

Working title candidates:
1. *Do prompt-only skill documents change task success? A pre-registered factorial test on a locally served 14B agent.*
2. *The words and the tokens: separating skill content from prompt length with a pre-registered factorial.*
3. *What a 1200-rollout factorial can and cannot say about agent skills.*

---

## Abstract

We report a **pre-registered 2⁴ factorial experiment** (25 frozen test tasks × 16 skill subsets × 3 seeds = 1,200 rollouts; Qwen3-14B-AWQ served locally, thinking disabled) testing whether the *wording* of prompt-only "skill" documents changes an agent's success on coding tasks.

Averaged over four pstack skill documents and over all combinations of the other three, adding a document changed pass rate by **+1.2 pp** (90 % CI −0.1 to +2.4; 95 % CI −0.3 to +2.7), inside the pre-registered **±5 pp equivalence margin** (TOST, p < 0.001) and not different from zero (p = 0.12), with a minimum detectable effect of ≈2.1 pp at 80 % power. That bound is stated over a suite in which **13 of 25 tasks were never solved under any condition**: the pooled margin corresponds to ≈±10 pp on tasks that can move, and the zeros inflate the degrees of freedom. On the 12 responsive tasks the per-document effect is **+2.4 pp** (90 % CI −0.2 to +5.0) and equivalence is *not* established. The four-document **bundle effect is therefore not excluded** (additive estimate +4.7 pp, 90 % CI −0.3 to +9.6). We describe the result as a **bounded per-document effect with an unresolved bundle effect**, not as a null.

Three further findings are exploratory but structured. (i) The **dose–response saturates**: mean success is 4.0 %, 10.3 %, 12.4 %, 11.0 %, 12.0 % for 0–4 documents, so almost the entire gain is the first document, and the linear extrapolation behind the bundle figure is **not supported in shape**. (ii) **No document, in any combination, lifted any of the 13 floor tasks**: 0 successes in 624 rollouts, a 95 % upper bound of ≈0.5 % by the rule of three — prompt-only skills act only where the model can already sometimes succeed. (iii) In matched-control arms the ordering is **generic filler > real document > inverted document** in every row, `real − inverted` is 0–4 pp with every interval spanning zero, and the single nominally significant contrast is an *inverted* document that helped — consistent with length and register mattering while content does not, though the arms are underpowered to establish it.

The per-task per-document contrasts are **strongly negatively correlated** (`subtract` × `tester` $r=-0.86$, seed-bootstrap $p=0.006$, surviving Bonferroni), and that cancellation makes the pooled estimate more precise than independence would predict (SD ratio 0.78) — a task-level phenomenon with no mean-level interaction.

Finally we report **three serving failure modes** (MoE quantisation incompatibility, a vLLM engine deadlock, KV exhaustion at long context) and **four protocol failure modes** (truncated thinking with no action, a turn-1 submit on an untouched workspace, signature rewriting that breaks test collection, two writers on one run directory) that would silently corrupt measurements of this kind on commodity hardware.

---

## 1. Introduction

Agent "skills" are plain markdown files injected into an agent's context. Practitioners stack them freely. A method literature now optimises *which* skills to retrieve and *how* to order them — dependency-graph retrieval (GraSP, Graph-of-Skills, HiSkill), per-task-type compilation (SkillRSI), progressive disclosure over large libraries.

Two findings make the composition question urgent rather than cosmetic:
- the same skills **help some model–harness configurations and hurt others on 36.78 % of tasks** (arXiv:2610.08875);
- **length-matched placebos reproduce much of the measured skill gain** (reported in arXiv:2612.07398).

If the second holds generally, then a large part of "skill engineering" is token-count engineering. This paper asks the narrowest question that can be answered cleanly on a small budget:

> Under a frozen harness, does **injecting** one of four real pstack skill documents change task success relative to injecting nothing — and is the answer big enough to matter?

Contributions (each stated at the strength the evidence supports, to be finalised from RESULTS.md):
1. A **pre-registered** factorial test of skill injection on a locally served 14B model, with the estimator, margin and analysis fixed before any test-split outcome was read (freeze commit `c5580eb`).
2. An **instrument report**: three distinct serving failure modes and four protocol failure modes, each diagnosed, that would silently corrupt any measurement of this kind on commodity hardware (`FAILURES.md`). This is the part of the work most likely to save another group weeks.
3. A **power analysis for the actual estimator**: the factorial contrast has Σa²=1/16, so a 25-task study resolves ≈2–4 pp, not the ≈12 pp a single-cell design would give at the same cost. This changes what is feasible for anyone studying skill composition on a small budget.
4. A **scope statement** derived from the design rather than from the outcome: what a significant main effect does and does not license.

## 2. Related work

`PENDING DATA` in final form, but the content is fixed and lives in `LITERATURE.md`: the three anchor papers, the retrieval/orchestration family, instruction-hierarchy work, context-length effects, and pass^k reliability. The positioning claim to defend: none of the anchor papers decomposes a **forced-injection** success function over skill *subsets*, and none separates content from length with matched controls and an inverted-wording arm.

## 3. Harness and instrument

**Harness.** System prompt = fixed preamble + injected skill block (byte-identical when the block is empty). The preamble states *grading facts only* — files on disk are graded; `<action>submit</action>` ends the episode and grades immediately; code in the message is never executed; the stub cannot pass; the function names and signatures must be kept. It deliberately contains **no strategy advice**, because strategy is the treatment; a regression test asserts the preamble contains no strategy phrase. The user message gives the statement, the workspace listing and the test command. One `<action>` bash block per turn; a one-shot guard rejects a submit on an unchanged workspace and feeds the rejection back once.

**Outcome.** Binary: the task's own test suite passes on the files on disk, with the pristine test file restored first so editing tests cannot help.

**Model.** Qwen3-14B-AWQ, vLLM 0.10.1, 24 576 context, prefix caching, thinking disabled. Sampler fully explicit (T=0.7, top_p=0.8, top_k=20, min_p=0) with a per-cell derived request seed, so a resume reproduces the sampler state.

**Instrument validity.** Before any skill condition ran, an instrument gate required a baseline success rate in [3, 21] of 24 dev rollouts and an infrastructure-error rate ≤20 %. Two gate runs are reported, including the one that sat at the lower bound: 3/24 at a 10-turn cap, then 7/23 at a 16-turn cap after the cap was shown to be binding (deviation D3).

**Tasks.** 33 valid polyglot Python exercises after a verifier self-check that rejects any task whose reference solution fails or whose stub passes. 8 dev / 25 test, split so that every pilot-touched task is in dev; the test list is frozen by hash.

## 4. Design and estimand

A 2⁴ full factorial over four pstack skills — `prove` (`principle-prove-it-works`), `root` (`principle-fix-root-causes`), `subtract` (`principle-subtract-before-you-add`), `tester` (`principle-test-behavior-not-implementing`)* — with every task as a complete block and 3 seeds per cell: 25 × 16 × 3 = 1200 rollouts.

*Name to be checked against the corpus id at submission time.

**Estimand.** With effects-style weights $a_c=(k_c-2)/16$ over the sixteen cells ($k_c$ = number of skills loaded),
$$\bar\Delta=\sum_c a_c \bar y_c,$$
which equals the mean over the four skills of that skill's marginal effect, averaged uniformly over the other three skills' configurations. The contrast is computed **per task** and then averaged, with a $t_{24}$ interval; task difficulty and any replica offset cancel inside the contrast. $\sum_c a_c^2=1/16$.

**Why four factors and not three.** The weights $(k_c-2)/2^k$ form a proper contrast only at $k=4$; at $k=3$ they sum to −0.5 and the estimator would silently absorb half the baseline. Running four factors keeps the arithmetic as pre-registered.

**Equivalence.** A TOST at a 5 pp margin is pre-registered alongside the superiority test, so "the average effect is smaller than 5 pp" is expressible.

**What is not claimed.** Interactions, per-skill effects, the placebo contrast and the inverted-wording contrast are exploratory: at 25 tasks the pair-level intervals are ≈±12 pp, so a confirmatory composition or additivity claim is not available. The placebo/inverted arms also cover only three of the four skills.

## 5. Results

Grid: 1,200 of 1,200 rollouts, 25 tasks, 16 cells, 3 seeds, **0 missing and 0 duplicate keys**, 1 infrastructure error (0.08 %). Generated by `python -m skcompose.analysis.report`; every number is quoted from that output.

**Primary.** +1.17 pp (se 0.72; 90 % CI [−0.07, +2.40]; 95 % CI [−0.32, +2.66]; $t_{24}$), not different from zero (p = 0.12), **equivalent to zero at the pre-registered ±5 pp margin** (TOST p < 0.001). MDE at 80 % power ≈2.1 pp. The additive four-document bundle is +4.68 pp (90 % CI [−0.25, +9.61]) and is **not** excluded.

**Floor effect.** 13 of 25 tasks produced no success under any condition; 0 were ceiling. Because a 0/48 task contributes a contrast of exactly 0, the pooled estimate is diluted by 12/25 — verified numerically (D6/pooled = 2.08 = 25/12). The pre-specified D6 secondary on the 12 responsive tasks is +2.43 pp (90 % CI [−0.17, +5.03]) and **fails** equivalence at ±5 pp (p_upper = 0.052), which is its only substantive content.

**Per-document (exploratory).** `root` +5.67 pp (95 % CI [+1.13, +10.21], p = 0.017, Holm p = 0.066), `subtract` −2.67 (p = 0.14), `tester` +1.33, `prove` +0.33. **No per-document effect survives multiplicity correction.** A **selection-free** Hotelling $T^2$ test of equality across the four gives $F(3,22)=2.19$, $p=0.12$: **no evidence that the documents differ.** The per-task per-skill contrasts are strongly negatively correlated (`subtract`/`tester` −0.86, `prove`/`tester` −0.48, `root`/`subtract` −0.40), so document effects partly cancel inside a task — a concrete reason a pooled main effect can be near zero.

**Robustness.** Recomputing the contrast separately inside each concurrency regime, using only tasks whose cells all lie in one regime: pre-change +2.08 pp (11 tasks, 90 % CI [−0.08, +4.24]) vs post-change +0.48 pp (13 tasks, [−1.21, +2.17]). The 1.6 pp difference is smaller than either standard error and only 2 of 25 tasks straddle the change, so concurrency is not confounded with condition.

**Exploratory content-vs-length arm.** Real document minus its length-matched generic twin, within task over 25 tasks: `prove` −6.67 pp (se 5.77), `root` −1.33 (6.23), `subtract` −2.67 (2.67) — **all negative**. Generic twin minus the empty cell: +5.33 (5.99), +4.00 (6.48), −2.67 (5.06). Raw rates: empty 12.0 %, generic-prove 17.3 %, generic-root 16.0 %, generic-subtract 9.3 %. Every interval includes zero (single-cell standard errors are 5–6.5 pp, ≈8× the factorial contrast's 0.72 pp — which is why the factorial and not this design was confirmatory).

## 6. Limitations

1. **One model, one harness, one task family.** The skills are fixed effects; inference covers sampling of tasks, not of skills, and nothing here licenses "pstack helps".
2. **One confirmatory question.** Composition, ordering and adaptivity are outside the pre-registered claim.
3. **25 tasks.** A task at the floor (0/48 under every condition) contributes a contrast of exactly 0 — not bias, but dilution; if half the tasks are at the floor a per-responsive-task effect δ appears pooled as ≈δ/2. D6 reports the conditional estimate.
4. **The turn cap is part of the estimand.** A skill that causes more iterations can hit the cap; capping is a property of the deployment, not noise, and no post-treatment filtering is performed.
5. **Concurrency changed mid-run** (deviation D7): rollouts are not bitwise reproducible across the change. The change is common-mode across cells and cancels within task contrasts.
6. **Timing deviation D5**: the run started 11 minutes before the freeze commit; the designation (confirmatory-with-disclosure) was fixed before any outcome was read, and the checkable evidence is in the preregistration.
7. **Thinking mode disabled** (D2): results are scoped to non-thinking operation, and the direction of the bias cannot be signed in advance.

## 7. Reproducibility

`REPRODUCE.md` gives the exact commands, version pins and the six environment traps. Every run is resumable (append-only JSONL with fsync, one writer per run directory, per-cell derived seeds), and the analysis driver refuses an incomplete grid rather than estimating on it.
