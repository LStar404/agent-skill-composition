# Draft: Do prompt-only agent skills change task success? A pre-registered factorial test

**Status: SKELETON.** Sections that depend on data are marked `PENDING DATA` and must not be filled from memory or expectation. Everything below is either fixed by the design or measured and cited to the file that holds it.

Working title candidates:
1. *Do prompt-only skill documents change task success? A pre-registered factorial test on a locally served 14B agent.*
2. *The words and the tokens: separating skill content from prompt length with a pre-registered factorial.*
3. *What a 1200-rollout factorial can and cannot say about agent skills.*

---

## Abstract

`PENDING DATA`. The abstract must state, in this order: the question; the instrument and its limitations (Qwen3-14B-AWQ, thinking disabled, 25 frozen tasks); the design (2⁴ factorial, 1200 rollouts, pre-registered); the estimate with its CI and the TOST verdict; the single strongest claim the design supports; and the strongest claim it does **not** support. No sentence about "skills helping" may appear unless the primary contrast is significant, and no sentence about "content rather than length" may appear at all except as a limitation, because the placebo arm is exploratory.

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

`PENDING DATA`. The report is generated by `python -m skcompose.analysis.report`, pasted verbatim, and includes: grid validation, the primary contrast with 90 % and 95 % intervals, the TOST verdict, the D6 secondary contrast on non-degenerate tasks, floor/ceiling counts, the per-skill table, and the generated "what this supports / what it does not" paragraph. No number enters this section by hand.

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
