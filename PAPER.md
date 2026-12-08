# Draft: Do prompt-only agent skills change task success? A pre-registered factorial test

**Status: SKELETON.** Sections that depend on data are marked `PENDING DATA` and must not be filled from memory or expectation. Everything below is either fixed by the design or measured and cited to the file that holds it.

Working title candidates:
1. *Do prompt-only skill documents change task success? A pre-registered factorial test on a locally served 14B agent.*
2. *The words and the tokens: separating skill content from prompt length with a pre-registered factorial.*
3. *What a 1200-rollout factorial can and cannot say about agent skills.*

---

## Abstract

We report a **pre-registered 2⁴ factorial experiment** (Qwen3-14B-AWQ, fixed 16-turn / 200k-token harness, 25 frozen tasks × 16 skill subsets × 3 seeds = 1,200 rollouts) on whether the *wording* of prompt-only "skill" documents changes an agent's success on coding tasks. The answer is a bound, and the paper's more useful contribution is what we learned about measuring it.

**The pre-registered result.** The average effect of adding one of four `pstack` skill documents on task success was **+1.2 pp** (90 % CI −0.1 to +2.4; 95 % CI −0.3 to +2.7, $t_{24}$). Read as an upper bound this is the paper's strongest statement: **average per-document gains larger than 2.4 pp are excluded at one-sided α = 0.05**, and the design's minimum detectable effect at 80 % power was ≈2.1 pp. Under the pre-registered TOST it is equivalent to zero within ±5 pp. **Its scope is the task population as sampled**, and that population is half inert: **13 of 25 tasks were never solved under any of the 16 conditions (0 successes in 624 rollouts)**. On the remaining 12 tasks the estimate is +2.4 pp (90 % CI −0.2 to +5.0, post hoc), which is **inconclusive rather than null** — it does not establish equivalence at ±5 pp and it does not rule out a practically meaningful gain.

**One cell was driving everything, and a replication killed it.** An apparent all-four-versus-none difference of **+8.0 pp (p = 0.031)** was the most quotable number in the study. Under a pre-registered one-sided test with fresh seeds it returned **−5.33 pp**, and on independent data only it is **+1.33 pp (task-clustered sign-flip p = 0.81)**. The cause is a design property that we quantified both in our data and by simulation. In a $2^4$ factorial a single displaced corner cell shifts every effect by $\delta(-1)^{|S|}/8$ — main effects up, two-way interactions down, three-way up — and our no-document cell drew the lowest of five independent measurements of that condition (4.05 %, 5.33 %, 6.67 %, 8.72 %, 13.33 %). **In 20,000 simulated true-null replications, a corner drawn from our actual 3/74 produced a nominally significant bundle contrast 21.3 % of the time and one of at least +8 pp 24.2 % of the time, against 7.3 % and 6.4 % when the corner was estimated from the pooled 13/149.** A corner that lands low manufactures positive main effects, negative two-way interactions, a *saturating* dose curve and a positive departure from additivity — a coherent narrative with nothing behind it. Two cheap remedies: measure the all-off cell on a larger sample than the rest of the grid, or fit the factorial excluding it. Setting the corner to each measurement moves the headline from +1.17 pp to **0.00 pp**; a **corner-free estimate** that never uses that cell (main effects plus all two-way terms on the 15 other cells) gives **+0.32 pp**. The saturating dose curve, the negative quadratic term and the "departure from additivity" are the same artefact. **We then applied the remedy those analyses recommend** — measuring both heaviest-weight cells on 12 seed indices each (299 rollouts apiece, rule committed before the runs finished) — and the all-off rate is **9.70 %**, not 4.05 %, while the all-on rate is **8.03 %**, not 12.00 %. Re-evaluating the pre-registered estimator with those cells gives **+0.45 pp** (corner pinned) and **−0.04 pp** (both cells), agreeing with the corner-free **+0.32 pp**, and the bundle contrast falls from +8.00 pp to **−1.67 pp**. Two of the four documents are individually equivalent to zero within ±5 pp; the other two are not, and their estimates nearly cancel.

**What the measurement was actually measuring.** Success is gated on submission: only 19.1 % of rollouts submitted, and they succeeded **52.4 %** of the time against **1.2 %** for the 80.8 % that exhausted the turn budget (90.9 % of all successes came through a submission). The documents do **not** move that gate (−0.3 pp, 90 % CI −2.0 to +1.4). Raising the budget to 48 turns on the two extreme cells doubled submission (19.5 % → 51.4 %) but moved success by only ≈1.4 pp (8.05 % → 9.46 %) and shifted the binding constraint to the 200k-token cap. **Additional turns convert into failed submissions, not successes.** The dominant limitation on sensitivity, however, is not the gate but the floor: 84 % of our 91-task pool could not respond, and the same dilution applies to the pool we would have used next.

**A generalisable methodological result.** We simulated the mechanism (20,000 replications of a task-blocked $2^4$ with 25 tasks and 3 seeds per cell, all true effects zero). The estimator is well calibrated (90 % coverage 0.899–0.902; false-positive rate 0.047–0.053 at the 95 % level), but the all-off cell's error propagates into every contrast at exactly the predicted slope (simulated −0.1239 against a theory value of $-1/8$ for the pooled main effect, −0.9943 against $-1$ for all-on-versus-none). A corner that lands low makes the design report **positive main effects, negative two-way interactions, a negative quadratic term (a saturating dose curve) and a positive departure from additivity — a coherent narrative with nothing behind it.** Quantitatively: with the corner drawn from our actual 3/74, a true null yields a nominally significant bundle contrast **21.3 %** of the time and one of at least +8 pp **24.2 %** of the time, against **7.3 %** and **6.4 %** when the corner is estimated from the pooled 13/149. Our p = 0.031 was close to this design's expected behaviour given how badly that cell was measured. **Two cheap remedies: measure the all-off cell on a larger sample than the rest of the grid, or fit the factorial excluding it.**

**Instrument and protocol findings**, which generalise beyond this library: three serving failure modes; **five protocol failure modes** that would silently corrupt this kind of measurement, including a Rust verifier that reports exit 0 while skipping 11 of 12 tests and two Go exercises whose shipped stubs already pass their own tests; a task-verification gate (gold must pass three times with identical counts, stub must fail) that rejected 11 of 114 exercises; and a screening result in which only **15 of 91** verified tasks were responsive. We also report that reusing a seed index replays 92.6 % of the same outcomes, so a re-measurement with the same indices is not a replication — a check that caught our own headline.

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

Grid: 1,200 of 1,200 rollouts, 25 tasks, 16 cells, 3 seeds, **0 missing and 0 duplicate keys**, 1 infrastructure error (0.08 %). Every number is generated by `python -m skcompose.analysis.report` from the archived raw logs and reproduces exactly on a machine that did not produce the data.

**Primary.** +1.17 pp (se 0.72; 90 % CI [−0.07, +2.40]; 95 % CI [−0.32, +2.66]; $t_{24}$), not different from zero (p = 0.12), **equivalent to zero at the pre-registered ±5 pp margin** (TOST p < 0.001); MDE at 80 % power ≈2.1 pp. Because 13 of 25 tasks contribute a contrast of exactly 0, that margin corresponds to ≈±10.4 pp on the tasks that could move, and the zeros inflate $df$ from 11 to 24; the point estimate leans positive (one-sided p ≈ 0.06). The result is stated as a **bounded per-document effect**, not a null.

**Bundle.** The additive all-four estimate is +4.68 pp (90 % CI [−0.25, +9.61]) and is **not excluded**. The dose–response underlying it is **not linear**: mean success by number of documents loaded is 4.0 %, 10.3 %, 12.4 %, 11.0 %, 12.0 % for k = 0…4, so almost the whole gain is the first document. Quadratic-in-$k$ contrast −1.11 pp (se 0.71, p = 0.13); observed all-on-minus-none +8.00 pp (90 % CI [+2.04, +13.96]) against an additive prediction of +4.67 pp. Since pair terms cancel out of that departure by construction, the +3.33 pp difference measures three-way-and-higher structure only, and at $n=25$ it is not resolvable (p = 0.22).

**Floor.** 13 of 25 tasks produced no success under any of the 16 conditions: **0 successes in 624 rollouts**. By the rule of three, the 95 % upper bound on those tasks' success probability under *any* condition is ≈0.5 %. No document, in any combination, lifted one of them off the floor.

**Per-document (exploratory).** `root` +5.67 pp (95 % CI [+1.13, +10.21], p = 0.017, Holm p = 0.066), `subtract` −2.67 (p = 0.14), `tester` +1.33, `prove` +0.33. Nothing survives multiplicity correction, and a **selection-free** Hotelling $T^2$ finds no evidence the documents differ ($F(3,22)=2.19$, $p=0.12$).

**Cancellation (exploratory but structured).** The per-task per-document contrasts are strongly negatively correlated; `subtract` × `tester` gives $r=-0.86$ against a seed-bootstrap null (95 % range [−0.66, +0.64], $p=0.006$, surviving Bonferroni over six pairs). The consequence is measurable: the across-task SD of $ar\Delta_t$ is 3.61 pp against 4.62 pp if the four contrasts were independent (ratio 0.78), so part of the primary estimate's precision comes from the documents cancelling inside a task. It is **not** a mean-level interaction (anchored −5.33 pp, se 3.15; averaged −1.33 pp, p = 0.75).

**Matched-control arms (exploratory).** Raw success over 25 tasks and 75 rollouts per cell: empty 12.0 %; `prove` inverted 6.7 % / real 10.7 % / generic **17.3 %**; `root` 13.5 / 14.7 / **16.0**; `subtract` 5.3 / 6.7 / **9.3**. Generic filler is the best document in every row. `real − inverted` is 0.0–4.0 pp with every interval containing zero, and the only nominally significant contrast is the *inverted* `root` document helping (+5.3 pp, 90 % CI [+1.07, +9.60]). The `subtract` real−generic estimate (−2.67 pp, se exactly 2.67) is one task differing by two of three seeds and its interval is meaningless.

## 5b. Discussion

**What this study establishes.** For four real prompt-only skill documents and a 14B model working on short verifiable coding tasks, the average marginal effect of adding one document is bounded well below the 5 pp that the skill literature's claims would lead one to expect, with a tight CI and a design capable of detecting 2.1 pp. That is a usable, pre-registered, negative answer to a question practitioners ask every day ("should I stack these on my agent?").

**What it deliberately does not establish, and why the distinction is not pedantry.** The estimand is *per document*; the literature's 5–10 pp figures are usually *bundle* effects. Under additivity the bundle would be ≈4.7 pp, and the observed all-four-versus-none difference is **+8.0 pp (p = 0.03)** — significant, and larger than the additive prediction. So the honest summary of this experiment is not "skills do nothing": it is that **the first document, and the bundle as a whole, do something, while each additional specific document adds little on average.** The saturating dose–response (4.0 → 10.3 → 12.4 → 11.0 → 12.0 %) is the clearest evidence for that reading.

**A fourth finding, which is about mechanism rather than measurement.** The behavioural probes show the documents are *followed*: the diagnosis-prescribing document increases diagnosis-before-patching by +0.267 reads (90 % CI [+0.064, +0.470]), and the test-style document does not. But the two behaviours that could plausibly raise a pass rate are unavailable — test-running is at 95.4 % and planning never occurs in non-thinking mode — and the behaviour that does move does not help, because reading the code more carefully does not make a 14B model solve `poker`. This turns the null into a mechanism: **prompt-only skills act on method, and method is not the binding constraint for a model at this capability level on these tasks.** The corollary for practice is concrete: before investing in skill engineering for a small local model, check whether the prescribed behaviour is already saturated or structurally unavailable, and whether the remaining failures are method failures or capability failures.

**Three findings about measurement that generalise beyond this library.**

1. **A skill can only act where the agent has headroom.** 13 of 25 tasks were unsolved under every one of the 16 conditions — 0 successes in 624 rollouts, a 95 % upper bound of ≈0.5 %. Task suites for this kind of study must be screened for responsiveness *before* the design is frozen, or more than half the budget buys nothing. In our data the dilution was exact: the pooled estimate is exactly 12/25 of the estimate on responsive tasks.
2. **Margins must be stated in the units of the tasks that can move.** A ±5 pp pooled margin is ≈±10 pp on responsive tasks, and the 13 zero-contrast tasks inflate the degrees of freedom from 11 to 24. Both effects make a pooled test look better than it is.
3. **The per-document contrasts are not independent, and that changes the variance.** `subtract` × `tester` correlate at −0.86 across tasks (seed-bootstrap p = 0.006, surviving Bonferroni), and the cancellation makes the pooled estimate *more* precise than independence predicts (SD ratio 0.78). Any power calculation for this kind of study that assumes independent document contrasts will be wrong.

**Why the design had to be a factorial.** The matched-control arms answer the same question as the factorial in principle and failed in practice: run as separate runs, they inherit a 5–8 pp run-level baseline difference that is the same size as the effect under study, and the answer flips sign depending on the reference cell chosen. The factorial's contrasts are formed inside one run and carry a $1/16$ weight advantage. The methodological conclusion is blunt: **control conditions for prompt-level interventions must live in the same run, and preferably in the same grid.**

**Where the next experiment should go.** A 2⁵ design crossing four real documents with four length-matched placebos, on a responsiveness-screened task pool of ≥100 tasks, pre-registered with the placebo contrast as the primary estimand. Section [ROADMAP.md](ROADMAP.md) sets out why each of those three changes is necessary rather than optional.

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
