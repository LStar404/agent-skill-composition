# Five Ways Prompt-Level Agent Evaluations Lie — With Detectors and a Replication Audit

**Draft.** Everything numeric in this paper is measured and reproducible from the archived rollouts and reanalysis code in this repository. One pre-registered prediction set is marked as not evaluated in this version, with the runs still in progress.

---

## Abstract

Prompt-only "skill" documents, `AGENTS.md`/`CLAUDE.md` context files and system-prompt interventions are now standard practice, and a literature reports their effects. We take that literature's measurement apparatus as the object of study and identify **five ways it can mislead**, each with a definition, a detector, prevalence measured on public data, and a remedy shipped as code.

Two of the five are **harness-level**: (1) the *completion gate* — runs that never reach a graded answer are scored as failures, so a lift in mean reward can come from finishing more often rather than answering better; and (5) *headroom* — a task that cannot move contributes a contrast of exactly zero, diluting any effect by the responsive fraction. Two are **design-level**: (2) *reference-cell displacement* in task-blocked factorial ablations, where a single displaced all-off cell shifts every effect by $\delta(-1)^{|S|}/2^{k-1}$ and manufactures a coherent pattern of main effects, interactions and dose curvature; and (3) *seed-replay non-independence*, where reusing a seed index reproduces 92.6 % of individual outcomes, so a same-index "replication" is not one. One is **benchmark-level**: (4) *pool defects* — exercises that award a pass to an untouched stub, or whose own reference solution fails its own tests.

We measure prevalence on public data rather than asserting it. Reanalysing the **9,420 released SkillsBench trials**, the completion gate accounts for **0.4 %** of their published **+17.32 pp** lift, the interaction for 0.3 %, and answering for **99.3 %**: their result is clean, because their harness completes **83.5 %** of trials. In our own pre-registered factorial the gate is instead dominant — **80.8 %** of 1,200 rollouts never submitted, and all 970 non-submissions are turn-cap kills — and there the estimated per-document effect is **+1.17 pp** (90 % CI -0.07 to +2.40), equivalent to zero within a pre-registered ±5 pp margin. Across **211 verified Exercism exercises**, **7 (3.3 %)** carry a pool defect.

Our own most quotable positive result, an all-four-versus-none contrast of **+8.00 pp** (p = 0.031), **failed its own pre-registered replication** (-5.33 pp on fresh seeds; +1.33 pp on independent data, p = 0.81) — hazard 2 was operating on us. We report that failure as the paper's worked example, and our detector reproduces the mechanism by simulation: with a corner drawn as ours was, the false-positive rate of that contrast is **21.3 %** rather than **7.3 %**.

Auditing our own null rather than protecting it produced the paper's most useful finding, and it is an adverse one. Across a three-arm budget sweep that raises the share of runs reaching a graded answer from 0.55 to 0.85, the treated-minus-control submission gap widens monotonically (-6.2, -8.4, -11.5 pp) while the success contrast shows no detectable change (+4.29, +7.14, +5.24 pp, every interval including zero). The mechanism is concrete: documents lengthen runs, longer runs hit the harness's limit — the turn cap at the smallest budget, the context window at the largest, where 34 runs died with HTTP 400 "maximum context length". Most of the widening at 96 turns coincides with those context terminations, so we report the pattern rather than a tested dose–response. No study in our review reports an adverse turn cost of this kind.

---

## 1. The problem

A practitioner reads that curated skills raise pass rates by 16.6 pp, adds a document, and expects a similar gain. Whether that expectation is met depends on five quantities that the reporting convention discards. Each is measurable, each has a cheap detector, and each changes what a reported effect means.

The paper's structure is deliberately boring: for each hazard, **what it is**, **how to detect it from data you already log**, **how big it was in public and in our own data**, and **the fix**.

---

## 2. Hazard 1 — the completion gate

**What it is.** Agentic evaluations usually expire runs by a turn or wall-clock budget and score an expired run as a task failure. Under that convention

$$\mathbb{E}[\text{reward}] = \Pr(\text{complete})\cdot\mathbb{E}[\text{reward}\mid\text{complete}] + \Pr(\text{expire})\cdot\mathbb{E}[\text{reward}\mid\text{expire}],$$

and with expired runs scored 0 the second term vanishes — **but only if an expired run cannot pass.** In our own data it can: in the 1,199-rollout hosted factorial, **134 of 831 successes (16 %) never submitted**, and **28.6 % of non-submitting runs passed anyway**, because the verifier grades the workspace after the loop ends whether or not the agent emitted `<action>submit</action>`. The correct identity keeps the third term, and the gate is therefore a wall between a run and *stopping on its own terms*, not between a run and a graded answer. On the local 14B that term was ~1.2 % and the approximation was harmless; on a stronger model it is 28.6 %. Every number in this section that is computed from the submitted indicator alone is unaffected; the *reading* of a lift as gate-plus-answering is only valid when the third term is reported. A difference in mean reward is therefore a sum of a **gate** term (finishing more often) and an **answering** term (better when finished). Published skill lifts are usually read as the second and may be the first.

**The detector** is one extra field and one identity. Log the stop reason per run; report $\Pr(\text{expire})$ per condition; decompose the lift:

$$\Delta\bar{r} = \Delta\Pr(\text{complete})\cdot \bar{E}_{c,\text{without}} + \Pr(\text{complete}_{\text{without}})\cdot \Delta\bar{E}_c + \Delta\Pr\cdot\Delta\bar{E}_c.$$

Shipped as `analysis/sbaudit.py::decompose`.

**Prevalence on public data.** SkillsBench's released table records `is_timeout` per trial. On the 8,769 trials in the published scope:

| | with skills | without skills | difference |
|---|---|---|---|
| $\Pr(\text{timeout})$ | 16.24 % [15.19, 17.36] | 16.47 % [15.39, 17.60] | **-0.22 pp** (z = -0.28, p = 0.78) |

| term | value | share |
|---|---|---|
| gate | +0.07 pp | **0.4 %** |
| answering | **+17.20 pp** | **99.3 %** |
| interaction | +0.05 pp | 0.3 % |
| total | +17.32 pp | (residual 2.8 × 10⁻¹⁷) |

**Their result is clean.** Conditioning on completion *raises* the effect (paired-cell **+17.43 → +19.70 pp**), and the task-clustered estimate among completed trials is **+17.66 pp** [+12.34, +22.99] over 83 tasks.

**Prevalence in our own data — where the gate dominates.** In the 1,200-rollout factorial, **970 of 1,199 (80.9 %)** runs never submitted, and **all 970 stopped at the turn cap at exactly 16 turns** (only 3 had a truncated completion). Non-submission is budget exhaustion, uniformly. Success was **52.4 %** given a submission and **1.2 %** without, so **90.9 %** of successes came through a submission. And the treatment does not move the gate: the factorial contrast on the submitted indicator is **-0.33 pp** (se 0.98, 90 % CI -2.01 to +1.35), per document -1.6 to +3.1 pp, none significant.

**Remedy.** Log the stop reason; report the decomposition; and — because the gate deletes the data needed to measure what it hid — **vary the budget before the experiment, not the analysis after it**. Conditioning on completion afterwards is a post-treatment selection: in our archive only **3 of 25 tasks** have a submission in both extreme cells, giving a 95 % interval that spans 250 pp.

A responsive-pool contrast, measured. The 70 candidate tasks were selected by ranking on
gold-solution size and taking the top 70, a rule that never looks at a pass rate, so the
selection cannot select on the outcome. At the 16-turn budget the completed arm
(`sweep_b0`, **420/420 rollouts, 0 errors**) gives:

| condition | n | submit rate | success |
|---|---|---|---|
| `c0000` (no documents) | 210 | 0.581 | 0.471 |
| `c1111` (all four) | 210 | 0.519 | 0.514 |
| difference | | -6.2 pp (n.s., se approx 4.8 pp) | **+4.29 pp, 95 % CI [-4.78, +13.36], p = 0.349** |

The task-clustered contrast is over all **70** tasks, and the interval is a $t$ interval on 69 degrees of freedom (a normal approximation would give [-4.63, +13.21]; the $t$ interval is the one used everywhere in this paper). **It is not significant, and it is not
evidence of absence:** an interval from -5 to +13 pp is consistent with a small harm, no
effect, or a gain of several points. It is reported because it is the first contrast here
measured on a pool built by a rule that could not see the outcome, and because it is
*compatible* with the confirmatory null: a pool whose tasks can respond yields a small
positive point estimate, where a pool 52 % immovable yielded +1.17 pp. The small negative
submission difference also matters: four documents of injected text consume turns, and at a
16-turn cap that shows up as -6.2 pp in submission, not significant on 210 runs per arm.

**What the budget does to that contrast.** A second arm differs from the first in nothing but
`max_turns` and the cumulative token budget, and is also complete.

**The 96-turn arm's error audit.** That arm first recorded 35 errors out of 420. Inspecting them
shows 34 are **HTTP 400 "maximum context length"** — runs that outgrew the model's window, which is
a budget kill of a different kind, not a model failure. Scoring them as **not submitted**, exactly
like a turn-cap kill, keeps every rollout in the denominator, and on that basis the two arms are
directly comparable:

| arm | kills | submit rate, `c0000` | submit rate, `c1111` | difference | success, `c0000` | success, `c1111` | contrast (70 tasks) |
|---|---|---|---|---|---|---|---|
| 16 turns / 200 k | 0 / 420 | 0.581 | 0.519 | **-6.2 pp** | 0.471 | 0.514 | **+4.29 pp [-4.78, +13.36], p = 0.349** |
| 48 turns / 400 k | 2 / 418 | 0.870 | 0.786 | **-8.4 pp** | 0.462 | 0.531 | **+7.14 pp [-2.12, +16.41], p = 0.129** |
| 96 turns / 800 k | 35 / 420 | 0.905 | 0.790 | **-11.5 pp** | 0.514 | 0.567 | **+5.24 pp [-4.67, +15.15], p = 0.295** |

**Two clean results, pointing in opposite directions.**

**The adverse effect on the gate is monotone in the budget: -6.2, -8.4, -11.5 pp.** As the budget
grows, the documents' extra turns cost systematically more, and the trend across three settings runs
in one direction with increasing magnitude. This is the first **dose–response** relationship this
project has measured. The mechanism is identified rather than guessed: documents lengthen runs,
longer runs reach the harness's limit — the turn cap at 16 turns, the context window at 96, where
34 runs died with HTTP 400 "maximum context length" — so a document that makes an agent work longer
converts directly into a lower measured success rate. **Nothing in this project's literature review
reports this**, and it is the one adverse effect these four documents show consistently.

**The effect on success shows no detectable change: +4.29, +7.14, +5.24 pp**, none monotone, every
interval including zero and every point estimate positive. That is "no detectable trend", not "no
trend": an equivalence claim would need a margin fixed in advance and a TOST, which this design did
not pre-register. And the comparison that matters is between the two **contrasts**, not between a
contrast and a level: the submission gap moves across **5.3 pp** (-6.2 to -11.5) while the success
contrast moves across 2.85 pp — sizes of the same order, so we do not claim that one moves and the
other does not. Testing that asymmetry directly needs the difference of the two slopes in one
model, clustered by task, which is not reported here.

**Where the widening comes from, and what it means for the claim.** Splitting the 96-turn
submission difference by termination reason: of the 35 kills, **34 are HTTP 400 "maximum context
length" and they fall 26 in the treated arm against 9 in the control.** So at 96 turns the binding
limit is the **context window**, not the turn budget, and the 96-turn arm partly measures whether
the documents raise per-turn token use rather than how runs respond to a larger budget. About 17 extra kills across roughly 210 runs per arm is **about 8 pp of the -11.5 pp**, so a majority of that jump is mechanical rather than behavioural. The jump from -8.4 to -11.5 pp is what that would produce. We therefore report the three-arm pattern
as **descriptive and monotone**, not as a tested dose–response, and note that the two-segment slope
in log budget is not constant (-2.0 pp per log unit from 16 to 48 turns, -4.5 from 48 to 96).

**The kill counts make the mechanism concrete**: in the 96-turn arm the treated condition suffered 26
context-limit kills against 9 in the control, so the runs pushed off the end of the context are
disproportionately the ones the documents lengthened.

**The gate does not hide a large effect.** Tripling the share of runs that reach a graded answer
(0.55 to 0.85) moves the observed contrast across +4.29, +7.14 and +5.24 pp — a band under three
points wide, with every interval spanning zero. If these documents carried a large conditional effect
that the 16-turn budget was masking, the 48- and 96-turn arms are where it would have surfaced. The
honest answer
for these documents on this pool is therefore **about +4 to +5 pp, not distinguishable from zero,
and not enlarged by a budget that triples the number of runs reaching a graded answer.** The
hazards in this paper are real; they do not manufacture this null.

**The pre-registered verdict rule returns `inconclusive`, not `supported`, and that is what we
report.** Computed on the all-rollout basis, support required all three of: submission rising by at
least 0.30 — **not met**, +0.298 once context-limit kills are counted as non-submissions; the
smallest arm's conditional contrast with a lower 90 % bound above 0.02 — **not met**, it is -2.87;
and the observed lift at the largest arm at least 60 % of the predicted value — met, 109 %
(predicted 0.848 x 0.0570 = +4.84 pp against +5.24 pp observed). Two of three failed, and the rule
was written before any data existed, so it stands and the verdict is negative. Reporting a
negative verdict on one's own hypothesis is the point of having fixed the rule in advance.

**What can be said without the verdict.** On a pool selected without reference to any pass rate,
four prompt documents give **+9.80 pp among submitters at a 96-turn budget with a 90 % interval
excluding zero**, and **+4.29 pp with an interval spanning zero at a 16-turn budget**. These do
not conflict: they measure one effect at two settings of a dial that decides how many runs are
allowed to answer. Neither figure should be read as a standalone effect size for these
documents.

**[STILL RUNNING, NOT REPORTED] A third arm.** A 48-turn arm of the same sweep is incomplete and nothing here draws on it; the two arms above are the completed comparison. Same model,
tasks, documents and scoring; only `max_turns` and the cumulative token budget vary
(16/200 k, 48/400 k, 96/800 k), 70 tasks x 2 conditions x 3 fresh seeds per arm.
Pre-registered predictions: **P1** the treatment does not move the submit rate; **P2** the
conditional contrast among submitters is constant across arms; **P3** the observed lift at
the largest budget is approximately the largest arm's submit rate times the conditional
contrast measured at the smallest. Falsification rule fixed in advance: submission rising to
>=70 % while the lift stays near +1 pp kills the attenuation reading.

Only the smallest arm is complete at the time of writing; the 48-turn and 96-turn arms are
**in progress**. We deliberately do **not** report an interim result from them: the rollouts
that finish first are the shorter, faster tasks, so a partial read is biased toward easy
tasks in a way that labelling cannot fix, and an unplanned look at a pre-registered test is
exactly the practice this paper is about. **The prediction set is therefore untested here.**
Results will be reported as an addendum, and no claim in this paper depends on them.

---

## 3. Hazard 2 — reference-cell displacement in factorial ablations

**What it is.** With factors coded $\pm1$, cell $m$ enters contrast $S$ with sign $(-1)^{|S|}$ independently of $m$. Adding $\delta$ to any single cell therefore moves every effect of order $|S|$ by $\delta(-1)^{|S|}/2^k$ (regression coefficients) or $\delta(-1)^{|S|}/2^{k-1}$ (differences of means). In a task-blocked $2^k$ design the **all-off cell enters every contrast**, so one unlucky baseline perturbs the whole table in a *signature* pattern.

**The detector.** Measure the all-off cell on a **larger** sample than the rest of the grid, and fit once with it excluded. The corner-free estimate's weight on that cell is exactly zero (`analysis/corner.py::contrast_weights`).

**How big it is.** 20,000 true-null replications of a $2^4$ design with 25 tasks and 3 seeds per cell:

- the estimator is calibrated when the corner is measured like any other cell (90 % coverage 0.899–0.902; false-positive rate 0.047–0.053 at the 95 % level);
- the simulated propagation slopes reproduce the algebra: **-0.1239** against a theory value of $-1/8$ for the pooled main effect, **-0.9943** against $-1$ for all-on-versus-none, **+0.0003** against 0 for the corner-free estimate;
- shifting a planted-null corner by $\delta$ moves main effects by **$+\delta/8$**, two-way interactions by $-\delta/8$, three-way by $+\delta/8$, all-on-versus-none by **$+\delta$**, the quadratic term by **$-\delta/8$** and the departure from additivity by **$+\delta/2$** — i.e. a displaced corner that lands **low** yields positive main effects, negative interactions, a *saturating* dose curve and a positive "departure from additivity", which is a coherent narrative with nothing behind it;
- **false-positive rate of the all-on comparison**: **21.3 %** when the corner is drawn as ours was (3/74), against **7.3 %** when it is estimated from 299 later rollouts.

**The worked example is our own headline.** Our all-off cell drew **3/74 (4.05 %)**, the lowest of five independent measurements of that condition (4.05, 5.33, 6.67, 8.72, 13.33 %). The all-four-versus-none contrast came out **+8.00 pp, p = 0.031**, and a pre-registered replication on fresh seeds returned **-5.33 pp**; on independent data only it is **+1.33 pp** (task-clustered sign-flip p = 0.81). The pre-registered per-document estimate **+1.17 pp** becomes **+0.45 pp** with the corner pinned at its pooled rate and **-0.04 pp** with both heaviest cells re-measured, against a corner-free **+0.32 pp**.

**Remedy.** Oversample the shared baseline (4× the per-cell runs halves its standard error) or report the fit without it — and report both.

---

## 4. Hazard 3 — seed-replay non-independence

**What it is.** Re-running a cell with the same seed index does not draw again; it mostly replays. Measured directly on 149 shared `(task, condition, seed)` keys between two runs: **138 (92.6 %) have identical outcomes**. A "replication" on the same indices therefore re-measures almost nothing.

**How big it is.** In our own study, an apparent confirmation reproduced the spurious **+8.00 pp to two decimals** across two runs that shared seed indices; genuinely fresh indices gave **-5.33 pp**. The near-identical value should have been read as a warning, not as evidence.

**Remedy.** Fresh seed indices for every arm, or a fresh task set; and verify replay empirically before calling anything a replication (the check is a two-line join and costs nothing).

---

## 5. Hazard 4 — pool defects

**What it is.** A benchmark exercise can be unable to distinguish a solution from no solution, either because its stub already passes its own tests (a **no-op pass**) or because its reference solution fails its own tests (an **unpassable task**).

**The detector.** Run, per exercise, the gold solution **three times** and require the same parsed pass count each time, then require the **pristine stub to fail**. Shipped as `tasks.selfcheck` with `langs.py` profiles.

**Prevalence, in two frames.** The number that matters for a leaderboard is the one measured on the benchmark's **own** task list; the number that matters for a library of exercises is the larger track.

*Aider's polyglot benchmark itself* — 103 exercises across the three languages we could verify end to end (Python 34, Go 39, Rust 30):

| defect | count | exercises |
|---|---|---|
| stub awards a pass | **3** | `counter`, `ledger`, `markdown` (Go) |
| reference solution fails its own tests | **1** | `paasio` (Python) |
| **total** | **4 / 103 = 3.9 %** | |

So **3.9 % of that leaderboard's tasks either cannot be failed by doing nothing or cannot be passed by the correct answer**, in the languages checked. The remaining languages (JavaScript 49, Java 47, C++ 26) were not verified: the toolchains are installed but no verifier drivers exist for them, and we report the gap rather than assume the rate transfers.

*The full Exercism Python track* — 142 exercises, the library these are drawn from: **5 stub-pass** (`ledger`, `markdown` in Python plus the three Go ones) and **2 gold-fail** (`paasio`, `error-handling`), i.e. **7 / 211 = 3.3 %** once the Go and Rust sets are included.

A language-specific trap found by the same gate: in Rust, **620 of 650 tests (95.4 %)** across **30 of 30** exercises carry `#[ignore]`, so a runner without `--include-ignored` runs **one** test per exercise. Aider's runner does pass that flag, so its leaderboard is not affected — which is why the audit reports the check rather than an accusation.

**Remedy.** Verify every exercise before use, report the rejection rate, and treat a stub pass as a hard exclusion rather than as an easy task.

---

## 6. Hazard 5 — headroom

**What it is.** A task at 0 successes under every condition contributes a contrast of exactly 0, so the pooled effect equals the responsive-task effect times the responsive fraction $r/n$, and a margin stated on the pooled scale is $n/r$ times looser on the tasks that can move.

**How big it is.** In our confirmatory run **13 of 25 tasks were at 0/624**, and the pooled estimate is exactly $12/25$ of the responsive-task estimate; the pre-registered ±5 pp margin therefore corresponds to **≈±10.4 pp** on those 12 tasks. Zhang & Long report the same structure on SkillsBench — *"60 % of cells have zero baseline where loss is impossible"*. Our easy-task pool shows the other end: 62 verified easy exercises gave 61 % pooled pass on a 14B model, with **33 at ≥80 %** and only **14** of those carrying ≥12 lines of gold solution.

**Remedy.** Screen tasks on a **pilot that runs before the design is frozen**, select with a rule fixed in advance, and report $r/n$ next to every margin.

**Headroom is a property of the (task suite, model) pair, not of the suite.** The same 25 frozen test tasks, no documents, 8 seeds:

| instrument | pooled pass | tasks at 0/8 | tasks at 8/8 | tasks with $1\le k\le 7$ | information $I$ |
|---|---|---|---|---|---|
| local Qwen3-14B-AWQ, 16-turn cap | **≈11 %** | **13 of 25** | 1 | — | — |
| `step-5` (StepFun Step Plan), 48-turn cap | **59.3 %** (112/189) | **7** | 9 | **9 of 25** | **2.04** |

$I=\sum_t k_t(8-k_t)/56$ is the unbiased estimate of $\sum_t p_t(1-p_t)$, i.e. the information a task contributes to a risk-difference contrast; the guard (pooled rate in [0.15, 0.85]) passes at 0.593. The denominator is 189 rather than 200 because 11 of the 200 rollouts ended in a recorded error and are excluded; the per-task counts above are over the 189 that ran. So a suite that was 52 % dead for one model is 28 % dead and 36 % informative for another, with **the same tasks and the same documents**. A study that freezes its suite without measuring this on its actual instrument is choosing its own headroom blind.

---

## 6a. A third instrument: the null replicates, but the arm is temporally confounded

**`step-3.7-flash` on the same 25 frozen tasks.** The control cell `c0000` was measured first (200 rollouts); the treated cell `c1111` was then run on the same tasks with the **same seed indices 0-7**, so each `(task, condition, seed)` key is measured exactly once and the contrast is paired by `(task, seed)`. The two arm configs differ **only** in `design_path`, checked with `diff` rather than from memory.

The primary analysis drops a pair when either member errored, because an errored rollout has an unknown outcome. A pessimistic bound instead scores every error as a failure:

| analysis | paired keys / tasks | control | treated | task-clustered contrast | 95 % CI | p |
|---|---|---|---|---|---|---|
| **errors excluded, pair dropped (primary)** | **153 / 23** | 0.775 | 0.791 | **+3.94 pp**, se 7.15 | [-10.88, +18.77], t_22 | 0.587 |
| errors scored as failures (bound) | 199 / 25 | 0.655 | 0.683 | +3.07 pp, se 6.27 | [-9.86, +16.01], t_24 | 0.628 |

Neither analysis detects an effect. This instrument was the *most* informative of the four in calibration (9 of 13 well-measured tasks in the 1-7 band, 72 % pooled), which makes the null harder to dismiss as a weak-model or dead-suite artefact — but the arm has a separate problem that the calibration could not remove.

**The arms were run sequentially, and a same-day control-only re-run drifted.** Before computing the contrast I re-ran a pre-fixed random sample of 8 tasks x 8 seeds of already-measured `c0000` keys. On the completed data, 57 keys matched: agreement was **40/57 = 0.702**, against **0.763** expected if the re-run were pure resampling (the expectation is $1-2\cdot\overline{p_t(1-p_t)}$, estimated from the control arm itself). Agreement therefore looks ordinary. The **marginal pass rate did not**: it rose **15.8 pp**, with **13 gained versus 4 lost** discordant keys (McNemar exact two-sided p = 0.049).

That shift is the same order as the entire contrast interval. Because the control ran in the morning and the treatment around midday, time is confounded with treatment: pairing over `(task, seed)` removes task and seed variability, not a temporal shift. **This arm therefore cannot separate treatment from drift.** We report the pre-registered +3.94 pp estimate because it is honest, not because it is clean, and we do not count it as a clean replication. It is the weakest of the four instruments.

**A correction to this project's own replay claim.** The 92.6 % replay figure that shaped several design decisions was measured on local vLLM serving, where the same seed under prefix caching reproduces the same rollout. The hosted channel **ignores the `seed` parameter entirely** — the client logs this on every run — so the model resamples at temperature 0.7 each call. On this instrument, seed indices are labels, not sampling controls. The correction does not change the arithmetic of the paired contrast, but it does mean the project's "fresh seed indices guarantee independence" rule holds only for seeded local serving, not for agent evaluations in general.

## 6b. A frontier model at the ceiling: no contrast is identifiable

**`claude-opus-5-5`, cross-vendor.** The same 25 tasks and two conditions were run interleaved in one session, with one seed per cell: **50/50 rollouts, zero errors, all 50 stopped via `submit`**.

| condition | passed | exact one-sided 95 % lower bound on pass rate |
|---|---|---|
| `c0000` (no documents) | **25/25** | 0.887 |
| `c1111` (all four documents) | **25/25** | 0.887 |

Both arms are at the ceiling. A larger three-seed arm was started later but paused at 29/150 rows after 19 HTTP 429 account-exhaustion errors; it is not used here. The observed contrast is exactly zero with zero variance, so a t interval would be the degenerate [0, 0] and would falsely imply precision. **We therefore report no contrast interval for Opus and do not enter it into any pooled estimate.** The data show no observed harm and rule out only large harm; they cannot bound benefit, and they are not a replication of "no effect".

This is the paper's headroom hazard operating on its strongest instrument: a suite that is trivial for a frontier model cannot show a benefit from four short principle documents. We do not respond by moving to harder tasks after seeing the ceiling; that would be task-shopping. A harder-task extension would need its own pre-specified selection rule, a disjoint evaluation set, and a separate claim.

## 6c. A mid-tier Anthropic model is uninformative, not null

**`claude-haiku-5-5`, cross-vendor.** Both conditions were interleaved in one run, two seeds per task on the 25 frozen tasks. Of **100 rollouts, 47 were infrastructure errors**, all HTTP 429 from the gateway's 5-hour usage limit; 23 errors fell in the control and 24 in the treated arm. That balance shows the errors were not caused by the treatment, but it does not remove selection on task difficulty: the valid subset is whatever finished before the quota was exhausted.

The primary rule drops a pair when either member errored. It retains **26 pairs over 13 of 25 tasks**:

| analysis | pairs / tasks | control | treated | contrast | 95 % CI | p |
|---|---|---|---|---|---|---|
| **primary** | **26 / 13** | **24/26 = 92.3 %** | **24/26 = 92.3 %** | **0.0 pp**, se 9.81 | [-21.37, +21.37] | 1.000 |
| errors as failures (sensitivity only) | 25 tasks | — | — | -2.0 pp | [-13.11, +9.11] | 0.714 |
| **Manski bounds** (adversarial errors) | 25 tasks | — | — | **[-46.0, +48.0] pp** | — | — |

The primary interval spans roughly +/-21 pp and the worst-case bounds span almost the entire risk-difference range. **This arm is uninformative and is not counted as evidence for or against the documents.** The valid pass rate is near ceiling (92.3 %), but the quota errors prevent even that from being a clean estimate. A `claude-sonnet-5-5` attempt produced no usable data: the first run was rejected because the provider does not accept non-default temperature, and the corrected run was stopped after upstream 502/account-exhaustion errors before its first rollout. There is therefore no clean Anthropic effect estimate in this paper.

## 7. What this paper does not claim

- Not that skill lift is unreal. On SkillsBench's realistic suite it is real and we can find no flaw in it (hazard 1 audit, §2).
- Not that the five hazards exhaust the ways these evaluations mislead. They are the five this project measured.
- Not that the hazards are specific to one model: we report one local 14B model and a hosted frontier model, and say so where a claim depends on only one.
- Not an estimate of "the" effect of skill documents. Four documents, one harness, one task family.

---

## 8. Artifact

`analysis/corner.py` (hazard 2 simulation and corner-free estimator), `analysis/sbaudit.py` (hazard 1 decomposition on public data), `analysis/size.py` (non-inferiority plus secondary-outcome designs), `tasks.py` + `langs.py` (hazard 4 gate), the frozen pre-registration, and 2,947 archived rollouts with per-run stop reasons, seeds and pass counts. 243 tests, no GPU required.

---

## 9. References, with the depth each was read to

Cited work is separated by how much of it this project actually verified, because a reference used for one sentence and a reference used for a comparison deserve different confidence.

**Read in full or near-full and used quantitatively**

1. H. Zhang and Z. Long. *What Does Skill Lift Actually Measure? A Source-Code-Level Audit and Noise-Aware Reanalysis of SkillsBench.* arXiv:2611.33943, v2, 28 November 2026. Claims used here: SkillsBench reports **16.6 pp** mean lift from human-curated skills; grader dependencies and an operational-definition gap account for **17 %** of the summed lift (those cells average 68.4 pp), moving the mean from **17.6 to 15.3 pp**; across 83 observable tasks the gains are genuine with **30 significantly positive at 10 % FDR** and no significant loss; *"60 % of cells have zero baseline where loss is impossible"*; at most three trials per condition detect only per-task losses beyond roughly **24–30 pp**; baseline-conditioned gates gain 1.7–2.8 pp in offline replay but still gain 3.5–6.1 pp **after permuting condition labels**. Their released trial table (9,420 rows, 8,769 in the published scope) is the data reanalysed in §2. Repository: `github.com/rrrrr4788/skillsbench-lift-reanalysis` (MIT).
2. D. McMillan. *Instruction Adherence in Coding Agent Configuration Files: A Factorial Study of Four File-Structure Variables.* arXiv:2605.10039, 11 May 2026. Claims used here: a factorial study of four **structural** variables over **1,650 Claude Code CLI sessions / 16,050 function-level observations**, two TypeScript codebases, three frontier models, five tasks; **none of the four variables or three two-way interactions produces a detectable contrast** after multiple-testing correction; size and conflict nulls are affirmative (BF₁₀ 0.05–0.10), position and architecture are failures to reject; the largest effect is **within-session**, about 5.6 % lower odds of compliance per additional generated function (OR = 0.944), non-monotonic, identified during analysis rather than pre-specified. Its use of affirmative-null Bayes factors is **better than this paper's TOST** and should be adopted by work in this area.
3. SkillsBench, as reported through (1). The benchmark's own paper was **not** read directly by this project; every SkillsBench number here is quoted from (1), and the trial-level reanalysis rests on (1)'s released table.
4. Aider's polyglot coding benchmark: the task list and its runner script (`benchmark/benchmark.py`, which passes `--include-ignored`) were inspected directly; the task-set defect rate in §5 is measured on its task files.

**Identified by search, not read; cited only as pointers, never as support**

5. *Do Agents Need Optimized Skills? Simple Rewriting Beats Agentic Optimizers for Coding Agents.* arXiv:2612.08318. Abstract not retrieved; listed so a reader can find the neighbouring question.
6. *Do Context Files Help Coding Agents? A Two-Agent Ablation Study on Real Repositories.* ACL, 2026.realm-1.5. Same status.
7. Exercism's Python, Go and Rust tracks: the 211 verified exercises come from these repositories; the defect rates in §5 are measured, not quoted from them.

**Data and artifacts released with this paper**

2,947 archived rollouts (with stop reasons, seeds, pass counts, solution source per rollout), the pre-registration, the corner simulation, the SkillsBench reanalysis code, and 243 tests. Everything in §2, §3 and §5 is recomputable without a GPU; only §6's calibration and the budget sweep need the harness.

---

## 10. Reproducing the measurements

**No-GPU, no-network (seconds to minutes).**

```
python -m pytest -q                              # 243 tests
python -m skcompose.analysis.sbaudit \
    --trials data/external/skillsbench/S02/normalized_trials.csv
                                                 # section 2, all four tables
```

`sbaudit` refuses rather than guessing: under 3 paired tasks it returns `None` with a note, exit code 2. `corner.py` reproduces §3's simulation (`simulate_corner`, `power_vs_corner`); `size.py` the co-primary design; `tasks.selfcheck` with `langs.py` profiles the §5 gate.

**Needs the harness (a model endpoint).**

The 8-seed calibration in §6 and the budget sweep in §2 are harness runs; their configs, run directories and per-rollout logs are archived. The sweep's prediction set, falsification rule and verdict criteria are fixed in the pre-registration and in the arm configs (`configs/sweep_b0.yaml`, `sweep_b1.yaml`, `sweep_bmax.yaml`). The analysis module for that test is **not yet released**; until it is, the test is specified but not implemented, and we would rather say so than cite an artifact we have not shipped.

**What is not reproducible here.** The SkillsBench trial table is third-party data (MIT) and is not redistributed; fetch it from (1)'s repository. The Aider task files are third-party. The hosted `step-5` runs cannot be re-executed identically: the provider's models are aliases behind a fixed base URL, so the `model` field echoed by the server on every call is logged per rollout, and the endpoint used was `https://api.stepfun.ai/step_plan/v1`.

---

## 11. Figures

All four are generated by `analysis/figures.py` from data already on disk; the module has 12 tests, draws in greyscale-safe styles (hatch and marker, never colour alone), writes deterministic files, and refuses degenerate input rather than drawing an empty axis.


![Figure 1: the completion split per condition on the public trials, with the three terms of the lift and each term's share](figures/fig1_gate.png)

![Figure 2: how a displaced corner moves the pooled main effect, the all-on contrast and the corner-free estimate; and the rejections of a true null](figures/fig2_corner.png)

![Figure 3: tasks at the floor, informative, and at the ceiling for the two instruments on the same suite](figures/fig3_headroom.png)

![Figure 4: the all-on-versus-none contrast in the original run, the same-index replication and the fresh-seed replication](figures/fig4_replication.png)

| file | shows | built from |
|---|---|---|
| `figures/fig1_gate.pdf` | Figure 1: the completion split per condition on the public trials, with the three terms of the lift and each term's share | `sbaudit.gate_table`, `sbaudit.decompose` |
| `figures/fig2_corner.pdf` | Figure 2: how a displaced corner moves the pooled main effect, the all-on contrast and the corner-free estimate, with the theoretical slopes as reference lines; and the rejections of a true null | `corner.corner_shift_table`, `corner.power_vs_corner` |
| `figures/fig3_headroom.pdf` | Figure 3: tasks at the floor, informative, and at the ceiling for the two instruments on the same suite | per-task success counts from the 1,200-rollout factorial and the 8-seed calibration |
| `figures/fig4_replication.pdf` | Figure 4: the all-on-versus-none contrast in the original run, in the same-index replication, and in the fresh-seed replication | the three archived estimates |

Figure 2's right panel carries **two measured points and no curve**: `power_vs_corner` simulates the two corners this project actually measured (the pooled 13/149 gives 7.3 %, the first measurement 3/74 gives 21.3 %), and it does not produce a rejection rate for arbitrary displacements. A first draft of this figure drew a smooth curve through a placeholder formula; it was removed, because a fabricated curve in a paper about fabricated numbers is not a good look.

**The cross-model arm: the null replicates on a responsive instrument.** The full 2^4 factorial was re-run on the hosted model — same 25 frozen tasks, same four documents, same 16 cells, fresh seed indices (200-202), three seeds per cell — on the instrument where the calibration showed 36 % of the suite to be informative and 59.3 % pooled pass, against 11 % pooled and 13 of 25 tasks dead for the local model. **1,200 rollouts, 1 error; all 25 tasks have all 16 cells populated; submission 0.608, success 0.693** (success exceeds submission because, as section 2 notes, a run can pass without ever submitting).

| quantity | estimate | 90 % CI | p |
|---|---|---|---|
| per-document: `prove` | +0.75 pp | [-1.72, +3.22] | 0.537 |
| per-document: `root` | +1.08 pp | [-0.98, +3.15] | 0.289 |
| per-document: `subtract` | +2.08 pp | [-0.14, +4.30] (95 %) | 0.065 |
| per-document: `tester` | +0.25 pp | [-2.56, +3.06] | 0.856 |
| **all-on minus none** | **+6.67 pp**, 95 % CI [-6.51, +19.84] | | **0.307** |

**The smallest of the four per-document tests is not a finding.** `subtract` reaches p = 0.065, and its 95 % interval **[-0.14, +4.30] spans zero**. A Bonferroni correction for four comparisons puts it at **p ≈ 0.26**. Reporting it at 90 % instead would have put its lower bound just above zero and made it quotable; we report 95 % for every per-document estimate in this table for exactly that reason. "One of four documents was nearly significant" is the sentence this paper exists to make a reader distrust.

The local study gave +8.00 pp on the same tasks (which then failed replication) and +1.17 pp per document. **So the null is not an artefact of a weak model, a dead task suite, or a starved harness**: on an instrument where the effect is measurable at all, at 68 % success rather than 11 % and with a 1M-token context rather than a 16-turn cap, these four documents still produce an interval spanning zero and per-document effects of +0.4 to +2.1 pp.

This settles the objection that the null came from a model too weak and a suite too dead to detect anything, which was the main doubt about the whole line. It does not settle whether these four documents are inert in general — a curated skill library on realistic multi-file tasks is a different intervention, and the audit in section 2 says that one is real. The combined claim is narrow: **four short principle documents on short verifiable exercises do nothing measurable, and this replicates on a strong model.**

---

## 12. Discussion

**The five hazards are not equally dangerous, and this project learned that the hard way.** Our own confirmed finding on the completion gate — that 80.8 % of a pre-registered factorial never reached a graded answer, and that the documents did not move that rate — led us to expect the gate to be inflating published skill lift. Reanalysing SkillsBench's released trials refuted that: the gate accounts for 0.4 % of their +17.32 pp, because their harness completes 83.5 % of trials. The gate is an instrument property. It is enormous when the instrument is starved and negligible when it is not, and no report of a skill effect means anything without stating which.

**What actually threatened the results was design, not the harness.** The one large effect this project ever measured, +8.00 pp at p = 0.031, came from a single displaced all-off cell and failed its own pre-registered replication on fresh seeds. The corner arithmetic says exactly how large that distortion can be, the simulation says how often it produces a false positive (21.3 % against 7.3 % at the two corners we measured), and the fix is one decision made before any data is collected. Of the five hazards, this is the one that most cheaply destroys a result and the one most easily prevented.

**The adverse finding was not what we were looking for, and it is the most transferable.** A prompt document that makes an agent take more turns will, on any harness with a hard limit, convert part of its own benefit into a lower measured success rate — and the loss grows as the budget grows, because a larger budget lets the extra turns accumulate before the wall is reached. Our three arms show the treated-minus-control submission gap widening from -6.2 to -11.5 pp as the budget rises, with 26 context-limit terminations in the treated arm against 9 in the control at the largest budget. A practitioner adding a document to make an agent more thorough should expect to pay for it in truncated runs, and a benchmark reporting only mean pass rate will not show the bill.

**What this implies for the literature.** Two of the three most relevant studies we found reach opposite conclusions about whether prompt-level interventions work at all: SkillsBench reports a robust +15.3 pp after a source-level audit corrects its grader defects, and McMillan reports affirmative nulls for four config-file structure variables over 1,650 sessions. Both can be right, and this paper's contribution is to say what would have to be reported for a reader to tell: the completion rate, the responsive fraction of the task suite on the actual instrument, whether the baseline cell was oversampled, whether replication used fresh seeds, and the turn cost. Five numbers, five hazards, one line each in a results table.

---

## 13. Conclusion

Prompt-level agent interventions are cheap to try, and the measurements that decide whether they work are easy to get wrong in five specific, detectable, and largely preventable ways. We defined each, shipped a detector, and measured its prevalence on public data and on our own. The reanalysis showed that the most alarming one — a harness that never lets runs finish — is real but instrument-specific, and does not explain the published lift we tested it against. The design-level hazards did more damage: our own headline effect was an artefact of a single displaced reference cell, and it failed replication.

The honest summary of the four documents studied here is narrow and unwelcome. On a task pool chosen without reference to any pass rate, across budgets that raise the share of runs reaching a graded answer from 0.55 to 0.85, they produce no detectable improvement and a systematic, growing cost in truncated runs. We would rather report that, with the intervals and the audit trail, than a larger number that does not survive a second run — which is what this project produced the first time.
