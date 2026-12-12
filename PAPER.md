# When Is Skill Lift Identifiable? Measurement Hazards in Prompt-Level Agent Evaluation

## Abstract

Prompt-only skill documents are widely used to steer coding agents, but reported gains are difficult to compare across task suites, models, and harnesses. This paper identifies five measurement failure modes that can change the interpretation of prompt-level interventions: the completion gate, reference-cell displacement in factorial ablations, seed-replay non-independence, benchmark-pool defects, and insufficient headroom. Each failure mode is formalized, paired with a detector, and evaluated on public data or controlled experiments. An audit of 9,420 released SkillsBench rows finds that, in the 8,769-row standard analysis, that the completion gate accounts for 0.4% of the reanalysed +17.32 percentage-point lift; conditional answering accounts for 99.3%, indicating that the published result is not explained by runs failing to finish. A $2^4$ factorial on four short prompt documents (the main run started before the registration freeze; see D5), comprising 1,200 rollouts over 25 frozen tasks, estimates an effect of +1.17 percentage points per document (90% CI -0.07 to +2.40), equivalent to zero within a pre-registered ±5-point margin. An exploratory all-documents-versus-none contrast of +8.00 points did not replicate in its pre-registered replication; a corner-cell identity and a posterior-predictive sensitivity simulation illustrate how a displaced all-off cell can affect this contrast. A three-arm budget sweep on 70 tasks shows lower observed submission at all three budgets, with the deficit increasing at larger budgets (-6.2, -7.6, and -11.4 points), while success contrasts show no detectable change (+4.29, +7.14, and +5.24 points). Cross-model experiments with StepFun, Anthropic, DeepSeek, MiniMax, GLM, and Kimi are reported with explicit classifications as non-detection, underpowered, confounded, at ceiling, uninformative, protocol-only, or unavailable. The results show that skill lift is real on a realistic public benchmark, but is not uniformly identifiable across instruments. Reliable evaluation requires separate reporting of submission and success, adequate task headroom, oversampled reference cells, explicit seed semantics, and verified benchmark pools.

## 1. Introduction

Coding agents increasingly load prompt-only documents at session start. These documents include skill files, repository instructions, and system-prompt fragments that are intended to improve planning, testing, debugging, or code quality. Their attraction is practical: they are inexpensive to deploy, easy to version, and do not require changes to model weights. Reports of benchmark gains therefore directly influence which documents are shipped, gated, or retired.

The measurement problem is less settled. A prompt-level intervention can change several distinct quantities: whether a run reaches a graded answer, whether the answer is correct, how many turns are consumed, and whether the benchmark itself distinguishes a solution from a stub. A single pass-rate difference conflates these mechanisms. Factorial designs add further ambiguity because extreme cells share different leverage from interior cells, and repeated runs can be mistaken for independent replications when the serving stack replays seeded outcomes.

This paper treats the measurement apparatus as the object of study. It formalizes five failure modes and accompanies each with a detector that can be applied to existing logs or to a small validation sample. The framework is evaluated through a public-data reanalysis, a factorial experiment with disclosed freeze timing, a budget manipulation, a benchmark-pool audit, and a multi-model replication campaign.

The central result is conditional rather than universal. On the public SkillsBench trials, the reported lift is robust to the completion-gate audit: 99.3% of the +17.32-point lift is associated with better performance conditional on completion. On short verifiable coding exercises, the local factorial finds no detectable per-document improvement, while the hosted factorial is underpowered for small effects. Other instruments are at the ceiling, temporally confounded, or too impaired by infrastructure errors to support an inference. The evidence therefore supports a narrower claim: **skill lift is not a single transferable quantity; it is conditional on the task suite, model, harness, and estimator, and it must be reported with the quantities that determine identifiability.**

The contributions are as follows:

1. A three-path decomposition of agentic reward that separates submission, conditional success, and success without submission.
2. A formal account of reference-cell displacement in task-blocked factorial ablations, including a corner-free estimator and a null simulation.
3. A public-data audit showing that the completion gate does not explain the published SkillsBench lift.
4. A $2^4$ factorial with disclosed freeze timing, a three-arm budget sweep, and a benchmark-pool audit with reproducible detectors.
5. A multi-model experiment record covering StepFun, Anthropic, DeepSeek, MiniMax, GLM, and Kimi, with each arm classified by identifiability rather than pooled into a single meta-analytic estimate.

## 2. Related Work

### 2.1 Auditing skill lift

Zhang and Long [1] reanalyse SkillsBench at source-code level using 8,769 public trials. Their audit identifies grader dependencies and an operational-definition gap that explain part of the summed lift, reducing the mean from 17.6 to 15.3 percentage points. Across 83 observable tasks, 30 show significant positive gains at 10% false-discovery rate, and no task shows a significant loss. They also report that 60% of cells have a zero baseline, making loss impossible on those cells, and that baseline-conditioned gates can appear beneficial under permuted labels.

This paper complements that audit in two ways. First, it isolates the completion gate rather than grader correctness. Second, it tests whether the same measurement issues operate in a controlled factorial on a different task family. The public-data result is important because it prevents the framework from collapsing into a claim that all reported skill lift is artefactual: the SkillsBench effect survives the gate audit.

### 2.2 Factorial studies of agent configuration files

McMillan [2] studies four structural variables in agent configuration files over 1,650 Claude Code sessions and 16,050 function-level observations. None of the four variables or three two-way interactions produces a detectable contrast after multiple-testing correction; size and conflict nulls are supported by Bayes factors between 0.05 and 0.10. The largest observed effect is within-session: approximately 5.6% lower odds of compliance per additional generated function.

That study varies file structure and measures instruction adherence. The present paper varies document presence and measures task success. It also adds a pre-registered replication of an apparent bundle effect and a budget manipulation, which are necessary to distinguish a null intervention from a null created by the instrument.

### 2.3 Skill composition and downstream utility

SkillRSI [3] moves skill orchestration before test time by compiling ordered compositions from successful trajectories. Cheng et al. [4] study downstream utility across 87 SkillsBench tasks and nine model-harness configurations, finding that the same skills help some configurations and hurt others on 36.78% of tasks. Chen et al. [5] analyse routing and execution over large skill libraries and report coupled scaling laws.

These works establish that selection, ordering, and configuration matter. They do not directly answer whether forced injection of a fixed set of short documents changes success under a pre-registered, replicated design. The present paper addresses that narrower question and treats composition as a measurement problem rather than proposing a new orchestration method.

## 3. Measurement Framework

### 3.1 Outcome decomposition

Let $Y \in \{0,1\}$ denote task success and $S \in \{0,1\}$ denote whether the agent emitted a valid submission before termination. The unconditional success probability is

$$
\mathbb{E}[Y] = \Pr(S=1)\,\mathbb{E}[Y \mid S=1] + \Pr(S=0)\,\mathbb{E}[Y \mid S=0].
$$

The non-submission contribution is essential. In the hosted StepFun factorial, 134 of 831 successes (16%) occurred without a submission, and 28.6% of non-submitting rollouts passed because the verifier graded the final workspace after the loop ended. A two-path decomposition that assigns zero reward to non-submission is therefore invalid on stronger models, the same approximation also drops 12 of 132 observed successes in the local study.

The framework defines five identification assumptions:

- **A1 — Completion accounting.** Stop reasons are recorded, non-submission rewards are defined, and conditions are run concurrently or any temporal drift is audited.
- **A2 — Reference stability.** A shared all-off cell is oversampled, or the reported estimator assigns it zero weight.
- **A3 — Sampling independence.** The serving stack's seed semantics are known, and repeated runs use fresh draws or an empirical replay audit.
- **A4 — Pool validity.** Reference solutions pass consistently, pristine stubs fail, and language-specific verifier options are correct.
- **A5 — Headroom.** A pilot on the actual model-harness pair reports floor, informative, and ceiling counts, and margins are stated in responsive units.

A prompt-level lift is identifiable only to the extent that A1-A5 hold. The empirical sections test these assumptions separately rather than treating a single pass-rate difference as a universal effect.

### 3.2 Hazard 1: the completion gate

The completion gate is the dependence of measured reward on whether a run reaches a terminal state in which the harness records a graded outcome. A treatment that increases submission can raise mean reward without improving the conditional answer, and a treatment that increases turn consumption can lower measured reward by pushing runs into a turn or context limit.

The detector requires only the stop reason and the two-term decomposition above. Reports should include $\Pr(S=1)$, $\mathbb{E}[Y \mid S=1]$, and $\mathbb{E}[Y \mid S=0]$ for every condition. When non-submitting runs are scored as zero by convention, the convention should be stated explicitly.

### 3.3 Hazard 2: reference-cell displacement

Consider a task-blocked $2^k$ factorial with factors coded $\pm1$. A perturbation $\delta$ in a single cell shifts the regression coefficient for a contrast of order $|S|$ by $\delta(-1)^{|S|}/2^k$, and the corresponding difference of means by $\delta(-1)^{|S|}/2^{k-1}$. The all-off cell enters every contrast. A low draw in that cell therefore raises all main effects, lowers all two-way interactions, raises the all-on-versus-none contrast, and can make a dose curve appear saturating.

Two detectors are used. The first oversamples the all-off cell, reducing its variance without changing the design. The second fits the model with the all-off cell excluded; the resulting corner-free estimator assigns that cell zero weight. Both estimators should be reported when the baseline is shared by many contrasts.

### 3.4 Hazard 3: seed-replay non-independence

A repeated run is independent only if the serving stack draws a new sample. In the archived local runs, the binary outcome matched on 138 of 149 shared same-seed keys (92.6%). Cyclic seed mismatches by one or two positions within task and condition produced the same agreement in these data. Binary agreement alone does not verify trajectory replay or a caching effect. On the hosted StepFun channel, the seed parameter is ignored and each call resamples at temperature 0.7. Seed indices are therefore sampling controls only under seeded local serving; on hosted endpoints they are labels.

The detector is a test-retest audit on a fixed sample of keys, with the expected agreement computed under the serving model. For independent resampling with per-task success probability $p_t$, expected agreement is $1-2\overline{p_t(1-p_t)}$, not the single-probability floor $p^2+(1-p)^2$.

### 3.5 Hazard 4: benchmark-pool defects

A task pool can fail in two directions: an untouched stub may pass its own tests, or the reference solution may fail. The detector runs the reference solution three times, requires identical parsed pass counts, and then requires the pristine stub to fail. Language-specific verifier options are part of the detector; for example, Rust tests marked `#[ignore]` require `--include-ignored` to avoid silently reducing the test count.

### 3.6 Hazard 5: insufficient headroom

A task at the floor under every condition contributes a contrast of exactly zero. If $r$ of $n$ tasks can move, the pooled effect equals the responsive-task effect multiplied by $r/n$, and a margin stated on the pooled scale is $n/r$ times looser on the responsive subset. The ceiling is the symmetric failure: a task passed under every condition cannot reveal a benefit.

The detector is a pilot on the actual model-harness pair, reporting floor, informative, and ceiling counts. Screening must use a rule fixed before the confirmatory analysis and must not select tasks on the same outcomes used to estimate the effect.

## 4. Public Benchmark Reanalysis

### 4.1 Data and inclusion rules

The public SkillsBench reanalysis repository [1] releases 9,420 normalized trial rows, of which 8,769 are included in the standard analysis. Each row records the model, harness, configuration, task, condition (`with` or `without` skills), reward, timeout flag, and inclusion status. The audit uses the released flags without altering the published scoring convention.

### 4.2 Completion-gate results

| Scope | Condition | Trials | Timeouts | Timeout rate (95% Wilson CI) |
|---|---|---:|---:|---|
| Standard | With skills | 4,433 | 720 | 16.24% [15.19, 17.36] |
| Standard | Without skills | 4,336 | 714 | 16.47% [15.39, 17.60] |
| All parseable | With skills | 4,992 | 780 | 15.62% [14.64, 16.66] |
| All parseable | Without skills | 4,428 | 734 | 16.58% [15.51, 17.70] |

The standard-scope difference is -0.22 percentage points (two-proportion $z=-0.28$, $p=0.78$). The all-row difference is -0.95 points ($p=0.21$). Skills do not materially change the probability that a run times out.

On the 8,769 standard rows, the mean-reward lift decomposes as follows:

| Term | Value | Share of total lift |
|---|---:|---:|
| Completion gate | +0.07 pp | 0.4% |
| Conditional answering | +17.20 pp | 99.3% |
| Interaction | +0.05 pp | 0.3% |
| Recorded reward on timed-out trials | +0.00489 pp | 0.028% |
| Total | +17.32 pp | 100.0% |

The identity (including the two timed-out rows with nonzero reward) closes to numerical precision before rounding. Over all 9,413 rows with usable reward, the corresponding mean-reward contrast is +16.18 pp. The decomposition is accounting, not a causal mediation estimate. Restricting to cells with a completed trial increases the paired-cell lift from +17.43 pp [15.37, 19.48] over 1,543 cells to +19.70 pp [17.43, 21.96] over 1,339 cells. This conditioning is descriptive because completion is post-treatment. In the standard-scope accounting, the timeout-rate contribution is small.

![Figure 1: Completion and timeout counts on the public SkillsBench trials, together with the decomposition of the mean-reward lift. The completion-gate term accounts for 0.4% of the total; conditional answering accounts for 99.3%.](figures/fig1_gate.png)

### 4.3 Interpretation

The public-data audit rejects the hypothesis that the completion gate inflates the SkillsBench lift. The benchmark's harness completes approximately 83.5% of trials, and the gate term is negligible. The audit does not assess the other four hazards on SkillsBench. This result is a necessary counterweight to the non-detection experiments: the framework does not imply that skill lift is generally unreal. It implies that the instrument must be reported alongside the effect.

## 5. Factorial Study and Registration Timing

### 5.1 Design

The primary factorial uses four selected pstack principle documents as binary prompt-only treatments in an independent harness: `prove`, `root`, `subtract`, and `tester`. The full $2^4$ design contains 16 conditions, crossed with 25 frozen tasks and three seeds, for 1,200 rollouts. The model is Qwen3-14B-AWQ served locally with thinking disabled, a 16-turn cap, and a 200,000-token cumulative budget. The first shard launched at 17:41:20 UTC on December 7, 2026, 11 minutes 15 seconds before freeze commit `c5580eb` at 17:52:35 UTC. [Deviation D5](PREREGISTRATION.md) records inspection of progress and error counts but reports no inspection of success outcomes before the freeze or the 17:57:29 designation. The analysis is retained as confirmatory with disclosure under that designation; the literal rule in §11 classifies it as exploratory.

The primary estimand is the per-document main effect on task success, with a pre-registered equivalence margin of ±5 percentage points. For task $i$, condition $c$, and seed $s$, let $Y_{ics}\in\{0,1\}$ denote success. Seeds are averaged within task and condition, $\bar Y_{ic}=|S_i|^{-1}\sum_s Y_{ics}$, and a contrast is $\Delta=(1/n)\sum_i\sum_c w_c\bar Y_{ic}$ with $\sum_c w_c=0$. Inference uses a task-clustered $t$ interval on the $n$ per-task contrasts, so the 1,200 rollouts are not treated as independent observations. Equivalence uses the two one-sided tests corresponding to the 90% interval lying inside [-5, +5] pp. The design's minimum detectable effect is approximately 2.1 pp at the pre-registered confidence level. Secondary model tests are reported nominally; the Step-5 per-document p-values are additionally interpreted with a four-test Bonferroni correction.

### 5.2 Primary result

The estimated per-document effect is **+1.17 pp** (90% CI -0.07 to +2.40). The two one-sided tests required for equivalence within ±5 pp both pass. The result therefore supports equivalence for the per-document estimand and the stated margin; it is not evidence that the documents are inert at arbitrarily small effects. This equivalence does not extend to the four-document bundle, whose interval is wider and crosses the +5 pp boundary.

Headroom is limited. Thirteen of 25 tasks record no successes: of their 624 assigned rollouts, 623 have valid grades and one errored. Submission occurs in 229 of 1,199 valid rollouts (19.1%); success is 52.4% given a submission and 1.2% without. All 970 non-submitting rollouts hit the 16-turn cap, and only three contain a truncated completion. Conditioning on submission leaves only three tasks with submissions in both extreme cells, so the conditional contrast cannot be recovered from the archive.

![Figure 3: Floor, informative, and ceiling task counts for the local Qwen3-14B and hosted Step-5 instruments on the same 25-task suite. Headroom is a property of the task-suite-by-model pair.](figures/fig3_headroom.png)

### 5.3 Bundle effect did not replicate

An exploratory all-documents-versus-none contrast is **+8.00 pp** ($p=0.031$). The pre-registered replication on fresh seed indices estimates **-5.33 pp**; on independent data only, the estimate is **+1.33 pp** (task-clustered sign-flip $p=0.81$). The replication therefore does not support the exploratory bundle effect, although its interval remains wide enough that the result is not a precise refutation.

The all-off cell drew 3 successes in 74 trials (4.05%), compared with 13 in 149 trials (8.72%) in the pooled remeasurement. The pre-registered per-document estimate is +0.45 pp with the corner pinned at its pooled rate, -0.04 pp with both heavily sampled cells remeasured, and +0.32 pp with the corner excluded.

![Figure 4: The exploratory all-on-versus-none contrast in the original run, the same-index replication, and the fresh-seed replication. The same-index run reproduces the original estimate; the fresh-seed run does not.](figures/fig4_replication.png)

In a 20,000-replication posterior-predictive sensitivity simulation, the all-on probability was fixed at 13/149 and the all-off probability was redrawn from either a Beta(3.5, 71.5) or a Beta(13.5, 136.5) posterior. The two-sided rejection frequencies were 21.3% and 7.3%, respectively. The true cell rates are not constrained to agree, so these are not false-positive rates under a common-rate null. The simulated propagation slopes match the algebraic predictions: -0.1239 against -1/8 for the pooled main effect, -0.9943 against -1 for all-on-versus-none, and +0.0003 against zero for the corner-free estimator.

The archived `figures/fig2_corner.png` right panel uses the legacy “false positive” label; read it as posterior-predictive rejection frequency. The left-panel propagation calculation is separate.

## 6. Budget Sweep

### 6.1 Design

The budget sweep holds the model, tasks, documents, and scoring fixed while varying only the turn and token budgets. The 70 candidate tasks were selected by ranking gold-solution size and taking the top 70, a rule that never uses a pass rate. Both conditions are measured at 16 turns/200k tokens, 48 turns/400k tokens, and 96 turns/800k tokens. The submission table uses 210 assigned runs per condition at each budget. A known context-limit termination is a non-submission under the tested cap. We report workspace success separately; its contrasts need not share the submission-rate denominator.

### 6.2 Results

| Budget | Rollouts | Infrastructure errors | Submit, control | Submit, treated | Submit difference (95% CI) | Success contrast (95% CI) | p |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16 turns / 200k | 420 | 0 | 0.581 | 0.519 | -6.2 pp [-15.7, +3.3] | +4.29 pp [-4.78, +13.36] | 0.349 |
| 48 turns / 400k | 420 | 2 | 0.862 | 0.786 | -7.6 pp [-14.9, -0.4] | +7.14 pp [-2.12, +16.41] | 0.129 |
| 96 turns / 800k | 420 | 35 | 0.905 | 0.790 | -11.4 pp [-18.2, -4.6] | +5.24 pp [-4.67, +15.15] | 0.295 |

The observed submission difference is negative at all three budgets and larger in magnitude at the larger budgets. At 96 turns there were 35 errors (26 treatment, nine control), of which 34 were maximum-context-length terminations and one was a filesystem error. The context terminations are observed non-submissions under the cap. If only the filesystem record has unknown submission status, reclassifying it could change the assigned-run contrast by at most 1/210 (0.48 pp). If all 35 error records are instead treated as unknown, the extreme imputations range from **-15.7 to +1.0 pp**. These are sample sensitivity bounds, not a confidence interval or an estimate under removal of the cap. Differential attrition also warrants caution when interpreting the success contrasts.

The success contrast does not increase with the budget. All three intervals include zero, and the point estimates show no directional trend. The approximate minimum detectable effect is 9-10 pp at the 95% level. The pre-registered verdict rule returns `inconclusive`: the submission-rise criterion is +0.298 rather than the required +0.30, the small-budget conditional contrast has a lower 90% bound of -2.87 rather than +0.02, and the large-budget observed lift is 109% of the predicted value. Two of three criteria fail.

### 6.3 Interpretation

The sweep does not support attenuation as an explanation for the factorial non-detection. Opening the gate from roughly 55% to 85% submission leaves the success contrast near +4 to +5 pp. The stop reasons are consistent with more runs hitting the context limit at the largest turn budget. The sweep does not identify that pathway as the cause of the submission contrast, or show that removing the limit would improve success. Treat the three budget settings as descriptive, not a tested dose–response relationship.

## 7. Cross-Model Experiment Record

### 7.1 StepFun family

**Step-5.** Calibration on the frozen 25 tasks records 59.3% pooled success over 189 valid rollouts, with seven floor tasks, nine ceiling tasks, and nine informative tasks; the information statistic is $I=2.04$. The full $2^4$ factorial uses 1,200 rollouts with one recorded error, and all 25 tasks have all 16 cells populated. Submission is 0.608 and success is 0.693.

| Quantity | Estimate | 95% CI | p |
|---|---:|---:|---:|
| `prove` | +0.75 pp | [-1.72, +3.22] | 0.537 |
| `root` | +1.08 pp | [-0.98, +3.15] | 0.289 |
| `subtract` | +2.08 pp | [-0.14, +4.30] | 0.065 |
| `tester` | +0.25 pp | [-2.56, +3.06] | 0.856 |
| All-on minus none | +6.67 pp | [-6.51, +19.84] | 0.307 |

The bundle interval includes zero; its 95% half-width is 13.2 pp and its approximate 80%-power minimum detectable effect is 18.8 pp. The result is therefore underpowered rather than a precise null. The smallest per-document p-value is 0.065 and becomes approximately 0.26 after Bonferroni correction for four tests. The hosted channel ignores the seed parameter, so the nominal seed indices 200-202 are labels rather than sampling controls.

**Step-3.7-flash.** The control cell was measured first (200 rollouts), followed by the treated cell with the same task and seed labels (200 rollouts). The primary analysis drops a pair when either member errored, leaving 153 pairs over 23 tasks. The task-clustered contrast is **+3.94 pp** (95% CI -10.88 to +18.77, $p=0.587$). Scoring errors as failures gives +3.07 pp [-9.86, +16.01].

A pre-fixed sample of 64 control re-runs provides a drift audit. On 57 matched keys, agreement is 40/57 = 0.702 against 0.763 expected under pure resampling, while the marginal success rate rises **15.8 pp** on 13 gained versus four lost discordant keys. Because the two arms were run sequentially, this shift is confounded with treatment. The arm is therefore classified as **confounded**, not as a clean replication.

**Step-3.5-flash.** A calibration was started and stopped at 8/200 rollouts. No inferential result is reported. `step-3.5-flash-2603` and `step-5-preview` were available but not tested.

### 7.2 Anthropic family

**Claude Opus 5.5.** Both conditions were interleaved in one session with one seed per cell. All 50 rollouts completed, all submitted, and both arms passed 25/25. The exact one-sided 95% lower bound for each arm's pass rate is 0.887. The observed contrast has zero variance, so no interval is reported: the task suite is at the ceiling and the effect is not identifiable. A larger three-seed arm was paused at 29/150 rows after 19 HTTP 429 errors and is excluded.

**Claude Haiku 5.5.** The two conditions were interleaved with two seeds per task. Of 100 rollouts, 47 were HTTP 429 quota errors, balanced almost evenly across conditions (23 control, 24 treated). The primary analysis retains 26 pairs over 13 tasks; both arms pass 24/26 = 92.3%, giving a contrast of **0.0 pp** (95% CI -21.37 to +21.37). Manski bounds are **[-46.0, +48.0] pp**. The arm is **uninformative** and is not counted as evidence for or against the documents.

**Claude Sonnet 5.5.** The first 100-rollout attempt produced 100 infrastructure errors because the provider rejects non-default sampling temperature. A corrected configuration using temperature 1.0 and top-p 1.0 encountered repeated upstream 502 and account-exhaustion errors and was stopped before producing a rollout. No Sonnet result is reported.

### 7.3 DeepSeek, MiniMax, GLM, and Kimi

**DeepSeek-V4-Pro.** A protocol probe produced a well-formed action block. A 200-rollout calibration then recorded 160 HTTP 429 `GoUsageLimitError` responses from the gateway's five-hour limit, leaving 40 valid rows. The valid subset is selected by completion speed and is not used for inference.

**MiniMax-M4.** A protocol probe produced a well-formed action block. A 200-rollout calibration recorded 157 quota errors, leaving 43 valid rows. The arm is unusable for the same reason.

**DeepSeek-V4.1-Flash.** The protocol probe did not follow the required action grammar and the model was not used.

**GLM-5.4 and Kimi-K3.1-Pro.** Both passed the action-protocol probe. No experimental arm was run.

### 7.4 Summary

| Family | Model | Design | Usable evidence | Classification |
|---|---|---|---|---|
| Qwen | Qwen3-14B-AWQ | Full $2^4$, 1,200 rollouts | +1.17 pp per document; bundle did not replicate | Per-document equivalence; limited headroom |
| StepFun | step-5 | Full $2^4$, 1,200 rollouts | Bundle +6.67 pp [-6.51, +19.84]; MDE ≈ 18.8 pp | No detectable effect; underpowered |
| StepFun | step-3.7-flash | Sequential two-arm, 400 rollouts | +3.94 pp [-10.88, +18.77]; drift +15.8 pp | Confounded |
| StepFun | step-3.5-flash | Calibration stopped at 8/200 | None | Unusable |
| Anthropic | claude-opus-5-5 | Interleaved, 50 rollouts | 25/25 in both arms | Ceiling |
| Anthropic | claude-haiku-5-5 | Interleaved, 100 rollouts | 0 pp [-21.37, +21.37]; Manski [-46, +48] | Uninformative |
| Anthropic | claude-sonnet-5-5 | Parameter rejection, then upstream failure | None | Unavailable |
| DeepSeek | deepseek-v4-pro | Calibration, 200 rows | 160 quota errors | Unusable |
| MiniMax | minimax-m4 | Calibration, 200 rows | 157 quota errors | Unusable |
| DeepSeek | deepseek-v4.1-flash | Protocol probe | Grammar failure | Not used |
| GLM | glm-5.4 | Protocol probe | Grammar pass | Not run |
| Moonshot | kimi-k3.1-pro | Protocol probe | Grammar pass | Not run |

No cross-model arm supports a pooled effect estimate. The table reports each arm's identification status so that infrastructure failures and ceilings are not silently converted into non-detections.

## 8. Benchmark-Pool Audit

The verifier gate was applied to all 211 Exercism exercises in the Python, Go, and Rust subsets that could be verified end to end. A task is classified as **stub-pass** if the pristine stub passes the configured tests, **gold-fail** if the reference solution fails or produces inconsistent pass counts across three runs, and **defective** if either condition holds. The gate is deterministic; no human inter-rater agreement study was conducted. Five exercises are stub-pass: `counter`, `ledger`, and `markdown` in Go, and `ledger` and `markdown` in Python. Two are gold-fail: `paasio` and `error-handling` in Python. The total defect rate is **7/211 = 3.3%**.

The same gate was applied to the 103 Aider polyglot tasks in the three verified languages. Four tasks are defective (**3.9%**): the three Go stub-passes and the Python `paasio` gold failure. JavaScript, Java, and C++ were not verified and are not included in that denominator. In Rust, 620 of 650 tests across all 30 exercises carry `#[ignore]`; Aider's runner passes `--include-ignored`, so this does not contaminate its leaderboard, but it illustrates why verifier configuration belongs in the audit. No post-hoc exclusion was applied to the confirmatory task sets.

## 9. Discussion

### 9.1 What the public and controlled evidence jointly imply

The public reanalysis and the controlled experiments do not conflict. SkillsBench reports a robust lift on realistic multi-file tasks, and the completion-gate audit leaves 99.3% of that lift intact. The local controlled factorial finds no detectable per-document improvement, while the hosted factorial is underpowered for small effects. The difference is not resolved by a single universal claim about skills; it is resolved by reporting the task family, model, harness, and identification status.

The most defensible conclusion is therefore conditional. Prompt documents can produce large gains when the benchmark is responsive and the harness permits completion. The same documents can show no detectable effect, show lower observed submission under a fixed cap, or remain unidentifiable when the suite is at the floor or ceiling, when the reference cell is noisy, or when infrastructure errors select the observed sample.

### 9.2 Submission under a hard cap

At the three tested budgets, the observed submission gaps were -6.2, -7.6, and -11.4 pp, and all three estimated workspace-success contrasts had intervals spanning zero. Maximum-context-length terminations accounted for 34 of the 35 errors at 96 turns.

Report the stop-reason distribution alongside submission and workspace success. Missing outcomes and known non-submissions are different, and a workspace can pass despite no submission. These data do not establish mediation by run length or generalize the pattern to other harnesses.

### 9.3 Reporting requirements

Five quantities are sufficient to prevent or expose the failure modes studied here:

1. Submission rate and the pass contributions from submitting and non-submitting runs, with unknown grades accounted for separately.
2. Floor, informative, and ceiling counts on the actual model-harness pair.
3. The all-off cell's sample size and a corner-free or oversampled-baseline estimate.
4. The serving stack's seed semantics and an empirical replay audit.
5. The benchmark-pool rejection rate from gold/stub verification.

These quantities are inexpensive to compute and can be reported beside every headline pass-rate difference.

## 10. Threats to Validity

### 10.1 Construct validity

Submission is not synonymous with success. The three-path decomposition is necessary because non-submitting runs can pass, and a benchmark that scores all non-submissions as zero imposes an additional construct choice. The pool audit uses deterministic gold/stub checks; it does not measure whether a task is semantically realistic or whether a human would accept the solution.

### 10.2 Internal validity

The Step-3.7-flash arms were run sequentially and exhibit a +15.8 pp same-day control shift, so treatment is confounded with time. Differential context-limit termination in the budget sweep is informative missingness and can bias the success contrasts. Hosted model aliases may change behind a fixed endpoint, and prompt caching may induce partial determinism even when the seed parameter is ignored.

### 10.3 External validity

The study covers one library of four short prompt documents and one family of short verifiable coding exercises. It does not estimate the effect of curated skill libraries on long-horizon repository work. Cross-model coverage is incomplete: Step-5 provides a complete responsive factorial; Step-3.7-flash is temporally confounded; Opus is at the ceiling; Haiku is uninformative because of quota errors; Sonnet is unavailable; and the DeepSeek and MiniMax calibrations are dominated by gateway limits. Consequently, the paper does not claim a clean Anthropic or DeepSeek effect estimate.

### 10.4 Statistical validity

The local factorial's equivalence margin is pre-registered, but 13 of 25 tasks are at the floor, so the effective informative sample is smaller than the task count. The Step-5 bundle interval has an approximate 80%-power MDE of 18.8 pp, and the budget-sweep success intervals have MDEs of roughly 9-10 pp. Secondary p-values are nominal unless a correction is stated. The budget sweep changes turn and token limits together and therefore does not separately identify their effects.

## 11. Reproducibility Statement

The artifact is archived at `https://github.com/LStar404/agent-skill-composition`. It includes the pre-registration (frozen at commit `c5580eb`), archived local factorial rollout logs with stop reasons and seed labels, the four prompt documents, the task manifests, the corner simulation, the public-data reanalysis, the verifier gate, and the analysis code. The local serving stack was vLLM 0.10.1 with transformers 4.55.4; the Qwen weights and processes were removed after data collection, and the reproduction guide documents how to restore them. The repository does not currently include the raw hosted and budget-sweep logs needed to independently reproduce all of their reported summaries. Hosted instrumentation records the server-echoed model identifier, sampling parameters, token counts, cached tokens, and per-rollout cost. Snapshot dates behind hosted aliases were not exposed by the providers and are therefore not claimed. Third-party SkillsBench, Aider, and Exercism data are not redistributed; their licenses remain with the original sources.

## 12. Conclusion

Prompt-level agent interventions are evaluated with instruments that can obscure the quantity they are intended to measure. This paper formalized five such failure modes, supplied detectors, and applied them to public data, a factorial with disclosed freeze timing, a budget sweep, a pool audit, and a multi-model campaign. The public SkillsBench lift is not explained by the completion gate. The local factorial finds no detectable per-document improvement, while the hosted factorial is underpowered for small effects. An apparent bundle effect did not replicate and is consistent with reference-cell displacement. Larger budgets did not yield a detectable success contrast here, although submission and stop reasons changed.

The results support a reporting standard rather than a universal verdict on skills: submission and success should be separated, headroom should be measured on the actual instrument, shared reference cells should be oversampled or excluded, seed semantics should be stated, and benchmark pools should be verified. Under that standard, skill lift becomes a conditional and auditable quantity rather than a single number transferred across incompatible settings.

## References

[1] H. Zhang and Z. Long. *What Does Skill Lift Actually Measure? A Source-Code-Level Audit and Noise-Aware Reanalysis of SkillsBench.* arXiv:2611.33943, 2026.

[2] D. McMillan. *Instruction Adherence in Coding Agent Configuration Files: A Factorial Study of Four File-Structure Variables.* arXiv:2605.10039, 2026.

[3] Y. Yu, X. Zhong, and J. Zou. *Rethinking Agent Skill Orchestration: Do We Need to Compile Skills Before Each Execution?* arXiv:2612.07398, 2026.

[4] C. Cheng et al. *An Empirical Study of Agent Skills' Downstream Utility.* arXiv:2610.08875, 2026.

[5] C. Chen et al. *The Scaling Laws of Skills in LLM Agent Systems.* arXiv:2605.16508, 2026.

[6] Aider AI. *Aider Polyglot Benchmark.* Software artifact, 2026. https://github.com/Aider-AI/aider

[7] Exercism. *Python, Go, and Rust Language Tracks.* Software artifacts, 2026. https://exercism.org

## Appendix A. Experimental Inventory

| Experiment | Model | Tasks | Conditions | Seeds | Rollouts | Status |
|---|---|---:|---:|---:|---:|---|
| Confirmatory factorial | Qwen3-14B-AWQ | 25 | 16 | 3 | 1,200 | Complete |
| Budget sweep | Qwen3-14B-AWQ | 70 | 2 | 3 per arm | 420 / 420 / 420 | Complete |
| Step-5 calibration | step-5 | 25 | 1 | 8 | 200 | Complete, 11 errors |
| Step-5 factorial | step-5 | 25 | 16 | 3 | 1,200 | Complete, 1 error |
| Step-3.7-flash control | step-3.7-flash | 25 | 1 | 8 | 200 | Complete |
| Step-3.7-flash treated | step-3.7-flash | 25 | 1 | 8 | 200 | Complete |
| Step-3.7-flash drift | step-3.7-flash | 8 | 1 | 8 | 64 | Complete |
| Step-3.5-flash calibration | step-3.5-flash | 25 | 1 | 8 | 8 of 200 | Stopped |
| Opus 5.5 | claude-opus-5-5 | 25 | 2 | 1 | 50 | Complete, ceiling |
| Opus 5.5 expanded | claude-opus-5-5 | 25 | 2 | 3 | 29 of 150 | Paused, 19 errors |
| Haiku 5.5 | claude-haiku-5-5 | 25 | 2 | 2 | 100 | Complete, 47 errors |
| Sonnet 5.5 | claude-sonnet-5-5 | 25 | 2 | 2 | 0 usable | Unavailable |
| DeepSeek-V4-Pro | deepseek-v4-pro | 25 | 1 | 8 | 200 | 160 errors |
| MiniMax-M4 | minimax-m4 | 25 | 1 | 8 | 200 | 157 errors |

### A.1 Model flow

| Model | Probe | Calibration | Experimental arm | Usable inference |
|---|---|---|---|---|
| Qwen3-14B-AWQ | Passed | Full factorial | Full factorial + budget sweep | Yes |
| step-5 | Passed | 200 rollouts | 1,200-rollout factorial | Yes, underpowered bundle |
| step-3.7-flash | Passed | 200 rollouts | 200 treated + 64 drift | Confounded |
| step-3.5-flash | Passed | 8 of 200 | None | No |
| claude-opus-5-5 | Passed | 50-rollout arm | Expanded arm paused | Ceiling only |
| claude-haiku-5-5 | Passed | 100-rollout arm | None | Uninformative |
| claude-sonnet-5-5 | Intermittent | None | None | No |
| deepseek-v4-pro | Passed | 200 rows, 160 errors | None | No |
| minimax-m4 | Passed | 200 rows, 157 errors | None | No |
| deepseek-v4.1-flash | Grammar failure | None | None | No |
| glm-5.4 | Passed | None | None | No |
| kimi-k3.1-pro | Passed | None | None | No |

### A.2 Deviations and stopping rules

The confirmatory Qwen factorial and its primary estimand were pre-registered. The budget sweep and cross-model campaign were exploratory and are reported as such. The Step-3.5-flash calibration was stopped after eight rollouts because Step-3.7-flash showed higher information at lower apparent token cost; no Step-3.5-flash outcome is used. GLM-5.4 and Kimi-K3.1-Pro passed protocol probes but were not run after gateway quota exhaustion made 200-rollout calibrations unusable. The Step-3.7-flash arms were run sequentially, introducing temporal confounding; a drift audit was added and the arm is classified as confounded. The Sonnet temperature was corrected after provider rejection, but no rollout was obtained. The expanded Opus arm was paused after 19 of 29 rows were quota errors.

## Appendix B. Per-Model Record Details

### B.0 Runtime metadata

| Model | Provider | Date | Temperature | Seed semantics | Cost evidence |
|---|---|---|---:|---|---|
| Qwen3-14B-AWQ | Local vLLM | 2026-12-08 | 0.7 | Seeded | Compute only |
| step-5 | StepFun | 2026-12-08 | 0.7 | Ignored; labels only | Per-rollout cost logged |
| step-3.7-flash | StepFun | 2026-12-09 | 0.7 | Ignored; labels only | Per-rollout cost logged |
| claude-opus-5-5 | qiyun | 2026-12-09 | 0.7 | Not verified; labels only | Mean $0.0364/rollout over 50 |
| claude-haiku-5-5 | OpenCode Go | 2026-12-09 | 0.7 | Ignored; labels only | Early mean $0.0534/rollout |
| claude-sonnet-5-5 | qiyun | 2026-12-09 | 0.7 rejected; 1.0 corrected | No rollout | None |
| deepseek-v4-pro | OpenCode Go | 2026-12-09 | 0.7 | Ignored; labels only | Early mean $0.0276/rollout |
| minimax-m4 | OpenCode Go | 2026-12-09 | 0.7 | Ignored; labels only | Early mean $0.0645/rollout |
| glm-5.4, kimi-k3.1-pro | OpenCode Go | 2026-12-09 | Probe default | Not applicable | Probe only |

### B.1 StepFun

The StepFun provider returns reasoning in separate `reasoning` and `reasoning_content` fields. The harness parses only `content`, because a probe of `step-5` contained 17 action blocks in reasoning and one in the answer. A 32-token completion cap produced an empty answer with `finish_reason=length`; the final configuration uses a 16,384-token total budget. The provider ignores the seed parameter.

### B.2 Anthropic

The Opus and Haiku arms use the OpenAI-compatible qiyun or OpenCode endpoints. Both conditions are interleaved within a run. The Sonnet provider rejects non-default temperature; no successful Sonnet rollout is available. The expanded Opus arm is excluded because 19 of 29 recorded rows are quota errors.

### B.3 DeepSeek and Other Gateway Models

The OpenCode gateway requires an `x-opencode-session` header and enforces a five-hour usage limit. The DeepSeek-V4-Pro and MiniMax-M4 calibrations exceeded that limit. GLM-5.4 and Kimi-K3.1-Pro passed protocol probes but were not run. DeepSeek-V4.1-Flash failed the action grammar.

## Appendix C. Corner-Cell Simulation

The sensitivity simulation fixes the all-on rate at 13/149 and draws the true all-off rate from a Beta posterior based on either 3/74 or 13/149. Each replication contains 25 tasks and three seeds per cell. The resulting two-sided rejection frequencies are 0.2127 and 0.0735 at the nominal 95% interval, and 0.3243 and 0.1348 at 90%. The legacy output fields `fpr90` and `fpr95` report those quantities; they do not estimate the Type I error under equal generating rates.

## Appendix D. Budget-Sweep stopping reasons

At 16 turns, all 420 rollouts are retained with no infrastructure errors. At 48 turns, two `NotGiven` harness errors are recorded among 420 rollouts. At 96 turns, 35 infrastructure errors are recorded among 420 rollouts; 34 are maximum-context-length errors and one is a filesystem error. The treated arm accounts for 26 of the 35 errors.

## Appendix E. Artifact

The artifact includes the pre-registration, all rollout logs with stop reasons and seed labels, the corner simulation, the public-data reanalysis, the verifier gate, and the analysis code. The local Qwen weights and serving processes were removed after data collection; all local results are archived and the reproduction guide documents how to restore the instrument.
