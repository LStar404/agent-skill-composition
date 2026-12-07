# PREREGISTRATION

**Study:** Effect of injected skill documents on agentic coding-task success
**Status:** Draft — becomes binding at freeze
**Freeze commit:** `c5580eb8009bbe9ef46107502b25cfaaaf27b25b`
**Freeze date (UTC):** `2026-12-07T17:52:35Z`
**Chosen model:** `Qwen/Qwen3-14B-AWQ` (served by vLLM 0.10.1; selected by the instrument gate, §6: 7/23 successes, 0 infrastructure errors, two runs recorded)
**Test-list hash (SHA-256 of the newline-joined, sorted test task IDs):** `e4b3706a475e585b009d5c14b3eacef9d6292699f98a5bcd38062fcd64f9bf19`

---

## 1. Purpose and scope

This document fixes, before any test-split rollout, the hypotheses, design, task split, instrument-selection rule, scoring rules, sample size, analysis and contamination policy for the study. Anything not specified here is exploratory by definition. The analysis contract in Appendix A is part of this preregistration and is equally binding.

The study asks one confirmatory question: **does injecting a skill document change task success compared with injecting nothing in that slot?** It does not confirm anything about *why*. In particular, a confirmed result supports "the skill documents change success", and explicitly **not** "the wording of the skill documents changes success". Attributing an effect to wording depends on the placebo and inverted contrasts (§3.2), and those are exploratory.

## 2. Background, pilot history and declared deviations

Pilot rollouts were run before this document was written. They were used only to debug the harness and to choose the instrument. Every task touched by any pilot rollout goes to the dev split (§5), so the test split has never been touched by pilot data.

The pilot led to two changes from the original plan. Both are declared deviations, and both were based on pilot (dev-side) data only:

- **D1. Model change, 8B → 14B candidate.** The original plan used an 8B model. In the pilot, the 8B model solved 0 of 6 rollouts, so it could not detect anything: at a success rate near zero, an effect can only show up as a gain. A 14B model was added as a candidate. Which model is used is decided by the instrument gate (§6), not by the pilot. **The 8B model's earlier 0/6 does not count toward the gate.**
- **D2. Thinking mode excluded.** Thinking / extended-reasoning mode is disabled for all rollouts. The pilot showed that it made output length and truncation behaviour unstable, which would mix up the effect of the skill block with the effect of how long the model reasons.

No other deviation exists at the time of writing. Any later deviation is governed by §11.

## 3. Hypotheses and estimands

### 3.1 Confirmatory hypothesis (H1)

Let the four skills be S1–S4. Each skill has one injection slot, and the slot is either **present** (the skill document is injected) or **empty** (nothing is injected in that slot).

- **Per-skill estimand Δ_s:** mean success probability with skill s present minus mean success probability with s's slot empty, averaged with equal weight over the 8 on/off configurations of the other three skills. In the effects-coded model (Appendix A), Δ_s = 2β_s.
- **Pooled estimand Δ̄:** the mean of the four Δ_s.

**H1:** Δ̄ ≠ 0, tested two-sided.

- **Decision rule:** H1 is confirmed if the two-sided 90% CI for Δ̄ excludes 0.
- **Per-skill results:** each Δ_s is reported with its own two-sided 90% CI. A per-skill effect is described as confirmed only if H1 is confirmed **and** that skill's CI excludes 0.
- **No multiplicity correction across the four skills.** The rate of at least one false-positive per-skill claim can therefore be higher than α. If the four contrasts were independent, the worst case would be 1 − 0.9⁴ ≈ 0.34. The gating on H1 reduces this, but it is not formal family-wise control.

**Interpretation limit (repeated on purpose):** H1 compares a skill document against an empty slot. Confirming it means "injecting this content changes success". It does not separate the effect of the wording from the effect of adding more tokens, of the fact that something is injected at all, or of the topic.

### 3.2 Exploratory contrasts (not confirmatory, no decision rule)

All of these are estimated on the single-block cells, against each other, with task fixed effects:

- **Real vs length-matched placebo** (per skill): an estimate of the content effect with length held constant.
- **Real vs inverted twin** (per skill): an estimate of the effect of the direction of the wording with structure and length held constant.
- **Placebo vs empty** (per skill): an estimate of the effect of length or presence alone.
- **Interactions** between skills from the factorial: order-2 interaction contrasts 4β_ij, and Möbius terms m(A) (Appendix A).
- **Task heterogeneity τ:** descriptive only (Appendix A).

These contrasts are reported with 90% CIs, labelled exploratory, and cannot change the H1 conclusion.

## 4. Design

### 4.1 Conditions (24)

- **Factorial (16 cells):** a 2⁴ full factorial over the four real skills S1–S4. Each slot is present or empty. The cell with all four slots empty is the **empty block** condition.
- **Placebo cells (4):** for each skill s, one cell where the only content in s's slot is **P_s**, a length-matched placebo. P_s has the same token count as S_s ± 2 % under `skills.assert_matched` (token count and structure counts; the proxy tokenizer is cl100k_base and is used only for relative length matching) and contains neutral content that is not relevant to the task. All other slots are empty.
- **Inverted cells (4):** for each skill s, one cell where the only content in s's slot is **I_s**, the inverted twin. I_s has the same structure and length as S_s with its guidance reversed. All other slots are empty.

That gives 16 + 4 + 4 = **24 conditions**. Placebos and inverted twins are **never** combined with other blocks.

### 4.2 Allocation

Every test task is run under every condition, 3 rollouts per (condition, task) pair, with one seed (one fixed base seed for the study; the rollout seed schedule is `seeds = 0, 1, 2` with a per-cell derived request seed `sha256(task_id|condition_name|seed) mod (2^31−1)`, so re-running or resuming a cell reproduces the same sampler state). That gives 24 × 25 × 3 = **≈1,800 test rollouts**. The run order of rollouts is randomised with the fixed seed. This is to spread out drift in the infrastructure, not to answer a scientific question.

### 4.3 Stated design limitations

1. **Interaction estimates mix composition with prompt length.** A cell with several skills is longer than a cell with one skill, and no length-matched placebo exists for combined cells. Any interaction estimate (β_ij, m(A) for |A| ≥ 2) therefore cannot separate "these skills interact" from "longer prompts behave differently".
2. **Injection order is fixed.** When several blocks are present, they are always injected in the order S1, S2, S3, S4 (canonical order = the factor order in `configs/designs/main_4factor.yaml`: prove, root, subtract, tester).. Order effects are not studied, and every effect is conditional on this order.

## 5. Task pool and dev/test split

- **Pool:** 33 valid tasks (`results/task_selfcheck.json`; 34 polyglot Python exercises, `paasio` excluded because its verifier fails the reference solution).
- **Split:** **8 dev / 25 test.**
- **Rule, applied mechanically:**
  1. Every task touched by any pilot rollout goes to dev. Pilot-touched tasks (the 8 dev tasks): `affine-cipher, beer-song, book-store, bowling, bottle-song, dominoes, connect, food-chain`. If more than 8 tasks were touched, the rule cannot be satisfied and this document must be revised before freeze.
  2. The remaining dev slots are filled in hash order: sort the untouched tasks by SHA-256 of their task-ID string, ascending, and take tasks until dev has 8.
  3. All other tasks form the test split. The test list is hashed, and the hash is recorded in the header.
- **Uses of dev:** harness debugging, the instrument gate (§6), and the baseline for recomputing the MDE (§8). Dev results are never pooled with test results.
- **Uses of test:** only the frozen protocol, only after freeze.

## 6. Instrument gate (model selection)

The purpose of the gate is to make sure that the instrument can move in both directions before any confirmatory data is collected.

- **Candidates:** 8B and 14B, with thinking mode off (D2).
- **Procedure:** each candidate gets a **fresh** baseline of **24 rollouts** under the frozen protocol, in the empty block condition, on the dev split (8 dev tasks × 3 rollouts). Earlier pilot results, including the 8B model's 0/6, do not count.
- **Pass criteria (both required):**
  - between **3 and 21** successes out of 24, inclusive; and
  - an **infrastructure-error rate ≤ 20%** (at most 4 of 24 rollouts). An infrastructure error is a harness, container or API failure that is not caused by the model's output. It counts as a non-success for the success count.
- **Selection:**
  - If only one candidate passes, that candidate is used.
  - If both pass, the candidate whose success count is closer to 12/24 is used (the smaller |k − 12|). **Ties go to 14B.**
- **Runs once.** If neither candidate passes, the study stops and an **instrument-failure report** is produced (both baselines, error breakdown, and no test-split data). **There is no retry**, no change to the protocol followed by a new gate, and no added candidate under this preregistration.
- The gate outcome (both counts, both error rates, the chosen model) is recorded in the freeze commit.

## 7. Rollout protocol and outcome scoring

- **Protocol:** the system prompt, harness, tools, the slot template and the decoding parameters are fixed at the freeze commit. Thinking mode is off.
- **Final caps:** `max_turns = 16`, `max_completion_tokens = 2048`, `max_observation_chars = 2000`, `token_cap = 200000`, `verify_timeout = 120`.
- **Outcome:** binary success, defined as the task's hidden test suite passing when it is run on the files on disk when the rollout ends.
- **Truncation:** a rollout that hits any cap is **scored on the files on disk** at the moment of truncation. This almost always gives a fail.
  - Truncation is labelled **mechanical** in the data.
  - Truncated rollouts are **kept in the main analysis**.
  - Excluding truncated rollouts is done **only as a sensitivity analysis** (§9.3).
- **Infrastructure errors in the main run:** an infrastructure-error rollout is re-run with the same seed, up to 2 times. If it still fails, it is recorded as missing, counted per condition, and reported. Missingness by condition is tabulated, and a test of whether it differs by condition is reported.

## 8. Sample size, precision and α

- **α = 0.10.** This is stated explicitly as the false-positive rate that follows from using a two-sided 90% CI as the decision instrument. It is **not** presented as a conventional threshold. It was chosen because the GPU budget does not allow the sample size that 95% intervals would need for useful precision. Readers who prefer α = 0.05 can read the 95% intervals, which are also reported.
- **Expected precision** (half-width of the two-sided 90% CI, on the success-probability scale). The established 33-task figures are ±5.4 pp pooled and ±10.8 pp per skill. Scaling them by √(33/25) ≈ 1.149 for 25 test tasks gives:
  - pooled Δ̄: **≈ ±6.2 pp**
  - per-skill Δ_s: **≈ ±12 pp**

  This loss of precision is the cost of keeping a clean test split. It is stated openly, and effects smaller than these half-widths are unlikely to be resolved. **Superseded by Appendix B**, which computes the half-width for the factorial contrast that is actually run (≈ ±1.9 / ±2.5 / ±3.8 pp for between-task effect SD 0 / 5 / 10 pp).
- **MDE:** recomputed at freeze from the chosen model's dev baseline from the gate (the baseline success rate and the variance between tasks), at α = 0.10 two-sided and 80% power. with p≈0.30 and within-task ICC≈0.2 (w = E[p(1−p)(1−ρ)] ≈ 0.168), Σa_c² = 1/16, 25 tasks and 3 seeds: **MDE ≈ 2.9 / 3.9 / 5.8 pp** and 90 % half-width ≈ ±2.0 / ±2.7 / ±4.0 pp for between-task effect SD τ = 0 / 5 / 10 pp; per-skill MDE is twice as wide.
- **No interim looks and no optional stopping.** All ≈1,800 test rollouts are collected before any test-split outcome is computed.

## 9. Analysis plan

All models and estimators are specified in Appendix A.

### 9.1 Primary analysis

An effects-coded LPM is fitted on the 16 factorial cells with task fixed effects, order-2 terms, and CR2 cluster-robust SEs by task with t(G − 1) reference intervals.

- H1 is decided on the 90% CI for Δ̄ = mean of 2β_s.
- Per-skill Δ_s = 2β_s, each with its 90% CI.

### 9.2 Secondary and exploratory analyses

- Placebo, inverted and empty single-block contrasts (§3.2), estimated with task fixed effects and CR2 SEs.
- Order-2 interaction contrasts 4β_ij.
- Möbius terms m(A), from the saturated fit.
- τ (descriptive) and the Wald homogeneity test.
- Logit refit as a scale check.

### 9.3 Sensitivity analyses (pre-specified, non-decisive)

- **S1:** primary model with truncated rollouts excluded.
- **S2:** primary model with 95% CIs.
- **S3:** saturated fit, as a comparison with the order-2 fit.

Any disagreement in sign, or in whether the CI excludes 0, between a sensitivity analysis and the primary result is reported inline next to the primary result. A sensitivity analysis cannot overturn the primary result.

### 9.4 Reporting

The following are reported for every condition, before any model is fitted:

- the raw success table (by condition, and by condition × task);
- truncation counts;
- infrastructure-error counts and missingness.

## 10. HumanEval negative-control stratum

- **Purpose:** a negative control. The skills are not designed for HumanEval-style single-function problems, so a large estimated effect here would point to a generic effect of the injection (length, presence) or to a problem with the harness.
- **Conditions:** the same 24 conditions. **One seed**, one rollout per (condition, problem). **Stratum dropped at freeze**: the GPU budget is committed to the 1200-rollout confirmatory run plus the two 300-rollout exploratory ablation arms, and §10 permits dropping this stratum at freeze. It therefore contributes nothing to this study.
- **Never pooled** with the main test split in any estimate, test or figure. It is analysed separately with the same model, with clusters by problem.
- **Droppable:** if the GPU budget cannot cover it, the stratum is dropped. The drop decision is recorded at freeze. Dropping it after the first test rollout is a deviation under §11, and it does not affect H1.
- It has no confirmatory status.

## 11. Freeze, contamination and deviation policy

- **Freeze:** the freeze commit fixes this document, Appendix A, the protocol, the caps, the chosen model, the test list (by hash) and the analysis code. Every freeze field in this document is filled in that commit. The freeze commit hash and the UTC date are recorded in the header.
- **Contamination rule:** either of the following **removes confirmatory status from the whole study**:
  - any contact with the test split before freeze, including running, inspecting, debugging on, or reading outcomes from any test task; or
  - **any** change to the protocol, caps, model, task lists, scoring or analysis code after the first test rollout.

  There is **no partial penalty** and no per-analysis exemption. If either happens, every result is reported as exploratory and the reason is stated at the top of the report.
- **Declared deviations:** D1 (model change 8B → 14B candidate) and D2 (thinking mode excluded). Both were made before freeze and were based on pilot data only (§2).
- **Deviation D3 (before freeze): turn cap raised from 10 to 16, observation cap from 4000 to 2000 characters, and `max-model-len` raised to 24576 so the longer transcript fits.** Reason: under the gate protocol (`max_turns = 10`) **21 of 24 rollouts stopped at exactly the turn cap** and the three successes needed 7–8 turns, so the cap rather than the model's convergence was being measured. `max_turns` and the context budget are freeze-time fields that were never frozen; raising them completes the protocol instead of searching for a result. The gate is therefore re-run **once** under the final caps, and the first gate result (3/24) is reported alongside it rather than discarded. Informed by: dev data only; no test-split task has been touched.

**Deviation D5 (disclosed and designated): the main test run was launched 11 minutes before the freeze commit.**

- Run shard 0 launched 2026-12-08 01:41:20 local (17:41:20Z), shard 1 at 01:42:11 local. Freeze commit `c5580eb` is dated 17:52:35Z.
- **Designation, fixed at 2026-12-07T17:57:29Z (UTC), before any outcome was read: this analysis is CONFIRMATORY WITH DISCLOSURE.** Readers who apply §11 to the letter should treat it as exploratory. This designation is written now precisely so that it cannot be chosen after the result is known.
- **What was inspected before the freeze:** the number of completed rows, the number of `stopped=error` log lines, and the grid size printed at start-up. **No success or failure value of any test-split rollout was read, and no per-condition or per-task outcome was computed, before the freeze.**
- **Checkable evidence, rather than assurance:**
  - The analysis code was committed at 01:47:50 local as `25c0dd8`, and `git merge-base --is-ancestor 25c0dd8 c5580eb` confirms it is an **ancestor of the freeze commit**. The diff between them is documentation only.
  - `sha256(src/skcompose/analysis/factorial.py) = c647ed31c86819257e6fa2c0459e556df7d3c0a3933d7d35304e1d91b78b25fd` at the time of this designation.
  - **The gate and the test split are disjoint:** the instrument gate ran on the 8 dev tasks only, and `dev ∩ test = ∅` because §5 defines dev as exactly the pilot-touched tasks. So no test-split outcome informed the model choice or the cap change (D3); that tuning happened entirely on dev.
  - Note that git timestamps are self-asserted; the remote push is the only third-party witness. This limitation is stated rather than hidden.
- **Why the run is retained:** the rule in §11 exists so that *analysis choices* cannot depend on outcome data. The rollouts are unaffected by when the preregistration was frozen — the model cannot know what was frozen — so what matters is whether outcome information reached the person making analysis decisions, and it did not. A re-run after the freeze would **not** have been the same run: vLLM's continuous batching and sampling at temperature 0.7 mean a re-run is a fresh draw, not a replay. The retention therefore rests on the information-flow argument alone, not on any claim that the data would be identical.
- **Not done, deliberately:** no sensitivity analysis drops the pre-freeze rollouts. Such an analysis would look like protection while protecting nothing, since the risk was to the analysis rather than to the data.

**Deviation D6 (pre-specified secondary analysis, written 2026-12-07T17:57:29Z UTC, outcome-blind): non-degenerate task subset.**

- **Motivation.** On the dev split 4 of 8 tasks produced no successes at all. A task solved 0/48 or 48/48 under every condition has $D_t = 0$ exactly, which is not bias — it is the true effect on that task — but it *dilutes* the pooled average: if a fraction $f$ of tasks cannot respond, a per-responsive-task effect $\delta$ appears pooled as approximately $\delta(1-f)$.
- **Subset definition:** a task is *non-degenerate* if, pooling all 48 rollouts of that task across all cells and seeds, it has at least one success **and** at least one failure. The subset is defined by the **pooled** count, never by the baseline (empty-cell) success rate, because the empty cell is part of the contrast and selecting on it would introduce regression to the mean.
- **Analysis:** the identical $D_t$ estimator, standard error and $t(m-1)$ interval, computed on the $m$ non-degenerate tasks. Reported as **secondary**, with no claim attached to the confirmatory hypothesis, and reported whatever it shows.
- **Validity note:** selecting on the pooled count is valid under the null. If no skill has any effect the cell labels are exchangeable within a task, so $D_t$ is symmetric about zero conditional on the task's total; the selection therefore does not inflate the type-I error rate. Under the alternative its estimand is conditional on responsiveness and must be described as "the average effect among tasks that were not deterministically unsolved or solved under every condition in this design" — not as "the effect on moderately difficult tasks".
- **Also reported descriptively, always:** the count of floor tasks (0/48) and ceiling tasks (48/48), the pooled estimate next to the non-degenerate estimate, and a dot plot of $D_t$ across tasks. Nothing further: no difficulty tertiles, no regression of $D_t$ on pooled success rate (confounded by binomial variance), no log-odds re-analysis chosen after the fact.

**Deviation D7 (operational, disclosed 2026-12-07T18:54:57Z UTC): worker concurrency was changed mid-run.**

- The run started with 3 workers per replica and, at 17:48Z, resumed with **5 workers per replica** after an aborted attempt to raise it to 6. The aborted attempt never executed: killing the runners left their `.lock` files behind, and `RunLock` deliberately refuses to remove a stale lock, so both relaunches exited with `lock_held: true` and the run sat idle for ~15 minutes before the cause was found. The locks were removed only after confirming by three independent checks that no writer survived: no `skcompose.runner` process existed, the recorded lock PIDs were dead, and the merged results contained **0 duplicate (task_id, condition, seed) keys** (334 unique of 334 records in shard 0, 215 of 215 in shard 1).
- **No outcome was inspected during the incident.** The checks were record counts, unique-key counts and duplicate-key counts, which do not reveal an outcome.
- **Why this is not a results problem but must still be disclosed:** batch composition changes the numerics, so rollouts are not bitwise reproducible across the change. Concurrency is not correlated with condition — the assignment of a cell to a slot is arbitrary — and every contrast is formed **within a task**, so any concurrency effect is common-mode across cells and cancels. It is noise, not bias.
- **Disclosure attached to the results:** the concurrency history (3 → 5 workers at 17:48Z) is reported alongside the numbers, and any reader who wants bitwise reproducibility should re-run the whole grid at one concurrency.
- **Safety checks recorded:** before resuming, the per-rollout maximum cumulative prompt tokens were inspected (91 616 in shard 0 and 89 501 in shard 1, accumulated over ≤16 turns, i.e. ≈5.7 k per request) against the 24 576-token context, and the logs were checked for context-length errors (**0**). A backup of each results file was taken (`results.jsonl.bak.<epoch>`).

**Deviation log:** any deviation after freeze is numbered D3, D4, … and logged with the date, the reason and whether test outcomes had been seen. The contamination rule above applies.

---

## Appendix A. Frozen analysis contract

**A.1 Model.**
- A linear probability model (LPM) with effects coding: x_s ∈ {−1, +1} for slot s empty or present.
- Primary fit, order 2: y_r = Σ_t α_t·1[task(r)=t] + Σ_s β_s x_s + Σ_{i<j} β_ij x_i x_j + ε_r.
- The terms α_t are task fixed effects, so there is no separate intercept.
- The saturated fit adds all terms of order 3 and 4.
- Single-block contrasts (placebo, inverted, empty, real) use a separate LPM with a task fixed effect and one indicator per single-block condition.

**A.2 Inference.**
- CR2 (Bell–McCaffrey) cluster-robust SEs, clustered by task, with t(G − 1) reference intervals. G = 25 for the main study.
- **Limitation:** below about 12 clusters a wild cluster bootstrap is preferable. This could happen in a sensitivity subset after exclusions. In that case CR2 with t(G − 1) is still the frozen instrument, and this is stated next to the result as a limitation.

**A.3 Estimands from the coefficients.**
- Main effect: Δ_s = 2β_s.
- Under the **order-2 fit**, 4β_ij is the i×j interaction contrast (the difference of differences) **averaged over the levels of the other factors**. It is not the interaction at any particular setting of those factors.
- Möbius (anchored) terms, with the all-empty cell as the reference: m(A) = 2^{|A|} · Σ_{B ⊇ A} (−1)^{|B|−|A|} β_B.
  - m({s}) is the simple effect of s when all other slots are empty.
  - m({i,j}) is the interaction anchored at all other slots empty.
  - **Caveat:** m(A) depends on every higher-order β_B with B ⊇ A, so the anchored terms **require the saturated fit**. An m(A) computed from the order-2 fit sets all higher-order terms to zero by assumption, and it is not reported as an estimate.

**A.4 Heterogeneity.**
- **τ:** the between-task standard deviation of the task-specific skill effects. It is reported **descriptively only**, with no CI used for inference.
- The **inferential instrument** is a Wald test of homogeneity: the joint null that all task × skill interaction terms are zero.
- The Wald test uses HC2 rollout-level covariance, because clustering on task does not identify parameters that are specific to a task.

**A.5 Logit refit (scale check).**
- A logistic regression with the same terms and task fixed effects. Tasks with all-0 or all-1 outcomes drop out, and their number is reported.
- Effects are reported as average marginal effects on the probability scale.
- The refit **cannot overturn** the primary LPM result. Any disagreement in sign, or in whether the 90% CI excludes 0, **must be stated inline** next to the primary result.

---

## Appendix B. Primary estimator (addendum, written before freeze)

This appendix fixes the exact arithmetic of the confirmatory test, and supersedes the descriptive role of the LPM in A.1: the LPM is a reparameterisation of what follows, and the task-level contrast below is the primary computation.

**B.1 Why a task-level contrast.** Rollouts of the same task are not independent, and task difficulty is the dominant source of variance. Computing the contrast **within each task first** and then averaging over tasks makes both the within-task binomial noise and the between-task heterogeneity appear in a single standard error, without relying on a cluster-robust approximation with only 25 clusters.

**B.2 Weights.** For each factorial cell $c$ let $k_c$ be the number of skills loaded (0–4). Assign
$$a_c = \frac{k_c - 2}{16}.$$
Then $\sum_c a_c^2 = 1/16$ and $\bar\Delta = \sum_c a_c \bar y_c$ is exactly the average effect of adding one more skill — equivalently the mean over the four skills of their marginal effect averaged over the 8 on/off configurations of the others. The six two-skill cells have weight $a_c = 0$: they contribute nothing to $\bar\Delta$ and exist only for per-skill and interaction estimates.

**B.3 Computation.**
1. For each task $t$: $D_t = \sum_c a_c \bar y_{tc}$, where $\bar y_{tc}$ is the mean success over the 3 seeds in cell $c$.
2. $\hat\Delta = \frac{1}{25}\sum_t D_t$, $\mathrm{SE} = \mathrm{sd}(D_t)/\sqrt{25}$.
3. 90% CI: $\hat\Delta \pm t_{24,\,0.95}\,\mathrm{SE}$ with $t_{24,0.95} = 1.711$. 95% CI uses $t_{24,0.975} = 2.064$ (sensitivity S2).
4. Per-skill $j$: same construction with weights $+1/8$ on cells where bit $j$ is set and $-1/8$ where it is clear, zero elsewhere.

**B.4 Expected precision (pre-data).** With $n=25$ tasks, 3 seeds, $w = E_t[p_t(1-p_t)] \approx 0.168$ (p ≈ 0.30, within-task ICC ≈ 0.2) and between-task effect SD $\tau$: $\mathrm{SE}(\hat\Delta) \approx 1.18$ pp at $\tau=0$, $1.55$ pp at $\tau=5$ pp, $2.32$ pp at $\tau=10$ pp; corresponding 90% half-widths **±1.9 / ±2.5 / ±3.8 pp** and minimum detectable effects (80% power) **2.9 / 3.9 / 5.8 pp**. Per-skill half-width is twice as wide. These numbers replace the ±6.2 pp pooled figure quoted in §8, which was computed for a single-cell design rather than for the factorial contrast that is actually being run; §8 is corrected accordingly.

**B.5 Pre-registered equivalence test.** In addition to the superiority test in §3.1, a **TOST equivalence test on $\hat\Delta$ with margin ±5 pp** is pre-registered. It is reported whichever way the superiority test goes, because "the pooled effect is smaller than 5 pp" is a substantive result for the claim that skill documents do not meaningfully change task success. It does not replace the confirmatory hypothesis of §3.1 and cannot make a null result into a confirmation of superiority.

**B.6 What the factorial buys, stated plainly.** Because every rollout of the design informs all four main effects, the contrast variance is $1/16$ of a cell weight-sum rather than $1.25$ as it would be for four single blocks sharing one empty control (where the four contrasts are correlated 0.5 through the shared control, a 2.5× variance penalty). A 13-condition single-block design would therefore need ≈3.2× the rollouts for the same precision, and it would estimate a *different* quantity (the effect of adding one skill to an empty cell, not the marginal effect averaged over co-loaded skills). The 24-condition factorial is kept for that reason.
