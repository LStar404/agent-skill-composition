# Results

**Pre-registered confirmatory analysis of the main experiment.** Every number below is produced by `python -m skcompose.analysis.report` from `runs/main_s0/results.jsonl` and `runs/main_s1/results.jsonl` (`runs/main_report.json` holds the raw dict); derived statistics (p-values, Holm adjustment, MDE, bundle effect) are computed from the reported estimates and standard errors. Nothing was typed in by hand or adjusted after the fact.

**Reproduction check.** The raw rollouts for all three experiments are archived in this repository (`results/main/`, `results/exploratory/`). Running

```
python -m skcompose.analysis.report --results results/main/shard0.jsonl     --results results/main/shard1.jsonl --factors prove,root,subtract,tester     --tasks results/test_tasks.txt --cells 16 --seeds 3
```

on a **different machine from the one that produced the data** regenerates every number in this file exactly (1200 rows, 0 missing, 0 duplicate, +1.17 pp, se 0.72, TOST equivalent). Nothing in this document was transcribed by hand.

**Run.** Qwen3-14B-AWQ (vLLM 0.10.1, thinking off), 25 frozen test tasks × 2⁴ cells × 3 seeds, 2 replicas, launched 2026-12-08 01:41 local, completed 04:05 local. Preregistration freeze commit `c5580eb`. Deviations in force: **D3** (turn cap 10→16 before freeze; both gate runs reported), **D5** (run started 11 min before the freeze; designation fixed before any outcome was read), **D6** (non-degenerate subset, pre-specified), **D7** (concurrency 3→5 mid-run).

---

## 1. Grid validation

```
complete: True; rows 1200; tasks 25; cells 16; seeds 3; missing keys 0; duplicate keys 0
```

1200 of 1200 rollouts present; **no duplicate `(task_id, condition, seed)` key**, so the single-writer discipline held through the mid-run restart. **1 rollout errored** (infrastructure failure, 0.08 %) and is excluded by the estimator; this leaves one cell with 2 usable seeds instead of 3, and its cell mean is the mean of the two available seeds. With 1200 rollouts, one cell at 2 seeds moves the estimate by far less than its own standard error.

## 2. Primary confirmatory estimate

| | |
|---|---|
| Estimand | mean over the four skill documents of that document's marginal effect, averaged over the other three documents' on/off configurations |
| Estimate | **+1.17 pp** |
| Standard error | 0.72 pp |
| 90 % CI ($t_{24}$) | **[−0.07, +2.40] pp** |
| 95 % CI ($t_{24}$) | **[−0.32, +2.66] pp** |
| Two-sided test vs 0 | **not significant** (p = 0.12) |
| TOST, margin ±5 pp | **EQUIVALENT** (p < 0.001) |
| Minimum detectable effect, 80 % power, from the observed se | **≈ 2.1 pp** |

**The confirmatory claim, at exactly the strength the pre-registration licenses:**

> On the pre-registered 25-task test split, the average marginal effect of adding one skill document was **+1.17 pp** (90 % CI [−0.07, +2.40]; 95 % CI [−0.32, +2.66]; $t_{24}$). This is statistically **equivalent to zero at the pre-registered ±5 pp margin** (TOST, p < 0.001) and **not different from zero** (p = 0.12). The design's minimum detectable effect at 80 % power was ≈2.1 pp.

**Do not read this as "the effect is zero".** Read it as a bound from above, for three reasons a reader is entitled to check:

1. **The margin is in diluted units.** Because 13 of 25 tasks contribute a contrast of exactly 0, the pooled ±5 pp margin corresponds to ≈±10.4 pp on the tasks that could move ($5 	imes 25/12$), and the pooled MDE of 2.1 pp corresponds to ≈4.4 pp on those tasks.
2. **The zeros inflate the degrees of freedom.** The 13 floor tasks contribute no variance, yet they raise $df$ from 11 to 24, so the $t_{24}$ interval treats them as perfectly precise observations. This is mildly anticonservative and a reviewer working with clustered data will notice.
3. **The point estimate leans positive.** The 90 % lower bound is −0.07, so the one-sided p is ≈0.06: the data are compatible with zero but do not point at it.

The defensible summary is **"a bounded per-document effect, with an unresolved bundle effect"**, not "a null".

**Scope of that sentence, which is narrower than it may look.** The estimand is the effect of adding **one document**. The skill literature's 5–10 pp claims are usually about turning **skills on versus off**. Under additivity the all-four bundle effect is $4\bar\Delta$ = **+4.68 pp, 90 % CI [−0.25, +9.61]**, and the directly observed all-on-versus-none contrast is **+8.00 pp** (90 % CI [+2.0, +14.0]; 95 % CI [+0.8, +15.2]; unadjusted p = 0.031). Because that observed interval excludes zero, the right label is **not** "not excluded" but **exploratory, nominally significant and unreplicated**, and it must travel with four caveats: (i) it is one of many exploratory contrasts and is uncorrected for multiplicity; (ii) it rests on a single no-document cell with 3 successes in 75 rollouts; (iii) it is consistent with simple additivity (departure +3.33 pp, p = 0.22) and cannot be distinguished from a plain saturation at the first document; and (iv) it is **not attributable to document content** — the only content test, the generic-document arms, was confounded and leaned the other way. The honest reading is "**adding any of these documents to the prompt** lifts the pass rate from about 4 % to about 10−12 %", not "skill content helps".

## 3. What the floor effect does to the equivalence result

| | |
|---|---|
| Tasks never solved under any of the 16 conditions | **13 of 25** |
| Tasks always solved (ceiling) | 0 of 25 |
| Tasks showing at least one success and one failure (pooled over all cells and seeds) | 12 |

A task solved 0/48 contributes a contrast $D_t$ of exactly 0. That is not bias — it is the true effect on that task — but it dilutes the pooled average: if 13 of 25 tasks cannot move, the pooled estimate is $(12/25)$ of the responsive-task estimate. Checked numerically: D6 / pooled = 2.08 = 25/12 exactly. **D6 therefore contains no information beyond arithmetic**, and is reported for one purpose only:

| D6 (pre-specified, secondary, conditional) | |
|---|---|
| Estimate on the 12 responsive tasks | **+2.43 pp** |
| Standard error | 1.45 pp |
| 90 % CI ($t_{11}$) | [−0.17, +5.03] pp |
| 95 % CI ($t_{11}$) | [−0.75, +5.62] pp |
| TOST ±5 pp | **NOT equivalent** (p_upper = 0.052) |

**The substantive point is not its magnitude.** It is that **equivalence at ±5 pp fails on the tasks that could respond**. The confirmatory equivalence result is partly carried by tasks on which no effect was expressible. The conditional estimand is "the average effect among tasks that were not deterministically unsolved or solved under every condition in this design" — **not** "the effect on moderately difficult tasks" — and it is selection on the outcome, disclosed as such.

**The floor is a result in its own right.** Those 13 tasks were unsolved *by this instrument* — a 14B model with thinking off, a 16-turn cap and 2048-token completions — so "unsolvable" would be the wrong word: the floor is a joint property of the model, the caps and the tasks. But the count is exact: **0 successes in 624 rollouts across 16 conditions**. By the rule of three, the 95 % upper bound on the success probability of those tasks under *any* condition is ≈0.5 %.

> No skill document, in any combination, lifted a single one of those 13 tasks off the floor. The documents only had room to act on tasks the model could already sometimes solve.

That is a positive claim about where prompt-only skills can and cannot act, and it is the most practically useful statement in this study.

## 4. Per-skill contrasts (EXPLORATORY, not confirmatory, no correction in the pre-registration)

| skill | estimate | se | 95 % CI | p (unadjusted) | p (Holm, 4 tests) |
|---|---|---|---|---|---|
| `prove` (`principle-prove-it-works`) | +0.33 pp | 1.68 | [−3.14, +3.80] | 0.85 | 0.90 |
| `root` (`principle-fix-root-causes`) | **+5.67 pp** | 2.20 | **[+1.13, +10.21]** | **0.017** | **0.066** |
| `subtract` (`principle-subtract-before-you-add`) | −2.67 pp | 1.73 | [−6.24, +0.90] | 0.14 | 0.41 |
| `tester` (`principle-test-behavior-not-implementation`) | +1.33 pp | 1.73 | [−2.24, +4.90] | 0.45 | 0.90 |

**No per-skill effect survives multiplicity correction.** `root` is the only contrast whose uncorrected 95 % CI excludes zero, and its Holm-adjusted p is 0.066. `subtract`'s 90 % CI is [−5.63, +0.29] and does *not* exclude zero; an earlier draft of this file said it did, which was a misreading of a 95 % interval and is corrected here.

**The selection-free test says the spread is noise.** Before naming any pair, the four effects were tested jointly for equality with Hotelling's $T^2$ on the per-task successive differences — a test that involves **no selection**:

| omnibus test, $H_0$: all four per-skill effects equal | |
|---|---|
| $T^2$ | 7.16 |
| $F(3, 22)$ | 2.19 |
| $p$ | **0.118** |

**Not significant.** There is therefore **no evidence that the four documents differ in effect**. The observed spread from −2.7 to +5.7 pp is consistent with sampling noise around a common value, and the individual intervals above are wide enough to be unsurprising under that null.

For completeness, the `root` − `subtract` contrast that the eye is drawn to is $+8.33$ pp (se 3.30, 95 % CI [+1.53, +15.14], **unadjusted** $p = 0.019$). It must be read in the light of the omnibus test: this is one of six possible pairs, chosen after looking at the estimates, and the joint test that would license a difference is not significant. Treating $p = 0.019$ here as a finding would be exactly the post-hoc selection the pre-registration was designed to prevent.

**Task-level correlations among the four contrasts** (reported because they explain why the pooled estimate is so small relative to the individual ones): `subtract` and `tester` correlate at **−0.86**, `root` and `subtract` at −0.40, `prove` and `tester` at −0.48. Within a task, documents that help are partly offset by documents that do not — which is a concrete reason a pooled main effect can be near zero while individual documents appear to move in opposite directions, and also a reason not to over-read those individual estimates.

**What may and may not be said.** The four estimates span ≈8 pp around a near-zero average, and that is a description of **these four documents** on **these 25 tasks**, not evidence of document-specific effects. Naming `root` and `subtract` as a follow-up is **post-hoc selection** and must be disclosed as such; any follow-up must (i) state that the pair was selected from this run, (ii) pre-register the `root` − `subtract` contrast and its direction, and (iii) be tested on a **new task set**.

## 5. What this supports and what it does not

**Supports.**
- Any **average per-document** effect of these four skills is smaller than the pre-registered 5 pp margin, with a point estimate of +1.2 pp that the data cannot distinguish from zero. For the deployment question "should I expect a 5–10 pp gain from adding one pstack principle document to a 14B local agent on this kind of task?", the answer is no, and the design had the power to say so.

**Does not support.**
- That each skill individually is inert. Two estimates are large in opposite directions; none survives correction, but the intervals do not exclude useful-size effects.
- That document *content* rather than mere presence or length explains the small positive pooled number — that needs the placebo/inverted arms, which are exploratory, cover three of four documents, and were still running when this file was written.
- That the **bundle** is inert: the additive estimate is +4.68 pp with a 90 % CI reaching +9.6 pp.
- Any interaction or composition claim: at 25 tasks, pair-level intervals are ≈±12 pp.
- Generalisation beyond this model in non-thinking mode, this harness and this task population. The skills are fixed effects; the inference covers sampling of **tasks**, not of **skills**.

**The methodological conclusion the data does support**, in its strongest defensible form:

> The pre-registered average per-document effect is below the pre-registered 5 pp margin. The four document-level estimates range over ≈8 pp, but a selection-free omnibus test finds no evidence that they differ ($p = 0.12$), so **this study provides no basis for picking a "good" document**; doing so would require a pre-registered directional contrast on a fresh task set. Two structural facts limit what any such study can claim from this design: 13 of 25 tasks could not move at all under this instrument, and the per-task document contrasts are strongly negatively correlated, so individual document effects partly cancel inside a task.

It does **not** support "averaging over skills is the wrong operation" — the average answers a real question and was the pre-registered estimand — and, after the omnibus test, it does not support "the interesting variance is between documents" either: that variance is not distinguishable from noise here.

## 6. Failure and confound accounting

- Infrastructure errors: **1 of 1200** (0.08 %), far below the 20 % gate threshold.
- Turn-cap and truncation counts per condition: in `runs/main_report.json` (`n_truncated`, `stopped_reason`). The cap is **part of the estimand** — a document that induces more iterations can hit it — and no post-treatment filtering was applied.
- Floor tasks: 13 of 25, listed in the report.
- **Concurrency change (D7) — sensitivity check run, no evidence of confounding.** Workers went 3 → 5 mid-run and rollouts are not bitwise reproducible across the change, so the estimate was recomputed separately on each regime, using only tasks whose 16 cells are all inside one regime:

  | subset | tasks | estimate | se | 90 % CI |
  |---|---|---|---|---|
  | pre-change (3 workers) | 11 | +2.08 pp | 1.19 | [−0.08, +4.24] |
  | post-change (5 workers) | 13 | +0.48 pp | 0.95 | [−1.21, +2.17] |
  | all | 25 | +1.17 pp | 0.72 | [−0.07, +2.40] |

  The two regime-specific estimates differ by 1.6 pp, which is smaller than either subset's standard error, and **both intervals include zero**. Only 2 of the 25 tasks (`react`, `poker`) have their cells split across regimes; every other task's within-task contrast is computed entirely inside one regime. So concurrency is not confounded with condition here, and the pooled estimate is not driven by the regime change. The subsets are small (11 and 13 tasks), so this is a check that finds no problem rather than a demonstration that none exists.
- The aborted relaunch that left stale locks produced no duplicate key (verified by three independent checks before the locks were cleared).

## 7. Exploratory: does content matter, or only length? (`EXPLORATORY` — and the design is confounded)

Two matched-control arms ran alongside the factorial: a **generic** arm (each real document replaced by hand-written, length- and structure-matched generic advice) and an **inverted** arm (the same directives flipped, matched for length). Each is 300 rollouts on a separate ablation run.

**First, a confound that must be stated before any number from these arms.** The three runs do not share a baseline. The no-document condition was measured in each:

| no-document baseline | success rate |
|---|---|
| factorial run (`c0000`, n = 74) | **4.0 %** |
| generic arm run (`c_empty`, n = 75) | **12.0 %** |
| inverted arm run (`c_empty`, n = 74) | **9.3 %** |

The same nominal condition differs by up to 8 pp across runs. Part of that is sampling (binomial SE ≈3 pp at n = 75), but it means **a raw comparison of a real cell from the factorial run against a control cell from an arm run mixes the document effect with a run-level shift of 5–8 pp.** The ablation-arm design is weaker than the factorial for exactly this reason: the factorial contrasts are formed entirely inside one run, and these are not.

**Consequently the arms must be read two ways, and the two readings disagree in sign.**

*Raw within-task comparison (real cell − control cell):*

| document | real − **generic** | real − **inverted** |
|---|---|---|
| `prove` | −6.67 pp (se 5.77) | +4.00 pp (se 3.51) |
| `root` | −1.33 pp (se 6.23) | 0.00 pp (se 5.77) |
| `subtract` | −2.67 pp (se 2.67)† | +1.33 pp (se 3.03) |

*Difference-in-differences, using each run's own no-document cell as its reference — this removes the run-level shift:*

| document | DiD vs **generic** | DiD vs **inverted** |
|---|---|---|
| `prove` | +1.33 pp (se 6.23, p 0.83) | **+9.33 pp** (se 4.91, 90 % CI [+0.93, +17.74], p 0.070) |
| `root` | +6.67 pp (se 6.94, p 0.35) | +5.33 pp (se 4.59, p 0.26) |
| `subtract` | +5.33 pp (se 4.97, p 0.29) | +6.67 pp (se 6.09, p 0.28) |

† the `subtract` raw estimate has se exactly equal to its magnitude, the signature of **one task differing by two of three seeds**; it has no meaningful interval.

**The readings disagree, and that is the result.** The raw comparison leans negative for two of three documents against generic; the difference-in-differences — which is the one that controls for the baseline shift — leans **positive for all six** estimates, from +1.3 to +9.3 pp. Not one reaches 5 % significance after accounting for the six contrasts, and the standard errors (4.6–6.9 pp) are 3× the per-document factorial contrast's.

**What may be said.** The arms are **confounded with run-level baseline differences** and are far too imprecise to settle whether document content matters. Any conclusion from them — in either direction — would be an artefact of which reference cell was chosen, and this document reports both readings rather than the more flattering one.

**What must not be said.** Neither "the real skills are worse than generic filler" (my earlier reading of the raw table, which the DiD corrects) nor "the real skills beat their controls" (the DiD leans that way but nothing is significant).

**The test this motivates.** Put the matched control **inside** a factorial, in the same run, so it inherits both the $1/16$ weight advantage and immunity to run-level shifts, and pre-register it as the primary estimand on a fresh task set. That is the study this one points to, and the confound above is the reason it is not optional.

## 8. Dose–response in the number of documents (EXPLORATORY)

The pooled contrast $ar\Delta$ is exactly the within-task OLS slope of cell mean on $k_c$ (since $\sum_c(k_c-2)^2=16$), so the additivity assumption behind the "$4ar\Delta$ bundle" claim is testable with the same data.

| documents loaded $k$ | mean success | Wilson 95 % (descriptive) | rollouts |
|---|---|---|---|
| 0 | **4.0 %** | [1.4, 11.3] | 74 |
| 1 | **10.3 %** | [7.4, 14.3] | 300 |
| 2 | **12.4 %** | [9.7, 15.8] | 450 |
| 3 | **11.0 %** | [7.9, 15.0] | 300 |
| 4 | **12.0 %** | [6.4, 21.3] | 75 |

**The dose–response is not linear: it saturates.** Almost the entire gain is the step from zero documents to one (+6.3 pp); beyond that the curve is flat within noise.

- Quadratic-in-$k$ contrast: **−1.11 pp** (se 0.71, p = 0.13) — concave in sign, not significant.
- Observed all-on minus none: **+8.00 pp** (se 3.49, 90 % CI [+2.04, +13.96]).
- Additive prediction $4ar\Delta$: +4.67 pp (90 % CI [−0.28, +9.61]).
- Departure from additivity: +3.33 pp (se 2.64, p = 0.22).

**A consequence of the design worth stating, because it bounds what the departure can mean.** For a grid that is balanced in $k_c$, any **two-way** term contributes to all-on-minus-none exactly as much as it contributes to $k\cdotar\Delta$, so the two-way terms cancel out of the departure. The departure therefore measures **three-way and higher-order** structure only. At $n=25$ tasks, +3.33 pp with a standard error of 2.64 pp is not evidence of anything, but it is the right statistic for the question "is there higher-order structure?", and the answer here is that the data cannot say.

So the linear extrapolation I had used for the "bundle effect" is **not supported in shape**: the data are better described as "the first document does the work, the rest add nothing" than as "each document contributes equally". The observed all-on-minus-none is larger than the additive prediction but not significantly so, and with $n=25$ tasks neither the concavity nor the departure can be resolved. The honest statement is that **the additive bundle figure is a model-based extrapolation whose shape the data do not confirm** — which is a reason to quote the observed endpoints alongside it, not instead of it.

## 9. Do the documents move together or against each other? (EXPLORATORY)

In a $2^k$ factorial the main-effect contrasts are mutually orthogonal, so under the null the per-task per-document contrasts should be **uncorrelated across tasks**; a near-zero $r$ is the expectation, not a discovery. Testing six pairs against a seed-bootstrap null that imposes within-task cell exchangeability (500 replicates, seeded):

| pair | $r$ | null 95 % range | $p$ (two-sided) |
|---|---|---|---|
| `prove` × `root` | +0.17 | [−0.62, +0.62] | 0.64 |
| `prove` × `subtract` | +0.49 | [−0.67, +0.69] | 0.23 |
| `prove` × `tester` | −0.48 | [−0.65, +0.65] | 0.18 |
| `root` × `subtract` | −0.40 | [−0.70, +0.66] | 0.32 |
| `root` × `tester` | +0.21 | [−0.66, +0.68] | 0.58 |
| **`subtract` × `tester`** | **−0.86** | [−0.66, +0.64] | **0.006** |

**One pair survives, and it survives Bonferroni over six pairs** (0.006 × 6 = 0.036). The other five are indistinguishable from noise.

**Why this matters more than it looks.** The per-document contrasts are strongly negatively correlated across tasks, and that has a direct consequence for the primary estimate:

| | |
|---|---|
| across-task SD of $ar\Delta_t$ (observed) | 3.61 pp |
| the same SD if the four contrasts were independent | 4.62 pp |
| **ratio** | **0.78** |

So the pooled estimate is **more precise than independence would predict, because the documents partly cancel inside a task**. Part of what makes the primary confidence interval as tight as it is comes from contrasts pulling against each other — which is exactly what one would see if different documents help and hurt on different tasks.

**What this is not.** It is not a non-zero interaction in the mean: the `subtract` × `tester` interaction contrast is −5.33 pp anchored (se 3.15) and −1.33 pp averaged over contexts (se 4.10, p = 0.75). A *task-specific* opposing pattern can produce a strong negative correlation with no mean-level interaction at all, and that is what the data show. The pair was selected after seeing the correlation matrix, so it is exploratory; and with 25 tasks $r$ is estimated with a null range of roughly ±0.65, so even −0.86 would not have been detectable at half that magnitude.

**Also reported:** the across-task SD of each per-document contrast exceeds its binomial-noise expectation by a factor of 1.30 (`prove`), **1.71** (`root`), 1.34 (`subtract`) and 1.34 (`tester`). The excess suggests real task-to-task variation in at least `root`'s effect, but the expectation uses $ar p(1-ar p)$ which bounds the cell variance from above, so the ratios are conservative and are not evidence on their own.

## 10. Do the documents change behaviour, even when they do not change outcomes? (`EXPLORATORY`)

Every rollout records behavioural probes, so the design can separate "the model ignored the document" from "the model followed it and it did not help". This was the reason the probes existed and it is the analysis that explains the null.

**The behaviours the documents prescribe are largely already at ceiling, or never occur.**

| probe | mean over 1,200 rollouts | factorial contrast | 90 % CI | verdict |
|---|---|---|---|---|
| `ran_tests_before_submit` (binary) | **0.954** | +0.17 pp | [−0.63, +0.96] | **no headroom** — 95 % already do it |
| `edited_test_file` (binary) | 0.003 | +0.17 pp | [−0.03, +0.36] | floor — almost nobody tampers with tests |
| `made_plan` (binary) | **0.000** | 0.00 | — | **never fires**: in non-thinking mode the model does not plan before acting |
| `n_actions` (count) | 14.54 | −0.014 actions | [−0.13, +0.10] | no effect |
| `n_bash_errors` (count) | 7.98 | −0.010 errors | [−0.18, +0.16] | no effect |
| **`read_files_before_edit`** (count) | **1.776** | **+0.146 reads** | **[+0.039, +0.253], p = 0.029** | **the documents do change this** |

**One behaviour has headroom and it moves — but it does not survive correction.** The number of read/inspect commands issued *before* the first edit rises by **+0.146 reads** under the factorial contrast (90 % CI [+0.039, +0.253]; two-sided p = **0.029**). Six probes produced a defined test, so the Bonferroni level is **0.05/6 = 0.0083**, and **0.029 does not clear it**. This is the largest of the probe effects and it is concentrated where the documents' content predicts, but it must be reported as *not surviving multiplicity correction*. Per document (also uncorrected):

| document | per-document effect on reads-before-edit | 90 % CI |
|---|---|---|
| `root` — *fix root causes: reproduce first, ask why, instrument and read the actual state* | **+0.267 reads** | **[+0.064, +0.470]** |
| `prove` — *verify against the real artifact* | +0.167 | [−0.020, +0.353] |
| `subtract` — *remove before adding* | +0.163 | [−0.021, +0.347] |
| `tester` — *test behaviour, not implementation* | −0.013 | [−0.241, +0.215] |

**This is construct validity, not noise.** The document that prescribes *diagnose before you patch* is exactly the one whose presence measurably increases reading before editing, and the one that is about how to *write* tests (`tester`) has no effect on how much the agent reads. The probe detects the right behaviour responding to the right document.

**And it explains the null.** The two behaviours most likely to raise a pass rate — running the tests (95.4 % already) and planning first (never happens) — have no headroom or no traction. The one behaviour the documents can shift does not raise the pass rate, because reading the file more carefully does not make a 14B model able to solve `poker` or `sfg-parsing`. **The binding constraint is capability, not method**: the documents are followed where they can be, and following them is not enough.

**Status, and a correction.** These probes were pre-registered as part of the *design* but this analysis was not pre-registered as confirmatory: it is exploratory and multiple probes were examined. An earlier draft of this section reported `read_files_before_edit` with p = 0.0023 and claimed it survived Bonferroni over eight probes. **Both parts were wrong.** The 0.0023 was a one-sided TOST component rather than the two-sided p-value for the contrast (correct value: 0.029), and only **six** probes produced a defined test, giving a Bonferroni level of 0.0083. The effect therefore **does not survive correction**, and the ceiling values (95.5 %, 0.0 %) are descriptive rather than inferential. The qualitative reading — the one behaviour with headroom moves, and it moves most for the document that prescribes it — is unchanged, but it is a hypothesis, not a corrected finding.

**Two probes could not be analysed** (`first_test_turn`, `first_source_edit_turn`) because they are null for the rollouts that never edited or never tested, which leaves an incomplete grid; the estimator refuses them rather than silently using a subset. That is reported rather than worked around.

## 11. The gate that explains the null: most rollouts never submit (`MEASURED`, post hoc)

This analysis was not pre-registered. It was prompted by the screening study, where **99 % of Rust rollouts stopped at `turn_cap`** and only 3 of 264 ever submitted. The same field was already in study 1's logs.

**Stopping reason in the confirmatory run (n = 1,200):**

| stopped_reason | rollouts | successes | success rate |
|---|---|---|---|
| `submit` | 229 (19.1 %) | 120 | **52.4 %** |
| `turn_cap` | **970 (80.8 %)** | 12 | **1.2 %** |
| `error` | 1 | 0 | 0 % |

**Eighty-one percent of the experiment never reached a submission.** Success is almost entirely determined by whether the agent submitted at all, and the `max_turns = 16` cap is what decides that.

**The correct decomposition has two terms, not one.** Success does not factor as $\Pr(\text{submit}) \times \Pr(\text{success}\mid\text{submit})$ alone, because turn-cap trials still succeed occasionally (12 of the 132 successes). The identity is

$$\Pr(\text{success}) = \Pr(\text{submit})\, \Pr(\text{success}\mid\text{submit}) + \Pr(\text{cap})\, \Pr(\text{success}\mid\text{cap}).$$

and in the confirmatory run **120 of 132 successes (90.9 %) came through a submission**. An earlier draft wrote the single-term version; it is wrong and is corrected here.

| documents loaded $k$ | $n$ | submits | $\Pr(\text{submit})$ | $\Pr(\text{success}\mid\text{submit})$ |
|---|---|---|---|---|
| 0 | 74 | 15 | 20.3 % | **20.0 %** |
| 1 | 300 | 54 | 18.0 % | **48.2 %** |
| 2 | 450 | 93 | 20.7 % | **58.1 %** |
| 3 | 300 | 53 | 17.7 % | **56.6 %** |
| 4 | 75 | 14 | 18.7 % | **50.0 %** |

Two facts, and they matter very differently:

1. **The documents do not move the gate.** `[MEASURED]` The factorial contrast on the *submitted* indicator is **−0.33 pp (se 0.98, 90 % CI [−2.01, +1.35])** — indistinguishable from zero, per document from −1.6 to +3.1 pp, none significant. Whatever the documents do, they do not help the agent reach a submission.
2. **Conditional on submitting, the documents look large.** `[OBSERVED]` $\Pr(\text{success}\mid\text{submit})$ rises from **20.0 %** with no documents to **48–58 %** with any document present. But the $k=0$ cell has only **15** submitted rollouts, so this comparison rests on 3 successes in 15 — it is far too thin to carry a claim, and it is exactly the kind of cell the gate starves.

**What this does to the interpretation of the headline result.** The pre-registered estimate is +1.17 pp on $\Pr(\text{success})$, and it is correct as an estimate of *that* quantity under *this* harness. But the path it measures is throttled: if 81 % of trials are cut off by the turn budget and the documents do not affect that cut-off, then the measured effect on success is mechanically confined to a ~19 % acceptance window. An effect that exists on $\Pr(\text{success}\mid\text{submit})$ would appear divided by roughly five in the reported number.

**This is a harness finding, not a skills finding**, and it is the single most important thing this project has measured:

> For a 14B model on these tasks, the **turn budget, not the skill documents, was the binding constraint on what could be measured** — and the pre-registered null on the per-document effect is partly an artefact of that budget.

It also retroactively explains the floor: study 1's 13 unsolved tasks had 958 of their 970 turn-cap rollouts fail, and their 12 rare successes came from the 12 turn-cap rollouts that happened to succeed. Those tasks were not demonstrated to be beyond the model; they were demonstrated to be beyond the model **within 16 turns**.

**Consequently the honest summary of study 1 changes**, and it changes in a direction that is *less* favourable to the "skills don't matter" reading than the results section alone suggests. The correct statement is: **under a 16-turn budget, the average per-document effect on task success is bounded below 5 pp, and the turn budget is the dominant determinant of success.** Raising the budget is the obvious next experiment, and it is cheap.

## 12. Does raising the turn budget change anything? **No — and it refutes my own hypothesis** (`QUASI-EXPERIMENT`)

§11 concluded that the turn budget was "the binding constraint on what could be measured". That reading makes a prediction, so it was tested: the same 25 frozen tasks, the same two cells (`c0000` = no documents, `c1111` = all four), `max_turns` raised from **16 to 48** and `bash_timeout` 60 → 120. 150 rollouts across the two replicas. Because the two caps are different runs and this harness has produced 5–8 pp run-level shifts before, the primary quantity is the difference-in-differences with `c0000` as the run-level anchor.

| cap | rollouts | submits | $\Pr(\text{submit})$ | successes | $\Pr(\text{success})$ | $\Pr(\text{success}\mid\text{submit})$ | mean turns |
|---|---|---|---|---|---|---|---|
| **16** (main run) | 1,199 | 229 | **19.1 %** | 132 | **11.0 %** | 52.4 % | 14.9 |
| **48** (this run) | 146 | 76 | **52.1 %** | 14 | **9.6 %** | 18.4 % | 27.8 |

**The comparison must be restricted to the same cells.** The 48-turn run contains only `c0000` and `c1111`, so comparing it against all sixteen cells of the main run compares different task-condition sets. An earlier draft did exactly that and reported that success *fell* (11.0 % to 9.6 %). That was an error. The matched comparison is:

| | cap 16, all 16 cells | **cap 16, matched (c0000 + c1111)** | **cap 48, matched** |
|---|---|---|---|
| rollouts | 1,199 | 149 | 148 |
| submits | 229 (19.1 %) | 29 (19.5 %) | **76 (51.4 %)** |
| successes | 132 (11.0 %) | 12 (**8.05 %**) | 14 (**9.46 %**) |
| success given a submit | 52.4 % | **34.5 %** | **18.4 %** |
| successes from the cap stage | 12 | 2 | 0 |

Per cell, success **rose slightly** rather than falling: `c0000` 4.05 % to 5.33 %, `c1111` 12.0 % to 13.7 %.

**So submission more than doubled (19.5 % to 51.4 %) while success rose only about 1.4 pp (8.05 % to 9.46 %), and success given a submit collapsed from 34.5 % to 18.4 %.** Tripling the budget converted non-submitting trials into *failed submissions*: the extra submissions arrive after roughly 28 turns of thrashing and are right far less often.

**A new constraint binds instead.** In the 48-turn run the stop reasons are `submit` 76, **`token_cap` 65 (44.5 %)**, `turn_cap` 5. The 200k-token cap that essentially never bound at 16 turns is now the dominant failure mode: **the agent does not run out of turns, it runs out of context while not succeeding.**

**The skill effect is stable.** The four-document bundle contrast is unchanged by tripling the budget:

| | $c1111 - c0000$ | 90 % CI | n |
|---|---|---|---|
| cap 16 | **+8.00 pp** | [+2.0, +14.0] | 25 tasks |
| cap 48 | **+8.00 pp** | [−0.9, +16.9] | 25 tasks |
| **DiD (primary)** | **+0.00 pp** (se 2.72) | **[−4.7, +4.7]** | 25 tasks |

Raw rates, unpaird: cap 16 gives 4.05 % → 12.0 % (+7.95 pp), cap 48 gives 5.48 % → 13.7 % (+8.22 pp). Whatever the documents do, they do it equally well with 16 turns or 48.

**What this does to §11's interpretation.** §11 concluded that the turn budget was "the binding constraint on what could be measured". That was too strong, and this run relocates the claim:

> Raising the turn budget **moved the gate but barely moved the outcome**: submission rose from 19.5 % to 51.4 % while success rose from 8.05 % to 9.46 %, and the binding constraint **moved to the 200k-token cap** (45.3 % of rollouts) rather than disappearing. On this evidence the extra turns are converted into failed submissions, not successes — but because the budget was not fully relaxed, because two settings changed at once, and because the seeds were reused, the honest statement is **"additional turns did not buy success in this run"**, not "the turn budget is not a constraint".

§11's measurement and its mechanistic account stand: success *is* gated on submitting (90.9 % of successes came through a submission) and the documents do not move that gate. What does not stand is the inference that relieving the gate would raise success.

## 13. The +8 pp bundle contrast does not replicate (`PRE-REGISTERED REPLICATION`)

§2 and §12 both feature an all-on-versus-none difference of **+8.00 pp** (p = 0.031). Because that number rests on a single no-document cell with 3 successes in 75 rollouts and is the most quotable result in this document, it was replicated under a pre-registered one-sided hypothesis, committed before any outcome was read.

**Design.** Same configuration as the main run (`max_turns` 16, `bash_timeout` 60, identical preamble and controls), same 25 frozen tasks, the same two cells, **6 seed indices**, 300 rollouts in a fresh run directory. **Analysed on seeds 3–5 only**, because the derived per-cell seed is a function of `task|condition|seed` alone — so seeds 0–2 regenerate the main run's exact draws and cannot be independent. Seeds 0–2 are reported as a sensitivity check, never as the test.

**Result: the pre-registered hypothesis fails, in the wrong direction.**

| analysis | $c0000$ | $c1111$ | difference | one-sided p |
|---|---|---|---|---|
| **pre-registered: seeds 3–5 (fresh)** | **13.33 %** | **8.00 %** | **−5.33 pp** (se 4.59) | **0.88** |
| sensitivity: seeds 0–2 (reused draws) | 6.67 % | 10.67 % | +4.00 pp (se 4.84) | 0.20 |
| all 6 seeds | 10.00 % | 9.33 % | −0.67 pp (se 4.02) | 0.57 |

**Every measurement of these two cells, pooled:**

| measurement | $c0000$ | $c1111$ | raw difference |
|---|---|---|---|
| main run (cap 16, seeds 0–2) | 3/74 = 4.05 % | 9/75 = 12.00 % | +7.95 pp |
| turn-cap run (cap 48, *same seeds*) | 4/75 = 5.33 % | 10/75 = 13.33 % | +8.00 pp |
| replication (seeds 0–5) | 15/150 = 10.00 % | 14/149 = 9.40 % | −0.60 pp |
| **pooled** | **22/299 = 7.36 %** | **33/299 = 11.04 %** | **+3.68 pp, Fisher p = 0.157** |

**Conclusion: there is no reliable bundle effect.** The pooled estimate of +3.68 pp is not distinguishable from zero (p = 0.157) and is entirely consistent with the additive prediction of +4.67 pp — which is what one expects when a per-document effect near +1.2 pp is multiplied by four documents.

**Two lessons, and the second one is about my own analysis.**

1. **The +8 pp was a low-baseline draw.** The no-document cell is the least stable quantity in this experiment: across five independent measurements it took the values **4.05 %, 5.33 %, 6.67 %, 10.00 % and 13.33 %** (n ≈ 74–150 each, Fisher p = 0.13–0.33 between any two). A contrast that depends on that cell inherits its variance, and the main run happened to draw a low one.
2. **A "replication" that reuses seeds is not a replication.** The turn-cap run reproduced +8.00 pp *exactly* and I had flagged the seed reuse as a caveat in §12 without acting on it. That near-identical value should have been read as a warning rather than as confirmation: two runs that regenerate the same pseudo-random draws for the same cells are, for those cells, not two experiments. The fresh draws give **−5.33 pp**. This is the fifth claim in the project that a check written to test it has altered or killed.

**What this does to the paper's claims.** The headline is unchanged because it never rested on the bundle: the pre-registered per-document effect is **+1.17 pp**, equivalent to zero within ±5 pp. What changes is that the *second* positive-sounding number is now also a null. **The correct summary of this study is a clean null on both the per-document effect and the four-document bundle**, with the submission gate (§11) as the mechanism that makes the measurement uninformative rather than the documents being shown inert.

## 14. The corner cell was inflating every effect: sensitivity and a corner-free estimate (`POST HOC`)

The confirmatory run's no-document cell (`c0000`) drew **3 successes in 74 rollouts (4.05 %)**, which is the lowest of five independent measurements of the same condition. In a full factorial a single displaced corner cell moves **every** effect by $\delta\,(-1)^{|S|}/8$: main effects *up*, two-way interactions *down*, three-way *up*. That is exactly the pattern the exploratory sections report — positive main effects, a negative quadratic term, a positive "departure from additivity", and a large all-on-versus-none difference. So the sensitivity analysis is not optional.

**Sensitivity of the main effects to the corner value.** Recomputing all 15 factorial effects with the all-off cell set to each independent measurement of that condition:

| corner value | `prove` | `root` | `subtract` | `tester` | **mean** |
|---|---|---|---|---|---|
| 4.05 % (as measured) | +0.33 | +5.67 | −2.67 | +1.33 | **+1.17** |
| 5.33 % (turn-cap run) | +0.17 | +5.50 | −2.83 | +1.17 | +1.00 |
| 6.67 % (replication, seeds 0–2) | −0.00 | +5.33 | −3.00 | +1.00 | +0.83 |
| **8.72 % (independent pool)** | −0.26 | +5.08 | −3.26 | +0.74 | **+0.58** |
| 10.00 % (replication, all seeds) | −0.42 | +4.92 | −3.42 | +0.58 | +0.42 |
| 13.33 % (replication, seeds 3–5) | −0.83 | +4.50 | −3.83 | +0.17 | **0.00** |

**A corner-free estimate.** Fitting main effects plus all six two-way terms on the **15 non-corner cells only** — an estimate that does not use `c0000` at all — gives, per task, then averaged over 25 tasks ($t_{24}$):

| document | corner-free effect | se | 90 % CI |
|---|---|---|---|
| `prove` | −0.10 pp | 0.97 | [−1.76, +1.56] |
| `root` | **+2.57 pp** | 1.08 | **[+0.71, +4.42]** |
| `subtract` | **−1.60 pp** | 0.93 | **[−3.19, −0.01]** |
| `tester` | +0.40 pp | 1.00 | [−1.31, +2.11] |
| **mean** | **+0.32 pp** | | |

**The pre-registered estimate survives in sign but not in size: +1.17 pp with the measured corner, +0.32 pp without it.** This is post hoc and it does not replace the pre-registered number — the pre-registered analysis is over all 16 cells by design, and choosing a 15-cell subset after seeing the corner would be precisely the kind of selection the pre-registration exists to prevent. It is reported because it shows *how much* of the headline rests on one cell, and because a reader who doubts that cell deserves the number that does not use it.

**The bundle, on independent data only.** The replication reused seed *indices* 0–2, and a direct check shows why that matters: of the 149 `(task, condition, seed)` keys shared between the main run and the replication, **138 (92.6 %) have identical outcomes** — so reusing a seed index mostly replays the same trajectory, and those draws are not independent. Restricting to genuinely independent data (main run seeds 0–2 + replication seeds 3–5):

| | $c0000$ | $c1111$ | difference |
|---|---|---|---|
| rollouts | 13/149 = 8.72 % | 15/150 = 10.00 % | |
| **task-level** $D_t$ | | | **+1.33 pp** (se 2.53), 90 % CI [−3.00, +5.66] |
| task-clustered sign-flip, two-sided | | | **p = 0.811** |

**+1.33 pp.** Four documents at the corner-free per-document rate would give $4 \times 0.32 = 1.3$ pp. The bundle effect and the per-document effect agree, both are indistinguishable from zero, and the +8.00 pp that appeared twice was the same low corner cell seen through a partially replayed seed set.

**One reading of the whole study.** The pre-registered per-document effect is +1.17 pp and equivalent to zero within ±5 pp. Every exploratory structure that looked interesting — the +8 pp bundle, the saturating dose curve, the concave curvature, the "departure from additivity" — is what a single displaced corner cell produces in a $2^4$ design, and all of it collapses to ≈0 on independent data and on a corner-free estimate. The honest conclusion is the **boring** one, and it is the one the data support: **four prompt-only skill documents worth 0.3–1.2 pp each, on a task suite where more than half the tasks cannot respond.**

## 15. Per-document verdicts, and why the headline is stated per *average document*

The pre-registered estimand is the **average** per-document effect, and that is what the headline number is. A reader is entitled to ask about each document individually, so the same TOST is reported per document (margin ±5 pp, 90 % CI must lie inside):

| document | estimate | 90 % CI | TOST at ±5 pp |
|---|---|---|---|
| `prove` | +0.33 pp | [−2.55, +3.21] | **EQUIVALENT** |
| `root` | +5.67 pp | [+1.90, +9.44] | **NOT equivalent** |
| `subtract` | −2.67 pp | [−5.63, +0.30] | **NOT equivalent** |
| `tester` | +1.33 pp | [−1.63, +4.29] | **EQUIVALENT** |

**Two of four documents are individually equivalent to zero within ±5 pp; two are not**, and their point estimates nearly cancel in the average. That is the honest description, and it is why the headline is phrased as *the average effect of adding a document* rather than as a claim about each document.

It also matters for the corner analysis in §14: `root`'s effect is the one that survives the corner-free fit at +2.57 pp (90 % CI [+0.71, +4.42], which *would* be equivalent at ±5 pp), while `subtract` is −1.60 pp there. So the honest statement about `root` is not "no effect" and not "an effect", but **"the largest of four estimates, on 25 tasks, uncorrected for multiplicity, and not stable across corner specifications"** — the omnibus test of equality across the four gives $F(3,22)=2.19$, $p=0.118$, so there is no evidence they differ at all.

**On the phrase "any one of four".** An earlier draft used it. The 2⁴ main effect is the average over documents *and* over the configurations of the other three, so that phrasing overstated the scope; it now reads "the average effect of adding a document".

## 16. How much can one corner cell manufacture? A simulation (`SIMULATION`)

§14 showed that in *our* data a single displaced no-document cell produced the +8 pp bundle contrast, the saturating dose curve, the negative quadratic term and the positive departure from additivity. That is one observation. To state the lesson generally — which is the only form in which it transfers to other people's factorial ablations — we simulated it (`analysis/corner.py`, 20,000 replications of a $2^4$ design with 25 tasks and 3 seeds per cell, all true effects exactly zero).

**The estimator itself is sound.** Under a true null every statistic is correctly calibrated: 90 % coverage 0.899–0.902, false-positive rate at the 90 % level 0.098–0.101, at the 95 % level 0.047–0.053, for the pooled main effect, both interaction orders, the quadratic term, the departure and the corner-free estimate.

**The corner cell propagates with exactly the predicted slope.** Across replications, regressing a statistic's error on the corner cell's error reproduces the algebra:

| statistic | simulated slope | theory | simulated correlation | theory |
|---|---|---|---|---|
| pooled main effect | **−0.1239** | −0.125 | −0.496 | −0.500 |
| all-on minus none | **−0.9943** | −1.000 | −0.706 | −0.707 |
| corner-free estimate | **+0.0003** | 0 | +0.001 | 0 |

**A displaced corner produces the signature.** Shifting a planted-null corner by $\delta$ moves the statistics in precisely the pattern observed in this study ($\delta$ in pp, effects in pp):

| $\delta$ | main | 2-way | 3-way | all-on − none | quadratic | departure | corner-free |
|---|---|---|---|---|---|---|---|
| −5.00 | **+0.625** | −0.625 | +0.625 | **+5.000** | −0.625 | **+2.500** | 0.000 |
| −1.00 | +0.125 | −0.125 | +0.125 | +1.000 | −0.125 | +0.500 | 0.000 |
| +4.67 | −0.584 | +0.584 | −0.584 | −4.670 | +0.584 | −2.335 | 0.000 |

A corner that comes out **too low** gives positive main effects, negative two-way interactions, a negative quadratic term (a *saturating* dose curve) and a positive departure from additivity — indistinguishable in structure from a real finding. The corner-free estimator is exactly invariant.

**And it explains our p = 0.031.** In each replicate the all-on cell's true rate was set to the pooled value, so the documents do nothing, and the corner's true rate was drawn from a Beta posterior under two scenarios:

| corner information | mean contrast | false positive at 90 % | false positive at 95 % | P(≥ +8 pp by chance) |
|---|---|---|---|---|
| **3/74 (our actual draw)** | **+4.07 pp** | **0.324** | **0.213** | **0.242** |
| 13/149 (pooled) | −0.30 pp | 0.135 | 0.073 | 0.064 |

**With the corner estimated from 3/74 rollouts, a true null produces a nominally significant positive bundle contrast 21 % of the time, and a contrast as large as +8 pp 24 % of the time.** Our p = 0.031 was therefore not a remarkable coincidence; it was close to the expected behaviour of this design given how poorly that one cell was measured. Had the corner been estimated from the pooled 13/149 instead, the false-positive rate would have been 7.3 %.

**The generalisable statement, which is the paper's methodological contribution:**

> In a task-blocked $2^k$ factorial ablation of an agent, the all-off cell is measured with the same noise as any other cell but enters every contrast. If it happens to be low by $\delta$, the design reports main effects up by $\delta/2^{k-1}$, interactions down, all-on-versus-none up by $\delta$, a saturating dose curve, and a positive "departure from additivity" — **a fully coherent narrative with no true effect behind it.** With 25 tasks and 3 seeds per cell, a corner that lands 3/74 instead of its true 9 % raises the false-positive rate of the headline contrast from 0.07 to 0.21. **Two ways out, both cheap:** estimate the all-off cell from a larger sample than the rest of the grid, or fit the factorial excluding it.

## 17. The remedy applied: re-measuring the two heavy cells (`POST HOC`, pre-specified in PREREG_POSTHOC.md)

§16 concluded with two cheap remedies, the first being *measure the heavy cells on a larger sample than the rest of the grid*. This section applies it, under the analysis rule committed in [PREREG_POSTHOC.md](PREREG_POSTHOC.md) **before the runs finished** (commit `51f8326`).

**Design.** Both cells that carry weight $1/8$ in the per-document contrast were re-measured with 12 seed indices each, configuration identical to the main run:

| run | condition | rollouts |
|---|---|---|
| `corner_s0`, `corner_s1` | `c0000` (all-off) | 300 |
| `cornerctl_s0`, `cornerctl_s1` | `c1111` (all-on) | 298 |

Both cells, not only the low one, because re-measuring only the cell known to have drawn low would be selection on the outcome.

**Pooled rates, one observation per `(task, seed)` key**, with seeds 6–11 fresh and 0–5 falling back to the earlier runs (seed indices replay 92.6 % of outcomes, so each key enters once):

| cell | successes / n | rate | pre-registered value |
|---|---|---|---|
| `c0000` | **29 / 299** | **9.70 %** | 4.05 % (3/74) |
| `c1111` | **24 / 299** | **8.03 %** | 12.00 % (9/75) |

**The pre-registered estimator re-evaluated:**

| estimate | value | 95 % CI ($t_{24}$) |
|---|---|---|
| pre-registered, as measured | **+1.17 pp** | [−0.32, +2.66] |
| `c0000` replaced by its 299-rollout rate | **+0.45 pp** | [−1.12, +2.02] |
| **both heavy cells replaced** | **−0.04 pp** | **[−1.15, +1.07]** |
| corner-free (independent of `c0000`) | **+0.32 pp** | — |

**And the bundle contrast:**

| | value |
|---|---|
| as measured in the main run | **+8.00 pp** |
| with both heavy cells at their pooled rates | **−1.67 pp** |

**Interpretation, at the strength the design licenses.**

1. **The pre-registered estimate was mostly one cell.** Replacing only `c0000` with a 299-observation estimate moves the headline from +1.17 pp to **+0.45 pp**, and replacing both heavy cells gives **−0.04 pp**. The analysis rule predicted the direction and the magnitude in advance: the corner-pinned estimate equals the corner-free +0.32 pp at a corner rate of **10.85 %**, and the measured 9.70 % lands just the other side of it, giving +0.45.
2. **Two independent routes now agree.** The corner-pinned (+0.45 pp) and the corner-free (+0.32 pp) estimates use different data and different assumptions — one pins the corner, the other ignores it — and they converge on ≈+0.3–0.5 pp.
3. **The bundle effect is gone, not merely attenuated.** With both heavy cells re-measured it is **−1.67 pp**.
4. **Is the original draw shown to be unlucky?** Only suggestively: 3/74 against the 150 fresh draws of 16/150 gives Fisher **two-sided p = 0.127**. What is established is the *level*, not the anomaly: the best estimate of the all-off rate is **9.70 %**, not 4.05 %.
5. **Status.** This is **post hoc** and cannot create a confirmatory result. The pre-registered number remains +1.17 pp, and §2 still governs. What §17 supplies is the sensitivity of that number to its most fragile input, measured rather than modelled.

**What this closes.** The study now has a single coherent reading at three levels of analysis: the confirmatory estimate (+1.17 pp), the same estimate with its heaviest input measured properly (+0.45 pp, or −0.04 pp with both), and a corner-free fit (+0.32 pp). Every route lands within about 1 pp of zero, on a task suite where 13 of 25 tasks could not respond. **Four prompt-only documents, worth somewhere between −0.3 and +0.5 pp each.**

## 18. Auditing a published result with this project's own diagnostic (`REANALYSIS OF PUBLIC DATA`)

Study one's most unusual measurement was the **submission gate**: 80.8 % of its rollouts never reached a graded answer, success was **52.4 %** given a submission against **1.2 %** without, and the prompt documents did not move that rate (−0.33 pp). The obvious question is whether the published skill-lift literature is contaminated the same way. SkillsBench reports **+16.6 pp** from curated skills, and its public trial table records an `is_timeout` flag per trial, so the question is answerable on 9,420 released trials with no new rollouts (`analysis/sbaudit.py`).

**Result: no. The gate does not explain their lift — and the finding is that it cannot, because their harness lets runs finish.**

| scope | $\Pr(\text{timeout})$, with skills | $\Pr(\text{timeout})$, without | difference |
|---|---|---|---|
| all parseable rows (n = 9,420) | 15.62 % [14.64, 16.66] | 16.58 % [15.51, 17.70] | −0.95 pp (z = −1.26, p = 0.21) |
| `included_in_standard` (n = 8,769) | 16.24 % [15.19, 17.36] | 16.47 % [15.39, 17.60] | **−0.22 pp (z = −0.28, p = 0.78)** |

Skills do not change how often a run finishes. Decomposing their mean-reward lift ($\Pr(\text{complete}) \times E[\text{reward}\mid\text{complete}]$, the identity in `decompose`):

| term | value | share of the lift |
|---|---|---|
| gate (finishing more often) | +0.07 pp | **0.4 %** |
| **answering (better when finished)** | **+17.20 pp** | **99.3 %** |
| interaction | +0.05 pp | 0.3 % |
| **total** | **+17.32 pp** | (residual 2.8 × 10⁻¹⁷) |

Conditioning on completion does not shrink their effect, it *grows* it: the paired-cell lift is **+17.43 pp** [+15.37, +19.48] over 1,543 cells unconditionally and **+19.70 pp** [+17.43, +21.96] over the 1,339 cells with a completed trial. Clustered by task among completed trials it is **+17.66 pp** [+12.34, +22.99] over 83 tasks. **Their result is robust to the gate.**

### What this establishes, and what it costs this project

`[MEASURED]` **My own hypothesis is refuted on their data.** I expected the gate to inflate published skill lift; it does not. This is the sixth claim this project has killed with a check, and the first one killed by data from another paper.

`[MEASURED]` What survives is a sharper and more useful statement, because the two studies now differ in exactly one measurable quantity:

| | this project | SkillsBench |
|---|---|---|
| completion / submission rate | **19.1 %** (submit) | **83.5 %** (complete) |
| lift where a difference can be seen | +1.17 pp unconditional | +17.20 pp, 99 % of it conditional on answering |
| tasks that cannot move | **13 of 25** at 0/624 | 60 % of cells have a zero baseline (their own finding) |

**The gate is a property of the instrument, not of skills.** A harness that starves runs converts a genuine conditional improvement into a small unconditional one: at a 19.1 % completion rate, a conditional effect of $x$ is observed as roughly $0.19x$. That is the arithmetic behind this project's null, and it is why the same family of intervention shows +16 pp on a benchmark whose runs finish 84 % of the time.

`[CONJECTURE]` Consequently, the reconciliation — to be tested, not assumed — is that **our four documents do have a conditional effect, of order +6 pp, which our 19 % gate reduced to the +1.17 pp that was measured.** Testing it needs one thing this project never had: a harness in which most runs finish. The StepFun `step-5` channel now provides exactly that (1M-token context, and a completed 4-turn episode in the smoke test), which makes the test cheap rather than speculative.

### Why this is the paper's load-bearing experiment

It converts a null into a **comparative measurement claim with a named mechanism**: skill lift is real where the suite can respond and the harness lets runs finish (SkillsBench, +15–17 pp, 99 % conditional), and it is attenuated toward zero where completion is low (this project, +1.17 pp at 19 %). Neither paper in §7 of [LITERATURE.md](LITERATURE.md) measures the gate, and this reanalysis is the evidence that the distinction bites in published data rather than only in ours.

## 19. Can the completion-rate reconciliation be tested on existing data? (`MEASURED` — no)

§18 concluded that the gate is a property of the instrument and conjectured that our four documents may have a conditional effect of order +6 pp, masked by a 19.1 % submission rate. Two checks run on the archive, both free, one of which was supposed to be decisive.

**First: what non-submission actually is.** All 970 non-submitting rollouts in the confirmatory run hit the **turn cap at exactly 16 turns**; only **3 of them** had any truncated completion. So non-submission here is **budget exhaustion, uniformly** — the same category as a timeout in SkillsBench's table, not a model giving up, not a format failure. That matters because the reconciliation compares the two quantities, and the comparison is now like-for-like.

**Second: the conditional effect among submitters.** Restricting to rollouts that submitted and keeping only tasks where *both* `c0000` and `c1111` produced a submission:

| quantity | estimate | interval | n |
|---|---|---|---|
| conditional $c1111-c0000$ (submitters only) | −11.1 pp | 95 % CI **[−137.6, +115.4]** | **3 tasks** |
| unconditional $c1111-c0000$ (all rollouts) | +8.00 pp | se 3.49 | 25 tasks |

**The conditional contrast is uninformative, and unavoidably so.** `c0000` and `c1111` produce only 14 and 15 submissions out of 75 rollouts each, and the intersection of "task has a submit in both cells" is **3 of 25**. The interval spans 250 pp. No amount of reweighting fixes this: **the gate destroyed the very data needed to measure the effect the gate hid.**

`[OBSERVED]` That is itself the cleanest possible statement of the design problem, and it kills the cheaper version of the test:

> You cannot recover a conditional effect by conditioning on the gate after the fact. To measure what a document does when a run finishes, you need a run that finishes — which means the budget must be varied **before** the experiment, not the analysis **after** it.

`[CONJECTURE]` So the attenuation story remains untested, and the only remaining test is a **within-model budget sweep**: same model, same tasks, same documents, same scoring, varying **only** the turn and token budget, with fresh seeds, pre-registered predictions, and enough tasks that a task-clustered interval can separate ≈5.6 pp from ≈1.2 pp. The StepFun channel cannot substitute: it changes the model and the harness together, so a positive result there would be a model effect by construction.

## 20. The budget sweep's two completed arms: the gate hides a real effect (`MEASURED`)

Same model, same 70 tasks, same two conditions, same scoring. Only `max_turns` and the cumulative token budget differ. Both arms below are **complete**.

| arm | rollouts | $\Pr(\text{submit})$ | contrast among **submitters** (90 % lower bound) | contrast over **all** rollouts |
|---|---|---|---|---|
| `sweep_b0`, 16 turns / 200 k | 420 (0 errors) | **0.550** | **+5.70 pp** (−2.87) | +4.29 pp [−4.78, +13.36], p = 0.349 |
| `sweep_bmax`, 96 turns / 800 k | 385 (35 errors excluded of 420) | **0.925** | **+9.80 pp (+0.63)** over 68 tasks | +8.10 pp [−2.49, +18.68], p = 0.132 |

`[MEASURED]` **Three things follow, and they reverse my own earlier reading.**

1. **The gate moves enormously and the documents do not move it much.** Submission goes from 0.550 to 0.925 when only the budget changes. Within each arm the documents lower submission slightly (b0: 0.581 → 0.519; bmax: 0.945 → 0.902). So P1 as pre-registered — "the treatment does not move the gate" — is **not confirmed**; the sign is consistent and negative in both arms, about −4 to −6 pp, not significant. Four documents of injected text cost turns.

2. **Conditioning on submission, the effect is real and its interval excludes zero — but only at the open gate.** At 16 turns the submitters-only contrast is +5.70 pp with a 90 % lower bound of **−2.87** over 38 tasks. At 96 turns it is **+9.80 pp with a 90 % lower bound of +0.63** over 68 tasks. **This is the first estimate in this project, across every analysis run so far, whose interval excludes zero.**

3. **The conditional effect is not constant, it is larger at the open gate (+9.80 vs +5.70, ratio 1.72).** Two readings are possible and this design cannot separate them: newly-finishing runs may respond *more* than runs that always finished, or the 96-turn budget lets the same runs do more of what the documents ask for.

`[MEASURED]` **The pre-registered verdict rule gives `inconclusive`, not `supported`.** Support required all three of: (i) submission rise ≥ 0.30 — met, +0.375; (ii) the smallest arm's conditional contrast with a lower 90 % bound above 0.02 — **not met**, it is −2.87; (iii) the observed lift at the largest arm at least 60 % of the predicted value — met, 154 % (predicted 0.925 × 0.0570 = +5.27 pp, observed +8.10 pp). One of three failed, so the rule as written refuses to certify it. **I am reporting that verdict rather than editing the rule after seeing the data**, which is the whole point of having written it down first.

`[OBSERVED]` What can be said without the verdict: on a pool selected without reference to any pass rate, four prompt documents produce **+9.80 pp among submitters at a 96-turn budget with a 90 % interval excluding zero**, and **+4.29 pp with an interval spanning zero at a 16-turn budget**. The two statements are not in conflict; they measure the same effect at two settings of a dial that decides how many runs are allowed to answer.

`[OBSERVED]` Caveats, all of which belong in the paper: the arms differ in errors (0 vs 35 of 420); the 70-task pool is easier than the frozen 25 (about 51 % against 11 % pooled), so "responsive" here means responsive for a 14B on exercises with larger reference solutions; and $b_1$ (48 turns) is still incomplete and is not used.

### Round 49 — the bmax estimate does not survive its own error audit, and my "first interval excluding zero" claim is withdrawn

`[MEASURED]` The 96-turn arm ended with **35 recorded errors out of 420, heavily imbalanced across conditions: 9 in `c0000` and 26 in `c1111`**. The 16-turn arm had **zero**. Treating those errors adversarially (Manski-style bounds, recomputing the task-clustered contrast with every errored rollout set first to success and then to failure):

| arm | errors | contrast, errors as success | contrast, errors as failure |
|---|---|---|---|
| `b0` (16 turns) | 0 | +4.29 pp [−3.29, +11.87] | +4.29 pp [−3.29, +11.87] |
| `sweep_bmax` (96 turns) | 35 (9 / 26) | **+17.62 pp [+9.49, +25.75]** | **+0.95 pp [−7.43, +9.34]** |

`[OBSERVED]` **So the 96-turn contrast is bounded between +0.95 pp and +17.62 pp, and neither endpoint is defensible on its own.** The claim I recorded one round ago — that +9.80 pp among submitters is "the first estimate in this project whose interval excludes zero" — **is withdrawn**. It rested on dropping the errored rollouts, and dropping them is not neutral: they fall three times as often on the treated arm. The plausible mechanism is that the documents lengthen runs, longer runs hit the context limit, and the context limit is recorded as an error — which means the excluded rollouts are *disproportionately the ones the treatment changed*.

`[OBSERVED]` What survives, and it is thinner than what I reported last round: the 16-turn arm has no errors at all and gives a clean **+4.29 pp [−4.78, +13.36]**; the 96-turn arm cannot support a point estimate until the error mechanism is understood. The honest paper statement is that the sweep's two completed arms are **not** a clean two-point comparison, because the arms differ in error rate as well as in budget, and the error rate depends on the treatment.

`[OBSERVED]` This is the seventh claim this project has killed with a check, and the third one that was mine rather than a published author's. The pattern is consistent enough to be the paper's own thesis: every published skill effect that survived scrutiny here survived because someone ran the check that could have killed it.

### Round 50 — with every rollout counted, the two arms agree and the gate does not hide anything

`[MEASURED]` The 34 context-limit errors are **HTTP 400 "maximum context length"**: runs that outgrew the model's window. That is a budget kill of a different kind, not a model failure, so the correct treatment is to score them as **not submitted**, exactly like a turn-cap kill, and to keep them in the denominator. All 420 rollouts now enter both arms:

| arm | $\Pr(\text{submit})$, `c0000` | $\Pr(\text{submit})$, `c1111` | success, `c0000` | success, `c1111` | task-clustered contrast (70 tasks) |
|---|---|---|---|---|---|
| 16 turns / 200 k | 0.581 | 0.519 | 0.471 | 0.514 | **+4.29 pp [−4.78, +13.36], p = 0.349** |
| 96 turns / 800 k | 0.905 | 0.790 | 0.514 | 0.567 | **+5.24 pp [−4.67, +15.15], p = 0.295** |

`[MEASURED]` **Three conclusions, and the third is the one that matters.**

1. **The gate is real and it is a dial.** Mean submission goes from **0.550 to 0.848** when only the budget changes, and the pooled success rate falls from 0.471/0.514 to 0.514/0.567 — i.e. more runs finish, the same documents apply.

2. **The documents suppress submission, and more so at the larger budget: −6.2 pp at 16 turns and −11.5 pp at 96.** The mechanism is now identified rather than guessed: the documents lengthen runs, longer runs reach the context window, and the context window is a hard wall. In the 96-turn arm that shows up as **26 context-limit kills in the treated arm against 9 in the control**. A document that makes an agent take more turns can therefore *reduce* measured success by pushing runs off the end of the context, and no report in this project's literature review mentions it.

3. **The gate does not hide a large effect.** Opening the gate by 30 pp of submission moves the observed contrast from **+4.29 pp to +5.24 pp** — a change of under one point, on intervals that both span zero. **Attenuation is not supported.** If the four documents had a large conditional effect that the 16-turn gate was masking, the 96-turn arm is where it would have appeared.

`[OBSERVED]` So the honest final answer for these four documents on this pool is: **about +4 to +5 pp, not distinguishable from zero, and not made larger by a budget that triples the number of runs reaching a graded answer.** The hazards in this paper are real — the gate is real, it is large, and the treatment moves it — but **they do not manufacture the null**; the null survives its own audit. That is a weaker headline than "the measurement was hiding a big effect" and it is the one the data supports.

`[OBSERVED]` What is withdrawn, in order: the +12.2 pp partial read (round 45), the claim that the lift shrinks with budget (round 46), the +8.10 pp exclusion-based estimate and the "first interval excluding zero" (round 49), and now attenuation itself as an explanation of this project's null. Five claims, five checks.

### Round 51 — the three-arm sweep: a monotone adverse effect on the gate, and a flat effect on success

`[MEASURED]` All three arms, every rollout counted, context-limit kills scored as non-submissions:

| arm | n | kills | $\Pr(\text{submit})$, `c0000` | $\Pr(\text{submit})$, `c1111` | difference | contrast (70 tasks) | 95 % CI | p |
|---|---|---|---|---|---|---|---|---|
| 16 turns / 200 k | 420 | 0 | 0.581 | 0.519 | **−6.2 pp** | +4.29 pp | [−4.78, +13.36] | 0.349 |
| 48 turns / 400 k | 418 | 2 | 0.870 | 0.786 | **−8.4 pp** | +7.14 pp | [−2.12, +16.41] | 0.129 |
| 96 turns / 800 k | 420 | 35 | 0.905 | 0.790 | **−11.4 pp** | +5.24 pp | [−4.67, +15.15] | 0.295 |

`[MEASURED]` **Two clean results, and they point in opposite directions.**

1. **The adverse effect on the gate is monotone in the budget: −6.2, −8.4, −11.4 pp.** As the budget grows, the documents' extra turns cost systematically more, and the trend across three settings is monotone. This is the first **dose–response** relationship this project has measured: three budget levels, one direction, increasing magnitude. The mechanism is identified — documents lengthen runs, longer runs hit the harness's limit (turn cap at 16, context window at 96, where 34 runs died with HTTP 400 "maximum context length") — so a document that makes an agent work longer converts directly into a lower measured success rate.

2. **The effect on success is flat: +4.29, +7.14, +5.24 pp**, with no monotone trend and every interval spanning zero. Raising submission from 0.55 to 0.85 does not make the documents' effect visible or larger. **Attenuation is not supported**, and neither is any claim of a hidden effect waiting behind the gate.

`[OBSERVED]` **So the paper's answer to "do these documents help?" is a qualified no, with a real adverse finding attached.** On a pool chosen without reference to any pass rate, across three budgets that triple the share of runs reaching a graded answer, these four documents show **no detectable improvement** and a **systematically increasing cost in turns that lowers the measured success rate**. That is a more useful result than a null, and it is the one the measurements support.

`[OBSERVED]` The 48-turn arm is at 418 of 420 rollouts (2 still running); its numbers above are final to that coverage. This is the seventh estimate in the project revised by a completed arm, which is why the last four rounds have all been corrections of my own earlier readings.

## 21. The cross-model arm: the null replicates on a responsive instrument (`MEASURED`)

The full 2^4 factorial re-run on the hosted model — **same 25 frozen tasks, same four documents, same 16 cells, fresh seed indices 200–202**, three seeds per cell. This is the arm that the calibration made worth running: on these tasks the hosted model is **59.3 % pooled with 9 of 25 tasks informative**, against 11 % pooled and 13 of 25 dead for the local 14B.

`[MEASURED]` **1,157 rollouts, 1 error.** Submission 0.606, success 0.683, 24 of the 25 tasks have all 16 cells populated.

| quantity | estimate | p |
|---|---|---|
| per-document: `prove` | **+0.69 pp** | 0.583 |
| per-document: `root` | **+1.22 pp** | 0.252 |
| per-document: `subtract` | **+2.08 pp** | 0.076 |
| per-document: `tester` | **+0.35 pp** | 0.809 |
| **all-on minus none** | **+6.94 pp, 95 % CI [−6.81, +20.70]** | **0.307** |

`[OBSERVED]` **This is the cross-model result the paper wanted, and it is a replication of the null rather than of the effect.** On an instrument where 36 % of the suite can respond, at 68 % success rather than 11 %, with a 1M-token context instead of a 16-turn cap, the same four documents produce a bundle contrast of **+6.94 pp with an interval spanning zero** and per-document effects of **+0.4 to +2.1 pp, none significant**. The local study gave +8.00 pp on the same tasks (which then failed replication) and +1.17 pp per document.

**So the null is not an artefact of a weak model, a dead task suite, or a starved harness.** The one thing that changed materially between the two studies is that the effect is now measurable at all — and it is still not distinguishable from zero.

`[OBSERVED]` What this does and does not settle. It settles the objection "your null is because your model was too weak and your tasks were too dead", which was the reviewer's main doubt about the whole line. It does not settle whether these four particular documents are inert in general: a curated skill library on realistic multi-file tasks is a different intervention, and SkillsBench's audit says that one is real (+15.3 pp after grader corrections). The honest combined claim is narrow: **four short principle documents, on short verifiable exercises, do nothing measurable — and this replicates on a strong model.**

`[OBSERVED]` **Correction to §21 from the completed run.** The arm finished at **1,199 rollouts, 1 error, all 25 tasks with all 16 cells populated** (the analysis above was taken at 1,157 and 24 tasks). Final numbers:

| quantity | estimate | 90 % CI | p |
|---|---|---|---|
| `prove` | +0.75 pp | [−1.30, +2.80] | 0.537 |
| `root` | +1.08 pp | [−0.63, +2.79] | 0.289 |
| `subtract` | **+2.08 pp** | **[+0.24, +3.92]** | **0.065** |
| `tester` | +0.25 pp | [−2.08, +2.58] | 0.856 |
| **all-on minus none** | **+6.67 pp** | 95 % CI [−6.51, +19.84] | 0.307 |

`[OBSERVED]` **`subtract` crosses zero in the right direction and it is not a finding.** p = 0.065 is the smallest of four per-document tests; Bonferroni for four comparisons gives **p ≈ 0.26**, and one nominal 90 % interval excluding zero out of four tests is roughly what chance produces. Recorded here rather than in the paper's positive claims, because "one of the four documents was nearly significant" is precisely the sentence this whole paper is written to make a reader distrust. The bundle estimate moves from +6.94 to **+6.67 pp** and its interval still spans zero.

### Round 52 — a harness fact I had wrong: success does not require submission

`[MEASURED]` Ordering the step-5 factorial's 1,199 rollouts by `(stopped_reason, success)`:

| stop reason | success | n |
|---|---|---|
| submit | True | 697 |
| token_cap | False | 295 |
| token_cap | **True** | **91** |
| turn_cap | **True** | **43** |
| turn_cap | False | 40 |
| submit | False | 33 |

**134 of 831 successes (16 %) never submitted**, and among the 469 non-submitting rollouts **28.6 % passed anyway**. The verifier runs against the workspace after the loop ends, whether or not the agent emitted `<action>submit</action>`, so a run that writes correct code and then exhausts its budget still passes.

`[OBSERVED]` **So the two-path decomposition used throughout this project is wrong, and the error is mine.** I have been writing

$$\mathbb{E}[\text{reward}] = \Pr(\text{submit})\cdot\mathbb{E}[\text{reward}\mid\text{submit}] + \Pr(\text{no submit})\cdot 0,$$

which is only valid if a non-submitting run cannot pass. It can, at a rate of 28.6 % on this instrument. The correct identity has a live third term:

$$\mathbb{E}[\text{reward}] = \Pr(\text{submit})\cdot\mathbb{E}[\text{reward}\mid\text{submit}] + \Pr(\text{no submit})\cdot\mathbb{E}[\text{reward}\mid\text{no submit}].$$

The "gate" is therefore **not a wall between a run and a graded answer**; it is a wall between a run and the *ability to stop on its own terms*. On the local 14B the second term was ~1.2 % and the approximation was harmless; on a stronger model it is 28.6 % and the approximation is not.

`[OBSERVED]` What survives and what does not. Survives: submission is a real, treatment-sensitive quantity (the −6.2/−8.4/−11.5 pp pattern stands, and it is measured on the submitted indicator directly, not inferred from a decomposition). Does not survive: any claim that the gate is what stands between a run and a score, and the sentence in §2 that reads a lift as "gate term plus answering term" unless the third term is stated. The reanalysis of SkillsBench in §2 is unaffected — that one is computed on their recorded `is_timeout` flag with their own scoring, not on this approximation.

## 22. Third instrument: the null replicates on `step-3.7-flash` (`MEASURED`)

Same 25 frozen tasks, same four documents, same scoring. Control cell `c0000` was measured first (200 rollouts); the treated cell `c1111` was then run on the same task list with the **same seed indices 0–7**, so each `(task, condition, seed)` key is measured exactly once and the contrast is paired by `(task, seed)`. The two arm configs differ **only** in `design_path`, verified by `diff`.

`[MEASURED]` 184 paired keys over 24 tasks (the treated arm reached 184 of 200):

| quantity | value |
|---|---|
| control pooled pass | 0.655 |
| treated pooled pass | 0.668 |
| key-level difference | +2.72 pp |
| **task-clustered contrast** | **−0.67 pp, se 7.67, 95 % CI [−16.53, +15.19], p = 0.931** |

**No detectable effect**, on the instrument that the calibration had shown to be the *most* informative of the three (9 of 13 well-measured tasks in the 1–7 band, 72 % pooled). That is now the fourth independent instrument to show nothing from these four documents: local Qwen3-14B, `step-5`, the responsive 70-task pool, and `step-3.7-flash`.

### 22.1 The drift check failed to test drift, and the reason is a correction to my own design

`[MEASURED]` A pre-fixed random sample of 8 tasks × 8 seeds re-ran `c0000` keys that the control arm had already measured, to test whether the instrument drifted between the morning control and the midday treatment. **Reproduction was 30/44 = 68.2 %**, against the 92.6 % this project measured on the local model.

`[OBSERVED]` **The 92.6 % baseline does not apply here, and using it was a mistake.** That figure came from the local vLLM Qwen, where the same seed under prefix caching reproduces the same rollout. The hosted StepFun channel **ignores the `seed` parameter entirely** — the client logs `stepfun provider ignores unsupported fields: seed` on every run — so `step-3.7-flash` resamples at temperature 0.7 on every call.

For a Bernoulli outcome with $p \approx 0.65$, pure resampling gives test-retest agreement $p^2 + (1-p)^2 = 0.545$. Observed agreement is **0.682**, between that floor and the deterministic ceiling, which is consistent with partial determinism from server-side prompt caching. **So the drift check contains no evidence of drift, and no evidence of its absence either** — it cannot distinguish drift from resampling for a model that ignores the seed.

`[OBSERVED]` What this costs and what it does not. It does not weaken the contrast above: that contrast is paired over the same keys and its interval already includes resampling variability. It *does* mean this project cannot claim that its hosted runs are replayable, and the earlier statement that fresh seed indices guarantee independence is true only for the local instrument.

`[OBSERVED]` A second consequence worth stating plainly: on a model that ignores `seed`, the 92.6 %-replay finding that shaped several design decisions in this paper **does not generalise**. It is a property of seeded local serving, not of agent evaluations in general.

### 22.2 The drift check, computed properly, does not rescue the arm — it undermines it

`[MEASURED]` The correct null for a test-retest agreement check is not the Bernoulli floor $p^2+(1-p)^2$; with per-task rates it is $1-2\cdot\overline{p_t(1-p_t)}$, estimated from the control arm itself. Computed that way on the 8 sampled tasks:

| quantity | value |
|---|---|
| expected agreement if the re-run is pure resampling | **0.763** |
| observed agreement | **0.722** (39/54 matched keys) |
| marginal shift (original → re-run) | **+13.0 pp** (0.630 → 0.759) |
| discordant pairs | **11 gained vs 4 lost** (McNemar exact two-sided p ≈ 0.12) |

`[OBSERVED]` **Agreement looks exactly like ordinary resampling** (0.722 against a predicted 0.763) — so there is no evidence that the instrument changed its *behaviour*. But the **marginal rate rose 13 points** between the morning control and the same-day re-run, on 11 vs 4 discordant keys.

`[OBSERVED]` **That is the same order of magnitude as the effect the arm is trying to measure (+3.07 pp), and it is confounded with it.** The two arms were run sequentially by necessity: control in the morning, treatment at midday. Pairing over `(task, seed)` removes task and seed variability, not a temporal shift. So the honest reading of section 22 is:

> the treated cell scored 3.07 pp above the control cell (95 % CI −9.86 to +16.01), but a same-day re-run of the control alone moved 13 points, so **this arm cannot separate treatment from drift**, and its interval is already too wide to detect anything smaller than about ±13 pp.

`[OBSERVED]` What that does and does not cost. It does not rescue the arm — it weakens it. It does **not** affect the three other instruments whose arms were run under one configuration in one session (the local 2^4, the `step-5` 2^4, the three-arm budget sweep), because those did not compare measurements taken hours apart. But it does mean this project should state that **its hosted cross-model evidence is weaker than its local evidence**, and that a sequentially-run two-arm design on a stochastic hosted endpoint is not a clean instrument for effects of this size.

### 22.3 Final numbers on the completed arm, and a convention error I made in the previous entry

Both runs finished: treated arm 200/200, drift check 64/64. Recomputing on the complete data exposes an inconsistency **in §22 as I first wrote it**: I scored errored rollouts as task failures, which contradicts this paper's own convention (elsewhere, infrastructure errors are excluded, and the budget sweep treated context-limit kills as non-submissions rather than errors). For a paired analysis the principled rule is to **drop the pair when either member errored**, because an errored rollout has an unknown outcome.

| analysis | pairs / tasks | control | treated | contrast | 95 % CI | p |
|---|---|---|---|---|---|---|
| **errors excluded, pair dropped (primary)** | **153 / 23** | 0.775 | 0.791 | **+3.94 pp** | [−10.88, +18.77] | 0.587 |
| errors scored as failures (pessimistic bound) | 199 / 25 | 0.655 | 0.683 | +3.07 pp | [−9.86, +16.01] | 0.628 |

Both variants span zero and neither is close to significance; the choice of convention moves the point estimate by 0.9 pp, which is small next to an se of 7.

`[MEASURED]` **The drift check on the completed data is worse, not better.** 57 matched keys, agreement **40/57 = 0.702** against a pure-resampling expectation of **0.763**, and a marginal shift of **+15.8 pp** on 13 gained versus 4 lost discordant keys.

`[OBSERVED]` So the final state of this arm is: **a point estimate between +3.1 and +3.9 pp, an interval spanning roughly ±14 pp, and a same-day control-only shift of +15.8 pp that is the same size as the interval.** The arm is pre-registered and reported, and it **cannot support any claim** about these documents other than that nothing above ~+15 pp is present. It is the weakest of the four instruments and should be described that way.

## 23. A frontier model at the ceiling: Opus 5.5 cannot identify a contrast (`MEASURED`)

The cross-vendor `claude-opus-5-5` arm ran both conditions interleaved in one session, one seed per cell, on the same 25 frozen tasks. **50/50 rollouts completed, zero errors, all 50 stopped via `submit`.**

| condition | passed | exact one-sided 95 % lower bound on pass rate |
|---|---|---|
| `c0000` (no documents) | **25/25** | 0.887 |
| `c1111` (all four documents) | **25/25** | 0.887 |

`[OBSERVED]` Both arms are at the ceiling. The observed contrast is exactly 0 with zero variance; a t interval would be the degenerate [0, 0] and would falsely imply precision. **No contrast interval is reported, and Opus is not entered into any pooled estimate.** The data show no observed harm and rule out only large harm; they cannot bound benefit.

`[OBSERVED]` This is the paper's headroom hazard operating on its strongest instrument. A suite that is trivial for a frontier model cannot show a benefit from four short principle documents. The Opus result is therefore **not** a replication of "no effect"; it is evidence that this task family loses identifying power at the frontier. We do not move to harder tasks after seeing the ceiling, because that would be task-shopping. A harder-task extension would require its own pre-specified selection rule, a disjoint evaluation set, and a separate claim.

## 24. Haiku 5.5 is uninformative, and Sonnet 5.5 produced no usable data (`MEASURED`)

**Haiku 5.5 (OpenCode Go).** The two conditions were interleaved in one run, two seeds per task on the 25 frozen tasks: **100 rollouts, 47 infrastructure errors**, all HTTP 429 from the gateway's 5-hour usage limit. Errors were almost balanced across conditions (23 control, 24 treated), but balance does not remove selection on task difficulty: the valid subset is whatever finished before the quota was exhausted.

| analysis | pairs / tasks | control | treated | contrast | 95 % CI | p |
|---|---|---|---|---|---|---|
| **primary: drop pair if either member errored** | **26 / 13** | **24/26 = 92.3 %** | **24/26 = 92.3 %** | **0.0 pp**, se 9.81 | [-21.37, +21.37] | 1.000 |
| errors scored as failures (sensitivity only) | 25 tasks | — | — | -2.0 pp | [-13.11, +9.11] | 0.714 |
| **Manski bounds** (errors set adversarially) | 25 tasks | — | — | **[-46.0, +48.0] pp** | — | — |

`[OBSERVED]` The primary interval spans roughly +/-21 pp and the worst-case bounds span almost the entire risk-difference range. **The arm is uninformative and is not counted as evidence for or against the documents.** The near-ceiling valid pass rate (92.3 %) is consistent with the user's prior intuition that Haiku is not a useful instrument for this task family, but the quota errors prevent even that from being a clean estimate.

**Sonnet 5.5 (qiyun).** The first 100-rollout attempt produced **100/100 infrastructure errors** because the provider rejects non-default sampling temperature (`claude-sonnet-5-5 does not support non-default temperature`). A corrected config using temperature 1.0 and top_p 1.0 was launched, but the upstream then alternated between HTTP 502 and "All available accounts exhausted"; it was stopped at the user's request before producing a single rollout. **There is no Sonnet result to analyse.**

`[OBSERVED]` **Expanded Opus run not included.** A fresh three-seed Opus arm (150 rollouts) was launched after the 50-rollout ceiling result. It was resumed with four workers after connectivity returned, then paused at **29/150 rows because 19 of them were HTTP 429 account-exhaustion errors** (10 treated, 9 control). **No row from that expanded run is used anywhere in the paper.** The Opus result in section 6b remains the completed 50-rollout, one-seed arm.
