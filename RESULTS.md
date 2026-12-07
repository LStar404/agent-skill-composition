# Results

**Pre-registered confirmatory analysis of the main experiment.** Every number below is produced by `python -m skcompose.analysis.report` from `runs/main_s0/results.jsonl` and `runs/main_s1/results.jsonl` (`runs/main_report.json` holds the raw dict); derived statistics (p-values, Holm adjustment, MDE, bundle effect) are computed from the reported estimates and standard errors. Nothing was typed in by hand or adjusted after the fact.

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

Two things must be said together and neither alone: the effect is not distinguishable from zero, **and** the design was capable of detecting an effect of 5 pp with essentially full power. The second is what makes the first informative.

**Scope of that sentence, which is narrower than it may look.** The estimand is the effect of adding **one document**. The skill literature's 5–10 pp claims are usually about turning **skills on versus off**. Under additivity the all-four bundle effect is $4\bar\Delta$ = **+4.68 pp, 90 % CI [−0.25, +9.61], 95 % CI [−1.26, +10.62]** — which is **not** ruled out. This study therefore does not, and cannot, claim that the bundle is inert.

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

**"Unsolvable" would be the wrong word.** Those 13 tasks were unsolved *by this instrument*: a 14B model with thinking off, a 16-turn cap and 2048-token completions. The floor is a joint property of the model, the caps and the tasks, and it cannot be attributed to the task pool alone.

## 4. Per-skill contrasts (EXPLORATORY, not confirmatory, no correction in the pre-registration)

| skill | estimate | se | 95 % CI | p (unadjusted) | p (Holm, 4 tests) |
|---|---|---|---|---|---|
| `prove` (`principle-prove-it-works`) | +0.33 pp | 1.68 | [−3.14, +3.80] | 0.85 | 0.90 |
| `root` (`principle-fix-root-causes`) | **+5.67 pp** | 2.20 | **[+1.13, +10.21]** | **0.017** | **0.066** |
| `subtract` (`principle-subtract-before-you-add`) | −2.67 pp | 1.73 | [−6.24, +0.90] | 0.14 | 0.41 |
| `tester` (`principle-test-behavior-not-implementation`) | +1.33 pp | 1.73 | [−2.24, +4.90] | 0.45 | 0.90 |

**No per-skill effect survives multiplicity correction.** `root` is the only contrast whose uncorrected 95 % CI excludes zero, and its Holm-adjusted p is 0.066. `subtract`'s 90 % CI is [−5.63, +0.29] and does *not* exclude zero; an earlier draft of this file said it did, which was a misreading of a 95 % interval and is corrected here.

**What may and may not be said.** The four estimates span roughly 8 pp, from −2.7 to +5.7, around a near-zero average. That is a description of **these four documents**. Selecting `root` and `subtract` as a follow-up hypothesis is **post-hoc selection**: they are the maximum and minimum of four noisy estimates, chosen after seeing the data. Any follow-up must (i) state that the pair was selected from this run, (ii) pre-register the `root` − `subtract` contrast and its direction, and (iii) be tested on a **new task set**. An omnibus test of homogeneity (all four effects equal, 3 df) is the selection-free way to ask whether any heterogeneity exists and is reported with the exploratory analyses, not as a finding of this confirmatory run.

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

> The pooled estimand is near zero, but it averages four documents whose individual estimates range from −2.7 to +5.7 pp. A pooled main effect therefore cannot tell us whether individual documents help or hurt; document-level effects need their own pre-registered contrasts, on tasks that are demonstrably responsive.

It does **not** support "averaging over skills is the wrong operation" — the average answers a real question and was the pre-registered estimand. Heterogeneity makes the average *insufficient* for document-level questions, not wrong. And with four documents this is a statement about these four, not about skills in general.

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

## 7. Exploratory content-vs-length arms

`IN PROGRESS`. The placebo (`--layer generic`) and inverted (`--layer inverted`) arms run on the ablation design (4 conditions × 25 tasks × 3 seeds = 300 rollouts each). They are the only route to a statement about content versus presence or length, and the pre-registration forbids elevating them to confirmatory status.
