# Agent Skill Composition

**Do prompt-only skill documents change an agent's task success — and by how much?**

Status: **confirmatory experiment complete** (2026-12-08). Pre-registered, 1,800 rollouts, all raw data archived in this repository. Read [RESULTS.md](RESULTS.md) for the numbers; [PAPER.md](PAPER.md) for the write-up in progress.

---

## 1. The result in one paragraph

In a 2⁴ factorial experiment over four selected `pstack` principle documents (prompt-only treatments in an independent harness, with [a disclosed registration-timing deviation](PREREGISTRATION.md)) — 25 frozen test tasks × 16 skill subsets × 3 seeds = **1,200 rollouts** on a locally served Qwen3-14B-AWQ — adding one document changed task success by **+1.17 pp** on average (90 % CI [−0.07, +2.40]; 95 % CI [−0.32, +2.66]). That is **equivalent to zero within the pre-registered ±5 pp margin** (TOST p < 0.001) and not different from zero (p = 0.12), with a minimum detectable effect of ≈2.1 pp. Three further things are true and must be said with it: the **additive projection** to four documents is +4.67 pp (90 % CI [−0.28, +9.61]), not a direct bundle estimate; the exploratory direct bundle estimate did not replicate; and **13 of 25 tasks had no observed successes** across 624 assigned runs (623 valid grades, one error).

The phrase that survived review is **"a bounded per-document effect with an unresolved bundle effect"** — not "a null". See [RESULTS.md §2](RESULTS.md) for why the naive null framing is wrong.

## 2. What was actually tested (and what was not)

| | |
|---|---|
| **Confirmatory hypothesis** | the pooled average marginal effect of adding one of four skill documents differs from zero, with a pre-registered TOST equivalence margin of ±5 pp |
| **Design** | 2⁴ full factorial, tasks as complete blocks, 3 seeds per cell, 25 test tasks / 8 dev tasks, test split frozen by hash before any outcome was read |
| **Estimator** | per-task contrast $D_t=\sum_c a_c\bar y_{tc}$ with $a_c=(k_c-2)/16$, then a $t_{24}$ interval; $\sum a_c^2=1/16$ |
| **Exploratory** | per-document effects, the length-matched placebo and inverted-direction arms, the dose–response in $k$, pairwise interactions, and the correlation structure |
| **Deferred, not spent** | interaction magnitude, submodularity, and text-predictability: at 25 tasks the pair-level intervals are ≈±12 pp, so a verdict on any of them would be uninformative |

## 3. Where the honest limits are

- One model (Qwen3-14B-AWQ, thinking disabled), one harness, one task family and **four** documents. The documents are fixed effects; inference covers sampling of **tasks**, not of **skills**. Nothing here licenses "pstack helps" or "pstack does not help".
- **13 of 25 tasks had no observed success in this run.** This limits headroom under the tested model and harness; it does not establish that the tasks are unsolvable. See [RESULTS.md](RESULTS.md).
- Every exploratory number carries its status. The per-document spread (−2.7 to +5.7 pp) is **not** evidence of document differences: the selection-free omnibus test gives $p=0.12$.
- Four deviations are disclosed in the [preregistration](PREREGISTRATION.md), including one timing violation (D5) and a mid-run concurrency change (D7), each with what was and was not inspected.

## 4. What is in this repository

The local factorial logs and analysis can be checked from the archive. The released files do not contain all raw hosted or budget-sweep logs. Use `PAPER.md` and `RESULTS.md` for the corrected interpretation; previously generated PDF, DOCX, HTML, TeX, and figure artifacts have not been regenerated in this documentation pass.

| Path | What |
|---|---|
| [RESULTS.md](RESULTS.md) | the results, with every number traceable to the archived logs |
| [PAPER.md](PAPER.md) | paper draft; methods and results written, abstract current |
| [PREREGISTRATION.md](PREREGISTRATION.md) | frozen at commit `c5580eb`, with the deviations log and Appendix B (the estimator) |
| [THEORY.md](THEORY.md) | the formal object: Möbius decomposition, submodularity, the load/dilution model |
| [HYPOTHESES.md](HYPOTHESES.md) | hypotheses and what happened to each |
| [LITERATURE.md](LITERATURE.md) | the three anchor papers and the gap |
| [EXPERIMENTS.md](EXPERIMENTS.md) | every run, with configs and run ids |
| [FAILURES.md](FAILURES.md) | three serving failure modes, four protocol failure modes, and the mistakes that were mine |
| [REPRODUCE.md](REPRODUCE.md) | exact commands, version pins, and six environment traps |
| [ROADMAP.md](ROADMAP.md) | what the result changes about what to do next |
| [RESEARCH_LOG.md](RESEARCH_LOG.md) | dated log of what was done and verified |
| `src/skcompose/` | the harness, runner and analysis, 121 tests |
| `results/main/`, `results/exploratory/` | **all 1,800 raw rollouts** |
| `data/corpus/pstack/` | the real skill documents plus the hand-written length-matched controls |

## 5. Reproduce

```bash
python -m pytest -q                      # 121 tests, no GPU needed

# regenerate every published number from the archived logs
python -m skcompose.analysis.report \
  --results results/main/shard0.jsonl --results results/main/shard1.jsonl \
  --factors prove,root,subtract,tester \
  --tasks results/test_tasks.txt --cells 16 --seeds 3
```

This was verified to reproduce the results **on a machine that did not produce the data**. Full setup, serving and run instructions are in [REPRODUCE.md](REPRODUCE.md).

## 6. Integrity rules this project actually followed

- The estimator, weights, margin and analysis code were committed **before** any test-split outcome was read (`25c0dd8`, an ancestor of the freeze commit).
- The analysis driver **refuses** to analyse an incomplete or duplicated grid rather than estimating on it.
- Two claims were **withdrawn after checks written to test them**: a per-skill heterogeneity story killed by a selection-free omnibus test, and a factual misreading of a confidence interval.
- Three gate runs and both halves of the instrument gate are reported, including the one that sat at the lower bound.
- No number in the documents was typed by hand; a regression test asserts the prompt preamble contains no strategy advice, because strategy is the treatment.
