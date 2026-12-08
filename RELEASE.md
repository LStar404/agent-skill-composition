# Release v1.0 — frozen study

Frozen at the close of the study. Everything reported in [RESULTS.md](RESULTS.md) and [PAPER.md](PAPER.md) is regenerable from the archived rollouts in `results/` by the commands in [README.md](README.md).

## What this release contains

| | |
|---|---|
| Pre-registration | `PREREGISTRATION.md`, frozen at commit `c5580eb` before any test-split outcome was read; deviations D1–D7 disclosed in-file |
| Confirmatory run | 1,200 rollouts, 25 tasks × 16 cells × 3 seeds, 0 missing / 0 duplicate keys |
| Exploratory arms | 600 rollouts (length-matched placebo and inverted-direction) |
| Turn-budget experiment | 150 rollouts, `max_turns` 16 → 48 on two cells |
| Pre-registered replication | 300 rollouts, 6 seed indices on two cells |
| Screening study | 546 rollouts over 91 verified Go/Rust/Python tasks |
| **Archived rollouts** | **2,947**, with the exact sampler, probes, stop reason and layer per rollout |
| Tests | 159, no GPU required |
| Analysis modules | 12, including the estimator, the gate decomposition, the corner sensitivity and the screening selector |

## The five claims withdrawn or narrowed during the study

Recorded here because the record of what was *not* claimed is part of the result.

1. **"Tight null"** — withdrawn. The margin is diluted by 13 floor tasks, the zeros inflate the degrees of freedom, and the point estimate leans positive.
2. **"The interesting variance is between documents"** — withdrawn. A selection-free omnibus test gives $F(3,22)=2.19$, $p=0.118$.
3. **"Generic filler beats the real documents"** — withdrawn. The matched-control arms differ by 5–8 pp in baseline *between runs*, and a difference-in-differences reverses every sign.
4. **"The turn budget is the binding constraint"** — narrowed. Raising it doubled submission and moved success by ≈1.4 pp; the binding constraint moved to the token cap.
5. **"+8 pp bundle effect"** — refuted by its own pre-registered replication (−5.33 pp on fresh seeds; +1.33 pp on independent data, $p=0.81$). The cause is a single displaced corner cell, quantified in RESULTS §14.

## Two corrections of fact, both in-file

- A per-skill confidence interval was misread in the first draft of RESULTS; corrected with explicit disclosure.
- The probe analysis reported a one-sided TOST component as a two-sided p-value and counted eight probes where six produced a test; corrected, and the effect no longer survives Bonferroni.

## What would make this wrong

- **A larger responsive task pool.** Everything here is scoped to a suite where 13 of 25 tasks could not move. On 40+ responsive tasks the same design would be far more sensitive.
- **A stronger instrument.** Untested. A more capable model may raise the ceiling and shrink the effect, so the direction is not obvious.
- **A different document library.** These are four `principle-*` documents from one corpus; the estimand does not generalise to skills as a class.
