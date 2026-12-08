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

## The methodological contribution, stated generally

The paper's most transferable result is not the null but the diagnosis of it. In a task-blocked $2^k$ factorial ablation:

> The all-off cell is measured with the same noise as any other cell but enters **every** contrast. If it lands low by $\delta$, the design reports main effects up by $\delta/2^{k-1}$, two-way interactions down, an all-on-versus-none contrast up by $\delta$, a *saturating* dose curve, and a positive "departure from additivity" — **a fully coherent narrative with no true effect behind it.**

Quantified by 20,000 simulated true-null replications (`analysis/corner.py`): with the corner drawn from our actual 3/74, the bundle contrast is nominally significant **21.3 %** of the time and reaches +8 pp **24.2 %** of the time; with the corner estimated from the pooled 13/149 those fall to **7.3 %** and **6.4 %**. The corner-free estimator is exactly invariant to the cell, and the simulated propagation slopes reproduce the algebra to three decimals (−0.1239 against −1/8; −0.9943 against −1).

**Two cheap remedies for anyone running this design:** measure the all-off cell on a larger sample than the rest of the grid, or fit the factorial excluding it and report both numbers.

## Upstream contribution

The study's transferable output was returned to the library it measured: **`cursor/plugins#1467`** adds four measurement traps to pstack's `eval` playbook (per-task floor dilution, stop-reason confounding, shared-baseline leverage in factorial designs, seed replay). Seven added lines, no skill text changed, and the repo's own `check-pstack-docs.mjs` reports the same pre-existing problems before and after.

It is deliberately **not** a claim about pstack. The study measured pass rates on short verifiable exercises where 13 of 25 tasks could not respond; pstack claims less but higher-quality code over long real tasks, which this design cannot see. What transfers is how to avoid mis-measuring an agent eval, not a verdict on the library.
