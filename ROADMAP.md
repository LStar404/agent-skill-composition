# Roadmap

Rewritten after the confirmatory result (see [RESULTS.md](RESULTS.md)). The order below is now driven by what the data showed, not by what was planned before it.

## What the result changed

The pre-registered per-document effect is **+1.17 pp, equivalent to zero within ±5 pp** (MDE ≈2.1 pp). Three facts from the same run determine what is worth doing next:

1. **13 of 25 test tasks were never solved** by the instrument under any of the 16 conditions. Over half the task budget bought no information about skills.
2. **Per-document effects did not differ** (omnibus $F(3,22)=2.19$, $p=0.12$), so nothing here identifies a "good" document.
3. In the exploratory arm, real documents did **no better than length-matched generic filler** (all three point estimates negative), while generic filler was slightly better than an empty slot.

Together those point at one conclusion: **the instrument, not the skills hypothesis, is the binding constraint at this scale.**

## 1. Immediate (finish this study)

1. **Complete the inverted-direction arm** (300 rollouts, running) and report it as exploratory. Its purpose is the direction test: if flipping a document's directives moves success the same way as the original, then even the small non-significant effects cannot be attributed to meaning.
2. **Write the paper** from `PAPER.md` — pre-registered negative result, with the instrument failure taxonomy as its methods contribution.
3. **Archive** the raw runs, the frozen preregistration and the report JSON alongside the repo.

## 2. The next study the result motivates (highest value)

**Put the length-matched control inside a factorial.** The exploratory placebo contrast has standard errors of 5–6.5 pp because each arm is a single cell; the factorial contrast has 0.72 pp. A 2⁵ design that crosses four real documents **with four length-matched placebos** would give the content-vs-length question the same 1/16 weight advantage the primary contrast had, converting the current exploratory hint into a testable claim. This is the single most defensible follow-up and it reuses the entire harness.

Preregistration for it must fix: the placebo contrast as the *primary* estimand, the same TOST margin, and a fresh task set (the 25 test tasks are now spent).

## 3. Fix the task pool before anything else is measured

The floor problem is now quantified: **52 % of the frozen test split was unsolvable**. Options, in order of preference:

- **Screen for responsiveness before freezing.** Run the empty condition on a large candidate pool, keep only tasks with 0.15 ≤ p̂ ≤ 0.85 under the instrument, then split. This is the single largest power gain available and costs one cheap screening run.
- **Raise the instrument's competence** for these tasks: more turns (the cap was still binding at 16 for 13/23 gate rollouts), larger completion budget, or a stronger model. Note the tension: a stronger model may raise the ceiling and shrink effects, and this study cannot resolve that trade-off with one model.
- **Grow the pool** so that even a 50 % floor rate leaves ≥100 responsive tasks. Multi-language polyglot expansion (node/go/rust/JDK installed under `$HOME`, no sudo) is the cheapest route and needs no new construct-validity argument.

## 4. Questions this study deliberately did not answer

- **Interaction structure.** The 16-cell grid estimates all pairwise Möbius terms, but at 25 tasks the pair intervals are ≈±12 pp. Nothing was claimed. A pool of ≥100 responsive tasks would make a pooled interaction test worth running.
- **Ordering.** Injection order is fixed by design (a stated limitation). A cheap, high-value variant: same subset, permuted injection order, tested on responsive tasks only — it directly tests the "set function" framing this work assumes.
- **Dose–response.** Context length was treated as a nuisance (the placebo arm) rather than as a manipulated variable.
- **Cross-model transfer.** One model. Whether a 5–10 pp effect exists on a stronger model is open, and it is the question most readers will ask first.

## 5. Explicitly abandoned, with reasons

- **30B-class local model as the primary instrument.** Three serving stacks failed (see [FAILURES.md](FAILURES.md#f1)); not revisited without a hardware or vLLM change.
- **Thinking mode for the confirmatory design.** At 32 k context, one 3090 gives 1.29× concurrency, so the full grid is ≈210 GPU-hours serially. Excluded as deviation D2.
- **HumanEval as a power source.** Structurally insensitive to behavioural skills, and pooling an inert stratum *lowers* power. It was demoted to a negative-control stratum and then dropped at freeze.
- **A ±3 pp equivalence claim on 25 tasks.** It needs ~107 tasks; the pivot to the factorial estimator was what made 25 tasks adequate for a ±5 pp claim.
