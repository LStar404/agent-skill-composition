# Roadmap

Written after the study closed. The confirmatory null held, the exploratory positive finding failed its own replication, and two follow-up experiments were designed, run, and used to kill or constrain ideas rather than to promote them. What remains is written in the order it should be attempted.

## Where the study ended

| finding | status |
|---|---|
| Per-document effect **+1.17 pp** (90 % CI [−0.07, +2.40]) | **pre-registered, equivalent to zero within ±5 pp** |
| All-four bundle **+8.00 pp** (p = 0.031) | **refuted by pre-registered replication** — fresh seeds gave −5.33 pp; pooled 900 rollouts gives +3.68 pp, p = 0.16 |
| 13 of 25 tasks solved 0/624 | measured; the instrument's competence band |
| Success gated on submission (19.1 % submit; 52.4 % vs 1.2 %) | measured; the documents do not move the gate (−0.33 pp) |
| Turn budget 16 → 48 on two cells | submission doubled, success +1.4 pp, constraint moved to the 200 k token cap |
| 15 of 91 verified tasks responsive (Rust 0/264) | measured; the content-vs-length follow-up was **not launched** |
| Matched-control arms | confounded by a 5–8 pp run-level shift; content question **unresolved** |

## 1. Before any new claim: measure the instrument first

Every expensive lesson in this study came from not doing this.

- **Screen for responsiveness on a large candidate pool before freezing a design.** One empty-condition rollout per task is enough to discard the floor; this study burned 52 % of its design on tasks that could not move.
- **Report the stop-reason distribution next to every success rate.** "81 % of trials never reached an answer" changes what a success rate means, and it is one field away in the logs.
- **Measure the no-document baseline more than once.** In this harness it ranged 4.1 %–13.3 % across five measurement sets; every contrast anchored on it inherits that variance, and the study's most quotable number died of it.
- **Never call a re-measurement with the same seed indices a replication.** The turn-budget run reproduced +8.00 pp against +8.00 pp and it meant nothing.

## 2. The experiment that is now clearly worth running

**The content-versus-length question, with the control inside the factorial.** It is the only one of the original scientific questions this study could not answer, and the harness now has the mechanism (`condition_layers`, verified: `c_allctrl` at layer `generic` injected 739 tokens against `c_allreal`'s 741, in the same run). It needs a task pool that this instrument can actually move — at least 40 responsive tasks — which is a pool problem, not a design problem. Section 3 is the prerequisite.

## 3. Fixing the pool

The floor is now quantified and reproducible: 0/624 on 13 tasks, 0/264 on Rust, 15 of 91 responsive after verification. Options in order of preference:

1. **Screen a large candidate pool with the empty condition, then split.** Cheapest possible gain: ~1 h of inference turns a 33-task pool of unknown responsiveness into a 100-task pool of known responsiveness.
2. **Easier-than-polyglot-practice tasks.** The standard Exercism set gave 12 of 25 responsive; the polyglot practice set gave 15 of 91. That difference is the competence band, and it is the single most useful number this study produced for planning.
3. **A more capable instrument.** Untested here and honestly not the next step — a stronger model may raise the ceiling and shrink effects, and this study cannot resolve that trade-off with one model.

## 4. Questions deliberately left open

- **Interaction structure.** The 16-cell grid estimates all pairwise Möbius terms, but at 25 tasks the pair intervals are ≈±12 pp. Nothing was claimed and nothing should be.
- **Ordering.** Injection order is fixed by design. A cheap high-value variant: same subset, permuted injection order, on responsive tasks only — it directly tests the "set function" framing this work assumes.
- **Cross-model transfer.** One model. Whether a 5–10 pp per-document effect exists on a stronger model is the question every reader will ask and this study cannot answer.
- **The attenuation factor.** §12 of RESULTS estimates that the observed per-document effect is roughly five times smaller than the effect among trials that reach a submission. That rescaling is descriptive, not causal — submission is an outcome, and an unchanged submission *rate* does not imply the same trials submit.

## 5. Abandoned, with reasons

- **30B-class local model as the primary instrument.** Three serving stacks failed; not revisited without a hardware or vLLM change.
- **Thinking mode for the confirmatory design.** At 32 k context one 3090 gives 1.29× concurrency, so the full grid is ≈210 GPU-hours serially.
- **HumanEval as a power source.** Structurally insensitive to behavioural skills; demoted to a negative control and dropped at freeze.
- **Java and C++ verifiers.** Java needs a pre-warmed gradle cache and C++ a cmake+catch toolchain; Go and Rust already cost three measured verifier defects between them and the pool still came out at 15 responsive tasks.
- **A ±3 pp equivalence claim on 25 tasks.** Needs ~107 responsive tasks.
