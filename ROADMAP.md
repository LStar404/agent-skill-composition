# Roadmap

Ordered by what unblocks the most work. Nothing here is a promise; it is re-ordered whenever evidence says so, and re-ordering is recorded in [RESEARCH_LOG.md](RESEARCH_LOG.md).

## Now (blocking everything)

1. **Get one model serving reliably.** Dense `Qwen3-8B` is downloading; serve it on one 3090 (`--gpu-memory-utilization 0.85`, 16k context), verify a completion and measure throughput at concurrency 1/8/16. Then `Qwen3-14B` (TP=2) as the primary if 8B proves too weak. The 30B-MoE route is abandoned (see [FAILURES.md](FAILURES.md#f1)).
2. **Run the Stage 0 pilot** (E3 in [EXPERIMENTS.md](EXPERIMENTS.md)) and record the go/no-go outcomes, including the per-rollout wall-clock that sets the real budget.
3. **Measure first, estimate later.** Replace every "~" in the budget with a measured number from the pilot.

## Next (makes the science possible)

4. **Grow the task pool to ≥100 tasks in the 0.2–0.8 difficulty band.** The Python polyglot set gives only 33 valid tasks (E0). Two options, in order of preference:
   - a) install `node`, `go`, `rustup` and a JDK under `$HOME` (no sudo needed) and enable the other 165 polyglot exercises — same task family, so the pool grows without changing what is being measured;
   - b) add a second Python suite with in-repo data (HumanEval-style), accepting a likely higher pass rate and heavier filtering.
   Multi-language must not happen by weakening the verifier: every added language gets the same gold-passes / stub-fails self-check.
5. **Write the control ladder** (E6): L1 filler, L2 generic, L4 inverted, L5 shuffled for each factor skill, hand-written for L4 and L2, mechanically produced for L1/L5, all passing `skills.assert_matched`. The inverted version must never be produced by the model under test.
6. **Preregister** (H1–H3, the analysis scale, the equivalence margin, exclusion rules) in `PREREGISTRATION.md`, tagged in git, then freeze the test split.

## Then (the experiment proper)

7. **Main factorial** (E5): 4 real + 2 placebo factors, tasks as blocks, seeds paired.
8. **Second model** for the capability axis (8B vs 14B) at the same grid — this is what turns a single-model result into a general claim.
9. **Ordering study** (new, cheap): same subset, permuted injection order. Tests whether the position of a skill in the prompt matters as much as its presence, which is a direct challenge to the "set function" framing and therefore worth doing as a *falsification* of our own model.
10. **Theory paper-side**: submodularity, the load/dilution model, and what it predicts about the optimal subset size (see [THEORY.md](THEORY.md)).

## Later (only if the earlier stages produce signal)

11. **Predictive harness** — predict $m(A)$ from skill-text features (conflict, redundancy, complementarity) and validate out-of-sample on held-out pairs.
12. **Adaptive selection** — budget-constrained subset selection using the fitted model; compare against greedy, against all-skills, and against random subsets of equal token cost.
13. **Self-evolving harness** — let the agent rewrite/prune its own skill set from trajectories; the composition machinery built here is what makes "did the evolution work?" measurable rather than anecdotal.
14. **Paper draft** — target ICML/NeurIPS; the strongest current framing is the placebo-controlled decomposition, with interaction structure as the second result.

## Explicitly deferred

- Any fine-tuning or weight modification (out of scope by the research question).
- Frontier-model API experiments (no budget authorised; would also change the object of study).
- Reproducing pstack's full 60-skill library in context: 196 KB ≈ 56 k tokens does not fit alongside a task, which is itself a finding about skill libraries (see [RESEARCH_LOG.md](RESEARCH_LOG.md)).
