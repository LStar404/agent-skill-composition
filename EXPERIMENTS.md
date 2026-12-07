# Experiments

A record of what was run, with the config that produced it. Designs that have not been run are marked `PLANNED`; anything with numbers lives in [RESULTS.md](RESULTS.md) and is generated from `results/`, never typed by hand.

Machine: `ssh jiajian@10.147.20.54`, 2× RTX 3090 (24 GB), 64 cores, Ubuntu, driver 550.120. Work dir `~/research`. Serving through vLLM's OpenAI-compatible API (`http://127.0.0.1:8000/v1`).

---

## E0 — Task-suite verification (`[MEASURED]`, run 2026-12-07)

**Why.** A task whose verifier passes the *stub* or fails the *gold* solution cannot measure skill effects; it measures nothing. This check runs before any model is involved.

**What.** `tasks.selfcheck` on all polyglot Python exercises: each task is materialised twice in a throwaway workspace, once with `.meta/example.py` written over the stub (must PASS) and once pristine (must FAIL).

**Result.** 34 tasks loaded, **33 valid**, 1 invalid (`paasio`, imports a helper module that is not part of the task's file set). Raw record: `results/task_selfcheck.json`. See [FAILURES.md](FAILURES.md#f2).

**Consequence.** The usable Python task pool is 33. That is far too small for the main design (see the power table in `analysis.summary.power_table`), so multi-language expansion or a second source is a prerequisite for the main experiment — see [ROADMAP.md](ROADMAP.md).

---

## E1 — Serving bring-up (`PLANNED`→ blocked by F1)

Three stack configurations were attempted; all failed on Qwen3-30B-A3B 4-bit. Details and evidence in [FAILURES.md](FAILURES.md#f1--qwen3-30b-a3b-4-bit-could-not-be-served-on-this-stack-2026-12-07).

| Stack | Model | Outcome |
|---|---|---|
| vLLM 0.6.6, torch 2.5.1 | — | Qwen3 not supported (architecture predates) |
| vLLM 0.8.5, torch 2.6.0, transformers 4.51.3 | Qwen3-30B-A3B-GPTQ-Int4 | loads weights; `NotImplementedError: Apply router weight on input is not supported for fused Marlin MoE` |
| vLLM 0.10.1, torch 2.7.1+cu126, transformers 4.55.4 | same | `KeyError: 'layers.0.mlp.gate.weight'` at weight load |

**Fallback in progress:** dense `Qwen/Qwen3-8B` (bf16, 16 GB), then `Qwen/Qwen3-14B`.

---

## E2 — Pipeline smoke test (`[VERIFIED]`, no model)

`tests/test_runner_e2e.py` drives `runner.main` with `--dry-run` over a synthetic 2-task suite and 4 conditions, then re-runs to prove resume, then corrupts the results file to prove tolerance. This is the contract that a multi-hour GPU run will not lose work; it is checked in CI-style on every commit.

---

## E3 — Stage 0 pilot (`PLANNED`)

**Purpose.** Go/no-go, not hypothesis testing. Establish (i) that the model can actually complete these tasks at a mid-range rate, (ii) that any skill moves anything at all, (iii) whether behavioral probes move in the predicted direction, (iv) a real per-rollout time so the main budget can be computed from measurement rather than estimate.

**Design.** `configs/designs/pilot_3factor.yaml`: 2³ = 8 conditions over three real principle skills —
`prove` = `principle-prove-it-works`, `root` = `principle-fix-root-causes`, `subtract` = `principle-subtract-before-you-add`.
Injected block sizes: 205, 289 and 246 proxy-tokens, i.e. 740 for all three — small enough that context pressure is not a confound, a deliberate property of using `principle-*` skills.

**Grid.** 4 tasks × 8 conditions × 1 seed = 32 rollouts (`configs/pilot.yaml`), `max_turns=12`, `token_cap=120k`, temperature 0.7.

**Decision rule (fixed before running).**
- If the no-skill condition scores ~0% or ~100% on a task, that task is too hard/easy and is dropped from the calibration pool (recorded, not silently).
- If no condition moves the outcome at all, the write-up pivots to the *compliance* result (do probes move while success does not) rather than pretending a null effect is a finding about composition.
- If probes do not move for ≥4 of 6 skills, the model is treated as too weak to be a valid instrument and the primary model switches to Qwen3-14B (this is gate G3).

---

## E4 — Difficulty calibration and dev/test split (`PLANNED`)

Run the no-skill condition on every candidate task (multiple languages if available) with several seeds, keep tasks with pass rate in [0.2, 0.8], then split dev/test 30/70 stratified by pass rate and source. **The test split is frozen and not touched until the analysis plan is preregistered.** No model selection, skill selection or hyper-parameter choice may look at test-split outcomes.

---

## E5 — Main confirmatory run (`RUNNING`, launched 2026-12-08 01:41 local)

**Pre-registered** in [PREREGISTRATION.md](PREREGISTRATION.md) and frozen at commit `c5580eb` (UTC 2026-12-07T17:52:35Z) before any test-split outcome was read (deviation D5 discloses that the run itself started 11 minutes before the freeze, and states precisely what was and was not inspected).

**Design.** 2⁴ full factorial over four real skills — `prove` (`principle-prove-it-works`), `root` (`principle-fix-root-causes`), `subtract` (`principle-subtract-before-you-add`), `tester` (`principle-test-behavior-not-implementation`) — giving 16 cells per task. Four factors rather than three because the pre-registered Appendix B weights $a_c=(k_c-2)/2^k$ are a proper contrast only when $k=4$; with three factors the literal weights sum to −0.5 and the estimator would silently absorb half the baseline. $\sum a_c^2 = 1/16$ verified numerically.

**Grid.** 25 frozen test tasks × 16 cells × 3 seeds = **1200 rollouts**, sharded 13/12 by task across two replicas (Qwen3-14B-AWQ on ports 8000/8001, vLLM 0.10.1, 24 576 context, prefix caching, thinking off). 3 workers per replica.

**Frozen protocol.** Preamble states grading facts only (no strategy, which is the treatment); one `<action>` bash block per turn; submit grades the workspace immediately; pristine tests restored before grading; one-shot no-op-submit guard; caps `max_turns = 16`, `max_completion_tokens = 2048`, `max_observation_chars = 2000`.

**Estimator.** Appendix B task-level contrast $D_t=\sum_c a_c\bar y_{tc}$, $t_{24}$ interval, plus the pre-registered TOST equivalence at 5 pp. Implemented and tested in `src/skcompose/analysis/factorial.py` (commit `25c0dd8`, an ancestor of the freeze), which **refuses** rather than estimating when cells are missing or keys are duplicated.

**Discipline in force.** No interim look: nothing about test-split outcomes is computed until all 1200 rollouts are collected (preregistration §8). Progress is monitored only by completed-row count and infrastructure-error count, neither of which reveals an outcome.

**Run directories.** `runs/main_s0` and `runs/main_s1` on the host (results JSONL + per-rollout trajectories + workspaces). Merge for analysis with `analysis.factorial.load_run([...])`, then `validate_grid(...)` (expect 25×16×3 unique keys) before anything else.

---

## E6 — Exploratory placebo and inverted arms (`QUEUED`, after E5)

Three of the four factorial skills have hand-written length-matched controls: `prove`, `root`, `subtract` (`SKILL.l2.md` generic and `SKILL.l4.md` inverted, each within 0.81 % of the real document's length with matching structure). The fourth, `tester`, has none — recorded as a scope limit, not an oversight.

Run as **separate layers** with the ablation design (`configs/designs/ablation_3factor.yaml`: `c_empty` + one single-skill cell per factor = 4 conditions), one run per layer:

- `--layer generic` → length-matched placebo arms (300 rollouts: 25 tasks × 4 conditions × 3 seeds)
- `--layer inverted` → flipped-directive arms (300 rollouts)

These are analysed by `single_block_contrasts`, which forms the real-vs-control difference **within task** so task difficulty cancels. They are **exploratory**: they can suggest that document *content* matters rather than mere presence or length, but they cannot establish it, and they cover three of the four skills.

---

## Conventions for every run

- One directory per run: `results/<run-id>/{results.jsonl, trajectories/, workspaces/}`.
- `run-id` embeds the model and the design, e.g. `pilot-q3-8b-3f-s1`.
- Never re-use a run directory across models or designs; resume is by (task, condition, seed) and would silently mix them.
- Record the git commit of `skcompose` used, in `RESULTS.md`, next to the numbers.
