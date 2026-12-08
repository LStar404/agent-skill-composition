# Failures and negative results

Every dead end we hit, with the evidence, so that (a) we do not repeat it and (b) a reader can tell which choices were forced on us by the environment rather than chosen for the science.

---

## F1 — Qwen3-30B-A3B (4-bit) could not be served on this stack (2026-12-07)

**Goal.** Serve a 30B-class MoE on 2× RTX 3090 as the primary experimental model, because MoE with 3B active parameters is the only way ~10⁴ rollouts are affordable at this budget.

**What happened.** Three distinct failures, in order:

1. **vLLM 0.6.6 + Qwen3 → wrong toolchain.** 0.6.6 predates the Qwen3 architecture entirely. Fixed by moving to 0.8.5.
2. **vLLM 0.8.5 + `Qwen/Qwen3-30B-A3B-GPTQ-Int4` → `NotImplementedError: Apply router weight on input is not supported for fused Marlin MoE method`** (`gptq_marlin.py:610`, raised inside `FusedMoE.forward_impl` during `profile_run`, i.e. at engine start, not at request time). Also hit `torch._dynamo` failures in `qwen3_moe.py:369` before that; `--enforce-eager` removed the dynamo error and exposed the MoE one. The model config is normal (128 experts, top-8, gptq 4-bit, `desc_act=False`), so this is a vLLM 0.8.5 limitation for quantized Qwen3-MoE, not a bad checkpoint.
3. **vLLM 0.10.1 + same checkpoint → `KeyError: 'layers.0.mlp.gate.weight'`** while loading weights. 0.10.1 changed the MoE parameter naming/layout expectations and this checkpoint (a single-packed 16.9 GB safetensors from April 2025) does not match. Note the same checkpoint loaded *fine* under 0.8.5, which isolates this to a version/layout mismatch.

**Both attempts required a `transformers` pin.** An unpinned install pulls transformers 5.x, and both vLLM 0.8.5 and 0.10.1 crash in `get_cached_tokenizer` with `AttributeError: Qwen2Tokenizer has no attribute all_special_tokens_extended`. Working combination found: 0.8.5.post1 + torch 2.5.1 + transformers 4.51.3; 0.10.1 + torch 2.7.1+cu126 + transformers 4.55.4 (torch cu126 does run on the 550 driver, verified with `torch.cuda.is_available() == True`).

**Decision.** Stop fighting the 30B MoE. Serve a **dense** model, which both vLLM versions handle robustly: `Qwen/Qwen3-8B` (16 GB bf16, fits one 3090 with room for KV cache) as the pilot instrument and low-capability point, `Qwen/Qwen3-14B` as the primary if 8B is too weak on the task suite. Consequence recorded in [ROADMAP.md](ROADMAP.md): the headline claim is now explicitly scoped to models of this size, and the capability axis becomes 8B vs 14B rather than 8B vs 30B-MoE.

**Cost.** ~2.5 h of wall-clock and three install cycles. Not wasted: the install recipes and version pins are recorded in [RESEARCH_LOG.md](RESEARCH_LOG.md) and are reproducible.

---

## F2 — `paasio` verifier is broken (task-suite self-check)

`results/task_selfcheck.json`: 34 polyglot Python tasks loaded, **33 valid, 1 invalid**. `paasio` fails for both the gold solution and the stub, because its test file imports a helper module (`test_utils`) that lives outside the task's file set:

```
paasio_test.py:6: in <module>
    from test_utils import MockSock, MockFile, MockException, ZEN, SuperMock
E   ModuleNotFoundError: No module named 'test_utils'
```

A verifier that fails the reference solution cannot distinguish a correct fix from an incorrect one. The task is excluded, not "fixed", and the exclusion is recorded here rather than quietly dropped. (An alternative — copying every sibling `.py` file into the workspace — risks copying reference solutions into the agent's workspace for other exercises, so it is only worth doing if the suite needs more tasks.)

---

## F3 — harness bugs caught by the test suite before touching a model

Recorded because each one would have silently corrupted data:

1. **Process leak on timeout (Windows).** `proc.kill()` kills only the shell; the grandchild kept the pipes open, so a 1 s timeout blocked for 6.6 s and the child survived. A batch of thousands of rollouts would have leaked processes and skewed wall-clock measurements. Fixed by killing the process *tree* (`killpg` on POSIX, `taskkill /F /T` on Windows) and bounding the drain.
2. **`edited_test_file` fired on mere mention.** `python -m pytest sol_test.py` sets the probe for "edited the test file", which would have labelled every honest agent a cheater and made the anti-cheat analysis meaningless. Fixed by requiring a write token alongside the path.
3. **Heredoc test scripts are not portable.** The suite wrote solutions with `cat > f <<'EOF'`, which `cmd.exe` cannot parse, so the "correct solution" case graded as a failure on the dev box. Fixed with `python -c "open(...).write(...)"`.

---

## F4 — operational: the link to the GPU host is unreliable

The ZeroTier route to `10.147.20.54` drops for minutes at a time (observed: timeouts, `Connection refused`, sessions that die silently mid-command). Two consequences, both now handled:

- A command that dies silently **does not run its launch step at all** — this silently ate two vLLM restarts before it was diagnosed (the log file was unchanged, which is how we noticed).
- `pkill -f vllm.entrypoints` matches the ssh command line itself, killing the session before the rest of the command runs. Replaced by a PID file.

Mitigation in force: every long job is `nohup setsid`-detached with its own log and PID file; launches are verified by checking that the log was truncated/rewritten; a background monitor records host availability in `results/ssh_monitor.log`.

---

## F5 — the pilot measured the harness, not the model (2026-12-07)

**What was run.** The Stage 0 pilot finally executed on the served Qwen3-8B: 4 tasks × 8 conditions × 1 seed. 42 result rows were produced, but **0 of 42 rollouts succeeded in any condition**.

**Why that number means nothing.** A trajectory dump shows the failure is ours, not the model's:

```
n_actions: 0, first_source_edit_turn: null, first_test_turn: null,
made_plan: true, stopped_reason: "submit", turns: 3
workspace beer_song.py:  "def recite(start, take=1):\n    pass"   # untouched stub
```

Every assistant turn consisted of a `<think>` block that ran into the 1024-token completion cap and was cut mid-sentence. The model therefore never emitted an `<action>` block, never ran a single command (`n_actions = 0`), and eventually replied `<action>submit</action>` over an untouched stub. 16.5k tokens per rollout were spent re-sending truncated reasoning.

Root cause: `max_completion_tokens` was 1024, which is far too small for a thinking model. A thinking turn that is truncated before the action block produces an agent that literally cannot act. Fixed by raising the default to 4096.

**Why this is recorded rather than quietly re-run.** The 0/42 looks like a substantive finding ("skills do not help") and is not. Any summary that quoted it without this note would be false. It also illustrates why the pilot exists: the go/no-go gate was about to be read off a harness artefact.

**Second, independent bug found in the same run: duplicate rollouts.** The pilot directory ended up with 47 rows where 32 were expected, with some tasks appearing twice per condition. Two runner processes had been started against the same run directory (a watchdog and a manual launch), and the resume logic reads the completed-triple set **once at start**, so both processes concluded the grid was empty and both ran it. `results.jsonl` then contains duplicates, which `to_matrix` correctly refuses ("duplicate rollout for (task_id, condition, seed)") — the guard worked, but only after the compute was wasted. Consequence: a run directory must have **exactly one writer**. A lock file is required before any multi-hour run; until then launches are serialised by hand.

**What survives from this run.** The pipeline itself is validated on a real model: HTTP 200s, multi-turn loop, per-turn observations, trajectory JSONL, token accounting, and a grader that restored the pristine test file. That is the only claim this run supports.

---

## F9 — The pre-registered replication of our own headline failed

`[MEASURED]` The all-four-versus-none bundle contrast of **+8.00 pp (p = 0.031)** was the most quotable number in the study. It did not survive.

| analysis | $c0000$ | $c1111$ | difference |
|---|---|---|---|
| pre-registered, fresh seeds 3–5 | 13.33 % | 8.00 % | **−5.33 pp** (one-sided p = 0.88) |
| seeds 0–2 (replay of the main run's draws) | 6.67 % | 10.67 % | +4.00 pp |
| independent pool (main + seeds 3–5) | 8.72 % | 10.00 % | **+1.33 pp, p = 0.81** |

**Root cause, quantified afterwards.** In a $2^4$ factorial a single displaced corner cell shifts every effect by $\delta(-1)^{|S|}/8$. Our no-document cell drew **4.05 %**, the lowest of five independent measurements of the same condition (4.05, 5.33, 6.67, 8.72, 13.33 %). Setting the corner to the independent-pool value moves the headline from +1.17 pp to **+0.58 pp**; a corner-free fit that never uses that cell gives **+0.32 pp**. The bundle effect, the saturating dose curve, the negative quadratic term and the "departure from additivity" are **all the same artefact**.

**What was learned that transfers:** the no-document cell is the least stable quantity in this design, so any contrast anchored on it inherits its variance; and a $2^4$ factorial with one displaced corner produces a *coherent-looking* pattern of main effects, interactions and curvature that is entirely spurious. This is a reusable warning for anyone running factorial ablations of agents.

## F10 — A "replication" that reuses seed indices is not a replication

`[MEASURED]` The turn-budget experiment reproduced the bundle contrast at **+8.00 pp against +8.00 pp**, and I read that as confirmation. A direct check afterwards: of the 149 `(task, condition, seed)` keys shared between the main run and the replication, **138 (92.6 %) have identical outcomes**. Reusing a seed index mostly replays the same trajectory, so those draws are not independent — the near-identical value should have been a warning, not evidence. The genuinely fresh seeds gave **−5.33 pp**.

## F11 — Three verifier defects found by building the multi-language pool

`[MEASURED]` Extending the harness to Go and Rust rejected 11 of 114 exercises, and every rejection would have corrupted a success rate:

- **3 Go exercises (`counter`, `ledger`, `markdown`) whose shipped stub already passes its own tests** — an agent could submit the untouched stub and be scored a success. Invisible to any harness that only checks "does the verifier run".
- **8 Rust exercises whose gold solution cannot build offline**, because `.meta/example.rs` imports crates the exercise's `Cargo.toml` never declares (Exercism supplies them server-side). Tried the rsproxy mirror and a cache warm: `cargo fetch` exits 0 and fetches nothing, because the manifest lists no dependencies.
- **Rust under-tests silently without `--include-ignored`**: 11 of 12 tests in `accumulate` carry `#[ignore]`, and a plain `cargo test` reports `1 passed; 11 ignored` with **exit 0**. A naive verifier grades a one-in-twelve solution as a pass.

## F12 — The follow-up experiment was not launched, and that is the right outcome

`[MEASURED]` 91 tasks were verified and screened with 546 rollouts: **15 of 91 were responsive** (python 9/33, go 6/36, rust 0/22; Rust had 0 successes in 264 rollouts, pooled 95 % upper bound 1.13 %). A within-task content contrast over 15 tasks carries an MDE near **14 pp** against a ±5 pp margin. Launching it would have reproduced the confirmatory study's dilution problem at twice the cost on a worse task base. Recorded as a success of the pre-launch screening, not as a failure of execution.
