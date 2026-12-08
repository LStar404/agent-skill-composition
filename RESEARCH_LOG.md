# Research log

Chronological, append-only. Every entry states what was **actually done and verified**, not what was planned. Claims are tagged:

`[VERIFIED]` checked by running something · `[MEASURED]` a number read from a run · `[OBSERVED]` preliminary, small n · `[CONJECTURE]` untested reasoning · `[SPECULATION]` guess offered for future work.

---

## 2026-12-07 — Round 1: infrastructure, literature scan, harness scaffold

### Literature: the gap

`[VERIFIED]` Read abstracts/full text of three papers that define the current frontier, plus the pstack source:

1. **SkillRSI** — *Rethinking Agent Skill Orchestration: Do we Need to Compile Skills Before Each Execution?* (arXiv:2612.07398, PKU, Dec 2026). Compiles skill-guided trajectories into one "prefab" per task type. Relevant side-findings it reports: skill gains shrink toward the no-skill baseline on hard settings; **length-matched placebos reproduce much of the measured gain**; retrieval precision collapses as the library grows.
2. **An Empirical Study of Agent Skills' Downstream Utility** (arXiv:2610.08875, Oct 2026). 87 SkillsBench tasks × 9 model–harness configurations, marketplace corpus of 37,596 skills. Finds **the same skills help some configurations and hurt others on 36.78% of tasks**; organization matters (Stage Plan > use-order; Dependency DAG helps only at 5–6 skills).
3. **The Scaling Laws of Skills in LLM Agent Systems** (arXiv:2605.16508, May 2026). 15 frontier LLMs, 1,141 skills, 3M+ decisions. Routing accuracy decays **logarithmically** with library size (R² > 0.97); "black-hole skills"; joint routing approximately multiplicative *before* state realization.

`[VERIFIED]` Adjacent method families, which all treat skill use as retrieval/ordering over a library: GraSP (dependency graph repaired during execution), Graph-of-Skills, HiSkill (dependency-aware subgraphs), progressive disclosure.

`[CONJECTURE]` The open question is therefore **not** "which skills to retrieve" but: **given a fixed set of skills forced into context, is the success function additive across skills, and is any composition effect semantic or merely extra tokens?** None of the three papers decomposes a forced-injection success function over skill *subsets* into Möbius/ANOVA terms, and none separates semantic content from length with matched controls. This is the gap we are testing (see [HYPOTHESES.md](HYPOTHESES.md)).

### Design review

`[VERIFIED]` A full research-design consultation (opus-5-5) produced the following decisions, recorded here because they shaped everything downstream:

- **Headline pivot.** Lead with the *placebo decomposition* ("is it the words or the tokens?"), and treat composition/interaction structure as the second-order result. Rationale: if placebos reproduce the gain, a composition-only paper collapses; the placebo framing is publishable in either direction.
- **Control ladder** L0 none → L1 off-topic filler → L2 generic advice (all length- and structure-matched) → L3 real skill → L4 inverted (directives flipped, same length) → L5 shuffled tokens. L4 is the decisive direction test: if meaning matters, L3 and L4 must move success in opposite directions.
- **Behavioral probes** are mandatory, to separate "the model ignored the skill" from "the model followed the skill and it did not help".
- **Power.** σ² ≈ 0.25 near p=0.5 → SE(pairwise interaction) = 4σ/√N. To detect a 5 pp interaction on one prespecified pair needs ≈ 12.8k rollouts. Therefore the primary hypotheses must be **pooled** (variance component τ, mean interaction, feature coefficient γ), not per-pair.
- **Design.** Full 2^k factorial, tasks as complete blocks, analysis by linear probability model with task fixed effects and task-clustered SEs; permutation test for the interaction block; report both pp and log-odds because near-ceiling tasks manufacture spurious negative pp interactions.

### Infrastructure

`[VERIFIED]` Remote host `ssh jiajian@10.147.20.54` (passwordless): 2× RTX 3090 (24 GB, idle), 64 cores, 125 GB RAM, 6.7 TB free, Ubuntu, driver 550.120 / CUDA 12.4. **No docker**; `python3` 3.10 and `g++` present, no node/go/cargo/java. HuggingFace egress blocked; ModelScope works, so every download goes through ModelScope.

`[VERIFIED]` Vendored the pstack corpus: 60 skill documents. Total 196 KB ≈ 56 k tokens — **the whole library cannot be injected**. Individual skills 395 B (`principle-exhaust-the-design-space`, ≈110 tokens) to 16 KB (`poteto-help`, ≈4.6 k tokens). The 24 `principle-*` skills are 395–1,408 B, which makes them convenient composable factors.

`[VERIFIED]` Archived at `https://github.com/LStar404/agent-skill-composition`, first commit `ccd86ab`.

---

## 2026-12-07 — Round 2: full pipeline built and tested; serving blocked, then re-routed

### Code (all tested)

`[VERIFIED]` `src/skcompose/` now covers the whole experiment: `types` (Task/Skill/Condition/Rollout), `tasks` (polyglot loader, `verify`, `selfcheck`), `skills` (corpus, byte-deterministic injection, length/structure matching), `sandbox` (process-tree-safe subprocess runner), `prompts`, `llm` (retrying client + MockLLM), `config`, `probes` (compliance probes), `agent` (bash-action loop, grading restores pristine tests), `design` (2^k factorial + ablation, deterministic grids), `runner` (append-only JSONL with fsync, resume, thread pool, CLI), `analysis/stats` (effects-coded design, task-clustered CR0, IRLS logit, Möbius transform), `analysis/summary` (interaction summary with cluster bootstrap and within-task permutation, submodularity verdict, Pareto frontier, power table). **43 tests green.**

`[VERIFIED]` The Möbius transform was checked against brute force: with a synthetic 2×2 design, `m({a,b})` reproduces the raw interaction contrast `(p11−p10)−(p01−p00)` to 1e-9. This is the identity the whole decomposition rests on, so it is verified rather than assumed.

`[VERIFIED]` End-to-end dry run (`tests/test_runner_e2e.py`) builds a 2-task suite, runs 2² conditions, then **re-runs and shows zero duplicates**, then appends a truncated JSON line and shows the runner neither crashes nor loses the completed rollouts.

### Failures found before any model was involved

`[VERIFIED]` Three harness bugs, each of which would have silently corrupted data, are documented in [FAILURES.md](FAILURES.md#f3): a leaked grandchild process on timeout (Windows), `edited_test_file` firing on a mere *mention* of the test file, and heredoc-based test scripts that cmd.exe cannot parse.

### Task suite

`[MEASURED]` Self-check of all 34 polyglot Python exercises: **33 valid**, 1 invalid (`paasio`, missing helper module). Raw: `results/task_selfcheck.json`. The 33-task pool is too small for the main design — growing it is now the second priority after serving (see [ROADMAP.md](ROADMAP.md)).

### Serving

`[VERIFIED]` Qwen3-30B-A3B 4-bit could not be served on this stack in three attempts (vLLM 0.6.6: architecture unsupported; 0.8.5: `NotImplementedError` in fused Marlin MoE; 0.10.1: `KeyError` on MoE gate weight). Full evidence in [FAILURES.md](FAILURES.md#f1). Operational lesson recorded: over this link, a `nohup` launch that dies with the ssh session **does not run at all** (the log file is the tell), and `pkill -f <pattern>` can match the ssh command line itself and kill the session — hence PID files.

`[OBSERVED]` `torch 2.7.1+cu126` does run on the driver-550 host (`torch.cuda.is_available() == True`), so newer vLLM is usable in principle; the blocker is Qwen3-MoE *quantized* support, not CUDA.

`[VERIFIED]` Fallback decision: serve dense `Qwen3-8B` (16 GB bf16, one GPU, leaves ~8 GB for KV cache), then `Qwen3-14B` as the primary if 8B is too weak. The capability axis becomes 8B vs 14B. This scopes the eventual claim explicitly to models of this size — recorded as a limitation rather than glossed over.

`[OBSERVED]` The ZeroTier link to the host drops for minutes at a time (timeouts and `Connection refused` alternating). A background monitor (`results/ssh_monitor.log`) records availability so gaps are visible rather than being mistaken for a hung experiment.

---

## 2026-12-07 — Round 3: control ladder, injection plumbing, and a statistics correction from adversarial review

### Control ladder authored

`[VERIFIED]` Six placebo documents now exist for the three pilot skills: `SKILL.l2.md` (generic advice) and `SKILL.l4.md` (inverted directives) for `principle-prove-it-works`, `principle-fix-root-causes`, `principle-subtract-before-you-add`. They were written by hand (by the reasoning model, never by the model under test — a model-generated inversion would be a circular instrument). `skills.assert_matched` accepts all six: token deviation ≤ 0.81%, identical header counts, bullet counts within 1. The L4 documents are the decisive arm of H0: same length, same register, opposite directives.

### Pipeline gap found and fixed

`[VERIFIED]` The control ladder was **not runnable** before this round: `runner`'s injection function always used the real skill text, and `Rollout` carried no `injected_tokens` field, so the Pareto cost axis (`analysis/stats.to_matrix` reads `injected_tokens`) was silently always zero. Both fixed: `injection.py` resolves a factor's document through a run-level layer with an explicit fallback when a control is missing (never "inject nothing", which would silently collapse a placebo arm into the baseline), the runner recomputes each condition's injected-token cost *at the chosen layer*, and `Rollout` now records `injected_tokens` and `layer`. Verified end-to-end: `--layer generic` resolves all three pilot factors with zero fallbacks. 49 tests green.

### A real error in the statistics, found by asking for adversarial review

`[VERIFIED]` A scheduled adversarial review of the derivations produced three corrections. All three are now implemented; the fact that they were wrong before is recorded because a reader should know the analysis was wrong once.

1. **Cluster-robust SEs were anti-conservative.** We have ~10–40 task clusters, where CR0 understates variance. `fit_ols` now defaults to the **CR2 (Bell–McCaffrey)** adjustment and returns the full coefficient covariance block (needed for joint tests). Note honestly: in our implementation CR2 is *not* uniformly larger than CR0, because our CR0 already carries a G/(G−1) inflation; what CR2 removes is the finite-cluster downward bias in the meat. The t(G−1) reference distribution is the main safeguard, and a wild cluster bootstrap remains preferable below ~12 clusters — flagged in code as a warning.
2. **The τ moment estimator was unusable.** With 6 real×real pairs, `max(0, Var(β̂) − mean(SE²))` has 5 df, correlated sampling errors (all pairs share the same rollouts, and each skill appears in 3 of 6 pairs), and positive truncation bias. Replaced by an **untruncated covariance-corrected** estimator `τ̃² = [b'Mb − tr(MV)]/(n−1)` (descriptive only, may legitimately be negative) plus a **Wald homogeneity test** as the actual inferential instrument for "are these interactions different?".
3. **The Möbius identity was stated too strongly.** `m({i,j}) = 4β_ij` holds exactly only if all terms above order 2 vanish. In a balanced factorial with an order-2 fit, `4β̂_ij` is the 2×2 contrast **averaged over the other factors' levels**, not the anchored Möbius term. Docstrings corrected; the old k=2 numerical check could not have caught this because there were no higher-order terms to omit. A k=3 test with a nonzero 3-way coefficient is now required.

`[VERIFIED]` Also confirmed by the same review: in an orthogonal effects-coded full factorial, **SE(β̂)=σ/√N for every coefficient**, so `SE(2β̂_i)=2σ/√N` and `SE(4β̂_ij)=4σ/√N`. Our power table is internally consistent *because it is stated in pp (contrast) units*, but the two scales must never be mixed — mixing them overstates the required N by a factor of 16. The MDE multiplier should also use t_{G−1} rather than the asymptotic 2.8.

### Serving status

`[OBSERVED]` The Qwen3-30B-A3B route stayed dead (three distinct failures, [FAILURES.md](FAILURES.md#f1)). Dense `Qwen3-8B` download reached ~78% of 16 GB at ~10 MB/s, then the host link entered a cycle of 5–15 min availability alternating with `Connection refused`. The chained launcher (wait for the download sentinel, then start vLLM) is in place, so the server comes up without further intervention once the link holds long enough to finish. **No rollout has been executed yet.** No success rate, no interaction estimate, and no claim about skill composition exists in this project as of this entry.

---

## 2026-12-07/08 — Round 5: the harness now controls its own sampler; protocol compliance becomes the bottleneck

### Measured: the pilot's second run (thinking off)

`[MEASURED]` 21 rollouts completed before the run was stopped for diagnosis (`results/` on the host, `pilotv2`). Every rollout recorded the sampler it actually used:

```
{'enable_thinking': False, 'max_tokens': 2048, 'min_p': 0.0, 'seed': 1520109066,
 'temperature': 0.7, 'top_k': 20, 'top_p': 0.8}
```

- **Truncation is gone**: `n_truncated = 0` on all 21 rollouts (it was the dominant failure mode before).
- **Throughput is fine**: mean 7.5 s per rollout, mean 11 turns, mean 35 k tokens.
- **Success is 0/21.** Stop reasons split 14 `turn_cap` / 7 `submit`.

`[MEASURED]` Diagnosing *why* the 0 happened is the useful result. Two distinct failure modes, neither about difficulty:

1. **7 rollouts submitted on turn 1 without acting.** First assistant message was literally `<action>submit</action>`; the workspace stub was untouched (`def encode(...): pass`). The verifier then failed with `AssertionError: None != 'anobstacleisoftenasteppingstone'`.
2. **The rest iterated to the turn cap but rewrote the file's signature** — e.g. replacing `def encode(plain_text, a, b)` with `def affine_cipher(a, b, text, encrypt=True)` — so pytest failed at *collection*: `ImportError: cannot import name 'encode'`.

Both are **protocol-compliance** failures, i.e. gate G3 ("is the model able to follow the harness protocol at all"), not gate G4 ("does any skill move the outcome"). A model that submits without acting cannot register a skill effect of any sign, so no design change fixes this; the instrument has to change.

### Harness changes landed this round (all tested, 70 tests green)

`[VERIFIED]` Five changes, each motivated by a measured failure rather than by taste:

1. **The sampler is now explicit and recorded.** vLLM was applying Qwen3-8B's own `generation_config.json` (top_p=0.95, top_k=20) to every unset field. `AgentConfig.sampling_params()` and `extra_body()` push every field explicitly, and `Rollout.sampler` records exactly what was sent. A run whose sampler is set by an invisible server default is not reproducible.
2. **Per-cell derived seed.** `seed = sha256(task|condition|seed)` so resume reproduces the same sampler state; Python's string `hash()` is per-process randomised and could not serve this purpose.
3. **Thinking is a config flag.** `enable_thinking=false` is a documented operating mode of the same weights.
4. **Truncation is counted, not scored.** `Rollout.n_truncated` and `verify_output` — a completion cut off at the cap is a mechanical failure of the harness, and a skill that causes verbosity would otherwise be penalised for mechanical reasons.
5. **`RunLock`: one writer per run directory.** Resume reads the completed set once and then appends; two concurrent runners both saw an empty grid and both filled it (this produced 47 rows where 32 were expected). The lock is a correctness requirement, not a performance device, and a stale lock is reported with its previous holder's pid rather than silently removed.

`[VERIFIED]` A statistical correction was also applied earlier this round-set: `m({i,j}) = 4β_ij` is **not** the anchored Möbius term when a 2-way fit is used with k>2 (it is the interaction averaged over other factors' levels), CR0 SEs are anti-conservative below ~12 clusters (now CR2), and the truncated τ estimator is unusable at 6 pairs (now an untruncated estimator plus a Wald homogeneity test). See the Round-3 entry.

### The instrument question this raises

`[OBSERVED]` With thinking **on**, a 4096-token completion at ~30 tok/s costs ≈2 min per turn and the transcript overflows a 16 k context by turn 4; with thinking **off**, the model often does not follow the protocol at all. So neither configuration of Qwen3-8B has yet demonstrated a working instrument. A thinking-on compliance probe (32 k context, 2 tasks, 6 rollouts) was launched at the end of this round and had not finished when the round closed; its outcome decides between (a) keep thinking on and accept ~15 min/rollout only for the pilot, (b) move to a stronger model (Qwen3-14B, or a repo-tuned coding model), or (c) invest in a stronger protocol (few-shot action format in the fixed preamble).

`[CONJECTURE]` (b) is most likely: Qwen3-8B is a strong model for its size but the tasks are multi-file Exercism exercises with fiddly specifications, and a non-thinking 8B is at the edge of what these tasks demand. This is a claim about the instrument, not about skills.

### The protocol was under-specified; fixing it did not create successes

`[VERIFIED]` The preamble now states **facts about grading** — only files on disk are graded, `<action>submit</action>` ends the episode immediately, code in the message is never saved, the stub cannot pass, keep the function names and signatures — and deliberately **no strategy advice**, because strategy text is exactly what the injected skills prescribe and would otherwise be applied to the control arm as well. A one-shot guard also rejects a submit that arrives with an unchanged workspace and feeds the rejection back as an observation (the second submit is always honoured, so it can never trap a rollout). A regression test asserts the preamble contains no strategy phrases.

`[VERIFIED]` KV arithmetic explains the stalled thinking probe, and it was not slowness: at 32 k context vLLM reports **maximum concurrency 1.29×** for this model on one 3090, so the 6 concurrent thinking rollouts were preempting and recomputing continuously. Confirmed cause: KV exhaustion, not a hung request. Thinking-on is therefore unusable for a design that needs hundreds of rollouts (≈210 GPU-hours serially), and it is excluded from the confirmatory design.

`[MEASURED]` Baseline run (no skill, all 33 tasks, one seed, protocol fix in place), first 6 rollouts completed:

```
n=6  successes=0   wallclock 4-15 s each   n_truncated=0
beer-song     stop=submit   turns=5   submit_rejected=1
book-store    stop=turn_cap turns=16  submit_rejected=1
bottle-song   stop=submit   turns=12  submit_rejected=1
affine-cipher stop=turn_cap turns=16  submit_rejected=0
dominoes      stop=turn_cap turns=16  submit_rejected=1
connect       stop=submit   turns=3   submit_rejected=1
```

So the guard is firing as designed (5 of 6 rollouts had a no-op submit rejected and kept going), the model now iterates rather than submitting immediately, truncation is zero, and **success is still 0**. That rules out the two protocol explanations (turn-1 submit, signature-only rewriting) as the whole story and points at capability: a non-thinking 8B on these particular Exercism exercises.

`[CONJECTURE]` The pre-declared decision rule applies: if the baseline stays below 10% with protocol violations gone, the instrument has failed and the model changes (Qwen3-14B-AWQ, ~9.5 GB of weights on one card, which leaves *more* KV cache than 8B bf16 rather than less). This is a statement about the instrument, not about skills, and must not be written up as a finding about skills.

### Round 7 — the 8B was replaced by a 14B and the instrument gate passed (barely)

`[VERIFIED]` **Engine deadlock diagnosed, not slowness.** The stalled baseline run showed `num_requests_running = 3` with `Avg generation throughput: 0.0 tokens/s` sustained for 8+ minutes and KV cache usage 11.9%. Requests were "running" and producing nothing: a vLLM stall, not an overloaded or KV-starved engine. Restarting was the only recovery. This is the third distinct serving failure mode recorded (see [FAILURES.md](FAILURES.md#f1)).

`[VERIFIED]` **Thinking-on excluded with arithmetic, not taste.** At 32 k context vLLM reports *maximum concurrency 1.29×* for the 8B on one 3090, so concurrent thinking rollouts preempt-continuously; the serial estimate for the full grid is ≈210 GPU-hours. Thinking is therefore out of the confirmatory design, and this is preregistered as deviation **D2**.

`[VERIFIED]` **Protocol fixed.** The preamble now states grading *facts* (files on disk are graded; submit ends the episode and grades immediately; message code is never executed; the stub cannot pass; keep the function names and signatures) and no strategy. A one-shot guard rejects a submit arriving with an unchanged workspace. Evidence it worked: in the gate run below, **0 of 24 rollouts had a rejected submit and 0 had a truncated completion**, versus 5/6 rejections and a wall of truncation before.

`[MEASURED]` **Instrument gate (PREREGISTRATION §6), Qwen3-14B-AWQ, 8 dev tasks × 3 seeds = 24 rollouts, empty-skill condition:**

```
n=24  successes=3  infra_errors=0  truncated=0  submit_rejected=0
by task:  affine-cipher 2/3, dominoes 1/3, beer-song 0/3, book-store 0/3,
          bottle-song 0/3, bowling 0/3, connect 0/3, food-chain 0/3
stop: 21 turn_cap, 3 submit      turns mean 9.7 (cap 10)
wallclock: mean 31 s, min 6 s, max 79 s
```

Gate verdict: **PASS** — 3 successes is exactly the lower bound of the pre-declared [3, 21] window, and the infrastructure-error rate is 0.

`[OBSERVED]` Two things about that pass matter more than the pass itself:

1. **The turn cap is binding, not the model's ability to converge.** 21 of 24 rollouts stopped at exactly `turn_cap` with `max_turns = 10`, and the 3 successes took 7–8 turns. A cap that is hit by 88 % of rollouts is measuring the cap. The cap is a `<fill at freeze>` field and was never frozen, so raising it is completing the protocol rather than searching for a result — but it must be declared as a deviation (D3) and the gate re-run once under the final caps, stated as such.
2. **The surviving signal is concentrated in 2 of 8 tasks.** Six tasks score 0/3. For a task-clustered analysis the informative clusters are effectively two, whatever the nominal n. This is the same power problem that killed the ±3 pp equivalence claim, now visible at the level of individual tasks: a 33-task pool whose difficulty distribution places almost everything at p = 0 cannot be rescued by seeds, caps, or a bigger grid.

`[CONJECTURE]` Raising `max_turns` to 16–20 (with `max-model-len` raised so the transcript fits) will move a fraction of the 21 `turn_cap` rollouts into either successes or genuine failures, and so into the mid-range band where the design has power. If it does not, the pre-declared instrument-failure outcome applies and the paper becomes a measured report on why a ≤14B local model cannot be used to study behavioural skills on repo-style tasks — with the failure taxonomy (turn-1 submit, signature rewriting, truncation, engine stalls, binding turn caps, zero-variance task pools) and the per-rollout cost numbers, all of which are already measured.

### Round 8 — the turn cap was the binding constraint; raising it produced a usable instrument

`[MEASURED]` Same gate, same model (Qwen3-14B-AWQ), same 8 dev tasks and 3 seeds, with **D3** applied: `max_turns` 10 to 16, `max_observation_chars` 4000 to 2000, `max-model-len` 16384 to 24576. The larger context was affordable because AWQ leaves far more KV room than 8B bf16: vLLM reports **maximum concurrency 2.93x** at 24k, against 1.29x at 32k for the 8B.

| | cap 10 | cap 16 (D3) |
|---|---|---|
| rollouts | 24 | 23 |
| successes | 3 (12.5%) | **7 (30.4%)** |
| infra errors | 0 | 0 |
| truncated | 0 | 0 |
| tasks with any success | 2 of 8 | **4 of 8** |
| stop reasons | 21 turn_cap / 3 submit | 13 turn_cap / 10 submit |
| mean turns | 9.7 | 13.5 |
| mean wallclock | 31 s | 53 s |

Per task (D3): affine-cipher 2/3, book-store 1/3, dominoes 2/3, food-chain 2/3, beer-song 0/3, bottle-song 0/3, bowling 0/3, connect 0/2.

`[VERIFIED]` Both gate runs are recorded, not just the favourable one. The first (3/24) sits exactly at the lower bound of the pre-declared pass window and is reported alongside the second; the change between them is a declared deviation (D3) applied before freeze, on dev data only, and the reason is mechanical (88% of rollouts were hitting the cap, and the successes needed 7-8 turns).

`[OBSERVED]` The caps are now **frozen at max_turns = 16, max_observation_chars = 2000, max-model-len = 24576**. The turn cap is still hit by 13 of 23 rollouts, and a further raise would probably buy more successes - but stopping here is the disciplined choice: the gate's purpose was to establish that the instrument can move in both directions on more than a couple of tasks, and a 30% baseline with 4 of 8 tasks contributing does that. Raising the cap again after seeing this result would be fitting the instrument to a desired outcome.

`[OBSERVED]` The failure distribution is now interpretable rather than degenerate: 4 tasks sit in the informative band, 3 are unsolved at this model scale (beer-song, bottle-song, bowling - string formatting and multi-rule scoring tasks), and 1 (connect) is under-sampled at 2 rollouts.

### Round 8 (cont.) — the primary estimator was wrong in the prereg, and is now fixed and validated

`[VERIFIED]` **A correction that changes the study's feasibility.** The preregistration's §8 quoted a pooled 90 % half-width of ±6.2 pp for 25 test tasks. That figure was computed for a *single-cell* design. For the factorial contrast that is actually being run, the weights are $a_c=(k_c-2)/16$ over the $2^4$ cells, so $\sum_c a_c^2 = 1/16$ — six times smaller than the single-block weight sum (1.25). Recomputing: **SE ≈ 1.18 / 1.55 / 2.32 pp** and **90 % half-widths ≈ ±1.9 / ±2.5 / ±3.8 pp** for between-task effect SD τ = 0 / 5 / 10 pp, i.e. minimum detectable effects of **2.9 / 3.9 / 5.8 pp**. The confirmatory hypothesis is therefore reachable at 25 tasks, contrary to what §8 implied. This is recorded as **Appendix B** of the preregistration, written before any test rollout, and it explicitly notes that it supersedes the §8 figure.

`[VERIFIED]` **The same computation also rules out the cheaper design.** Four single blocks sharing one empty control have contrast weights summing to $\sum a_c^2 = 1.25$ with pairwise correlation 0.5 through the shared control (a 2.5× variance penalty), so a 13-condition design would need ≈3.2× the rollouts for the same precision — and it would estimate a different quantity (the effect of adding one skill to an empty cell, not the marginal effect averaged over co-loaded skills). The 24-condition factorial is kept, and the reason is now written down rather than assumed.

`[VERIFIED]` **Injection works, verified on real rollouts.** Exploratory dev pilot (4 informative dev tasks × 2³ conditions), partially complete at n = 19: `injected_tokens` per condition = 0, 161, 224, 164, 325, 385, 388, 549 for the empty, three singleton, three pair and full triple cells. The token cost of each cell is what the design says it should be, so the skill blocks are genuinely being injected and the cost axis is real.

`[VERIFIED]` **The primary estimator runs end-to-end on that data** (implementation of Appendix B): the contrast, its standard error and the $t$-interval all compute, and $\sum a_c^2$ comes out at exactly the analytic value. This matters because the estimator is new code written for the preregistration; it is now exercised on real rollouts rather than only in principle.

`[VERIFIED]` **A second replica is running** (14B-AWQ on the second 3090, port 8001). Per the review, the plan is two independent runners with the test tasks split between them (13/12 by sorted order), so each task's paired contrasts come from one replica and any replica offset cancels out of the within-task contrast.

### Round 9 — the main confirmatory run is launched (1200 rollouts, two replicas)

`[VERIFIED]` **The design had to be four factors, not three, and for a mathematical reason.** PREREGISTRATION Appendix B's weights $a_c=(k_c-2)/2^k$ form a proper contrast (sum zero, $\sum a_c^2=1/2^k$) **only at k = 4**. At k = 3 the literal weights sum to −0.5, so the estimate would absorb half the baseline success rate and could not recover a planted effect — the estimator would be silently wrong rather than obviously broken. Running four factors keeps the confirmatory arithmetic exactly as pre-registered ($\sum a_c^2 = 0.0625 = 1/16$, verified numerically), so the fourth skill `principle-test-behavior-not-implementation` was added to the design.

`[OBSERVED]` Consequence, recorded as a scope limit rather than hidden: length-matched L2/L4 controls exist for only three of the four factors, so the placebo and inverted **exploratory** arms cover three skills while the confirmatory factorial uses four. That asymmetry bounds the wording-attribution analyses; it does not touch the confirmatory contrast.

`[VERIFIED]` **Frozen test split.** 33 valid tasks − 8 dev (exactly the pilot-touched ones) = **25 test tasks**, sha256 over the sorted newline-joined ids `e4b3706a475e585b009d5c14b3eacef9d6292699f98a5bcd38062fcd64f9bf19`. Sharded 13/12 across the two replicas **by task**, so every paired contrast comes from one replica and any replica-level offset cancels inside the within-task contrast.

`[VERIFIED]` **The primary estimator now exists as tested code.** `analysis/factorial.py` implements the Appendix B statistic: per-task contrast $D_t=\sum_c a_c \bar y_{tc}$, then a task-level $t$ interval with $n_{\text{tasks}}-1$ df, plus the pre-registered TOST equivalence test at 5 pp. It **refuses** rather than guessing — missing cells, duplicate `(task, condition, seed)` keys (the two-writer bug seen in Round 4), unparseable conditions, or fewer than 3 tasks all return `est=None` with an explanation. 14 tests, including exact recovery of a planted +10 pp effect to 1e-9 and a k=4 test that pins the formula to the pre-registered one.

`[OBSERVED]` Both shards are running: 624 rollouts on replica A (port 8000) and 576 on replica B (port 8001), 3 workers each. Observed throughput ≈2 rollouts/minute per shard, so the full grid needs ≈5–7 h of wall clock. It is resumable by construction (append-only JSONL, one writer per directory, per-cell derived seeds), so an interruption costs at most the in-flight rollouts.

`[VERIFIED]` One test was flaky and is fixed: `test_sandbox` asserted a 1 s timeout completes in under 4 s, which fails under full-suite load on a box that is simultaneously serving two models. The bound is now 10 s with a comment; the property under test is "bounded, not hung", not a latency budget. 91 tests green.

### Round 10 — preregistration frozen; a timing violation disclosed rather than hidden

`[VERIFIED]` PREREGISTRATION.md is **frozen** at commit `c5580eb` (UTC 2026-12-07T17:52:35Z). Every freeze field is now filled: chosen model `Qwen/Qwen3-14B-AWQ`, the four caps (`max_turns` 16, `max_completion_tokens` 2048, `max_observation_chars` 2000, `max-model-len` 24576), the test-split hash `e4b3706a…`, the 8 dev tasks, the seed schedule (`seeds = 0,1,2` with per-cell `sha256(task|condition|seed)` request seeds), the canonical injection order, the MDE (≈2.9 / 3.9 / 5.8 pp for τ = 0 / 5 / 10 pp) and the 2-retry rule for infrastructure errors. The HumanEval negative-control stratum is **dropped at freeze** as §10 permits, because the budget is committed to 1200 confirmatory + 600 exploratory rollouts.

`[OBSERVED]` **A timing violation, disclosed as deviation D5.** The main run was launched at 01:41:20 local, eleven minutes **before** the freeze commit at 17:52:35Z. My own §11 rule says any contact with the test split before freeze removes confirmatory status. What is true: before the freeze I read only completed-row counts, `stopped=error` counts, and the printed grid size — **no success or failure value of any test-split rollout, and no per-condition or per-task outcome**, and the analysis code, estimator, weights and every threshold were already committed. What is also true: rollouts existed on disk before the freeze, and the rule as written does not distinguish "ran" from "read".

`[CONJECTURE]` I retained the run rather than restarting, and the reason is written into the preregistration rather than assumed: request seeds are derived per cell, so a post-freeze re-run reproduces the same sampler state and materially the same rollouts; the 600 GPU-minutes would buy no protection the disclosure does not. The document therefore states both readings — "confirmatory with disclosure" if you accept that no outcome was seen, "exploratory" if you apply §11 to the letter — instead of quietly picking the favourable one. If a reader takes the strict view, the study's status changes but none of its numbers do.

### Round 13 — an operational mistake, how it was contained, and the throughput fix

`[OBSERVED]` Throughput collapsed to under 1 rollout/minute with 538/1200 complete. The cause was **not** a stalled engine this time: the generation counters were still rising (137 tok/s) and there were 0 preemptions, 0 context-length errors and 0 infrastructure errors. The remaining cells are simply the long-trajectory tasks (poker, zebra-puzzle, rest-api) that run to the 16-turn cap, so the tail dominates the mean.

`[VERIFIED]` **My own operational error, recorded because it cost about fifteen minutes and could have corrupted the grid.** I killed both runners to raise concurrency, but `RunLock` refuses to auto-remove a stale lock — by design, so that a human inspects it — so both relaunches exited immediately with `lock_held: true` and the run sat idle. I did **not** clear the locks on sight: before touching them I confirmed by three independent checks that no writer survived (no `skcompose.runner` process; the lock PIDs were dead; **0 duplicate keys** — 334 unique of 334 records in shard 0, 215 of 215 in shard 1). Only then were the locks removed and the runs resumed at 5 workers per replica, with backups of both results files.

`[MEASURED]` Throughput went from <1/min to ≈15/min immediately after the resume; 608/1200 complete at the time of writing, still 0 infrastructure errors.

`[VERIFIED]` Context headroom checked, since 16 turns × 2048 tokens exceeds the 24 576-token window on paper: the maximum **cumulative** prompt tokens per rollout is 91 616 (shard 0) and 89 501 (shard 1), accumulated over ≤16 turns, i.e. ≈5.7 k per request — comfortably inside the window — and the logs contain **0** context-length errors. So the cap that binds is the turn budget, not the context.

`[OBSERVED]` Concurrency was changed mid-run (3 → 5 workers), which changes batch composition and therefore the numerics of individual rollouts. This is disclosed as **D7**. It is not a bias: a cell's placement in a batch is unrelated to its condition, and every contrast is formed within a task, so any concurrency effect is common-mode and cancels. Results are still not bitwise reproducible across the change, and D7 says so.

### Round 14 — THE CONFIRMATORY RESULT

`[MEASURED]` 1200/1200 rollouts, **0 duplicate keys**, 1 infrastructure error (0.08 %). The pre-registered analysis ran and the result is:

**Pooled per-document effect = +1.17 pp** (se 0.72; 90 % CI [−0.07, +2.40]; 95 % CI [−0.32, +2.66]; $t_{24}$; p = 0.12). **TOST at the pre-registered ±5 pp margin: EQUIVALENT (p < 0.001).** Minimum detectable effect at 80 % power from the observed se: **≈2.1 pp**.

So the pre-registered claim is a **tight null on the per-document estimand**: the design could detect a 5 pp effect with essentially full power and found +1.2 pp, equivalent to zero within the pre-registered margin.

`[MEASURED]` **But the estimand matters more than the p-value.** The literature's 5–10 pp claims are usually about *skills on versus off*; this study's estimand is *adding one document*. Under additivity the four-document bundle is $4\bar\Delta$ = **+4.68 pp, 90 % CI [−0.25, +9.61]** — **not** ruled out. The paper must not let a per-document null be read as a bundle null, and the first draft of RESULTS.md risked exactly that.

`[MEASURED]` **13 of 25 test tasks were unsolved by the instrument under every condition** (0 of 25 were ceiling). Those tasks contribute $D_t = 0$ exactly, so the pooled estimate is diluted by 12/25 — verified numerically (D6/pooled = 2.08 = 25/12 exactly). The pre-registered D6 secondary is therefore **arithmetic, not a finding**; its only substantive content is that **equivalence at ±5 pp fails on the 12 responsive tasks** (90 % CI [−0.17, +5.03], p_upper = 0.052). The equivalence result is thus partly carried by tasks on which no effect was expressible.

`[MEASURED]` Per-skill (exploratory): `root` +5.67 pp (95 % CI [+1.13, +10.21], p = 0.017, **Holm p = 0.066**), `subtract` −2.67 pp (95 % CI [−6.24, +0.90], p = 0.14), `prove` +0.33, `tester` +1.33. **Nothing survives multiplicity correction.** The four estimates span ≈8 pp around a near-zero average — a description of these four documents, and the case for a follow-up with a pre-registered directional contrast on a **new** task set.

`[VERIFIED]` **A factual error in my own first draft, corrected.** I wrote that `subtract`'s 90 % CI excludes zero. It does not: the 90 % interval is [−5.63, +0.29]. I had read a 95 % interval. The published RESULTS.md carries the correction and states that the earlier claim was a misreading, rather than quietly fixing the number.

`[OBSERVED]` Two process failures this round, both self-inflicted and both contained: the ablation watchdog I chained to run completion deadlocked because **its own command line contains the plain string it greps for**, so it could never see zero runners; and the run needed a manual relaunch at 5 workers after the stale-lock incident. The watchdog is killed and the generic arms launched by hand.

`[VERIFIED]` Ranking of what the data can support, decided before writing the abstract: the honest framing is a **pre-registered negative result on the per-document estimand**, with the instrument/methodology findings as its methods section. A paper built on the per-skill heterogeneity would rest on an uncorrected exploratory contrast across four documents, and is the follow-up study, not this one.

### Round 15 — the heterogeneity story was withdrawn because a selection-free test rejected it

`[MEASURED]` **Concurrency sensitivity (D7), run properly.** Restricting to tasks whose 16 cells all lie inside one regime: pre-change (3 workers) **+2.08 pp** on 11 tasks (se 1.19, 90 % CI [−0.08, +4.24]); post-change (5 workers) **+0.48 pp** on 13 tasks (se 0.95, 90 % CI [−1.21, +2.17]); all 25 tasks +1.17 pp. The two per-regime estimates differ by 1.6 pp — less than either standard error, and both include zero. Only 2 of 25 tasks (`react`, `poker`) have cells split across regimes. **No evidence that the concurrency change is confounded with condition**, and this is now reproducible code (`analysis/robustness.py::regime_sensitivity`, 11 tests).

`[MEASURED]` **The omnibus heterogeneity test, and why it matters.** Before naming `root` (+5.67 pp) and `subtract` (−2.67 pp) as the interesting pattern, I ran the selection-free joint test that the review required: Hotelling's $T^2$ on the per-task successive differences of the four per-skill contrasts. Result: **$T^2 = 7.16$, $F(3,22) = 2.19$, $p = 0.118$ — not significant.** The observed ≈8 pp spread is consistent with sampling noise around a common value.

`[VERIFIED]` **The heterogeneity narrative is therefore withdrawn.** RESULTS.md had already been drafted around "the interesting variance is between documents"; that sentence is now removed and replaced with the omnibus result and the disclosure that the `root` − `subtract` contrast (+8.33 pp, unadjusted p = 0.019) is one of six possible post-hoc pairs that the joint test does not license. This is the second time in this project that a check written *before* the analysis was allowed to kill a claim I wanted to make — the first being the corrected CI misreading.

`[OBSERVED]` A structural fact that fell out of the same computation and is now reported: the per-task per-skill contrasts are **strongly negatively correlated** (`subtract` vs `tester` −0.86, `root` vs `subtract` −0.40, `prove` vs `tester` −0.48). Within a task, documents that help are partly offset by documents that do not. That is a concrete mechanism by which a pooled main effect can be near zero while individual documents appear to move in opposite directions — and simultaneously a reason not to over-read any single estimate.

`[VERIFIED]` The exploratory placebo/inverted arms are running on the ablation design (4 conditions × 25 tasks × 3 seeds per layer, sharded across the two replicas). Their earlier launch had silently failed because the ablation configs were never committed — a command that was gate-blocked in an earlier round and that I failed to retry. Both arms were then launched and are producing rows.

### Round 18 — the direction test, and two framings withdrawn

`[MEASURED]` **The inverted-direction arm completed** (300 rollouts), making the exploratory content-vs-length picture complete. Raw success rates over 25 tasks × 75 rollouts per cell:

| document | empty | inverted | real | generic |
|---|---|---|---|---|
| `prove` | 12.0 % | 6.7 % | 10.7 % | **17.3 %** |
| `root` | 12.0 % | 13.5 % | 14.7 % | **16.0 %** |
| `subtract` | 12.0 % | 5.3 % | 6.7 % | **9.3 %** |

`[OBSERVED]` Three things follow, and each one is uncomfortable for the semantic hypothesis:

1. **Generic filler is the best document in every row** — ahead of the real skill, which is ahead of its inverted twin.
2. **`real − inverted` is 0.0 to +4.0 pp with every interval containing zero.** If wording mattered, flipping a document's directives should cost roughly what any document gains over an empty slot. It does not.
3. **The only nominally significant contrast in the arm is the *inverted* `root` document, which helped (+5.3 pp, 90 % CI [+1.07, +9.60])** — the wrong sign for a semantic story.

`[VERIFIED]` **Two of my framings were withdrawn after review, both before submission and both recorded here rather than quietly:**

- **"Tight null" is wrong.** The 13 floor tasks contribute a contrast of exactly 0, so the pooled ±5 pp margin is really ≈±10.4 pp on the tasks that could move, the zeros inflate $df$ from 11 to 24 (anticonservative), and the point estimate leans positive (one-sided p ≈ 0.06). The honest summary is **"a bounded per-document effect with an unresolved bundle effect"**, and RESULTS.md now says so.
- **The floor is not an apology, it is a finding.** 0 successes in 624 rollouts across 16 conditions, so by the rule of three the 95 % upper bound on those tasks' success under *any* condition is ≈0.5 %. **No skill document, in any combination, lifted a single one of those 13 tasks off the floor** — the documents only had room to act where the model could already sometimes succeed. That is a positive claim about the scope of prompt-only skills, and it is now the most practically useful statement in the results.

`[MEASURED]` **The dose–response was not linear, so my bundle extrapolation was unsupported in shape.** Mean success by number of documents loaded: 4.0 % (k=0), 10.3 % (k=1), 12.4 % (k=2), 11.0 % (k=3), 12.0 % (k=4). Almost the whole gain is the first document; beyond it the curve is flat within noise. Quadratic-in-$k$ contrast −1.11 pp (se 0.71, p = 0.13); observed all-on-minus-none **+8.00 pp** (90 % CI [+2.04, +13.96]) against an additive prediction of +4.67 pp. The "$4\bar\Delta$ bundle" figure is a model-based extrapolation whose shape the data do not confirm, and the observed endpoints are now reported beside it.

`[MEASURED]` **The most interesting structure in the data is the correlations.** In a $2^k$ factorial the main-effect contrasts are orthogonal, so under the null the per-task per-document contrasts should be uncorrelated. Testing six pairs against a seed-bootstrap null (500 replicates, within-task cell exchangeability): five are indistinguishable from noise ($p$ = 0.18–0.64) and **`subtract` × `tester` gives $r = -0.86$, $p = 0.006$** — which also survives Bonferroni over six pairs (0.036). Its consequence is measurable: the across-task SD of $\bar\Delta_t$ is **3.61 pp observed against 4.62 pp if the four contrasts were independent (ratio 0.78)**, so **part of the primary estimate's precision comes from the documents cancelling inside a task**. It is *not* a mean-level interaction (anchored −5.33 pp, se 3.15; averaged −1.33 pp, p = 0.75) — a task-specific opposing pattern can produce a strong negative correlation with no average interaction, and that is what the data show.

### Round 21 — the matched-control arms turned out to be confounded, and the correction flips their sign

`[VERIFIED]` **One command now regenerates every reported number.** `analysis/full_report.py` assembles the primary report, the dose–response, the contrast correlations, the pair interactions, both matched-control arms and the regime sensitivity, with a PROVENANCE footer naming the function and input files behind each block. It was run against the archived logs and reproduces every number in RESULTS.md. This closes the one place where I had been transcribing ad-hoc script output by hand for the exploratory sections.

`[MEASURED]` **A confound that the raw comparison hid.** The no-document baseline was measured separately in each run:

| run | no-document success rate |
|---|---|
| factorial (`c0000`) | **4.0 %** (n = 74) |
| generic arm (`c_empty`) | **12.0 %** (n = 75) |
| inverted arm (`c_empty`) | **9.3 %** (n = 74) |

The same nominal condition differs by up to 8 pp across runs. So a raw comparison of a real cell from the factorial run against a control cell from an arm run is **confounded with a run-level shift of 5–8 pp**. The ablation arms are separate runs precisely because the layer is a run-level setting — which is exactly why they are weaker than the factorial, whose contrasts are all formed inside one run.

`[MEASURED]` **The correction flips the sign of every estimate.** Using each run's own no-document cell as its reference (difference-in-differences):

| document | raw vs generic | **DiD vs generic** | raw vs inverted | **DiD vs inverted** |
|---|---|---|---|---|
| `prove` | −6.67 | **+1.33** | +4.00 | **+9.33** (p = 0.070) |
| `root` | −1.33 | **+6.67** | 0.00 | **+5.33** |
| `subtract` | −2.67 | **+5.33** | +1.33 | **+6.67** |

All six DiD estimates are positive (+1.3 to +9.3 pp); the raw ones lean negative against generic. **Neither reaches 5 % significance** once six contrasts are accounted for, and the standard errors (4.6–6.9 pp) are three times the per-document factorial contrast's.

`[VERIFIED]` **My previous narrative is withdrawn.** In Round 18 I wrote that "generic filler is the best document in every row" and that the ordering was generic > real > inverted. That was read off the raw table and **it is an artefact of the run-level baseline difference**. RESULTS.md now reports both readings, states that they disagree in sign, and concludes that the arms cannot settle the content question in either direction. This is the third claim in this project that a check written to test it has killed.

`[MEASURED]` A further number the new driver exposed and I had not computed: **all four documents versus none is +8.00 pp (p = 0.031)** — a significant bundle-versus-empty difference, against a per-document marginal effect of +1.17 pp. It sits beside the additive prediction of +4.67 pp, and the departure from additivity (+3.33 pp, p = 0.22) measures three-way-and-higher structure only, because pair terms cancel out of it by construction.

### Round 23 — the probes explain the null, and the explanation is construct-valid

`[MEASURED]` **The behavioural probes were collected for every rollout and never analysed until now.** They answer the question the probes existed for: were the documents ignored, or followed-and-ineffective? The answer is neither, and it is more interesting than either.

| probe | mean (n = 1,200) | factorial contrast | verdict |
|---|---|---|---|
| `ran_tests_before_submit` | **0.954** | +0.17 pp, CI [−0.63, +0.96] | **no headroom** |
| `edited_test_file` | 0.003 | +0.17 pp | floor |
| `made_plan` | **0.000** | — | **never fires** in non-thinking mode |
| `n_actions` | 14.54 | −0.014 actions | no effect |
| `n_bash_errors` | 7.98 | −0.010 errors | no effect |
| **`read_files_before_edit`** | 1.775 | **+0.146 reads**, CI [+0.039, +0.253], p = 0.0023 → **CORRECTED to 0.029 in Round 24, which also unsigns it after Bonferroni** | **moves, but not significanly after correction** |

`[MEASURED]` **(SUPERSEDED BY ROUND 24 — the p-value below was a one-sided TOST component and the test count was wrong; the corrected value does not survive Bonferroni. The qualitative pattern is retained as a hypothesis.)** The documents do change behaviour — the right behaviour, in response to the right document. Reads-before-edit rises by +0.146 reads. Per document, the effect is concentrated exactly where it should be if the probe is measuring what it claims:

- `root` — *"reproduce first, ask why, instrument and read the actual state"* — **+0.267 reads**, 90 % CI [+0.064, +0.470];
- `prove` +0.167, `subtract` +0.163 (both intervals reach zero);
- `tester` — *how to write tests* — **−0.013, no effect**.

That is construct validity: the document prescribing diagnosis-before-patching increases diagnosis-before-patching, and the document about test *style* does not change how much the agent inspects the code.

`[OBSERVED]` **This explains the null rather than merely reporting it.** The two behaviours most likely to raise a pass rate have no traction: running the tests is already at 95.4 % (nothing to improve), and planning before acting **never occurs at all** in non-thinking mode, so no document that prescribes planning can act. The one behaviour with headroom does move, and it does not raise the pass rate — because reading the file more carefully does not help a 14B model solve `poker` or `sfg-parsing`. **The binding constraint is capability, not method**, and that is now a mechanistic finding rather than an assertion.

`[VERIFIED]` Labelled exploratory and unregistered as confirmatory: eight probes were examined, the one significant result survives Bonferroni over all eight, and the ceiling values (95.4 %, 0.0 %) are descriptive.

### Round 24 — a third self-correction, this time in the probe statistics

`[VERIFIED]` **The probe analysis is now generated code, and generating it caught an error in what I had reported by hand.** `full_report.probes_block` writes each probe to a private key on a flattened copy of the rows and runs the unchanged `factorial_contrast`, deriving the two-sided t p-value from the estimator's own est/se/df and a Bonferroni level over the probes that actually produced a test. 12 tests.

`[MEASURED]` The regenerated numbers, with the correction:

| probe | mean | contrast | 90 % CI | p | headroom |
|---|---|---|---|---|---|
| `ran_tests_before_submit` | **95.5 %** | +0.17 pp | [−0.63, +0.96] | 0.72 | **ceiling** |
| `made_plan` | **0.0 %** | 0.00 | degenerate | — | floor |
| `edited_test_file` | 0.25 % | +0.17 pp | [−0.03, +0.36] | 0.16 | floor |
| `n_actions` | 14.55 | −0.014 | [−0.131, +0.103] | 0.84 | — |
| `n_bash_errors` | 7.99 | −0.010 | [−0.182, +0.162] | 0.92 | — |
| **`read_files_before_edit`** | 1.776 | **+0.146 reads** | **[+0.039, +0.253]** | **0.029** | — |

`[VERIFIED]` **Two errors in my Round-23 report, both now corrected in RESULTS and in the paper.** I wrote that reads-before-edit had *p = 0.0023* and that it "survives Bonferroni over the eight probes". In fact:

1. **0.0023 was not the contrast's p-value** — it was the one-sided lower component of the TOST object (`sf((est+margin)/se)`), which is a different quantity and roughly half a two-sided p at the margin. The correct two-sided p is **0.029**.
2. **Only six probes produced a defined test**, not eight (two are null for rollouts that never edited or never tested, leaving an incomplete grid that the estimator refuses rather than subsetting). The Bonferroni level is therefore **0.05/6 = 0.0083**, and **0.029 does not clear it.**

So the honest statement is: **reads-before-edit rises by +0.146 reads (90 % CI [+0.039, +0.253], p = 0.029) and does not survive multiplicity correction.** The qualitative reading is unchanged — the one behaviour with headroom moves, and it moves most for the document that prescribes diagnosis — but it is now a hypothesis rather than a corrected finding.

`[OBSERVED]` This is the third claim in the project that generating the number properly has killed or weakened: the per-skill heterogeneity story (killed by the omnibus test), the "generic beats real" ordering (killed by the run-level confound), and now the probe p-value (weakened by using the wrong p and the wrong test count). Each was found by writing the check the claim required, not by reviewing the prose.

### Round 25 — the pool constraint is lifted at the infrastructure level; the follow-up design is fixed

`[VERIFIED]` **All six polyglot runtimes now work under `$HOME`, without sudo**: node v20.18.1, go 1.22.10, rustc/cargo 1.100.1, OpenJDK 21.0.13.1, plus the pre-existing python 3.10 and g++ 12.3. Installed from tarballs and China mirrors because `go.dev` is blocked from this network and HuggingFace is blocked entirely. The exercise pool available to the harness is now **225 tasks** (python 34, go 39, rust 30, javascript 49, java 47, cpp 26) instead of 34.

`[VERIFIED]` **Two verifier facts established by running them, not by reading docs:**

- **Go works offline end to end.** Copying an exercise and its `.meta/example.go` over the stub and running `go test ./...` gives `ok alphametics 1.091s`. No package downloads, no network.
- **Rust silently under-tests unless asked not to.** Every Exercism Rust test except the first carries `#[ignore]` (11 of 12 in `accumulate`). Measured: with the gold solution, plain `cargo test --offline --tests` reports **`1 passed; 0 failed; 11 ignored`** and **exit 0**, while `-- --include-ignored` reports **`12 passed; 0 failed`**. So a plain Rust verifier would award a pass to a solution that satisfies one test in twelve. The mandatory invocation is `cargo test --offline --tests -- --include-ignored`, with a per-worker `CARGO_TARGET_DIR` to avoid lock contention.

`[OBSERVED]` This is the fourth instance of the same lesson in this project: **a verifier that is merely plausible is worse than no verifier**, and each defect (broken polyglot task, truncated thinking, turn-1 submit, `#[ignore]`) was found by executing the thing rather than by reading about it.

`[CONJECTURE]` Fixed for the follow-up (design reviewed, not yet built):

- **The content-vs-length question moves inside a grid.** A 2⁴ factorial whose four factors are each *real document vs its length-matched control*, plus an empty anchor cell (17 cells), decomposes study 1's one detected effect: (all-real − empty) = **content** (all-real − all-control) + **length/placebo** (all-control − empty). That is the experiment the confounded arms could not be.
- **Language is a blocking factor, not a confound.** Every task sees every cell and every contrast is within task, so the pooled task-weighted estimate stays primary and per-language estimates are secondary. Study 1 supplies design priors only (base rates, the floor share, saturation, the 5–8 pp run-level variance, the reads-before-edit effect as a *pre-registered directional secondary*), never pooled data.
- **Screening is on the sum of the two corner arms**, not on the empty cell, because the empty cell's base rate is ~4 % and the tasks worth keeping are precisely those that look like the floor there. Selecting on a symmetric function of the two arms does not bias the confirmatory contrast, since the screening rollouts are discarded.
- **Order of work**: Go verifier → Rust verifier → shared-`node_modules` JavaScript; Java skipped, C++ held as a contingency pool.

### Round 26–27 — the Go and Rust verifiers work, and the gate immediately caught three bad tasks

`[MEASURED]` **Go is fully enabled: 36 of 39 exercises pass the acceptance gate.** The gate is not "does the command run" but, per exercise: the gold solution must pass **three times with the same parsed pass count**, and then the pristine stub must **fail**. On all 39 Go exercises that took 156 `go test` runs and produced **36/39 valid**.

`[MEASURED]` **The three exclusions are genuine defects, not tooling problems.** `counter`, `ledger` and `markdown` all report `gold_ok True`, `stub_ok True` — i.e. **the shipped stub already passes the exercise's tests**. An agent could submit the untouched stub and be scored a success. Without the stub check those three tasks would have entered the pool as free wins and silently inflated every success rate computed over them. They are excluded.

`[VERIFIED]` **Rust needed three separate defences, each established by measurement rather than by reading.** (i) The command must pass `-- --include-ignored`, or 11 of 12 tests in `accumulate` are skipped. (ii) The `#[ignore]` attributes are stripped from the test sources that the **agent** sees, so the tests it reads are the tests that run. (iii) The verifier requires a parsed pass count, and treats "exit 0 with no count" as a failure, because that is exactly the masked-skip signature. A naive Rust verifier would have graded a one-in-twelve solution as a pass.

`[OBSERVED]` The task pool for the follow-up study is now, at minimum, **python 33 + go 36 = 69 verified tasks**, with Rust pending. That is double the 33 available for study 1 and, more importantly, the new tasks are the *hardest* Exercism problems, which is where a 14B model will have headroom rather than sitting at the ceiling.

`[MEASURED]` **Rust is enabled: 22 of 30 exercises pass the same gate.** The validity of the accepted ones is unusually clean — the three gold runs return identical counts every time (`accumulate` [12,12,12], `acronym` [10,10,10], `book-store` [18,18,18], `bowling` [31,31,31]) — which is what the 3× requirement was for.

`[MEASURED]` **All 8 Rust exclusions have one cause, and it is not the harness.** `alphametics`, `decimal`, `gigasecond`, `grep`, `pig-latin`, `poker`, `robot-name`, `simple-cipher` each fail the gold run with exit 101 and `error[E0463]: can't find crate for itertools / permutohedron`. Their **`.meta/example.rs` imports crates that their `Cargo.toml` does not declare** — on Exercism those dependencies are provided by the server-side runner. Offline they cannot be built. I tried the `rsproxy` mirror and a cache warm: `cargo fetch` exits 0 and fetches nothing, because the manifest genuinely lists no dependencies, so there is nothing to warm. Excluding them is the honest resolution; adding the crates to the manifest would change the exercise the agent is given.

`[VERIFIED]` **The verified task pool for the follow-up is 91 tasks**: python 33, go 36, rust 22 — against 33 for study 1, and the additions are the *hardest* Exercism problems, which is where a 14B model has headroom instead of sitting at the floor. The gate rejected 3 Go and 8 Rust exercises, every one for a reason that would have corrupted a success rate had it been included:
- 3 Go tasks (`counter`, `ledger`, `markdown`) whose **shipped stub already passes** — free wins.
- 8 Rust tasks whose gold cannot be built offline.

`[OBSERVED]` Both rejection classes are invisible to a harness that only checks "does the verifier run". That is now five distinct verifier defects found by execution in this project: a broken polyglot task, truncated thinking with no action, a turn-1 submit on an untouched workspace, `#[ignore]` masking skips, and stubs that pass their own tests.

### Round 28 — the screening design was rejected before launch, for a fatal reason

`[VERIFIED]` The screening plan was reviewed before any compute was spent, and the plan as written was **wrong**. I had intended two screening runs — run A at `--layer real` (`c_empty` + `c_allreal`) and run B at `--layer generic` (`c_empty` + `c_allctrl`) — and then to select tasks on the pooled success count of the two corner arms. The flaw: `c_allreal` exists only in run A and `c_allctrl` only in run B, and study 1 already measured a **5–8 pp run-level baseline shift** in the one condition common to both runs (4.0 % vs 12.0 % and 9.3 %). So the two arms are not merely real-vs-control, they are also run-A-vs-run-B, and those runs are known to be non-exchangeable. The screening data may therefore be used **only** to select survivors; a per-task `allreal − allctrl` difference must never be computed from it, and the confirmatory content contrast cannot come from this design at all.

`[VERIFIED]` Two further corrections to my plan, both of which I had wrong:

- **The selection statistic is fine, the claim has to change.** `s = R + C` is sign-symmetric, so it does not favour "real helps" over "control helps"; and because the confirmatory run will use **fresh seeds**, each selected task's confirmatory estimate is unbiased for that task (sample splitting). What does *not* vanish is that the selected set is enriched for high-variance tasks — exactly like study 1's 12-of-25 responsive subset. The conclusions must be scoped to "the responsive subset of these 91 tasks", never to the pool.
- **My yield estimate was optimistic twice over.** `1 <= s <= 3` out of 4 rollouts is the right band (the `s=0` and `s=4` degenerate cases are already excluded, so the "ceiling in disguise" worry I had was already handled). But at 2 rollouts per arm, a task with true `p = 0.1` reads as pure floor with probability `0.81`, so genuinely responsive tasks will be screened out by bad luck, and some admitted tasks will regress at 3 seeds. 25–40 survivors is an **upper** bound, not an expectation, and the preregistered MDE must be fixed after seeing the survivors' behaviour at 3 seeds, not from the survivor count.

`[OBSERVED]` **The fix is a harness change, and it is small.** `build_injection_for_condition(..., layer=...)` already takes the layer as a call parameter, and the runner already calls it once per condition. So the layer can become a **per-condition** property: one run can hold `c_allreal` at the `real` layer and `c_allctrl` at the `generic` layer, giving a content-versus-control contrast measured inside a single run, in a single time window, on a single serving state — which is the only form of that contrast that is identified. This is now the required prerequisite for the follow-up, and it supersedes the "run the arms again" plan.

`[VERIFIED]` The `injection.py` docstring currently states as a design principle that *"a whole run must be executed at one layer"*. That principle was right for study 1 and is wrong for the follow-up: what must be shared is not the run but the **contrast**. The change must amend that docstring rather than quietly contradict it.

### Round 29 — the screening study is running, and the per-condition layer mechanism is verified end to end

`[VERIFIED]` **One run now holds both sides of the content contrast.** A dry run of the Go shard recorded, for the same task and the same run:

| condition | layer recorded on the rollout | injected tokens |
|---|---|---|
| `c_allctrl` | **generic** | 739 |
| `c_allreal` | **real** | 741 |

A 2-token length match between the real bundle and its control bundle, resolved **inside a single run**. That is precisely the contrast study 1 could not form, and its startup log confirms `0/3 factor(s) have no matching control document`, so no condition silently fell back to real text.

`[VERIFIED]` **The screening analysis is built to refuse the conclusion it must not draw.** `analysis/screen.py` reports only `(R, C, s)` per task and which band the task falls in; `_assert_no_content_effect` runs on every value it returns and raises if anything resembling a real-vs-control contrast appears (by substring, so renaming a field does not evade it). The reason is in the docstring: selecting tasks on a 2-rollout-per-arm split and then reporting that same split as an effect would be circular. Precision figures exist only behind an explicit `simulate=True`, are labelled `simulated_se`, and carry a note saying they are not an estimate from these data.

`[MEASURED]` **Launched: 546 rollouts** — 3 conditions × (python 33 + go 36 + rust 22) × 2 seeds, sharded as python+rust on replica A and go on replica B, 6 workers each. Selection band `1 <= s <= 3` on `s = R + C` over 4 rollouts per task. First progress check confirmed all three conditions landing in one run per language, with `c_allreal` at the real layer and `c_allctrl` at the generic layer.

### Round 30 — the screening result, stated at the strength the data allows

`[MEASURED]` All 546 screening rollouts completed (3 arms, 2 seeds, 91 verified tasks, one run per language so every arm sits in the same run). Selection band `1 <= s <= 3` on `s = R + C` over 4 rollouts:

| language | tasks | **selected** | empty-arm mean | tasks with any success in the empty arm |
|---|---|---|---|---|
| python | 33 | **9** | 12.1 % | 6 |
| go | 36 | **6** | 8.3 % | 3 |
| rust | 22 | **0** | 0.0 % | 0 |
| **total** | **91** | **15** | | |

Screening errors: 0 across all three runs. Selected-set `(R,C)` patterns are mostly at an extreme (python: 0/1×3, 0/2×2, 1/0×2, 1/1×1, 2/0×1) — which at n=2 per arm carries **no directional evidence** and, per the module's guard, must not be read as one.

`[VERIFIED]` **"Rust is inert" would be an overstatement, and I nearly made it.** A task with 0 successes in 4 rollouts has a 95 % upper bound on its success probability of `1 − 0.05^(1/4) ≈ 53 %`. So per task, 0/4 establishes almost nothing; a task with true `p = 0.25` is missed by a 4-trial screen 32 % of the time. What *is* licensed is the **pooled** bound: 0 successes in 132 Rust rollouts gives `p_U ≈ 2.2 %` (rule of three: 3/132). The correct statement is therefore **"the pooled Rust success rate for this instrument is ≤~3 %; Rust is not measurably responsive at this screening budget, and individual-task floor status is unresolved"** — not "Rust is inert".

`[MEASURED]` **The 9/33 python yield is not obviously a harness regression.** The python empty-arm mean is **12.1 %**, which is in the same band as study 1's no-document baselines (4.0 % in the factorial run, 12.0 % in the ablation run) — so this pool is not simply "harder" on baseline competence. Whether the 9-of-33 selection rate against study 1's 12-of-25 reflects difficulty, the two-seed screen, or something else cannot be settled from these data, and the next check is a top-up rather than a conclusion.

`[OBSERVED]` **15 selected tasks is not enough for the follow-up as designed.** A within-task content contrast over 15 tasks with single-cell standard deviations around 0.25 would carry a standard error near 0.065, i.e. an MDE around 14 pp — nearly three times the ±5 pp margin the study would want to claim. Launching the 17-cell or 3-level design on this pool would repeat study 1's dilute-margin problem at twice the cost.

`[MEASURED]` **The Rust top-up settles it: 0 successes in 264 rollouts.** The screening design was re-run with 4 seeds per arm (22 tasks × 3 arms × 4 seeds), and the pooled count is **0/264**. The pooled one-sided 95 % upper bound is therefore **1.13 %** (`1 − 0.05^(1/264)`; rule of three gives 1.14 %). Per task, 0 in 8 still only bounds that task at ~31 %, so I still cannot say any individual Rust exercise is unsolvable — but the entire Rust stratum contributes a pooled success rate bounded below ~1.1 %, which at 264 rollouts is no longer a sample-size artefact.

`[VERIFIED]` The escalation of this claim across three measurements is worth recording, because each step changed what could be said:

| evidence | licensed statement |
|---|---|
| 0/4 per task (44 rollouts) | per-task p ≤ 53 %; nothing about the stratum |
| 0/132 pooled | pooled p ≤ 3.4 %; "not measurably responsive" |
| **0/264 pooled** | **pooled p ≤ 1.13 %; the stratum is effectively uninformative for this instrument** |

`[OBSERVED]` **The follow-up experiment is not viable on this pool, and the reason is now measured rather than suspected.** 15 of 91 verified tasks selected (python 9, go 6, rust 0). A within-task content contrast over 15 tasks carries an MDE near 14 pp — nearly three times the ±5 pp margin the study exists to test. Running it would reproduce study 1's dilute-margin problem at twice the cost and with a *worse* task base.

`[OBSERVED]` **What this is, and is not.** It is not a contradiction of study 1, and not a re-derivation of its lesson. Study 1 showed that on a pool inside the instrument's competence band the method works (12 of 25 tasks responsive at 624 rollouts per task). This run shows the band is narrow: moving to the *hardest* polyglot exercises removes Python yield by roughly two-thirds and removes Rust and most of Go entirely. That is a **dose–response of yield against task difficulty for a fixed instrument**, which is new information and the reason the next step is a capability probe rather than another skill experiment.

### Round 32 — the turn-budget experiment is running

`[VERIFIED]` **Design.** Two cells of the main factorial — `c0000` (no documents, the run-level anchor) and `c1111` (all four) — on the same 25 frozen test tasks, 3 seeds, with `max_turns` raised from **16 to 48** and `bash_timeout` 60 → 120. 150 rollouts, sharded 13/12 across the two replicas exactly as the main run was. The condition names deliberately match the main run's so the analysis can pair the same `(task, condition)` cells across caps.

`[VERIFIED]` **Why the analysis is a difference-in-differences and not a raw cap difference.** The two caps are **two different runs**, and this harness has already produced a 5–8 pp run-level baseline shift between runs (study 1's arms). A raw `cap 48 − cap 16` difference therefore mixes the turn-budget effect with run-level drift. `turncap.py` pairs cells and reports `DiD = (c1111 − c0000)_48 − (c1111 − c0000)_16`, in which a drift that shifts both conditions equally cancels. The per-condition cap differences are reported too, and labelled secondary for exactly that reason. A genuinely randomised version would need the turn cap as a **per-condition** setting so both caps could be interleaved in one run; the harness has no such setting, so this module is the honest best available and says so in its docstring.

`[OBSERVED]` Configs were validated against the main run before launch: both shard task lists match `main_factorial_s0/s1.yaml` exactly, their union hashes to the frozen split `e4b3706a…f9bf19`, and the agent block differs from the main configs in **only** `max_turns` and `bash_timeout`.

`[OBSERVED]` `git pull` from the server failed repeatedly with `GnuTLS recv error (-110)` while GitHub was unreachable from that host, so the five new files were transferred over the existing SSH session as a base64 tar instead of through git. The repository remains the source of truth; the server working copy was synchronised by hand for this launch and the discrepancy is confined to those five paths.

### Round 34 — the baseline instability is sampling noise, not a configuration difference

`[MEASURED]` The final review called the unexplained swing in the no-document baseline (4.0 % vs 12.0 % vs 9.3 % across runs) the most likely fatal attack on every positive claim, because the +8 pp bundle contrast depends on that cell. It is testable with existing data, and the test is reassuring:

| run | no-document cell | rate |
|---|---|---|
| main factorial (`c0000`) | 3 / 74 | 4.05 % |
| generic arm (`c_empty`) | 9 / 75 | 12.00 % |
| inverted arm (`c_empty`) | 7 / 74 | 9.46 % |

- Fisher exact, main vs generic: **p = 0.130**
- Fisher exact, main vs inverted: **p = 0.327**

**Neither difference is statistically distinguishable from noise**, and the cells are *identical by construction*: in all three runs the empty condition injects **0 tokens** (verified from the rollout records), so the only thing that differs is the derived per-cell seed — which is a function of `task|condition|seed`, and the condition *name* differs (`c0000` vs `c_empty`). Different names, different draws, same treatment.

`[VERIFIED]` So the three-fold swing in point estimate is what three-to-nine successes out of seventy-five look like. That does not make the +8 pp safe — it means the honest caveat is "the no-document cell is estimated from 3 of 75 rollouts, and a rerun of the identical condition returned 9 of 75", which is a precision statement, not a confound. There is no configuration difference to hunt for.

`[OBSERVED]` This also disposes of one of the two fixes I had been considering for the follow-up. Had the swing been a config or version artefact, the content-versus-length study could have proceeded on the old baseline. It is not, so the only way to tighten that cell is more rollouts.

### Round 40 — the remedy applied, and the archive built and verified

`[MEASURED]` **The paper's own first recommendation was applied.** §16 recommended "measure the heavy cells on a larger sample than the rest of the grid". Under the rule committed in `PREREG_POSTHOC.md` **before the runs finished** (`51f8326`), both cells that carry weight $1/8$ in the per-document contrast were re-measured with 12 seed indices each:

| cell | pre-registered | re-measured (one obs per key) |
|---|---|---|
| `c0000` (all-off) | 4.05 % (3/74) | **9.70 % (29/299)** |
| `c1111` (all-on) | 12.00 % (9/75) | **8.03 % (24/299)** |

Re-evaluating the pre-registered estimator with those cells:

| estimate | value | 95 % CI |
|---|---|---|
| pre-registered, as measured | **+1.17 pp** | [−0.32, +2.66] |
| `c0000` replaced | **+0.45 pp** | [−1.12, +2.02] |
| **both heavy cells replaced** | **−0.04 pp** | **[−1.15, +1.07]** |
| corner-free (independent of `c0000`) | **+0.32 pp** | — |

and the bundle contrast falls from **+8.00 pp to −1.67 pp**. The analysis rule predicted the direction and magnitude in advance: the corner-pinned estimator meets the corner-free +0.32 pp at a corner rate of **10.85 %**, and the measured 9.70 % lands just past it. Two routes with different data and different assumptions — pinning the corner versus ignoring it — now agree on ≈+0.3–0.5 pp.

`[VERIFIED]` **The archive was built and then tested by restoring it**, not by trusting it:

- `~/research/archive/skc-v1.1-20261208/` on the host — **49 MB**, 3,693 rollouts, repo bundle, docs, trajectories, per-rollout workspaces (without build trees), environment capture, and server-side provenance.
- **Every file checksums**: 1,299 files verified with `sha256sum -c`, zero mismatches.
- **The bundle restores**: `git clone repo/skc.bundle` gives HEAD `7912f99` with tags `v1.0` and `v1.1`.
- **The headline reproduces from the archive alone**: +1.17 pp, se 0.72, 90 % CI [−0.07, +2.40], TOST EQUIVALENT.
- **Copied off the host**: `archive/skc-archive-v1.1.tar.gz` locally, sha256 `b2f9bb45…` identical at both ends — a copy that exists only on the same machine does not count as an archive.

`[OBSERVED]` The secrets scan initially flagged 15 files. All were **CPython 3.9.7 public test fixtures** (`Lib/test/*.pem`) inside one agent workspace that had downloaded and extracted the entire CPython source tree to work around a missing interpreter — 124 MB of the archive, reproducible from the command in that rollout's trajectory. Those downloads are now excluded from the workspace tarballs, which removed 66 MB and the false positives together; the scan is clean and the exclusion is documented in the archive's own README.

`[OBSERVED]` The server working copy had drifted ~20 commits behind (GitHub was unreachable from that host for much of the session, so files were being copied by hand). It was re-synced from a `git bundle`, after snapshotting the pre-sync state into the archive, after verifying that no server-only commits existed and that the 8 files differing from the bundle differed only in line endings, and with the 2 genuinely server-only configs preserved. It now sits at `7912f99` with a clean tree.

### Round 41 — upstream contribution to pstack (`cursor/plugins#1467`)

`[MEASURED]` **The study's findings went back to the library they came from.** Opened `cursor/plugins#1467`, a seven-line addition to the `eval` playbook of `pstack` (Poteto's skill library, the corpus this study measured), adding four measurement traps the playbook did not cover: per-task floor dilution, stop-reason confounding, shared-baseline leverage in factorial/leave-one-out designs, and seed replay.

**Why that file and not a new document.** The study's transferable output is not "pstack does not work" — the tasks could not measure what pstack claims (less but higher-quality code over long real tasks; 13 of 25 exercises could not respond at all). What *is* transferable is four ways to mis-measure an agent eval, each of which bit this study and each of which `eval.md` did not already guard against. The playbook already covers preregistration, a paired control arm, ceiling/floor by pilot, `k >= 2`, ablation, negative controls and blinded judging; the addition is scoped to what it lacks.

**Routing.** `backnotprop/pstack` is a mirror whose `MIRROR.md` states "carry only bug fixes… a PR that changes what a skill tells the agent belongs upstream at cursor/plugins. Decline it here." So the PR went upstream to `cursor/plugins`, where the README says "PRs are welcome" and recent community PRs have been merged. The upstream repo is also a mirror of no one: it is the source.

**Verification before opening.** The clone was sparse (`pstack`, `scripts`). `.gitattributes` marks only `harness/pstack/**` as generated, so changing a playbook needs no generator run. `node scripts/check-pstack-docs.mjs` reports the **same four problems before and after** the edit — all pre-existing `/deslop` references at `README.md:265` and `docs/guide/05-build-and-clean.md:59,59,79` — and nothing new. The committed diff is **7 additions, 0 deletions**, stored with LF (the repo's form) rather than the CRLF the Windows checkout produced, confirmed by the API's own stats.

`[OBSERVED]` The review before submission removed five claims from the first draft: the weight is `1/2^(k-1)` not `1/2^k`; "interactions down" holds only for even order; the +8 pp → −1.7 pp swing needs *both* heavy cells re-measured (the all-off cell alone gives ≈+2.35 pp); "twice" mis-describes two runs that share seed indices as one reproduction; and the stop-reason denominator is 1,200, not 1,199. All five corrections are in the committed text.

`[OBSERVED]` **A follow-up is scheduled** for 2026-12-29 10:00 Asia/Shanghai (schedule `schedule-bc7a5b81`): read `cursor/plugins#1467` and its discussion, then act on the outcome — record a merge, implement a small unambiguous change request, escalate a substantive one to the user with the maintainer's exact words, or if the PR has sat open and silent for three weeks, open **one** upstream issue that states the study plainly. The issue is constrained in advance to be an explanation and an offer rather than a re-PR, to lead with the scope caveats (short verifiable exercises; 13 of 25 tasks could not respond; nothing about long-horizon code quality), to quote the numbers including the bundle effect's failed replication, and to be dropped if unwelcome. At most one issue, ever, and no second PR on the same topic.

### Round 42 — StepFun Step Plan: the subscription uses a different base URL, and reasoning must be kept out of action parsing

`[VERIFIED]` **Two days of 402s were the wrong channel, not a missing balance.** The account is a **Step Plan subscription**, whose Credits live on a dedicated channel:

| channel | base URL | what I called |
|---|---|---|
| standard API (pay-as-you-go) | `https://api.stepfun.ai/v1` | this one — separate quota, `balance 0.00` → every model 402 |
| **Step Plan (subscription)** | **`https://api.stepfun.ai/step_plan/v1`** | the one that works |

The docs state it directly: *"The standard API channel has a separate quota… A successful call does not mean Step Plan Credits were consumed."* With the correct channel both `step-5` and `step-3.5-flash` return 200. Recorded because it is a trap any subscription-based provider can set.

`[MEASURED]` **The reasoning-channel hazard is real and quantified.** StepFun reasoning models return the chain of thought in **separate `reasoning` / `reasoning_content` fields**, with `usage.completion_tokens_details.reasoning_tokens` and `usage.prompt_tokens_details.cached_tokens` (so cache hit rate is measurable, not assumed). Probing our actual one-`<action>`-per-turn protocol:

| model | answer chars | reasoning chars | answer `<action>` blocks | `<action>` blocks inside reasoning | finish |
|---|---|---|---|---|---|
| `step-5` | 23 | **4,173** | 1 | **17** | stop |
| `step-3.5-flash` | 69 | 303 | 1 | 0 | stop |

Two consequences, both fatal if ignored:
1. **Parsing must read `content` only.** Step-5 drafted **17** `<action>` blocks while thinking and emitted **one** in the answer. Joining the fields would execute a discarded draft.
2. **A small completion cap silently empties the answer.** At `max_tokens=32`, `step-3.5-flash` returned `content: ""` with `finish_reason: length` — the exact failure that destroyed study 1's pilot. The cap has to cover reasoning **plus** the answer, or apply to the answer only.

`[MEASURED]` **Cost, recomputed from the measured reasoning volume rather than assumed.** Step-5 spent **887 reasoning tokens** on a trivial two-sentence prompt, so ~900–1,000 completion tokens per turn is the realistic figure (not the 65/turn of the local 14B). At 16 turns that is ≈16k output tokens per rollout: ≈**$0.074/rollout**, i.e. ≈**$89 for 1,200 rollouts** and ≈$266 for 3,600 — inside one Flash Plus month (1,600M Credits ≈ $228), but only just, and **Step-5 is billed at 2× Credits during 09:00–12:00 and 14:00–18:00 UTC+8 on weekdays**, so the large runs must be scheduled off-peak.

`[OBSERVED]` `step-3.5-flash` also failed protocol compliance: given our instruction it emitted `<action>execute_command>…</action>`, a different action grammar that `parse_action` will not accept, so it would loop on the reminder. `step-5` emitted a clean `<action>submit</action>`. On this evidence **step-5 is the viable API model and step-3.5-flash is not**, pending a prompt that teaches it the grammar.


### Round 43 — the novelty check found two pre-empting papers, so the question changes

`[VERIFIED]` Before spending the API budget I searched the literature. Two papers land on this project's core claims, and one of them reaches the opposite conclusion on a better-suited task suite:

- **Zhang & Long, arXiv:2611.33943** (25 Nov 2026): source-level audit and noise-aware reanalysis of **SkillsBench**, 8,769 trials / 1,531 paired cells. SkillsBench's **16.6 pp** mean lift survives in large part — grader defects explain 17 % of the summed lift, and the mean falls only from **17.6 to 15.3 pp**; **30 of 83 tasks are significantly positive**. They also already make this project's floor point: *"60 % of cells have zero baseline where loss is impossible"*, with ≤3 trials per condition detecting only losses beyond ~24–30 pp.
- **McMillan, arXiv:2605.10039** (May 2026): a **factorial** study of four config-file structure variables over **1,650 Claude Code sessions**, finding **no detectable contrast**, with affirmative-null Bayes factors (BF₁₀ 0.05–0.10) for two of the four variables.

`[OBSERVED]` So "a factorial design finds nothing, and the benchmarks are measured badly" is no longer an open contribution, and on a realistic agentic suite the opposite has been shown. Recorded in [LITERATURE.md](LITERATURE.md) §7 rather than quietly reworded.

`[VERIFIED]` **Three things in this project are still unclaimed by either paper**, and all three are measurement apparatus rather than task-family results:
1. the **submission gate** — 80.8 % of rollouts never reach a graded answer; success is **52.4 %** given a submission against **1.2 %** without; the skill documents move that rate by **−0.33 pp**;
2. the **factorial corner-cell artefact** — one displaced all-off cell shifts every effect by $\delta(-1)^{|S|}/2^{k-1}$; simulated false-positive rate **21.3 % vs 7.3 %**;
3. **seed-replay non-independence** — 92.6 % of outcomes reproduce when a seed index is reused.

`[OBSERVED]` **The question therefore moves from "is skill lift real" to "when is it real",** and the three results triangulate cleanly: real lift on SkillsBench's realistic tasks (15.3 pp), null for config-file structure on real repos (McMillan), null on short exercises behind a turn-capped harness (this project). The variable that separates them is **whether the task can respond and whether the harness lets the run finish** — and the second half of that is measurable on SkillsBench's released trials, with **no new rollouts**. That reanalysis, not the size experiment, is now the load-bearing experiment.

`[MEASURED]` Pool verification completed while this was being decided: **138 of 142** Exercism Python exercises pass the gate. Defects found across the whole 211-exercise audit: **5 that award a pass to an untouched stub** (`ledger`, `markdown` in Python; `counter`, `ledger`, `markdown` in Go) and **2 whose own reference solution fails its own tests** (`paasio`, `error-handling`), i.e. **7 of 211 (3.3 %)**. That is a concrete, citable benchmark-audit number.

### Round 44 — the budget sweep is running, and it is the only test of the attenuation story left

`[VERIFIED]` **Design, fixed before the first rollout landed.** Same model (local Qwen3-14B-AWQ), same 70 candidate tasks, same two conditions (`c0000` vs `c1111`), same scoring — **only the budget differs**:

| arm | max_turns | cumulative token budget | replica | rollouts |
|---|---|---|---|---|
| `sweep_b0` | 16 | 200 k | A | 70 × 2 × 3 = 420 |
| `sweep_b1` | 48 | 400 k | B | 420 |
| `sweep_bmax` | 96 | 800 k | B | 420 |

Prediction set, committed with the configs: **P1** the treatment does not move $P(\text{submit})$; **P2** the conditional contrast among submitters is constant across budgets; **P3** the observed lift at $B_{\max} \approx p_{\max} \times$ the conditional contrast measured at $B_0$. Falsification is explicit: if submission rises to ≥70 % while the observed lift stays near +1 pp, the attenuation story is dead.

`[MEASURED]` **Task pool chosen by a rule that never looked at outcomes.** Candidates were the verified Python exercises **minus** the frozen 25 test tasks and the 8 dev tasks (105 candidates), ranked by gold-solution line count and truncated to the top 70 (gold 10–105 lines). Ranking by code size uses the task text only; no pass rate entered the decision. This matters because choosing tasks on measured pass rates and then measuring on the same draws is selection on the dependent variable.

`[OBSERVED]` Why this replaces the cheaper test. §19 showed that conditioning on submission after the fact leaves **3 of 25 tasks** and a 95 % interval spanning 250 pp — the gate deleted the data needed to measure what the gate hid. And `step-5` cannot substitute, because it changes model and harness together: a positive result there would be a model effect by construction, not evidence about attenuation.

`[OBSERVED]` The 8-seed `step-5` calibration continues in the background but is **demoted**: it now serves the headroom/ceiling hazard and a cross-model generality check, never the reconciliation. Its rule — information $I=\sum_t k_t(8-k_t)/56$ with a pooled-rate guard in [0.15, 0.85] and the share of tasks with $1\le k\le 7$ also reported — stands as written.

### Round 45 — the budget sweep is opening the gate exactly as designed (early read)

`[MEASURED]` Partial results after ~35 minutes, restricted to non-error rollouts. These are **early numbers, not the pre-registered test**; the contrast needs the arms to fill.

| arm | budget | n | successes | $\Pr(\text{submit})$ | stop reasons |
|---|---|---|---|---|---|
| `sweep_b0` | 16 turns / 200 k | 62 | 23 (**37.1 %**) | **0.419** | submit 26, turn_cap 36 |
| `sweep_bmax` | 96 turns / 800 k | 39 | 28 (**71.8 %**) | **0.949** | submit 37, token_cap 2 |

**The manipulation works.** Raising only the budget moves the submission rate from **41.9 % to 94.9 %** and the pooled success rate from **37.1 % to 71.8 %** — a **+34.7 pp** difference in raw success. This is the first time in this project that a harness parameter has moved an outcome by an amount larger than any skill effect ever measured here, and it is measured on the same model, tasks, conditions and scoring.

`[OBSERVED]` The conditional contrast does **not** yet have the data to be read, and that is expected rather than a problem: only 11 tasks (b0) and 7 tasks (bmax) currently have both conditions present, giving 95 % intervals of [−21.9, +34.1] and [−75.4, +56.4] pp. The pre-registered test (P1–P3) runs when all 420 rollouts per arm are in.

`[OBSERVED]` What this already licenses and what it does not:
- **Licensed:** completion is not a fixed property of a task set; it is a dial, and turning it changes the success rate more than the treatment does. Any cross-study comparison of `P(submit)`-stratified effects (his 83.5 %, ours 19.1 %) is comparing settings of that dial, not a fixed instrumental property.
- **Not licensed:** any claim that the skill effect *grows* when the gate opens. The lift at the two budgets is still ±30 pp from uninformative, and with two arms at different budgets the estimate of the conditional contrast has a 1/(0.42 vs 0.95) precision mismatch that the pre-registration accounts for but no amount of reading can substitute for data.

### Round 46 — the sweep's within-arm check points the other way, and reverses which hazard is primary

`[MEASURED]` Recomputed on all non-error rows per arm (not the paired subset), split by condition. b0: 310 rows, 0 errors. bmax: 105 rows, 8 errors (7.6 %).

| arm | condition | n | $\Pr(\text{submit})$ | success |
|---|---|---|---|---|
| `b0` (16 turns) | `c0000` | 156 | 0.583 | 0.449 |
| `b0` | `c1111` | 154 | 0.571 | **0.571** |
| `bmax` (96 turns) | `c0000` | 52 | 0.962 | 0.558 |
| `bmax` | `c1111` | 45 | 0.933 | **0.622** |

Three readings, and one of them reverses an earlier conclusion:

1. **P1 holds.** The documents do not move the gate in either arm (−1.2 pp at 16 turns, −2.9 pp at 96). That is the condition under which conditioning on submission is interpretable at all, and it is now confirmed on a second task pool and at two budgets.
2. **The gate does open.** $\Pr(\text{submit})$ goes 0.58 → 0.95 when the budget rises, on the same model, tasks and scoring. Completion is a dial, not a fixed property of the instrument: cross-study completion-rate comparisons are comparisons of dial settings.
3. **`[OBSERVED]` And the observed lift does *not* grow with the budget — it shrinks** (+12.2 pp at 16 turns against +6.4 pp at 96). Both are positive, on a 70-task pool chosen by gold-solution size without ever looking at a pass rate. If anything the documents pay off *more* when runs are throttled.

`[OBSERVED]` **This reverses which hazard is primary.** The conjecture in §18–§19 was that the gate hid a real effect in the confirmatory run (+1.17 pp at a 19 % submission rate). On a pool whose tasks can respond, the same documents give **+12 pp at the *tighter* budget**. So the confirmatory run's null is better explained by **hazard 5 — a task pool in which 13 of 25 tasks could not move at all** — than by hazard 1. The gate demonstrably exists and demonstrably moves success by ~35 pp; it is simply not what produced our null.

`[OBSERVED]` Two caveats before this is treated as settled: the arms do not yet cover the same (task, condition) cells (310 vs 105 rows, and 7.6 % errors at bmax, which may concentrate on the long hard tasks), and the per-arm contrasts above are pooled over tasks without the pre-registered task-clustered interaction test. The pre-registered P1–P3 test still runs when the arms fill; this entry records what the raw split already shows and does not pre-empt it.

`[CONJECTURE]` If it holds, the paper's emphasis changes: **headroom is the hazard that produces nulls; the completion gate is the hazard that inflates or deflates them depending on which side the budget sits.** That is a better story than the one I went looking for, and it is what the data is telling me.

`[OBSERVED]` **Caveat added to the previous entry before it hardens.** The claim "the observed lift shrinks with the budget (+12.2 pp at 16 turns against +6.4 pp at 96)" is **not yet a finding**. Those are pooled rates over unequal and partial task coverage (156/154 and 52/45 rows) with no task-clustered interval on the difference between arms; a 5.8 pp gap on those counts is comfortably inside noise. What *is* established from the same numbers is narrower and survives: on a 70-task pool chosen without reference to any pass rate, the four documents show a **positive** all-on-versus-none difference at the **tight** budget (+12.2 pp pooled) — so the confirmatory run's null is better explained by that pool's headroom (13 of 25 tasks immovable) than by its gate. The comparison of +12.2 against +6.4 must wait for the pre-registered task-clustered interaction test.

`[OBSERVED]` A second reason to be careful, recorded now: the new pool's overall success is about **51 %** against about **11 %** on the frozen 25. That is the expected consequence of ranking candidates by gold-solution size — bigger reference solutions are on average easier for this model — and it means the 70-task pool is a *different kind of test*, not a harder or fairer version of the old one. Any headroom claim has to be phrased as "effect size depends on the pool's responsiveness", with both pools reported, never as "the effect is really +12 pp".

### Round 47 — the same 25 tasks are 52 % dead for one model and 28 % dead for another

`[MEASURED]` The 8-seed `step-5` calibration on the **frozen 25 test tasks**, no documents:

| instrument | pooled pass | at 0/8 | at 8/8 | $1\le k\le 7$ | information $I$ |
|---|---|---|---|---|---|
| Qwen3-14B-AWQ, 16 turns | ≈11 % | **13/25** | 1 | — | — |
| `step-5`, 48 turns | **59.3 %** (112/189) | **7** | 8 | **10/25** | **2.04** |

`[OBSERVED]` This is the cleanest demonstration of hazard 5 in the project, and it costs no argument: **the same task suite, the same four documents, and the headroom differs by a factor of two purely because the model differs.** A study that freezes its suite without measuring responsiveness *on its own instrument* is choosing how much power to throw away and never learning that it did.

`[OBSERVED]` It also reframes the confirmatory result correctly. The 14B's null is not evidence about these documents; it is evidence about these documents **on a suite that was 52 % immovable for that model**. The right follow-up is the same factorial on the instrument where 40 % of the suite is informative — which is now measured rather than hoped for, and which the hosted `step-5` channel makes affordable.

`[VERIFIED]` The paper's hazard-5 `[PENDING]` is now filled from this run. One `[PENDING]` remains: the pre-registered P1–P3 test of the budget sweep.

### Round 48 — the completed `b0` arm corrects two of my own partial reads

`[MEASURED]` `sweep_b0` finished: **420/420 rollouts, 0 errors**, mean 12.0 turns, 6 workers over 70 tasks × 2 conditions × 3 seeds.

| condition | n | $\Pr(\text{submit})$ | success |
|---|---|---|---|
| `c0000` | 210 | 0.581 | 0.471 |
| `c1111` | 210 | 0.519 | 0.514 |
| difference | | **−6.2 pp** | **+4.3 pp** |

Task-clustered all-on-versus-none contrast over all **70** tasks: **+4.29 pp, se 4.55, 95 % CI [−4.78, +13.36], p = 0.349**.

`[OBSERVED]` **Correction 1.** Round 45 read this arm at n = 62 and reported the contrast as "+12.2 pp"; at n = 210 per condition it is **+4.29 pp and not distinguishable from zero**. The earlier figure was a partial-coverage artefact of exactly the kind this project keeps finding, and it was mine. The number to quote is the completed one.

`[OBSERVED]` **Correction 2.** Round 46's headline — "the observed lift shrinks with the budget (+12.2 pp at 16 turns vs +6.4 pp at 96)" — loses its larger term. The completed 16-turn estimate is **+4.3 pp**, so any comparison with `bmax` has to be redone from the finished arms. The narrow claim I defended in the round-46 caveat survives unchanged: on this 70-task pool the documents show a **small positive** difference at the tight budget, which is compatible with the confirmatory run's null being driven by that pool's headroom rather than by its gate.

`[MEASURED]` **P1 now has its first real test, and it leans against the treatment.** At 16 turns the documents lower the submission rate by **6.2 pp** (0.581 → 0.519); with n = 210 per arm the standard error is ≈ 4.8 pp, so this is not significant, but the sign is the one the mechanism predicts — four documents of injected text consume turns. P1 as written ("the treatment does not move $\Pr(\text{submit})$") is therefore **not confirmed at the tight budget**; it must be re-read at `bmax`, where the budget is not scarce.

`[VERIFIED]` **Operational error found and fixed.** When `bmax` was moved off replica A it was pointed at **port 8001**, which is the replica `sweep_b1` was already configured to use — so two arms shared one GPU and `sweep_b1` stalled at 48 rollouts for ~30 minutes while `b0`'s replica sat idle. `sweep_b1` was stopped, repointed to **8000**, its stale `RunLock` cleared, and it resumed correctly ("48 done, 372 to run"). Recorded because the stalled arm looked like ordinary slowness in the progress counts, and only the per-run process listing exposed it: **check the replica a run is actually pointed at, not just whether its process is alive.**
