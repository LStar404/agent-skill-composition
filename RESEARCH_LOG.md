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
