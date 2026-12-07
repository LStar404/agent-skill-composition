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
- **Behavioral probes** are mandatory, to separate "the model ignored the skill" from "the model followed the skill and it did not help": did it write a test before source, did it run tests before submitting, comment density, read-before-edit.
- **Power.** σ² ≈ 0.25 near p=0.5 → SE(pairwise interaction) = 4σ/√N. To detect a 5 pp interaction on one prespecified pair needs ≈ 12.8k rollouts. Therefore the primary hypotheses must be **pooled** (variance component τ, mean interaction, feature coefficient γ), not per-pair.
- **Design.** Full 2^k factorial, tasks as complete blocks, analysis by linear probability model with task fixed effects and task-clustered SEs; permutation test for the interaction block; report both pp and log-odds because near-ceiling tasks manufacture spurious negative pp interactions.
- **Model.** Qwen3-30B-A3B in 4-bit as primary (MoE, 3B active — the only way thousands of rollouts are affordable), plus a second model for the capability axis.
- **Go/no-go** at the end of the pilot: (G1) ≥150 mid-difficulty tasks; (G2) 12.8k rollouts finish in ≤36 h; (G3) behavioral probes move in the predicted direction for ≥4/6 skills; (G4) some arm moves success ≥4 pp on dev; (G5) real vs. L2-generic differ.

### Infrastructure

`[VERIFIED]` Remote host reached at `ssh jiajian@10.147.20.54` (passwordless): 2× RTX 3090 (24 GB, both idle), 64 cores, 125 GB RAM, 6.7 TB free, Ubuntu, driver 550.120 / CUDA 12.4. **No docker**; `python3` 3.10 and `g++` present, no node/go/cargo/java. HuggingFace egress is blocked; ModelScope works, so every download goes through ModelScope.

`[VERIFIED]` Serving stack stood up in `~/research/.venv85`: vLLM 0.8.5.post1 + torch 2.6.0 (cu124, compatible with the 550 driver). `transformers` had to be pinned to 4.51.3 — the unpinned install pulled transformers 5.x, which crashes vLLM 0.8.5 in `get_cached_tokenizer` (`Qwen2Tokenizer has no attribute all_special_tokens_extended`). Model `Qwen/Qwen3-30B-A3B-GPTQ-Int4` (16 GB) downloaded from ModelScope; served with `--tensor-parallel-size 2 --max-model-len 16384 --enable-prefix-caching`.

`[OBSERVED]` The ZeroTier link to the host drops for minutes at a time. Operational consequence: everything remote must be `nohup setsid`-detached with log files, and long commands must never be run inline over ssh (a dropped link silently skips the command — this happened twice).

### Code

`[VERIFIED]` Wrote `src/skcompose/` core: `types.py` (Task/Skill/Condition/Rollout records), `tasks.py` (polyglot exercise loader + `verify` + `selfcheck`, which rejects any task whose gold solution fails or whose pristine stub passes), `skills.py` (corpus loader, byte-deterministic injection, token counting, length/structure matching with `assert_matched`), `sandbox.py` (bounded subprocess runner with process-group kill). **18/18 tests pass.**

`[VERIFIED]` The timeout test caught a genuine harness bug: on Windows `proc.kill()` kills only the shell and orphans the grandchild, which then holds the pipes, so the runner blocked ~6.6 s on a 1 s timeout. Fixed by killing the process tree (`killpg` on POSIX, `taskkill /F /T` on Windows) and bounding the drain. This is exactly the failure mode the docstring promised to prevent, and it was found by a test rather than a live run.

`[VERIFIED]` Vendored the pstack corpus: 60 skill documents (`data/corpus/pstack/<id>/SKILL.md`). Sizes: total 196 KB ≈ 56 k tokens, i.e. **the whole library cannot be injected**; individual skills range 395 B (`principle-exhaust-the-design-space`, ≈110 tokens) to 16 KB (`poteto-help`, ≈4.6 k tokens). The 24 `principle-*` skills are all 395–1,408 B (≈110–400 tokens), which makes them unusually convenient as composable factors — several can be injected at once without exhausting the context.

`[VERIFIED]` Archived the repository at `https://github.com/LStar404/agent-skill-composition`, first commit `ccd86ab`, pushed via a repository-scoped deploy key.

### Not yet done (round 2)

- Model server smoke test (completion + throughput benchmark at several concurrency levels).
- `llm.py`, `prompts.py`, `agent.py`, `probes.py`, `config.py` (the agent loop itself).
- Control-ladder placebo documents (L1/L2/L4/L5) for the chosen factor skills — L4 must be hand-written inversions, never model-generated.
- Task suite self-check and difficulty calibration; dev/test split; preregistration before any test-set contact.
