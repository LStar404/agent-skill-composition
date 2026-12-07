# Agent Skill Composition

**Is it the words or the tokens?** A placebo-controlled factorial decomposition of prompt-only agent skills.

Status: **active research, round 1** (started 2026-12-07). No experimental results yet — see [RESEARCH_LOG.md](RESEARCH_LOG.md) for what has actually been verified so the docs cannot drift ahead of the evidence.

---

## 1. The question

Agent "skills" (e.g. `pstack`, `anthropic/skills`, `obra/superpowers`) are plain markdown files injected into an agent's context. Practitioners combine them freely, and a large method literature now optimizes *which* skills to retrieve and *how to order* them (GraSP, Graph-of-Skills, HiSkill, SkillRSI, ...).

Two findings in that literature make the composition question urgent rather than cosmetic:

- The same skills **help some model–harness configurations and hurt others on 36.78% of tasks** ([arXiv:2610.08875](https://arxiv.org/abs/2610.08875)).
- **Length-matched placebos reproduce much of the measured skill gain** (reported in [arXiv:2612.07398](https://arxiv.org/abs/2612.07398)).

If the second is true in general, then much of "skill engineering" is token-count engineering, and *composition* effects may be nothing but accumulated length. Nobody, as far as our literature scan goes, has separated these.

## 2. What we measure

For a task distribution $\mathcal{T}$, a fixed model, and a skill subset $S$ drawn from a library $\mathcal{L}$, define

$$f(S) = \mathbb{E}_{\tau \sim \mathcal{T}}\left[\text{success}\right], \qquad c(S) = \text{injected tokens} + \text{agent tokens}$$

and decompose the **set function** $f$ by Möbius / ANOVA over the Boolean lattice:

$$f(S) = \sum_{A \subseteq S} m(A), \qquad m(\varnothing) = f(\varnothing)$$

with $m(\{i\})$ the single-skill effect, $m(\{i,j\})$ the pairwise interaction (positive = synergy, negative = interference), and so on. The scientific claims we want to test:

- **H1 (interaction magnitude).** Pairwise interactions are small relative to main effects: the random-effects standard deviation $\tau$ of $m(\{i,j\})$ is below an equivalence bound.
- **H2 (submodularity sign).** $f$ is submodular on average — $\mathbb{E}[m(\{i,j\})] \le 0$, i.e. skills show diminishing returns (the assumption that justifies greedy selection).
- **H3 (predictability).** The sign and size of $m(\{i,j\})$ are predicted by *text-level* features of the two skill documents (directive conflict, semantic redundancy, combined length) — not by their identities.

And one methodological claim that gates all of the above:

- **H0 (semantic vs. length).** Real skills beat *length- and structure-matched generic placebos*, and **inverted skills** (directives flipped, same length) move both behavior and success in the opposite direction. If H0 fails, H1–H3 are about prompt length, not about skills, and we say so.

See [HYPOTHESES.md](HYPOTHESES.md) for predictions, falsification criteria and current status of each.

## 3. Design in one paragraph

A $2^k$ full factorial over $k$ factors, where factors are **6 real pstack skills + 2 length-matched placebos**, crossed with all task instances (tasks are complete blocks). Every cell is one condition $S$; every task is attempted under every condition. Primary analysis is a linear probability model with task fixed effects and task-clustered standard errors; interactions are the coefficients of interest. A separate **control ladder** (L0 none → L1 off-topic filler → L2 generic advice → L3 real skill → L4 inverted skill → L5 token-shuffled skill) decomposes any measured effect into length, instruction-genre, and semantics. Deterministic verifiers decide success (unit tests), and **behavioral probes** on the trajectory separate "the model ignored the skill" from "the model followed the skill and it did not help".

## 4. Infrastructure (verified 2026-12-07)

| Item | Value |
|---|---|
| Compute | 2× NVIDIA RTX 3090 (24 GB), 64 cores, 125 GB RAM, Ubuntu, driver 550.120 / CUDA 12.4 |
| Access | `ssh jiajian@10.147.20.54` (passwordless), remote work dir `~/research` |
| Serving | vLLM 0.8.5, OpenAI-compatible API, tensor-parallel = 2 |
| Primary model | `Qwen/Qwen3-30B-A3B-GPTQ-Int4` (MoE, 3B active — the only way 12.8k rollouts are affordable) |
| Secondary model | `Qwen/Qwen3-8B` (capability axis) |
| Network | HuggingFace blocked from the server; **ModelScope works** (all model/data pulls go through it) |
| Task suite | Python only — the server has `python3` + `g++` and **no docker**; polyglot python practice set (34 tasks), expansion planned |
| Budget | shared server; no paid APIs; runs are `nohup`-detached with resumable JSONL logs |

## 5. Repository map

```
LITERATURE.md      related work and the gap, with links
HYPOTHESES.md      H0–H3, predictions, falsification criteria, status
EXPERIMENTS.md     experiment specs and run records
RESULTS.md         results + statistics (empty until there are results)
THEORY.md          formal model, propositions, proofs
FAILURES.md        negative results and dead ends
ROADMAP.md         ordered next steps
RESEARCH_LOG.md    dated log of what was done and verified
PREREGISTRATION.md frozen hypotheses/analysis plan (before touching test set)
src/skcompose/     harness: tasks, skills, agent loop, sandbox, runner, analysis
data/corpus/       vendored skill texts (pinned commit) + controls
data/external/     task suites (git submodules / pinned clones)
results/           raw rollouts (JSONL), not source
```

## 6. Reproduce

```bash
# local (analysis only)
python -m skcompose.analysis.report results/run-*.jsonl

# server (serving + rollouts)
ssh jiajian@10.147.20.54
~/research/start_server.sh          # vLLM, TP=2, port 8000
python -m skcompose.runner --config configs/stage1_factorial.yaml
```

## 7. Integrity rules

- Nothing is reported as a finding until it is in `RESULTS.md` with n, an effect size, a CI and the run id that produced it.
- Every claim is tagged `[PROVEN]`, `[MEASURED]`, `[OBSERVED]` (preliminary), `[CONJECTURE]`, or `[SPECULATION]`.
- Failed experiments go to `FAILURES.md`, not to `/dev/null`.
- The test split is created once, frozen, and not touched until the analysis plan is preregistered.
- No numbers are ever typed by hand into a document; they are generated from `results/` by `src/skcompose/analysis/report.py`.
