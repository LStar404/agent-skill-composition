# Literature

Not a survey — only what changes our design, plus the gap we are aiming at. Every entry was actually read (abstract at minimum, full text where marked), and no citation here is second-hand from a summary of a summary.

**Scope note.** This is a fast-moving area and the three closest papers are from 2026. Our position is stated against them explicitly, in `Research gap` below. If a closer paper appears, the honest move is to change the question, not the terminology (see the integrity rule in [README.md](README.md#7-integrity-rules)).

---

## 1. The three papers that define our gap

### SkillRSI — *Rethinking Agent Skill Orchestration: Do we Need to Compile Skills Before Each Execution?*
Yu, Zhong, Zou (PKU). arXiv:2612.07398, Dec 2026. [link](https://arxiv.org/abs/2612.07398) · **read in full**

Claims skill orchestration can be moved *before* test time: successful trajectories of a task type share one ordered composition, so compile one "prefab" per task type offline, then just route and fill slots at test time. Beats skill-retrieval/graph methods on ALFWorld, ScienceWorld, WebShop, MedCalc-Bench; prefabs compiled by a strong model transfer to a weaker one.

**Why it matters to us** — two observations buried in its related work, which we treat as established constraints:
- *"skill gains degrade consistently and approach the no-skill baseline in the most challenging scenarios"*;
- **length-matched placebos reproduce much of the measured gain**.

The second one is the reason our study leads with a placebo decomposition rather than with composition alone. If we measured only $f(S)$ for real skills, a reviewer could attribute every effect to tokens and we would have no answer.

### An Empirical Study of Agent Skills' Downstream Utility
Cheng, Zhao, Liu, Huang, Xing, Ren. arXiv:2610.08875, Oct 2026. [link](https://arxiv.org/abs/2610.08875) · **abstract + design read**

87 SkillsBench tasks, 9 model–harness configurations, candidates drawn from a 37,596-skill corpus. Defines downstream utility as pass-rate difference from no-skill under the same configuration. Finds **the same skills help some configurations and hurt others on 36.78% of tasks**; recommended procedures can become an execution burden; organization matters (Stage Plan and Dependency DAG beat a plain use-order, with DAG gains concentrated at 5–6 skills); reranking by "support for required operations" gains 4.35–5.80 pp.

**Why it matters** — this is the closest work to a "composition matters" claim, and it is a *skill × configuration* interaction, not a skill × skill one. It also supplies the warning we design around: benefit is configuration-dependent, so a single-model, single-harness result is weak evidence unless the design is explicitly about that one configuration.

### The Scaling Laws of Skills in LLM Agent Systems
Chen et al. arXiv:2605.16508, May 2026. [link](https://arxiv.org/abs/2605.16508) · **abstract read**

15 frontier LLMs, 1,141 skills, 3M+ routing/execution decisions. Two coupled laws: routing accuracy decays **logarithmically** in library size (R² > 0.97); joint routing is approximately multiplicative *before* state realization; correct execution can rescue downstream decisions ~4×. A single slope parameter couples the two.

**Why it matters** — the multiplicative-routing law is an *independence* statement, but about **routing**, before any skill is executed. Nobody in this set has tested additivity of the *execution* outcome under forced injection. That is the space we occupy.

---

## 2. Method families that solve the neighbouring problem

All of these treat skill use as retrieval-and-assembly over a library, i.e. they optimize *which* skills to load, not *what happens when they are all loaded*:

- **GraSP** — compiles retrieved skills into a dependency graph, repairs it during execution.
- **Graph-of-Skills / HiSkill** — retrieve dependency-aware subgraphs of a skill graph.
- **Skill-sequence decoding** and per-task skill synthesis.
- **Progressive disclosure** over very large libraries (metadata first, bodies on demand).

Implication for us: the field has a rich toolkit for *selection*. It has little machinery for *combination effects*. Our factorial design is deliberately orthogonal to that line.

## 3. Adjacent work we must not collide with

- **Instruction hierarchy / multi-instruction conflict** — e.g. *Where Instruction Hierarchy Breaks* (arXiv:2606.07808), *Many-Tier Instruction Hierarchy in LLM Agents* (arXiv:2604.09443). These study *conflicting instructions* directly; our conflict feature (H3) should cite and reuse their framing rather than invent one.
- **Context rot / lost-in-the-middle** — the mechanism behind an "instruction load" penalty. If our length-vs-semantics decomposition finds a large length effect, this literature is the explanation and must be cited.
- **pass^k / reliability** (τ-bench line) — the template for our secondary metric S1 (skills as variance reducers).
- **Shapley/interaction attribution for prompt components** — SHAP-IQ and related. Reviewers will point at it; our contribution is not the attribution method but a *pre-registered, placebo-controlled measurement* of it in a real agent loop, with sign predictions.
- **Voyager / procedural-memory and self-evolving skill libraries** — the ancestor of the "self-evolving harness" stage; not our first paper.

## 4. The object under study

`pstack` (Poteto; mirror `backnotprop/pstack`, upstream `cursor/plugins/pstack`): 60 prompt-only `SKILL.md` files, no runtime, no tools, a declared dependency graph in the README (`poteto-mode` → most `principle-*`; `teach` → `how`,`why`; `blast-radius` → `arena`,`how`,`why`,`unslop`). 22 `principle-*` skills are 110–400 tokens each; whole corpus ≈ 56 k tokens.

Why this library is the right instrument: (i) it is real, used in production by practitioners, not a synthetic construct; (ii) it has **no runtime**, so injection is the only mechanism — there is no tool-use confound; (iii) its `principle-*` skills are small, so several can be injected at once without context pressure, which is what makes a factorial feasible; (iv) it publishes a dependency graph, giving us a *pre-registered* prediction for some of the interaction signs (secondary hypothesis S2).

## 5. Research gap (the claim we will have to defend)

> Given a **fixed set of skills force-injected** into an otherwise identical harness, is the task-success set function $f(S)$ additive in its single-skill effects, and is any non-additivity attributable to *semantic content* rather than to the *token count* the content arrives with?

Nobody in §1 answers this: (i) SkillRSI and the utility study study selection/ordering/organization, and their interactions are with the *configuration*, not between *skills*; (ii) the scaling-law paper tests independence of routing, not of execution outcome; (iii) the placebo finding is used as a control on a *main effect*, never as a decomposition of the interaction structure.

**Falsifiable in both directions** — see [HYPOTHESES.md](HYPOTHESES.md). If skills turn out additive and semantic, that validates the field's practice of stacking skills and makes selection tractable. If they turn out non-additive or non-semantic, it invalidates a lot of published "skill engineering". Either result is worth a paper, which is the main reason we chose it.

## 6. What we deliberately do not claim

- Not a new orchestration method (SkillRSI and the graph methods own that).
- Not a frontier-model result: our models are ≤14B dense served locally, and the claim is scoped accordingly.
- Not a claim about skills-in-general: one library (pstack), one task family (short verifiable coding exercises), one harness. The second library and second task family are on the roadmap, not in the current claim.

---

## 7. Novelty check, 2026-12-08 — two papers partly pre-empt this work, and one reframes it

Found by search before continuing, and recorded immediately because the goal's integrity rule says an overlap is a reason to change the question, not to rename it.

### 7.1 Zhang & Long, *What Does Skill Lift Actually Measure? A Source-Code-Level Audit and Noise-Aware Reanalysis of SkillsBench* (arXiv:2611.33943, 25 Nov 2026)

SkillsBench reports that human-curated skills raise pass rates by **16.6 pp** on average. They audit it at source-code level and reanalyze **8,769 public trials / 1,531 paired cells**:

- two controlled-verified grader dependencies plus one operational-definition gap account for **17 % of the summed lift** (those cells average 68.4 pp); excluding them moves the mean from **17.6 pp to 15.3 pp**;
- four tasks retain placeholder skill directories; OpenHands injects **48 built-in skills** in 155 of 184 audited with-skill trajectories;
- across 83 observable tasks the gains are **genuine** (30 significantly positive at 10 % FDR), and no task shows a significant loss;
- **"60 % of cells have zero baseline where loss is impossible"**, and with ≤3 trials per condition only losses beyond ~24–30 pp are detectable — this is the same floor-dilution argument as this project's 13-of-25-at-0/624;
- baseline-conditioned gates "gain" 1.7–2.8 pp in offline replay but still gain 3.5–6.1 pp **after permuting condition labels**, and show no held-out improvement.

**What this pre-empts.** The source-level audit of a skill benchmark, the floor/zero-baseline dilution argument, small-n power reasoning, and a permutation/placebo test. Our "everyone is measuring this badly" framing is no longer novel on its own.

**What it leaves open, and what this project has that it does not.** Their conclusion is that **skill lift is real on SkillsBench**. They do not measure:
1. the **submission gate** — the share of agentic rollouts that never reach a graded answer. This project measured **80.8 % stopping at the turn cap**, success **52.4 %** given a submission against **1.2 %** without, and that the documents **do not move that gate** (−0.33 pp). No paper in this list measures it;
2. the **factorial corner-cell artefact** — a single displaced all-off cell in a task-blocked $2^k$ design shifting every effect by $\delta(-1)^{|S|}/2^{k-1}$, quantified by simulation at **21.3 % vs 7.3 %** false-positive rate for the all-on contrast;
3. **seed-replay non-independence** — reusing a seed index reproduces **92.6 %** of individual outcomes, so a same-index "replication" is not one;
4. a **pre-registered factorial on a different task family** whose own headline failed its replication.

### 7.2 McMillan, *Instruction Adherence in Coding Agent Configuration Files: A Factorial Study of Four File-Structure Variables* (arXiv:2605.10039, 11 May 2026)

A factorial study of four **structural** variables (file size, instruction position, file architecture, cross-file contradictions) over **1,650 Claude Code sessions / 16,050 function-level observations**, two TypeScript codebases, three frontier models, five tasks:

- **none of the four variables or three two-way interactions produces a detectable contrast** after multiple-testing correction; size and conflict nulls are *affirmative* (BF₁₀ 0.05–0.10), position and architecture are failures to reject;
- the largest effect is within-session: ~**5.6 % lower odds of compliance per additional generated function** (OR = 0.944), non-monotonic, found during analysis rather than pre-specified.

**What this pre-empts.** "A factorial design finds no detectable effect of how a prompt file is organised" — a close cousin of this project's factorial null, at 14× our session count, done properly with Bayes factors for the nulls.

**What it leaves open.** Their manipulation is *file structure*, not *skill content*; their outcome is *compliance with an annotation*, not task success; and they do not measure the gate, the corner cell or seed replay either. Their affirmative-null Bayes-factor reporting is **better than this project's TOST** and should be adopted.

### 7.3 The repositioning this forces

The three results now triangulate, and the interesting question is no longer "is skill lift real" but **when it is real**:

| study | task family | result |
|---|---|---|
| SkillsBench + Zhang & Long | realistic multi-file agentic tasks | **real lift**, 15.3 pp after correcting grader defects |
| McMillan | config-file *structure* on two repos | **null** (affirmative for two variables) |
| this project | short verifiable exercises, fixed 16–48 turn harness | **null**, and 13/25 tasks could not respond at all |

That is a coherent, novel contribution: **skill lift is real where the task suite can respond and the harness lets the run finish; it disappears where either fails.** The submission gate is the mechanism nobody has measured, and it is measurable on **their** public data — SkillsBench released 8,769 trials. Reanalysing those trials for stop-reason structure is the audit that turns this from a post-mortem into a finding, and it needs no new rollouts.
