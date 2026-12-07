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
