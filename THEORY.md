# Theory

A formal object, a decomposition, and what the decomposition would mean. Every claim here is marked: `PROVEN` (short proof given), `DEFINITION`, or `CONJECTURE` (stated to be tested). **Status: this file was written before the experiment; §7 records what the data did to each conjecture.** The formal apparatus in §1–§6 is unchanged — the experiment tested one part of it (the pooled first-order term) and left the rest untested.

---

## 1. The harness as a set function

**DEFINITION.** Fix a model $\pi$, a task distribution $\mathcal{T}$, and an injector that places a text block at a fixed position in the system prompt. For a finite skill library $\mathcal{L}=\{1,\dots,k\}$ and a subset $S\subseteq \mathcal{L}$, let $f(S)\in[0,1]$ be the probability that a rollout succeeds:

$$f(S) = \Pr_{\tau \sim \mathcal{T},\ \omega \sim \pi(\cdot\mid S)}\big[\text{task succeeds}\big],$$

where $\omega$ denotes all sampling randomness (seeds, tool outputs). Let $c(S)$ be the expected total token cost of a rollout under $S$.

**DEFINITION (Möbius transform).** By inclusion–exclusion,

$$m(A) = \sum_{B\subseteq A} (-1)^{|A|-|B|} f(B), \qquad f(S)=\sum_{A\subseteq S} m(A).$$

$m(\varnothing)=f(\varnothing)$ is the no-skill baseline, $m(\{i\})$ is the *exclusive* effect of skill $i$ (its gain when added alone to nothing), and for $|A|\ge 2$, $m(A)$ is the higher-order interaction of exactly the skills in $A$ — the part of their joint effect not explained by any proper subset.

**PROVEN (relation to the regression we actually fit).** With effects coding $x_i = 2z_i-1$, $z_i=\mathbf{1}[i\in S]$, the model $f(S)=\sum_A m(A)\prod_{i\in A}z_i$ becomes a polynomial in $x$. Writing $\beta_A$ for the coefficient of $\prod_{i\in A}x_i$,

$$m(A) = 2^{|A|}\sum_{B\supseteq A}(-1)^{|B|-|A|}\beta_B .$$

*Proof.* Substitute $z_i=(1+x_i)/2$ and collect the coefficient of $\prod_{i\in A}x_i$; the sum over $B\supseteq A$ of $m(B)2^{-|B|}$ gives $\beta_A$, and inverting the binomial sum yields the stated form. ∎

Consequences used downstream: for a pairwise model, $m(\{i,j\}) = 4\beta_{ij}$, i.e. the raw $2\times2$ contrast $f(11)-f(10)-f(01)+f(00)$; and $m(\{i\}) = 2(\beta_i-\sum_j \beta_{ij})$. This identity is checked numerically in the test suite (agreement to $10^{-9}$), because an off-by-two here would silently rescale every reported interaction.

**Remark (two scales).** $f$ is a probability, so additivity can be asserted in probability points (LPM, what we report) or in log-odds (logistic). These are *different hypotheses* and can disagree: on a task with near-ceiling pass rate, a constant multiplicative effect in odds necessarily produces negative interactions in probability points. We therefore report both and state that the headline claim is about the probability scale, which is the decision-relevant one. This is not a technicality — it is the most likely way for a reviewer to overturn an interaction claim.

## 2. The placebo decomposition (testing H0)

**DEFINITION.** For a real skill $i$ with length $\ell_i$, let $L_1(i)$ be an off-topic text of length $\ell_i$ in skill formatting, $L_2(i)$ length- and structure-matched generic advice, $L_4(i)$ the same directives inverted, $L_5(i)$ the same tokens shuffled. Define

$$\Delta_{\text{len}} = f(L_1)-f(\varnothing),\quad
\Delta_{\text{genre}} = f(L_2)-f(L_1),\quad
\Delta_{\text{sem}} = f(\{i\})-f(L_2).$$

**DEFINITION.** Skill $i$ is *content-effective* if $\Delta_{\text{sem}}$ exceeds a pre-specified equivalence margin $\delta$ (planned: 3 pp, TOST), and *direction-sensitive* if $\operatorname{sign}\Delta_{\text{sem}} = -\operatorname{sign}\big(f(L_4)-f(L_2)\big)$ beyond $\delta$.

**CONJECTURE (H0).** Some `principle-*` skills are content-effective and direction-sensitive on short coding tasks.

Why L4 is the decisive arm: a generic-but-verbose prompt cannot be inverted. If the inverted directive moves success in the *opposite* direction from the real one, the effect is carried by meaning rather than by length or register. If $f(L_4)\approx f(\{i\})$, no amount of "it worked because the prompt is longer" survives, and the honest conclusion is that the skill's words are decorative.

**Remark (why equivalence, not difference, is the interesting test).** A null result from a difference test is uninformative ("not significant"). An equivalence test with a pre-registered margin is informative: it licenses the positive claim "the semantic effect is smaller than $\delta$". This is why the margin must be fixed before the test set is touched.

## 3. What additivity would mean (H1, H2)

**DEFINITION.** $f$ is *submodular* if for all $S\subseteq T$ and $i\notin T$, $f(S\cup\{i\})-f(S) \ge f(T\cup\{i\})-f(T)$.

**PROVEN.** In a pairwise model, $f$ is submodular iff $\beta_{ij}\le 0$ for all $i\neq j$ (equivalently $m(\{i,j\})\le 0$).

*Proof.* The interaction term of $\{i,j\}$ is the only term that changes the discrete derivative of $f$ with respect to $i$ when $j$ is added, and its coefficient in the derivative is $\beta_{ij}$ (times a positive constant under effects coding). ∎

Three regimes, each with a different methodological moral:

| Interaction structure | Consequence for the field |
|---|---|
| $\mathbb{E}_\tau[m_{ij}] \le 0$, small $\tau$ (submodular, approximately additive) | Greedy skill selection is near-optimal and stacking skills is safe; every method that searches combinations is optimizing noise. |
| Negative but large $\tau$ (strong interference) | Combination choice matters and is *predictable* only if H3 holds; a deployment should use few skills, chosen by measured interference. |
| Positive mean (supermodular / synergy) | Greedy selection is provably bad; the interesting object is bundles, and the field's one-skill-at-a-time ablations systematically underestimate combination value. |

**CONJECTURE (H1/H2).** $\mathbb{E}[m_{ij}]<0$ with modest $\tau$, i.e. the submodular/approximately-additive regime.

Mechanism we will test against, not assume: longer prompts dilute instruction-following (context "rot"), and conflicting directives consume the same behavioural budget, so each additional skill should help less than the last — *provided* the skills are not complementary (e.g. "write the test first" and "run the tests before you finish" plausibly are).

## 4. A load/dilution model (falsifiable, not decorative)

**DEFINITION.** Let $\ell(S)=\sum_{i\in S}\ell_i$ be injected length. Suppose each skill contributes information $v_i\ge 0$ but attenuates all instructions through a load factor $\rho(\ell)$:

$$f(S) \approx \sigma\!\Big(\rho\big(\ell(S)\big)\sum_{i\in S}u_i + b_t\Big), \qquad \rho(\ell)=\big(1+\ell/\ell_0\big)^{-\gamma},$$

with $u_i$ in log-odds units, $\gamma\ge 0$ a dilution exponent, $\ell_0$ a scale, $b_t$ a task intercept.

**Predictions.** (i) For small subsets and short skills, $f$ rises then falls in $|S|$: there is an interior optimal subset size at fixed skill quality. (ii) Because $\rho$ depends only on *total length*, real and length-matched placebo skills are indistinguishable at equal $\ell$ — this is exactly the alternative hypothesis that H0 must beat. (iii) The model imposes a testable restriction: the effect of any skill is predicted by its own length and the running total, so a skill's marginal value should decline with the *length* of the other skills present, not with their *identity*. We can therefore test identity effects at matched length, which is a sharper version of H0 and does not need the full factorial.

This model is deliberately simple and wrong in detail — its job is to be a *baseline that must be rejected* for the semantic claim to be interesting. If the data fit it well, that is a publishable finding in itself and we will say so.

## 5. Predictability (H3)

**CONJECTURE.** $m(\{i,j\}) = \gamma^\top z_{ij} + \varepsilon_{ij}$ where $z_{ij}$ are computable from the two skill texts: (a) *directive conflict* — an opposed pair of imperatives ("remove before adding" vs "explore the design space first"); (b) *redundancy* — embedding similarity, expected to waste budget ($-$); (c) *complementarity* — one skill's output is the other's input ($+$); (d) combined length.

Feasibility caveat, stated up front: with $k=6$ factors there are only 15 pairs, so a fitted $\gamma$ has almost no power. H3 therefore requires the larger design (16–20 factors, random subsets) before it can be tested at all; it is listed here because it determines what the main experiment must be able to support, not because it is testable today.

## 6. Open formal questions (not yet answers)

- Is there a task-level covariate (baseline difficulty, task length) that explains the *sign* of interactions well enough to predict the optimal subset per task? If yes, the "adaptive harness" stage follows from the theory rather than being bolted on.
- Does the interaction structure survive a change of model (8B vs 14B)? Formally: is $m^{(8B)}(A)$ monotonically related to $m^{(14B)}(A)$ across subsets? A "yes" would justify compiling a skill set once for all models — the strongest possible result for practice.
- What is the right notion of reliability? Candidate: skills reduce $\mathrm{Var}[\text{success}]$ across seeds while leaving $\mathbb{E}[\text{success}]$ flat. This is a set-function property in the second moment, and it is not implied by anything above.

---

## 7. What the experiment did to this theory

The main experiment (2⁴ factorial, 25 frozen tasks, 1,200 rollouts) tested one quantity from §1 and, in doing so, made four of these formal objects measurable or testable for the first time. The results are in [RESULTS.md](RESULTS.md); this section records the theory's status, not the numbers.

### §1 (the set function and its Möbius transform) — `PARTIALLY MEASURED`

- `[MEASURED]` The **pooled first-order term** $ar\Delta = rac{1}{4}\sum_i m(\{i\})$ is estimated at +1.17 pp, bounded above by the pre-registered equivalence margin. This is the only part of the decomposition that was estimated with adequate precision.
- `[MEASURED]` The **higher-order structure is not resolvable at this scale**: the departure from additivity is +3.33 pp with a standard error of 2.64 pp, and by the identity in §3.3 that statistic measures three-way-and-higher terms only (all pair terms cancel out of it). So the experiment says nothing about $m(A)$ for $|A|\ge 2$; §3's submodularity question remains `UNTESTED`.
- `[PROVEN, and used]` The relation $m(A)=2^{|A|}\sum_{B\supseteq A}(-1)^{|B|-|A|}eta_B$ is what makes $ar\Delta$ computable as a weighted sum of cell means with $a_c=(k_c-2)/16$. It is verified numerically in the test suite to $10^{-8}$ at $k=3$ and $10^{-9}$ at $k=2$.
- `[PROVEN, and it mattered]` The identity that **any two-way term cancels out of the departure-from-additivity statistic** was discovered while writing the tests and is now a stated consequence in RESULTS. It is the reason the departure statistic cannot be used to test pairwise interference, and it would have been an easy and silent error to report the departure as evidence about pairs.

### §2 (the placebo decomposition) — `NOT ESTABLISHED, and the design that tried was confounded`

- `[MEASURED]` The ladder was implemented and run (300 rollouts per layer), and the **matched-control arms turned out to be confounded**: the no-document baseline differs by 5–8 pp across runs (4.0 % in the factorial run, 12.0 % and 9.3 % in the two arm runs), which is the same size as the effect under study. The raw comparison and the difference-in-differences disagree in sign.
- `[CONJECTURE, revised]` The formal lesson belongs in the theory, not in an appendix: **$\Delta_{	ext{sem}}=f(L_3)-f(L_2)$ is only identified if $L_3$ and $L_2$ are measured in the same run.** A cross-run version of this contrast confounds the treatment with the run. The correct object is a contrast inside a factorial, which is why the next experiment (§4 below) puts the placebo in the grid.

### §3 (additivity and submodularity) — `UNTESTED, and the power calculation now says why`

- The theory said submodularity in a pairwise model is equivalent to all $eta_{ij}\le 0$. `[MEASURED]` The estimates are consistent with that — five of six pairwise contrasts are negative in the averaged form — but at 25 tasks the pair-level intervals are ≈±12 pp, so the statement is untested rather than supported. The observed strong negative correlation between two documents' contrasts ($r=-0.86$) is a *task-level* phenomenon and is explicitly not a mean-level interaction.

### §4 (the load/dilution model) — `CONJECTURE, now with a specific empirical shape to fit`

- The model predicted an interior optimum in $|S|$ and that effect size would depend on total injected length. `[MEASURED]` The observed dose–response **saturates** rather than peaking: 4.0 %, 10.3 %, 12.4 %, 11.0 %, 12.0 % for $k=0\dots4$, with a concave but non-significant quadratic contrast (−1.11 pp, se 0.71, p = 0.13) and a significant all-on-versus-none difference (+8.00 pp, p = 0.03). That is closer to a **step function with the step at the first document** than to the smooth attenuation $ho(\ell)=(1+\ell/\ell_0)^{-\gamma}$ I wrote down. The model in §4 should be revised before it is used again: the data prefer a threshold-plus-plateau form, and a length-based attenuation term is not needed to describe the first four documents.
- `[OBSERVED]` A competing explanation the model did not contain: the first document may help because it changes *behaviour* (the probes show reads-before-edit rising with the documents), and later documents have nothing left to change. That is a mechanism, not a length effect, and it is testable with the same probes.

### §5 (predictability, H3) — `UNCHANGED, still requires a larger design`

Nothing here was testable at $k=4$: four documents give six pairs, which cannot support a fitted feature model.

### §6 (open questions) — one is now empirically constrained

- *"Is there a task-level covariate that explains the sign of interactions well enough to predict the optimal subset per task?"* — `[MEASURED]` The strongest observed covariate is not a task feature but **task responsiveness**: 13 of 25 tasks were solved 0/48 and contribute a contrast of exactly 0. Any predictive model of $f(S)$ must first predict *whether a task can move at all* under the instrument, and that prediction is nearly free (one arm of one run per candidate task).
- The reliability question (skills as variance reducers) is `UNTESTED` but now cheap: the same rollout logs already contain three seeds per cell.

### A methodological proposition the data supports

`[MEASURED]` For a fixed rollout budget and a design in which $J$ main effects are estimated from a full factorial, the pooled contrast has weight-sum $\sum_c a_c^2 = 1/2^k$ while $J$ single blocks against a shared control have $1.25$ and correlated contrasts (pairwise $r=0.5$ through the shared arm, a 2.5× variance penalty). At $k=4$ that is a 20× variance advantage — the difference between a ±5 pp margin being reachable at 25 tasks and not being reachable at all. **The design choice, not the sample size, decided whether this study could answer its question.**
