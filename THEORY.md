# Theory

A formal object, a decomposition, and what the decomposition would mean. Every claim here is marked: `PROVEN` (short proof given), `DEFINITION`, or `CONJECTURE` (stated to be tested). Nothing in this file is a result about skills yet — there is no data yet.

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
