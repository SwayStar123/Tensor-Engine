The strongest opportunity is a **proof-producing law interpreter for the IR**, backed by the existing Tensor Programs proofs. It should certify freshness, symmetry, conditional Gaussian laws, dependence corrections and moment bounds at each primitive. A second, cheaper mechanism should replace assumptions used only for upper bounds with inequalities and explicitly withdraw maximality where necessary.

A master theorem alone will not discharge the large training-time families. It computes a limiting joint law; positivity, noncancellation, uniformity over depth or time, and applicability to the executed optimizer remain separate obligations.

I read the triage first, `CLAUDE.md`, the relevant assumption definitions and consumers, `docs/findings.md`, the related research notes, and the TP/claims/formal interfaces. No tests, Lean commands, builds or derivations were run.

**Counting and ranking**

The [triage](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/assume_ideas/triage_pr155.md>) supplies model reach, **not per-family instance counts**. Its measuring tool is absent from this checkout. Consequently, exact instance reductions cannot be recovered here.

Below, `185 / ≥185` means **185 reported models and at least 185 stated instances**. Most reach figures come from the triage’s default-scale first pass; the schedule figures use its corrected table. These are opportunity counts, not counts of certified cases.

For an honest ranking, let \(I_f\) be the unavailable instance count and \(a_f\) the fraction whose *entire obligation* a mechanism discharges:

\[
\Delta\text{mean}=\frac{\sum_f I_fa_f}{195}.
\]

The table uses a transparent planning scenario: substitute reported reach \(R_f\) for \(I_f\), assume an eligible fraction \(q\), then multiply by a subjective probability \(p\) of completing the mechanism. **These are prioritization estimates, not measured forecasts.** Eligibility excludes instances still requiring another unchecked premise.

| Rank | Mechanism | Sum of family reaches \(R\) | Assumed \(q\) | Success \(p\) | Mean drop if successful \(qR/195\) | Expected-drop proxy |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Exact conditional laws and symmetry | 308 | 75% | 95% | 1.18 | **1.13** |
| 2 | Dependence-safe upper bounds | 642 | 35% | 90% | 1.15 | **1.04** |
| 3 | Certified BP/transpose theorem | 437 | 35% | 65% | 0.78 | **0.51** |
| 4 | Uniform EMA clock bound | 115 | 80% | 95% | 0.47 | **0.45** |
| 5 | Conditional response and small-ball certificates | 411 | 30% | 65% | 0.63 | **0.41** |
| 6 | Full operator certificates for grown maps | 65 | 75% | 90% | 0.25 | **0.23** |
| 7 | Softmax participation and aggregate head bounds | 206 | 20% | 60% | 0.21 | **0.13** |
| 8 | Spectral certificates for executed matrix transforms | 126 | 20% | 80% | 0.13 | **0.10** |
| 9 | Moving-parameter optimizer limit | 579 | 20% | 15% | 0.59 | **0.09** |
| 10 | Adaptive depth martingale theorem | 55 | 25% | 20% | 0.07 | **0.014** |

The proposals target **24 distinct families: 8.7% of the 277-family vocabulary**. Removing overlaps, their reported reaches account for at least **2,842 candidate family/model incidences**, equivalent to 39.0% of the 7,296-instance baseline. That is candidate coverage, not a promised discharge fraction. The expected-drop proxies must not be summed because several mechanisms target the same instances.

**The common implementation obligation**

Reuse the certificate structure documented in [claims/obligations.py](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/tensor_engine/claims/obligations.py:22>), including `Node.discharged`, rather than introducing an unrelated mathematical model.

Extend certificates with:

- the exact primitive use, quantity, time regime and scaling-ray domain;
- source/dependence information for changes and optimizer state;
- conditional laws, moment bounds and any exceptional event;
- whether the conclusion is an upper bound, an expectation sandwich, or a realized probabilistic statement.

Primitive knowledge belongs beside the primitive’s rules; optimizer knowledge belongs in transform rules. The graph pass only composes certificates.

This matters because the present interface explicitly says that change certificates carry neither laws nor dependencies. Also, [tp/claim_bridge.py](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/tensor_engine/tp/claim_bridge.py:43>) lists central conditioning, Z-dot and fluctuation computations as unbridged. Its particle regressions and numerical symmetry probes cannot serve as proofs.

An assumption earns discharge only when the shipped rule’s actual premises are established. `consequence`, a narrower `special_cases` theorem, or an unproved external argument earns no such credit.

**1. Exact conditional-law and symmetry propagation — Derived/Proved; medium engine work, modest Lean work**

Families: `vanishing Z-dot` **185 / ≥185**; `symmetric activation input` **123 / ≥123**. Two families, **0.7%** of the vocabulary.

The foundational theorem can be finite-dimensional:

> Let \(\mathcal F\) contain the input matrix \(X\), and let \(W\), independent of \(\mathcal F\), have iid \(N(0,s^2)\) entries. Conditional on \(\mathcal F\), the rows of \(WX\) are independent centered Gaussians with covariance \(s^2X^\top X\).

Consequences include exact conditional sign symmetry and zero dependence on an unused opposite-orientation Gaussian source. Prove the activation-specific pairing inequalities under the weakest sufficient symmetric law; do not continue requiring a single Gaussian distribution where a Gaussian scale mixture suffices.

Compute certificates from `Graph` parameter identity, primitive source sets, index maps and `provenance.InitProvenance`/`Parity`. Add claim-backed transfers beside `Linear`, activation primitives and fixed coordinate maps. Connect the resulting facts to the corresponding `Stated` reads.

This is general because freshness concerns random sources and aliases, not layer names. It can accommodate arbitrary conditioned data.

It fails for upstream reuse of the same parameter, a nonzero shift that destroys symmetry, pretrained weights, or conditioning on information that reveals the supposedly fresh matrix. It applies at initialization; forward freshness does not survive training merely because the forward graph is acyclic.

**Expected mean drop:** the ranking scenario gives **1.18** if successful, **1.13** after success probability.

**2. Replace dependence assumptions with sound envelopes — Unneeded; medium/large engine work, largely elementary proofs**

Families: `backward alignment` **160 / ≥160**; `readout coherence, generic constants` **141 / ≥141**; `product change moments` **139 / ≥139**; `coefficient-gradient independence` **52 / ≥52**; `gradient independence` **25 / ≥25**; `values-gradient independence` **25 / ≥25**. Six families, **2.2%**.

Use deterministic operator bounds and joint-space Hölder inequalities. For example, with \(q_A=\mathbb E\,\mathrm{ms}(A)\),

\[
\mathbb E\,\mathrm{ms}(A\odot B)
\le
\sqrt{\mathbb E\,\mathrm{dmom}_4(A)\;
      \mathbb E\,\mathrm{dmom}_4(B)}.
\]

Thus certified fourth-moment bounds

\[
\mathbb E\,\mathrm{dmom}_4(A)\le K_Aq_A^2,\qquad
\mathbb E\,\mathrm{dmom}_4(B)\le K_Bq_B^2
\]

give the needed upper exponent without independence. Similarly,

\[
\|M^\top g\|\le\|M\|_{\mathrm{op}}\|g\|
\]

holds under every dependence between \(M\) and \(g\).

Existing anchors are `claims.update_actions`, `claims.trained_rules.PROPAGATION_SPLIT`, `lipschitz.py`, and the product-change consumers in `mul`, `gain`, `contract`, `attend`, `mix` and related primitives.

The essential engine change is to propagate **upper-only** results through attainment and solver desiderata. It must actually withdraw unsupported lower/maximality conclusions, potentially returning `NotMaximal` or `NotDerived`.

Hölder does not establish attainment. Products can vanish on complementary supports; summed terms can cancel. Nor may an upper bound substitute for an attained divisor. Fourth-moment bounds must themselves follow from primitives and executed transforms—not become a replacement unchecked assumption.

This mechanism changes the guarantee, rather than concealing its premise.

**Expected mean drop:** **1.15** conditionally; **1.04** weighted.

**3. A graph-certified BP theorem and finite-width transpose sandwich — Proved; large/research**

Families: `random backward independence` **185 / ≥185**; `bounded radial share` **150 / ≥150**; `coefficient-gradient independence` **52 / ≥52**; `gradient independence` **25 / ≥25**; `values-gradient independence` **25 / ≥25**. Five families, **1.8%**.

The relevant published starting point is the BP-like/Simple GIA condition, not unrestricted independence. TP II explicitly provides cases where using GIA gives the wrong answer. [Tensor Programs II](https://arxiv.org/abs/2006.14548)

There are two useful proof targets.

First, an exact conditioning theorem:

> Let \(W\in\mathbb R^{m\times n}\) have iid \(N(0,\tau^2)\) entries. Let \(X\), independent of \(W\), have rank \(r\), and reveal \(Y=WX\). If \(g\) is measurable with respect to this transcript and independent auxiliary randomness, then, conditionally,
> \[
> W^\top g=a+(I-P_X)\xi,\qquad
> a=X^{+\top}Y^\top g,\quad
> \xi\sim N(0,\tau^2\|g\|^2I_n).
> \]
> Consequently,
> \[
> \|W^\top g\|^2
> \overset d=
> \|a\|^2+\tau^2\|g\|^2\chi^2_{n-r}.
> \]

This proves a noncancelling lower contribution. A matching upper bound follows when the graph certificate establishes
\(\|a\|^2\le Cn\tau^2\|g\|^2\). Where the norm’s radial direction belongs to the queried span, the same decomposition bounds its radial share away from one.

Second:

> For every accepted initialization reverse program, prove from primitive dependency/symmetry certificates that its relevant Z-dot integrals vanish—or satisfy explicit bounds—and that its joint forward/backward empirical moments converge to the certified BP recursion.

Use `Programs.GenX`, `netsor_general_resample_law`, `netsor_moment_zdot_stein`, `netsor_yang_zdot` and the nonsmooth master theorem. The [existing general claim](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/tensor_engine/claims/programs.py:363>) already retains the correction terms. TP III supplies the broader master-theorem framework. [Tensor Programs III](https://arxiv.org/abs/2009.10685)

The hard gpt-6-pro task is proving that a **syntactically checkable reverse-program certificate** entails the sandwich/BP conditions for arbitrary reuse permitted by that certificate. Assuming the desired Z-dot bounds would merely rename the obligation.

Failure cases include tied readers, non-BP transpose reuse, direct radial losses and training histories. The documented \(T_{\mathrm{eff}}/D\) attention correction also prevents extending a fixed-position initialization theorem to arbitrary growing-position rays.

**Expected mean drop:** **0.78** conditionally; **0.51** weighted.

**4. Uniform EMA bounds from descriptor clocks — Proved/Derived; medium work, high confidence**

Family: `moving-beta step bound` **115 / ≥115**. One family, **0.4%**.

For bias-corrected EMA weights \(a_{t,k}\), \(c_{t,k}\), prove the sharp distribution-free inequality

\[
\left|\frac{\sum_k a_{t,k}g_k}
{\sqrt{\sum_k c_{t,k}g_k^2}+\epsilon}\right|^2
\le S_t^2:=\sum_k\frac{a_{t,k}^2}{c_{t,k}}.
\]

For constant betas, writing \(r=\beta_1^2/\beta_2<1\),

\[
S_t^2=
\frac{(1-\beta_1)^2}{1-\beta_2}
\frac{1-\beta_2^t}{(1-\beta_1^t)^2}
\frac{1-r^t}{1-r}.
\]

A useful general clock theorem is:

> If both \(1-\beta_2\) and \(1-r\) lie between fixed positive multiples of \(1-\beta_1\), then \(\sup_{t\ge1}S_t<\infty\), uniformly over the clock.

This follows by bounding ratios of geometric partial sums. It needs no stochastic assumptions.

Extend `claims.update_actions.ADAM_DIRECTION_BOUND`; have `symbolic_betas` and transform rules prove the gap comparisons over the declared domain. Composite numerators can compose their component bounds.

It fails when the descriptor lacks the gap relation. In particular, a fixed fast numerator against an increasingly slow denominator can amplify spikes; \(\beta_1^2>\beta_2\) permits amplification after a spike. Those cases require different bounds or refusal.

**Expected mean drop:** **0.47** conditionally; **0.45** weighted.

**5. Conditional optimizer-response and energy-weighted small-ball theorems — Proved; large**

Families: `conditionally Gaussian update coherence` **146 / ≥146**; `tested-use noncancellation` **119 / ≥119**; `attained step magnitude` **146 / ≥146**. Three families, **1.1%**.

Widen `claims.updates.SIGN_UPDATE_COHERENCE` and `claims.adam_positions` to condition on shared globals.

> Given \(\mathcal F\), let \((X_j,G_j)\) be iid centered Gaussian pairs with conditional variances \(a,w>0\) and covariance \(\gamma\). Then
> \[
> \mathbb E\!\left[\left(\sum_jX_j\operatorname{sign}G_j\right)^2\middle|\mathcal F\right]
> =na+n(n-1)\frac{2\gamma^2}{\pi w}.
> \]

For an absolutely continuous scalar response \(T\),

\[
\mathbb E[X\,T(G)\mid\mathcal F]
=\gamma\,\mathbb E[T'(G)\mid\mathcal F],
\]

with a distributional version for sign. This gives a transform-owned response rule, including positive damping.

The conditional placement matters: the coherent term involves
\(\mathbb E[\gamma^2/w]\), not an unconditional covariance ratio.

For attained magnitude, prove:

> Let energy weights \(w_j\) be measurable before independent Gaussian innovations are revealed, with \(\sum w_j=1\) and \(\sum w_j^2\le M/n\). Suppose a subset carrying energy at least \(\rho>0\) has gradient standard deviation at least \(as\), and \(\epsilon\le Cs\). Then the first-step normalized update satisfies
> \[
> \sum_jw_j u_j^2\ge c(a,C,\rho)>0
> \]
> with failure probability \(O(M/n)\).

The required data already appear in the gain-cotangent note: normalization-basis energy, conditional variances, damping and leverage/spread information.

The major work is obtaining the conditional-law certificate from the IR. Fresh Gaussian mixing can provide it; arbitrary nonlinear features cannot. Later momentum steps need an additional numerator argument.

Also, the current `adam_positions` claim explicitly allows \(P_{\mathrm{eff}}\) to exceed the use count arbitrarily. Cardinality alone cannot certify it, and covariance alone cannot certify non-Gaussian sign action.

**Expected mean drop:** **0.63** conditionally; **0.41** weighted.

**6. Certify grown maps in the full operator norm — Derived/Proved; medium/large**

Family: `grown-map near identity` **65 / ≥65**. One family, **0.4%**.

The downstream theorem already exists: `FORCED_RESPONSE_NEAR_IDENTITY`. The missing obligation is establishing its operator premise.

Compute an operator bound for the exact grown-channel map from:

- transform-proved update bounds;
- primitive Lipschitz/Jacobian bounds;
- fixed coordinate maps;
- normalization floors;
- composition and sum bounds.

Then prove:

> If the resulting certificate gives
> \[
> \|A_\ell^{(L)}-I\|_{\mathrm{op}}\le K/L
> \]
> uniformly in \(\ell\), every prefix product is bounded by \(e^K\), and the existing forced-response bound applies.

Implement this through `lipschitz.OpBound`, transform certificates and the residual/hyper-residual/depth-push primitive rules. The \(L^{-1}\) comparison must be made on the full admitted ray domain.

A bound on one propagated vector, low rank, or bounded entries does not establish this premise. If the computed operator scale exceeds \(L^{-1}\), retain the obligation or return an insufficient certificate. This directly addresses the triage’s missing-check finding.

**Expected mean drop:** **0.25** conditionally; **0.23** weighted.

**7. Prove softmax participation and replace unnecessary head maxima — Proved/Unneeded; research**

Families: `spread attention` **119 / ≥119**; `uniform head scores` **87 / ≥87**. Two families, **0.7%**.

Separate three facts currently bundled together: participation, individual weights, and nonconstant derivative directions.

A precise participation theorem is:

> Conditional on \(\mathcal F\), let scores \(S_k\) be iid, with finite \(\mathbb E[e^{4S_k}\mid\mathcal F]\). Then
> \[
> \frac{K_{\mathrm{eff}}}{K}
> =\frac{(K^{-1}\sum e^{S_k})^2}
> {K^{-1}\sum e^{2S_k}}
> \longrightarrow
> \frac{(\mathbb E[e^S\mid\mathcal F])^2}
> {\mathbb E[e^{2S}\mid\mathcal F]}.
> \]
> Uniform positive/finite bounds on these conditional moments give participation proportional to \(K\).

A separate deterministic theorem handles graph-bounded score ranges. For \(|S_k|\le M\), every probability lies between \(e^{-2M}/K\) and \(e^{2M}/K\); the softmax Jacobian is comparable to \(K^{-1}\) on the complement of its constant-vector kernel.

Implement conditional score-law transfers in `contract`, `softmax`, `sink_softmax` and `attend`, respecting visible-key masks. For heads, attempt aggregate moment bounds sufficient for the actual contraction, avoiding a maximum over heads where consumers do not need one.

Two serious limitations:

- Participation does not prove that a cotangent avoids the Jacobian’s constant-vector kernel.
- The current uniform-head condition is false for Gaussian growing-head models with fixed constants; the shipped trained-attention claim says so.

Moreover, a logarithmic score bound cannot casually replace a constant bound: exponentiating scores can turn it into polynomial sharpness. Credit only a proved replacement of the consumer’s bound, with all slowly varying factors handled explicitly.

**Expected mean drop:** **0.21** conditionally; **0.13** weighted.

**8. Spectral certificates for the executed orthogonalizer — Proved/Derived; large/research**

Families: `orthogonal saturated Newton-Schulz branch` **63 / ≥63**; `orthogonal_flat_spectrum` **63 / ≥63**. Two families, **0.7%**.

Use the finite-rank gradient representation already present in `tp.updates`:

\[
G=DCX^\top.
\]

A deterministic theorem should state:

> If the nonzero spectra of \(D^\top D/m\) and \(X^\top X/n\) lie in certified positive intervals, and the singular values of \(C\) do likewise, then the nonzero singular values of \(G\), its Frobenius normalization, and every executed Newton–Schulz iterate lie in explicitly computable intervals.

Then apply conditional Gram concentration where primitive source laws justify it. Dependence between \(D\) and \(X\) is compatible with the deterministic theorem; it must be handled honestly when establishing their Gram bounds.

Connect this to `claims.update_actions`, `newton_schulz`, `tp.updates` and `calculus.Orthogonal`.

The key obstruction is substantive: normalized singular values can be \(O(r^{-1/2})\). At fixed iteration count, the polynomial is linear near zero. Thus saturation cannot persist over unbounded rank—the triage’s crossover near \(2.5\times10^5\) is consistent with this obstruction.

A certificate must either establish saturation on its domain or derive the linear branch. Merely deleting `orthogonal_flat_spectrum` because another unchecked assumption entails it earns no theorem-level credit.

**Expected mean drop:** **0.13** conditionally; **0.10** weighted.

**9. A moving-parameter optimizer limit — Proved; very hard research**

Families: `linear step-diffusion response` **185 / ≥185**; `filtered step RMS` **179 / ≥179**; `slow-memory OU limit` **152 / ≥152**; `post-filter normalisation memory class` **63 / ≥63**. Four families, **1.4%**.

This is the largest credible long-term target. The existing frozen-parameter Gaussian results do not establish it.

Formulate a theorem for the **executed transform state machine**, with Markov state \(S\), parameter \(\theta\), transition kernel \(P_{\theta,h}\), and response \(U_h\).

For a fast filter:

> Under a declared innovation law, prove transform-specific ergodicity, moment and Poisson-equation estimates. Derive the weak-force averaged response and integrated covariance, and prove joint convergence of the moving parameter to the resulting diffusion, retaining the correction drift caused by parameter dependence.

For horizon-scale memory:

> Prove convergence of the augmented parameter/filter state to its coupled stochastic limit; do not average the filter away.

A useful concrete post-filter target, for gap \(h^\kappa\), \(0\le\kappa<1\), is to derive response scale \(h^{(1-\kappa)/2}\) and integrated-covariance scale \(h^{-\kappa}\) for the admitted transform law. Their matching gives lr \(h^{(1+\kappa)/2}\). At \(\kappa=1\), a different, augmented-state limit is required.

The language must represent adaptive coordinate updates and histories; TP IVb’s expanded program language is relevant infrastructure, rather than a proof of this horizon limit. [Tensor Programs IVb](https://arxiv.org/abs/2308.01814)

Work belongs in transform rules, `sde`, and claim areas extending `AdamSde*`/`PostFilter`.

Crucially, ergodicity and response hypotheses must be proved from the executed transform and an already explicit innovation premise. Introducing unchecked “Poisson regularity” or “averaged response” merely moves the problem.

This does **not** discharge `iid Gaussian innovations, frozen parameter` **146 models**, the memory-class declaration, or iso-horizon data dynamics.

**Expected mean drop:** **0.59** conditionally; only **0.09** weighted.

**10. An adaptive depth martingale theorem — Proved; very hard research**

Family: `depth coherence policy` **55 / ≥55**. One family, **0.4%**.

The useful target is the engine’s actual prefix bound, not pairwise independence across blocks.

A precise composition lemma is:

> Write each executed propagated contribution as \(Q_\ell=\xi_\ell+\rho_\ell\), where \(\xi_\ell\) are martingale differences and
> \[
> \mathbb E\|\xi_\ell\|^2\le\frac aL\mathbb E D_\ell^2,\qquad
> \|\rho_\ell\|_{L^2}\le\frac bL\|D_\ell\|_{L^2}.
> \]
> Then
> \[
> \mathbb E\left\|\sum_{\ell<m}Q_\ell\right\|^2
> \le\frac{(\sqrt a+b)^2}{L}\sum_{\ell<m}\mathbb E D_\ell^2.
> \]

The composition is elementary. The hard theorem is constructing this decomposition for adaptive backpropagation histories.

Add per-primitive influence certificates for removing a block’s unrevealed Gaussian source, propagate them through reverse/update programs, and prove the causal-proxy error supplies the \(b/L\) term. Tie the exact resulting channel to the `HDepth` consumer.

The research notes already give reasons for skepticism: trained gains can produce \(\Theta(L)\) coherence, and backpropagation breaks simple block freshness. Consequently, neither independent initialization nor bounded histories suffices. Every positive result needs explicit admissibility conditions derived from the primitive/update certificates.

A theorem conditional on the displayed decomposition alone removes **zero** instances. The estimated gain assumes the missing construction is proved for a nontrivial accepted class.

**Expected mean drop:** **0.071** conditionally; **0.014** weighted.

**A further theorem worth pursuing: trained-reader fluctuations, with zero direct credit initially**

The explicit gap in `tp/claim_bridge.py` merits a general CLT, but it should not be sold as a proof of positive coherent action.

For a fixed admissible program, seek an asymptotic linear representation of its empirical conditioning parameters:

\[
\sqrt n(\widehat\theta_n-\theta_*)
=\frac1{\sqrt n}\sum_i h(\xi_i)+o_P(1).
\]

Then prove, for a readout statistic \(A_n=n^{-1}\sum_i\psi(\xi_i;\widehat\theta_n)\),

\[
\sqrt n(A_n-a_*)
=
\frac1{\sqrt n}\sum_i
\left[\psi(\xi_i;\theta_*)-a_*+Jh(\xi_i)\right]+o_P(1),
\quad
J=D_\theta\mathbb E\psi(\xi;\theta_*).
\]

The covariance must include empirical-global and transpose-conditioning corrections. Fixed bottlenecks can require a conditional mixed-normal conclusion.

Extend `Programs.GenX`, the rate machinery and the trained-reader claims, then bridge `series.bilinear`, `Tape._summed` and the conditioning implementation. Start with smooth fixed-horizon programs and certified pivot gaps; nonsmooth programs require quantitative margin estimates. A no-atom condition alone does not supply an \(n^{-1/2}\) rate.

Direct triage credit starts at **zero**: `independent summed coordinates` has reported reach zero, and a CLT does not prove `readout coherence`’s nonzero leading coefficient. It becomes valuable when it certifies an actual zero-mean branch with positive fluctuation variance.

**High-reach claims I would not promise to eliminate**

- **`decay equilibrium`: 181 models.** Exact scale invariance gives \(W\cdot\nabla L(W)=0\), supporting a general memoryless scalar-gradient subcase. Coordinatewise preconditioning and momentum histories do not preserve that identity. Arbitrary losses can have leading radial drift. A universal equilibrium theorem from graph structure is false.
- **`uniform ids`: 178 models.** This is a data-law premise. A theorem conditional on uniform ids does not discharge it.
- **`unit crossover constant`: 165 models; `canonical built part`: 160 models.** Proved inequalities can yield crossover intervals. They do not justify retaining an exact unit constant while removing its assumption.
- **Generic trained noncancellation.** LLN convergence identifies a mean; it does not prove that mean positive. Analyticity gives, at best, exclusions of exceptional constants unless those exceptions are explicitly certified away.
- **Usable widths from a rate exponent.** `claims/rates_general.py` already documents astronomical constants and uncomputed pivot conditions. Another \(n^{-1/2}\) theorem alone provides little additional discharge.

The first six mechanisms offer the strongest combination of reach and defensibility. The hard research should concentrate on **conditional transpose sandwiches, executed-transform response, and adaptive influence bounds**—each stated directly about the IR and its shipped rules, with positivity and scope obligations exposed.