The strongest approach is a **sound upper-bound derivation mode**, with calibrated checks used to recover specific attainment guarantees at init. Removing an assumption must change what the rule guarantees: a smaller safe step, an unattained bound reported as `NotMaximal`, or an explicitly scoped checked result.

Two accounting limits matter:

- The triage supplies **7,296 total instances**, but its per-family reach comes from the earlier **185-model pass**. It does not provide the per-family instance counts for the final 195 models.
- The reach tool, inspected through the existing Git branch, deduplicates by assumption name within each model. For the fixed-name families below, first-pass instances therefore equal first-pass model reach. I use those counts as planning proxies and divide by **195**. These are estimates, not a newly measured before/after.

The checkout predates the task-110 evidence fields and measuring tool. I used code, documentation and Git reads only; no tests, Lean commands, builds or derivations were run.

**Ranking**

Here, \(c\) estimates the fraction of candidate instances removable without introducing replacement unchecked premises; \(p\) estimates implementation/proof success. Both are judgment calls. “Expected drop” is \(Ic p/195\), in unchecked assumptions per model.

| Rank | Mechanism | Candidate first-pass instances | \(c\) | \(p\) | Drop if successful | Expected drop |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Compile attainment assumptions into sound upper bounds | 1,029 | 50% | 85% | 2.64 | **2.24** |
| 2 | Certify feasible envelopes; relinquish unproved maximality/onset | 422 | 80% | 90% | 1.73 | **1.56** |
| 3 | Norm rules covering epsilon and radial branches | 300 | 70% | 85% | 1.08 | **0.92** |
| 4 | Operator and moment bounds replacing independence readings | 426 | 50% | 70% | 1.09 | **0.76** |
| 5 | Simplex bounds covering arbitrary attention concentration | 206 | 70% | 75% | 0.74 | **0.55** |
| 6 | All-spectrum bounds for executed spectral transforms | 126 | 90% | 90% | 0.58 | **0.52** |
| 7 | Exact history envelope for normalized moment updates | 115 | 80% | 90% | 0.47 | **0.42** |
| 8 | Robust radius upper bound replacing decay equilibrium | 181 | 50% | 60% | 0.46 | **0.28** |
| 9 | Certified depth transport envelopes | 135 | 50% | 35% | 0.35 | **0.12** |

Do not add these forecasts into a headline reduction yet. A conservative replacement can expose another missing lower bound or make a desideratum unattainable. That must be included in the eventual count.

**1. Compile attainment assumptions into upper bounds**

Families, each shown as **first-pass instances / models**:

| Family | Reach |
|---|---:|
| backward alignment | 160 / 160 |
| readout coherence, generic constants | 141 / 141 |
| readout coherence | 25 / 25 |
| activation alignment | 75 / 75 |
| grown-map attainment | 65 / 65 |
| attained step magnitude | 146 / 146 |
| tested-use noncancellation | 119 / 119 |
| update-input alignment | 33 / 33 |
| conditionally Gaussian update coherence | 146 / 146 |
| declared P_eff | 119 / 119 |

The infrastructure already exists in pieces: `Claim.unattained`, `claims/attainment.py`, `Derivation.attained_delta`, `bounds.py`, `nondegeneracy.row_status`, and the divisor audit in `solve._unattained_divisors`. The missing mechanism is a consistent distinction between **upper**, **lower**, and **two-sided** information throughout solving and coefficient rendering.

Concretely:

1. Give each primitive/transform reading an upper-bound alternative and its required norm or moment certificate.
2. Propagate bound direction through rule expressions.
3. Use upper bounds for stability constraints.
4. Require lower information for division, inverse-gradient responses and attainment constraints.
5. Remove the corresponding `Stated` only when **every use of it** has been replaced.
6. Report affected update/read maximality as `NotMaximal`; report unmet hard desiderata explicitly.

For example, a sign-like transform with a derived entry bound \(|U_{ij}|\le S\) satisfies, for every tested input,
\[
\operatorname{rms}(Ux)\le nS\,\operatorname{rms}(x).
\]
This needs neither Gaussian coordinates nor a declared \(P_{\mathrm{eff}}\). Replacing the current diluted gain
\[
\sqrt{n+n^2/P_{\mathrm{eff}}}
\]
with \(n\) costs a learning-rate factor of order
\[
\min(n,P_{\mathrm{eff}})^{-1/2}.
\]
When \(P_{\mathrm{eff}}\) is fixed, that loses no width exponent. When it grows, the loss is real and should be displayed.

Similarly, coherent readout propagation can retain the upper side of `PROPAGATION_SPLIT` without claiming a nonzero coherence coefficient. The existing readout-coherence statements explicitly connect that coefficient to **attainment and maximal init**, which makes this a strong candidate.

**Where it can fail:** an RMS bound on update entries alone does not justify factorizing its product with a dependent input. Use a pointwise entry bound, an operator bound, or the moment machinery in proposal 4. Also, removing a lower bound becomes unsafe when another rule divides by that quantity. The current `_state_one_sided_gradients` already identifies coefficients requiring this audit.

**Difficulty:** substantial engine work and Lean composition lemmas; mostly existing mathematics. The important proof is that the emitted coefficients satisfy all original stability inequalities under the weaker, directional certificates. Merely changing `assumes` or opening validation tolerances would not qualify.

**2. Certify feasible envelopes without claiming maximality or an alignment time**

| Family | Reach |
|---|---:|
| attainment step undetermined | 125 / 125 |
| previous-solve fixed point | 113 / 113 |
| inits held on joint rays | 115 / 115 |
| sgd sized by its largest gradient | 33 / 33 |
| gradient-linear lr at the training gradient | 20 / 20 |
| crossed-fan inits held | 16 / 16 |

For held or previous-solve values, add a final certificate pass in `solve.py`: substitute the returned candidate into the **unfrozen original constraints**, including saturation divisors and trained-scale reads. Verify feasibility over the represented scaling cone using the existing exact LP and regional-atlas machinery. Feasibility discharges the model premise; unproved global optimality becomes `NotMaximal`.

A two-start solve is useful debugging evidence, but **agreement from two starts is not a maximality theorem**.

For onset, replace an asserted transition to the training-coherent branch with a conservative branch envelope. `onset.orders` should distinguish:

- exact structural zeros;
- an upper envelope valid before or after alignment;
- a proved or checked attainment time, when available.

For a gradient-linear transform whose response grows with gradient magnitude, sizing against a certified larger gradient is safe and potentially lazy. For transforms with negative gradient degree, the argument must instead use the damping floor.

**Maximality cost:** the displayed gap between the conservative gradient/gain envelope and the attained branch. The onset may remain unknown; the rule must stop saying its bound is attained at the recurrence’s fixed point.

**Where it can fail:** the current onset docstring says its transient upper reading is *not derived as one*. Taking the maximum of two familiar branches is insufficient if intermediate correlations can exceed both. Such cases need the universal bound from proposals 1 or 4.

**Difficulty:** medium to large engine work, plus a soundness proof connecting certificate checks to the original constraints. Full-cone verification matters: `docs/research/pl_scales_parametric_lp.md` gives explicit examples where sampled rays miss a narrow region.

**3. Cover epsilon and radial norm branches directly**

| Family | Reach |
|---|---:|
| norm eps dominance | 150 / 150 |
| bounded radial share | 150 / 150 |

The shipped norm claim already contains the useful exact identity. For RMS normalization, let
\[
q=\operatorname{ms}(x),\qquad r=q/(q+\epsilon),
\]
and let \(u\) include the gain applied to the incoming cotangent. Then
\[
\operatorname{ms}(dx)
=\frac{\operatorname{ms}(u)}{q+\epsilon}
\left[1-\cos^2(u,x)\,r(2-r)\right].
\]

A rule covering every branch can use:

- output attenuation \(q/(q+\epsilon)\), bounded monotonically from a certified interval for \(q\);
- backward upper bound \(\operatorname{ms}(u)/(q+\epsilon)\);
- where no positive lower bound on \(q\) exists, the universal floor \(q+\epsilon\ge\epsilon>0\);
- no lower gradient claim unless the bracket is certified positive at the required scale.

Implement these alternatives in `primitives/norm.py` and its claims, using `Reduction`, the recorded epsilon/clamp semantics, and existing forward-attainment information. LayerNorm must first project out the mean. L2 and clamped normalization need their own executed formulas.

**Cost:** losing the \(1/\sqrt q\) improvement wherever only the epsilon floor is justified; losing backward attainment on nearly radial cotangents. Some default regimes lose no exponent, only maximality.

**Where it can fail:** using an upper estimate of \(q\) as a lower estimate of the divisor; treating a nonuniform gain’s RMS as its maximum; or applying an RMSNorm identity to clamped L2 normalization. The current norm code and claims expose these distinctions.

**Difficulty:** medium engine work and modest additional Lean work. This is a better general repair than assuming epsilon stays negligible.

An init check can recover the tighter branch locally; its design appears below.

**4. Replace independence with operator bounds and demand-driven moments**

| Family | Reach |
|---|---:|
| random backward independence | 185 / 185 |
| product change moments | 139 / 139 |
| coefficient-gradient independence | 52 / 52 |
| gradient independence | 25 / 25 |
| values-gradient independence | 25 / 25 |

There are two complementary mechanisms.

For a random initial matrix \(W_0\in\mathbb R^{m\times n}\),
\[
\operatorname{rms}(W_0^\top g)
\le \|W_0\|_{\mathrm{op}}\sqrt{m/n}\operatorname{rms}(g)
\]
holds even when \(g\) depends on \(W_0\). A Gaussian operator bound gives gain of order
\[
\sigma\left(\sqrt m+m/\sqrt n\right).
\]
For \(m\le n\), this has the current CLT exponent. For \(m>n\), the worst-case cost is \(\sqrt{m/n}\). Encode that aspect-ratio envelope in the primitive’s random-backward rule, using the initializer law and fan geometry, without needing a backward-independence premise.

For products, use
\[
\|ab\|_{L^2}\le\|a\|_{L^4}\|b\|_{L^4}.
\]
Consequently, certified bounded kurtoses remove the upper half of “product change moments” without independence. If kurtosis grows, propagate its exponent rather than silently calling it constant. Bounded factors admit stronger pointwise bounds.

Extend `Primitive.entry_tail` with demand-driven moment bounds, and connect them to `claims/elementwise.py::MUL_DELTA`. Per-primitive contractions and weighted sums should use Cauchy–Schwarz/triangle bounds in the training branch.

**Cost:** none in exponent when the needed moment ratios are proved \(O(1)\); otherwise the additional moment or aspect-ratio exponent. Lower product attainment remains unsupported unless separately proved or checked.

**Where it can fail:** fourth moments do not close under arbitrary compositions. A product can request eighth moments, then sixteenth moments; exponential maps can require moment-generating bounds that do not exist. `docs/research/moment_calculus.md` explicitly rules out a universal fixed finite-moment closure. Gaussian init also does not imply independent backward signals.

High-probability operator certificates must retain that probability scope. They cannot silently replace unconditional expectation claims without tail/integrability control.

**Difficulty:** large engine work. Hölder is easy; a compositional moment-certificate compiler and its refusal cases are the hard part. Replacing independence by an unproved “bounded kurtosis” statement earns **no net discharge**.

**5. Use simplex envelopes for arbitrary attention concentration**

| Family | Reach |
|---|---:|
| spread attention | 119 / 119 |
| uniform head scores | 87 / 87 |

For any softmax row,
\[
p_i\ge0,\quad \sum_i p_i=1,\quad
J=\operatorname{diag}(p)-pp^\top,\quad
\|J\|_{\mathrm{op}}\le\tfrac12.
\]
These facts survive concentration, sinks and arbitrary score/value dependence.

Add per-primitive alternatives in `softmax.py`, `attend.py`, and `sink_softmax.py`:

- use the simplex constraint and the dimension-free Jacobian bound;
- bound weighted values by an appropriate maximum or certified norm conversion;
- aggregate heads using norm inequalities instead of uniform head shares;
- retain exact mask/visibility information.

The softmax claim already discusses the \(1/2\) bound. It must become an executable alternative used by the solver.

**Cost:** replacing a \(1/K\) derivative reading by a constant can lose a factor \(K\) in a direct gain constraint. Losing averaging can add further norm-conversion factors. The solver must recompute the resulting coefficients; it cannot keep the spread-based coefficients automatically.

**Where it can fail:** \(K_{\mathrm{eff}}=\Theta(K)\) alone does not certify every clause of the current assumption, which also requires a nondegenerate centered cotangent. Arbitrary value dependence also defeats an independence-based averaging argument.

**Difficulty:** medium to large engine work and Lean links for the composed bounds. This could discharge the families broadly, but may produce markedly conservative sequence-transfer rules.

**6. Use the executed spectral transform’s upper bound, independently of saturation**

| Family | Reach |
|---|---:|
| orthogonal saturated Newton-Schulz branch | 63 / 63 |
| orthogonal_flat_spectrum | 63 / 63 |

This is unusually concrete. `claims/update_actions.py::MUON_OPERATOR_NORM` already states
\[
\|O(G)\|_{\mathrm{op}}\le121/100
\]
for the executed quintic, without a flat-spectrum or saturation hypothesis.

Compute action directly:
\[
\operatorname{rms}(O(G)x)
\le(121/100)\sqrt{n/m}\operatorname{rms}(x).
\]
Avoid deriving an attained entry RMS from counted rank and then canceling rank in the action formula. Store an upper entry/Frobenius bound separately where needed.

Put the choice in the spectral transform’s descriptor and rule, through `newton_schulz.py`, `calculus.Orthogonal`, and `rules.update_gains`. The dispatch is by the transform’s proved operator property.

**Cost:** often no learning-rate exponent change for stability; loss of attained step/action and maximality on unsaturated or uncaptured directions. Other coefficients that consume an attained Frobenius norm need separate treatment.

**Where it can fail:** this does **not** prove input capture. An operator upper bound permits zero action on the tested input. It also does not cover nonfinite executed states or the zero-matrix/zero-epsilon NaN discrepancy.

**Difficulty:** medium engine work; much of the central proof exists. The fixed-\(K\) saturation premise is explicitly finite-range in `newton_schulz.py`, making an all-spectrum bound preferable to extending that premise.

**7. Replace the moving-beta step premise with its exact worst-case history gain**

Family: **moving-beta step bound — 115 / 115**.

Write a normalized moment update as
\[
u_t=\frac{\sum_k a_{tk}g_k}
{\sqrt{\sum_k b_{tk}g_k^2}+\epsilon},
\qquad b_{tk}>0.
\]
Weighted Cauchy–Schwarz gives the sharp envelope
\[
|u_t|\le S_t,\qquad
S_t^2=\sum_k a_{tk}^2/b_{tk}.
\]

Compute \(a,b\) from the actual filter and bias-correction descriptors. For constant betas this is a geometric sum; moving clocks require classifying its asymptotics on the declared horizon and scaling rays. `ADAM_DIRECTION_BOUND` already contains the fixed-time form.

Feed the derived \(S_t\) into the transform’s upper action rule and then the schedule compiler. A growing \(S_t\) shrinks the safe learning rate accordingly.

**Cost:** potentially a batch/duration exponent. If the worst-case gain is superpolynomial, the power-law engine should return `NotDerived`. That outcome is sound but should not be counted as a successfully discharged usable rule.

**Where it can fail:** a historical numerator can survive where its second-moment weight is zero, making the undamped supremum infinite. A fixed-time bound also does not establish a duration-uniform constant.

**Difficulty:** medium engine work and Lean asymptotics for geometric sums. No new probability theorem is needed. This establishes a step bound; it does not establish diffusion matching or terminal-risk transfer.

**8. Replace equilibrium equality with a robust radius upper bound**

Family: **decay equilibrium — 181 / 181**.

For a descriptor whose executed recurrence separates as
\[
W_{t+1}=(1-d_t)W_t-\eta_tU_t,\qquad
0\le d_t\le1,\quad\|U_t\|\le S_t,
\]
the ball \(\|W\|\le R\) is invariant whenever
\[
\eta_t S_t\le d_tR.
\]
This is deterministic and permits arbitrary update/weight correlation.

Add an alternative decay objective in `calculus.py` and `parameterization.py`: **maintain a radius upper bound**. Compute it from a transform norm certificate, the derived step scale and the requested radius. Use the separated recurrence only where the descriptor establishes it; gradient-coupled L2 requires a different argument.

**Cost:** with \(q=\eta S/R\), orthogonal equilibrium uses shrinkage of order \(q^2\), whereas robust invariance requires order \(q\). When \(q\) shrinks, this is stronger decay. At the default update-radius convention, \(q\) has exponent zero, so some cases may retain the exponent.

**Where it can fail:** an upper invariant ball does not establish a nonzero equilibrium radius. If another rule needs the weight norm bounded below, that obligation remains. Changing the prose from “equilibrium” to “bounded” while retaining a two-sided radius downstream would hide the assumption.

**Difficulty:** medium to large engine work; elementary Lean mathematics. The main uncertainty is how many of the 181 models can accept this weaker radius guarantee without another lower-bound obligation.

**9. Replace depth coherence by certified transport bounds**

| Family | Reach |
|---|---:|
| depth coherence policy | 55 / 55 |
| grown-map near identity | 65 / 65 |
| normalised-stream transport | 15 / 15 |

A deterministic fallback is
\[
\left\|\prod_{\ell}(I+E_\ell)\right\|
\le\exp\!\left(\sum_\ell\|E_\ell\|\right).
\]
Compile local Jacobian envelopes from `Primitive.lipschitz`, stream/channel structure and transform step bounds. If the solver can enforce a bounded sum, transport follows without depth incoherence. For near-identity lower bounds, enforce the corresponding smallness conditions rather than inferring them from one propagated direction.

**Cost:** commonly a \(1/L\) local budget in place of a \(1/\sqrt L\) stochastic budget. If the residual multiplier is imposed at \(L^{-1/2}\), the triangle envelope can grow like \(\exp(C\sqrt L)\); that is not a valid power-law repair.

The difficult, potentially much better route is a **martingale-plus-small-remainder certificate**. A precise sufficient theorem is:

> If \(Q_\ell=\xi_\ell+\rho_\ell\), the \(\xi_\ell\) are martingale differences,
> \[
> \mathbb E\|\xi_\ell\|^2\le(a/L)\mathbb E D_\ell^2,\qquad
> \|\rho_\ell\|_{L^2}\le(b/L)\|D_\ell\|_{L^2},
> \]
> then
> \[
> \mathbb E\Big\|\sum_{\ell<m}Q_\ell\Big\|^2
> \le\frac{(\sqrt a+b)^2}{L}\sum_{\ell<m}\mathbb E D_\ell^2.
> \]
> A maximal-prefix version has constant \((2\sqrt a+b)^2\).

The valuable **gpt-6-pro problem** is proving the local decomposition from executed Gaussian-program semantics and mechanically verifiable primitive/transform sensitivity conditions, including backward dependence. Proving only the displayed implication leaves the main assumption untouched.

**Where it can fail:** the research notes already contain gain-update counterexamples, failed decoupling arguments, and fixed-width all-prefix obstructions. Independent initialization alone is insufficient. ReLU kinks and sign-like responses prevent blindly applying smooth perturbation bounds.

**Difficulty:** very large research effort for the stochastic route. The deterministic fallback is much easier but expensive in maximality.

**General checks: certify the required inequality at a declared scope**

A check should record the module/build, supplied input law or dataset, dtype, optimizer descriptor, base constants, sizes and step count. Registering a function in `Stated.check` is insufficient evidence by itself.

Use an acceptance test whose null is **material violation**, not merely “the diagnostic equals zero.” A useful common design is:

- Define a predeclared acceptable interval or inequality for each statistic.
- Treat a complete independent initialization/input draw as the sampling unit. Coordinates, rows, heads and tied uses generally are not independent samples.
- For a failure-probability contract, test \(H_0:p_{\mathrm{bad}}\ge p_0\) using an exact one-sided binomial interval.
- With zero failures, acceptance requires approximately
  \[
  S\ge\log(\alpha/J)/\log(1-p_0)
  \]
  independent trials for \(J\) separately certified predicates. At \(\alpha=.05,p_0=.05,J=1\), that is **59 trials**, not three.
- Calibrate power against separated violating cases and return **unresolved** when the requested margin cannot be resolved.
- If the shipped rule concerns an expectation, add a valid bounded-statistic or tail argument. A high-probability check alone does not control rare contributions to an expectation.

The existing `validate.Check/gate` is primarily a discrepancy gate. Its current “powered” criterion is not a replacement for this acceptance contract.

| Check | Statistic and acceptance condition | Families and first-pass reach | Coverage limit |
|---|---|---|---|
| **Norm branch and VJP** | Per executed reduction: \(q/\epsilon\), plus \(T=1-\cos^2(u,x)r(2-r)\). Require stated attenuation and tangential margins. For LayerNorm use centered input and cotangent. | norm eps dominance 150; bounded radial share 150 | Up to **1.54** finite-scope assumptions/model; no automatic trained guarantee. |
| **Executed update action** | Aggregate every use into the parameter-oriented gradient; execute the actual transform on cloned state. Check raw step magnitude and action against the rule’s predicted interval. | conditionally Gaussian coherence 146; attained step magnitude 146; tested-use noncancellation 119; readout coherence generic 141 and ordinary 25; update-input alignment 33; uncertified input capture 30 | Up to **3.28** finite-scope assumptions/model; later histories remain open. |
| **Attention concentration and sensitivity** | Per row/head: \(K_{\rm eff}/K\), \(Kp_{\max}\), and the actual centered Jacobian action on the relevant change/cotangent. | spread attention 119; uniform head scores 87 | Up to **1.06** at init; participation alone misses derivative degeneracy. |
| **Routing exposure** | Simultaneous bounds on per-member selection probabilities and relevant co-selection counts. | balanced exposure 22 | Up to **0.11** at init; training balance remains a data/dynamics obligation. |
| **Frame and capture** | Restricted Gram eigenvalue margins; direct \(\operatorname{tr}(UC_{\rm in}U^\top)/\operatorname{tr}C_{\rm in}\); row-space energy share. | dictionary frame gap 19; row-space share 35; uncertified capture 30 | Up to **0.43**, overlapping the action check. No persistence guarantee. |
| **Trace consistency** | Exact extent/scalar relations over the declared build set; calibrated loaded-table RMS comparisons. | traced power laws along …: 20 models; instances not supplied | Certifies tested builds only; cannot exclude an unseen clamp. |

For the action check, reuse `probes.tested_use_noncancellation`, `linear_effective_positions` and `optimizer_response_fraction`, plus `_ModuleRecorder` and the fused-reference machinery. The existing response probe expects particular tested-value shapes, so it needs a general per-use adapter rather than being called indiscriminately.

Check the **actual action**, not a Gaussianity goodness-of-fit test. For a matrix update,
\[
\kappa_{\rm in}
=\frac{\operatorname{tr}(UC_{\rm in}U^\top)}
{\operatorname{tr}C_{\rm in}}
\]
tests the needed capture directly. Check magnitude separately: a normalized action ratio can look healthy while the raw update is nearly zero.

Power controls should include:

- damping above the gradient;
- canceling uses before normalization;
- energy concentrated on inactive coordinates;
- an update row space missing the tested inputs;
- a radial norm cotangent;
- concentrated attention and a row-constant cotangent;
- routing concentrated by sequence or domain.

Do not use `module_conformance`’s held selections to validate route crossings or training routing behavior: that execution deliberately freezes the relevant selection.

For exposure, observing no selections for a member is not evidence of balance. Under genuinely independent selections, the required sample count is at least of order \((N/k)\log(N/\alpha)\). Correlated tokens require independent clusters or a justified dependence model.

**Expected check coverage:** I would budget roughly **0.9–1.2** successfully checked finite-scope norm instances/model and **1.3–2.0** finite-scope action instances/model after a usable implementation. These are unmeasured planning ranges. Their contribution to removing an assumption that currently quantifies over training is **zero** unless a theorem or envelope covers the remaining scope. Where the envelope already removed it, do not count the check again.

I would reject the following apparent reductions:

- covariance agreement as certification of conditionally Gaussian update coherence;
- a few good init seeds as certification of training noncancellation or decay equilibrium;
- a fitted spectral slope or participation count fed back into coefficients;
- sampled Jacobian directions as an operator-norm upper certificate;
- merging several assumptions into one “regularity” premise;
- relabeling a two-sided result as an upper bound without auditing divisors and optimizer response degrees.

The first implementation should make every removed assumption auditable: **which inequality replaced it, which coefficients consumed that inequality, and which maximality claims were lost**. That is the main safeguard against reducing the count by hiding the dependency.