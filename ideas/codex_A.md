**I would build one relational certificate interpreter over the IR, then use it to discharge obligations at individual rule uses.** The highest return comes from combining structural dependence, symmetry, bound direction and attainment. Source tracking alone cannot decide gradient independence, coherence or noncancellation.

The checkout already contains much of the scaffolding:

- `provenance.InitProvenance`: parity, lineage, transpose history and laws.
- `provenance.backward_regimes`: attribution of backward assumptions to affected parameters.
- `provenance.built_parts`: decomposition of propagated changes.
- `lineage.Piece`: coordinate maps, slices and shared entries.
- `Primitive.axis_links`, `dependence`, `invariance`, `constants`, `demand` and `coherence_sign`.
- `claims.attainment`, `nondegeneracy`, `Derivation.attained_delta` and exact envelope comparisons.
- Lean `AbsInt` certificates carrying measurable dependencies and local proof obligations.

Crucially, the findings explicitly say that **lineage is a correlation record, not measurable dependence**, and positions are currently absent from it. The proposed analysis must add that missing semantics, rather than reinterpret existing lineage as a proof.

**Counting limitation.** The [triage](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/assume_ideas/triage_pr155.md>) gives the total **7,296 instances across 195 models**, but its per-family tables give **model reach from the earlier 185-model pass**, without instance totals. This checkout also predates the described `Stated.rung` implementation and lacks `tools/assumption_reach.py`. Consequently, below **`≥185 / 185` means at least 185 baseline instances and 185 models in the reported pass**. Exact per-family instance counts and full 195-model reach cannot be recovered from this report alone.

The reductions below are **planning estimates**, not measurements. They count a baseline assumption as discharged only when its last required use is covered. Probabilities are engineering judgments; estimates are intended to be marginal after earlier proposals.

| Rank | General mechanism | Drop if successful, mean/model | Probability | Drop × probability | Difficulty |
|---:|---|---:|---:|---:|---|
| 1 | Bound direction and obligation demand | ~2.5 | 85% | ~2.1 | M–L |
| 2 | Measurable sources, coordinate symmetry and exact dependency | ~1.25 | 90% | ~1.1 | M–L |
| 3 | Attained witnesses for desiderata | ~1.2 | 85% | ~1.0 | M–L |
| 4 | Gaussian conditioning for backward reads | ~1.3 | 65% | ~0.85 | L; reuse R |
| 5 | Per-use Gram and actual-transform response | ~0.9 | 55% | ~0.50 | L–R |
| 6 | Contrast-tail certificates for softmax and retained axes | ~0.35 | 55% | ~0.19 | L–R |
| 7 | Depth filtration and operator-product certificates | ~0.25 | 40% | ~0.10 | L–R |

The first three are the most credible near-term work. The later mechanisms address mathematical gaps that a dependency bitset cannot close.

**The shared analysis should have the following semantics.**

Its key should identify **tensor/use, quantity, phase, coordinate space and layer binder**. Quantities include initial value, cotangent, parameter gradient and each change channel. Init evidence must never silently apply to a trained value.

| Component | Abstract domain and meaning |
|---|---|
| Measurable dependencies | A conservative set of independent source atoms; unknown means all sources may matter. |
| Coordinate dependencies | Source-entry maps extending `lineage.Piece`, including positional axes. |
| Symmetry | Per certified source involution: even, odd or unknown. Even does **not** mean source-independent. |
| Law evidence | Conditional Gaussian, symmetry, entry moments, deterministic bounds, conditional centering; each separately certified. |
| Relations | Exact identities, conditional independence, cross moments and symbolic Gram queries. |
| Scale evidence | Upper bound, lower bound, two-sided bound or exact zero, with claim dependencies. |
| Scope | Init/step/horizon, ensemble or probability statement, valid rays, thresholds and uniformity. |

For may-dependence, joins take unions. For guaranteed facts, joins retain only facts valid in every alternative. Parity uses the existing even/odd/mixed algebra. **Independence and zero covariance are different predicates**, not neighboring values of one “correlation” flag.

Source atoms should follow executed semantics:

- An independently initialized parameter block is a draw; untied layers get separate atoms, tied layers share one.
- Independent entries may be separated only when the initializer warrants that. Haar orthogonal entries cannot be treated as independent atoms.
- Inputs and positions acquire no independence merely because their indices differ.
- A zero-initialized parameter has no random dependence at init. Its later update inherits the gradient’s dependencies; it is not a fresh source.
- Frozen random parameters retain their randomness and dependencies.
- Masks receive fresh atoms only where their sampling semantics establish freshness.

This should extend the measurable-source semantics already present in Lean `AbsInt`, with Python certificates generated from primitive rules. [The existing composition theorem](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/tensor_engine/claims/absint.py:1>) explicitly says no shipped rule currently computes from those claims.

**Transfer functions belong to primitives and transforms.**

| Primitive/transform | Required transfer |
|---|---|
| Views, slices, concat, permutations | Compose coordinate maps and preserve source identity; uncertain mappings spread conservatively. Use positional `axis_links`, never dimension-name equality. |
| Add and affine combinations | Union dependencies; retain signed expression identities and cross-Gram terms. A maximum of scales is an upper bound until cancellation is excluded. |
| Fresh Gaussian linear map | Keep full dependencies; additionally certify iid output rows **conditional on the input**, with covariance given by its raw use Gram. |
| Reused/transposed linear map | Record its observation transcript and projection residual. Never declare a new independent Gaussian output. |
| Elementwise activation/product | Apply declared parity rules; retain symbolic nonlinear responses. Propagate moment orders actually needed by products. |
| RMSNorm/LayerNorm | Retain denominator dependencies and projected cotangent identities. LayerNorm destroys coordinate independence through centering. |
| Contractions and reductions | Compute only the needed Gram quadratic form, conditional mean or bound, separately along each summed axis. |
| Gather/lookup | Carry collision relations. A token index is not an independent sample label. |
| Softmax/selection/route | Carry visible-set maps, score contrasts and selector dependencies. Selection on a private source prevents treating that source as conditionally fresh. |
| Optimizer transforms | Union the dependencies of all gradient uses and state history **before applying the transform**. Gaussianity, rank and independence require their own preservation theorems. |
| Repeated blocks/scans | Compute conservative summaries to a certified fixed point. Exhausting a budget yields unknown, never independence. |

Do not attempt finite-moment closure for arbitrary nonlinear graphs. The counterexamples in [moment_calculus.md](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/docs/research/moment_calculus.md>) already explain why that fails. Retain symbolic laws and answer selected queries; an unsupported query remains unknown.

Each rule reading should request an obligation such as:

```text
independent(matrix_entries, input | shared_sources)
zero_conditional_cross_moment(a, b)
upper_bound(action)
lower_bound(tested_use_response)
attained(divisor)
```

A certificate discharges that **reading**. `Derivation.stated` and `Rule.assumes` then collect the unresolved leaves of the proof graph. Removing an assumption globally by name would be unsound.

---

**1. Track whether a reading needs an upper bound, a lower bound or both.**

**Families and reach:** backward alignment **≥160 / 160**; readout coherence, generic constants **≥141 / 141**; product change moments **≥139 / 139**; activation alignment **≥75 / 75**; grown-map attainment **≥65 / 65**; coefficient-gradient independence **≥52 / 52**; gradient independence **≥25 / 25**; values-gradient independence **≥25 / 25**.

**Mechanism.** Extend `claims.attainment` and the rule-reading machinery with bound direction. Propagate that requirement backward from coefficients, stability constraints and desiderata, using `backward_regimes` and `rests_on` for attribution.

Several existing readings have an unconditional upper replacement:

- For any grown matrix,
  \[
  \operatorname{rms}(\Delta W^\top g)
  \le \mathrm{fan\_out}\,
       \operatorname{rms}(\Delta W)\operatorname{rms}(g).
  \]
  This is exactly the aligned exponent, without backward alignment.
- Contractions admit Cauchy–Schwarz upper bounds without coefficient-gradient independence.
- Coherent propagation already has `PROPAGATION_SPLIT` as an upper bound.
- For products,
  \[
  \mathbb E\,\mathrm{avg}|ab|^2
  \le
  \sqrt{\mathbb E\,\mathrm{avg}|a|^4\;
        \mathbb E\,\mathrm{avg}|b|^4}.
  \]
  This removes the upper half of “product change moments” when the required entry fourth moments are certified.

The replacement rule must return **upper-only evidence** and propagate its implications for maximality. This is the Unneeded rung, not a claim that alignment was proved.

**Soundness and failure points.** An upper bound cannot certify a divisor, nondegeneracy, actual update attainment or every optimizer response. The demand analysis must inspect the actual coefficient expression and transform. “Oversized gradient means conservative lr” is not a universal rule for arbitrary transforms or decay.

Also, Jensen does not give the maximum of expected member energies when weights depend on values; the November 5 findings contain a counterexample. Use pathwise bounds or the appropriate sum.

**Needs.** Engine work plus Lean upper-bound claims tied to the replacement rule terms. Existing attainment infrastructure substantially reduces the work. **Expected drop: ~2.5/model**, with maximality limitations remaining explicit.

---

**2. Add genuine measurable dependence and coordinate symmetry.**

**Families and reach:** vanishing Z-dot **≥185 / 185**; symmetric activation input **≥123 / 123**; uncorrelated selected members **≥22 / 22**; LayerNorm uncorrelated coordinates **≥7 / 7**. Further applications include operand-coordinate correlation and member-change families, but I would not count them initially.

**Mechanism.** Add the source component described above alongside `InitProvenance`, rather than replacing lineage. Start with three queries:

1. Is a linear use’s input independent of its initialized matrix?
2. Is a queried expression odd under a distribution-preserving source flip?
3. Given shared inputs and selector information, are the members’ remaining private sources independent and centered?

`Linear.stated` currently attaches vanishing Z-dot to every nonzero, non-lookup use. A certificate that the input contains no dependence on that matrix is a general sufficient condition to discharge it. More refined queries can establish independence of the **Gram–Schmidt residual** from opposite-class Gaussian innovations, matching `NETSOR_MOMENT_ZDOT_STEIN`.

For activation pairing, certify symmetry directly. A centered Gaussian mixture is symmetric even when it is not Gaussian with one fixed variance. The lower-bound claim should request only the law it actually needs.

For routing, conditional centering of each member’s private output and independence from the selector prove the cross-member terms zero.

**Soundness and failure points.**

- \(X^2\) is even but depends on \(X\).
- An odd integrand gives zero expectation, not independent summands or CLT scaling.
- Conditioning on selection can destroy independence.
- Scalar moments can carry dependence into later vectors.
- Forward detachment cuts differentiation, not value dependence.
- Fixed-size random sources must remain in the conditioning information.

The existing finding on \(W(W^\top c)\) makes that last point particularly important.

**Needs.** A small structural implementation can handle fresh uses quickly; the complete phase- and coordinate-aware interpreter is larger. Lean needs a compositional measurability theorem and symmetry-transfer lemmas. Several source-independence lemmas already exist in `AbsInt`.

**Expected drop: ~1.25/model.** For illustration, discharging roughly 80% of the Ż instances, 65% of symmetry instances and half the selected-member instances gives about this scale. Those fractions require measurement.

---

**3. Certify desiderata from attained witnesses at the returned solution.**

**Families and reach:** non-lazy tensors **≥185 / 185**; nondegenerate reads **≥159 / 159**.

**Mechanism.** In `solve`, replace blanket attachment of requested desiderata with a certificate pass over the returned derivation:

- For each non-stream tensor, find an **attained own-change term** at least as large as its natural scale.
- For each enforced regime read, find an attained init or change alternative satisfying that read.
- Verify the comparison over the returned rule’s complete ray region, using exact `Envelope` comparisons and existing certificates.
- Trace the witness to primitive and transform lower bounds.

The returned `lazy()` result is useful input, but an empty dictionary is not itself a proof: it currently compares scales that may be upper bounds. Likewise, a relaxed LP variable attaining a target does not show that the executed tensor attains it.

**Soundness and failure points.** A lower witness can still be canceled by another co-leading term. Accept it only with exact orthogonality, a fresh centered innovation, certified noncancellation, or strict dominance over the possible canceling remainder.

A certificate must not depend circularly on the very desideratum it discharges. Unsupported reads stay explicit. A demonstrated violation becomes an unmet requirement; an unresolved lower bound must not be presented as satisfied.

The antipodal-data examples in the depth notes show why residual energy alone cannot establish parameter excitation.

**Needs.** Engine work integrating `attained_delta`, own-change attribution, `RegimeRead`, `InitStructure` and exact regional verification. Lean needs a witness-composition theorem tied to these selected terms, rather than another LP theorem.

**Expected drop: ~1.2/model**, conditional on the lower bounds the derivation already legitimately carries. This is conditional derivation, not proof of every remaining lower-bound premise.

---

**4. Prove a Gaussian-conditioning backward rule instead of assuming an independent gradient.**

**Families and reach:** random backward independence **≥185 / 185**; bounded radial share **≥150 / 150**; attained step magnitude **≥146 / 146**, with the latter only partially covered at step one.

**Mechanism.** Compile a matrix’s forward observations into a transcript. Begin with the common structural case: its inputs are independent of its initialization, and the backward read is its first transpose query.

A concrete theorem worth proving is:

> Let \(W\in\mathbb R^{m\times n}\) have iid \(N(0,\sigma^2)\) entries. Let \(U\), of rank \(r<n\), and external randomness \(H\) be jointly independent of \(W\). Put \(Y=WU\). For any measurable \(g=g(U,Y,H)\), conditionally on \(U,Y,H\),
> \[
> W^\top g
> =
> Q_U(WQ_U)^\top g+
> P_{U^\perp}\widetilde W^\top g,
> \]
> where \(Q_U\) is an orthonormal basis for \(\operatorname{col}U\), and the second term is a fresh isotropic Gaussian in \(U^\perp\), of coordinate variance \(\sigma^2\|g\|^2\). Consequently,
> \[
> \mathbb E[\|W^\top g\|^2\mid U,Y,H]
> =
> \|(WQ_U)^\top g\|^2+
> \sigma^2(n-r)\|g\|^2.
> \]

The two components occupy orthogonal subspaces. Thus the innovation cannot cancel the observed component.

With \(r\le(1-c)n\) and \(m+r=O(n)\), Gaussian norm bounds give a two-sided CLT-order reading with explicit probability scope. **The gradient may depend arbitrarily on the forward observations.**

This is a suitable pure-math task for gpt-6-pro: establish the measurable conditional decomposition, norm bounds and uniformity needed by a graph compiler, then formalize it. The shipped reader should use a new conditional-backward claim, not claim the old independence hypothesis became true.

For a normalizer followed by such a matrix, the fresh cotangent energy outside the observed input span can also bound radial loss. Step-one magnitude requires an additional energy-weighted small-ball argument.

**Soundness and failure points.**

- The graph must establish that the transcript contains every dependence on \(W\).
- Growing observation rank can exhaust the innovation.
- Highly expanding rectangular maps require a larger upper reading.
- Reuse, transposed forward uses and trained states need a richer transcript.
- Positive expected energy is insufficient for a realized lower bound without concentration.
- Small-ball conclusions need energy spread and nonzero excitation; the gain note gives batch counterexamples.

The general adaptive extension uses
\[
W\mid\text{transcript}
=
W_*+P_{V^\perp}\widetilde W P_{U^\perp}.
\]
Its projection energies—not “BP-like” syntax alone—must justify the sandwich.

**Needs.** L for the first-transpose theorem and compiler bridge; R for adaptive reuse and histories. Existing NETSOR claims provide useful infrastructure, but the current `netsor.py` instruction vocabulary does not compile general reverse mode.

**Expected drop: ~1.3/model.** I would credit no later-training discharge before the corresponding history theorem exists.

---

**5. Derive actual tested-use response from coordinate laws and use Grams.**

**Families and reach:** conditionally Gaussian update coherence **≥146 / 146**; declared P_eff **≥119 / 119**; tested-use noncancellation **≥119 / 119**; update-input alignment **≥33 / 33**; readout coherence **≥25 / 25**; value-change coherence **≥5 / 5**.

**Mechanism.** Extend coordinate provenance to use indices and retain symbolic raw Grams. For a summed gradient row,
\[
G_j=\sum_s g_sX_{s,j},
\]
and executed transform \(\psi\), query
\[
\mu_q=\mathbb E[X_{q,j}\psi(G_j)\mid\mathcal F],
\qquad
\nu_q=\mathbb E[X_{q,j}^2\psi(G_j)^2\mid\mathcal F].
\]

When coordinate pairs are conditionally iid,
\[
\mathbb E\!\left[\left(\sum_{j=1}^nX_{q,j}\psi(G_j)\right)^2\middle|\mathcal F\right]
=n(n-1)\mu_q^2+n\nu_q.
\]

This computes precisely the coherent and fluctuation pieces the rule needs. A Gaussian covariance formula is one certified implementation of this query; it is not the general definition.

For linear updates, raw Grams suffice. For sign or normalized updates, retain nonlinear response integrals. Filters need joint history laws, not only current covariance. Use `claims/adam_positions.py`, `claims/updates.py` and per-transform descriptors as the consumers.

**A necessary rejection of a triage shortcut.** Fixed structural use count alone cannot discharge declared P_eff. With independent standard Gaussians \(Z,Y\),
\[
X_1=Z,\quad X_2=Z+\delta Y,\quad g_1=1,\quad g_2=-1,
\]
the aggregate gradient is \(-\delta Y\), independent of the tested \(X_1\), despite exactly two uses. Its coherent response is zero.

The shipped `positions_effective` claim explicitly permits P_eff exceeding the use count. Therefore the triage’s fixed-count proposal needs its additional model hypotheses established at each use.

**Soundness and failure points.** A covariance summary does not close under nonlinear transforms. Shared projections can produce positional covariance after a global odd symmetry has proved every mean zero. Selection, normalization, tied uses and small tested-use cotangents can all change the response.

A positive aggregate gradient is not a tested-use lower bound. Nor does a nonzero response at one base constant establish a uniform margin.

**Needs.** L–R: positional IR work, symbolic Gram queries, law propagation and response theorems. A useful theorem target is the displayed action identity under conditional iid coordinates, extended with explicit cross-coordinate error bounds and transform-specific lower bounds.

Where theory leaves the response unknown, `probes.tested_use_noncancellation` can support a calibrated `validate` check. Such a check must report its init/first-step scope and never set a coefficient.

**Expected drop: ~0.9/model**, after excluding obligations already removed by upper bounds.

---

**6. Certify softmax spread from score contrasts and tails.**

**Families and reach:** spread attention **≥119 / 119**; uniform head scores **≥87 / 87**.

**Mechanism.** Carry deterministic bounds or conditional tail bounds for **score differences**, including traced offsets. Common score shifts cancel; their magnitude is irrelevant.

For \(K\) visible keys, if
\[
\Delta_K=\max s-\min s,
\]
then
\[
p_{\max}\le e^{\Delta_K}/K,\qquad
K_{\mathrm{eff}}\ge K e^{-\Delta_K}.
\]
A deterministic \(O(1)\) contrast gives genuine \(\Theta(K)\) spread. Conditional sub-Gaussian contrasts with bounded variance yield \(\Delta_K=O_P(\sqrt{\log K})\), hence \(K_{\mathrm{eff}}=K^{1-o_P(1)}\), without requiring independent keys.

Implement this in primitive tail rules feeding `softmax`, `attend` and retained-axis reductions. Inspect all offset-producing paths structurally; do not recognize a named “sink” architecture.

**Soundness and failure points.**

- Subpolynomial control is weaker than the stated constant-factor \(\Theta(K)\). The engine must represent slow factors or explicit slack before this discharges a rule.
- Spread probabilities do not prove that a cotangent’s weighted centered part is attained. `SPREAD_ATTENTION` currently includes that separate condition.
- Init tails do not certify trained score changes.
- A Gaussian map with a random input norm is not automatically uniformly sub-Gaussian; the November 8 finding warns against precisely that shortcut.
- Fixed-width logits with extreme or growing offsets can sharpen attention.

**Needs.** The elementary range theorem is modest. The difficult work is proving contrast bounds through general graph compositions, including conditional variance control and trained changes. Full discharge requires the centered-response certificate from proposal 5 as well.

**Expected drop: ~0.35/model.** Proving only the forward-spread clause earns no complete-family removal where its derivative clause remains required.

---

**7. Derive depth behavior through filtrations and full operator bounds.**

**Families and reach:** grown-map near identity **≥65 / 65**; depth coherence policy **≥55 / 55**; normalised-stream transport **≥15 / 15**; init stream/branch orthogonality **≥10 / 10**.

There are two related mechanisms.

**First, deterministic composition.** Let primitive and transform rules certify the full operator norm of each grown perturbation. If the graph-derived budget gives
\[
\sum_{\ell<L}\|A_\ell-I\|\le C,
\]
then
\[
\left\|\prod_{\ell<L}A_\ell\right\|\le e^C.
\]
This can replace grown-map near identity where the actual derived rule supplies that budget. Apply the same verification to every stream-update primitive; the missing \(L^{-1}\) checks in `hyper_residual` and `depth_push` cannot be bypassed.

A bound on one tested direction or a low-rank statement is not a full operator bound. Per-transform spectral or Frobenius bounds must justify it.

**Second, conditional depth centering.** A source-reveal analysis can certify a propagated branch as a martingale difference when its input is measurable before its fresh output map is revealed. This gives orthogonality and expected-energy sums without a depth-coherence policy.

End-to-end training usually violates that freshness through backward feedback. The hard theorem is the causal-proxy extension discussed in the research notes:

> For the **exact engine propagated channel** \(Q_\ell\), construct jointly adapted proxies \(\xi_\ell\) and remainders \(\rho_\ell\), with
> \[
> Q_\ell=\xi_\ell+\rho_\ell,\quad
> \mathbb E[\xi_\ell\mid\mathcal F_\ell]=0,
> \]
> \[
> \mathbb E\|\xi_\ell\|^2\le(a/L)\mathbb E D_\ell^2,\qquad
> \|\rho_\ell\|_{L^2}\le(b/L)\|D_\ell\|_{L^2},
> \]
> deriving \(a,b\) from certified primitive and transform response bounds. Then
> \[
> \mathbb E\left\|\sum_{\ell<m}Q_\ell\right\|^2
> \le\frac{(\sqrt a+b)^2}{L}\sum_{\ell<m}\mathbb E D_\ell^2.
> \]

The final inequality is easy. **Constructing those proxies from weaker local hypotheses is the gpt-6-pro research task.** Assuming the proxy bounds would merely rename HDEPTH.

**Soundness and failure points.** Separate leave-one-block-out arguments do not establish a joint filtration. Untied initial weights do not imply trained independence. Width-first expectation results do not give uniform finite-width all-prefix events. The zero-init grown-channel and fixed-width prefix counterexamples in [attention_prefix_bound.md](<D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/docs/research/attention_prefix_bound.md>) must remain adversarial cases.

**Needs.** L for deterministic operator composition; R for trained causal proxies and usable joint-ray error bounds. **Expected drop: ~0.25/model**, chiefly from structurally certified subcases.

**Liveness belongs in this interpreter, but should not receive an inflated reach estimate.** Reuse `constants`, `demand` and `invariance` to prove exact dead paths and parameter cuts. The existing `liveness.py` operates over an executed tape and defaults to demanding every output entry. A purely structural version needs symbolic index sets and accurate loss roots. Preserve the distinction between structural zeros and floating-point cancellation; a scale-invariant transform can amplify the latter.

**What I would explicitly leave unresolved:**

- **Decay equilibrium, reach 181:** gradient dependence and temporal update correlations survive source analysis. Exact scale invariance can prove tangency for particular transform compositions; it does not prove general stationary equilibrium.
- **Uniform ids, reach 178:** a data-law fact. Marking it Irreducible does not discharge it.
- **Unit crossover constant, reach 165; canonical built part, reach 160:** graph dependence does not determine their constants.
- **Norm eps dominance, reach 150:** exponent separation is structurally decidable; an order-one base ratio generally needs constants or a calibrated init check.
- **Training excitation, optimizer history and SDE response laws:** graph connectivity establishes possible influence, not a quantitative response or stationary law.

I would implement proposals **1–3 as one certificate-layer change**, with unresolved leaves preserved through serialization, then add the fresh-matrix theorem in proposal 4. That sequence produces useful discharges before attempting a universal correlation calculus—and provides the evidence machinery needed to tell whether the harder proposals actually remove assumptions.

No files changed; no tests, Lean commands, builds or benchmarks were run.