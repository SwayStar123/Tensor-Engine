# Moment-calculus census 2 (slice2: 355 claims)

Census worker output. Source: `results/research/moment_calculus/slice2.json` (355 claims, master c2b094b). Classification is by hand (each claim's `lean` and `statement` read; the index is `scratch/cls2.py`); proof spans and line counts are measured by `scratch/spans2.py`, `scratch/build2.py`. Nothing in the repo outside `results/research/moment_calculus/` was touched; no Lean was built.

## 0. Conventions (read first)

- **KIND** is the TAXONOMY primary kind; secondary kinds are in the TSV. **MD** = MOMENT_DECIDABLE (YES / PART / NO) exactly as defined in TAXONOMY.md. **PROC** = smallest procedure for the decidable part.
- **PROC conventions (my reading of the fixed list).** WICK: exact polynomial-moment equalities, Gaussian (Isserlis) or, for degree <= 4, any law given its stated moments/independence (covariance and independent-atom expansion; this is the same expansion engine with atoms carrying declared 2nd/4th moments). DISTFREE-SOS: Cauchy-Schwarz / Jensen / Minkowski / Kantorovich / Chebyshev-type schemas. `none` for PART claims means the decidable conjunct needs a rule outside the seven (a symmetry-reflection rule for sign-symmetric / exchangeable laws, or a law-domain normaliser for Gaussian linear maps).
- **Pointwise (P1) claims are MD=NO** even when they are real algebra: they contain no expectation. POINTWISE-RCF is recorded only for the 3 fixed-variable real-algebra claims (66, 67, 331); finite sums of symbolic length (Cauchy-Schwarz over `Fin k`, recurrences) are not RCF-decidable and get `none`.
- **S1 (AbsInt obligations)**: PART where the Lean-quantified content has an exact second-moment identity or a moment inequality behind a certificate (E ms of orthogonal sums, Minkowski, Cauchy-Schwarz); but every such obligation is stated beyond N0 along a growing ray with constants hi/lo, so the uniformity half is not decided by moment calculus (compute_not_prove (U)). PART there is therefore an upper bound on what the calculus gives.
- **A1 (limits/rates) is MD=NO throughout.** A moment calculus can supply the finite-width ingredient (e.g. `first_layer_rate`, YES) but never the statement.
- `gaussian_stein` (PART) and `gaussian_regression` (PART) are *schemas over arbitrary f / g*: STEIN is the rule they justify, not a decision of them.
- Proof cost columns are **estimates by line count**: `identity_thm_lines` = lines of the `<name>_identity_holds` declaration (from its `theorem` line to the line before the next top-level declaration; measured by `scratch/spans2.py`); `direct_callee_lines_est` = summed lines of the unique-named theorems/lemmas its body mentions directly, one level only (ESTIMATE, may double count or miss tactic-level `exact?` calls). Shared helpers are NOT attributed, per instructions.

## 1. Per-KIND table (primary kind)

| KIND | claims | MD YES | MD PART | MD NO | PROCEDURE counts (all claims of the kind) |
|---|---:|---:|---:|---:|---|
| G1 | 7 | 4 | 3 | 0 | WICK 7 |
| G2 | 19 | 4 | 5 | 10 | HALFLINE 5, QUAD 4, none 10 |
| G3 | 2 | 1 | 1 | 0 | PAIRKERNEL 2 |
| G4 | 3 | 0 | 3 | 0 | STEIN 3 |
| G5 | 11 | 0 | 3 | 8 | STEIN 1, none 10 |
| N1 | 5 | 0 | 0 | 5 | none 5 |
| D1 | 35 | 11 | 13 | 11 | WICK 11, DISTFREE-SOS 6, QUAD 1, none 17 |
| P1 | 54 | 0 | 0 | 54 | POINTWISE-RCF 3, none 51 |
| A1 | 124 | 0 | 0 | 124 | none 124 |
| R1 | 11 | 0 | 0 | 11 | none 11 |
| S1 | 83 | 0 | 20 | 63 | WICK 9, DISTFREE-SOS 8, QUAD 2, HALFLINE 1, none 63 |
| X1 | 1 | 0 | 0 | 1 | none 1 |
| **all** | **355** | **20** | **48** | **287** | WICK 27, DISTFREE-SOS 14, QUAD 7, HALFLINE 6, STEIN 4, POINTWISE-RCF 3, PAIRKERNEL 2, none 292 |

Kind names: G1 POLY-GAUSS, G2 NONLIN-GAUSS, G3 PAIR-GAUSS, G4 STEIN, G5 GAUSS-STRUCT, N1 NUMERIC, D1 DIST-FREE, P1 POINTWISE, A1 ASYMPTOTIC, R1 RECURSION, S1 META, X1 OTHER (X1 = one claim: `coef_algebraic_analytic`, real-analyticity of coefficient expressions).

**Headline.** 20 YES + 48 PART of 355 (5.6% / 13.5%). 124 A1 + 83 S1 + 54 P1 + 11 R1 + 5 N1 + 1 X1 = 278 claims are outside a moment calculus by kind (S1 contributes its 20 PART). The calculus-relevant mass is G1-G4 + D1 = 66 claims. Procedure mass among YES+PART (excluding `none`): WICK 27, DISTFREE-SOS 14, QUAD 7, HALFLINE 6, STEIN 4, PAIRKERNEL 2; `none` on PART: 8.

## 2. Per-area table

`py` = lines of `tensor_engine/claims/<module>.py` (`wc -l`). `proof` = `wc -l` of `formal/TensorEngine/Proofs/<proof_module>.lean` + `Proofs/<proof_module>/**/*.lean` (proof module from `claims.proof_module`). For wrapper areas the real machinery lives elsewhere (last column). `ident` = sum of identity-theorem lines over the area's claims in this slice (ESTIMATE of bespoke proof, see §0). Areas split across slices are only partly in slice2 (the proof/py totals are for the whole area).

| area | claims | dominant kinds | py lines | proof lines | ident lines (est) | YES | PART | YES+PART | machinery elsewhere (measured) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| Sums | 3 | D1 3 | 133 | 167 | 86 | 3 | 0 | 3 |  |
| Steps | 7 | D1 4, P1 2, G5 1 | 318 | 316 | 170 | 2 | 2 | 4 |  |
| Programs | 37 | A1 23, G5 5, P1 3 | 1908 | 103798 | 141 | 0 | 2 | 2 | Proofs/Programs/ 103556 (shared: Programs, ProgramsAS, MuonLimit, Universality, NormAdam, StableDegree, Rates*, AdamSde*) |
| RuleCheck | 8 | S1 8 | 658 | 21412 | 20 | 0 | 0 | 0 |  |
| Coefficients | 18 | S1 5, P1 5, G2 4 | 442 | 2831 | 85 | 1 | 7 | 8 |  |
| MuonLimit | 9 | A1 6, R1 2, P1 1 | 367 | 54 | 23 | 0 | 0 | 0 | Proofs/Programs/Muon/ 3707 |
| Rates | 11 | A1 6, G5 2, D1 2 | 640 | 4432 | 42 | 1 | 4 | 5 |  |
| NormAdam | 17 | A1 10, R1 4, P1 3 | 552 | 5450 | 69 | 0 | 0 | 0 |  |
| StableDegree | 9 | A1 9 | 337 | 2668 | 35 | 0 | 0 | 0 |  |
| RatesPair | 3 | A1 3 | 300 | 2817 | 21 | 0 | 0 | 0 |  |
| ErfBridge | 6 | N1 4, S1 2 | 181 | 1042 | 21 | 0 | 0 | 0 |  |
| AttentionHeads | 10 | A1 6, P1 3, R1 1 | 493 | 5000 | 53 | 0 | 0 | 0 |  |
| Routing | 12 | P1 9, D1 2, G1 1 | 552 | 994 | 263 | 2 | 1 | 3 |  |
| StepConstants | 11 | G2 3, D1 3, P1 2 | 555 | 1542 | 59 | 8 | 1 | 9 |  |
| Capture | 8 | P1 6, R1 1, D1 1 | 214 | 560 | 182 | 1 | 0 | 1 |  |
| Lipschitz | 4 | P1 3, A1 1 | 256 | 501 | 54 | 0 | 0 | 0 |  |
| ProgramsAS | 25 | A1 22, S1 3 | 1034 | 4875 | 66 | 0 | 0 | 0 | Proofs/Programs/Rate/ etc. (inside Programs/ above) |
| Universality | 16 | A1 11, D1 2, G2 2 | 473 | 63 | 36 | 0 | 3 | 3 | Proofs/Programs/Univ/ 12344 |
| RatesGeneral | 7 | A1 5, P1 1, D1 1 | 266 | 5587 | 17 | 0 | 1 | 1 |  |
| AdamSde | 22 | G2 10, P1 5, G1 4 | 516 | 3753 | 483 | 2 | 5 | 7 |  |
| UniformInTime | 4 | A1 4 | 102 | 7672 | 8 | 0 | 0 | 0 |  |
| AbsInt | 64 | S1 64 | 280 | 209 | 130 | 0 | 18 | 18 | formal/TensorEngine/AbsInt/ 18055 (+ Proofs/AbsInt/ if any) |
| SinkhornSensitivity | 1 | P1 1 | 58 | 5574 | 11 | 0 | 0 | 0 |  |
| HyperDepth | 5 | P1 5 | 185 | 910 | 86 | 0 | 0 | 0 |  |
| Readouts | 1 | A1 1 | 64 | 1331 | 3 | 0 | 0 | 0 |  |
| GateLevel | 14 | D1 10, P1 4 | 340 | 798 | 17 | 0 | 0 | 0 |  |
| RoutedCount | 2 | D1 2 | 59 | 269 | 3 | 0 | 2 | 2 |  |
| SignFlip | 3 | D1 2, P1 1 | 171 | 385 | 24 | 0 | 2 | 2 |  |
| TPRMT | 13 | A1 13 | 308 | 7930 | 31 | 0 | 0 | 0 | Proofs/TPCor/ 17164 (module TPCor.RMT) |
| VardimStretched | 5 | A1 4, G5 1 | 145 | 22 | 10 | 0 | 0 | 0 | Proofs/VardimRate/ 10403 |
| **total (slice2)** | **355** | | 11907 | | 2249 | 20 | 48 | 68 | |

Areas holding YES+PART: AbsInt 18, StepConstants 9, Coefficients 8, AdamSde 7, Rates 5, Steps 4, Sums 3, Routing 3, Universality 3, Programs 2, RoutedCount 2, SignFlip 2, Capture 1, RatesGeneral 1.

Proof-cost reading (estimate): the identity theorem is a 1-3 line wrapper for 276 of 355 claims (`identity_thm_lines` <= 5), because the proof sits in shared helper modules; total identity lines in slice2 = 2249 (median 3, max 63). Of that, YES+PART claims account for 623 lines; the same claims' one-level callees sum to ~3735 lines (ESTIMATE). The cheap-to-replace area proof mass is therefore Sums 167, Steps 316, StepConstants 1542, Routing 994 (whole-area totals), plus the AdamSde variance block; the big files (Programs 103k, TPRMT 8k + TPCor 17k, AbsInt 18k, VardimRate 10k) hold claims a moment calculus does not touch.

## 3. TSV

`results/research/moment_calculus/census2.tsv`: name, area, KIND, secondary_kinds, MOMENT_DECIDABLE, PROCEDURE, proof_file:line_span (relative to `formal/TensorEngine/`), one_line_reason (<=15 words), identity_thm_lines, direct_callee_lines_est, other_proof_theorems (the `_scaling_holds` / fact theorems of the claim, with spans).
## 4. Representative YES claims and hard NO cases

### 4a. Ten representative YES claims (Lean statement quoted from `formal/TensorEngine/Generated/<Area>.lean`; QUOTED)

Notation: `(a/b)` = identity-theorem lines / direct-callee lines (ESTIMATE, §0).

1. **sum_of_mean_plus_noise** (`formal/TensorEngine/Generated/Sums.lean:13`; kind D1; proc **WICK**; identity theorem `Proofs/Sums.lean:44-50`, 7/31 lines). Second moment of a sum of pairwise-uncorrelated terms. Lean: `∀ K m s ξ, (∀ j, MemLp (ξ j) 2) → (∀ i j, i ≠ j → ∫ ξ i * ξ j = 0) → (∀ j, ∫ ξ j = 0) → (∀ j, ∫ (ξ j)^2 = s^2) → ∫ (Ops.sumFin K fun j => m + ξ j)^2 = K^2 m^2 + K s^2`. Degree-2 expansion in the stated covariances.
2. **transpose_reuse_action** (`formal/TensorEngine/Generated/Steps.lean:31`; kind D1; proc **WICK**; identity theorem `Proofs/Steps.lean:120-175`, 56/158 lines). Exact moments of z = k^2 W W^T dy for independent entries (`iIndepFun`, `∫ W^2 = s^2`, `∫ W^4 = μ4`): `∑ i, ∫ (Ops.linear k W (Ops.linearT k W dy) i)^2 = k^4 * (m * (((m + p - 2) * s^4 + μ4) * ∑ dy^2))`. Degree-4 expansion over independent atoms with declared moments (the Lean proof is the 56-line identity plus helpers).
3. **weighted_sum_fourth_moment** (`formal/TensorEngine/Generated/StepConstants.lean:115`; kind D1; proc **WICK**; identity theorem `Proofs/StepConstants.lean:69-71`, 3/37 lines). `iIndepFun v → (∀ k, ∫ v = 0) → (∀ k, ∫ v^2 = 1) → (∀ k, ∫ v^4 = κ) → ∫ (∑ k, c k * v k)^4 = 3 * (∑ c^2)^2 + (κ - 3) * ∑ c^4`.
4. **adam_sde_denominator_fourth_moment** (`formal/TensorEngine/Generated/AdamSde.lean:98`; kind G1; proc **WICK**; identity theorem `Proofs/AdamSde.lean:193-211`, 19/29 lines). Weighted noncentral chi-square, V = ∑ c (r + ξ)^2, ξ iid N(0,1), ∑ c = 1: `∫ (V - (1 + r^2))^4 = 48 (1 + 4 r^2) ∑ c^4 + 12 (1 + 2 r^2)^2 (∑ c^2)^2 ∧ ∫ (V/(1+r^2) - 1)^4 ≤ 48 ∑ c^4 + 12 (∑ c^2)^2`. Isserlis at degree 8 with a shift; the second conjunct is a pointwise comparison of two explicit closed forms.
5. **step_gaussian_atoms** (`formal/TensorEngine/Generated/StepConstants.lean:14`; kind G2; proc **HALFLINE**; identity theorem `Proofs/StepConstants.lean:22-34`, 13/43 lines). `∫ |z| ∂(gaussianReal 0 v) = √(2/π) √v ∧ ∫ z^2 = v ∧ ∫ z * sign z = √(2/π) √v ∧ ∀ᵐ z, sign z ^ 2 = 1` (Gaussian half-line moment table; the constant is the engine's `SIGN_MEAN`).
6. **relu_shift_tail_lower** (`formal/TensorEngine/Generated/Coefficients.lean:77`; kind G2; proc **HALFLINE**; identity theorem `Proofs/Coefficients.lean:303-304`, 2/39 lines). `∀ v L, 0 < v → 0 ≤ L → L * (1 - cdf (gaussianReal 0 1) (L / √v)) ≤ ∫ a, min L (max a 0) ∂(gaussianReal 0 v.toNNReal)`. Truncated Gaussian moment against the cdf: both sides are closed forms in erf.
7. **step_function_space_sign** (`formal/TensorEngine/Generated/StepConstants.lean:60`; kind G3; proc **PAIRKERNEL**; identity theorem `Proofs/StepConstants.lean:46-48`, 3/63 lines). `∫ ∑ i, (σ Z i v) * sign (∑ w, l w * (σ Z i w)) = m * (√(2/π) σ l v / √(∑ l^2)) ∧ ∫ (that sum)^2 = m (m - 1) ((2/π) σ^2 l v^2 / ∑ l^2) + m σ^2`. E[z sign(w)] and E[sign sign] for correlated standard Gaussians (orthant/arcsine kernel; independence over i gives the m(m-1) cross term). The Lean text carries the placeholder `{k_sign_mean}` resolved at generation to `√(2/π)`.
8. **step_norm_mean** (`formal/TensorEngine/Generated/StepConstants.lean:75`; kind G2; proc **QUAD**; identity theorem `Proofs/StepConstants.lean:50-53`, 4/68 lines). `... (0 < K → ∫ √(∑ u, (σ Z u)^2) = |σ| * (√2 * Γ((K+1)/2) / Γ(K/2)))` plus the Jensen upper bound `≤ |σ| √K` and the lower bound `|σ| K/√(K+2) ≤ ∫ ...`. The equality is the chi mean; QUAD here means certified Gamma-ratio enclosure (a closed form, not a Gaussian quadrature proper).
9. **depth_cone** (`formal/TensorEngine/Generated/Capture.lean:109`; kind D1; proc **DISTFREE-SOS**; identity theorem `Proofs/Capture.lean:515-524`, 10/21 lines). Weighted Kantorovich: `0 < a → a ≤ b → (∀ i, 0 ≤ w i) → (∀ i, a ≤ lam i ∧ lam i ≤ b) → 4 a b (∑ w) (∑ w lam^2) ≤ (a + b)^2 (∑ w lam)^2`. This is a moment inequality for the discrete law with weights w on [a, b] (E 1 * E X^2 against (E X)^2); a fixed inequality schema over moments, valid for arbitrary laws.
10. **first_layer_rate** (`formal/TensorEngine/Generated/Rates.lean:156`; kind G1; proc **WICK**; identity theorem `Proofs/Rates.lean:56-57`, 2/8 lines). `∫⁻ z, ofReal ((meanSquare n (pre d0 n σ φ x 0 z) - kernel σ φ (meanSquare d0 x) 0)^2) ∂(law d0 n 1) ≤ ofReal ((2 * kernel ... 0 ^ 2) / n)`. Variance of the mean square of n iid N(0, q) coordinates, exactly 2 q^2 / n (chi-square variance, Wick); the n^-1/2 rate of the init limit starts here.

The other 10 YES: equicorrelated_sum, centred_mean_square, transpose_reuse_mixed, route_forward, routed_effective_positions, step_gain_gaussian, softmax_backward_second_moment, sink_softmax_backward_second_moment, readout_coherence, adam_sde_denominator_second_moment (all WICK or HALFLINE; same shapes). One-line proofs elsewhere: `transpose_reuse_mixed_identity_holds` is a 1-line wrapper of a helper theorem.

### 4b. Five hard NO cases in Gaussian-looking territory

1. **adam_sde_susceptibility_bounds** (`Generated/AdamSde.lean:76`; kind G2; MD=NO). `J = ∑ k, a k * ∫ ξ k ^ 2 / (√(∑ l, c l * ξ l ^ 2) + e)` with the bounds `∑ a/(√(1+2c)+e) ≤ J ≤ 1/e ∧ |J - 1/(1+e)| ≤ √6 √(∑ c^2) / (e (1+e)) ∧ (c k = 0 → a k = 0) → J ≤ √(2/π) ∑ a/√c`. The integrand is a ratio with the square root of a random quadratic form: no Wick/half-line closed form for J; each bound is a Jensen / AM-GM / E ξ^4 = 3 argument, uniformly in n, rows and e. CONJECTURE: a calculus with a Jensen-on-ratio schema plus Wick could certify the three bounds one by one, but the statement is not an equality of known-form expectations, so MD=NO.
2. **adam_sde_linear_response** (`Generated/AdamSde.lean:63`; kind G2; MD=NO). `∀ r, |∫ u r - J r| ≤ (1 + 2 √(∑ a^2/c)) / e^2 * r^2` for the same ratio u. Needs a pathwise second-derivative bound and Taylor with remainder in r, then expectation; uniform over all r, n, a, c, e. A pointwise-analysis step, not a moment evaluation.
3. **adam_sde_neg_moment** (`Generated/AdamSde.lean:179`; kind G2; MD=NO). `2p < m ≤ #{k | cs ≤ c k} → Integrable (1/V^p) ∧ ∫ 1/V^p ≤ 1 / ∏ j<p, ((m - 2p + 2j) cs)` for V = ∑ c (r + ξ)^2. A negative moment of a weighted NONCENTRAL chi-square: needs the Laplace-transform representation 1/V^p = ∫ λ^{p-1} e^{-λV} dλ/(p-1)! (the proof is Tonelli plus completing the square plus a double Gamma integral). The given evaluator tiers include Laplace for ratios, but it is outside the seven procedures here; and the claim is an upper bound with uniform weights, not a point evaluation.
4. **transpose_reuse_spectral** (`Generated/Steps.lean:136`; kind G5; MD=NO). `volume {ω | ¬ ∀ u, ∑ i, (∑ j, W i j ω * u j)^2 ≤ 64 (m + p) ∑ u^2} ≤ ofReal ((9 e^-8)^(m+p))`: a probability of a for-all-u event for an iid N(0,1) matrix (1/4-nets, Gaussian tail, union bound). Probability of a uniform event over an uncountable family is not an expectation of an explicit function; also exponential in the growing dimension.
5. **gaussian_lipschitz_concentration** (`Generated/VardimStretched.lean:16`; kind G5; MD=NO). `LipschitzWith K f → stdGaussian E {x | u ≤ |f x - ∫ f|} ≤ 2 exp(-2 u^2/(π^2 K^2))` for EVERY K-Lipschitz f on any finite-dimensional inner-product space. Gaussian-measure statement, but f is arbitrary (no explicit function for any procedure to evaluate) and the conclusion is a tail, not a moment.

Near misses worth knowing (PART, not NO): `smooth_readout_bracket_gelu` / `_silu` (`Generated/Coefficients.lean:143`, `:151`): `∀ c, ∀ σ τ : NNReal, k_lower ≤ ∫ p : ℝ × ℝ, geluVjp 1 p.1 * geluVjp 1 (p.1 - c * geluVjp 1 p.1 * p.2) ∂(gaussianReal 0 σ).prod (gaussianReal 0 τ)`: a 2D Gaussian integral of an explicit function, but the lower bound is uniform over all real c and variances, so QUAD can decide a box, not the claim (compute_not_prove (U)). Likewise `fixed_norm_output_lower` (needs a Gaussian small-ball bound for one coordinate while the others are arbitrary).

## 5. Recurring patterns (families of near-identical claims)

Per-member lines are `identity_thm_lines / direct_callee_lines_est` from the TSV (ESTIMATE; helpers not attributed).

- **AbsInt per-kind init obligations `obl_*`** (35 members). One schema per primitive kind: op hypotheses + laws -> exponent + constants (hi, lo, N0). 2-3 line wrappers of `AbsInt.obl_*`; directory `formal/TensorEngine/AbsInt/` is 18055 lines. 18 are PART (an exact E ms identity or a Cauchy-Schwarz/Minkowski step is behind the certificate), the rest are layout/zero/identity bookkeeping. Callee estimate sum 1757 lines.
  obl_act_exec (2/14); obl_add_dominant (2/43); obl_identity_exec (3/11); obl_position_reduce_orthogonal (2/38); obl_scale_constant (2/73); obl_linear_fresh_gaussian (2/3); obl_grouped_fresh_gaussian (2/5); obl_reshape_bijection (2/24); obl_act_offset (2/14); obl_act_range (2/12); obl_add_orthogonal (2/65); obl_offset_centered (2/54); obl_bias_random_init (2/55); obl_lerp_orthogonal (2/143) ...
- **AbsInt per-kind step obligations `obl_*_step`** (15 members). Change-order tracking; all NO; callee estimate sum 945 lines.
  obl_identity_step (2/14); obl_reshape_step (2/17); obl_scale_step (2/41); obl_linear_step_outer (2/188); obl_linear_step_unchanged_input (2/52); obl_expand_step (2/16); obl_keymask_step (2/50); obl_rope_step (2/76); obl_spatial_transform_step (2/45); obl_zero_step (2/23); obl_concat_step (2/179); obl_gain_step (2/76); obl_lerp_step (2/9); obl_lerp_det_step (2/18) ...
- **AbsInt witnesses `absint_*witness*`** (10 members). Non-vacuity witnesses for the init/step theorems; S1/NO.
  absint_witness (2/37); absint_step_witness (2/47); absint_step_witness_aligned (2/16); absint_step_witness_hidden (2/22); absint_step_witness_chain (2/24); absint_reduce_witness (2/49); absint_witness_mlp2 (2/41); absint_witness_catnorm (2/49); absint_witness_attn_prefix (2/28); absint_witness_parallel (2/58)
- **One schema, "second moment of a linear combination of pairwise-uncorrelated terms" (E ms of an orthogonal sum)** (16 members). The densest family for the calculus: a single degree-2 expansion (WICK) re-proved in Sums, StepConstants, Routing and ~9 AbsInt kinds. Per-member lines are tiny in AbsInt (wrapper) because they cite shared `AbsInt/Moments` lemmas; the bespoke ones are Sums (7+55+24 identity lines) and Routing `route_forward` (28).
  sum_of_mean_plus_noise (7/31); equicorrelated_sum (55/41); centred_mean_square (24/82); route_forward (28/21); softmax_backward_second_moment (3/39); sink_softmax_backward_second_moment (9/48); obl_position_reduce_orthogonal (2/38); obl_add_orthogonal (2/65); obl_offset_centered (2/54); obl_bias_random_init (2/55); obl_lerp_orthogonal (2/143); obl_linear_fresh_gaussian (2/3); obl_grouped_fresh_gaussian (2/5); obl_grouped_batched (2/65) ...
- **Fourth-moment / chi-square block** (7 members). Independent-atom or Gaussian degree-4/8 expansions: same procedure (WICK), different proofs written per claim.
  weighted_sum_fourth_moment (3/37); transpose_reuse_action (56/158); adam_sde_denominator_second_moment (13/31); adam_sde_denominator_fourth_moment (19/29); adam_sde_denominator_window (27/60); first_layer_rate (2/8); readout_coherence (3/79)
- **Gaussian half-line / sign constants** (6 members). sqrt(2/pi) (SIGN_MEAN) and E relu^2 = 1/2 re-derived per claim.
  step_gaussian_atoms (13/43); step_gain_gaussian (3/42); step_function_space_sign (3/63); step_norm_mean (4/68); relu_shift_tail_lower (2/39); netsor_relu_two_matrix_witness (3/39)
- **Cauchy-Schwarz / Jensen / Minkowski / Kantorovich schemas** (14 members). DISTFREE-SOS schema family.
  depth_cone (10/21); obl_add_dominant (2/43); obl_mul_fourth_moment (2/14); obl_attend_coherent (2/48); obl_depth_read_convex (2/11); obl_pool_fixed_any (2/14); obl_contract_self_diagonal (2/30); obl_act_offset (2/14); obl_lerp_deterministic (2/96); transpose_reuse_upper (1/50); rms_window (4/52); mse_window (3/45); mse_window_interval (3/31); routed_count_bounds (1/95)
- **Sign-symmetric / exchangeable-law zero-moment claims (need a reflection rule outside the seven procedures)** (6 members). D1/PART/none: the same measure-preserving-flip argument six times (this is the most visible missing procedure in the census).
  reflection_odd_cross_zero (2/23); slice_flip_zero_cross_moment (2/30); rope_pair_zero_cross_moment (19/206); adam_sde_centring (20/62); adam_sde_cross_covariance (44/79); cross_entropy_exchangeable_gradient (4/105)
- **Per-activation instances of one generic theorem** (9 members). `smooth_readout_bracket_{gelu,silu}`: 4-line `exact Coefficients.smoothReadoutBracket_prod_lower ...` each (`Generated/CoefficientReadoutBrackets.lean:8-11` and `:14-17`) over one 18-line generic theorem (`Proofs/Coefficients/ShiftBracket.lean:278-295`); each further activation costs a Python instance, not a proof. The NormAdam/MLP rows are hypothesis-checking instances (P1, NO).
  smooth_readout_bracket_gelu (4/43); smooth_readout_bracket_silu (4/53); norm_mlp_adam_tanh_logistic (4/22); norm_mlp_adam_sigmoid_logistic (4/27); norm_mlp_adam_relu_logistic (3/22); norm_mlp_adam_tanh_eps0 (3/24); netsor_mlp_tanh_logistic (3/37); netsor_mlp_tanh_logistic_as (2/4); netsor_mlp_tanh_logistic_univ (2/24)
- **Same program theorem re-stated per setting (Gaussian, a.s./rate, universality, Muon, normalised Adam)** (10 members). A1/NO; 1-6 line wrappers over `Proofs/Programs/` (103556 lines, shared). Outside the calculus but they are 124 of 355 claims.
  netsor_general_master_theorem (3/40); netsor_general_master_as (2/5); netsor_general_master_univ (2/5); netsor_moment_master_rate (2/17); netsor_mlp_t_steps (3/43); netsor_mlp_t_steps_as (2/11); netsor_mlp_t_steps_executed (5/44); netsor_mlp_t_steps_executed_as (2/5); muon_mlp_t_steps_limit (3/24); norm_mlp_adam_t_steps_limit (4/30)
- **AdamSde e-free / EMA variants of one SDE statement** (8 members). Same ratio-expectation bound re-proved under successively weaker hypotheses (rows, EMA windows, e-free); all NO; identity lines 19-63 each, the longest bespoke Lean in the slice (adam_sde_integrated_covariance_efree 63).
  adam_sde_linear_response (10/68); adam_sde_linear_response_uniform (28/149); adam_sde_linear_response_efree (19/113); adam_sde_ema_linear_response (21/159); adam_sde_ema_linear_response_efree (36/98); adam_sde_integrated_covariance (28/186); adam_sde_integrated_covariance_efree (63/220); adam_sde_ema_integrated_covariance_efree (28/188)

### Bespoke-proof outliers (identity-theorem lines, measured)

adam_sde_integrated_covariance_efree 63 (G2/NO); transpose_reuse_action 56 (D1/YES); equicorrelated_sum 55 (D1/YES); stream_mean_retention 53 (P1/NO); sgd_step_two_layer 50 (P1/NO); sgd_step_correlation 49 (D1/PART); adam_sde_cross_covariance 44 (D1/PART); attained_damping_floor 41 (P1/NO); act_softplus_forward 37 (P1/NO); adam_sde_ema_linear_response_efree 36 (G2/NO).

Of the ten longest identity proofs, only `transpose_reuse_action` (YES), `equicorrelated_sum` (YES), `sgd_step_correlation` (PART) are inside the calculus; the rest are NO (P1/D1-event/G2-ratio). A calculus that decides the YES+PART set would delete about 623 identity lines plus the helper lemmas they call (not attributed here).

## 6. Verification

Counts below are the output of the commands run at the end (see report).
