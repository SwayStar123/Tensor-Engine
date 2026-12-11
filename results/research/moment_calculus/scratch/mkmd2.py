import json, collections
R=json.load(open('results/research/moment_calculus/scratch/census2_rows.json'))
A=json.load(open('results/research/moment_calculus/scratch/area2.json'))
KORDER=['G1','G2','G3','G4','G5','N1','D1','P1','A1','R1','S1','X1']
out=[]
w=out.append
w("# Moment-calculus census 2 (slice2: 355 claims)\n")
w("Census worker output. Source: `results/research/moment_calculus/slice2.json` (355 claims, master c2b094b). Classification is by hand (each claim's `lean` and `statement` read; the index is `scratch/cls2.py`); proof spans and line counts are measured by `scratch/spans2.py`, `scratch/build2.py`. Nothing in the repo outside `results/research/moment_calculus/` was touched; no Lean was built.\n")
w("## 0. Conventions (read first)\n")
w("""- **KIND** is the TAXONOMY primary kind; secondary kinds are in the TSV. **MD** = MOMENT_DECIDABLE (YES / PART / NO) exactly as defined in TAXONOMY.md. **PROC** = smallest procedure for the decidable part.
- **PROC conventions (my reading of the fixed list).** WICK: exact polynomial-moment equalities, Gaussian (Isserlis) or, for degree <= 4, any law given its stated moments/independence (covariance and independent-atom expansion; this is the same expansion engine with atoms carrying declared 2nd/4th moments). DISTFREE-SOS: Cauchy-Schwarz / Jensen / Minkowski / Kantorovich / Chebyshev-type schemas. `none` for PART claims means the decidable conjunct needs a rule outside the seven (a symmetry-reflection rule for sign-symmetric / exchangeable laws, or a law-domain normaliser for Gaussian linear maps).
- **Pointwise (P1) claims are MD=NO** even when they are real algebra: they contain no expectation. POINTWISE-RCF is recorded only for the 3 fixed-variable real-algebra claims (66, 67, 331); finite sums of symbolic length (Cauchy-Schwarz over `Fin k`, recurrences) are not RCF-decidable and get `none`.
- **S1 (AbsInt obligations)**: PART where the Lean-quantified content has an exact second-moment identity or a moment inequality behind a certificate (E ms of orthogonal sums, Minkowski, Cauchy-Schwarz); but every such obligation is stated beyond N0 along a growing ray with constants hi/lo, so the uniformity half is not decided by moment calculus (compute_not_prove (U)). PART there is therefore an upper bound on what the calculus gives.
- **A1 (limits/rates) is MD=NO throughout.** A moment calculus can supply the finite-width ingredient (e.g. `first_layer_rate`, YES) but never the statement.
- `gaussian_stein` (PART) and `gaussian_regression` (PART) are *schemas over arbitrary f / g*: STEIN is the rule they justify, not a decision of them.
- Proof cost columns are **estimates by line count**: `identity_thm_lines` = lines of the `<name>_identity_holds` declaration (from its `theorem` line to the line before the next top-level declaration; measured by `scratch/spans2.py`); `direct_callee_lines_est` = summed lines of the unique-named theorems/lemmas its body mentions directly, one level only (ESTIMATE, may double count or miss tactic-level `exact?` calls). Shared helpers are NOT attributed, per instructions.
""")
# kind table
w("## 1. Per-KIND table (primary kind)\n")
w("| KIND | claims | MD YES | MD PART | MD NO | PROCEDURE counts (all claims of the kind) |")
w("|---|---:|---:|---:|---:|---|")
tot=collections.Counter()
for k in KORDER:
    rs=[r for r in R if r['kind']==k]
    if not rs: continue
    pc=collections.Counter(r['proc'] for r in rs)
    s=', '.join(f"{p} {n}" for p,n in sorted(pc.items(),key=lambda x:(x[0]=='none',-x[1])))
    c=collections.Counter(r['md'] for r in rs)
    w(f"| {k} | {len(rs)} | {c['YES']} | {c['PART']} | {c['NO']} | {s} |")
    tot['n']+=len(rs); 
    for m in('YES','PART','NO'): tot[m]+=c[m]
w(f"| **all** | **{tot['n']}** | **{tot['YES']}** | **{tot['PART']}** | **{tot['NO']}** | " + ', '.join(f"{p} {n}" for p,n in sorted(collections.Counter(r['proc'] for r in R).items(),key=lambda x:(x[0]=='none',-x[1]))) + " |")
w("")
w("Kind names: G1 POLY-GAUSS, G2 NONLIN-GAUSS, G3 PAIR-GAUSS, G4 STEIN, G5 GAUSS-STRUCT, N1 NUMERIC, D1 DIST-FREE, P1 POINTWISE, A1 ASYMPTOTIC, R1 RECURSION, S1 META, X1 OTHER (X1 = one claim: `coef_algebraic_analytic`, real-analyticity of coefficient expressions). No claim in this slice is PAIR-GAUSS-pure beyond 2 (`step_function_space_sign`, `step_function_space_coherent`).\n")
ys=[r for r in R if r['md']=='YES']; pt=[r for r in R if r['md']=='PART']
w(f"**Headline.** {len(ys)} YES + {len(pt)} PART of 355 ({100*len(ys)/355:.1f}% / {100*len(pt)/355:.1f}%). 124 A1 + 83 S1 + 54 P1 + 11 R1 + 11 G5 + 5 N1 + 1 X1 = 289 claims are outside a moment calculus by kind. The calculus-relevant mass is G1-G4 + D1 = {sum(1 for r in R if r['kind'] in ('G1','G2','G3','G4','D1'))} claims. Procedure mass among YES+PART (excluding `none`): " + ', '.join(f"{p} {n}" for p,n in collections.Counter(r['proc'] for r in R if r['md']!='NO' and r['proc']!='none').most_common()) + f"; `none` on PART: {sum(1 for r in R if r['md']=='PART' and r['proc']=='none')}.\n")
# area table
w("## 2. Per-area table\n")
w("`py` = lines of `tensor_engine/claims/<module>.py` (`wc -l`). `proof` = `wc -l` of `formal/TensorEngine/Proofs/<proof_module>.lean` + `Proofs/<proof_module>/**/*.lean` (proof module from `claims.proof_module`). For wrapper areas the real machinery lives elsewhere (last column). `ident` = sum of identity-theorem lines over the area's claims in this slice (ESTIMATE of bespoke proof, see §0). Areas split across slices are only partly in slice2 (the proof/py totals are for the whole area).\n")
mach={'Programs':'Proofs/Programs/ 103556 (shared: Programs, ProgramsAS, MuonLimit, Universality, NormAdam, StableDegree, Rates*, AdamSde*)',
'MuonLimit':'Proofs/Programs/Muon/ 3707','Universality':'Proofs/Programs/Univ/ 12344','VardimStretched':'Proofs/VardimRate/ 10403',
'AbsInt':'formal/TensorEngine/AbsInt/ 18055 (+ Proofs/AbsInt/ if any)','ProgramsAS':'Proofs/Programs/Rate/ etc. (inside Programs/ above)','TPRMT':'Proofs/TPCor/ 17164 (module TPCor.RMT)'}
w("| area | claims | dominant kinds | py lines | proof lines | ident lines (est) | YES | PART | YES+PART | machinery elsewhere (measured) |")
w("|---|---:|---|---:|---:|---:|---:|---:|---:|---|")
for a in A:
    dk=', '.join(f"{k} {n}" for k,n in a['kinds'])
    w(f"| {a['area']} | {a['n']} | {dk} | {a['py']} | {a['proof']} | {a['ident']} | {a['yes']} | {a['part']} | {a['yes']+a['part']} | {mach.get(a['area'],'')} |")
w(f"| **total (slice2)** | **{sum(a['n'] for a in A)}** | | {sum(a['py'] for a in A)} | | {sum(a['ident'] for a in A)} | {sum(a['yes'] for a in A)} | {sum(a['part'] for a in A)} | {sum(a['yes']+a['part'] for a in A)} | |")
w("")
yp=collections.Counter()
for r in R:
    if r['md']!='NO': yp[r['area']]+=1
w("Areas holding YES+PART: " + ', '.join(f"{a} {n}" for a,n in yp.most_common()) + ".\n")
w("Proof-cost reading (estimate): the identity theorem is a 1-3 line wrapper for 276 of 355 claims (`identity_thm_lines` <= 5), because the proof sits in shared helper modules; total identity lines in slice2 = " + str(sum(r['n'] for r in R)) + f" (median 3, max 63). Of that, YES+PART claims account for {sum(r['n'] for r in R if r['md']!='NO')} lines; the same claims' one-level callees sum to ~{sum(r['callee'] for r in R if r['md']!='NO')} lines (ESTIMATE). The cheap-to-replace area proof mass is therefore Sums 167, Steps 316, StepConstants 1542, Routing 994 (whole-area totals), plus the AdamSde variance block; the big files (Programs 103k, TPRMT 8k + TPCor 17k, AbsInt 18k, VardimRate 10k) hold claims a moment calculus does not touch.\n")
w("## 3. TSV\n")
w("`results/research/moment_calculus/census2.tsv`: name, area, KIND, secondary_kinds, MOMENT_DECIDABLE, PROCEDURE, proof_file:line_span (relative to `formal/TensorEngine/`), one_line_reason (<=15 words), identity_thm_lines, direct_callee_lines_est, other_proof_theorems (the `_scaling_holds` / fact theorems of the claim, with spans).\n")
open('results/research/moment_calculus/scratch/part1.md','w').write('\n'.join(out))
print('ok')

# ---------------- part 2
out=[]; w=out.append
byname={r['name']:r for r in R}
def L(n): r=byname[n]; return f"{r['name']} ({r['n']}/{r['callee']})"
w("## 4. Representative YES claims and hard NO cases\n")
w("### 4a. Ten representative YES claims (Lean statement quoted from `formal/TensorEngine/Generated/<Area>.lean`; QUOTED)\n")
w("Notation: `(a/b)` = identity-theorem lines / direct-callee lines (ESTIMATE, §0).\n")
Y=[
('sum_of_mean_plus_noise','Sums',13,'WICK','Second moment of a sum of pairwise-uncorrelated terms. Lean: `∀ K m s ξ, (∀ j, MemLp (ξ j) 2) → (∀ i j, i ≠ j → ∫ ξ i * ξ j = 0) → (∀ j, ∫ ξ j = 0) → (∀ j, ∫ (ξ j)^2 = s^2) → ∫ (Ops.sumFin K fun j => m + ξ j)^2 = K^2 m^2 + K s^2`. Degree-2 expansion in the stated covariances.'),
('transpose_reuse_action','Steps',31,'WICK','Exact moments of z = k^2 W W^T dy for independent entries (`iIndepFun`, `∫ W^2 = s^2`, `∫ W^4 = μ4`): `∑ i, ∫ (Ops.linear k W (Ops.linearT k W dy) i)^2 = k^4 * (m * (((m + p - 2) * s^4 + μ4) * ∑ dy^2))`. Degree-4 expansion over independent atoms with declared moments (the Lean proof is the 56-line identity plus helpers).'),
('weighted_sum_fourth_moment','StepConstants',115,'WICK','`iIndepFun v → (∀ k, ∫ v = 0) → (∀ k, ∫ v^2 = 1) → (∀ k, ∫ v^4 = κ) → ∫ (∑ k, c k * v k)^4 = 3 * (∑ c^2)^2 + (κ - 3) * ∑ c^4`.'),
('adam_sde_denominator_fourth_moment','AdamSde',98,'WICK','Weighted noncentral chi-square, V = ∑ c (r + ξ)^2, ξ iid N(0,1), ∑ c = 1: `∫ (V - (1 + r^2))^4 = 48 (1 + 4 r^2) ∑ c^4 + 12 (1 + 2 r^2)^2 (∑ c^2)^2 ∧ ∫ (V/(1+r^2) - 1)^4 ≤ 48 ∑ c^4 + 12 (∑ c^2)^2`. Isserlis at degree 8 with a shift; the second conjunct is a pointwise comparison of two explicit closed forms.'),
('step_gaussian_atoms','StepConstants',14,'HALFLINE','`∫ |z| ∂(gaussianReal 0 v) = √(2/π) √v ∧ ∫ z^2 = v ∧ ∫ z * sign z = √(2/π) √v ∧ ∀ᵐ z, sign z ^ 2 = 1` (Gaussian half-line moment table; the constant is the engine\'s `SIGN_MEAN`).'),
('relu_shift_tail_lower','Coefficients',77,'HALFLINE','`∀ v L, 0 < v → 0 ≤ L → L * (1 - cdf (gaussianReal 0 1) (L / √v)) ≤ ∫ a, min L (max a 0) ∂(gaussianReal 0 v.toNNReal)`. Truncated Gaussian moment against the cdf: both sides are closed forms in erf.'),
('step_function_space_sign','StepConstants',60,'PAIRKERNEL','`∫ ∑ i, (σ Z i v) * sign (∑ w, l w * (σ Z i w)) = m * (√(2/π) σ l v / √(∑ l^2)) ∧ ∫ (that sum)^2 = m (m - 1) ((2/π) σ^2 l v^2 / ∑ l^2) + m σ^2`. E[z sign(w)] and E[sign sign] for correlated standard Gaussians (orthant/arcsine kernel; independence over i gives the m(m-1) cross term). The Lean text carries the placeholder `{k_sign_mean}` resolved at generation to `√(2/π)`.'),
('step_norm_mean','StepConstants',75,'QUAD','`... (0 < K → ∫ √(∑ u, (σ Z u)^2) = |σ| * (√2 * Γ((K+1)/2) / Γ(K/2)))` plus the Jensen upper bound `≤ |σ| √K` and the lower bound `|σ| K/√(K+2) ≤ ∫ ...`. The equality is the chi mean; QUAD here means certified Gamma-ratio enclosure (a closed form, not a Gaussian quadrature proper).'),
('depth_cone','Capture',109,'DISTFREE-SOS','Weighted Kantorovich: `0 < a → a ≤ b → (∀ i, 0 ≤ w i) → (∀ i, a ≤ lam i ∧ lam i ≤ b) → 4 a b (∑ w) (∑ w lam^2) ≤ (a + b)^2 (∑ w lam)^2`. This is a moment inequality for the discrete law with weights w on [a, b] (E 1 * E X^2 against (E X)^2); a fixed inequality schema over moments, valid for arbitrary laws.'),
('first_layer_rate','Rates',156,'WICK','`∫⁻ z, ofReal ((meanSquare n (pre d0 n σ φ x 0 z) - kernel σ φ (meanSquare d0 x) 0)^2) ∂(law d0 n 1) ≤ ofReal ((2 * kernel ... 0 ^ 2) / n)`. Variance of the mean square of n iid N(0, q) coordinates, exactly 2 q^2 / n (chi-square variance, Wick); the n^-1/2 rate of the init limit starts here.'),
]
for n,ar,ln,pr,txt in Y:
    r=byname[n]
    w(f"{Y.index((n,ar,ln,pr,txt))+1}. **{n}** (`formal/TensorEngine/Generated/{ar}.lean:{ln}`; kind {r['kind']}; proc **{pr}**; identity theorem `{r['file']}:{r['a']}-{r['b']}`, {r['n']}/{r['callee']} lines). {txt}")
w("")
w("The other 10 YES: equicorrelated_sum, centred_mean_square, transpose_reuse_mixed, route_forward, routed_effective_positions, step_gain_gaussian, softmax_backward_second_moment, sink_softmax_backward_second_moment, readout_coherence, adam_sde_denominator_second_moment (all WICK or HALFLINE; same shapes). One-line proofs elsewhere: `transpose_reuse_mixed_identity_holds` is a 1-line wrapper of a helper theorem.\n")
w("### 4b. Five hard NO cases in Gaussian-looking territory\n")
H=[
('adam_sde_susceptibility_bounds','AdamSde',76,'`J = ∑ k, a k * ∫ ξ k ^ 2 / (√(∑ l, c l * ξ l ^ 2) + e)` with the bounds `∑ a/(√(1+2c)+e) ≤ J ≤ 1/e ∧ |J - 1/(1+e)| ≤ √6 √(∑ c^2) / (e (1+e)) ∧ (c k = 0 → a k = 0) → J ≤ √(2/π) ∑ a/√c`. The integrand is a ratio with the square root of a random quadratic form: no Wick/half-line closed form for J; each bound is a Jensen / AM-GM / E ξ^4 = 3 argument, uniformly in n, rows and e. CONJECTURE: a calculus with a Jensen-on-ratio schema plus Wick could certify the three bounds one by one, but the statement is not an equality of known-form expectations, so MD=NO.'),
('adam_sde_linear_response','AdamSde',63,'`∀ r, |∫ u r - J r| ≤ (1 + 2 √(∑ a^2/c)) / e^2 * r^2` for the same ratio u. Needs a pathwise second-derivative bound and Taylor with remainder in r, then expectation; uniform over all r, n, a, c, e. A pointwise-analysis step, not a moment evaluation.'),
('adam_sde_neg_moment','AdamSde',179,'`2p < m ≤ #{k | cs ≤ c k} → Integrable (1/V^p) ∧ ∫ 1/V^p ≤ 1 / ∏ j<p, ((m - 2p + 2j) cs)` for V = ∑ c (r + ξ)^2. A negative moment of a weighted NONCENTRAL chi-square: needs the Laplace-transform representation 1/V^p = ∫ λ^{p-1} e^{-λV} dλ/(p-1)! (the proof is Tonelli plus completing the square plus a double Gamma integral). The given evaluator tiers include Laplace for ratios, but it is outside the seven procedures here; and the claim is an upper bound with uniform weights, not a point evaluation.'),
('transpose_reuse_spectral','Steps',136,'`volume {ω | ¬ ∀ u, ∑ i, (∑ j, W i j ω * u j)^2 ≤ 64 (m + p) ∑ u^2} ≤ ofReal ((9 e^-8)^(m+p))`: a probability of a for-all-u event for an iid N(0,1) matrix (1/4-nets, Gaussian tail, union bound). Probability of a uniform event over an uncountable family is not an expectation of an explicit function; also exponential in the growing dimension.'),
('gaussian_lipschitz_concentration','VardimStretched',16,'`LipschitzWith K f → stdGaussian E {x | u ≤ |f x - ∫ f|} ≤ 2 exp(-2 u^2/(π^2 K^2))` for EVERY K-Lipschitz f on any finite-dimensional inner-product space. Gaussian-measure statement, but f is arbitrary (no explicit function for any procedure to evaluate) and the conclusion is a tail, not a moment.'),
]
for k,(n,ar,ln,txt) in enumerate(H,1):
    r=byname[n]
    w(f"{k}. **{n}** (`Generated/{ar}.lean:{ln}`; kind {r['kind']}; MD=NO). {txt}")
w("")
w("Near misses worth knowing (PART, not NO): `smooth_readout_bracket_gelu` / `_silu` (`Generated/Coefficients.lean:143`, `:151`): `∀ c, ∀ σ τ : NNReal, k_lower ≤ ∫ p : ℝ × ℝ, geluVjp 1 p.1 * geluVjp 1 (p.1 - c * geluVjp 1 p.1 * p.2) ∂(gaussianReal 0 σ).prod (gaussianReal 0 τ)`: a 2D Gaussian integral of an explicit function, but the lower bound is uniform over all real c and variances, so QUAD can decide a box, not the claim (compute_not_prove (U)). Likewise `fixed_norm_output_lower` (needs a Gaussian small-ball bound for one coordinate while the others are arbitrary).\n")
w("## 5. Recurring patterns (families of near-identical claims)\n")
w("Per-member lines are `identity_thm_lines / direct_callee_lines_est` from the TSV (ESTIMATE; helpers not attributed).\n")
def fam(title,names,note=''):
    w(f"- **{title}** ({len(names)} members). {note}")
    w("  " + '; '.join(L(n) for n in names[:14]) + (' ...' if len(names)>14 else ''))
ab=[r['name'] for r in R if r['area']=='AbsInt' and r['name'].startswith('obl_') and 'step' not in r['name']]
abs_=[r['name'] for r in R if r['area']=='AbsInt' and r['name'].startswith('obl_') and 'step' in r['name']]
abw=[r['name'] for r in R if r['area']=='AbsInt' and 'witness' in r['name']]
fam('AbsInt per-kind init obligations `obl_*`',ab,f"One schema per primitive kind: op hypotheses + laws -> exponent + constants (hi, lo, N0). 2-3 line wrappers of `AbsInt.obl_*`; directory `formal/TensorEngine/AbsInt/` is 18055 lines. {sum(1 for n in ab if byname[n]['md']=='PART')} are PART (an exact E ms identity or a Cauchy-Schwarz/Minkowski step is behind the certificate), the rest are layout/zero/identity bookkeeping. Callee estimate sum {sum(byname[n]['callee'] for n in ab)} lines.")
fam('AbsInt per-kind step obligations `obl_*_step`',abs_,f"Change-order tracking; all NO; callee estimate sum {sum(byname[n]['callee'] for n in abs_)} lines.")
fam('AbsInt witnesses `absint_*witness*`',abw,'Non-vacuity witnesses for the init/step theorems; S1/NO.')
sec2=['sum_of_mean_plus_noise','equicorrelated_sum','centred_mean_square','route_forward','softmax_backward_second_moment','sink_softmax_backward_second_moment','obl_position_reduce_orthogonal','obl_add_orthogonal','obl_offset_centered','obl_bias_random_init','obl_lerp_orthogonal','obl_linear_fresh_gaussian','obl_grouped_fresh_gaussian','obl_grouped_batched','obl_shortconv_random_taps','transpose_reuse_mixed']
fam('One schema, "second moment of a linear combination of pairwise-uncorrelated terms" (E ms of an orthogonal sum)',sec2,'The densest family for the calculus: a single degree-2 expansion (WICK) re-proved in Sums, StepConstants, Routing and ~9 AbsInt kinds. Per-member lines are tiny in AbsInt (wrapper) because they cite shared `AbsInt/Moments` lemmas; the bespoke ones are Sums (7+55+24 identity lines) and Routing `route_forward` (28).')
fam('Fourth-moment / chi-square block',['weighted_sum_fourth_moment','transpose_reuse_action','adam_sde_denominator_second_moment','adam_sde_denominator_fourth_moment','adam_sde_denominator_window','first_layer_rate','readout_coherence'],'Independent-atom or Gaussian degree-4/8 expansions: same procedure (WICK), different proofs written per claim.')
fam('Gaussian half-line / sign constants',['step_gaussian_atoms','step_gain_gaussian','step_function_space_sign','step_norm_mean','relu_shift_tail_lower','netsor_relu_two_matrix_witness'],'sqrt(2/pi) (SIGN_MEAN) and E relu^2 = 1/2 re-derived per claim.')
fam('Cauchy-Schwarz / Jensen / Minkowski / Kantorovich schemas',['depth_cone','obl_add_dominant','obl_mul_fourth_moment','obl_attend_coherent','obl_depth_read_convex','obl_pool_fixed_any','obl_contract_self_diagonal','obl_act_offset','obl_lerp_deterministic','transpose_reuse_upper','rms_window','mse_window','mse_window_interval','routed_count_bounds'],'DISTFREE-SOS schema family.')
fam('Sign-symmetric / exchangeable-law zero-moment claims (need a reflection rule outside the seven procedures)',['reflection_odd_cross_zero','slice_flip_zero_cross_moment','rope_pair_zero_cross_moment','adam_sde_centring','adam_sde_cross_covariance','cross_entropy_exchangeable_gradient'],'D1/PART/none: the same measure-preserving-flip argument six times (this is the most visible missing procedure in the census).')
fam('Per-activation instances of one generic theorem',['smooth_readout_bracket_gelu','smooth_readout_bracket_silu','norm_mlp_adam_tanh_logistic','norm_mlp_adam_sigmoid_logistic','norm_mlp_adam_relu_logistic','norm_mlp_adam_tanh_eps0','netsor_mlp_tanh_logistic','netsor_mlp_tanh_logistic_as','netsor_mlp_tanh_logistic_univ'],'`smooth_readout_bracket_{gelu,silu}`: 4-line `exact Coefficients.smoothReadoutBracket_prod_lower ...` each (`Generated/CoefficientReadoutBrackets.lean:8-11` and `:14-17`) over one 18-line generic theorem (`Proofs/Coefficients/ShiftBracket.lean:278-295`); each further activation costs a Python instance, not a proof. The NormAdam/MLP rows are hypothesis-checking instances (P1, NO).')
fam('Same program theorem re-stated per setting (Gaussian, a.s./rate, universality, Muon, normalised Adam)',['netsor_general_master_theorem','netsor_general_master_as','netsor_general_master_univ','netsor_moment_master_rate','netsor_mlp_t_steps','netsor_mlp_t_steps_as','netsor_mlp_t_steps_executed','netsor_mlp_t_steps_executed_as','muon_mlp_t_steps_limit','norm_mlp_adam_t_steps_limit'],'A1/NO; 1-6 line wrappers over `Proofs/Programs/` (103556 lines, shared). Outside the calculus but they are 124 of 355 claims.')
fam('AdamSde e-free / EMA variants of one SDE statement',['adam_sde_linear_response','adam_sde_linear_response_uniform','adam_sde_linear_response_efree','adam_sde_ema_linear_response','adam_sde_ema_linear_response_efree','adam_sde_integrated_covariance','adam_sde_integrated_covariance_efree','adam_sde_ema_integrated_covariance_efree'],'Same ratio-expectation bound re-proved under successively weaker hypotheses (rows, EMA windows, e-free); all NO; identity lines 19-63 each, the longest bespoke Lean in the slice (adam_sde_integrated_covariance_efree 63).')
w("")
w("### Bespoke-proof outliers (identity-theorem lines, measured)\n")
top=sorted(R,key=lambda r:-r['n'])[:10]
w('; '.join(f"{r['name']} {r['n']} ({r['kind']}/{r['md']})" for r in top)+'.\n')
w("Of the ten longest identity proofs, only `transpose_reuse_action` (YES), `equicorrelated_sum` (YES), `sgd_step_correlation` (PART) are inside the calculus; the rest are NO (P1/D1-event/G2-ratio). A calculus that decides the YES+PART set would delete about "+str(sum(r['n'] for r in R if r['md']!='NO'))+" identity lines plus the helper lemmas they call (not attributed here).\n")
w("## 6. Verification\n")
w("Counts below are the output of the commands run at the end (see report).\n")
open('results/research/moment_calculus/scratch/part2.md','w').write('\n'.join(out))
