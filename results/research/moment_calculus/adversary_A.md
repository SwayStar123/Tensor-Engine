# Adversary report on design A (exact symbolic moment decider)

Labels: QUOTED (path:line), PROVED (argument checked by hand, not Lean), MEASURED (command), CONJECTURE.
Repo master c2b094b. Nothing run beyond grep/wc/python over claims.json and the Lean/Python sources.

## Verdict
The math of W1, W2, W3, W5 is right, and W4/W6 values are right (redone by hand). The design does not deliver its win. It is an
equality decider for homogeneous piecewise-polynomial / exp-affine / orthant integrands, about 6 claims fully and 4 partly.
Its `≤` decider does not decide any `≤` claim in the worked set. One soundness hole (v=0, negative exponents) is real. The size
estimate (1.4k core + 5k proof) buys ~150-250 deletable proof lines. Several deletions would break other users.

## Breaks (severity, evidence, fix)

1. FATAL (value). The claimed coverage is 2-4x too high, and `consts` is over-attributed.
   MEASURED (python over claims.json, regex `∫[^∂]*∂\(?(ProbabilityTheory\.)?gaussianReal`): 33 claims have a Gaussian integral; 13 of
   them have no Ω / IndepFun / MemLp / Measure.pi / prod / weightLaw / Programs. / Limits. / Filter.Tendsto (design says 16; its pattern
   is too narrow and misses `shift_gaussian_moments`, whose measure is `gaussianReal 0 (τ ^ 2)`). The 13 are: act_relu_forward,
   act_abs_forward, act_leaky_relu_forward, act_gaussian_moments, act_relu6_lower, act_sin_lower, act_abs_mean,
   act_gaussian_brackets, relu_shift_tail_lower, step_gaussian_atoms, shift_gaussian_moments, shift_expectation_nonvacuity,
   tp4b_resonant_slopes_can_agree.
   Outcome by hand against the Generated text:
   - decided by equality, as stated: act_relu_forward (2nd conjunct only; the homogeneity conjunct is pointwise, not a moment),
     act_abs_forward, act_leaky_relu_forward (conjunct 2 only; conjunct 3 is pointwise), shift_gaussian_moments, act_abs_mean (needs
     break 8), step_gaussian_atoms (3 of 4 conjuncts; the 4th is an a.e. predicate, break 9), act_homogeneous_mean conjunct 3 only.
   - equality part only: act_sin_lower (the `l v ≤ E + l²v²` and `E ≤ v` parts fail, break 3/5).
   - needs non-sign-pattern facts: relu_shift_tail_lower (break 3).
   - not decided: act_gaussian_moments (tanh/silu/gelu ≤ and one identity between two unevaluable integrals, E σ² = 1/4 + E tanh(z/2)²/4;
     Generated/Elementwise.lean:304-312), act_relu6_lower, act_gaussian_brackets (only `reluD` is closed form), shift_expectation_nonvacuity
     (∃ over F; Generated has no integrand to evaluate), tp4b_resonant_slopes_can_agree (limit statement).
   Honest count: 6-7 claims decided (partly), 3 with extra lemma schemas. Not "15-30".
   `consts`: 43 claims carry it (MEASURED, `x['consts']` non-empty). Closed-form Gaussian equalities among them: act_relu_forward,
   act_abs_forward, act_leaky_relu_forward (2 fields), act_abs_mean, and `relu_moment`/`relu_second_moment` only if the claim is
   Gaussian. The rest of the design's "~17" are not Gaussian equalities:
   - lower_coef 1/4 / upper_coef 1/2 of act_silu_lower, act_gelu_lower, act_gelu_tanh_lower, act_hardswish_lower are distribution-free bounds
     on any symmetric law (`μ.map (fun z => -z) = μ`, Generated/ActLower.lean:35-37, 159-180). They are bounds chosen by a pair argument,
     not values; an exact-value decider produces no 1/4.
   - mlp_init_forward's `{k_relu_second_moment}` is over arbitrary symmetric weight laws with s1, s2 (claim `lean`, composition module):
     relu pairing on a symmetric law, no Gaussian anywhere.
   - gaussian_layer_kurtosis's 3 is Isserlis over `Limits.weightLaw m d` for all d and all a: a symbolic-dimension linear form of Gaussians.
     Wick over n fixed atoms with symbolic Σ_ij does not state it; it needs "a·W ~ N(0,|a|²)" (rotation invariance), which is axis calculus.
   - act_tanh_lower min_coef, act_backward_lower tanh/sigmoid/silu coefs, activation_derivative_sups, Lipschitz tables are bounds or sups.
   Fix: restate the claim as "an equality decider for homogeneous / orthant / exp-affine integrands" and drop the 15-30 figure.

2. FATAL (soundness). R1 and the NF are unsound at v = 0 for homogeneity degree d ≤ 0.
   Design §4 W1: "v=0 handled by R1's Dirac pushforward, one sublemma". That is true only for d > 0 (f(0)=0). For d = 0 the rule
   `E f(√v ξ) = v^{0}·E f(ξ)` is false at v=0: `E 1(z>0)` is 1/2 for v>0 and 0 at v=0 (Ops.reluVjp 0 = 0; Ops.reluVjp def,
   Ops/Elementwise.lean:43 `if 0 < x then dy else 0`). The repo knows this: act_backward_lower says
   `∀ v : NNReal, v ≠ 0 → ∫ (Ops.reluVjp 1 z)^2 ∂gaussianReal 0 v = {k_relu_moment}` and tests/test_claims_act_lower.py:262-265 asserts
   "v = 0: relu'(0) = 0, the bracket is wrong".
   Same for the NF itself: monomial arithmetic with negative exponents (v^{-1/2}·v^{1/2} → 1, L²/v) is false at v=0 in ℝ (0⁻¹ = 0).
   relu_shift_tail_lower needs `0 < v` for exactly this (Generated/Coefficients.lean:77 statement `0 < v → 0 ≤ L → ...`).
   Fix: every Param carries a data flag (nonneg / positive); a monomial with a negative exponent in v is admissible only under `positive v`;
   R1 with d ≤ 0 is applicable only under it; a claim `∀ v : NNReal` whose NF needs it is refused (as the claim is false). The decider must
   take its hypotheses (`0 < v`, `v ≠ 0`, `0 ≤ L`, `|ρ| ≤ 1`, `τ ≠ 0`) as input data; the design never says how they are extracted from the Lean Prop.

3. MUST-FIX. "≤ by monomial sign pattern" decides no `≤` claim in the worked set, and is weaker than design §1.5 and W4 say.
   - W4 (relu_shift_tail_lower): RHS−LHS = √v·π^{-1/2}·(1 − exp(−L²/(2v)))/√2 (PROVED by hand: E min(L,max(a,0)) = E a·1(0<a<L) + L·P(a≥L),
     the L·P terms cancel, E a·1(0<a<L) = v(p(0) − p(L)) = √v(φ(0) − φ(L/√v))). That is a monomial with +1 and a monomial with −1. All-nonneg
     fails. Needs `exp(P) ≤ 1 when P ≤ 0`, an atom-bound fact, and the sign of P = −L²/(2v) as a Laurent monomial with even exponent.
     Design says "decidable by the NF positivity table"; that table is a new component (a bound per atom: exp ∈ (0,1] when exponent ≤ 0,
     Φ ∈ (0,1), φ ≤ 1/√(2π), arcsin ∈ [−π/2, π/2]) and the check is an LP over atom boxes, not a sign pattern.
   - W6 (act_sin_lower): `(1−e^{−2v})/2 + l²v² − lv ≥ 0` is two exp inequalities (break 5).
   - act_sin_lower upper `E sin² ≤ v`: (1−e^{−2v})/2 ≤ v needs e^{−x} ≥ 1−x: not a pattern either.
   - act_relu6_lower upper `E relu6² ≤ v/2`: E relu6² has Φ(6/√v), φ(6/√v) terms; the difference to v/2 is a mixed-sign polynomial in atoms
     whose sign is a monotonicity fact in v (design W7 admits it falls to quadrature; but the shipped proof is better, see 15).
   - Parameters with unknown sign (leaky slope s ∈ ℝ, ρ ∈ [−1,1] with arcsin ρ) give indefinite monomials.
   Fix: `≤` = interval/LP over a stated atom-bound table with Laurent-monomial sign from statement hypotheses; accept that it decides
   only claims whose difference is a positive combination of bounded atoms. Expect 1-2 claims (relu_shift_tail_lower), not "a class".

4. MUST-FIX. The NF ring in §1.4 is misdescribed; the decidable normal form is bigger.
   Needed by claims in the repo and absent from `Q[v^{1/2}, π^{-1/2}, arcsin ρ, √(1−ρ²), exp(Q·v), Φ-values]`:
   - exp arguments that are not Q·v: relu_shift_tail needs exp(−L²/(2v)) (L param, 1/v); sin W6 needs exp(−2lv). NF needs exp of a Laurent
     polynomial in the Params, with exp(P)·exp(P') = exp(P+P') (group-ring normalisation), otherwise exp(v)² ≠ exp(2v) syntactically.
   - radicals of rationals: `2·√(v/(2π))` (act_homogeneous_mean conj. 3, Generated/ActLower.lean:215) vs `√(2v/π)` (the design's W3 form) agree only after
     `2·2^{-1/2} = 2^{1/2}`; the coefficient field must carry √p for squarefree p (factoring in the kernel) or the NF is incomplete on the design's own
     W3. Also `2·√(2/π)·τ³` (shift_gaussian_moments).
   - radicals / rational functions of polynomials: `v/(1+3v)`, `1/√(1+2v)`, `1/√(1+4v)`, `1/(16√(1+v))` appear in act_tanh_lower and
     act_backward_lower (Generated/ActLower.lean:25-26, claim act_backward_lower). Not monomials. Those claims are bounds against E tanh², which has no NF anyway.
   - `Φ(argument)`: the argument is an NF (6/√v, L/√v), atoms equal iff arguments' NFs equal; Φ(−x) = 1 − Φ(x) must be normalised (claim `cdf (gaussianReal 0 1) (-x) = 1 - cdf ... x`
     is in act_gelu_exact, Generated/Elementwise.lean:25).
   Incompleteness (accepted by the design) also includes: arcsin(1/2)=π/6, arcsin 1 = π/2, Φ(0)=1/2 at numeric arguments, √(1−ρ²)² = 1−ρ². With ρ numeric these
   occur (the sign claim is stated for |ρ| ≤ 1 including ±1). MINOR as incompleteness, but the NF canonicalisation list must be written down.
   No transcendence assumption is needed for soundness of syntactic equality. Completeness claims must not be made.
   Fix: specify NF = Laurent-polynomial-with-rational-exponents ring over Q(√p) with exp/Φ/φ/arcsin atoms normalised by their argument NF and a rewrite list.

5. MUST-FIX. W6's inequality is mis-described.
   Claim (Generated/ActLower.lean:187-191): `l·1·v ≤ E sin² + l²·1·v²` for l ∈ [0,1], v : NNReal. E sin² = (1−e^{−2v})/2 is right. The proof needs
   e^{−2v} ≤ e^{−2lv} (monotone, uses l ≤ 1, v ≥ 0) then e^{−x} ≤ 1−x+x²/2 at x=2lv (Proofs/ActLower/Moments.lean:123 `exp_neg_le_quad`,
   :167 `gauss_sin_quad`). The design says "algebraic in x=2lv", which hides the first step and the atom exp(−2lv) (break 4). The identity half
   already has a 30-line proof (`gauss_sin_sq`, Moments.lean:131-160). The design lists R7 imaginary exponent as "new"; it is not needed (cos 2z via sin² identity already shipped).

6. MUST-FIX. R4 (Stein) as shipped does not apply to the piecewise integrands the calculus targets.
   `gaussian_stein` (Generated programs claim): hypotheses `∀ x, HasDerivAt f (f' x) x` and growth for f and f'. relu, abs, ind, min/max fail HasDerivAt at the kink.
   W4 says the truncated moment "is R4 Stein with F=ind": F = ind is not differentiable. Design table R3 "truncated moment (itself R4)" is false as a reduction.
   Fix: a Stein lemma for absolutely continuous f (or direct FTC on the density: E z·1(a<z<b) = v(p(a)−p(b))); counted as new lemma(s), plus Isserlis from it
   needs a symbolic-Σ multivariate version (shipped: `stdPi k` only, i.e. identity covariance).

7. MUST-FIX. `normalise_sound` is not "induction on t, one lemma per R-step".
   E[f·g] ≠ E[f]·E[g]; the normaliser is a symbolic integrator: it must first put the integrand in a canonical form (sum of polynomial × indicator cone × exp-affine), then
   integrate termwise from tables. For two correlated indicators the table needs the whole family E z1^a z2^b 1(z1>0,z2>0), not only P11
   (relu×relu is a=b=1; the arc-cosine row is not among the R3 rows). Three indicators have the arcsine-sum closed form; four or more (orthants of dim ≥ 4)
   have no elementary closed form: refuse. Price/Mehler for non-smooth f needs differentiation of E in ρ, not valid at |ρ|=1 where there is no density; the repo's
   Arcsine.lean does the |ρ| ≤ 1 case by polar integration (378 lines, lemma names arcsine_orthant_polar_integral etc., Arcsine.lean:173-243).
   CONJECTURE (not checked): a polar-coordinates "homogeneous pair kernel" rule (radial Γ-factor times an angular integral of a piecewise trig polynomial) is cheaper than
   Price+Hermite (Mathlib has `Polynomial.hermite` but, to my knowledge, no Hermite orthogonality/completeness for gaussianReal; CONJECTURE).
   The design's 1.4k/5k estimate is a guess; the one real precedent (sign arcsine: 378 proof lines for one row) says R3+R5 are the dominant cost.

8. MUST-FIX. act_abs_mean needs per-activation facts; this violates "no special cases" unless derived.
   W3 uses a reflection table with s(z)+s(−z)=1 and s ≥ 0 for σ and Φ. Those are two per-function rows. Deriving σ(z)+σ(−z)=1 from `1/(1+exp(−z))` needs a rational-function
   identity in t=e^z (t/(t+1) + 1/(1+t) = 1), which the Laurent NF of break 4 cannot normalise (needs polynomial gcd). So the table is a hook per activation family,
   the warning sign in CLAUDE.md ("a growing set of hooks for one family"). Also |z·s(z)| = |z|·s(z) needs s ≥ 0: another per-atom bound. The value is right (E|silu|=E|z|/2).
   Fix: either make "gate form z·s(z), s(z)+s(−z)=1, 0≤s≤1" an engine rule that the primitive supplies as a fact with its own certificate, or accept the table.

9. MUST-FIX. Side conditions the design waves through:
   - R6 symmetrise `E f(z) = E (f(z)+f(−z))/2` is false in Lean when f is not integrable (junk value 0) but f+f∘neg is integrable and nonzero. `Valid` must be proved for each summand,
     not the sum. Same for every split `E(f+g)=E f+E g` and `E(c f)`.
   - Pointwise-rule claims are almost-everywhere: sign(0)=0, `Real.sign` vs `2·ind(>0)−1` differ at 0 (null); relu²+relu(−z)²=z² is true pointwise but ind²=ind, ind(>0)·ind(<0)=0
     are used under an integral and must be stated a.e. or pointwise exact; at z=0 `Ops.leakyRelu s 0 = 0·s = 0` (Ops/ElementwiseVjp.lean:23) fine, `Ops.absAct` `if x<0 then -x else x` fine.
   - step_gaussian_atoms conjunct 4 is `∀ᵐ z, Real.sign z ^ 2 = 1` (v ≠ 0): an a.e. statement, not E[·].
   - sign_product_arcsine second conjunct is `(volume {ω | 0 < Z1 ω ∧ 0 < Y ω}).toReal`, a measure, with ρ ∈ [−1,1] including ±1 where (Z1,Y) has no density; Fn needs `ind` ↔ measure bridge and the orthant row for singular covariance (Arcsine.lean already does |ρ| ≤ 1, so keep the row as proved).
   - `Valid` via "the existing Grow analysis in Core/Gauss.lean:60-80": Grow is a numeric bound for parameters in a BOX (`Grow.ofBound`, `growOps box v`, Gauss.lean:55-120), not symbolic in v; Valid for unbounded symbolic v is a new predicate.

10. MUST-FIX. Statement-to-decider reflection is not "a thin tactic".
   `decide_eq_sound _ _` needs the term t; unifying `Fn.denote ?t env` with the claim's integrand is higher-order and not available to `refine`. The generator must emit t and the statement from one Fn term (Python-side Fn builders for every primitive),
   which rewrites how claims are authored: today `lean` is a hand-written Prop string with `{k_…}` placeholders (claims.json `lean`; e.g. step_gaussian_atoms, act_backward_lower). Python Fn builder for relu vs Lean `denote_relu` are two descriptions of one primitive, tied only by the generated proof failing. Not a soundness hole, but it is the real cost (a term DSL in Python + printer + the per-primitive denote lemmas) and is missing from §7's table.

11. MUST-FIX. Deletions (checked by grep; design marks them "not checked"). Most are other users' dependencies.
   - `gaussian_relu_sq` (Proofs/ElementwiseBasic.lean:267, 25 lines) is used by ~20 files: AbsInt/Kinds/Act.lean:333,341; AbsInt/StepWitnessHidden.lean:41; CLT/HomogeneousRelu.lean:43; DepthRay/InitLimit/ReluRow.lean:80; ResidualLimit/Relu.lean:21; Blocks/RectMLP.lean:143; RuleCheck/Link9.lean:80; TP4Class/Analytic/{FirstStep,Stability}.lean; Programs/NonSmooth/MlpInit.lean:56; Composition/Lemmas.lean; etc. It cannot be deleted; at best its body becomes `by decide_moment`, saving ~20 lines, and Generated/ResidualLimit.lean:25 cites it by name.
   - `ElementwiseClaims.lean:52-90` is imported by AbsInt/Kinds/Act.lean, AbsInt/Kinds/Shape.lean, Proofs/Elementwise.lean (also `Proofs/ActLower/Moments.lean:14`).
   - `Proofs/ActLower/Gaussian.lean` (513 lines): imported by 9 files (TP4Class/Analytic/Activation, Programs/NonSmooth/MlpInit, Gelu/Gaussian, DepthRay/ReluTail, Blocks/CDCNonlinearWitnessRegularity, Coefficients/ShiftBracket, Soundness/Rates, ActLower/AbsMean, ActLower/Pointwise). It holds tanh/sigmoid/silu brackets and the shared symmetrisation lemmas (`integral_symmetrize`, `sym_pair`, `gaussianReal_symm`, :31-100) and `integral_exp_neg_mul_sq` (:126). Its "homogeneous/sin cases" are not separable.
   - `Proofs/ActLower/Moments.lean` is imported by Proofs/ActLower.lean and TP4Class/Analytic/Stability.lean; `Pointwise.lean` by VardimReal/RealWitness and Programs/Training/ActTail; both are mostly bound lemmas (relu6 quad, pair_bounds) that the decider does not replace.
   - `tests/test_claims_act_lower.py` (466 lines): tests are about brackets that remain (bracketOk, cdf brackets, box brackets, Lean-vs-Python bracket agreement, kernel chain). Only `test_sin_closed_form` (:222) and part of `test_claim_constants` (:154) become redundant.
   - `gauss_quad.act_moment_bound` is read by constants.act_moment_range, min_width (4), tests/test_gauss_quad.py (7), tests/plants/gauss_quad.py (4); it is the general certified path for every activation, not just the closed-form class.
   - `constants.act_rms` / `claimed_second_moment` (23 + 9 + 6 test uses). `consts` is also the source of `Rules/Claims/*.lean` (tests/gen_rulecheck_claims.py:65 `constants := …`, Rules/Claims/ActReluForward.lean) read by the rule model; removing the field means the Lean rule model must read NF rationals instead.
   Net deletable with confidence: gauss_sin_sq (~30), leaky/abs claim proofs (~40), relu_shift_tail proof (~40), `test_sin_closed_form` (~10): ~150 lines, against 1.4k core + ~5k proof lines.

12. MUST-FIX. "Verified core, single source" and the no-core path.
   - Core has no arcsin/arccos: grep over Core/*.lean for arcsin/atan gives nothing (Elementary.lean has exp, tanh, sin, cos, softplus/log, erf). Evaluating an NF with arcsin ρ to an enclosure (what Python needs for floats) is a new Elementary function with proof; Φ is available via erf.
   - If the Python tables (`constants.act_rms` etc.) are deleted, then without the compiled core every activation constant is undetermined (CLAUDE.md allows the conservative path, but this removes working behaviour that now needs no core); if they are kept, that is the twin the design says it removes. Decide explicitly.
   - Core `Instr` (Core/Program.lean:9-26) is a slot-based numeric program with a single `var` and no `ind`/`abs`/`relu`; "reuse as carrier" means a new evaluation algebra for NF (not the Ival algebra) plus new constructors; the two uses share a name only.

13. MINOR. `decide +kernel` scale: fine for these term sizes (the repo uses it widely, e.g. AbsInt/Kinds/*Witness.lean; 3187 `decide` hits). Risk is only well-founded recursion in `normalise`/gcd/factoring: use structural/fuel recursion or the kernel will not reduce it.

14. MINOR. Wrong citations: `relu_real`, `absAct_real`, `leakyRelu_real` are in OpsReal/Elementwise.lean:14 and OpsReal/ElementwiseVjp.lean:8,22 (not Proofs/ElementwiseClaims.lean:52-68, which are the claim proofs). Ops defs are as the design assumes: relu = max x 0 (Ops/Elementwise.lean:40), absAct = if x<0 then -x else x (Ops/ElementwiseVjp.lean:12), leakyRelu s x = if 0<x then x else x*s (:23), reluVjp = if 0<x then dy else 0 (Elementwise.lean:43), sigmoid = 1/(1+exp(−x)) (:53), silu = x/(1+exp(−x)) (:60); `Ops.*_real` bridges exist. All are generic over α, instantiated at ℝ in the statements, so no Float/ℝ gap in the statements themselves.

15. MINOR (design is worse than the shipped proof). relu6: the shipped proofs use a pointwise minorant `l·relu² ≤ relu6² + l²z⁴/144` plus exact E relu² and E z⁴ (Moments.lean:46-72), which avoids Φ(6/√v) entirely and is uniform in v. The design's exact-NF route (W7) introduces atoms it cannot compare. A decider helps only as a supplier of E relu² and E z⁴ for a user-provided minorant (the minorant itself is a search).

## Re-checks that passed
- W1: E relu² = v/2 correct; statement `∀ v : NNReal, … = v·(1/2)` (Generated/Elementwise.lean:32-35), v=0 fine since relu(0)=0 (d=2).
- W2: E leaky² = v(1/2 + s²/2) correct for every real s (the cross term vanishes pointwise; Generated/Elementwise.lean:115-121).
- W3: E|silu| = E|gelu| = E|z|/2 correct; matches `∫|z| = 2√(v/(2π))` (act_homogeneous_mean conj. 3, correct for all v : NNReal).
- W4 value, W5 value (4/4+4a/(2π)−1 = 2a/π; orthant 1/4+arcsin ρ/(2π) including ρ=±1: 1/2 and 0), W6 value: all correct.
- E|z|³ = 2√(2/π)τ³ (shift_gaussian_moments): from R3 odd k: E ξ³1(ξ>0) = 2/√(2π), doubled: correct.
- Counts: 1421 claims, 118 gaussianReal, 434 `∫`, 108 MemLp, 119 IndepFun: MEASURED, as design.
- Soundness of "syntactic NF equality, incompleteness reported": sound without any transcendence assumption, provided breaks 2 and 4 are fixed.

## Corrected coverage (MEASURED: python regex over claims.json, then read each Generated statement)
| Quantity | Design | Re-measured |
|---|---|---|
| claims with Gaussian integral and no Ω/Indep/MemLp/pi/prod/Limits | 16 | 13 (33 with any gaussianReal integral) |
| decided (equality, as stated or a stated conjunct) | ~15-30 claims | 6-7: relu/abs/leaky forward, shift_gaussian_moments, step_gaussian_atoms (3/4), act_abs_mean, act_homogeneous_mean(3); sin equality |
| decided with an extra exp/atom-bound lemma | — | relu_shift_tail_lower, act_sin_lower inequalities |
| `≤` decided by sign pattern | implied class | 0 of the worked set |
| `consts` claims replaced | ~17 of 43 | ~5 claims / 6 fields (relu 1/2, abs 1, leaky 1/2,1/2, abs_ratio 1/2, relu_moment 1/2 for v≠0) |
| proof lines deleted | "Moments 212, Gaussian 513, Pointwise 254, ElementwiseClaims, Arcsine 378…" | ~150, rest are imported elsewhere or are bounds |
| Lean cost | 1.4k core + 5k proof | CONJECTURE, unchanged; precedent says R3/R5 dominate |

## What survives
- A small exact equality decider: Laurent-with-rational-exponents NF over Q(√p) with exp/Φ/arcsin atoms, R1 (d > 0, or d ≤ 0 under `positive v`), R3 half-line table, R6 under per-summand integrability, one orthant row (shipped). It would give the exact constants (relu 1/2, leaky, abs, E|z|, E|z|³, sign mean, orthant/arcsine) for any future homogeneous activation without a per-activation proof, and the same function feeds Lean statement and engine (no twin, once the no-core question in break 12 is settled).
- The NF/atom-bound check as the explicit "uncertified atom" interface to the quadrature core for non-closed-form integrands, with the statement refused (never silently approximated) for anything outside the class.
- Not surviving: the ≤ class, the 15-30 claim figure, the deletion list, W6/W7 as decided, the per-activation reflection table without a general rule.
