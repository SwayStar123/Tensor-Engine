"""Nondegeneracy certificates: exact rational interval arithmetic that a derivation's limiting coefficient is nonzero.

A derived exponent is the true (attained) rate only if the coefficient of its witness path's attained term is
nonzero (docs: the nondegeneracy plan, D6 and section 3.5). `claims.coefficient_certificates` builds each such
coefficient as an expression tree in the configuration's O(1) constants, from per-op constants the claims give, and
emits a certificate per certified derivation (formal/TensorEngine/Proofs/Coefficients/<Name>.lean), checked by the
Lean kernel with one generic checker (`Coefficients.check`, Proofs/Coefficients/Check.lean). The claims here are the
checker's soundness and the enclosures of its irrational constants (π, sqrt).

What a certificate proves, and what it does not: that the engine's coefficient FORMULA is nonzero (with a known
sign and enclosure) for every configuration in the certificate's box. The link "formula = (a lower bound of) the
network's limiting coefficient" is the per-op exact identities and lower bounds the formula cites (each certified
coefficient names them and the assumptions it composes them under: Gaussian coordinates at init in the width
limit, gradient independence, one sample and one loss position); it is not the Tensor Programs master theorem.

Lean: statements generated into `formal/TensorEngine/Generated/Coefficients.lean`; proofs in
`formal/TensorEngine/Proofs/Coefficients.lean` (the checker in `Proofs/Coefficients/Check.lean`, the real semantics
and atom enclosures in `Proofs/Coefficients/Atoms.lean`)."""
from __future__ import annotations

from .core import Claim, F, claim_exports
from ..activations import ACTIVATIONS

AREA = "Coefficients"
# Lean modules the generated statements import: the checker and the real semantics of its expressions
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.CDF",
                                 "Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence",
                                 "TensorEngine.Proofs.Coefficients.Atoms", "TensorEngine.Ops.Sinkhorn")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

_USED_BY = ("claims.coefficient_certificates (nondegeneracy: the limiting coefficient of each witness path's attained "
            "term is nonzero; not routed into a rule)")

COEFFICIENT_CERTIFICATE = Claim(
    name="coefficient_certificate",
    used_by=_USED_BY,
    statement=("Soundness of exact rational interval arithmetic, as an executable check (`Coefficients.check`, "
               "exact `Rat`): a certificate lists a box (one rational interval per configuration constant θ_i) and "
               "coefficients, each an expression tree over θ (rational literals, θ_i, +, *, negation, inverse, π, "
               "and atoms whose node carries a claimed output enclosure: sqrt, the Gaussian activation moments, the standard "
               "normal CDF Phi and arctan) with a claimed enclosure I. The "
               "checker evaluates each expression by interval arithmetic over the box (inverse only of an interval "
               "excluding 0; π in [3.141592, 3.141593]; an atom's carried enclosure only if `atomOk` accepts it "
               "for the argument's interval) and accepts iff every box interval is nonempty (lo <= hi) and each "
               "result lies in its I, which excludes 0. If it accepts, then the box contains a configuration (so the "
               "statement is not vacuous) and for EVERY real θ in the box every coefficient's real value (`Expr.eval`, Mathlib's sqrt, π and "
               "inverse) lies in I and is nonzero. This is the whole Lean content of a coefficient certificate: "
               "the formula is nonzero on the box. That the formula is (a lower bound of) a network's limiting "
               "coefficient is the cited per-op identities and lower bounds composed under the certificate's "
               "stated assumptions (claims.coefficient_certificates), not proved here. In particular a readout certificate's "
               "coefficient is the mean square of the SOURCE-ONLY change (the bias / gain update alone, rotated through "
               "the init readout weight), not of the total change of the readout's input: that this term does not "
               "cancel against the other changes (Dshared[h1], the weight updates) is the named assumption "
               "`readout_term_noncancellation`, not certified."),
    terms=(),
    lean_identity="""
∀ c : Coefficients.Certificate, ∀ (hf_coefficient_certificate : Coefficients.check c = true),
  (∃ θ : ℕ → ℝ, Coefficients.InBox c.box θ) ∧
  ∀ θ : ℕ → ℝ, ∀ (hd_certificate_box : Coefficients.InBox c.box θ),
    ∀ k, ∀ (hd_certificate_member : k ∈ c.coefs), k.bound.Mem (k.expr.eval θ) ∧ k.expr.eval θ ≠ 0
""",
)

ATOM_SQRT_ENCLOSURE = Claim(
    name="atom_sqrt_enclosure",
    used_by=f"{_USED_BY}: the sqrt atom (e.g. E|Z| = sqrt(2/π), E|x| = sqrt(2 ms(x) / π) of a Gaussian coordinate)",
    statement=("The sqrt atom's check (`Coefficients.atomOk .sqrt`): if out.lo <= 0 or out.lo^2 <= arg.lo, and "
               "0 <= out.hi and arg.hi <= out.hi^2 (rational comparisons), then Real.sqrt x lies in [out.lo, "
               "out.hi] for every real x in [arg.lo, arg.hi] (Mathlib's sqrt, 0 on negatives). Exact."),
    terms=(),
    lean_identity="""
∀ arg out : Coefficients.Interval, ∀ (hf_sqrt_bracket : Coefficients.atomOk .sqrt arg out = true),
  ∀ (x : ℝ) (hd_bracket_argument : arg.Mem x), out.Mem (Real.sqrt x)
""",
)

ATOM_PI_ENCLOSURE = Claim(
    name="atom_pi_enclosure",
    used_by=f"{_USED_BY}: the constant π (Gaussian absolute moments E|Z| = sqrt(2/π))",
    statement=("π lies in the checker's enclosure [3141592/10^6, 3141593/10^6] (Mathlib's `Real.pi_gt_d6`, "
               "`Real.pi_lt_d6`). Exact."),
    terms=(),
    lean_identity="""
Coefficients.piInterval.Mem Real.pi
""",
)

COEF_ALGEBRAIC_ANALYTIC = Claim(
    name="coef_algebraic_analytic",
    used_by=(f"{_USED_BY}: no engine reader or certificate depends on it; it is the analyticity step toward "
             "a coefficient vanishing only on a measure-zero set of constants (the zero-set step is not formalised)"),
    statement=("Every coefficient expression is a real-analytic function of the constants wherever it is regular: "
               "for k constants (θ : Fin k → ℝ, extended by 0 to ℕ → ℝ), an expression whose constant indices are "
               "all < k and which is regular at θ0 (`Coefficients.Expr.Regular`: every inverse's argument is "
               "nonzero and every sqrt's argument positive at θ0) has AnalyticAt ℝ (θ ↦ eval θ) θ0. Polynomial, "
               "rational and sqrt-of-positive closure (Mathlib's AnalyticAt.add / mul / inv, and sqrt = exp(log / "
               "2) near a positive point). Exact. The Gaussian-moment, Phi and arctan atoms (`Atom.gauss`, "
               "`Atom.cdf`, `Atom.arctan`) are never regular: their analyticity would need parametric-integral "
               "analyticity (Phi, the moments) or is not covered (arctan)."),
    terms=(),
    lean_identity="""
∀ (k : ℕ) (e : Coefficients.Expr) (θ0 : Fin k → ℝ), e.Regular k (Coefficients.extend θ0) →
  AnalyticAt ℝ (fun θ : Fin k → ℝ => e.eval (Coefficients.extend θ)) θ0
""",
)

CROSS_ENTROPY_UNIFORM_GRADIENT = Claim(
    name="cross_entropy_uniform_gradient",
    used_by=(f"{_USED_BY}: the loss gradient's constant reading at vanishing logits (coefficient_certificates: "
             "_loss_gradient)"),
    statement=("The cross-entropy gradient with respect to the logits is p - onehot(y). At uniform p = 1/V over V "
               "classes (the limit of vanishing logits: when the logit scale tends to 0 the softmax tends to uniform, "
               "by continuity; the certificates use this limit, assumption `vanishing_logits`): its squared norm is "
               "sum_i (1/V - [i = y])^2 = (V - 1)/V and its l1 norm is 2 (V - 1)/V (exact, any label y). So its mean "
               "square over the V classes is (V - 1)/V^2 and its mean absolute value 2 (V - 1)/V^2, and every entry "
               "is nonzero for V >= 2."),
    terms=(),
    lean_identity="""
∀ (V : ℕ) (y : Fin V) (hr_at_least_one_term : 0 < V),
  (∑ i : Fin V, ((1 : ℝ) / V - if i = y then 1 else 0) ^ 2 = ((V : ℝ) - 1) / V) ∧
  (∑ i : Fin V, |(1 : ℝ) / V - if i = y then 1 else 0| = 2 * ((V : ℝ) - 1) / V) ∧
  (2 ≤ V → ∀ i, ((1 : ℝ) / V - if i = y then 1 else 0) ≠ 0)
""",
)

CROSS_ENTROPY_EXCHANGEABLE_GRADIENT = Claim(
    name="cross_entropy_exchangeable_gradient",
    used_by=(f"{_USED_BY}: the loss gradient's reading at Theta(1) logits (coefficient_certificates: _loss_gradient)"),
    statement=("The cross-entropy gradient p - onehot(y), p the executed row softmax (`Ops.softmaxRow`) of logits s "
               "over V classes, at any logit scale. If permuting the classes of the logits leaves the joint law of (s, y) "
               "unchanged (assumption `exchangeable_logits`), then E p_y = 1/V; pointwise its l1 norm is 2 (1 - p_y), "
               "its squared norm sum p^2 + 1 - 2 p_y with sum p^2 in [1/V, 1], and (Cauchy-Schwarz off the label) its "
               "squared norm is at least (1 - p_y)^2 V / (V - 1). So E l1 = 2 (V - 1)/V exactly, E l2^2 lies in "
               "[(V - 1)/V, 2 (V - 1)/V] and E l2 >= sqrt((V - 1)/V): averaged over the V classes (not per class: "
               "the label's marginal weights them), mean absolute value 2 (V - 1)/V^2 and mean square in "
               "[(V - 1)/V^2, 2 (V - 1)/V^2]; the l2 bound keeps E|W^T (p - onehot)| >= sqrt(2 ms / pi) for the "
               "Gaussian mixture behind it. Not vacuous: the uniform law over the permutations of a non-constant "
               "logit vector, any label, satisfies the hypothesis with sum p^2 strictly inside its range "
               "(tests/test_claims_coefficients.py)."),
    terms=(),
    lean_identity="""
∀ (V : ℕ) (Ω : Type) [MeasurableSpace Ω] (μ : Measure Ω) [hd_probability_space : IsProbabilityMeasure μ] (s : Ω → Fin V → ℝ)
  (y : Ω → Fin V) (hr_at_least_one_term : 0 < V) (hr_measurable : Measurable s) (hr_measurable : Measurable y),
  (∀ σ : Equiv.Perm (Fin V), μ.map (fun ω => (s ω ∘ σ, y ω)) = μ.map (fun ω => (s ω, y ω))) →
  ∫ ω, ∑ i, |Ops.softmaxRow (s ω) i - if i = y ω then 1 else 0| ∂μ = 2 * ((V : ℝ) - 1) / V ∧
    ((V : ℝ) - 1) / V ≤ ∫ ω, ∑ i, (Ops.softmaxRow (s ω) i - if i = y ω then 1 else 0) ^ 2 ∂μ ∧
    ∫ ω, ∑ i, (Ops.softmaxRow (s ω) i - if i = y ω then 1 else 0) ^ 2 ∂μ ≤ 2 * ((V : ℝ) - 1) / V ∧
    Real.sqrt (((V : ℝ) - 1) / V) ≤
      ∫ ω, Real.sqrt (∑ i, (Ops.softmaxRow (s ω) i - if i = y ω then 1 else 0) ^ 2) ∂μ
""",
)

ATOM_GAUSS_ENCLOSURE = Claim(
    name="atom_gauss_enclosure",
    used_by=(f"{_USED_BY}: the Gaussian-moment atoms (E phi(z)^2, E phi'(z)^2 of tanh / silu / sigmoid / gelu / relu at a "
             "pre-activation variance; tensor_engine/claims/act_lower.py)"),
    statement=("The gauss atom's check (`Coefficients.atomOk (.gauss m)` = `ActLower.bracketOk m`): if it accepts the "
               "enclosure [out.lo, out.hi] for the variance interval [arg.lo, arg.hi], the moment m (E phi(z)^2 or "
               "E phi'(z)^2 of the executed activation, z ~ N(0, v), `ActLower.Moment.eval`) lies in the enclosure "
               "for every v in the interval. A restatement of `ActLower.bracketOk_sound` (claim "
               "`act_gaussian_brackets`, area ActLower) for the coefficient checker."),
    terms=(),
    lean_identity="""
∀ (m : ActLower.Moment) (arg out : Coefficients.Interval)
  (hf_gaussian_bracket : Coefficients.atomOk (.gauss m) arg out = true),
  ∀ (x : ℝ) (hd_bracket_argument : arg.Mem x), out.Mem (m.eval x)
""",
)

ATOM_CDF_ENCLOSURE = Claim(
    name="atom_cdf_enclosure",
    used_by=(f"{_USED_BY}: the standard normal CDF atom Phi (a readout's init constant through a relu layer shifted by an "
             "Adam step: the Gaussian tail P(s >= L) = 1 - Phi(L / sqrt(v)); coefficient_certificates: "
             "_readout_coefficient)"),
    statement=("The cdf atom's check (`Coefficients.atomOk (.cdf m)` = `ActLower.cdfOk m`): if it accepts the enclosure "
               "[out.lo, out.hi] for the argument interval [arg.lo, arg.hi], the standard normal CDF Phi = `cdf "
               "(gaussianReal 0 1)` lies in the enclosure for every real x in the interval. A restatement of "
               "`ActLower.cdfOk_sound` (claim `normal_cdf_brackets`, area ActLower: Maclaurin partial sums of exp(-t^2/2) "
               "alternate around the integral; ~1e-12 for |x| <= 4 at m = 30, valid but loose beyond) for the "
               "coefficient checker."),
    terms=(),
    lean_identity="""
∀ (m : ℕ) (arg out : Coefficients.Interval) (hf_cdf_bracket : Coefficients.atomOk (.cdf m) arg out = true),
  ∀ (x : ℝ) (hd_bracket_argument : arg.Mem x), out.Mem (cdf (gaussianReal 0 1) x)
""",
)

ATOM_ARCTAN_ENCLOSURE = Claim(
    name="atom_arctan_enclosure",
    used_by=(f"{_USED_BY}: the arctan atom (the orthant probability P(Z1 > 0, Z2 > 0) = 1/4 + arcsin(rho) / (2 pi) = "
             "1/4 + arctan(sqrt(v) / tau) / (2 pi) of a relu layer shifted by an SGD step; coefficient_certificates: "
             "_readout_coefficient)"),
    statement=("The arctan atom's check (`Coefficients.atomOk .arctan`): the enclosure [out.lo, out.hi] of arctan over "
               "[arg.lo, arg.hi] is accepted iff (out.lo <= -15708/10000, or arg.lo >= 0 and (out.lo <= 0 or out.lo "
               "(1 + arg.lo^2) <= arg.lo)) and (out.hi >= 15708/10000, or arg.lo >= 0 and arg.hi <= out.hi). If "
               "accepted, Real.arctan x lies in the enclosure for every real x in the interval. Behind it: "
               "x/(1 + x^2) <= arctan x for x >= 0 (sin t cos t <= sin t <= t at t = arctan x, with sin(arctan x) = "
               "x / sqrt(1 + x^2), cos(arctan x) = 1 / sqrt(1 + x^2)) and arctan monotone (so arctan x >= arctan(arg.lo) "
               ">= arg.lo / (1 + arg.lo^2)), arctan x <= x for x >= 0 (Mathlib's `Real.arctan_le_self`), |arctan| < "
               "pi/2 < 1.5708 (`Real.pi_lt_d6`). Exact."),
    terms=(),
    lean_identity="""
∀ arg out : Coefficients.Interval, ∀ (hf_arctan_bracket : Coefficients.atomOk .arctan arg out = true),
  ∀ (x : ℝ) (hd_bracket_argument : arg.Mem x), out.Mem (Real.arctan x)
""",
)

RELU_SHIFT_TAIL_LOWER = Claim(
    name="relu_shift_tail_lower",
    used_by=(f"{_USED_BY}: a readout's init constant through a relu layer shifted by an Adam step "
             "(coefficient_certificates: _readout_coefficient, the Phi atom's argument L / sqrt(v))"),
    statement=("For a ~ N(0, v) (v > 0, `gaussianReal 0 v.toNNReal`) and L >= 0: E[min(L, max(a, 0))] >= L (1 - Phi(L / "
               "sqrt v)), Phi = `cdf (gaussianReal 0 1)`. min(L, max(a, 0)) = 1[a > 0] min(L, a) is the change of a relu "
               "unit whose pre-activation a is lowered by L on the active side: H(L) of the readout derivation. Proof: "
               "min(L, max(a, 0)) >= L 1[a > L]; a = sqrt(v) z with z ~ N(0, 1) (`gaussianReal_map_const_mul`), so "
               "P(a > L) = P(z > L / sqrt v) = 1 - Phi(L / sqrt v). Exact; the Phi atom (`atom_cdf_enclosure`) then "
               "brackets the right-hand side."),
    terms=(),
    lean_identity="""
∀ v L : ℝ, 0 < v → 0 ≤ L →
  L * (1 - cdf (gaussianReal 0 1) (L / Real.sqrt v)) ≤ ∫ a, min L (max a 0) ∂(gaussianReal 0 v.toNNReal)
""",
)

GAUSSIAN_REGRESSION = Claim(
    name="gaussian_regression",
    used_by=(f"{_USED_BY}: the coherent mean of a readout's sum, E[W_ij G_j] = (Cov(W_ij, u_j) / Var u_j) E[u_j G_j] "
             "(coefficient_certificates: _readout_coefficient)"),
    statement=("Gaussian regression with an independent variable. On a product probability space (P1 x P2): (X, Y) "
               "jointly Gaussian on the first factor (`HasGaussianLaw`, any covariance) with E X = E Y = 0 and Var Y > "
               "0, and A a function of the second factor (independent of (X, Y) by construction); for any g(a, y) "
               "measurable in the pair with g(A, Y), X g(A, Y) and Y g(A, Y) integrable on the product: E[X g(A, Y)] = "
               "(Cov(X, Y) / Var Y) E[Y g(A, Y)]. Proof: Z = X - (Cov(X, Y) / Var Y) Y is jointly Gaussian with Y and "
               "uncorrelated with it, so independent of it (Mathlib's `HasGaussianLaw.indepFun_of_covariance_eq_zero`), "
               "E Z = 0 gives E[Z g(y)] = 0 for each fixed y-function g(a, .); Fubini over the second factor. Exact. For "
               "the readout: X = W_ij, Y = u_j = sum_i W_ij delta_i, A the independent forward quantities (the "
               "pre-activation, the normalised input); identifying the network's init weights with the jointly Gaussian "
               "(X, Y) on a product space with the forward quantities is the certificate's assumption "
               "`init_independence`. Satisfiable (not vacuous): X = Y standard normal on the first factor, g = id, any A: "
               "Cov = Var = 1 and both sides equal E[Y^2] = 1."),
    terms=(),
    lean_identity="""
∀ (Ω₁ Ω₂ α : Type) [MeasurableSpace Ω₁] [MeasurableSpace Ω₂] [MeasurableSpace α]
  (P₁ : Measure Ω₁) (P₂ : Measure Ω₂) [hd_probability_space : IsProbabilityMeasure P₁]
    [hd_probability_space : IsProbabilityMeasure P₂]
  (X Y : Ω₁ → ℝ) (A : Ω₂ → α),
  HasGaussianLaw (fun ω => (X ω, Y ω)) P₁ → P₁[X] = 0 → P₁[Y] = 0 → 0 < Var[Y; P₁] →
  ∀ g : α → ℝ → ℝ, Measurable (fun p : α × ℝ => g p.1 p.2) →
    Integrable (fun ω : Ω₁ × Ω₂ => g (A ω.2) (Y ω.1)) (P₁.prod P₂) →
    Integrable (fun ω : Ω₁ × Ω₂ => X ω.1 * g (A ω.2) (Y ω.1)) (P₁.prod P₂) →
    Integrable (fun ω : Ω₁ × Ω₂ => Y ω.1 * g (A ω.2) (Y ω.1)) (P₁.prod P₂) →
    ∫ ω, X ω.1 * g (A ω.2) (Y ω.1) ∂(P₁.prod P₂) =
      cov[X, Y; P₁] / Var[Y; P₁] * ∫ ω, Y ω.1 * g (A ω.2) (Y ω.1) ∂(P₁.prod P₂)
""",
)

ADAM_STEP_LOWER = Claim(
    name="adam_step_lower",
    used_by=(f"{_USED_BY}: Adam's first step on a gradient entry g, psi(g) = g / (|g| + eps) (m_hat / (sqrt(v_hat) + eps) at "
             "step 1), in a readout through an identity chain (a norm gain: coefficient_certificates: "
             "_readout_coefficient)"),
    statement=("For every real g and eps >= 0: g psi(g) >= |g| - eps, with psi(g) = g / (|g| + eps) (Lean's division, "
               "0 / 0 = 0). Lean proves only this pointwise inequality (exact: g^2 >= (|g| - eps)(|g| + eps)). It is used "
               "as: -E[u G] = eta E[g psi(g)] >= eta (E|g| - eps) for the gain's update G = -eta x psi(k x u) "
               "(g = k x u); that use (expectations, the update formula) is the certificate's derivation, not proved here."),
    terms=(),
    lean_identity="""
∀ g ε : ℝ, ∀ (hf_nonnegative_eps : 0 ≤ ε), |g| - ε ≤ g * (g / (|g| + ε))
""",
)

ADAM_STEP_HALF = Claim(
    name="adam_step_half",
    used_by=(f"{_USED_BY}: Adam's first step is at least half the learning rate where the gradient entry is at least eps "
             "(readouts through relu, tanh, sigmoid: coefficient_certificates: _readout_coefficient)"),
    statement=("For every real g != 0 and eps with 0 <= eps <= |g|: |psi(g)| >= 1/2, psi(g) = g / (|g| + eps) "
               "(first Adam step). Exact: |g| / (|g| + eps) >= 1/2 iff eps <= |g|."),
    terms=(),
    lean_identity="""
∀ g ε : ℝ, ∀ (hf_nonnegative_eps : 0 ≤ ε), 0 < |g| → ε ≤ |g| → 1 / 2 ≤ |g / (|g| + ε)|
""",
)

FIXED_NORM_OUTPUT_LOWER = Claim(
    name="fixed_norm_output_lower",
    used_by=(f"{_USED_BY}: an RMS norm over a FIXED number d of coordinates (qk-norm over head_dim): the mean square of "
             "its output stays random (coefficient_certificates: _forward, norm)"),
    statement=("For d coordinates x_0, ..., x_{d-1} on a probability space (measurable; only x_0 is constrained: x_0 ~ "
               "N(0, v), v > 0; the others arbitrary, e.g. dependent), ms = (1/d) sum_i x_i^2, eps >= 0 and any 0 < delta "
               "< 1: E[ms / (ms + eps)] >= (1 - delta) (1 - sqrt(2 d t / (pi v))), t = eps (1 - delta) / delta. "
               "ms / (ms + eps) is the mean square of the normalised output over the d coordinates for a gain of 1 "
               "(`rms_norm_output`, exact), so a norm over a fixed dimension has output mean square g^2 E[ms / (ms + "
               "eps)] >= g^2 (that bound), and at most g^2 (the ratio is below 1). Proof: ms > t implies ms / (ms + eps) "
               ">= 1 - delta; ms <= t implies x_0^2 <= d ms <= d t, an interval of length 2 sqrt(d t) on which the "
               "density of N(0, v) is at most 1 / sqrt(2 pi v), so P(ms <= t) <= 2 sqrt(d t) / sqrt(2 pi v) = sqrt(2 d t "
               "/ (pi v)). Exact. The bound decreases in v, so a lower bound on the coordinates' variance gives a valid "
               "bound. For the certificates, x are the coordinates of a linear map's output over the fixed dim (iid "
               "N(0, v) given the input in the width limit: assumption `gp_limit`)."),
    terms=(),
    lean_identity="""
∀ (Ω : Type) [MeasurableSpace Ω] (P : Measure Ω) [hd_probability_space : IsProbabilityMeasure P]
  (d : ℕ) (hr_at_least_one_term : 0 < d) (v ε δ : ℝ) (x : Fin d → Ω → ℝ),
  0 < v → ∀ (hf_norm_epsilon : 0 ≤ ε) (hd_norm_cutoff : 0 < δ) (hd_norm_cutoff : δ < 1)
    (hr_measurable : (∀ i, Measurable (x i))),
  P.map (x ⟨0, hr_at_least_one_term⟩) = gaussianReal 0 v.toNNReal →
    (1 - δ) * (1 - Real.sqrt (2 * d * (ε * (1 - δ) / δ) / (Real.pi * v))) ≤
      ∫ ω, Ops.meanSquare d (fun i => x i ω) / (Ops.meanSquare d (fun i => x i ω) + ε) ∂P
""",
)

SMOOTH_SHIFT_LOWER = Claim(
    name="smooth_shift_lower",
    used_by=(f"{_USED_BY}: a readout through a smooth activation F (silu, gelu; tanh, sigmoid under SGD) whose input a bias "
             "step shifts: first order minus a Taylor remainder (coefficient_certificates: _readout_coefficient)"),
    statement=("For F differentiable with an S2-Lipschitz derivative (|F''| <= S2 for a twice differentiable F; S2 >= 0 "
               "follows): (1) Taylor, |F(s + d) - F(s) - F'(s) d| <= S2 d^2 / 2 (monotonicity of F(s + t) - F(s) - F'(s) t "
               "-+ S2 t^2 / 2 on each side of 0). (2) For the shifted layer of an SGD step on a bias, G = F(s - c F'(s) u) "
               "- F(s) (c = eta k^2 the product of the lr and the squared multiplier, u the gradient of the layer's output at "
               "the unit): -u G >= c F'(s)^2 u^2 - (S2 / 2) c^2 F'(s)^2 |u|^3. (3) For Adam's first step on a bias, "
               "d = -k eta psi(g), g = k F'(s) u, psi(g) = g / (|g| + eps) (Lean's 0/0 = 0), eta, eps >= 0: -u (F(s + d) - "
               "F(s)) >= eta (|g| - eps) - |u| S2 (k eta)^2 / 2 (first order -u F'(s) d = eta g psi(g) >= eta (|g| - eps) "
               "by `adam_step_lower`; remainder |u| S2 d^2 / 2 with |psi| <= 1). Pointwise, exact, in (s, u). The "
               "certificate takes expectations over independent s ~ N(0, v) and u ~ N(0, tau^2) (E u^2 = tau^2, E|u|^3 = 2 "
               "sqrt(2/pi) tau^3, E|g| = k E|F'(s)| E|u|, E|F'| >= E F'^2 / sup |F'|): proved by `shift_sgd_expectation` and `shift_adam_expectation`. "
               "Satisfiable (not vacuous): F = id, F' = 1, S2 = 0: (1) is 0 <= 0, (2) and (3) hold with equality up to the "
               "Adam remainder."),
    terms=(),
    lean_identity="""
∀ (F F' : ℝ → ℝ) (S2 : ℝ), (∀ x, HasDerivAt F (F' x) x) → (∀ x y, |F' x - F' y| ≤ S2 * |x - y|) →
  (∀ s d : ℝ, |F (s + d) - F s - F' s * d| ≤ S2 * d ^ 2 / 2) ∧
  (∀ s u c : ℝ, c * F' s ^ 2 * u ^ 2 - S2 / 2 * c ^ 2 * F' s ^ 2 * |u| ^ 3 ≤ -u * (F (s - c * F' s * u) - F s)) ∧
  (∀ s u k η ε : ℝ, 0 ≤ η → ∀ (hf_nonnegative_eps : 0 ≤ ε),
    η * (|k * F' s * u| - ε) - |u| * (S2 * (k * η) ^ 2 / 2) ≤
      -u * (F (s - k * η * ((k * F' s * u) / (|k * F' s * u| + ε))) - F s))
""",
)

ACTIVATION_DERIVATIVE_SUPS = Claim(
    name="activation_derivative_sups",
    used_by=(f"{_USED_BY}: the elementary suprema behind the smooth-activation readout and backward readings "
             "(coefficient_certificates: SUP_DERIVATIVE = sup |F'|, in E|F'| >= E F'^2 / sup |F'|, and SUP_SECOND / "
             "TAYLOR_SECOND = S2 of `smooth_shift_lower`, the Lipschitz constant of F'); they are computed from this "
             "claim's constants"),
    statement=("For each of tanh, sigmoid, SiLU and exact GELU as executed (`Ops.tanhAct` / `Ops.sigmoid` / `Ops.silu` / "
               "`Ops.gelu`, with the executed backward `Ops.<act>Vjp 1 x` as the derivative F'): (a) F' is the derivative "
               "of F (HasDerivAt); (b) |F'| <= sup1; (c) F' is S2-Lipschitz, |F'(x) - F'(y)| <= S2 |x - y|. Constants "
               "(sup1, S2): tanh (1, 4/5), sigmoid (1/4, 1/10), silu (5/4, 1/2), gelu (5/4, 4/5). Proved: (c) by the mean "
               "value theorem from |F''| <= S2, with F'' = -2 t (1 - t^2) for tanh (t = tanh x, |t (1 - t^2)| <= 2/5 on "
               "[-1, 1]: tangent bound at 4/7), F'' = s (1 - s) (1 - 2 s) for sigmoid (= w (1 - w^2) / 4, w = 1 - 2 s), F'' "
               "= s' (2 + x (1 - 2 s)) for silu (s' = s (1 - s) <= 1/4; x (1 - 2 s) <= 0 gives F'' <= 2 s' <= 1/2, "
               "and F'' >= -|x| s' >= -1/2 from s' <= e^-|x| and |x| e^-|x| <= 1/2) and F'' = phi (2 - x^2) for gelu "
               "(phi <= 2/5 as sqrt(2 pi) >= 5/2, |2 - x^2| e^(-x^2/2) <= 2); (b) from 1 - tanh^2 in (0, 1], s (1 - s) <= 1/4, "
               "silu' = s + x s' with |x| s' <= 1/4 (s' = (1 - tanh(x/2)^2) / 4 and u (1 - tanh(u)^2) <= 1/2 as cosh^2 >= "
               "1 + u^2) and gelu' in [-1/4, 5/4] (`act_gelu_exact`). Exact, deterministic; the constants are upper "
               "bounds, not the true suprema (tanh'' 0.770, sigmoid'' 0.096, silu' 1.0998 and silu'' 1/2, gelu' 1.129 and "
               "gelu'' 0.798); they replace the grid check the certificates used to assume."),
    terms=(),
    constants=(("tanh_sup1", F(1)), ("tanh_sup2", F(4, 5)), ("sigmoid_sup1", F(1, 4)), ("sigmoid_sup2", F(1, 10)),
               ("silu_sup1", F(5, 4)), ("silu_sup2", F(1, 2)), ("gelu_sup1", F(5, 4)), ("gelu_sup2", F(4, 5))),
    lean_identity="""
((∀ x : ℝ, HasDerivAt (fun y : ℝ => Ops.tanhAct y) (Ops.tanhVjp 1 x) x) ∧
  (∀ x : ℝ, |Ops.tanhVjp 1 x| ≤ {k_tanh_sup1}) ∧
  (∀ x y : ℝ, |Ops.tanhVjp 1 x - Ops.tanhVjp 1 y| ≤ {k_tanh_sup2} * |x - y|)) ∧
((∀ x : ℝ, HasDerivAt (fun y : ℝ => Ops.sigmoid y) (Ops.sigmoidVjp 1 x) x) ∧
  (∀ x : ℝ, |Ops.sigmoidVjp 1 x| ≤ {k_sigmoid_sup1}) ∧
  (∀ x y : ℝ, |Ops.sigmoidVjp 1 x - Ops.sigmoidVjp 1 y| ≤ {k_sigmoid_sup2} * |x - y|)) ∧
((∀ x : ℝ, HasDerivAt (fun y : ℝ => Ops.silu y) (Ops.siluVjp 1 x) x) ∧
  (∀ x : ℝ, |Ops.siluVjp 1 x| ≤ {k_silu_sup1}) ∧
  (∀ x y : ℝ, |Ops.siluVjp 1 x - Ops.siluVjp 1 y| ≤ {k_silu_sup2} * |x - y|)) ∧
((∀ x : ℝ, HasDerivAt (fun y : ℝ => Ops.gelu y) (Ops.geluVjp 1 x) x) ∧
  (∀ x : ℝ, |Ops.geluVjp 1 x| ≤ {k_gelu_sup1}) ∧
  (∀ x y : ℝ, |Ops.geluVjp 1 x - Ops.geluVjp 1 y| ≤ {k_gelu_sup2} * |x - y|))
""",
)

def _smooth_readout_bracket_claim(activation: str) -> Claim:
    facts = ACTIVATIONS[activation].readout_bracket
    if facts is None:
        raise ValueError(f"activation {activation!r} lacks smooth-readout bracket facts")
    derivative = facts.derivative
    return Claim(
        name=f"smooth_readout_bracket_{activation}",
        used_by=f"{_USED_BY}: lower bound for the hidden-update readout under executed {activation}",
        statement=(f"For every real shift coefficient c and all centred Gaussian variances, including zero, the nested "
                   f"expectation of the executed {activation} derivative D(s) D(s-c D(s)u) is at least 1/16. The "
                   "shipped coefficient certificate uses this theorem only on its eta <= 10 box."),
        terms=(),
        constants=(("lower", F(1, 16)),),
        activation=activation,
        lean_identity=f"""
∀ c : ℝ, ∀ σ τ : NNReal,
  {{k_lower}} ≤ ∫ p : ℝ × ℝ, {derivative} 1 p.1 *
    {derivative} 1 (p.1 - c * {derivative} 1 p.1 * p.2)
    ∂(gaussianReal 0 σ).prod (gaussianReal 0 τ)
""",
    )


SMOOTH_READOUT_BRACKET_CLAIMS = tuple(
    _smooth_readout_bracket_claim(name) for name, activation in ACTIVATIONS.items()
    if activation.readout_bracket is not None
)


def readout_bracket_instances_lean() -> str:
    """Lean claim proofs instantiated from the activation registry's proved fact bundles."""
    lines = ["/- GENERATED by `python -m tensor_engine.claims --write` from tensor_engine/activations.py.",
             "   Do not edit: each instance applies the generic theorem to its activation's proved facts. -/",
             "import TensorEngine.Generated.Coefficients",
             "import TensorEngine.Proofs.Coefficients.ShiftBracket", "", "namespace TensorEngine", ""]
    for claim in SMOOTH_READOUT_BRACKET_CLAIMS:
        facts = ACTIVATIONS[claim.activation].readout_bracket
        lines.extend([
            f"theorem {claim.name}_identity_holds : {claim.name}_identity := by",
            "  intro c σ τ",
            f"  exact Coefficients.smoothReadoutBracket_prod_lower (fun x => {facts.derivative} 1 x) c σ τ",
            f"    {facts.measurable} {facts.reflection} (fun _ => {facts.nonnegative_halfline}) {facts.abs_bound}", "",
        ])
    return "\n".join(lines + ["end TensorEngine", ""])

CLAIMS: tuple[Claim, ...] = (COEFFICIENT_CERTIFICATE, ATOM_SQRT_ENCLOSURE, ATOM_PI_ENCLOSURE, ATOM_GAUSS_ENCLOSURE,
                             ATOM_CDF_ENCLOSURE, ATOM_ARCTAN_ENCLOSURE, COEF_ALGEBRAIC_ANALYTIC,
                             CROSS_ENTROPY_UNIFORM_GRADIENT, CROSS_ENTROPY_EXCHANGEABLE_GRADIENT,
                             RELU_SHIFT_TAIL_LOWER, GAUSSIAN_REGRESSION,
                             ADAM_STEP_LOWER, ADAM_STEP_HALF, FIXED_NORM_OUTPUT_LOWER, SMOOTH_SHIFT_LOWER,
                             ACTIVATION_DERIVATIVE_SUPS, *SMOOTH_READOUT_BRACKET_CLAIMS)

# further Lean theorems whose axioms the tests check: the certified derivations
# (claims.coefficient_certificates.CERTIFIED; `Coefficients.<Name>.nonzero` applies `coefficient_certificate` to its
# certificate)
EXTRA_THEOREMS: tuple[str, ...] = (
    "Coefficients.siluD_le_five_quarters", "Coefficients.geluD_le_five_quarters",
    "Coefficients.gaussianPDFReal_reflect_le", "Coefficients.reflected_shift_pair_lower",
) + tuple(dict.fromkeys(
    fact for activation in ACTIVATIONS.values() if activation.readout_bracket is not None
    for fact in (activation.readout_bracket.measurable, activation.readout_bracket.reflection,
                 activation.readout_bracket.nonnegative_halfline, activation.readout_bracket.abs_bound)
)) + tuple(
    f"Coefficients.{name}.nonzero" for name in ("MlpSgd", "MlpAdam", "MlpMuon", "DeepTransformerAdam",
                                                "DeepTransformerSgd", "MlpTanhAdam", "MlpSiluSgd", "MlpSigmoidMuon",
                                                "MlpGeluAdam")
)

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
