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

from .core import Claim

AREA = "Coefficients"
# Lean modules the generated statements import: the checker and the real semantics of its expressions
LEAN_IMPORTS = ("TensorEngine.Proofs.Coefficients.Atoms",)

_USED_BY = ("claims.coefficient_certificates (nondegeneracy: the limiting coefficient of each witness path's attained "
            "term is nonzero; not routed into a rule)")

COEFFICIENT_CERTIFICATE = Claim(
    name="coefficient_certificate",
    used_by=_USED_BY,
    statement=("Soundness of exact rational interval arithmetic, as an executable check (`Coefficients.check`, "
               "exact `Rat`): a certificate lists a box (one rational interval per configuration constant θ_i) and "
               "coefficients, each an expression tree over θ (rational literals, θ_i, +, *, negation, inverse, π, "
               "and atoms whose node carries a claimed output enclosure: sqrt, and the Gaussian activation moments) with a claimed enclosure I. The "
               "checker evaluates each expression by interval arithmetic over the box (inverse only of an interval "
               "excluding 0; π in [3.141592, 3.141593]; an atom's carried enclosure only if `atomOk` accepts it "
               "for the argument's interval) and accepts iff every box interval is nonempty (lo <= hi) and each "
               "result lies in its I, which excludes 0. If it accepts, then the box contains a configuration (so the "
               "statement is not vacuous) and for EVERY real θ in the box every coefficient's real value (`Expr.eval`, Mathlib's sqrt, π and "
               "inverse) lies in I and is nonzero. This is the whole Lean content of a coefficient certificate: "
               "the formula is nonzero on the box. That the formula is (a lower bound of) a network's limiting "
               "coefficient is the cited per-op identities and lower bounds composed under the certificate's "
               "stated assumptions (claims.coefficient_certificates), not proved here."),
    terms=(),
    lean_identity="""
∀ c : Coefficients.Certificate, Coefficients.check c = true →
  (∃ θ : ℕ → ℝ, Coefficients.InBox c.box θ) ∧
  ∀ θ : ℕ → ℝ, Coefficients.InBox c.box θ →
    ∀ k ∈ c.coefs, k.bound.Mem (k.expr.eval θ) ∧ k.expr.eval θ ≠ 0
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
∀ arg out : Coefficients.Interval, Coefficients.atomOk .sqrt arg out = true →
  ∀ x : ℝ, arg.Mem x → out.Mem (Real.sqrt x)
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
    used_by=(f"{_USED_BY}: explanatory (plan D7): a coefficient that is not structurally zero vanishes only on a "
             "measure-zero set of constants; the certificates do not depend on it"),
    statement=("Every coefficient expression is a real-analytic function of the constants wherever it is regular: "
               "for k constants (θ : Fin k → ℝ, extended by 0 to ℕ → ℝ), an expression whose constant indices are "
               "all < k and which is regular at θ0 (`Coefficients.Expr.Regular`: every inverse's argument is "
               "nonzero and every sqrt's argument positive at θ0) has AnalyticAt ℝ (θ ↦ eval θ) θ0. Polynomial, "
               "rational and sqrt-of-positive closure (Mathlib's AnalyticAt.add / mul / inv, and sqrt = exp(log / "
               "2) near a positive point). Exact. The Gaussian-moment atoms (`Atom.gauss`) are never regular: "
               "their analyticity in the variance would need parametric-integral analyticity, not in Mathlib."),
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
∀ (V : ℕ) (y : Fin V), 0 < V →
  (∑ i : Fin V, ((1 : ℝ) / V - if i = y then 1 else 0) ^ 2 = ((V : ℝ) - 1) / V) ∧
  (∑ i : Fin V, |(1 : ℝ) / V - if i = y then 1 else 0| = 2 * ((V : ℝ) - 1) / V) ∧
  (2 ≤ V → ∀ i, ((1 : ℝ) / V - if i = y then 1 else 0) ≠ 0)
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
∀ (m : ActLower.Moment) (arg out : Coefficients.Interval), Coefficients.atomOk (.gauss m) arg out = true →
  ∀ x : ℝ, arg.Mem x → out.Mem (m.eval x)
""",
)

CLAIMS: tuple[Claim, ...] = (COEFFICIENT_CERTIFICATE, ATOM_SQRT_ENCLOSURE, ATOM_PI_ENCLOSURE, ATOM_GAUSS_ENCLOSURE,
                             COEF_ALGEBRAIC_ANALYTIC, CROSS_ENTROPY_UNIFORM_GRADIENT)

# further Lean theorems whose axioms the tests check: the certified derivations
# (claims.coefficient_certificates.CERTIFIED; `Coefficients.<Name>.nonzero` applies `coefficient_certificate` to its
# certificate)
EXTRA_THEOREMS: tuple[str, ...] = tuple(
    f"Coefficients.{name}.nonzero" for name in ("MlpSgd", "MlpAdam", "MlpMuon", "DeepTransformerAdam", "MlpTanhAdam",
                                                "MlpSiluSgd", "MlpSigmoidMuon", "MlpGeluAdam"))

# the claims, exported by name from `tensor_engine.claims`
__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]
