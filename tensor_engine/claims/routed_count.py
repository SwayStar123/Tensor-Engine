"""The routed product's member count (`Proofs/RoutedCount/`, P78, P117): k selected members' terms add with count
1 + (k - 1) rho, at most k (`defn.selection.PRODUCT`'s bound), and a reflection that flips one member's term while
keeping another's zeroes their cross term (the frozen-stream mechanism behind rho)."""
from __future__ import annotations

from .core import PROBABILITY, Claim, claim_exports

AREA = "RoutedCount"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.IdentDistrib",)
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
EXTRA_THEOREMS: tuple[str, ...] = ()

ROUTED_COUNT_BOUNDS = Claim(
    name="routed_count_bounds",
    used_by=("defn.selection.PRODUCT (the changes' product over the k selected members read as adding aligned, gain k: "
             "`primitives.route.ALIGNED_ROUTED_PRODUCT`'s upper bound; P78 (96)-(97), P117 Theorem 1)"),
    statement=("(1) For vectors a_1..a_k: k sum_e |a_e|^2 - |sum_e a_e|^2 = sum_(e < f) |a_e - a_f|^2. (2) For "
               "square-integrable member terms X_1..X_k in R^D (k >= 1, any joint law) with Q = E sum_e |X_e|^2 > 0 "
               "and S = E |sum_e X_e|^2, the count S / Q lies in [0, k] and equals k iff X_e = X_f almost surely for "
               "all e, f; for k >= 2, with rho the ratio of the cross moment E sum_(e != f) <X_e, X_f> to (k - 1) Q, "
               "S / Q = 1 + (k - 1) rho and -1/(k - 1) <= rho <= 1. Exact."),
    terms=(),
    lean_identity="""
(∀ {k D : ℕ} (a : Fin k → Fin D → ℝ),
  (k : ℝ) * ∑ e, a e ⬝ᵥ a e - (∑ e, a e) ⬝ᵥ (∑ e, a e)
    = ∑ e, ∑ f, if e < f then (a e - a f) ⬝ᵥ (a e - a f) else 0) ∧
(""" + PROBABILITY + """ {k D : ℕ} (X : Fin k → Ω → Fin D → ℝ),
  ∀ (hr_memlp_two : ∀ e i, MemLp (fun ω => X e ω i) 2),
  let Q : ℝ := ∫ ω, ∑ e, X e ω ⬝ᵥ X e ω
  let S : ℝ := ∫ ω, (∑ e, X e ω) ⬝ᵥ (∑ e, X e ω)
  let ρ : ℝ := (∫ ω, ∑ e, ∑ f, if e = f then 0 else X e ω ⬝ᵥ X f ω) / (((k : ℝ) - 1) * Q)
  0 < Q →
  0 ≤ S / Q ∧ S / Q ≤ k ∧ (S / Q = k ↔ ∀ e f, ∀ᵐ ω, X e ω = X f ω) ∧
    (2 ≤ k → S / Q = 1 + ((k : ℝ) - 1) * ρ ∧ -1 / ((k : ℝ) - 1) ≤ ρ ∧ ρ ≤ 1))
""",
)

REFLECTION_ODD_CROSS_ZERO = Claim(
    name="reflection_odd_cross_zero",
    used_by=("not yet consumed: no rule reads rho (primitives.route.ALIGNED_ROUTED_PRODUCT states it per regime and "
             "reads only its upper bound). Would justify rho = 0 on a frozen stream: the reflection B_e -> -B_e of one member's values preserves "
             "the init law and flips that member's product term while keeping the others'; P78 (19), (39), P106 "
             "Theorem 1, P117 (68); also P85 (9.1)'s odd gate term"),
    statement=("A random element W of any measurable space whose law is invariant under a measurable map sigma (sigma(W) "
               "has W's law), and measurable X_e, X_f into R^D with X_e(sigma w) = -X_e(w) and X_f(sigma w) = X_f(w): "
               "E <X_e(W), X_f(W)> = 0 (the Bochner integral, which is 0 also when the product is not integrable). With "
               "D = 1 and X_f = 1 it is the scalar case: an odd integrand against a reflection-invariant law has mean 0."),
    terms=(),
    lean_identity="(" + PROBABILITY + """ {E : Type*} [MeasurableSpace E] {D : ℕ} (W : Ω → E) (σ : E → E)
    (Xe Xf : E → Fin D → ℝ),
  ∀ (hr_measurable : Measurable σ), ∀ (hr_measurable : Measurable Xe),
    ∀ (hr_measurable : Measurable Xf), IdentDistrib (fun ω => σ (W ω)) W →
  (∀ w, Xe (σ w) = -Xe w) → (∀ w, Xf (σ w) = Xf w) →
  ∫ ω, Xe (W ω) ⬝ᵥ Xf (W ω) = 0)
""",
)

CLAIMS = (ROUTED_COUNT_BOUNDS, REFLECTION_ODD_CROSS_ZERO)

__all__ = claim_exports(globals())
