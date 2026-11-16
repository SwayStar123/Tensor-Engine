"""The transposed-use bounds of P39 (`Proofs/TransposeBounds/Core.lean`): Hilbert-space cores of the ordered sandwich,
the unordered bounds and the radial share of a norm's output gradient. They are the algebraic steps once the limit row
map supplies the decomposition and its orthogonality (P39's reconciliation proves that from the rectangular master
theorem; not formalised here). They prove no setting of `RANDOM_BACKWARD_INDEPENDENCE` or the norm's `bounded radial
share beyond the sample` alone; the unordered bounds are the triangle inequality, evidence for neither. No rule reads
them."""
from __future__ import annotations

import math

from .core import Claim, claim_exports

AREA = "TransposeBounds"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.TransposeBounds.Core",)
LEAN_OPENS = ("Finset",)
EXTRA_THEOREMS: tuple[str, ...] = ("TransposeBounds.sandwich_witness", "TransposeBounds.unordered_witness",
                                   "TransposeBounds.radial_witness", "TransposeBounds.separated_witness")

_SPACE = "∀ {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]"

TRANSPOSE_SANDWICH = Claim(
    name="transpose_sandwich",
    used_by=("the algebraic core of RANDOM_BACKWARD_INDEPENDENCE's reading under per-matrix ordering; proves no "
             "setting of it alone; read by no rule"),
    statement=("A transposed use whose matrix's forward uses all came first (P39, ordered sandwich), in a real inner "
               "product space (the width limit's L² over the limit row map's Gaussians): ξ_t the forward uses' "
               "Gaussians and dir_t their Gram-Schmidt directions (nonzero pivots), both orthonormal; X the use's "
               "input; H its Gaussian part, orthogonal to every dir_t, with ‖H‖² = ρ ‖X‖² (ρ = fan_out / fan_in). "
               "Then Z = H + ρ Σ_t ⟨ξ_t, X⟩ dir_t, the use with its Z-dot term, has ‖Z‖² = ρ ‖X‖² + ρ² P with "
               "P = Σ_t ⟨ξ_t, X⟩² ≤ ‖X‖² (Bessel): ρ ‖X‖² ≤ ‖Z‖² ≤ ρ (1 + ρ) ‖X‖², within [1, 1 + ρ] of the CLT "
               "size. For ρ > 0 the Z-dot term vanishes iff every ⟨ξ_t, X⟩ = 0, the lower bound is attained iff "
               "so, the upper iff X = Σ_t ⟨ξ_t, X⟩ ξ_t. Witness (`TransposeBounds.sandwich_witness`): a configuration "
               "in ℝ⁴ with the hypotheses' shape at ρ = 4 (ξ = X = e1, dir = e0, H = 2 e2) attaining the upper end, "
               "the Z-dot term's square norm ρ times the CLT term's. Not formalised (P39's answer): that the limit "
               "row map has this form (H independent of the forward directions, zero-pivot Gaussians not meeting X), "
               "and that the witness is the limit of the loss |W y|² / 2; fixed aspect ratio, width limit."),
    terms=(),
    evaluator=lambda _, rho, projected: rho + rho ** 2 * projected,     # ‖Z‖² / ‖X‖², projected = P / ‖X‖²
    lean_identity=_SPACE + """ {ι : Type} [Fintype ι] (ξ dir : ι → E) (X H : E) (ρ : ℝ),
  Orthonormal ℝ ξ → Orthonormal ℝ dir → (∀ t, inner ℝ H (dir t) = 0) → ‖H‖ ^ 2 = ρ * ‖X‖ ^ 2 →
  ‖H + ρ • ∑ t, inner ℝ (ξ t) X • dir t‖ ^ 2 = ρ * ‖X‖ ^ 2 + ρ ^ 2 * ∑ t, inner ℝ (ξ t) X ^ 2 ∧
  ∑ t, inner ℝ (ξ t) X ^ 2 ≤ ‖X‖ ^ 2 ∧
  ρ * ‖X‖ ^ 2 ≤ ‖H + ρ • ∑ t, inner ℝ (ξ t) X • dir t‖ ^ 2 ∧
  ‖H + ρ • ∑ t, inner ℝ (ξ t) X • dir t‖ ^ 2 ≤ ρ * (1 + ρ) * ‖X‖ ^ 2 ∧
  (0 < ρ →
    (ρ • ∑ t, inner ℝ (ξ t) X • dir t = 0 ↔ ∀ t, inner ℝ (ξ t) X = 0) ∧
    (‖H + ρ • ∑ t, inner ℝ (ξ t) X • dir t‖ ^ 2 = ρ * ‖X‖ ^ 2 ↔ ∀ t, inner ℝ (ξ t) X = 0) ∧
    (‖H + ρ • ∑ t, inner ℝ (ξ t) X • dir t‖ ^ 2 = ρ * (1 + ρ) * ‖X‖ ^ 2 ↔ X = ∑ t, inner ℝ (ξ t) X • ξ t))
""",
)

TRANSPOSE_UNORDERED = Claim(
    name="transpose_unordered",
    used_by="read by no rule, evidence for no assumption (the triangle inequality)",
    statement=("A use of a matrix in any order of its uses (P39, no ordering): ξ_t, dir_t orthonormal (the opposite "
               "orientation's Gaussians and directions), X the use's input, H with ‖H‖² = q ‖X‖² (its Gaussian part; "
               "q = 1 forward, fan_out / fan_in transposed; h = the use's input over output size: fan_in / fan_out "
               "forward, fan_out / fan_in transposed), with no orthogonality between H and the directions. Then "
               "Z = H + √(q h) Σ_t ⟨ξ_t, X⟩ dir_t has q (1 - √h)_+² ‖X‖² ≤ ‖Z‖² ≤ q (1 + √h)² ‖X‖²: the triangle "
               "inequality with Bessel's bound on the correction, nothing more. Witness "
               "(`TransposeBounds.unordered_witness`): a configuration in ℝ⁴ with the hypotheses' shape (q = h = 1, "
               "ξ = e2, dir = e1, X = (1 - c) e0 + e2, H = (1 - c) e1 + e3) with ‖Z‖² / ‖X‖² = "
               "((2 - c)² + 1) / ((1 - c)² + 1): 1/2 at c = 2, below the ordered lower end; 5/2 at c = 0, above the "
               "ordered upper end. Not formalised (P39's unverified answer): the limit row map's form, that the witness is the "
               "limit of a square W used transposed, forward, then transposed on h - c, and that both bounds are "
               "approached as programs lengthen."),
    terms=(),
    # (lower, upper) bounds of ‖Z‖² / ‖X‖²
    evaluator=lambda _, q, h: (q * max(1 - math.sqrt(h), 0) ** 2, q * (1 + math.sqrt(h)) ** 2),
    lean_identity=_SPACE + """ {ι : Type} [Fintype ι] (ξ dir : ι → E) (X H : E) (q h : ℝ),
  Orthonormal ℝ ξ → Orthonormal ℝ dir → 0 ≤ q → 0 ≤ h → ‖H‖ ^ 2 = q * ‖X‖ ^ 2 →
  q * max (1 - Real.sqrt h) 0 ^ 2 * ‖X‖ ^ 2 ≤ ‖H + Real.sqrt (q * h) • ∑ t, inner ℝ (ξ t) X • dir t‖ ^ 2 ∧
  ‖H + Real.sqrt (q * h) • ∑ t, inner ℝ (ξ t) X • dir t‖ ^ 2 ≤ q * (1 + Real.sqrt h) ^ 2 * ‖X‖ ^ 2
""",
)

RADIAL_SHARE_BOUND = Claim(
    name="radial_share_bound",
    used_by=("the algebraic core of the norm's `bounded radial share beyond the sample` (that the width limit "
             "supplies its orthogonalities is not formalised); read by no rule"),
    statement=("The radial share of a norm's output gradient (P39, Q3), share_y(z) = ⟨z, y⟩² / (‖z‖² ‖y‖²) "
               "(`TransposeBounds.share`, x/0 = 0), y the norm's output, z = Σ_j (H_j + D_j) the gradient at y "
               "summed over its consuming matrices j in the order of their first transposed use, H_j the Gaussian "
               "part of consumer j's transposed use, D_j its Z-dot term. (1) Step: a ⟂ y, x, d and ‖d‖² ≤ ρ ‖a‖², "
               "ρ > 0, give share_y(x + d + a) ≤ (ρ + share_y(x)) / (1 + ρ). (2) Product: if each ρ_j > 0, H_j is orthogonal "
               "to y, to D_j and to the earlier consumers' sum, and ‖D_j‖² ≤ ρ_j ‖H_j‖² (the ordered sandwich), "
               "then share ≤ 1 - Π_j (1 + ρ_j)^-1, so the norm's backward keeps at least Π_j (1 + ρ_j)^-1 of its "
               "bound (`rms_norm_backward`: one square consumer, 1/2). (3) Separated: H ⟂ y, D with ‖D‖² ≤ R ‖H‖² "
               "gives share ≤ R / (1 + R), the sum bound (R = Σ_j ρ_j for the summed consumers), which needs every consumer's forward directions and y "
               "independent of every consumer's transpose Gaussians. Witnesses: `TransposeBounds.radial_witness`, a "
               "configuration in ℝ⁴ with (2)'s hypotheses at ρ ≡ 1 (two consumers), attains 3/4 = 1 - 1/4 > "
               "2/3 = R / (1 + R), so (2)'s hypotheses alone do not give the sum bound (P39 reads it as two square "
               "consumers; not formalised); `TransposeBounds.separated_witness`, a configuration with (3)'s "
               "hypotheses (H = e1, D = y = e0), attains R / (1 + R) at R = 1. "
               "Not formalised: that the limit row map supplies these orthogonalities. Hypotheses of the limit "
               "reading (P39): a finite Gaussian-init Tensor Program of fixed length, a fixed consumer set at fixed "
               "aspect ratios, width limit; the executed cos^2(g, y) converges to the limit share only for positive "
               "limit energies E G^2 E Y^2 > 0 (the cosine's quotient). A consumer's backward built from its own "
               "output can make the share Theta(1) (measured), but need not: a cubic loss on W y has the backward h^2, "
               "built from its forward output, yet every relevant covariance E[xi X] is E[xi^3] = 0, so the share "
               "stays O(1/n) (hand bound 15 n^2 / ((n + 2) (n + 4) (n - 3)), measured at n = 512; "
               "tests/test_transpose_bounds.py)."),
    terms=(),
    # the product bound over the consumers' ratios, or the separated bound R / (1 + R)
    evaluator=lambda _, ratios=None, R=None: R / (1 + R) if R is not None else 1 - math.prod(1 / (1 + r) for r in ratios),
    lean_identity=_SPACE + """,
  (∀ (y x d a : E) (ρ : ℝ), 0 < ρ → inner ℝ a y = 0 → inner ℝ a x = 0 → inner ℝ a d = 0 →
    ‖d‖ ^ 2 ≤ ρ * ‖a‖ ^ 2 →
    TransposeBounds.share y (x + d + a) ≤ (ρ + TransposeBounds.share y x) / (1 + ρ)) ∧
  (∀ (J : ℕ) (y : E) (H D : ℕ → E) (ρ : ℕ → ℝ),
    (∀ j < J, 0 < ρ j ∧ inner ℝ (H j) y = 0 ∧ inner ℝ (H j) (D j) = 0 ∧
      inner ℝ (H j) (∑ i ∈ range j, (H i + D i)) = 0 ∧ ‖D j‖ ^ 2 ≤ ρ j * ‖H j‖ ^ 2) →
    TransposeBounds.share y (∑ i ∈ range J, (H i + D i)) ≤ 1 - ∏ i ∈ range J, (1 + ρ i)⁻¹) ∧
  (∀ (y H D : E) (R : ℝ), 0 ≤ R → inner ℝ H y = 0 → inner ℝ H D = 0 → ‖D‖ ^ 2 ≤ R * ‖H‖ ^ 2 →
    TransposeBounds.share y (H + D) ≤ R / (1 + R))
""",
)

CLAIMS = (TRANSPOSE_SANDWICH, TRANSPOSE_UNORDERED, RADIAL_SHARE_BOUND)

__all__ = claim_exports(globals())
