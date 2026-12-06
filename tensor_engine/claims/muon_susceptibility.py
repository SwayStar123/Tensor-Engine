"""Isotropic-response certificates for the shipped Newton–Schulz readout."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "MuonSusceptibility"
LEAN_IMPORTS = ("TensorEngine.Proofs.MuonSusceptibility.Defs",)
LEAN_OPENS = ("Matrix", "Finset", "MeasureTheory", "TensorEngine.MuonSusceptibility")
EXTRA_THEOREMS: tuple[str, ...] = ()

_CERT = "conditional isotropic Muon response certificate (not consumed by sde.py)"
_MAT = "Matrix (Fin m) (Fin n) ℝ"
_END = f"{_MAT} →ₗ[ℝ] {_MAT}"

NS_QUINTIC_POSITIVE = Claim(
    name="ns_quintic_positive",
    statement=("The shipped Newton–Schulz scalar quotient is at least 3/5 on the real line. The iterate equals "
               "the input times the product of successive quotients, so its ratio to every nonzero input is positive."),
    used_by=f"{_CERT}: scalar alignment of the shipped readout",
    terms=(),
    lean_identity="""
(∀ t : ℝ, 3 / 5 ≤ quotient t) ∧
(∀ (k : ℕ) (t : ℝ), quintic^[k] t = t * ∏ j ∈ range k, quotient (quintic^[j] t)) ∧
(∀ (k : ℕ) (t : ℝ), t ≠ 0 → 0 < quintic^[k] t / t)
""",
)

WHITENED_REGRESSION = Claim(
    name="whitened_regression",
    statement=("For a finite law, the residual second moment of m − Cz, where C = E[mzᵀ] and E[zzᵀ] = I, "
               "is E[mmᵀ] − CCᵀ and is PSD. Nonzero C implies nonzero E[mmᵀ]. Centering is not needed for "
               "these identities; they do not imply positive definiteness."),
    used_by=f"{_CERT}: nonzero score correlation forces a nonzero readout second moment",
    terms=(),
    lean_identity="""
∀ (s a b : ℕ) (w : Fin s → ℝ) (m : Fin s → Fin a → ℝ) (z : Fin s → Fin b → ℝ),
  (∀ ω, 0 ≤ w ω) → (∑ ω, w ω) = 1 → secondMoment w z z = 1 →
  let C := secondMoment w m z
  let r := fun ω => m ω - C *ᵥ z ω
  secondMoment w m m - C * Cᵀ = secondMoment w r r ∧
  (secondMoment w r r).PosSemidef ∧
  (C ≠ 0 → secondMoment w m m ≠ 0)
""",
)

SIGNED_PERMUTATION_COMMUTANT = Claim(
    name="signed_permutation_commutant",
    statement="A real matrix endomorphism commuting with independent row and column signs and permutations is scalar.",
    used_by=f"{_CERT}: symmetry rules out directional dependence of the isotropic response",
    terms=(),
    lean_identity=f"""
∀ (m n : ℕ) (J : {_END}),
  (∀ s t, IsSign s → IsSign t → ∀ X, J (signs s t X) = signs s t (J X)) →
  (∀ π τ X, J (permute π τ X) = permute π τ (J X)) →
  ∃ c : ℝ, ∀ X, J X = c • X
""",
)

NS_GRAM_ALIGNMENT = Claim(
    name="ns_gram_alignment",
    statement=("The shipped Frobenius-normalized iteration is Y times a polynomial of YᵀY, with "
               "Y = X/(‖X‖_F + ε). It commutes with left and right orthogonal multiplication. Its Frobenius "
               "pairing with every nonzero input is strictly positive for ε ≥ 0."),
    used_by=f"{_CERT}: matrix alignment supplies a positive trace in the Gaussian score formula",
    terms=(),
    lean_identity=f"""
(∀ (m n k : ℕ) (ε : ℝ) (X : {_MAT}),
  let Y := (denominator ε X)⁻¹ • X
  readout k ε X = Y * Polynomial.aeval (Yᵀ * Y) (gramFactor k)) ∧
(∀ (m n k : ℕ) (ε : ℝ) (X : {_MAT}) (P : Matrix (Fin m) (Fin m) ℝ) (Q : Matrix (Fin n) (Fin n) ℝ),
  Pᵀ * P = 1 → Q * Qᵀ = 1 → readout k ε (P * X * Q) = P * readout k ε X * Q) ∧
(∀ (m n k : ℕ) (ε : ℝ) (X : {_MAT}),
  0 ≤ ε → X ≠ 0 → 0 < frobPair (readout k ε X) X)
""",
)

NS_ISOTROPIC_STEIN = Claim(
    name="ns_isotropic_stein",
    conditional_on=("signed-permutation invariant nonzero noise law", "integrable score products",
                    "Gaussian Stein identity for the susceptibility"),
    statement=("For a signed-permutation invariant law with positive probability of nonzero noise, the Gaussian "
               "score identity `SteinIdentity`, taken as a hypothesis, forces the susceptibility to be a strictly positive scalar. "
               "This is an algebraic/integration certificate, not a differentiation-under-the-integral theorem."),
    used_by=f"{_CERT}: verifies positivity of the response when the isotropic Gaussian score formula applies",
    terms=(),
    lean_identity=f"""
∀ (m n k : ℕ) (ε σ : ℝ) (μ : Measure ({_MAT})) [IsProbabilityMeasure μ]
  (J : {_END}),
  0 ≤ ε → 0 < σ → SignedInvariant μ → 0 < μ {{X | X ≠ 0}} →
  (∀ i j r c, Integrable (fun X => readout k ε X i j * X r c) μ) →
  SteinIdentity μ (readout k ε) σ J →
  ∃ c : ℝ, 0 < c ∧ ∀ X, J X = c • X
""",
)

CLAIMS = (NS_QUINTIC_POSITIVE, WHITENED_REGRESSION, SIGNED_PERMUTATION_COMMUTANT, NS_GRAM_ALIGNMENT, NS_ISOTROPIC_STEIN)

__all__ = claim_exports(globals())
