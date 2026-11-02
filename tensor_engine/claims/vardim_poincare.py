"""Gaussian Poincare for Lipschitz functions and the even-moment recursion (research infrastructure).

Research infrastructure for the pseudo-Lipschitz VarDim uniform-moment theorem. No engine rule consumes these
claims, and the statements are Mathlib-level, not about the shipped engine.
"""
from .core import Claim, claim_exports

AREA = "VardimPoincare"
LEAN_IMPORTS = (
    "TensorEngine.Proofs.Poincare.Lipschitz",
    "TensorEngine.Proofs.Poincare.Moments",
    "TensorEngine.Proofs.Poincare.Witness",
)
AXIOM_IMPORTS = ()
LEAN_OPENS = ()

GAUSSIAN_POINCARE_LIPSCHITZ = Claim(
    name="gaussian_poincare_lipschitz",
    used_by="Research infrastructure for the pseudo-Lipschitz VarDim uniform-moment theorem; no engine rule yet.",
    statement=(
        "For every K-Lipschitz F of the Euclidean norm on R^N, under the standard Gaussian product law "
        "Var F <= K^2, with no dependence on N. Proved by the 1-D Hoeffding covariance kernel, Efron-Stein "
        "tensorisation and convolution smoothing (no Rademacher theorem needed). NOT covered: non-Gaussian laws, local "
        "Lipschitz constants."
    ),
    terms=(),
    lean_identity="""
∀ {n : ℕ} {K : ℝ} {F : (Fin n → ℝ) → ℝ}, Poincare.EuclLip K F →
  Poincare.gvar (Poincare.gaussPi n) F ≤ K ^ 2
""",
)

GAUSSIAN_LIPSCHITZ_MOMENT = Claim(
    name="gaussian_lipschitz_moment",
    used_by="Research infrastructure for the pseudo-Lipschitz VarDim uniform-moment theorem; no engine rule yet.",
    statement=(
        "For K-Lipschitz F of the Euclidean norm under the standard Gaussian product law and every r >= 1, "
        "E (F - E F)^(2r) <= (r K)^(2r), i.e. ||F - E F||_q <= (q/2) K for even q, independent of N. "
        "Via Poincare applied to (F - E F)^r on smooth approximants. NOT covered: odd q (use the even bound), "
        "tightness for r >= 2 (the linear witness attains the bound only at q = 2)."
    ),
    terms=(),
    lean_identity="""
∀ {n : ℕ} {K : ℝ}, 0 ≤ K → ∀ {F : (Fin n → ℝ) → ℝ}, Poincare.EuclLip K F → ∀ r : ℕ, 1 ≤ r →
  ∫ x, (F x - ∫ y, F y ∂Poincare.gaussPi n) ^ (2 * r) ∂Poincare.gaussPi n ≤ (r * K) ^ (2 * r)
""",
)

GAUSSIAN_POINCARE_WITNESS = Claim(
    name="gaussian_poincare_witness",
    used_by="Nondegenerate witness for gaussian_poincare_lipschitz; no engine rule.",
    statement=(
        "F(x) = K x_0 on R^(n+1) is K-Lipschitz and has Var F = K^2 under the standard Gaussian product law, "
        "so the Poincare bound is attained with equality for every K >= 0 and n."
    ),
    terms=(),
    lean_identity="""
∀ (n : ℕ) {K : ℝ}, 0 ≤ K →
  Poincare.EuclLip K (fun x : Fin (n + 1) → ℝ => K * x 0) ∧
    Poincare.gvar (Poincare.gaussPi (n + 1)) (fun x => K * x 0) = K ^ 2
""",
)

CLAIMS = (GAUSSIAN_POINCARE_LIPSCHITZ, GAUSSIAN_LIPSCHITZ_MOMENT, GAUSSIAN_POINCARE_WITNESS)
EXTRA_THEOREMS = (
    "Poincare.gaussian_poincare_one", "Poincare.efron_stein", "Poincare.poincare_smooth",
    "Poincare.exists_smooth_euclLip", "Poincare.euclLip_gradient_bound", "Poincare.EuclLip.memLp",
)

__all__ = claim_exports(globals())
