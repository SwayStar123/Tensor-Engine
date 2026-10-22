"""Finite deterministic core for the structured normalised-stream Adam witness."""
from __future__ import annotations

from .core import F, Claim, claim_exports

AREA = "NormalizedAdam"
LEAN_IMPORTS = ("Mathlib.Analysis.InnerProductSpace.PiL2", "TensorEngine.Ops.Elementwise")
LEAN_OPENS = ("Matrix",)

NORMALIZED_ADAM_RATES = Claim(
    name="normalized_adam_rates",
    used_by=("experiments.normalized_stream_depth._derive: the generated constants are compared with the "
             "normalised-stream rules at alpha = 1/2 and alpha = 1"),
    statement=("The effective learned step p=c*a has (init, Adam lr, Adam epsilon) depth exponents "
               "(0,-1/2,-1/2) at alpha=1/2 and (-1,-1,0) at alpha=1; a matrix has lr exponents "
               "(-1/2,-1) and (0,-1). Width exponents are -1 for matrix lr and every epsilon. These are "
               "generated constants read by the shipped derivation check, not an independent rate table."),
    terms=(),
    constants=(("half_step_init", 0), ("half_step_lr", F(-1, 2)), ("half_step_eps", F(-1, 2)),
               ("one_step_init", -1), ("one_step_lr", -1), ("one_step_eps", 0),
               ("half_matrix_lr", F(-1, 2)), ("half_matrix_eps", F(-1, 2)),
               ("one_matrix_lr", 0), ("one_matrix_eps", -1)),
    lean_identity="""({k_half_step_init}, {k_half_step_lr}, {k_half_step_eps},
  {k_one_step_init}, {k_one_step_lr}, {k_one_step_eps}, {k_half_matrix_lr},
  {k_half_matrix_eps}, {k_one_matrix_lr}, {k_one_matrix_eps}) =
  ((0 : ℝ), -1/2, -1/2, -1, -1, 0, -1/2, -1/2, 0, -1)""",
)

SKEW_ORTHOGONAL_ISOMETRY = Claim(
    name="skew_orthogonal_isometry",
    used_by="the structured linear-block initialization in the external actual-Adam theorem, equation (10)",
    statement=("For every finite dimension, skew-orthogonal R, s, and nonzero rho with "
               "rho^2=(1-s)^2+s^2, Q=rho^-1*((1-s)I+sR) satisfies Q^T Q=I."),
    terms=(),
    lean_identity="""∀ {n : Type} [Fintype n] [DecidableEq n] (R : Matrix n n ℝ) (s ρ : ℝ),
  ρ ≠ 0 → R.transpose = -R → R.transpose * R = 1 → ρ ^ 2 = (1-s)^2 + s^2 →
  (ρ⁻¹ • ((1-s) • (1 : Matrix n n ℝ) + s • R)).transpose *
    (ρ⁻¹ • ((1-s) • (1 : Matrix n n ℝ) + s • R)) = 1""",
)

ADAM_FIRST_DIRECTION_BOUND = Claim(
    name="adam_first_direction_bound",
    used_by="the coordinate bound on an actual bias-corrected Adam first step from zero moments",
    statement="For nonnegative epsilon, the first-step direction g/(|g|+epsilon) has absolute value at most one.",
    terms=(),
    lean_identity="∀ (g ε : ℝ), 0 ≤ ε → |g / (|g| + ε)| ≤ 1",
)

NORMALIZED_STREAM_TELESCOPING = Claim(
    name="normalized_stream_telescoping",
    used_by="equation (11), after the per-block estimate in equation (16)",
    statement=("For L>0, an isometric base recurrence h0 and an executed recurrence h1 whose error from the "
               "same isometry is at most 8 lambda/L per block obey ||h1_L-h0_L|| <= 8 lambda. This proves the "
               "telescoping step uniformly in width and depth; it does not prove the source's per-block estimate."),
    terms=(),
    lean_identity="""∀ {n : Type} [Fintype n] [DecidableEq n]
  (L : ℕ) (lam : ℝ) (Q : ℕ → Matrix n n ℝ) (h0 h1 : ℕ → (n → ℝ)),
  0 < L → h1 0 = h0 0 → (∀ l < L, h0 (l+1) = Q l *ᵥ h0 l) →
  (∀ l x, ‖Q l *ᵥ x‖ = ‖x‖) →
  (∀ l < L, ‖h1 (l+1) - Q l *ᵥ h1 l‖ ≤ 8 * lam / L) →
  ‖h1 L - h0 L‖ ≤ 8 * lam""",
)

NORMALIZED_BLOCK_EXECUTION = Claim(
    name="normalized_block_execution",
    used_by="the structured theorem's block map, tied to Ops.normResidual and hence torch_ops.normalized_residual",
    statement=("At epsilon zero, the structured linear block is exactly the executable normalised-residual op "
               "with branch W*h; this is not a second implementation of the block."),
    terms=(),
    lean_identity="""∀ {n : ℕ} (c : ℝ) (a h : Fin n → ℝ) (W : Matrix (Fin n) (Fin n) ℝ),
  Ops.normResidual 0 c a h (W *ᵥ h) =
    Ops.rmsnorm 0 (fun i => h i + c * a i * ((W *ᵥ h) i - h i))""",
)

CLAIMS = (NORMALIZED_ADAM_RATES, SKEW_ORTHOGONAL_ISOMETRY, ADAM_FIRST_DIRECTION_BOUND,
          NORMALIZED_STREAM_TELESCOPING, NORMALIZED_BLOCK_EXECUTION)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
