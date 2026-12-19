"""Fixed-memory and slow-memory filter states of the executed Adam moments (external derivation P47, reconciled
with the engine), at finite step: what holds exactly, with no diffusion limit. Lean: statements in
`Generated/FilterStates.lean`, proofs in `Proofs/FilterStates.lean`."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "FilterStates"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Ops.Updates", "TensorEngine.OpsReal")

SDE_FIXED_STATIONARY_STATE = Claim(
    name="sde_fixed_stationary_state",
    used_by=("sde.FIXED_MEMORY_RESPONSE, stationary-state existence for BOUNDED increments only; the Gaussian "
             "innovations, the W2 statement and the response / covariance parts are not covered"),
    statement=("Lean, pathwise, bounded increments |x_j| <= S (b in [0, 1)): M_t = (1 - b) sum_j b^j x_(t-j) has "
               "|M_t| <= S, solves M_(t+1) = b M_t + (1 - b) x_(t+1), and the shipped zero-initialised Ops.adamEma "
               "after n steps is M_n - b^n M_0. M is the only bounded two-sided solution of the recursion, and "
               "increments within delta give states within delta (Lipschitz in the increments, not yet in the "
               "parameter)."),
    terms=(),
    lean_identity="""
∀ (b S : ℝ) (x : ℤ → ℝ), ∀ (hf_rendered_beta : 0 ≤ b), ∀ (hf_rendered_beta : b < 1), (∀ j, |x j| ≤ S) →
  let M : (ℤ → ℝ) → ℤ → ℝ := fun x t => (1 - b) * ∑' j : ℕ, b ^ j * x (t - j)
  (∀ t, |M x t| ≤ S) ∧
  (∀ t, M x (t + 1) = b * M x t + (1 - b) * x (t + 1)) ∧
  (∀ n : ℕ, Ops.adamEma b (fun k => (1 - b) * x k) n = M x n - b ^ n * M x 0) ∧
  (∀ y : ℤ → ℝ, (∀ t, y (t + 1) = b * y t + (1 - b) * x (t + 1)) → (∃ Y, ∀ t, |y t| ≤ Y) → y = M x) ∧
  (∀ (x' : ℤ → ℝ) (δ : ℝ), (∀ j, |x' j| ≤ S) → (∀ j, |x j - x' j| ≤ δ) → ∀ t, |M x t - M x' t| ≤ δ)
""",
)

SDE_ADAM_ENTRANCE = Claim(
    name="sde_adam_entrance",
    used_by=("sde.SLOW_MEMORY_RESPONSE and sde.HYBRID_LIMIT: finite-step bounds on the executed bias-corrected step "
             "only; the limit theorems (joint convergence, e > 0) are NOT covered"),
    statement=("Lean, finite-step bounds for the executed Ops.adamUpdate (t >= 1, e > 0, betas in [0, 1)): "
               "|u| <= max |g_k| / e at every t, entrance included; the bias-corrected second moment is the "
               "weighted mean of g_k^2 (>= lambda if every g_k^2 >= lambda). This is not the slow or hybrid limit."),
    terms=(),
    lean_identity="""
(∀ (b1 b2 e G : ℝ) (g : ℕ → ℝ) (t : ℕ), ∀ (hf_optimizer_betas : 0 ≤ b1), ∀ (hf_optimizer_betas : b1 < 1),
  ∀ (hf_optimizer_betas : 0 ≤ b2), ∀ (hf_optimizer_betas : b2 < 1), 0 < e → ∀ (hd_step_count : 1 ≤ t),
  ∀ (hd_step_envelope : (∀ k, 1 ≤ k → k ≤ t → |g k| ≤ G)), |Ops.adamUpdate b1 b2 e g t| ≤ G / e) ∧
(∀ (b2 lam : ℝ) (g : ℕ → ℝ) (t : ℕ), ∀ (hf_optimizer_betas : 0 ≤ b2), ∀ (hf_optimizer_betas : b2 < 1),
  ∀ (hd_step_count : 1 ≤ t), ∀ (hd_step_envelope : (∀ k, 1 ≤ k → k ≤ t → lam ≤ g k ^ 2)),
  lam ≤ Ops.adamEma b2 (fun k => (1 - b2) * g k * g k) t / Ops.biasCorrection b2 t) ∧
∃ (b1 b2 e : ℝ) (g : ℕ → ℝ) (t : ℕ), 0 ≤ b1 ∧ b1 < 1 ∧ 0 ≤ b2 ∧ b2 < 1 ∧ 0 < e ∧ 1 ≤ t ∧
  |Ops.adamUpdate b1 b2 e g t| < 1 / e ∧ 0 < |Ops.adamUpdate b1 b2 e g t|
""",
)

CLAIMS = (SDE_FIXED_STATIONARY_STATE, SDE_ADAM_ENTRANCE)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
