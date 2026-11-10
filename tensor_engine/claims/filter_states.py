"""Fixed-memory and slow-memory filter states of the executed Adam moments (pro answer P47, reconciled in
`pro_answers_compare/P47.md`), at finite step: what holds exactly, with no diffusion limit. Lean: statements in
`Generated/FilterStates.lean`, proofs in `Proofs/FilterStates.lean`."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "FilterStates"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Analysis.SpecialFunctions.Exp", "Mathlib.Analysis.SpecialFunctions.Log.Basic",
                                 "Mathlib.Topology.Algebra.InfiniteSum.Real", "TensorEngine.OpsReal.Updates")

SDE_FIXED_STATIONARY_STATE = Claim(
    name="sde_fixed_stationary_state",
    used_by=("sde.FIXED_MEMORY_RESPONSE (the stationary state a fixed-memory EMA of the shipped Ops.adamEma "
             "recursion relaxes to)"),
    statement=("Lean: for increments x_j (j in Z, |x_j| <= S, e.g. x = A(theta) zeta for noise bounded by S, or its "
               "squares) and an EMA decay b in [0, 1), the stationary state M_t = (1 - b) sum_j b^j x_(t-j) exists, "
               "|M_t| <= S, solves the recursion M_(t+1) = b M_t + (1 - b) x_(t+1), and the shipped zero-initialised "
               "Ops.adamEma after n steps is M_n - b^n M_0 (a geometric transient). Two solutions of the recursion "
               "on the same increments differ at time t + n by b^n times their difference at t (synchronous "
               "coupling contraction at rate b), so M is the only bounded two-sided solution; and increments "
               "within delta of each other give stationary states within delta (Lipschitz in the parameter through "
               "the increments). Pathwise for bounded noise: the W2 statement for unbounded fourth-moment laws is "
               "not covered. Reading: P47 3(a)."),
    terms=(),
    lean_identity="""
∀ (b S : ℝ) (x : ℤ → ℝ), 0 ≤ b → b < 1 → (∀ j, |x j| ≤ S) →
  let M : (ℤ → ℝ) → ℤ → ℝ := fun x t => (1 - b) * ∑' j : ℕ, b ^ j * x (t - j)
  (∀ t, |M x t| ≤ S) ∧
  (∀ t, M x (t + 1) = b * M x t + (1 - b) * x (t + 1)) ∧
  (∀ n : ℕ, Ops.adamEma b (fun k => (1 - b) * x k) n = M x n - b ^ n * M x 0) ∧
  (∀ y y' : ℤ → ℝ, (∀ t, y (t + 1) = b * y t + (1 - b) * x (t + 1)) →
    (∀ t, y' (t + 1) = b * y' t + (1 - b) * x (t + 1)) →
    ∀ (t : ℤ) (n : ℕ), |y (t + n) - y' (t + n)| = b ^ n * |y t - y' t|) ∧
  (∀ y : ℤ → ℝ, (∀ t, y (t + 1) = b * y t + (1 - b) * x (t + 1)) → (∃ Y, ∀ t, |y t| ≤ Y) → y = M x) ∧
  (∀ (x' : ℤ → ℝ) (δ : ℝ), (∀ j, |x' j| ≤ S) → (∀ j, |x j - x' j| ≤ δ) → ∀ t, |M x t - M x' t| ≤ δ)
""",
)

SDE_ADAM_ENTRANCE = Claim(
    name="sde_adam_entrance",
    used_by=("sde.SLOW_MEMORY_RESPONSE and sde.HYBRID_LIMIT (the executed Adam step's bias corrections: the "
             "denominator sqrt(V / gamma_2) + e of the corrected slow and hybrid limits)"),
    statement=("Lean, exact finite-step facts for the executed Ops.adamUpdate (bias-corrected, eps = e > 0, "
               "t >= 1 steps, 0 <= b1, b2 < 1): (1) the step is bounded by max |g_k| / e at every t, including the "
               "first steps (the entrance of the limit has no singularity); (2) the bias-corrected second moment "
               "V_t / (1 - b2^t) is the weighted average of g_k^2 with the shipped weights, so it is >= lambda if "
               "every g_k^2 >= lambda; (3) for decay b = 1 - c h with c h <= 1/2: exp(-c h k) (1 - 2 (c h)^2 k) <= "
               "b^k <= exp(-c h k), so the executed correction 1 - b^k is 1 - exp(-c t) (gamma(t) of the limit) up "
               "to 2 (c h)^2 k exp(-c t) = 2 c^2 h t exp(-c t) at t = k h. Says nothing about the limit theorem "
               "(convergence of the joint state), which is not formalised."),
    terms=(),
    lean_identity="""
(∀ (b1 b2 e G : ℝ) (g : ℕ → ℝ) (t : ℕ), 0 ≤ b1 → b1 < 1 → 0 ≤ b2 → b2 < 1 → 0 < e → 1 ≤ t →
  (∀ k, 1 ≤ k → k ≤ t → |g k| ≤ G) → |Ops.adamUpdate b1 b2 e g t| ≤ G / e) ∧
(∀ (b2 lam : ℝ) (g : ℕ → ℝ) (t : ℕ), 0 ≤ b2 → b2 < 1 → 1 ≤ t → (∀ k, 1 ≤ k → k ≤ t → lam ≤ g k ^ 2) →
  lam ≤ Ops.adamEma b2 (fun k => (1 - b2) * g k * g k) t / Ops.biasCorrection b2 t) ∧
(∀ (y : ℝ) (k : ℕ), 0 ≤ y → y ≤ 1 / 2 →
  Real.exp (-(y * k)) * (1 - 2 * y ^ 2 * k) ≤ (1 - y) ^ k ∧ (1 - y) ^ k ≤ Real.exp (-(y * k))) ∧
∃ (b1 b2 e : ℝ) (g : ℕ → ℝ) (t : ℕ), 0 ≤ b1 ∧ b1 < 1 ∧ 0 ≤ b2 ∧ b2 < 1 ∧ 0 < e ∧ 1 ≤ t ∧
  |Ops.adamUpdate b1 b2 e g t| < 1 / e ∧ 0 < |Ops.adamUpdate b1 b2 e g t|
""",
)

CLAIMS = (SDE_FIXED_STATIONARY_STATE, SDE_ADAM_ENTRANCE)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
