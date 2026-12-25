"""A hidden update's alignment with its input, as a declared decomposition (`Proofs/Alignment/`): the effective
position count of a linear (pre-sign) update from its signal share and the participation ranks of its signal and
noise directions (`effective_positions.decomposed`), the inputs' participation rank, the in-batch self term and a
noise-dominated normalised step's linear action."""
from __future__ import annotations

from .core import Bounds, Claim, claim_exports

AREA = "Alignment"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Data.Matrix.Mul", "Mathlib.LinearAlgebra.Matrix.Trace",
                                 "Mathlib.Analysis.SpecialFunctions.Pow.Real")
LEAN_OPENS: tuple[str, ...] = ("Matrix",)
EXTRA_THEOREMS: tuple[str, ...] = ()

UPDATE_ALIGNMENT_DECOMPOSITION = Claim(
    name="update_alignment_decomposition",
    bounds=Bounds.EXACT,
    used_by=("effective_positions.decomposed (a declared P_eff from the signal share phi and the participation ranks "
             "r_s, r_nu, which `finite_width.declare` places a sign read's crossover with)"),
    statement=("A row's pre-sign update u = mu + (mean of B i.i.d. zero-mean xi_b), second moment mu mu^T + M / B (M "
               "the covariance of xi), tested on a fresh input x independent of it with second moment Sigma, "
               "tr Sigma = n: E (u.x)^2 = tr(Sigma (mu mu^T + M / B)) = mu^T Sigma mu + tr(Sigma M) / B and "
               "E |u|^2 = |mu|^2 + tr M / B, so with 1/P_eff := E (u.x)^2 / (n E |u|^2), the signal share "
               "phi = |mu|^2 / (|mu|^2 + tr M / B) (B s / (1 + B s) at per-sample signal-to-noise s = |mu|^2 / tr M) "
               "and the participation rank r(A) = n tr A / tr(A Sigma): 1/P_eff = phi / r(mu mu^T) + (1 - phi) / "
               "r(M). Proved: the two trace identities and the decomposition of their ratio; that the traces are "
               "those second moments (u independent of x) is the premise, phi = B s / (1 + B s) its arithmetic. "
               "The expectation of the ratio and the passage through sign() are approximations "
               "(`effective_positions.SIGN_LAW`)."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (B : ℝ) (μ : Fin n → ℝ) (Sg M : Matrix (Fin n) (Fin n) ℝ),
  let P : ℝ := μ ⬝ᵥ μ
  let N : ℝ := M.trace
  let a : ℝ := μ ⬝ᵥ (Sg *ᵥ μ)
  let c : ℝ := (Sg * M).trace
  let φ : ℝ := P / (P + N / B)
  ((Sg * (Matrix.vecMulVec μ μ + (1 / B) • M)).trace = a + c / B) ∧
  ((Matrix.vecMulVec μ μ + (1 / B) • M).trace = P + N / B) ∧
  (∀ (hd_positive_argument : 0 < (n : ℝ) ∧ 0 < B ∧ 0 < P ∧ 0 < N ∧ 0 < a ∧ 0 < c),
    (a + c / B) / ((n : ℝ) * (P + N / B)) = φ / ((n : ℝ) * P / a) + (1 - φ) / ((n : ℝ) * N / c))
""",
)

INPUT_PARTICIPATION_RANK = Claim(
    name="input_participation_rank",
    bounds=Bounds.EXACT,
    used_by=("effective_positions.participation_rank (the inputs' r_x = n^2 / tr Sigma^2, the noise direction's "
             "rank where the per-sample noise covariance is proportional to Sigma)"),
    statement=("An input second moment Sigma with eigenvalues lambda_i >= 0 summing to n (unit mean square entries) "
               "has participation rank r(Sigma) = n tr Sigma / tr Sigma^2 = n^2 / sum_i lambda_i^2 in [1, n]: n for "
               "a flat spectrum, 1 for a rank-one one. A direction family A other than Sigma can exceed n (A on "
               "Sigma's small eigendirections): r(A) lies in [1, infinity]. The noise second moment is proportional "
               "to Sigma only where the squared cotangent is uncorrelated with x x^T and the mean is negligible: a "
               "declared premise."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (lam : Fin n → ℝ), ∀ (hr_at_least_one_term : 0 < n),
  ∀ (hd_nonnegative_singular_values : ∀ i, 0 ≤ lam i), ∀ (hd_normalized_spectrum : ∑ i, lam i = (n : ℝ)),
  (n : ℝ) * (∑ i, lam i) / (∑ i, lam i ^ 2) = (n : ℝ) ^ 2 / (∑ i, lam i ^ 2) ∧
  1 ≤ (n : ℝ) ^ 2 / (∑ i, lam i ^ 2) ∧ (n : ℝ) ^ 2 / (∑ i, lam i ^ 2) ≤ (n : ℝ)
""",
)

IN_BATCH_SELF_TERM = Claim(
    name="in_batch_self_term",
    bounds=Bounds.EXACT,
    used_by=("effective_positions.decomposed (states that a tested input of the batch itself adds terms of order "
             "1 / B to its fresh-input 1/P_eff, which it does not read)"),
    statement=("The batch-mean update u = (1/B) sum_b d_b x_b tested on its own sample c: u.x_c = d_c |x_c|^2 / B + "
               "(1/B) sum_(b != c) d_b <x_b, x_c>, the self term plus the other samples' terms. Exact. In the second "
               "moment (|x|^2 concentrated at n) the self term's square adds (1 - phi) / B to 1/P_eff and its "
               "product with the signal 2 phi / B, and the other samples number B - 1, not B, which removes "
               "(1 - phi) / (B r_nu): all of order 1 / B, none carried in Lean and none read by the engine."),
    terms=(),
    lean_identity="""
∀ (B n : ℕ) (d : Fin B → ℝ) (x : Fin B → Fin n → ℝ) (c : Fin B),
  (∑ j, ((∑ b, d b * x b j) / (B : ℝ)) * x c j)
    = d c * (∑ j, x c j ^ 2) / (B : ℝ) + (∑ b, if b = c then 0 else d b * ∑ j, x b j * x c j) / (B : ℝ)
""",
)

NORMALISED_LINEAR_ACTION = Claim(
    name="normalised_linear_action",
    bounds=Bounds.EXACT,
    used_by=("effective_positions.signal_share (``beta1``: a noise-dominated Adam step m / sqrt v with a concentrated "
             "v is linear in m, whose noise an EMA averages like a batch (1 + beta1) / (1 - beta1) larger)"),
    statement=("The first-moment EMA m' = b1 m + (1 - b1) x of zero-mean noise x independent across steps with "
               "variance sigma^2, from zero: its variance S_t obeys S' = b1^2 S + (1 - b1)^2 sigma^2, so "
               "S_t = (1 - b1^(2t)) (1 - b1) / (1 + b1) sigma^2, stationary entry RMS sqrt((1 - b1) / (1 + b1)) of "
               "one step's; a batch-mean noise sigma^2 / B averages like a batch B (1 + b1) / (1 - b1). Exact for "
               "the recursion. Reading the step's signal share at that batch premises noise independent across "
               "steps and a mean gradient persisting over the 1 / (1 - b1) steps (`MEAN_GRADIENT_PERSISTENCE`), and "
               "a concentrated v (a long beta2 memory)."),
    terms=(),
    lean_identity="""
∀ (b1 σ2 : ℝ) (S : ℕ → ℝ), ∀ (hd_zero_state : S 0 = 0),
  ∀ (hd_moment_update : ∀ t, S (t + 1) = b1 ^ 2 * S t + (1 - b1) ^ 2 * σ2),
  ∀ (hd_ema_coefficient : 0 ≤ b1 ∧ b1 < 1),
  (∀ t, S t = (1 - b1 ^ (2 * t)) * ((1 - b1) / (1 + b1)) * σ2) ∧
  (∀ (B : ℝ), ∀ (hd_positive_argument : 0 < B), (1 - b1) / (1 + b1) * (σ2 / B) = σ2 / (B * ((1 + b1) / (1 - b1))))
""",
)

CLAIMS = (UPDATE_ALIGNMENT_DECOMPOSITION, INPUT_PARTICIPATION_RANK, IN_BATCH_SELF_TERM, NORMALISED_LINEAR_ACTION)

__all__ = claim_exports(globals())
