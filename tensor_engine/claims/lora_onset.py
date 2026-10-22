"""Finite-rank, zero-initialised factor onset and its width-exponent algebra."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "LoraOnset"
LEAN_IMPORTS = (
    "Mathlib.MeasureTheory.Integral.Bochner.Basic",
    "TensorEngine.Proofs.Gaussian.Basic",
    "TensorEngine.Proofs.StepConstants.Chi",
)

LORA_GAUSSIAN_PROJECTION_LAW = Claim(
    name="lora_gaussian_projection_law",
    used_by="lora_two_step_moments supplies the moments of the resulting pushforward",
    statement=("Exact finite-width pushforward for the executed linear map at iid Gaussian initialization. "
               "The r row linear forms are jointly the product of centered Gaussians with variance "
               "v*sum_j x_j^2; consequently their squared norm has the displayed (scaled chi-square-r) "
               "pushforward law. This is nondegenerate when r>0, v>0 and x is nonzero. Those conditions can "
               "fail for a zero input or zero initialization variance; no training-data independence is needed."),
    terms=(),
    lean_identity="""
∀ {n r : ℕ} (v : NNReal) (x : Fin n → ℝ),
  let rowLaw := Measure.pi fun _ : Fin r => gaussianReal 0 (v * ∑ j, x j ^ 2).toNNReal
  ((GaussianCond.law r n v).map (fun A => Ops.linear 1 A x) = rowLaw) ∧
  ((GaussianCond.law r n v).map (fun A => ∑ k, (Ops.linear 1 A x k) ^ 2) =
    rowLaw.map (fun u => ∑ k, u k ^ 2))
""",
)
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

LORA_STRUCTURAL_ONSET = Claim(
    name="lora_structural_onset",
    used_by=("tests/test_claims_lora_onset.py ties the exact first-live steps to onset.onset on the "
             "executed lora_block graph"),
    statement=("Exact finite-dimensional statement for an adapter B(Ax), before any probabilistic limit. "
               "For arbitrary x, upstream g and A, with B=0, the chain-rule expression for A's gradient is zero "
               "and B's is g_i (Ax)_k. If both that outer product and the next A-gradient are nonzero, any update "
               "map that maps zero exactly to zero and nonzero to nonzero gives B onset 1 and A onset 2. The "
               "nonzero hypotheses can fail by cancellation or degenerate data; Gaussian initialization alone "
               "does not establish them for a training loss."),
    terms=(),
    lean_identity="""
∀ {n r o : ℕ} (A : Fin r → Fin n → ℝ) (B : Fin o → Fin r → ℝ)
    (x : Fin n → ℝ) (g : Fin o → ℝ),
  B = 0 →
  (let u := fun k => ∑ j, A k j * x j
   let gradA := fun k j => (∑ i, B i k * g i) * x j
   let gradB := fun i k => g i * u k
   gradA = 0 ∧ gradB = fun i k => g i * (∑ j, A k j * x j))
""",
)

LORA_SGD_HISTORY = Claim(
    name="lora_sgd_history",
    used_by="lora_two_step_moments",
    statement=("Exact finite-width, two-step full-batch SGD history for a fixed input x and upstream gradient g. "
               "For adapter multiplier rho and learning rates etaA, etaB, it gives B1 and A2 from B0=0 and the "
               "two output changes. This is the executed algebra at every n and fixed r; a real loss need not keep "
               "g fixed between steps."),
    terms=(),
    lean_identity="""
∀ {n r o : ℕ} (A : Fin r → Fin n → ℝ) (x : Fin n → ℝ) (g : Fin o → ℝ)
    (rho etaA etaB : ℝ),
  let u := fun k => ∑ j, A k j * x j
  let q := ∑ i, g i ^ 2
  let X := ∑ j, x j ^ 2
  let B1 := fun i k => -etaB * rho * g i * u k
  let A2 := fun k j => A k j + etaA * etaB * rho ^ 2 * q * u k * x j
  let B2 := fun i k => -2 * etaB * rho * g i * u k
  let f1 := fun i => rho * ∑ k, B1 i k * u k
  let f2 := fun i => rho * ∑ k, B2 i k * (∑ j, A2 k j * x j)
  (∀ i, f1 i = -etaB * rho ^ 2 * g i * (∑ k, u k ^ 2)) ∧
  (∀ i, f2 i - f1 i = -etaB * rho ^ 2 * g i * (∑ k, u k ^ 2) *
    (1 + 2 * etaA * etaB * rho ^ 2 * q * X))
""",
)

LORA_TWO_STEP_MOMENTS = Claim(
    name="lora_two_step_moments",
    used_by="lora_sgd_history supplies the executed output changes",
    statement=("Exact finite-width second moments for that SGD history when the r Gaussian row projections are "
               "represented as sigma*sqrt(X) times independent standard Gaussians. Lean derives rather than "
               "assumes E[U^2]=r(r+2)(sigma^2 X)^2. The step-1 law is the scaled U law, hence scaled "
               "chi-square-r rather than Gaussian at fixed r. Nondegeneracy requires the displayed scale factors "
               "to be nonzero. The Gaussian moment premise and fixed-g history can fail in real training."),
    terms=(),
    lean_identity="""
∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {r : ℕ} (Z : Fin r → Ω → ℝ) (sigma X etaA etaB rho q gi : ℝ),
  AdamPositions.StdNoise Z → 0 ≤ X →
  let U := fun w => sigma ^ 2 * X * ∑ k, Z k w ^ 2
  let d1 := fun w => -etaB * rho ^ 2 * gi * U w
  let gain := 1 + 2 * etaA * etaB * rho ^ 2 * q * X
  let d2 := fun w => d1 w * gain
  (∫ w, (d1 w) ^ 2 ∂volume =
      (etaB ^ 2 * rho ^ 4 * gi ^ 2) * (r * (r + 2) * (sigma ^ 2 * X) ^ 2)) ∧
  (∫ w, (d2 w) ^ 2 ∂volume =
      (etaB ^ 2 * rho ^ 4 * gi ^ 2) * (r * (r + 2) * (sigma ^ 2 * X) ^ 2) * gain ^ 2) ∧
  (∀ w, d1 w = (-etaB * rho ^ 2 * gi) * U w)
""",
)

LORA_ADAM_HISTORY = Claim(
    name="lora_adam_history",
    used_by="lora_structural_onset and the engine comparison test",
    statement=("Exact first executed Adam update from zero moments, written entrywise for gradient h: "
               "-eta*h/(|h|+epsilon). It is zero exactly when h is zero when eta is nonzero and epsilon is "
               "nonnegative, so B is live at step 1 while A remains zero at step 1. The displayed relative "
               "sign-error bound records the epsilon regime: epsilon/|h| must vanish for the sign limit. "
               "This does not cover changing-gradient moment histories or establish the engine's transient orders."),
    terms=(),
    lean_identity="""
∀ (eta eps h : ℝ), eta ≠ 0 → 0 ≤ eps →
  let step := -eta * h / (|h| + eps)
  (step = 0 ↔ h = 0) ∧
  (h ≠ 0 → step - (-eta * (h / |h|)) = eta * h * eps / (|h| * (|h| + eps)))
""",
)

LORA_ADAM_TWO_STEP = Claim(
    name="lora_adam_two_step",
    used_by="lora_two_step_orders and the onset.orders Adam comparison",
    statement=("Exact entrywise two-step Adam moment history for two successive gradients h0,h1, together with "
               "the epsilon-dependent first updates and adapter cross-term built by the first B and A updates. "
               "If the first A gradient dA and both learning rates are nonzero, A's step-2 update is "
               "nonzero; the cross-term factors exactly as etaA*etaB times a data-dependent coefficient, giving "
               "the 1-a-b width exponent when the coherent input contraction has exponent 1. The coefficient can "
               "vanish by cancellation, and the claimed exponent is conditional on it being width-order zero. "
               "Real training can violate the fixed-gradient/coefficient hypotheses."),
    terms=(),
    lean_identity="""
∀ (beta1 beta2 eps etaA etaB h0 h1 dA C : ℝ),
  0 ≤ beta1 → beta1 < 1 → 0 ≤ beta2 → beta2 < 1 → 0 ≤ eps →
  etaA ≠ 0 → etaB ≠ 0 → h0 ≠ 0 → dA ≠ 0 →
  let m1 := (1 - beta1) * h0
  let v1 := (1 - beta2) * h0 ^ 2
  let m2 := beta1 * m1 + (1 - beta1) * h1
  let v2 := beta2 * v1 + (1 - beta2) * h1 ^ 2
  let B1 := -etaB * h0 / (|h0| + eps)
  let A2 := -etaA * dA / (|dA| + eps)
  let cross := etaA * etaB * C
  m2 = (1 - beta1) * (beta1 * h0 + h1) ∧
  v2 = (1 - beta2) * (beta2 * h0 ^ 2 + h1 ^ 2) ∧
  B1 ≠ 0 ∧ A2 ≠ 0 ∧
  cross = etaA * etaB * C
""",
)

LORA_TWO_STEP_ORDERS = Claim(
    name="lora_two_step_orders",
    used_by=("tests/test_claims_lora_onset.py compares the two formulas with onset.orders for both SGD and Adam "
             "on lora_block; these are exponent identities, not a proof of the transient propagation-share model"),
    statement=("Closed-form exponent algebra for fixed rank r. If A entries have order n^-s, A and B learning-rate "
               "multipliers have orders n^-a and n^-b, then the step-1 adapter-output order is "
               "e1 = 1/2-s-b and the newly built step-2 order is e2 = 1-a-b. The theorem also records that squared "
               "nonzero amplitudes c1 and c2 are positive. It does not prove finite-width second moments, a Gaussian "
               "law, or that real SGD/Adam histories meet the noncancellation and Adam sign/epsilon regimes."),
    terms=(),
    lean_identity="""
∀ (s a b c1 c2 : ℝ), c1 ≠ 0 → c2 ≠ 0 →
  (1 / 2 - s - b = -(s + b - 1 / 2)) ∧
  (1 - a - b = -(a + b - 1)) ∧ 0 < c1 ^ 2 ∧ 0 < c2 ^ 2
""",
)

CLAIMS = (LORA_GAUSSIAN_PROJECTION_LAW, LORA_STRUCTURAL_ONSET, LORA_SGD_HISTORY,
          LORA_TWO_STEP_MOMENTS, LORA_ADAM_HISTORY, LORA_ADAM_TWO_STEP, LORA_TWO_STEP_ORDERS)
EXTRA_THEOREMS: tuple[str, ...] = ()

claim_exports(globals())
