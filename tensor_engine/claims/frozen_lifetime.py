"""The lifetime of one step's gradient innovation through the executed heavy-ball SGD run at a frozen gradient law
(`sde.STEP_DIFFUSION_RESPONSE`, linear readouts). Lean: statements in `Generated/FrozenLifetime.lean`, proofs in
`Proofs/FrozenLifetime.lean`."""
from __future__ import annotations

from .core import Claim, PROBABILITY, claim_exports

AREA = "FrozenLifetime"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Moments.Variance", "TensorEngine.Proofs.UpdateActions.Sgd")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

SDE_FROZEN_LIFETIME = Claim(
    name="sde_frozen_lifetime",
    discharges=("linear step-diffusion response",),
    used_by=("sde.schedule: `linear step-diffusion response` for a frozen linear readout (`_frozen_linear_readout`) of a "
             "heavy-ball filter at constant lr, off the joint branch; the innovation is only required to have a second "
             "moment (Gaussian ones do, `sde.INNOVATION_MODEL`, stated at the use)"),
    statement=("Lean, the executed heavy-ball run theta_K = theta_0 - lr Sum_{k<K} m_{k+1}, constant lr, 0 <= b < 1, "
               "step j < K: affine in step j's gradient with weight L = (1 - b^(K-j))/(1 - b), (1 - 1/e) min(K - j, "
               "1/(1 - b)) <= L <= min(K - j, 1/(1 - b)); an innovation xi in L^2 with E xi^2 = sigma^2 displaces "
               "theta_K by RMS lr sigma L (> 0 for a Gaussian xi, sigma > 0). No decay or map after the step."),
    terms=(),
    lean_identity="(" + PROBABILITY + """
  (b lr θ0 r : ℝ) (g : ℕ → ℝ) (K j : ℕ) (ξ : Ω → ℝ) (σ : ℝ), 0 ≤ b → b < 1 → j < K → MemLp ξ 2 → ∫ ω, ξ ω ^ 2 = σ ^ 2 →
  (∀ δ : ℝ, θ0 - lr * ∑ k ∈ Finset.range K, Rules.Actions.sgdBuf b (Function.update g j (g j + δ)) (k + 1) =
      (θ0 - lr * ∑ k ∈ Finset.range K, Rules.Actions.sgdBuf b g (k + 1)) - lr * (∑ i ∈ Finset.range (K - j), b ^ i) * δ) ∧
  ∑ i ∈ Finset.range (K - j), b ^ i = (1 - b ^ (K - j)) / (1 - b) ∧
  ((1 - Real.exp (-1)) * min ((K - j : ℕ) : ℝ) (1 / (1 - b)) ≤ ∑ i ∈ Finset.range (K - j), b ^ i ∧
    ∑ i ∈ Finset.range (K - j), b ^ i ≤ min ((K - j : ℕ) : ℝ) (1 / (1 - b))) ∧
  ∫ ω, ((θ0 - lr * ∑ k ∈ Finset.range K, Rules.Actions.sgdBuf b (Function.update g j (r + ξ ω)) (k + 1)) -
      (θ0 - lr * ∑ k ∈ Finset.range K, Rules.Actions.sgdBuf b (Function.update g j r) (k + 1))) ^ 2 =
    (lr * ∑ i ∈ Finset.range (K - j), b ^ i) ^ 2 * σ ^ 2) ∧
∃ (Ω : Type) (_ : MeasureSpace Ω) (_ : IsProbabilityMeasure (volume : Measure Ω)) (ξ : Ω → ℝ) (σ : ℝ),
  MemLp ξ 2 ∧ ∫ ω, ξ ω ^ 2 = σ ^ 2 ∧ 0 < σ ∧
  ∃ (b lr θ0 r : ℝ) (g : ℕ → ℝ) (K j : ℕ), 0 ≤ b ∧ b < 1 ∧ j < K ∧ 0 < lr ∧
    0 < ∫ ω, ((θ0 - lr * ∑ k ∈ Finset.range K, Rules.Actions.sgdBuf b (Function.update g j (r + ξ ω)) (k + 1)) -
      (θ0 - lr * ∑ k ∈ Finset.range K, Rules.Actions.sgdBuf b (Function.update g j r) (k + 1))) ^ 2
""",
)

CLAIMS = (SDE_FROZEN_LIFETIME,)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
