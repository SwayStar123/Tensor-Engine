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
    used_by=("sde.schedule: proves `linear step-diffusion response` for a frozen linear readout (`_frozen_linear_readout`) of a "
             "heavy-ball filter, off the joint branch, under Gaussian innovations with the innovation model stated at "
             "the use"),
    statement=("Lean, the executed heavy-ball run theta_K = theta_0 - lr Sum_{k<K} m_{k+1}, 0 <= b < 1, step j < K: "
               "affine in each step's gradient with weight L = (1 - b^(K-j))/(1 - b), (1 - 1/e) min(K - j, 1/(1 - b)) "
               "<= L <= min(K - j, 1/(1 - b)); an innovation of second moment sigma^2 displaces theta_K by "
               "RMS lr sigma L. "
               "Frozen law; no decay or map after the step."),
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
    (lr * ∑ i ∈ Finset.range (K - j), b ^ i) ^ 2 * σ ^ 2)
""",
)

CLAIMS = (SDE_FROZEN_LIFETIME,)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
