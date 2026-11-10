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
    statement=("Lean, the executed heavy-ball run (`Rules.Actions.sgdBuf`, claim sgd_momentum) theta_K = theta_0 - lr "
               "Sum_{k<K} m_{k+1} on any gradient sequence g, 0 <= b < 1, step j < K: (a) replacing g_j by g_j + d "
               "changes theta_K by exactly -lr L d, L = Sum_{i<K-j} b^i = (1 - b^(K-j))/(1 - b): the run is affine in "
               "each step's gradient with that lifetime weight, with no distributional assumption; (b) (1 - 1/e) "
               "min(K - j, 1/(1 - b)) <= L <= min(K - j, 1/(1 - b)); (c) a square-integrable gradient innovation "
               "g_j = r + xi with E xi^2 = sigma^2 changes theta_K, against g_j = r, by a displacement of second moment "
               "(lr L sigma)^2: the RMS lifetime displacement of one step's batch noise is lr sigma L exactly. The frozen gradient law "
               "(gradients not depending on the parameter) is the premise, stated as `sde.INNOVATION_MODEL`; a "
               "parameter-dependent gradient damps L (tests/test_frozen_filter_lifetime.py). Heavy ball only: a "
               "bias-corrected EMA's weights, with the log factor inside the first filter memory, are not proved. The "
               "identity is the run without decay: decoupled decay multiplies the displacement by (1 - lr wd)^(K - j), "
               "of exponent 0 where it keeps its size (sde_decay_displacement); gradient-coupled L2 and any map after "
               "the step (a manifold, a constraint) are excluded by the guard."),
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
