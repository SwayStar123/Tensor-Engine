"""Sums of many terms: the mean-plus-noise identity behind every `rules.sum_gains`.

Lean: statements generated into `formal/TensorEngine/Generated/Sums.lean`; proofs in
`formal/TensorEngine/Proofs/Sums.lean`."""
from __future__ import annotations

from .core import F, Claim, PROBABILITY

AREA = "Sums"

SUM_OF_MEAN_PLUS_NOISE = Claim(
    name="sum_of_mean_plus_noise",
    used_by="rules.sum_gains (every sum: aligned / independent / diluted), rules.init_gain",
    statement=("For K terms m + xi_j with xi_j independent, mean zero, second moment s^2: "
               "E[(sum_j (m + xi_j))^2] = K^2 m^2 + K s^2 (the sum as executed: `Ops.sumFin`). In exponents "
               "(K = N^k, m = N^mean, s = N^noise) the sum's scale is max(k + mean, k/2 + noise)."),
    terms=((("size", F(1)), ("mean", F(1))), (("size", F(1, 2)), ("noise", F(1)))),
    lean_identity=PROBABILITY + """
  (K : ℕ) (m s : ℝ) (ξ : Fin K → Ω → ℝ),
  (∀ j, MemLp (ξ j) 2) →
  iIndepFun ξ →
  (∀ j, ∫ ω, ξ j ω = 0) →
  (∀ j, ∫ ω, (ξ j ω) ^ 2 = s ^ 2) →
  ∫ ω, (Ops.sumFin K fun j => m + ξ j ω) ^ 2 = (K : ℝ) ^ 2 * m ^ 2 + (K : ℝ) * s ^ 2
""",
    lean_scaling="""
∀ (N k μ σ : ℝ), 0 < N →
  (N ^ k) ^ 2 * (N ^ μ) ^ 2 + N ^ k * (N ^ σ) ^ 2
    = (N ^ ({c0_size} * k + {c0_mean} * μ)) ^ 2 + (N ^ ({c1_size} * k + {c1_noise} * σ)) ^ 2
""",
)

CLAIMS = (SUM_OF_MEAN_PLUS_NOISE,)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ("Ops.sumFin_eq_sum",)

# the claims, exported by name from `tensor_engine.claims`
__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]
