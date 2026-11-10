"""Clock-level claim behind `sde.BETA_CLOCK_KEPT` and `sde.SLOW_MEMORY_RESPONSE` (pro answer P47 6(d), reconciled in
`pro_answers_compare/P47.md`): a frozen EMA at a slow clock has a continuum kernel, so transferred scales share it.
Lean: statement in `Generated/BetaClockKernel.lean`, proof in `Proofs/BetaClockKernel.lean`."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "BetaClockKernel"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Analysis.SpecialFunctions.Pow.Real", "Mathlib.Analysis.SpecialFunctions.Log.Basic",
                                 "Mathlib.Analysis.SpecialFunctions.Exponential")
LEAN_OPENS: tuple[str, ...] = ()

SDE_BETA_CLOCK_EQUIVALENCE = Claim(
    name="sde_beta_clock_equivalence",
    used_by=("sde.BETA_CLOCK_KEPT, clock level: the frozen bias-corrected EMA (and the uncorrected heavy-ball "
             "kernel) at 1 - beta = c h, the gap transfer torch_bridge.param_groups executes keeping c; "
             "special case of sde.SLOW_MEMORY_RESPONSE"),
    statement=("Lean: with beta = 1 - c h, c h <= 1/2, 0 <= j <= k: the heavy-ball kernel |beta^(k-j) - "
               "e^(-c(t-s))| <= 2 c h (t = k h, s = j h). With m = 1 - e^(-c delta) > 0, c h <= m/4, t >= delta, "
               "the bias-corrected EMA weight a_kj = (1 - beta) beta^(k-j) / (1 - beta^k) satisfies |a_kj / h - "
               "c e^(-c(t-s)) / (1 - e^(-ct))| <= 4 c^2 (1/m + 1/m^2) h. Hence two scales h, h' at the same c "
               "(1 - beta transferred by h'/h) have frozen kernels within C (h + h') of each other at every "
               "common (t, s). Frozen, linear filter only: the moving-parameter joint limit and any nonlinear "
               "readout's weak error are not claimed; no fast-clock (c h^a) analogue is proved."),
    terms=(),
    lean_identity="""
(∀ (c h : ℝ) (k j : ℕ), 0 < c → 0 < h → c * h ≤ 1 / 2 → j ≤ k →
  |(1 - c * h) ^ (k - j) - Real.exp (-(c * ((k : ℝ) * h - j * h)))| ≤ 2 * (c * h)) ∧
(∀ (c h δ t s : ℝ) (k j : ℕ), 0 < c → 0 < h → 0 < δ →
  c * h ≤ (1 - Real.exp (-(c * δ))) / 4 → (k : ℝ) * h = t → (j : ℝ) * h = s → j ≤ k → δ ≤ t →
  |c * h * (1 - c * h) ^ (k - j) / (1 - (1 - c * h) ^ k) / h - c * Real.exp (-(c * (t - s))) / (1 - Real.exp (-(c * t)))|
    ≤ 4 * c ^ 2 * (1 / (1 - Real.exp (-(c * δ))) + 1 / (1 - Real.exp (-(c * δ))) ^ 2) * h) ∧
(∀ (c h h' δ t s : ℝ) (k j k' j' : ℕ), 0 < c → 0 < h → 0 < h' → 0 < δ →
  c * h ≤ (1 - Real.exp (-(c * δ))) / 4 → c * h' ≤ (1 - Real.exp (-(c * δ))) / 4 →
  (k : ℝ) * h = t → (j : ℝ) * h = s → (k' : ℝ) * h' = t → (j' : ℝ) * h' = s → j ≤ k → j' ≤ k' → δ ≤ t →
  |c * h * (1 - c * h) ^ (k - j) / (1 - (1 - c * h) ^ k) / h -
      c * h' * (1 - c * h') ^ (k' - j') / (1 - (1 - c * h') ^ k') / h'|
    ≤ 4 * c ^ 2 * (1 / (1 - Real.exp (-(c * δ))) + 1 / (1 - Real.exp (-(c * δ))) ^ 2) * (h + h')) ∧
∃ (c h δ t s : ℝ) (k j : ℕ), 0 < c ∧ 0 < h ∧ 0 < δ ∧ c * h ≤ (1 - Real.exp (-(c * δ))) / 4 ∧
  (k : ℝ) * h = t ∧ (j : ℝ) * h = s ∧ j ≤ k ∧ δ ≤ t
""",
)

CLAIMS = (SDE_BETA_CLOCK_EQUIVALENCE,)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
