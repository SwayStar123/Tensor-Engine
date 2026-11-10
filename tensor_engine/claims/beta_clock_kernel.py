"""Clock-level claim behind `sde.BETA_CLOCK_KEPT` (pro answer P47 6(d), reconciled in
`pro_answers_compare/P47.md`): a frozen EMA at a slow clock has a continuum kernel, so transferred scales share it.
Lean: statement in `Generated/BetaClockKernel.lean`, proof in `Proofs/BetaClockKernel.lean`."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "BetaClockKernel"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Analysis.SpecialFunctions.Pow.Real", "Mathlib.Analysis.SpecialFunctions.Log.Basic",
                                 "Mathlib.Analysis.SpecialFunctions.Exponential",
                                 "TensorEngine.OpsReal.Updates")
LEAN_OPENS: tuple[str, ...] = ()

SDE_BETA_CLOCK_EQUIVALENCE = Claim(
    name="sde_beta_clock_equivalence",
    used_by=("sde.BETA_CLOCK_KEPT, clock level: the executed frozen bias-corrected EMA weight `Ops.emaWeight` (and the "
             "uncorrected heavy-ball kernel) at 1 - beta = c h, the gap transfer torch_bridge.param_groups executes "
             "keeping c"),
    statement=("Lean: beta = 1 - c h, c h <= 1/2, 0 <= j <= k, t = k h, s = j h: heavy-ball kernel |beta^(k-j) - "
               "e^(-c(t-s))| <= 2 c h. With m = 1 - e^(-c delta) > 0, c h <= m/4, t >= delta: |emaWeight beta k j / h - "
               "c e^(-c(t-s)) / (1 - e^(-ct))| <= 4 c^2 (1/m + 1/m^2) h, so scales h, h' at one c are within C (h + h') "
               "at a common (t, s) (witness h = 1/100, h' = 1/200, t = 1, s = 1/2). Frozen linear filter only."),
    terms=(),
    lean_identity="""
(∀ (c h : ℝ) (k j : ℕ), 0 < c → 0 < h → c * h ≤ 1 / 2 → j ≤ k →
  |(1 - c * h) ^ (k - j) - Real.exp (-(c * ((k : ℝ) * h - j * h)))| ≤ 2 * (c * h)) ∧
(∀ (c h δ t s : ℝ) (k j : ℕ), 0 < c → 0 < h → 0 < δ →
  c * h ≤ (1 - Real.exp (-(c * δ))) / 4 → (k : ℝ) * h = t → (j : ℝ) * h = s → j ≤ k → δ ≤ t →
  |Ops.emaWeight (1 - c * h) k j / h - c * Real.exp (-(c * (t - s))) / (1 - Real.exp (-(c * t)))|
    ≤ 4 * c ^ 2 * (1 / (1 - Real.exp (-(c * δ))) + 1 / (1 - Real.exp (-(c * δ))) ^ 2) * h) ∧
(∀ (c h h' δ t s : ℝ) (k j k' j' : ℕ), 0 < c → 0 < h → 0 < h' → 0 < δ →
  c * h ≤ (1 - Real.exp (-(c * δ))) / 4 → c * h' ≤ (1 - Real.exp (-(c * δ))) / 4 →
  (k : ℝ) * h = t → (j : ℝ) * h = s → (k' : ℝ) * h' = t → (j' : ℝ) * h' = s → j ≤ k → j' ≤ k' → δ ≤ t →
  |Ops.emaWeight (1 - c * h) k j / h - Ops.emaWeight (1 - c * h') k' j' / h'|
    ≤ 4 * c ^ 2 * (1 / (1 - Real.exp (-(c * δ))) + 1 / (1 - Real.exp (-(c * δ))) ^ 2) * (h + h')) ∧
∃ (c h h' δ t s : ℝ) (k j k' j' : ℕ), h ≠ h' ∧ 0 < c ∧ 0 < h ∧ 0 < h' ∧ 0 < δ ∧
  c * h ≤ (1 - Real.exp (-(c * δ))) / 4 ∧ c * h' ≤ (1 - Real.exp (-(c * δ))) / 4 ∧
  (k : ℝ) * h = t ∧ (j : ℝ) * h = s ∧ (k' : ℝ) * h' = t ∧ (j' : ℝ) * h' = s ∧ j ≤ k ∧ j' ≤ k' ∧ δ ≤ t
""",
)

CLAIMS = (SDE_BETA_CLOCK_EQUIVALENCE,)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
