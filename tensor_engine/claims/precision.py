"""Precision laws (`precision/`): round-to-nearest stall and swamping, and the stochastic-rounding variance.

The grid is `formats.Format`'s: t significand bits (u = 2^-t), spacing `Precision.ulp t emin x` = 2^(floor(log2|x|) -
t + 1) for |x| >= 2^emin and the subnormal spacing 2^(emin - t + 1) below; x is representable when it is an integer
multiple of its own spacing (`Proofs/Precision/Defs.lean`). The grid has no largest element: overflow is outside the
claims.

Lean: statements generated into `formal/TensorEngine/Generated/Precision.lean`; proofs in
`formal/TensorEngine/Proofs/Precision.lean`."""
from __future__ import annotations

from .core import Bounds, F, PROBABILITY, Claim, claim_exports

AREA = "Precision"
LEAN_IMPORTS = (
    "Mathlib.Probability.Notation",
    "TensorEngine.Proofs.Precision.Defs",
)
LEAN_OPENS = ("MeasureTheory",)
EXTRA_THEOREMS = ("round_nearest_stall_witness", "stochastic_rounding_uniform_draw")

ROUND_NEAREST_STALL = Claim(
    name="round_nearest_stall",
    bounds=Bounds.EXACT,
    used_by=("precision.stagnation.stagnation (the sure-stall crossing |d| < stall u|w|), precision.stagnation.fixes "
             "(the fixes' sure-stall bounds), precision.accumulation._error (swamping: no term t is absorbed into the "
             "partial sum s while |t| > move u|s|)"),
    statement=("For a grid point w (t >= 1), a step d with |d| < stall u|w| leaves w the strictly nearest grid "
               "point to w + d (round to nearest returns w under any tie rule: the entry stalls, the term is "
               "absorbed). For a normal w (|w| >= 2^emin) the spacing lies in (u|w|, 2u|w|], so the half spacing "
               "lies in (u|w|/2, u|w|], and with |d| > move u|w| some grid point is strictly nearer than w (round "
               "to nearest moves). The move threshold is tight: at a normal power of two w = 2^e the spacing is "
               "2u|w|, and every 0 < d < move u|w| leaves w strictly nearest (round to nearest stalls). Overflow (w + d beyond the format's max) is outside the grid model."),
    terms=(),
    constants=(("stall", F(1, 2)), ("move", F(1))),
    lean_identity="""
∀ (t : ℕ) (emin : ℤ) (w d : ℝ), 1 ≤ t → Precision.OnGrid t emin w →
  let u : ℝ := ((2 : ℝ) ^ t)⁻¹
  (|d| < {k_stall} * u * |w| →
    ∀ g, Precision.OnGrid t emin g → g ≠ w → |(w + d) - w| < |(w + d) - g|) ∧
  ((2 : ℝ) ^ emin ≤ |w| →
    (u * |w| < Precision.ulp t emin w ∧ Precision.ulp t emin w ≤ 2 * u * |w|) ∧
    ({k_move} * u * |w| < |d| → ∃ g, Precision.OnGrid t emin g ∧ |(w + d) - g| < |(w + d) - w|)) ∧
  (∀ e : ℤ, emin ≤ e → w = (2 : ℝ) ^ e →
    Precision.ulp t emin w = 2 * u * |w| ∧
    (0 < d → d < {k_move} * u * |w| →
      ∀ g, Precision.OnGrid t emin g → g ≠ w → |(w + d) - w| < |(w + d) - g|))
""",
)

STOCHASTIC_ROUNDING_VARIANCE = Claim(
    name="stochastic_rounding_variance",
    bounds=Bounds.EXACT,
    used_by=("precision.rounding.sr_variance and rounding_variance (the exact variance), "
             "precision.rounding.RoundingNoise.variance and crossings (the bound)"),
    statement=("Stochastic rounding of x as `rounding.stochastic_round` computes it: a = floor(|x| / h) h and "
               "b = a + h for h the spacing at |x| (`rounding.neighbours`), then sign(x) b when U < (|x| - a) / h "
               "and sign(x) a otherwise, for a draw U with P(U < c) = c (the executed float64 `torch.rand` is uniform on "
               "{k 2^-53}, so P(U < c) = c holds exactly only where c = (|x| - a) / h is a multiple of 2^-53: for "
               "float32 / float64 x in the target format's normal range, `rounding.NORMAL_RANGE`; below it "
               "(a subnormal spacing far above |x|) c is finer and the executed variance differs). "
               "Every outcome is a grid point, a <= |x| < b with no grid magnitude strictly between, and SR is "
               "unbiased with variance (|x| - a)(b - |x|). For normal x (|x| >= 2^emin) and any grid point w, "
               "u|x| < b - a <= 2u|x| and the variance is at most linear u|x||x - w| and at most square u^2 |x|^2 "
               "(pointwise in x; `RoundingNoise` reads it at RMS values, `RMS_READING`)."),
    terms=(),
    constants=(("linear", F(2)), ("square", F(1))),
    lean_identity=PROBABILITY + """
  (t : ℕ) (emin : ℤ) (U : Ω → ℝ) (x w : ℝ), 1 ≤ t → Measurable U →
  (∀ c : ℝ, 0 ≤ c → c ≤ 1 → volume {ω | U ω < c} = ENNReal.ofReal c) →
  let h := Precision.ulp t emin x
  let a : ℝ := ⌊|x| / h⌋ * h
  let b := a + h
  let sign : ℝ := if x < 0 then -1 else 1
  let sr : Ω → ℝ := fun ω => sign * (if U ω < (|x| - a) / h then b else a)
  let u : ℝ := ((2 : ℝ) ^ t)⁻¹
  (∀ ω, Precision.OnGrid t emin (sr ω)) ∧ a ≤ |x| ∧ |x| < b ∧
  (∀ g, Precision.OnGrid t emin g → |g| ≤ a ∨ b ≤ |g|) ∧
  ∫ ω, sr ω = x ∧
  ∫ ω, (sr ω - x) ^ 2 = (|x| - a) * (b - |x|) ∧
  ((2 : ℝ) ^ emin ≤ |x| → Precision.OnGrid t emin w →
    u * |x| < b - a ∧ b - a ≤ 2 * u * |x| ∧
    (|x| - a) * (b - |x|) ≤ {k_linear} * u * |x| * |x - w| ∧
    (|x| - a) * (b - |x|) ≤ {k_square} * u ^ 2 * |x| ^ 2)
""",
    evaluator=lambda k, magnitude, low, high: (magnitude - low) * (high - magnitude),
)

CLAIMS = (ROUND_NEAREST_STALL, STOCHASTIC_ROUNDING_VARIANCE)

__all__ = claim_exports(globals())
