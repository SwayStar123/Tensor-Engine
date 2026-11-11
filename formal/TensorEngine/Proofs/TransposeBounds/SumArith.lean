/- The real arithmetic of P51 §4.5 (the sum of a site's transposed vectors): under the site width condition
   u / d ≤ ε² / (1024 J² (1 + R)), the Gram-event bounds on the complement and the span of the consumers' forward
   inputs give (1 − ε) D ≤ ‖g‖² ≤ (1 + R + ε) D and the radial bound (4.5). -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real

noncomputable section

namespace TensorEngine.TransposeBounds

/-- **Lower side.** ‖P_H^⊥ z‖² ≥ (d − r − 4√(du) − 4u) D with r ≤ u gives (1 − ε) D ≤ ‖z‖² / d. -/
theorem sum_lower_arith {d u r ε J R D L : ℝ} (hd : 0 < d) (hr0 : 0 ≤ r) (hru : r ≤ u) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hJ : 1 ≤ J) (hR : 0 ≤ R) (hsite : u / d ≤ ε ^ 2 / (1024 * J ^ 2 * (1 + R))) (hD : 0 ≤ D)
    (hL : (d - r - (4 * √(d * u) + 4 * u)) * D ≤ L) :
    (1 - ε) * D ≤ L / d := by
  sorry

/-- **Upper side.** The complement part at most (d + 4√(du) + 4u) D and the span part at most (√(Rd) + 8√(Ju))² D
    give ‖z‖² / d ≤ (1 + R + ε) D. -/
theorem sum_upper_arith {d u ε J R D Pn Qn : ℝ} (hd : 0 < d) (hu : 0 ≤ u) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hJ : 1 ≤ J) (hR : 0 ≤ R) (hsite : u / d ≤ ε ^ 2 / (1024 * J ^ 2 * (1 + R))) (hD : 0 ≤ D)
    (hP : Pn ≤ (d + 4 * √(d * u) + 4 * u) * D) (hQ : Qn ≤ (√(R * d) + 8 * √(J * u)) ^ 2 * D) :
    (Pn + Qn) / d ≤ (1 + R + ε) * D := by
  sorry

/-- **Radial side (4.5).** With the complement part Pn ≥ (d − r − 4√(du) − 4u) D, the inner product I with a vector
    y of the span (|y|² = Y) at most √(Y Qn) and at most (√(Rd) + 2√(Ju)) √(D Y):
    I² ≤ (1 − (1 − ε)/(1 + R)) Y (Pn + Qn). -/
theorem sum_angle_arith {d u r ε J R D Pn Qn I Y : ℝ} (hd : 0 < d) (hr0 : 0 ≤ r) (hru : r ≤ u) (hε : 0 < ε)
    (hε1 : ε ≤ 1) (hJ : 1 ≤ J) (hR : 0 ≤ R) (hsite : u / d ≤ ε ^ 2 / (1024 * J ^ 2 * (1 + R))) (hD : 0 ≤ D)
    (hY : 0 ≤ Y) (hQn : 0 ≤ Qn) (hP : (d - r - (4 * √(d * u) + 4 * u)) * D ≤ Pn)
    (hIQ : I ^ 2 ≤ Y * Qn) (hIC : I ^ 2 ≤ (√(R * d) + 2 * √(J * u)) ^ 2 * D * Y) :
    I ^ 2 ≤ (1 - (1 - ε) / (1 + R)) * Y * (Pn + Qn) := by
  sorry

end TensorEngine.TransposeBounds
