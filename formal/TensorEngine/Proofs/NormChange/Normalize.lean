/- Lemma N (P448 T3 R5): ‖a/‖a‖ − b/‖b‖‖ ≤ 2‖a − b‖ / max(‖a‖, ‖b‖) in any real normed space, zero vectors included
   (0⁻¹ = 0 and x / 0 = 0). -/
import Mathlib.Analysis.Normed.Module.Basic

namespace TensorEngine.NormChange

/-- With ‖a‖ ≥ ‖b‖ > 0: a/‖a‖ − b/‖b‖ = (a − b)/‖a‖ + b (‖b‖ − ‖a‖)/(‖a‖ ‖b‖), whose second term has norm
    |‖b‖ − ‖a‖| / ‖a‖ ≤ ‖a − b‖ / ‖a‖; b = 0 gives 1 ≤ 2, a = b = 0 gives 0 ≤ 0. -/
theorem normalize_sub_le {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (a b : E) :
    ‖‖a‖⁻¹ • a - ‖b‖⁻¹ • b‖ ≤ 2 * ‖a - b‖ / max ‖a‖ ‖b‖ := by
  sorry

end TensorEngine.NormChange
