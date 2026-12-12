import TensorEngine.Proofs.Programs.Measurable.Design

open Finset

namespace TensorEngine.Programs.Measurable

/-- Both the kernel error and the centered fresh trial use the active denominator. -/
lemma window_error {n r : ℕ} {t b : ℝ} (ht : 0 < t) (F K G J : Fin n → ℝ)
    (hJ : winAvg r J ≤ t/4) (hk : ∀ i : Fin n, i.val < r → |K i - G i| ≤ J i)
    (hg : |winAvg r G - b| < 1/2*t) (hf : t ≤ |winAvg r F - b|) :
    1/4*t ≤ |(∑ i, if i.val < r then F i - K i else 0) / r| := by
  have hK : |winAvg r K - winAvg r G| ≤ t/4 := by
    rw [← winAvg_sub]
    exact (abs_winAvg_le _ _).trans ((winAvg_mono r hk).trans hJ)
  have he : t/4 ≤ |winAvg r F - winAvg r K| := by
    linarith [abs_sub_le (winAvg r F) (winAvg r K) b,abs_sub_le (winAvg r K) (winAvg r G) b]
  rw [← winAvg_sub,winAvg] at he
  rw [show 1/4*t = t/4 by ring, div_eq_inv_mul (∑ i, if i.val < r then F i - K i else 0)]
  exact he

end TensorEngine.Programs.Measurable
