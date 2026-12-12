import TensorEngine.Proofs.Programs.Measurable.Design

open Finset

namespace TensorEngine.Programs.Measurable

/-- Zero-padding costs the ratio of padded to active width, already included in η. -/
lemma window_error {n r : ℕ} (hn : 0 < n) (hr : 0 < r)
    {η t b : ℝ} (ht : 0 < t) (hη : n*η ≤ (r:ℝ)/4)
    (F K G J : Fin n → ℝ) (hj : ∀ i, 0 ≤ J i) (hs : ∑ i, J i ≤ n*(η*t))
    (hk : ∀ i : Fin n, i.val < r → |K i - G i| ≤ J i)
    (hg : |winAvg r G - b| < 1/2*t) (hf : t ≤ |winAvg r F - b|) :
    η*t ≤ |(∑ i, if i.val < r then F i - K i else 0) / n| := by
  let δ := η*t
  have hn₀ : (0:ℝ) < n := Nat.cast_pos.2 hn
  have hr₀ : (0:ℝ) < r := Nat.cast_pos.2 hr
  have h : (n:ℝ)*δ ≤ (r:ℝ)*(t/4) := by
    unfold δ
    linarith [mul_le_mul_of_nonneg_right hη ht.le]
  have hJ : winAvg r J ≤ t/4 := by
    rw [winAvg,inv_mul_le_iff₀ hr₀]
    refine le_trans (sum_le_sum ?_) (hs.trans h)
    intro i _
    split
    · exact le_rfl
    exact hj _
  have hK : |winAvg r K - winAvg r G| ≤ t/4 := by
    rw [← winAvg_sub]
    exact (abs_winAvg_le _ _).trans ((winAvg_mono r hk).trans hJ)
  have he : t/4 ≤ |winAvg r F - winAvg r K| := by
    linarith [abs_sub_le (winAvg r F) (winAvg r K) b,abs_sub_le (winAvg r K) (winAvg r G) b]
  rw [← winAvg_sub,winAvg,abs_mul,abs_inv,Nat.abs_cast,le_inv_mul_iff₀ hr₀] at he
  rw [abs_div,Nat.abs_cast,le_div_iff₀' hn₀]
  exact h.trans he

end TensorEngine.Programs.Measurable
