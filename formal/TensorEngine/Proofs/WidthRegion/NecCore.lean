import TensorEngine.Proofs.WidthRegion.NecTail

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal
open TensorEngine.Programs (stdPi)

noncomputable section

namespace TensorEngine.WidthRegion

/-- The ±1 sign gate: h² ≡ 1, so the conditional variance is exactly 1. -/
def hSign (t : ℝ) : ℝ := if t < 0 then -1 else 1

lemma hSign_sq (t : ℝ) : hSign t ^ 2 = 1 := by
  unfold hSign
  split_ifs <;> norm_num

lemma hSign_mul (t : ℝ) : t * hSign t = |t| := by
  unfold hSign
  split_ifs with h
  · rw [abs_of_neg h]
    ring
  · rw [abs_of_nonneg (not_lt.1 h)]
    ring

lemma measurable_hSign : Measurable hSign :=
  Measurable.ite (measurableSet_lt measurable_id measurable_const) measurable_const measurable_const

lemma meanSq_hSign {a : ℕ} (ha : 0 < a) (g : Fin a → ℝ) : meanSq hSign g = 1 := by
  unfold meanSq
  simp only [hSign_sq, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  exact div_self (Nat.cast_ne_zero.2 ha.ne')

lemma meanProd_hSign {a : ℕ} (g : Fin a → ℝ) : meanProd hSign g = (∑ i, |g i|) / a := by
  unfold meanProd
  simp only [hSign_mul]

lemma mixture_hSign {a b : ℕ} (ha : 0 < a) (g : Fin a → ℝ) (z : Fin b → ℝ) (j : Fin b) :
    mixture hSign g z j = √((a : ℝ) / b) * ((∑ i, |g i|) / a) + (z j - (∑ k, z k) / b) := by
  unfold mixture
  rw [meanSq_hSign ha, meanProd_hSign, Real.sqrt_one, one_mul]

lemma centre_hSign (d : ℕ) (γ : ℝ) :
    centre hSign (fun x => x ^ d) γ = Qstar d (γ * absMean) := by
  unfold centre
  have h1 : ∫ t, t * hSign t ∂gaussianReal 0 1 = absMean := by
    simp only [hSign_mul]
    rfl
  have h2 : (∫ t, hSign t ^ 2 ∂gaussianReal 0 1).toNNReal = 1 := by
    simp [hSign_sq]
  rw [h1, h2]
  have h3 : gaussianReal (γ * absMean) 1 = (gaussianReal 0 1).map (fun t => t + γ * absMean) := by
    rw [gaussianReal_map_add_const, zero_add]
  rw [h3, integral_map (by fun_prop) (by fun_prop)]
  unfold Qstar
  simp_rw [add_comm (γ * absMean)]

/-- x^d - y^d ≥ (x - y) y^(d-1) in absolute value on the nonnegative reals. -/
lemma abs_pow_sub_pow_ge {d : ℕ} (hd : 1 ≤ d) {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) :
    |x - y| * y ^ (d - 1) ≤ |x ^ d - y ^ d| := by
  have hs : 0 ≤ ∑ i ∈ range d, x ^ i * y ^ (d - 1 - i) :=
    Finset.sum_nonneg fun i _ => mul_nonneg (pow_nonneg hx i) (pow_nonneg hy _)
  have hge : y ^ (d - 1) ≤ ∑ i ∈ range d, x ^ i * y ^ (d - 1 - i) := by
    obtain ⟨n, rfl⟩ : ∃ n, d = n + 1 := ⟨d - 1, by omega⟩
    rw [Finset.sum_range_succ']
    simp only [pow_zero, one_mul, Nat.add_sub_cancel, Nat.sub_zero]
    have : 0 ≤ ∑ i ∈ range n, x ^ (i + 1) * y ^ (n + 1 - 1 - (i + 1)) :=
      Finset.sum_nonneg fun i _ => mul_nonneg (pow_nonneg hx _) (pow_nonneg hy _)
    linarith
  rw [← geom_sum₂_mul, abs_mul, abs_of_nonneg hs]
  calc |x - y| * y ^ (d - 1) ≤ |x - y| * ∑ i ∈ range d, x ^ i * y ^ (d - 1 - i) :=
        mul_le_mul_of_nonneg_left hge (abs_nonneg _)
    _ = _ := mul_comm _ _

end TensorEngine.WidthRegion
