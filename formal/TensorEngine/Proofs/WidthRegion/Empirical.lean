import TensorEngine.Proofs.WidthRegion.Moments

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.WidthRegion

/-- Empirical raw moment (1/b) Σ z_j^m. -/
def emom (b : ℕ) (z : Fin b → ℝ) (m : ℕ) : ℝ := (∑ j, z j ^ m) / b

/-- Moment of the centred sample, (1/b) Σ (z_j - mean z)^l. -/
def cmom (b : ℕ) (z : Fin b → ℝ) (l : ℕ) : ℝ := (∑ j, (z j - (∑ k, z k) / b) ^ l) / b

/-- E_b (x + z_j - mean z)^d. -/
def qemp (d b : ℕ) (x : ℝ) (z : Fin b → ℝ) : ℝ := (∑ j, (x + (z j - (∑ k, z k) / b)) ^ d) / b

lemma cmom_eq (hb : 0 < b) (z : Fin b → ℝ) (l : ℕ) :
    cmom b z l = ∑ m ∈ range (l + 1), (-emom b z 1) ^ (l - m) * emom b z m * l.choose m := by
  have h1 : (∑ k, z k) / b = emom b z 1 := by simp [emom]
  unfold cmom
  simp_rw [h1, sub_eq_add_neg, add_pow]
  rw [Finset.sum_comm, Finset.sum_div]
  refine Finset.sum_congr rfl fun m _ => ?_
  unfold emom
  rw [← Finset.sum_mul, ← Finset.sum_mul, div_mul_eq_mul_div, div_mul_eq_mul_div]
  ring

lemma cmom_zero (hb : 0 < b) (z : Fin b → ℝ) : cmom b z 0 = 1 := by
  unfold cmom
  simp [hb.ne']

lemma cmom_one (hb : 0 < b) (z : Fin b → ℝ) : cmom b z 1 = 0 := by
  unfold cmom
  simp only [pow_one, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul]
  field_simp
  ring

/-- Bound on the centred-moment error from closeness of the raw moments. -/
def Kc (l : ℕ) : ℝ := 1 + ∑ m ∈ range l, l.choose m * (|gmom m| + 1)

lemma Kc_nonneg (l : ℕ) : 0 ≤ Kc l := by
  unfold Kc
  have : 0 ≤ ∑ m ∈ range l, (l.choose m : ℝ) * (|gmom m| + 1) :=
    Finset.sum_nonneg fun m _ => mul_nonneg (Nat.cast_nonneg _) (by positivity)
  linarith

lemma cmom_close (hb : 0 < b) (z : Fin b → ℝ) {τ : ℝ} (hτ0 : 0 ≤ τ) (hτ : τ ≤ 1) {l : ℕ}
    (hz : ∀ m ≤ l, |emom b z m - gmom m| ≤ τ) : |cmom b z l - gmom l| ≤ τ * Kc l := by
  have he1 : |emom b z 1| ≤ τ := by
    simpa [gmom_one] using hz 1 (by sorry)
  sorry

end TensorEngine.WidthRegion
