import TensorEngine.Proofs.TopKLimit.MoeRouterFirstStepTie.Energy
import TensorEngine.Proofs.TopKLimit.MoeRouterFirstStepTie.Optimizer

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.TopKLimit.FirstStepTie

/-- Input stream after applying an entrywise update to U. -/
def streamStep {n : ℕ} (act ρ : ℝ → ℝ) (U g : Fin n → Fin 2 → ℝ)
    (x : Fin 2 → ℝ) : Fin n → ℝ :=
  fun i => act (∑ l, (U i l - ρ (g i l)) * x l)

@[fun_prop] theorem measurable_streamStep {α : Type*} [MeasurableSpace α] {n : ℕ}
    {act ρ : ℝ → ℝ} (ha : Measurable act) (hρ : Measurable ρ)
    {U g : α → Fin n → Fin 2 → ℝ} (hU : Measurable U) (hg : Measurable g)
    (x : Fin 2 → ℝ) : Measurable (fun p => streamStep act ρ (U p) (g p) x) := by
  unfold streamStep
  fun_prop

theorem rms_streamStep_sub {n : ℕ} {act ρ : ℝ → ℝ} {L K : NNReal}
    (ha : LipschitzWith L act) (hρ : LipschitzWith K ρ) (U g g₀ : Fin n → Fin 2 → ℝ)
    (x : Fin 2 → ℝ) :
    rms (fun i => streamStep act ρ U g x i - streamStep act ρ U g₀ x i) ≤
      ((L : ℝ) * K) * ∑ l, |x l| * rms (fun i => g i l - g₀ i l) := by
  have ha' (a b : ℝ) : |act a - act b| ≤ (L : ℝ) * |a - b| := by
    simpa only [Real.dist_eq] using ha.dist_le_mul a b
  have hρ' (a b : ℝ) : |ρ a - ρ b| ≤ (K : ℝ) * |a - b| := by
    simpa only [Real.dist_eq] using hρ.dist_le_mul a b
  calc
    _ ≤ rms (fun i => ((L : ℝ) * K) * ∑ l, |x l| * |g i l - g₀ i l|) := by
      apply rms_mono
      intro i
      have hn : 0 ≤ ((L : ℝ) * K) * ∑ l, |x l| * |g i l - g₀ i l| :=
        mul_nonneg (mul_nonneg L.coe_nonneg K.coe_nonneg)
          (Finset.sum_nonneg fun _ _ => mul_nonneg (abs_nonneg _) (abs_nonneg _))
      rw [abs_of_nonneg hn]
      unfold streamStep
      apply (ha' _ _).trans
      have hsum : (∑ l, (U i l - ρ (g i l)) * x l) - (∑ l, (U i l - ρ (g₀ i l)) * x l) =
          ∑ l, (ρ (g i l) - ρ (g₀ i l)) * (-x l) := by
        rw [← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun _ _ => by ring
      rw [hsum]
      refine (mul_le_mul_of_nonneg_left (Finset.abs_sum_le_sum_abs _ _) L.coe_nonneg).trans ?_
      simp_rw [abs_mul, abs_neg]
      rw [mul_assoc, Finset.mul_sum _ _ (K : ℝ)]
      apply mul_le_mul_of_nonneg_left _ L.coe_nonneg
      exact Finset.sum_le_sum fun l _ => by
        exact (mul_le_mul_of_nonneg_right (hρ' _ _) (abs_nonneg _)).trans_eq (by ring)
    _ ≤ _ := by
      rw [rms_smul, abs_of_nonneg (by positivity)]
      apply mul_le_mul_of_nonneg_left _ (by positivity)
      refine (rms_sum_le _ _).trans ?_
      apply Finset.sum_le_sum
      intro i _
      rw [rms_smul, abs_abs]
      simp only [rms, energy, sq_abs] <;> exact le_rfl

theorem rms_step_row {n : ℕ} {ρ : ℝ → ℝ} {K : NNReal} (hρ : LipschitzWith K ρ)
    (hρ0 : ρ 0 = 0) (g : Fin n → ℝ) :
    rms (fun i => ρ (g i)) ≤ (K : ℝ) * rms g := by
  calc
    _ ≤ rms (fun i => (K : ℝ) * g i) := by
      apply rms_mono
      intro i
      rw [abs_mul, abs_of_nonneg K.coe_nonneg]
      simpa only [Real.dist_eq, hρ0, sub_zero] using hρ.dist_le_mul (g i) 0
    _ = _ := by rw [rms_smul, abs_of_nonneg K.coe_nonneg]

theorem abs_average_mul_le_absolute {n : ℕ} (a b : Fin n → ℝ) :
    |(1 / (n : ℝ)) * ∑ i, a i * b i| ≤ rms a * rms b := by
  rw [one_div, ← div_eq_inv_mul]
  exact abs_average_mul_le _ _

end TensorEngine.TopKLimit.FirstStepTie
