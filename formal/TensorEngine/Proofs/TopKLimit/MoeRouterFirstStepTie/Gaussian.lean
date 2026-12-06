import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.TopKLimit.MoeRouterFirstStepTie.Probability

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.TopKLimit.FirstStepTie

open Programs

/-- Empirical mean square. -/
def energy {n : ℕ} (a : Fin n → ℝ) : ℝ := (∑ i, a i ^ 2) / (n : ℝ)

theorem energy_nonneg {n : ℕ} (a : Fin n → ℝ) : 0 ≤ energy a :=
  div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _)

@[fun_prop] theorem measurable_energy {n : ℕ} : Measurable (@energy n) := by
  unfold energy
  fun_prop

theorem lintegral_energy {α : Type*} [MeasurableSpace α] {μ : Measure α}
    {n : ℕ} {a : α → Fin n → ℝ} (ha : Measurable a) :
    (∫⁻ x, ENNReal.ofReal (energy (a x)) ∂μ) =
      (∑ i, ∫⁻ x, ENNReal.ofReal (a x i ^ 2) ∂μ) / n := by
  by_cases hn : n = 0
  · subst n
    simp [energy]
  have hnR : (0 : ℝ) < n := by exact_mod_cast Nat.pos_of_ne_zero hn
  simp_rw [energy, div_eq_mul_inv,
    ENNReal.ofReal_mul (Finset.sum_nonneg fun _ _ => sq_nonneg _),
    ENNReal.ofReal_inv_of_pos hnR, ENNReal.ofReal_natCast]
  simp_rw [ENNReal.ofReal_sum_of_nonneg (fun _ _ => sq_nonneg _)]
  rw [lintegral_mul_const _ (by fun_prop), lintegral_finsetSum _ (by fun_prop)]

/-- Second moment of a centered Gaussian, in the nonnegative integral convention. -/
theorem gaussian_lintegral_sq (v : NNReal) :
    (∫⁻ z : ℝ, ENNReal.ofReal (z ^ 2) ∂gaussianReal 0 v) = v := by
  rw [← ofReal_integral_eq_lintegral_ofReal _ (.of_forall fun _ => sq_nonneg _),
    integral_sq_gaussianReal_zero, ENNReal.ofReal_coe_nnreal]
  simpa only [abs_pow, sq_abs] using Limits.integrable_abs_pow_gaussian 2 v

/-- Gaussian dot product, with arbitrary scaling, has second moment equal to the scaled
    squared coefficient norm. -/
theorem row_lintegral_sq {d : ℕ} (k : ℝ) (a : Fin d → ℝ) :
    (∫⁻ w, ENNReal.ofReal ((k * ∑ j, w j * a j) ^ 2) ∂Programs.stdPi d) =
      ENNReal.ofReal (k ^ 2 * ∑ j, a j ^ 2) := by
  rw [← lintegral_map (f := fun z : ℝ => ENNReal.ofReal (z ^ 2))
    (g := fun w : Fin d → ℝ => k * ∑ j, w j * a j) (by fun_prop) (by fun_prop)]
  simp_rw [mul_comm k]
  change (∫⁻ z : ℝ, ENNReal.ofReal (z ^ 2)
    ∂((Measure.pi fun _ : Fin d => gaussianReal 0 1).map _)) = _
  rw [Limits.map_row_gaussian, gaussian_lintegral_sq]
  rw [← ENNReal.ofReal_coe_nnreal, Real.coe_toNNReal _ (by positivity)]

/-- Rowwise version: a chosen row is standard Gaussian regardless of the other rows. -/
theorem matrix_row_lintegral_sq {m d : ℕ} (k : ℝ) (a : Fin d → ℝ) (i : Fin m) :
    (∫⁻ W, ENNReal.ofReal ((Ops.linear k W a i) ^ 2) ∂Limits.weightLaw m d) =
      ENNReal.ofReal (k ^ 2 * ∑ j, a j ^ 2) := by
  simp only [Ops.linear_apply]
  rw [← lintegral_map (f := fun (w : Fin d → ℝ) => ENNReal.ofReal (((∑ j, w j * a j) * k) ^ 2))
    (by fun_prop) (measurable_pi_apply i), Limits.weightLaw, (measurePreserving_eval _ i).map_eq]
  simpa only [mul_comm k, Programs.stdPi] using row_lintegral_sq k a

/-- A square width-scaled Gaussian layer preserves the input mean square in expectation. -/
theorem matrix_energy {n : ℕ} (a : Fin n → ℝ) :
    (∫⁻ W, ENNReal.ofReal (energy (Ops.linear (1 / Real.sqrt n) W a))
      ∂Limits.weightLaw n n) = ENNReal.ofReal (energy a) := by
  have hm : Measurable (fun W : Fin n → Fin n → ℝ => Ops.linear (1 / Real.sqrt n) W a) := by
    refine measurable_pi_lambda fun i => ?_
    simp only [Ops.linear_apply]
    fun_prop
  rw [lintegral_energy hm]
  simp_rw [matrix_row_lintegral_sq]
  by_cases hn : n = 0
  · subst n
    simp [energy]
  have hnR : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  have hnE : (n : ℝ≥0∞) ≠ 0 := by exact_mod_cast hn
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [mul_comm, ENNReal.mul_div_cancel_right hnE (by simp)]
  congr 1
  simp [energy, div_pow, Real.sq_sqrt (Nat.cast_nonneg n), div_eq_inv_mul]

@[fun_prop] theorem measurable_linear {α : Type*} [MeasurableSpace α] {m d : ℕ}
    (k : ℝ) {W : α → Fin m → Fin d → ℝ} {a : α → Fin d → ℝ}
    (hW : Measurable W) (ha : Measurable a) : Measurable (fun x => Ops.linear k (W x) (a x)) := by
  refine measurable_pi_lambda fun i => ?_
  simp only [Ops.linear_apply]
  fun_prop

theorem lintegral_linear_energy {α : Type*} [MeasurableSpace α] {μ : Measure α}
    {n : ℕ} {a : α → Fin n → ℝ} (ha : Measurable a) :
    (∫⁻ p, ENNReal.ofReal (energy (Ops.linear (1 / Real.sqrt n) p.2 (a p.1)))
      ∂(μ.prod (Limits.weightLaw n n))) = ∫⁻ x, ENNReal.ofReal (energy (a x)) ∂μ := by
  rw [lintegral_prod _ (by fun_prop)]
  simp_rw [matrix_energy]

theorem lintegral_router_square {α : Type*} [MeasurableSpace α] {μ : Measure α}
    {m n : ℕ} {a : α → Fin n → ℝ} (ha : Measurable a) (e : Fin m) (hn : 0 < n) :
    (∫⁻ p, ENNReal.ofReal ((Ops.linear (1 / (n : ℝ)) p.2 (a p.1) e) ^ 2)
      ∂(μ.prod (Limits.weightLaw m n))) =
        (∫⁻ x, ENNReal.ofReal (energy (a x)) ∂μ) / n := by
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  rw [lintegral_prod _ (by fun_prop)]
  simp_rw [matrix_row_lintegral_sq]
  have h (x : α) : (1 / (n : ℝ)) ^ 2 * ∑ j, a x j ^ 2 = energy (a x) * (n : ℝ)⁻¹ := by
    unfold energy
    ring
  simp_rw [h, ENNReal.ofReal_mul (energy_nonneg _), ENNReal.ofReal_inv_of_pos hnR,
    ENNReal.ofReal_natCast, lintegral_mul_const _ (by fun_prop : Measurable fun x => ENNReal.ofReal (energy (a x))),
    div_eq_mul_inv]

theorem independent_router_small {α : ℕ → Type*} [∀ n, MeasurableSpace (α n)]
    (μ : ∀ n, Measure (α n)) [∀ n, IsProbabilityMeasure (μ n)] {m : ℕ}
    {a : ∀ n, α n → Fin n → ℝ} (ha : ∀ n, Measurable (a n))
    (h : Tight μ (fun n x => energy (a n x))) (e : Fin m) :
    Programs.CvP (fun n => (μ n).prod (Limits.weightLaw m n))
      (fun n p => Ops.linear (1 / (n : ℝ)) p.2 (a n p.1) e) 0 := by
  apply small_of_truncations (T := fun n p => energy (a n p.1))
  intro δ hδ
  have ht := (tight_measurePreserving (P := fun n => (μ n).prod (Limits.weightLaw m n))
    (Q := μ) (f := fun _ p => p.1) (fun _ => measurePreserving_fst)
    (fun n => measurable_energy.comp (ha n))).mpr h
  obtain ⟨M, hM, htail⟩ := tight_pos_cutoff ht hδ
  let a' (n : ℕ) (x : α n) := if energy (a n x) < M then a n x else 0
  have ha' (n : ℕ) : Measurable (a' n) :=
    Measurable.ite (measurableSet_lt (measurable_energy.comp (ha n)) measurable_const) (ha n) measurable_const
  simp only [abs_of_nonneg (energy_nonneg _)]
  refine ⟨M, htail, (fun n p => Ops.linear (1 / (n : ℝ)) p.2 (a' n p.1) e), ?_, ?_⟩
  · apply small_of_sqMoment (C := M) (fun _ => by fun_prop)
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    rw [lintegral_router_square (ha' n) e hn,
      ENNReal.ofReal_div_of_pos (by exact_mod_cast hn : (0 : ℝ) < n), ENNReal.ofReal_natCast]
    apply ENNReal.div_le_div_right _ _
    calc
      _ ≤ ∫⁻ _ : α n, ENNReal.ofReal M ∂μ n := by
        apply lintegral_mono fun x => ENNReal.ofReal_le_ofReal ?_
        by_cases hx : energy (a n x) < M
        · simpa [a', hx] using hx.le
        · have hz : a' n x = 0 := if_neg hx
          rw [hz]
          simpa [energy] using hM.le
      _ = _ := by simp
  · intro n p hp
    simp [a', hp]

end TensorEngine.TopKLimit.FirstStepTie
