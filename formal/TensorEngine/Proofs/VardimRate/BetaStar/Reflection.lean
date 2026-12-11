-- owner: S-G9
import TensorEngine.Proofs.VardimRate.TransposeExponent

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- Spike retention for a fresh square Gaussian draw, with its first row separated. -/
theorem square_reflection {n : ℕ} (hn : 16 ≤ n+1) (h : Fin (n+1) → ℝ) (hh : 0 ≤ h 0) :
    let row : Measure (Fin (n+1) → ℝ) := Measure.pi fun _ => gaussianReal 0 (1 / (n+1) : NNReal)
    let μ := row.prod (Measure.pi fun _ : Fin n => row)
    (1/4 : ℝ≥0∞) ≤ μ {x | let A : Matrix (Fin (n+1)) (Fin (n+1)) ℝ := Fin.cons (α := fun _ : Fin (n+1) => Fin (n+1) → ℝ) x.1 x.2
      (1/2 : ℝ) * h 0 ≤ (A * A.transpose).mulVec h 0} := by
  let row : Measure (Fin (n+1) → ℝ) := Measure.pi fun _ => gaussianReal 0 (1 / (n+1) : NNReal)
  let rest := Measure.pi fun _ : Fin n => row
  let μ := row.prod rest
  let f (r : Fin n → Fin (n+1) → ℝ) : Fin (n+1) → ℝ :=
    fun j => ∑ i ∈ univ.erase 0, Fin.cons (α := fun _ : Fin (n+1) => Fin (n+1) → ℝ) 0 r i j * h i
  have hf : Measurable f := by
    refine Measurable.of_eval fun j => Finset.measurable_sum _ fun i _ => ?_
    refine Fin.cases ?_ (fun k => ?_) i
    · simp
    · exact ((measurable_pi_apply j).comp (measurable_pi_apply k)).mul_const _
  have hs : row.map (fun v => -v) = row := by
    change (Measure.pi fun _ : Fin (n+1) => gaussianReal 0 (1 / (n+1) : NNReal)).map
      (fun v j => -v j) = row
    rw [Measure.pi_map_pi (f := fun _ (x : ℝ) => -x) (fun _ => measurable_neg.aemeasurable)]
    simp only [row, gaussianReal_map_neg, neg_zero]
  have hμs : μ.map (fun x => -x.1) = μ.map Prod.fst := by
    rw [show (fun x : (Fin (n+1) → ℝ) × (Fin n → Fin (n+1) → ℝ) => -x.1) =
        (fun v : Fin (n+1) → ℝ => -v) ∘ Prod.fst from rfl,
      ← Measure.map_map measurable_neg measurable_fst]
    rw [(measurePreserving_fst (μ := row) (ν := rest)).map_eq, hs]
  have hi : IndepFun Prod.fst Prod.snd μ :=
    indepFun_prod (μ := row) (ν := rest) measurable_id measurable_id
  have hpos := VardimRate.reflection_half μ measurable_fst measurable_snd hf
    (B := Set.univ) MeasurableSet.univ hi hμs (1/2)
  simp only [Set.mem_univ, true_and] at hpos
  have hlarge : (1/2 : ℝ≥0∞) ≤ μ {x | (1/2 : ℝ) ≤ ∑ j, x.1 j ^ 2} := by
    change _ ≤ μ (Prod.fst ⁻¹' {v | (1/2 : ℝ) ≤ ∑ j, v j ^ 2})
    rw [← Measure.map_apply measurable_fst
      (measurableSet_le measurable_const (Finset.measurable_sum _ fun j _ =>
        (measurable_pi_apply j).pow_const 2)), (measurePreserving_fst (μ := row) (ν := rest)).map_eq]
    simpa only [row, Nat.cast_add_one] using VardimRate.gaussian_sqnorm_half hn
  have hincl : {x : (Fin (n+1) → ℝ) × (Fin n → Fin (n+1) → ℝ) | 0 ≤ ∑ j, x.1 j * f x.2 j ∧ (1/2 : ℝ) ≤ ∑ j, x.1 j ^ 2} ⊆
      {x | let A : Matrix (Fin (n+1)) (Fin (n+1)) ℝ := Fin.cons (α := fun _ : Fin (n+1) => Fin (n+1) → ℝ) x.1 x.2
        (1/2 : ℝ) * h 0 ≤ (A * A.transpose).mulVec h 0} := by
    intro x ⟨hcross, hnorm⟩
    let A : Matrix (Fin (n+1)) (Fin (n+1)) ℝ := Fin.cons x.1 x.2
    change (1/2 : ℝ) * h 0 ≤ (A * Matrix.transpose A).mulVec h 0
    rw [VardimRate.aat_row_eq]
    simp only [A, Fin.cons_zero]
    have heq : ∀ i ∈ univ.erase (0 : Fin (n+1)), ∀ j : Fin (n+1),
        Fin.cons (α := fun _ : Fin (n+1) => Fin (n+1) → ℝ) x.1 x.2 i j = Fin.cons (α := fun _ : Fin (n+1) => Fin (n+1) → ℝ) 0 x.2 i j := by
      intro i hi j
      refine Fin.cases ?_ (fun _ _ => rfl) i hi
      simp
    have hsum : ∀ j : Fin (n+1), (∑ i ∈ univ.erase 0, Fin.cons (α := fun _ : Fin (n+1) => Fin (n+1) → ℝ) x.1 x.2 i j * h i) = f x.2 j := by
      intro j
      exact sum_congr rfl fun i hi => congrArg (· * h i) (heq i hi j)
    simp_rw [hsum]
    exact (mul_le_mul_of_nonneg_right hnorm hh).trans (le_add_of_nonneg_right hcross)
  refine (le_trans ?_ (measure_mono hincl))
  have h := mul_le_mul' (le_refl (1/2 : ℝ≥0∞)) (hlarge.trans hpos)
  rwa [← mul_assoc, show (1/2 : ℝ≥0∞) * (1/2) = 1/4 by rw [one_div, ← ENNReal.mul_inv (by simp) (by simp)]; norm_num,
    show (1/2 : ℝ≥0∞) * 2 = 1 by rw [one_div, ENNReal.inv_mul_cancel (by norm_num) (by norm_num)], one_mul] at h

end TensorEngine.VardimReal.BetaStar
