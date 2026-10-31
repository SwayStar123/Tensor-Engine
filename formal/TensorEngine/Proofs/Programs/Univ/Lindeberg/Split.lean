/- Lindeberg replacement (task 41), step 4: splitting one coordinate off a finite product of laws on ℝ.
   `split_coord`: ∫ g d(⊗ ν) = ∫ w', ∫ x, g (w' with coordinate j := x) dν_j dρ, where ρ = ⊗ (ν with ν_j := δ_0). -/
import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.MeasureTheory.Integral.Prod

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.Univ

variable {n : ℕ} (ν : Fin n → Measure ℝ) [∀ i, IsProbabilityMeasure (ν i)] (j : Fin n)

instance (i : Fin n) : IsProbabilityMeasure (Function.update ν j (Measure.dirac 0) i) := by
  by_cases h : i = j
  · subst h
    simpa using (inferInstance : IsProbabilityMeasure (Measure.dirac (0 : ℝ)))
  · simpa [h] using (inferInstance : IsProbabilityMeasure (ν i))

/-- The product law with coordinate j frozen at 0. -/
def frozenLaw : Measure (Fin n → ℝ) := Measure.pi (Function.update ν j (Measure.dirac 0))

instance : IsProbabilityMeasure (frozenLaw ν j) := by
  unfold frozenLaw
  infer_instance

lemma pi_eq_map_update : Measure.pi ν =
    ((frozenLaw ν j).prod (ν j)).map (fun q => Function.update q.1 j q.2) := by
  classical
  refine Measure.pi_eq fun s hs => ?_
  have hmeas : Measurable (fun q : (Fin n → ℝ) × ℝ => Function.update q.1 j q.2) :=
    measurable_update' (a := j)
  rw [Measure.map_apply hmeas (MeasurableSet.univ_pi hs)]
  have hpre : (fun q : (Fin n → ℝ) × ℝ => Function.update q.1 j q.2) ⁻¹' Set.univ.pi s
      = (Set.univ.pi (Function.update s j Set.univ)) ×ˢ s j := by
    ext ⟨w, x⟩
    simp only [Set.mem_preimage, Set.mem_pi, Set.mem_univ, true_implies, Set.mem_prod]
    constructor
    · intro h
      refine ⟨fun i => ?_, by simpa using h j⟩
      by_cases hij : i = j
      · subst hij
        simp
      · simpa [hij] using h i
    · rintro ⟨h1, h2⟩ i
      by_cases hij : i = j
      · subst hij
        simpa using h2
      · simpa [hij] using h1 i
  rw [hpre, Measure.prod_prod, frozenLaw, Measure.pi_pi]
  rw [← Finset.mul_prod_erase Finset.univ (fun i => ν i (s i)) (Finset.mem_univ j),
    ← Finset.mul_prod_erase Finset.univ (fun i => (Function.update ν j (Measure.dirac 0)) i
      (Function.update s j Set.univ i)) (Finset.mem_univ j)]
  simp only [Function.update_self, measure_univ, one_mul]
  rw [mul_comm]
  congr 1
  refine Finset.prod_congr rfl fun i hi => ?_
  simp [Finset.ne_of_mem_erase hi]

/-- Fubini over the frozen-coordinate law and the j-th law. -/
lemma split_coord {g : (Fin n → ℝ) → ℝ} (hg : Continuous g) (hint : Integrable g (Measure.pi ν)) :
    Integrable (fun w => ∫ x, g (Function.update w j x) ∂ν j) (frozenLaw ν j) ∧
      ∫ w, g w ∂Measure.pi ν = ∫ w, ∫ x, g (Function.update w j x) ∂ν j ∂frozenLaw ν j := by
  classical
  have hmeas : Measurable (fun q : (Fin n → ℝ) × ℝ => Function.update q.1 j q.2) := measurable_update'
  rw [pi_eq_map_update ν j] at hint ⊢
  have hI : Integrable (fun q : (Fin n → ℝ) × ℝ => g (Function.update q.1 j q.2))
      ((frozenLaw ν j).prod (ν j)) :=
    (integrable_map_measure hg.aestronglyMeasurable hmeas.aemeasurable).1 hint
  refine ⟨hI.integral_prod_left, ?_⟩
  rw [integral_map hmeas.aemeasurable hg.aestronglyMeasurable, integral_prod _ hI]

end TensorEngine.Programs.Univ
