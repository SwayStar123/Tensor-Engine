/- The Gaussian matrix almost surely has all Gram-Schmidt residuals nonzero (task 41), hence `gsCols G` is almost
   surely orthogonal: `gsCols_mem_orthogonalGroup_ae`. A column misses a proper subspace of ℝⁿ with probability 1
   (`stdGaussian_subspace_null`: a Gaussian has no atom on a hyperplane), and column i is independent of the others. -/
import TensorEngine.Proofs.Programs.Univ.Haar.Defs

open MeasureTheory ProbabilityTheory InnerProductSpace WithLp

noncomputable section

namespace TensorEngine.Programs.Univ.Haar

variable {n : ℕ}

/-- A hyperplane is null for the standard Gaussian. -/
lemma stdGaussian_inner_null {w : E n} (hw : w ≠ 0) : stdGaussian (E n) {x | inner ℝ w x = 0} = 0 := by
  have h := IsGaussian.map_eq_gaussianReal (μ := stdGaussian (E n)) (innerSL ℝ w)
  rw [integral_strongDual_stdGaussian, variance_dual_stdGaussian, innerSL_apply_norm] at h
  have hv : (‖w‖ ^ 2).toNNReal ≠ 0 := by
    simpa [Real.toNNReal_eq_zero] using hw
  have := gaussianReal_absolutelyContinuous 0 hv
  have h0 : volume ({0} : Set ℝ) = 0 := Real.volume_singleton
  calc stdGaussian (E n) {x | inner ℝ w x = 0}
      = (stdGaussian (E n)).map (innerSL ℝ w) {0} := by
        rw [Measure.map_apply (innerSL ℝ w).continuous.measurable (measurableSet_singleton 0)]
        rfl
    _ = 0 := by rw [h]; exact this h0

/-- A proper subspace is null for the standard Gaussian. -/
lemma stdGaussian_subspace_null {W : Submodule ℝ (E n)} (hW : W ≠ ⊤) : stdGaussian (E n) W = 0 := by
  obtain ⟨w, hw, hw0⟩ := Submodule.exists_mem_ne_zero_of_ne_bot
    (mt (Submodule.orthogonal_eq_bot_iff).1 hW)
  refine measure_mono_null (fun x hx => ?_) (stdGaussian_inner_null hw0)
  exact Submodule.inner_left_of_mem_orthogonal hx hw

/-- A vanishing Gram-Schmidt residual puts the vector in the span of the earlier ones. -/
lemma mem_span_of_gramSchmidt_eq_zero {f : Fin n → E n} {i : Fin n} (h : gramSchmidt ℝ f i = 0) :
    f i ∈ Submodule.span ℝ (f '' Set.Iio i) := by
  rw [← span_gramSchmidt_Iio, gramSchmidt_def'' ℝ f i, h, zero_add]
  exact Submodule.sum_mem _ fun j hj =>
    Submodule.smul_mem _ _ (Submodule.subset_span ⟨j, Finset.mem_Iio.1 hj, rfl⟩)

/-- Gram-Schmidt residual i of independent N(0, I) columns is almost surely nonzero. -/
theorem gramSchmidt_ne_zero_ae (i : Fin n) :
    ∀ᵐ C ∂(Measure.pi fun _ : Fin n => stdGaussian (E n)), gramSchmidt ℝ C i ≠ 0 := by
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by have := i.pos; omega⟩
  let ν := stdGaussian (E (m + 1))
  let e := MeasurableEquiv.piFinSuccAbove (fun _ : Fin (m + 1) => E (m + 1)) i
  let B : Set (Fin (m + 1) → E (m + 1)) := {C | gramSchmidt ℝ C i = 0}
  have hB : MeasurableSet B := measurable_gramSchmidt (f := id)
    (fun j => measurable_pi_apply j) i (measurableSet_singleton 0)
  have hS : MeasurableSet (e.symm ⁻¹' B) := e.symm.measurable hB
  have slice (y : Fin m → E (m + 1)) : ν ((fun x => (x, y)) ⁻¹' (e.symm ⁻¹' B)) = 0 := by
    have hne : Submodule.span ℝ (Set.range y) ≠ ⊤ := by
      intro h
      have := finrank_range_le_card (R := ℝ) y
      rw [Set.finrank, h, finrank_top, finrank_euclideanSpace_fin] at this
      simp at this
    refine measure_mono_null (fun x hx => ?_) (stdGaussian_subspace_null hne)
    have hx' := mem_span_of_gramSchmidt_eq_zero (show gramSchmidt ℝ (Fin.insertNth i x y) i = 0 from hx)
    rw [Fin.insertNth_apply_same] at hx'
    refine Submodule.span_mono ?_ hx'
    rintro _ ⟨j, hj, rfl⟩
    obtain ⟨z, hz⟩ := Fin.exists_succAbove_eq (Set.mem_Iio.1 hj).ne
    exact ⟨z, by rw [← hz, Fin.insertNth_apply_succAbove]⟩
  have hμ : Measure.pi (fun _ : Fin (m + 1) => ν) B = 0 := by
    have hmp := measurePreserving_piFinSuccAbove (fun _ : Fin (m + 1) => ν) i
    have : e ⁻¹' (e.symm ⁻¹' B) = B := by
      ext C
      simp
    rw [← this, hmp.measure_preimage_equiv, Measure.prod_apply_symm hS]
    simp [slice]
  exact measure_eq_zero_iff_ae_notMem.1 hμ

end TensorEngine.Programs.Univ.Haar
