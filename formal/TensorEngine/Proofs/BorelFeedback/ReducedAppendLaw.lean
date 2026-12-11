-- owner: S-G5sq
import TensorEngine.Proofs.Programs.Measurable.RestrictedStep
import TensorEngine.Proofs.Programs.Measurable.GaussShift

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs.Measurable (map_affine_gaussianReal measurable_gaussian_section)

/-- Appending independent nondegenerate scalar Gaussian noise gives the null sets of the
    old projected population marginal times Lebesgue measure, even if the mean reads extra coordinates. -/
lemma gaussian_append_null_sets {Ω U : Type*} [MeasurableSpace Ω] [MeasurableSpace U]
    (μ : Measure Ω) {u : Ω → U} (hu : Measurable u) {m : Ω → ℝ} (hm : Measurable m)
    {σ : ℝ} (hσ : σ ≠ 0) :
    let ν := (μ.prod (gaussianReal 0 1)).map (fun p => (u p.1, m p.1+σ*p.2))
    let η := (μ.map u).prod (volume : Measure ℝ)
    ν ≪ η ∧ η ≪ ν := by
  let f (p : Ω × ℝ) := (u p.1, m p.1 + σ*p.2)
  let q := (σ^2).toNNReal
  have hq : q ≠ 0 := (Real.toNNReal_pos.2 (sq_pos_of_ne_zero hσ)).ne'
  have hf : Measurable f := (hu.comp measurable_fst).prodMk
    ((hm.comp measurable_fst).add (measurable_snd.const_mul _))
  change (μ.prod (gaussianReal 0 1)).map f ≪ (μ.map u).prod volume ∧ _
  have hNull (B : Set (U × ℝ)) (hB : MeasurableSet B) :
      (μ.prod (gaussianReal 0 1)).map f B = 0 ↔ (μ.map u).prod volume B = 0 := by
    let A (x : Ω) := gaussianReal (m x) q (Prod.mk (u x) ⁻¹' B)
    let C (v : U) := (volume : Measure ℝ) (Prod.mk v ⁻¹' B)
    have hCm : Measurable C := measurable_measure_prodMk_left hB
    have hAm : Measurable A := by
      have hT : MeasurableSet ((fun p : Ω × ℝ => (u p.1,p.2)) ⁻¹' B) :=
        hB.preimage ((hu.comp measurable_fst).prodMk measurable_snd)
      exact measurable_gaussian_section hm hq hT
    have hA : (μ.prod (gaussianReal 0 1)).map f B = ∫⁻ x, A x ∂μ := by
      rw [Measure.map_apply hf hB, Measure.prod_apply (hB.preimage hf)]
      refine lintegral_congr fun x => ?_
      have hx : MeasurableSet (Prod.mk (u x) ⁻¹' B) := measurable_prodMk_left hB
      have hmZ : Measurable (fun z : ℝ => m x + σ*z) := by fun_prop
      rw [show Prod.mk x ⁻¹' (f ⁻¹' B) =
          (fun z => m x + σ*z) ⁻¹' (Prod.mk (u x) ⁻¹' B) by rfl,
        ← Measure.map_apply (μ := gaussianReal 0 1) hmZ hx,
        map_affine_gaussianReal] <;> rfl
    have hC : (μ.map u).prod volume B = ∫⁻ x, C (u x) ∂μ := by
      rw [Measure.prod_apply hB]
      exact lintegral_map hCm hu
    rw [hA,hC,lintegral_eq_zero_iff hAm]
    change A =ᵐ[μ] 0 ↔ (∫⁻ x, (C ∘ u) x ∂μ) = 0
    rw [lintegral_eq_zero_iff (hCm.comp hu)]
    exact ⟨fun h => h.mono fun x hx => gaussianReal_absolutelyContinuous' (m x) hq hx,
      fun h => h.mono fun x hx => gaussianReal_absolutelyContinuous (m x) hq hx⟩
  exact ⟨Measure.AbsolutelyContinuous.mk fun B hB => (hNull B hB).2,
    Measure.AbsolutelyContinuous.mk fun B hB => (hNull B hB).1⟩

end TensorEngine.BorelFeedback
