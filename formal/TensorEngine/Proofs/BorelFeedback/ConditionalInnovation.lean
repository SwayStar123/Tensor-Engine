-- owner: S-G5sq
import TensorEngine.Proofs.Gaussian.AdaptiveQueries.GaussianSlice
import TensorEngine.Proofs.Programs.Measurable.CondLaw

open Finset MeasureTheory ProbabilityTheory
open scoped Matrix

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (unitFun measurable_unitFun)

/-- The unit innovation used in square resampling comes from the shared Gaussian slice law,
    with the direction evaluated separately at each measurable prefix. -/
lemma conditional_unit_innovation {Ω : Type*} [MeasurableSpace Ω] {n : ℕ}
    (μ : Measure Ω) [IsProbabilityMeasure μ] {w : Ω → Fin n → ℝ}
    (hw : Measurable w) (hunit : ∀ f, ∑ j, w f j ^ 2 = 1) :
    IndepFun Prod.fst (unitFun w) (μ.prod (stdPi n)) ∧
      (μ.prod (stdPi n)).map (unitFun w) = gaussianReal 0 1 := by
  have hm := measurable_unitFun hw
  have hMap :
      (μ.prod (stdPi n)).map (fun p => (p.1, unitFun w p)) = μ.prod (gaussianReal 0 1) := by
    have hid : μ.prod (gaussianReal 0 1) = (μ.prod (gaussianReal 0 1)).map
        (fun p : Ω × ℝ => (p.1,p.2)) := by
      rw [show (fun p : Ω × ℝ => (p.1,p.2)) = id from rfl, Measure.map_id]
    rw [hid]
    apply map_prod_congr μ _ _ (measurable_fst.prodMk hm) (by fun_prop)
    intro f
    have hw₂ : dotProduct (w f) (w f) = 1 := by simpa [dotProduct,pow_two] using hunit f
    have hDir : (stdPi n).map (dotProduct (w f)) = gaussianReal 0 1 := by
      have h := (Gaussian.AdaptiveQueries.gaussian_orthogonal_split
        (1 : Matrix (Fin n) (Fin n) ℝ) (by simp) (by simp) (w f) (by simp) hw₂).2
      simpa only [stdPi,stdG] using h
    have he (z : Fin n → ℝ) : unitFun w (f,z) = dotProduct (w f) z := by
      simp [unitFun,dotProduct,mul_comm]
    have hDot : Measurable (dotProduct (w f)) := by
      have ht : Measurable (fun z : Fin n → ℝ => unitFun w (f,z)) :=
        hm.comp (measurable_const.prodMk measurable_id)
      simpa only [he] using ht
    change (stdPi n).map (fun z => (f,unitFun w (f,z))) = (gaussianReal 0 1).map (Prod.mk f)
    simp only [he]
    change (stdPi n).map (Prod.mk f ∘ dotProduct (w f)) = (gaussianReal 0 1).map (Prod.mk f)
    rw [← Measure.map_map measurable_prodMk_left hDot, hDir]
  have hζ : (μ.prod (stdPi n)).map (unitFun w) = gaussianReal 0 1 := by
    have h := congrArg (Measure.map Prod.snd) hMap
    rwa [Measure.map_map measurable_snd (measurable_fst.prodMk hm), Measure.map_snd_prod,
      measure_univ, one_smul] at h
  refine ⟨?_,hζ⟩
  rw [indepFun_iff_map_prod_eq_prod_map_map measurable_fst.aemeasurable hm.aemeasurable,
    hζ, Measure.map_fst_prod, measure_univ, one_smul]
  exact hMap

end TensorEngine.BorelFeedback
