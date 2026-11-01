/- Regression normal equations of the actual common-dimension-class correction. -/
import TensorEngine.Proofs.Blocks.CDCZdotNormal
import TensorEngine.Proofs.Blocks.CDCFactorMoments
import TensorEngine.Proofs.Blocks.CDCScalarMoments

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

lemma integrable_history_test (hPL : BlockPL S.blocks) {K : ℕ} (c : C) (a : Fin D)
    (ha : a.val < S.size c) {f : (Fin K → ℝ) → ℝ} (hf : PLx f) :
    Integrable (fun ξ => f (S.history c (blockZ S.blocks K ξ) a)) (stdPi (K * (D * D))) := by
  have hh := integrable_blockTest_limit hPL (channelTest_pl c (⟨a.val, ha⟩ : Fin (S.size c)) hf)
  have hcast : Fin.castLE (S.size_le c) (⟨a.val, ha⟩ : Fin (S.size c)) = a := Fin.ext rfl
  simpa only [channelTest, hcast] using hh

lemma integral_input_dotTest_eq_sum (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) (i : ℕ) (a : Fin D) (ha : a.val < S.blocks.outD k) :
    (∫ ξ, scalarInput S K i (S.history (S.outputClass k) (blockZ S.blocks K ξ) a) *
      dotTest S k (S.history (S.outputClass k) (blockZ S.blocks K ξ) a)
      ∂stdPi (K * (D * D))) =
      ∑ t : Fin k, if cls S.mat S.tr t = oppClass S.mat S.tr k then
        directionCoeff S k ⟨0, S.hD⟩ t *
          ∫ ξ, scalarInput S K i (S.history (S.outputClass k) (blockZ S.blocks K ξ) a) *
            scalarDirection S K t (S.history (S.outputClass k) (blockZ S.blocks K ξ) a)
            ∂stdPi (K * (D * D)) else 0 := by
  have hi (t : Fin k) : Integrable (fun ξ =>
      scalarInput S K i (S.history (S.outputClass k) (blockZ S.blocks K ξ) a) *
        (if cls S.mat S.tr t = oppClass S.mat S.tr k then
          directionCoeff S k ⟨0, S.hD⟩ t *
            scalarDirection S K t (S.history (S.outputClass k) (blockZ S.blocks K ξ) a) else 0))
      (stdPi (K * (D * D))) := by
    split_ifs
    · exact integrable_history_test S hPL (S.outputClass k) a
        (by rwa [outD_eq_size_outputClass] at ha)
        ((scalarInput_pl S hPL hMF K i).mul ((scalarDirection_pl S hPL hMF K t).const_mul _))
    · simp only [mul_zero]
      exact integrable_const (0 : ℝ)
  simp only [dotTest, mul_sum]
  rw [integral_finset_sum _ (fun t _ => hi t)]
  apply sum_congr rfl
  intro t _
  split_ifs
  · have he (ξ : Fin (K * (D * D)) → ℝ) :
        scalarInput S K i (S.history (S.outputClass k) (blockZ S.blocks K ξ) a) *
          (directionCoeff S k ⟨0, S.hD⟩ t *
            scalarDirection S K t (S.history (S.outputClass k) (blockZ S.blocks K ξ) a)) =
          directionCoeff S k ⟨0, S.hD⟩ t *
            (scalarInput S K i (S.history (S.outputClass k) (blockZ S.blocks K ξ) a) *
              scalarDirection S K t (S.history (S.outputClass k) (blockZ S.blocks K ξ) a)) := by ring
    simp_rw [he]
    rw [integral_const_mul]
  · simp

/-- The actual scalar correction solves the aspect-ratio-weighted Gram normal equations.
    All earlier opposite uses are included, even when their Gram is singular. -/
theorem dotTest_normal (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) (i : Fin k)
    (hop : cls S.mat S.tr i = oppClass S.mat S.tr k)
    (a : Fin D) (ha : a.val < S.blocks.outD k) :
    (∫ ξ, scalarInput S K i (S.history (S.outputClass k) (blockZ S.blocks K ξ) a) *
      dotTest S k (S.history (S.outputClass k) (blockZ S.blocks K ξ) a)
      ∂stdPi (K * (D * D))) =
      ((S.blocks.inD k : ℝ) / S.blocks.outD k) *
        hatInputCov S k ⟨i, i.isLt.trans k.isLt⟩ := by
  rw [integral_input_dotTest_eq_sum S hPL hMF k i a ha]
  have hi : a.val < S.blocks.inD i := by rw [(dims_of_opp S hop).2]; exact ha
  have hm (t : Fin k) (ht : cls S.mat S.tr t = oppClass S.mat S.tr k) :
      (∫ ξ, scalarInput S K i (S.history (S.outputClass k) (blockZ S.blocks K ξ) a) *
        scalarDirection S K t (S.history (S.outputClass k) (blockZ S.blocks K ξ) a)
        ∂stdPi (K * (D * D))) = scalarChol S K i t := by
    have h := integral_scalarInput_scalarDirection S hPL hMF
      (⟨i, i.isLt.trans k.isLt⟩ : Fin K) (⟨t, t.isLt.trans k.isLt⟩ : Fin K)
      (hop.trans ht.symm) a hi
    simpa only [inputClass_of_opp S hop] using h
  have he : (∑ t : Fin k, if cls S.mat S.tr t = oppClass S.mat S.tr k then
      directionCoeff S k ⟨0, S.hD⟩ t *
        ∫ ξ, scalarInput S K i (S.history (S.outputClass k) (blockZ S.blocks K ξ) a) *
          scalarDirection S K t (S.history (S.outputClass k) (blockZ S.blocks K ξ) a)
          ∂stdPi (K * (D * D)) else 0) =
      ∑ t : Fin k, if cls S.mat S.tr t = oppClass S.mat S.tr k then
        scalarChol S K i t * directionCoeff S k ⟨0, S.hD⟩ t else 0 := by
    apply sum_congr rfl
    intro t _
    split_ifs with ht
    · rw [hm t ht, mul_comm]
    · rfl
  rw [he]
  have hz : (0 : ℕ) < S.blocks.outD k := by
    rw [outD_eq_size_outputClass]
    exact S.size_pos _
  have hn : (S.blocks.outD k : ℝ) ≠ 0 := by exact_mod_cast hz.ne'
  have h := directionCoeff_contraction S hPL hMF k i hop ⟨0, S.hD⟩ hz
  apply (mul_left_cancel₀ hn)
  rw [h]
  field_simp

/-- Normal equations for the actual embedded row's correction, not a surrogate law. -/
theorem blockDot_normal (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) (i : Fin k)
    (hop : cls S.mat S.tr i = oppClass S.mat S.tr k)
    (a : Fin D) (ha : a.val < S.blocks.outD k) :
    (∫ ξ, scalarInput S K i (S.history (S.outputClass k) (blockZ S.blocks K ξ) a) *
      blockDot S k a ξ ∂stdPi (K * (D * D))) =
      ((S.blocks.inD k : ℝ) / S.blocks.outD k) *
        hatInputCov S k ⟨i, i.isLt.trans k.isLt⟩ := by
  simp_rw [blockDot_eq_dotTest S hPL hMF k a ha]
  exact dotTest_normal S hPL hMF k i hop a ha

#print axioms dotTest_normal
#print axioms blockDot_normal

end TensorEngine.Blocks.CDC
