/- The embedded correction is a sum of original opposite-use directions, not separate block directions. -/
import TensorEngine.Proofs.Blocks.CDCZdotDirections
import TensorEngine.Proofs.Blocks.CDCRecursionLaw

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

lemma dims_of_opp {t k : ℕ} (h : cls S.mat S.tr t = oppClass S.mat S.tr k) :
    S.blocks.outD t = S.blocks.inD k ∧ S.blocks.inD t = S.blocks.outD k := by
  obtain ⟨hm, ht⟩ := (Programs.cls_eq_opp_iff S.mat S.tr).mp h
  simp only [Blocks.Spec.outD, Blocks.Spec.inD, Spec.blocks, Blocks.Spec.mk', hm]
  cases htk : S.tr k <;> cases htt : S.tr t <;> simp_all

/-- The original instruction's correction coefficient on one earlier opposite-use direction.
    Its further identification with TP3's scalar regression coefficient is separate. -/
def directionCoeff {K : ℕ} (k : Fin K) (a : Fin D) (t : ℕ) : ℝ :=
  ∑ b ∈ inputChannels S k,
    cxU (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
      (K * (D * D)) (K * (D * D)) (subIndex k a b) (subIndex t b a)

/-- The actual square correction uses only the earlier opposite original instructions. -/
lemma squareDot_reindex {K : ℕ} (k : Fin K) (a b : Fin D) (ξ : Fin (K * (D * D)) → ℝ) :
    squareDot S k a b ξ = ∑ t : Fin k,
      if cls S.mat S.tr t = oppClass S.mat S.tr k then
        cxU (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
          (K * (D * D)) (K * (D * D)) (subIndex k a b) (subIndex t b a) *
        embeddedDirection S K t b a ξ else 0 := by
  unfold squareDot embeddedDirection
  exact opp_sum_subIndex S (E := ℝ) k a b (fun t =>
    cxU (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
      (K * (D * D)) (K * (D * D)) (subIndex k a b) t *
    sg (stG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (K * (D * D))
      (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
        (K * (D * D)) (K * (D * D))) ξ) 1 t)

/-- Exact compression of the actual Z-dot into one normalized direction per original opposite use.
    This retains every zero pivot and does not assume a limiting correction coefficient. -/
theorem blockDot_eq_directions (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) (a : Fin D) (ha : a.val < S.blocks.outD k)
    (ξ : Fin (K * (D * D)) → ℝ) :
    blockDot S k a ξ = ∑ t : Fin k,
      if cls S.mat S.tr t = oppClass S.mat S.tr k then
        directionCoeff S k a t * embeddedDirection S K t ⟨0, S.hD⟩ a ξ else 0 := by
  unfold blockDot
  simp_rw [squareDot_reindex]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun t _ => ?_
  by_cases hc : cls S.mat S.tr t = oppClass S.mat S.tr k
  · simp only [hc, ite_true]
    unfold directionCoeff
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun b hb => ?_
    congr 1
    have hdim := dims_of_opp S hc
    have hb' : b.val < S.blocks.outD t := by
      rw [hdim.1]
      exact (mem_inputChannels S k b).mp hb
    have hzero : (0 : ℕ) < S.blocks.outD t := by
      rw [hdim.1]
      simp only [Blocks.Spec.inD, Spec.blocks, Blocks.Spec.mk']
      split_ifs <;> exact S.size_pos _
    have ha' : a.val < S.blocks.inD t := by rw [hdim.2]; exact ha
    exact embeddedDirection_output_eq S hPL hMF t.isLt k.isLt
      ((Programs.cls_eq_opp_iff S.mat S.tr).mp hc).1.symm b ⟨0, S.hD⟩ a hb' hzero ha' ξ
  · simp [hc]

#print axioms blockDot_eq_directions

end TensorEngine.Blocks.CDC
