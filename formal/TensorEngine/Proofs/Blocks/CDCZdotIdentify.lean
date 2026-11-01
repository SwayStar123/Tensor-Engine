/- Identification of the actual transpose correction with the canonical scalar CDC regression. -/
import TensorEngine.Proofs.Blocks.CDCScalarRegression
import TensorEngine.Proofs.Blocks.CDCZdotRegression
import TensorEngine.Proofs.Blocks.CDCZdotEquations
import TensorEngine.Proofs.Blocks.CDCFactorMoments

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

/-- The actual correction, pulled back to the common Gaussian probability space. -/
def actualDotSub (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) : plSub (K * (D * D)) :=
  ⟨fun ξ => dotTest S k (S.history (S.outputClass k) (blockZ S.blocks K ξ) ⟨0, S.hD⟩), by
    obtain ⟨L, p, h⟩ := blockTest_pl_limit hPL
      (channelTest_pl (S.outputClass k) ⟨0, S.size_pos _⟩ (dotTest_pl S hPL hMF k))
    apply LocPL.of_pl (L := L) (p := p)
    convert h using 1
    funext ξ
    have hz : Fin.castLE (S.size_le (S.outputClass k))
      (⟨0, S.size_pos (S.outputClass k)⟩ : Fin (S.size (S.outputClass k))) = (⟨0, S.hD⟩ : Fin D) := Fin.ext rfl
    simp only [channelTest, hz]⟩

lemma actualDotSub_apply (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) (ξ : Fin (K * (D * D)) → ℝ) :
    (actualDotSub S hPL hMF k : (Fin (K * (D * D)) → ℝ) → ℝ) ξ =
      blockDot S k ⟨0, S.hD⟩ ξ :=
  (blockDot_eq_dotTest S hPL hMF k ⟨0, S.hD⟩ (cdc_outD_pos S k) ξ).symm

lemma actualDotSub_mem_span (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) :
    actualDotSub S hPL hMF k ∈ selectedSpan (cls S.mat S.tr) (regressionInput S hPL K) k (oppClass S.mat S.tr k) := by
  obtain ⟨a, ha⟩ := dotTest_eq_scalarInput_sum S k
  have he : actualDotSub S hPL hMF k = ∑ t : Fin k,
      if cls S.mat S.tr t = oppClass S.mat S.tr k then a t • regressionInput S hPL K t else 0 := by
    apply Subtype.ext
    funext ξ
    simp only [actualDotSub, Submodule.coe_sum, Finset.sum_apply]
    rw [ha]
    apply sum_congr rfl
    intro t _
    split_ifs with hc
    · simp only [Submodule.coe_smul, Pi.smul_apply, smul_eq_mul]
      rw [regressionInput_apply S hPL hMF (t.isLt.trans k.isLt) ξ, inputClass_of_opp S hc]
    · rfl
  rw [he]
  apply Submodule.sum_mem
  intro t _
  split_ifs with hc
  · exact Submodule.smul_mem _ _ (Submodule.subset_span ⟨t, by simp only [hc, ite_true]⟩)
  · exact Submodule.zero_mem _

/-- The actual correction is the canonical zero-pivot-safe scalar adjoint regression. -/
theorem actualDotSub_eq_canonicalDot (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) : actualDotSub S hPL hMF k = canonicalDot S hPL k := by
  apply pl_selectedSpan_eq_of_normal_eq (cls S.mat S.tr) (regressionInput S hPL K) k
    (oppClass S.mat S.tr k) (actualDotSub_mem_span S hPL hMF k) (canonicalDot_mem_selectedSpan S hPL k)
  intro i hi hic
  rw [canonicalDot_normal S hPL hMF k hi hic]
  have hcov : l2Form (K * (D * D)) (regressionHat S K i) (regressionInput S hPL K k) =
      hatInputCov S k ⟨i, hi.trans k.isLt⟩ := by
    rw [l2Form_apply]
    simp_rw [regressionHat_apply S (hi.trans k.isLt), regressionInput_apply S hPL hMF k.isLt]
    exact integral_blockHat_scalarInputAt S hPL hMF ⟨i, hi.trans k.isLt⟩ k
      ⟨0, S.hD⟩ (cdc_inD_pos S k) (outputClass_of_opp S hic)
  rw [hcov, l2Form_apply]
  simp_rw [regressionInput_apply S hPL hMF (hi.trans k.isLt), inputClass_of_opp S hic]
  exact dotTest_normal S hPL hMF k ⟨i, hi⟩ hic ⟨0, S.hD⟩ (cdc_outD_pos S k)

theorem blockDot_eq_canonicalDot (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) (ξ : Fin (K * (D * D)) → ℝ) :
    blockDot S k ⟨0, S.hD⟩ ξ = (canonicalDot S hPL k : (Fin (K * (D * D)) → ℝ) → ℝ) ξ := by
  rw [← actualDotSub_apply S hPL hMF k ξ, actualDotSub_eq_canonicalDot S hPL hMF k]

/-- The scalar row with the Gaussian covariance and canonical adjoint regression of ZVarDim. -/
def canonicalRow (hPL : BlockPL S.blocks) (K : ℕ) (ξ : Fin (K * (D * D)) → ℝ) (k : Fin K) : ℝ :=
  blockHat S k ⟨0, S.hD⟩ ξ + (canonicalDot S hPL k : (Fin (K * (D * D)) → ℝ) → ℝ) ξ

def canonicalClassRow (hPL : BlockPL S.blocks) (K : ℕ) (c : C)
    (ξ : Fin (K * (D * D)) → ℝ) : Fin K → ℝ :=
  fun k => if S.outputClass k = c then canonicalRow S hPL K ξ k else 0

/-- The limit delivered by the dense master theorem obeys the scalar ZHat/ZDot decomposition. -/
theorem blockZ_eq_canonicalRow (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    (K : ℕ) (ξ : Fin (K * (D * D)) → ℝ) (k : Fin K) :
    blockZ S.blocks K ξ k ⟨0, S.hD⟩ = canonicalRow S hPL K ξ k := by
  rw [blockZ_eq_hat_add_dot S hPL k ⟨0, S.hD⟩ ξ, blockDot_eq_canonicalDot S hPL hMF k ξ]
  rfl

theorem history_eq_canonicalClassRow (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    (K : ℕ) (c : C) (ξ : Fin (K * (D * D)) → ℝ) :
    S.history c (blockZ S.blocks K ξ) ⟨0, S.hD⟩ = canonicalClassRow S hPL K c ξ := by
  funext k
  simp only [Spec.history, canonicalClassRow, blockZ_eq_canonicalRow S hPL hMF K ξ k]

#print axioms actualDotSub_eq_canonicalDot
#print axioms blockDot_eq_canonicalDot
#print axioms blockZ_eq_canonicalRow
#print axioms history_eq_canonicalClassRow

end TensorEngine.Blocks.CDC
