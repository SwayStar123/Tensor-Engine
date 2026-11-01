/- The canonical CDC adjoint regression and its normal equations, including singular input Grams. -/
import TensorEngine.Proofs.Blocks.CDCRegressionClass
import TensorEngine.Proofs.Blocks.CDCScalarDirection
import TensorEngine.Proofs.Blocks.CDCZdotCompress

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

lemma cdc_outD_pos (k : ℕ) : 0 < S.blocks.outD k := by
  simp only [Blocks.Spec.outD, Spec.blocks, Blocks.Spec.mk']
  split_ifs <;> exact S.size_pos _

lemma cdc_inD_pos (k : ℕ) : 0 < S.blocks.inD k := by
  simp only [Blocks.Spec.inD, Spec.blocks, Blocks.Spec.mk']
  split_ifs <;> exact S.size_pos _

/-- A source-normalized scalar input in the Gaussian probability space of the class limit. -/
def regressionInput (hPL : BlockPL S.blocks) (K i : ℕ) : plSub (K * (D * D)) :=
  ⟨fun ξ => inpM (eσ S.blocks) (eφ S.blocks)
    (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
      (K * (D * D)) (K * (D * D))) (K * (D * D)) (subIndex i ⟨0, S.hD⟩ ⟨0, S.hD⟩)
    (zG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (K * (D * D))
      (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
        (K * (D * D)) (K * (D * D))) ξ), by
      obtain ⟨L, p, h⟩ := (locPL_inp_zGM (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks)
        (jointPL_eφ S.blocks hPL)
        (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
          (K * (D * D)) (K * (D * D))) (subIndex i ⟨0, S.hD⟩ ⟨0, S.hD⟩)).pl_at
      exact LocPL.of_pl h⟩

lemma regressionInput_apply (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K i : ℕ} (hi : i < K) (ξ : Fin (K * (D * D)) → ℝ) :
    (regressionInput S hPL K i : (Fin (K * (D * D)) → ℝ) → ℝ) ξ =
      scalarInput S K i (S.history (S.inputClass i) (blockZ S.blocks K ξ) ⟨0, S.hD⟩) := by
  unfold scalarInput
  rw [dif_pos hi]
  exact embedded_input S hMF hi ⟨0, S.hD⟩ ⟨0, S.hD⟩ (cdc_outD_pos S i) (cdc_inD_pos S i) _ _

/-- The assembled Gaussian hat at a fixed representative coordinate of its CDC. -/
def regressionHat (K i : ℕ) : plSub (K * (D * D)) :=
  if hi : i < K then ∑ b ∈ inputChannels S i,
    (⟨squareHat S ⟨i, hi⟩ ⟨0, S.hD⟩ b, squareHat_pl S ⟨i, hi⟩ ⟨0, S.hD⟩ b⟩ : plSub (K * (D * D))) else 0

lemma regressionHat_apply {K i : ℕ} (hi : i < K) (ξ : Fin (K * (D * D)) → ℝ) :
    (regressionHat S K i : (Fin (K * (D * D)) → ℝ) → ℝ) ξ = blockHat S ⟨i, hi⟩ ⟨0, S.hD⟩ ξ := by
  simp only [regressionHat, dif_pos hi, Submodule.coe_sum, Finset.sum_apply, blockHat]

/-- Select the opposite class at the regression horizon, preserving every earlier matrix class. -/
def regressionClass (k i : ℕ) : Fin (2 * S.M) :=
  if i = k then oppClass S.mat S.tr k else cls S.mat S.tr i

@[simp] lemma regressionClass_self (k : ℕ) : regressionClass S k k = oppClass S.mat S.tr k := by
  simp [regressionClass]

lemma regressionClass_lt {i k : ℕ} (hi : i < k) : regressionClass S k i = cls S.mat S.tr i := by
  simp [regressionClass, hi.ne]

lemma regressionInput_gram (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K i j : ℕ} (hi : i < K) (hj : j < K) (hc : cls S.mat S.tr i = cls S.mat S.tr j) :
    l2Form (K * (D * D)) (regressionInput S hPL K i) (regressionInput S hPL K j) =
      (S.size (S.source (S.mat i)) : ℝ)⁻¹ * inputCov S i j hi.le hj.le := by
  obtain ⟨hm, ht⟩ := (GenX.cls_eq_iff S.mat S.tr).mp hc
  exact embedded_gram S hPL hMF hi hj ⟨0, S.hD⟩ ⟨0, S.hD⟩ ⟨0, S.hD⟩
    (cdc_outD_pos S i) (cdc_inD_pos S i) (cdc_outD_pos S j) (cdc_inD_pos S j) hm ht

/-- The two regression families have proportional Grams. This supplies the range condition at zero pivots. -/
theorem regression_gram (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) {i j : ℕ} (hi : i < k) (hj : j < k)
    (hic : regressionClass S k i = regressionClass S k k)
    (hjc : regressionClass S k j = regressionClass S k k) :
    l2Form (K * (D * D)) (regressionHat S K i) (regressionHat S K j) =
      (S.blocks.outD k : ℝ) *
        l2Form (K * (D * D)) (regressionInput S hPL K i) (regressionInput S hPL K j) := by
  simp only [regressionClass_lt S hi, regressionClass_lt S hj, regressionClass_self] at hic hjc
  have hc := hic.trans hjc.symm
  rw [regressionInput_gram S hPL hMF (hi.trans k.isLt) (hj.trans k.isLt) hc, l2Form_apply]
  simp_rw [regressionHat_apply S (hi.trans k.isLt), regressionHat_apply S (hj.trans k.isLt)]
  rw [blockHat_kernel S hPL hMF ⟨i, hi.trans k.isLt⟩ ⟨j, hj.trans k.isLt⟩
    ⟨0, S.hD⟩ ⟨0, S.hD⟩ (cdc_outD_pos S i) (cdc_outD_pos S j), if_pos ⟨hc, rfl⟩]
  have hd : S.size (S.inputClass i) = S.blocks.outD k := by
    rw [← (dims_of_opp S hic).2]
    simp only [Spec.inputClass, Blocks.Spec.inD, apply_ite]
    cases S.tr i <;> rfl
  simp only [hd, div_eq_mul_inv, mul_assoc]

/-- TP3's derivative-free correction: the input/output aspect ratio times the Gram-Schmidt adjoint regression.
    This definition uses only input and Gaussian-hat cross moments; it contains no raw submatrix correction coefficients. -/
def canonicalDot (hPL : BlockPL S.blocks) {K : ℕ} (k : Fin K) : plSub (K * (D * D)) :=
  ((S.blocks.inD k : ℝ) / S.blocks.outD k) •
    adjointRegression (l2Form (K * (D * D))) (l2Form (K * (D * D)))
      (regressionClass S k) (regressionInput S hPL K) (regressionHat S K) k (regressionInput S hPL K k)

lemma regressionClass_eq_update (k : ℕ) : regressionClass S k =
    Function.update (cls S.mat S.tr) k (oppClass S.mat S.tr k) := by
  funext i
  by_cases h : i = k <;> simp [regressionClass, Function.update_apply, h]

/-- The correction selects the earlier opposite uses, with the original matrix-class Cholesky recursion. -/
theorem canonicalDot_eq_regressionAt (hPL : BlockPL S.blocks) {K : ℕ} (k : Fin K) :
    canonicalDot S hPL k = ((S.blocks.inD k : ℝ) / S.blocks.outD k) •
      adjointRegressionAt (l2Form (K * (D * D))) (l2Form (K * (D * D))) (cls S.mat S.tr)
        (regressionInput S hPL K) (regressionHat S K) k (oppClass S.mat S.tr k)
        (regressionInput S hPL K k) := by
  unfold canonicalDot
  rw [regressionClass_eq_update, adjointRegression_update]

lemma canonicalDot_mem_selectedSpan (hPL : BlockPL S.blocks) {K : ℕ} (k : Fin K) :
    canonicalDot S hPL k ∈ selectedSpan (cls S.mat S.tr) (regressionInput S hPL K) k (oppClass S.mat S.tr k) := by
  rw [canonicalDot_eq_regressionAt]
  exact Submodule.smul_mem _ _ (adjointRegressionAt_mem_span _ _ _ _ _ _ _ _)

lemma canonicalDot_mem_span (hPL : BlockPL S.blocks) {K : ℕ} (k : Fin K) :
    canonicalDot S hPL k ∈ classSpan (regressionClass S k) (regressionInput S hPL K) k :=
  Submodule.smul_mem _ _ (adjointRegression_mem_span _ _ _ _ _ _ _)

/-- The canonical correction has exactly the aspect-ratio-weighted Gaussian/input cross moments. -/
theorem canonicalDot_normal (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) {i : ℕ} (hi : i < k)
    (hic : cls S.mat S.tr i = oppClass S.mat S.tr k) :
    l2Form (K * (D * D)) (regressionInput S hPL K i) (canonicalDot S hPL k) =
      ((S.blocks.inD k : ℝ) / S.blocks.outD k) *
        l2Form (K * (D * D)) (regressionHat S K i) (regressionInput S hPL K k) := by
  have hsymm : ∀ f g : plSub (K * (D * D)),
      l2Form (K * (D * D)) f g = l2Form (K * (D * D)) g f := by
    intro f g
    simp only [l2Form_apply, mul_comm]
  have hpos : ∀ f : plSub (K * (D * D)), 0 ≤ l2Form (K * (D * D)) f f := by
    intro f
    exact integral_nonneg fun ξ => mul_self_nonneg _
  apply scaled_adjointRegression_spec _ _ _ _ _ hsymm hpos hsymm hpos (S.blocks.outD k : ℝ)
  · intro a ha hca b hb hcb
    exact regression_gram S hPL hMF k ha hb hca hcb
  · exact hi
  · simpa only [regressionClass_lt S hi, regressionClass_self] using hic

#print axioms regression_gram
#print axioms canonicalDot_normal

end TensorEngine.Blocks.CDC
