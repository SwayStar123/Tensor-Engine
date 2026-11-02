/- The Gaussian covariance of a scalar CDC instruction, assembled from its square submatrices. -/
import TensorEngine.Proofs.Blocks.CDCRecursion
import TensorEngine.Proofs.Blocks.CDCRecursionHat
import TensorEngine.Proofs.Blocks.CDCZdotIndex

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

/-- The Gaussian part belonging to one square submatrix of the executed dense matrix. -/
def squareHat {K : ℕ} (k : Fin K) (a b : Fin D) (ξ : Fin (K * (D * D)) → ℝ) : ℝ :=
  GenX.hatG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (K * (D * D))
    (GenX.thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
      (K * (D * D)) (K * (D * D))) ξ ⟨subIndex k a b, subIndex_lt k.isLt a b⟩

def inputChannels (k : ℕ) : Finset (Fin D) :=
  univ.filter fun b => b.val < S.size (S.inputClass k)

@[simp] lemma mem_inputChannels (k : ℕ) (b : Fin D) :
    b ∈ inputChannels S k ↔ b.val < S.blocks.inD k := by
  simp only [inputChannels, mem_filter, mem_univ, true_and, Blocks.Spec.inD,
    Spec.blocks, Blocks.Spec.mk', Spec.inputClass, apply_ite]
  cases S.tr k <;> simp

lemma card_inputChannels (k : ℕ) : (inputChannels S k).card = S.size (S.inputClass k) := by
  have h := sum_fin_pad (S.size (S.inputClass k)) (S.size_le _) (fun _ : Fin D => (1 : ℝ))
  rw [← sum_filter] at h
  have hr : ((inputChannels S k).card : ℝ) = (S.size (S.inputClass k) : ℝ) := by
    simpa only [inputChannels, sum_const, nsmul_eq_mul, mul_one, card_univ, Fintype.card_fin] using h
  exact_mod_cast hr

/-- The Gaussian part of one dense rectangular instruction at one output channel. -/
def blockHat {K : ℕ} (k : Fin K) (a : Fin D) (ξ : Fin (K * (D * D)) → ℝ) : ℝ :=
  ∑ b ∈ inputChannels S k, squareHat S k a b ξ

lemma squareHat_pl {K : ℕ} (k : Fin K) (a b : Fin D) :
    GenX.Plx (squareHat S k a b) :=
  GenX.hatG_pl _ _ _ _ _ _ _

lemma squareHat_kernel (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k l : Fin K) (a b c d : Fin D)
    (ha : a.val < S.blocks.outD k) (hb : b ∈ inputChannels S k)
    (hc : c.val < S.blocks.outD l) (hd : d ∈ inputChannels S l) :
    ∫ ξ, squareHat S k a b ξ * squareHat S l c d ξ ∂stdPi (K * (D * D)) =
      if cls S.mat S.tr k = cls S.mat S.tr l ∧ a = c ∧ b = d then
        (S.size (S.source (S.mat k)) : ℝ)⁻¹ * inputCov S k l k.isLt.le l.isLt.le else 0 := by
  unfold squareHat
  rw [hatG_kernel _ _ _ _ (jointPL_eφ S.blocks hPL)]
  dsimp only
  by_cases h : cls S.mat S.tr k = cls S.mat S.tr l ∧ a = c ∧ b = d
  · rw [if_pos ((ecls_subIndex S k l a b c d).mpr h), if_pos h]
    obtain ⟨hcl, rfl, rfl⟩ := h
    obtain ⟨hm, ht⟩ := (Programs.cls_eq_iff S.mat S.tr).mp hcl
    exact embedded_gram S hPL hMF k.isLt l.isLt a b a ha
      ((mem_inputChannels S k b).mp hb) hc ((mem_inputChannels S l b).mp hd) hm ht
  · rw [if_neg (fun hh => h ((ecls_subIndex S k l a b c d).mp hh)), if_neg h]

/-- Covariance of assembled Gaussian hats. Reuse preserves the scalar input Gram, while different
    matrix/orientation classes or output channels have zero covariance. -/
theorem blockHat_kernel (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k l : Fin K) (a c : Fin D)
    (ha : a.val < S.blocks.outD k) (hc : c.val < S.blocks.outD l) :
    ∫ ξ, blockHat S k a ξ * blockHat S l c ξ ∂stdPi (K * (D * D)) =
      if cls S.mat S.tr k = cls S.mat S.tr l ∧ a = c then
        ((S.size (S.inputClass k) : ℝ) / S.size (S.source (S.mat k))) *
          inputCov S k l k.isLt.le l.isLt.le else 0 := by
  have hint (b d : Fin D) : Integrable
      (fun ξ => squareHat S k a b ξ * squareHat S l c d ξ) (stdPi (K * (D * D))) :=
    integrable_mul_plx (squareHat_pl S k a b) (squareHat_pl S l c d)
  unfold blockHat
  simp_rw [sum_mul, mul_sum]
  rw [integral_finsetSum _ (fun b _ => integrable_finsetSum _ (fun d _ => hint b d))]
  simp_rw [integral_finsetSum _ (fun d _ => hint _ d)]
  have he : (∑ b ∈ inputChannels S k, ∑ d ∈ inputChannels S l,
      ∫ ξ, squareHat S k a b ξ * squareHat S l c d ξ ∂stdPi (K * (D * D))) =
      ∑ b ∈ inputChannels S k, ∑ d ∈ inputChannels S l,
        if cls S.mat S.tr k = cls S.mat S.tr l ∧ a = c ∧ b = d then
          (S.size (S.source (S.mat k)) : ℝ)⁻¹ * inputCov S k l k.isLt.le l.isLt.le else 0 := by
    apply sum_congr rfl
    intro b hb
    apply sum_congr rfl
    intro d hd
    exact squareHat_kernel S hPL hMF k l a b c d ha hb hc hd
  rw [he]
  by_cases h : cls S.mat S.tr k = cls S.mat S.tr l ∧ a = c
  · rw [if_pos h]
    obtain ⟨hm, ht⟩ := (Programs.cls_eq_iff S.mat S.tr).mp h.1
    have hin : inputChannels S k = inputChannels S l := by
      simp only [inputChannels, Spec.inputClass, hm, ht]
      rfl
    simp only [h.1, h.2, true_and]
    have hd (b : Fin D) (hb : b ∈ inputChannels S k) :
        (∑ d ∈ inputChannels S l, if b = d then
          (S.size (S.source (S.mat k)) : ℝ)⁻¹ * inputCov S k l k.isLt.le l.isLt.le else 0) =
          (S.size (S.source (S.mat k)) : ℝ)⁻¹ * inputCov S k l k.isLt.le l.isLt.le := by
      rw [← hin]
      simp [hb]
    rw [sum_congr rfl hd]
    simp only [sum_const, nsmul_eq_mul, card_inputChannels, div_eq_mul_inv, mul_assoc]
  · rw [if_neg h]
    apply sum_eq_zero
    intro b hb
    apply sum_eq_zero
    intro d hd
    exact if_neg (fun hh => h ⟨hh.1, hh.2.1⟩)

/-- A forward multiplication has the usual scalar input covariance. -/
theorem blockHat_kernel_forward (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k l : Fin K) (a : Fin D)
    (ha : a.val < S.blocks.outD k) (ha' : a.val < S.blocks.outD l)
    (hmat : S.mat k = S.mat l) (hk : S.tr k = false) (hl : S.tr l = false) :
    ∫ ξ, blockHat S k a ξ * blockHat S l a ξ ∂stdPi (K * (D * D)) =
      inputCov S k l k.isLt.le l.isLt.le := by
  have hcl := (Programs.cls_eq_iff S.mat S.tr).mpr ⟨hmat, hk.trans hl.symm⟩
  rw [blockHat_kernel S hPL hMF k l a a ha ha', if_pos ⟨hcl, rfl⟩]
  have hs : (S.size (S.source (S.mat k)) : ℝ) ≠ 0 := by
    exact_mod_cast (S.size_pos _).ne'
  simp only [Spec.inputClass, hk, Bool.false_eq_true, ↓reduceIte, div_self hs, one_mul]

/-- A transpose multiplication has the target/source aspect ratio in its Gaussian covariance. -/
theorem blockHat_kernel_transpose (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k l : Fin K) (a : Fin D)
    (ha : a.val < S.blocks.outD k) (ha' : a.val < S.blocks.outD l)
    (hmat : S.mat k = S.mat l) (hk : S.tr k = true) (hl : S.tr l = true) :
    ∫ ξ, blockHat S k a ξ * blockHat S l a ξ ∂stdPi (K * (D * D)) =
      ((S.size (S.target (S.mat k)) : ℝ) / S.size (S.source (S.mat k))) *
        inputCov S k l k.isLt.le l.isLt.le := by
  have hcl := (Programs.cls_eq_iff S.mat S.tr).mpr ⟨hmat, hk.trans hl.symm⟩
  rw [blockHat_kernel S hPL hMF k l a a ha ha', if_pos ⟨hcl, rfl⟩]
  simp only [Spec.inputClass, hk, ↓reduceIte]

#print axioms blockHat_kernel
#print axioms blockHat_kernel_forward
#print axioms blockHat_kernel_transpose

end TensorEngine.Blocks.CDC
