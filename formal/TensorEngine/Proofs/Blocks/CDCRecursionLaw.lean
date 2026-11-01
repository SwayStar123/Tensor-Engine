/- The centered jointly Gaussian block hats and their exact decomposition in the executed program's limit row. -/
import TensorEngine.Proofs.Blocks.CDCRecursionCov

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

lemma hatG_eq_zero_of_gram_diag_zero {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (hφ : JointPL φ)
    (u : ℕ) (θ : ParG u) (a : Fin u) (hzero : gramG mat tr σ φ u θ a a = 0)
    (ξ : Fin u → ℝ) : hatG mat tr σ φ u θ ξ a = 0 := by
  let L := fun a b : Fin u => cholRec (cls mat tr) (gramG mat tr σ φ u θ) a b
  have hs : ∑ t : Fin u, L a t * L a t = 0 := by
    rw [← integral_mv_mul]
    change (∫ ξ, hatG mat tr σ φ u θ ξ a * hatG mat tr σ φ u θ ξ a ∂stdPi u) = 0
    rw [hatG_kernel mat tr σ φ hφ, if_pos rfl, hzero]
  have hc : ∀ t : Fin u, L a t = 0 := by
    intro t
    have := (Finset.sum_eq_zero_iff_of_nonneg (fun t _ => mul_self_nonneg (L a t))).mp hs t (mem_univ t)
    exact mul_self_eq_zero.mp this
  change (∑ t : Fin u, L a t * ξ t) = 0
  simp only [hc, zero_mul, sum_const_zero]

end TensorEngine.Programs.GenX

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

lemma embedded_input_zero {K k : ℕ} (hk : k < K) (a b : Fin D)
    (h : ¬(a.val < S.blocks.outD k ∧ b.val < S.blocks.inD k))
    {N : ℕ} (θ : GenX.ParG N) (u : Fin (K * (D * D)) → ℝ) :
    inpM (eσ S.blocks) (eφ S.blocks) θ (K * (D * D)) (subIndex k a b) u = 0 := by
  have he : k * (D * D) + ((b : ℕ) + D * (a : ℕ)) ≤ K * (D * D) := (subIndex_lt hk a b).le
  unfold subIndex
  rw [inpM, dif_pos he]
  rw [eφ_block, if_neg h, mul_zero]

/-- Padded square submatrices contribute no Gaussian variable, pointwise. -/
lemma squareHat_zero (hPL : BlockPL S.blocks) {K : ℕ} (k : Fin K) (a b : Fin D)
    (h : ¬(a.val < S.blocks.outD k ∧ b.val < S.blocks.inD k))
    (ξ : Fin (K * (D * D)) → ℝ) : squareHat S k a b ξ = 0 := by
  apply hatG_eq_zero_of_gram_diag_zero _ _ _ _ (jointPL_eφ S.blocks hPL)
  unfold GenX.gramG
  simp only [embedded_input_zero S k.isLt a b h, zero_mul, integral_zero]

lemma hasGaussianLaw_blockHat (K : ℕ) :
    HasGaussianLaw (fun ξ (q : Fin K × Fin D) => blockHat S q.1 q.2 ξ) (stdPi (K * (D * D))) := by
  let L : (Fin (K * (D * D)) → ℝ) →ₗ[ℝ] (Fin K × Fin D → ℝ) :=
    { toFun := fun v q => ∑ b ∈ inputChannels S q.1,
        v ⟨subIndex q.1 q.2 b, subIndex_lt q.1.isLt q.2 b⟩
      map_add' := by
        intro ξ η
        ext q
        simp only [Pi.add_apply, sum_add_distrib]
      map_smul' := by
        intro c ξ
        ext q
        simp only [Pi.smul_apply, smul_eq_mul, Finset.mul_sum, RingHom.id_apply] }
  exact (hasGaussianLaw_hatG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks)
    (K * (D * D))
    (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
      (K * (D * D)) (K * (D * D)))).map_fun (LinearMap.toContinuousLinearMap L)

lemma integral_blockHat {K : ℕ} (k : Fin K) (a : Fin D) :
    ∫ ξ, blockHat S k a ξ ∂stdPi (K * (D * D)) = 0 := by
  have hi (b : Fin D) : Integrable (squareHat S k a b) (stdPi (K * (D * D))) := by
    simpa only [mul_one] using integrable_mul_plx (squareHat_pl S k a b) (plx_const 1)
  unfold blockHat
  rw [integral_finsetSum _ fun b _ => hi b]
  simp only [squareHat, integral_hatG, sum_const_zero]

lemma covariance_blockHat (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k l : Fin K) (a c : Fin D)
    (ha : a.val < S.blocks.outD k) (hc : c.val < S.blocks.outD l) :
    cov[blockHat S k a, blockHat S l c; stdPi (K * (D * D))] =
      if cls S.mat S.tr k = cls S.mat S.tr l ∧ a = c then
        ((S.size (S.inputClass k) : ℝ) / S.size (S.source (S.mat k))) *
          inputCov S k l k.isLt.le l.isLt.le else 0 := by
  have hG := hasGaussianLaw_blockHat S K
  have hka : MemLp (blockHat S k a) 2 (stdPi (K * (D * D))) :=
    (hG.eval (X := fun (q : Fin K × Fin D) ξ => blockHat S q.1 q.2 ξ) (k, a)).memLp_two
  have hlc : MemLp (blockHat S l c) 2 (stdPi (K * (D * D))) :=
    (hG.eval (X := fun (q : Fin K × Fin D) ξ => blockHat S q.1 q.2 ξ) (l, c)).memLp_two
  rw [covariance_eq_sub hka hlc,
    integral_blockHat, integral_blockHat, mul_zero, sub_zero]
  exact blockHat_kernel S hPL hMF k l a c ha hc

/-- The correction from earlier opposite-oriented square submatrix uses. -/
def squareDot {K : ℕ} (k : Fin K) (a b : Fin D) (ξ : Fin (K * (D * D)) → ℝ) : ℝ :=
  ∑ t : Fin (subIndex k a b),
    if cls (eMat S.blocks) (eTr S.blocks) t =
        oppClass (eMat S.blocks) (eTr S.blocks) (subIndex k a b) then
      cxU (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
        (K * (D * D)) (K * (D * D)) (subIndex k a b) t *
      sg (stG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (K * (D * D))
        (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
          (K * (D * D)) (K * (D * D))) ξ) 1 t else 0

def blockDot {K : ℕ} (k : Fin K) (a : Fin D) (ξ : Fin (K * (D * D)) → ℝ) : ℝ :=
  ∑ b ∈ inputChannels S k, squareDot S k a b ξ

lemma squareDot_zero {K : ℕ} (k : Fin K) (a b : Fin D)
    (h : ¬(a.val < S.blocks.outD k ∧ b.val < S.blocks.inD k))
    (ξ : Fin (K * (D * D)) → ℝ) : squareDot S k a b ξ = 0 := by
  unfold squareDot cxU
  simp only [embedded_input_zero S k.isLt a b h, mul_zero, integral_zero, zero_mul,
    ite_self, sum_const_zero]

lemma squareZ_zero (hPL : BlockPL S.blocks) {K : ℕ} (k : Fin K) (a b : Fin D)
    (h : ¬(a.val < S.blocks.outD k ∧ b.val < S.blocks.inD k))
    (ξ : Fin (K * (D * D)) → ℝ) :
    zG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (K * (D * D))
      (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
        (K * (D * D)) (K * (D * D))) ξ ⟨subIndex k a b, subIndex_lt k.isLt a b⟩ = 0 := by
  rw [zG_eq_hatG_add _ _ _ _ _ (jointPL_eφ S.blocks hPL) le_rfl (subIndex_lt k.isLt a b) ξ]
  change squareHat S k a b ξ + squareDot S k a b ξ = 0
  rw [squareHat_zero S hPL k a b h ξ, squareDot_zero S k a b h ξ, add_zero]

/-- The row delivered by the master theorem is the Gaussian hat plus its assembled correction. -/
theorem blockZ_eq_hat_add_dot (hPL : BlockPL S.blocks) {K : ℕ} (k : Fin K) (a : Fin D)
    (ξ : Fin (K * (D * D)) → ℝ) :
    blockZ S.blocks K ξ k a = blockHat S k a ξ + blockDot S k a ξ := by
  have he (b : Fin D) : rd
      (zG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (K * (D * D))
        (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
          (K * (D * D)) (K * (D * D))) ξ) (subIndex k a b) =
      squareHat S k a b ξ + squareDot S k a b ξ := by
    rw [rd, dif_pos (subIndex_lt k.isLt a b)]
    exact zG_eq_hatG_add _ _ _ _ _ (jointPL_eφ S.blocks hPL) le_rfl (subIndex_lt k.isLt a b) ξ
  change (∑ b : Fin D, rd _ (subIndex k a b)) = _
  simp_rw [he]
  unfold blockHat blockDot
  rw [← sum_add_distrib]
  symm
  apply sum_subset (subset_univ _)
  intro b _ hb
  have hn : ¬(a.val < S.blocks.outD k ∧ b.val < S.blocks.inD k) :=
    fun h => hb ((mem_inputChannels S k b).mpr h.2)
  rw [squareHat_zero S hPL k a b hn ξ, squareDot_zero S k a b hn ξ, add_zero]

end TensorEngine.Blocks.CDC
