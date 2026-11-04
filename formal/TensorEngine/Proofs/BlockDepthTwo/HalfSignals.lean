/- Initial forward and backward signals from uniform bounds on interval products. -/
import TensorEngine.Proofs.BlockDepthTwo.HalfIntervals

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet DepthRay

variable {n L : ℕ}

lemma blockOp_toLp (c : ℝ) (A B : Mat n) (x : Vec n) :
    (1 + c • (matOp B * matOp A)) (WithLp.toLp 2 x) =
      WithLp.toLp 2 (block c A B x) := by
  simp only [add_apply, one_apply_eq_self,
    smul_apply, mul_apply_eq_comp, matOp_toLp, block_eq, branch]
  rfl

lemma netX_eq_phi (c : ℝ) (A B : ℕ → Mat n) (u : Vec n) :
    ∀ l, WithLp.toLp 2 (netX c A B u l) =
      HDepth.phi (fun k => 1 + c • (matOp (B k) * matOp (A k))) l 0 (WithLp.toLp 2 u)
  | 0 => rfl
  | l + 1 => by
      rw [netX_succ, ← blockOp_toLp, netX_eq_phi c A B u l, HDepth.phi_succ _ (Nat.zero_le l)]
      rfl

lemma adjoint_matOp (A : Mat n) : ContinuousLinearMap.adjoint (matOp A) = matOp (trans A) := by
  rw [matOp, DepthRay.adjoint_toEuclideanCLM]
  rfl

lemma adjoint_blockOp (c : ℝ) (A B : Mat n) :
    ContinuousLinearMap.adjoint (1 + c • (matOp B * matOp A)) =
      1 + c • (matOp (trans A) * matOp (trans B)) := by
  rw [← ContinuousLinearMap.star_eq_adjoint]
  simp only [star_add, star_one, star_smul, star_mul, star_trivial,
    ContinuousLinearMap.star_eq_adjoint, adjoint_matOp]

lemma netD_step_toLp (c : ℝ) (A B : ℕ → Mat n) (v : Vec n) (k : ℕ) :
    WithLp.toLp 2 (netD c L A B v (k + 1)) =
      ContinuousLinearMap.adjoint (1 + c • (matOp (B (L - (k + 1))) * matOp (A (L - (k + 1)))))
        (WithLp.toLp 2 (netD c L A B v k)) := by
  rw [adjoint_blockOp, blockOp_toLp, block_eq]
  rfl

lemma netD_eq_phi (c : ℝ) (A B : ℕ → Mat n) (v : Vec n) :
    ∀ k, k ≤ L → WithLp.toLp 2 (netD c L A B v k) =
      ContinuousLinearMap.adjoint
        (HDepth.phi (fun l => 1 + c • (matOp (B l) * matOp (A l))) L (L - k)) (WithLp.toLp 2 v)
  | 0, _ => by
      rw [Nat.sub_zero, HDepth.phi_self, ← ContinuousLinearMap.star_eq_adjoint, star_one]
      rfl
  | k + 1, hk => by
      rw [netD_step_toLp, netD_eq_phi c A B v k (by omega),
        DepthRay.phi_split _ (show L - (k + 1) < L by omega),
        show L - (k + 1) + 1 = L - k by omega]
      simp only [← ContinuousLinearMap.star_eq_adjoint, star_mul]
      rfl

/-- Initial signal bounds use the interval event, with no exponential in the sum of block norms. -/
theorem interval_signal_bounds (hn : 0 < n) {c M K : ℝ} (hM : 0 ≤ M)
    (A B : ℕ → Mat n) (u v : Vec n) (hu : nrm u ≤ K) (hv : nrm v ≤ K)
    (hphi : ∀ m ≤ L, ∀ j ≤ m,
      ‖HDepth.phi (fun l => 1 + c • (matOp (B l) * matOp (A l))) m j‖ ≤ M) :
    (∀ l ≤ L, nrm (netX c A B u l) ≤ M * K) ∧
    (∀ l < L, nrm (downstream c L A B v l) ≤ M * K) := by
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn)
  constructor
  · intro l hl
    have h := ContinuousLinearMap.le_opNorm
      (HDepth.phi (fun k => 1 + c • (matOp (B k) * matOp (A k))) l 0) (WithLp.toLp 2 u)
    rw [← netX_eq_phi, norm_toLp_eq hn, norm_toLp_eq hn] at h
    have hh := h.trans (mul_le_mul_of_nonneg_right (hphi l hl 0 (Nat.zero_le _))
      (mul_nonneg hs.le (nrm_nonneg u)))
    apply (mul_le_mul_iff_right₀ hs).mp
    calc Real.sqrt n * nrm (netX c A B u l) ≤ M * (Real.sqrt n * nrm u) := hh
      _ ≤ Real.sqrt n * (M * K) := by nlinarith [mul_le_mul_of_nonneg_left hu (mul_nonneg hM hs.le)]
  · intro l hl
    have hk : L - (l + 1) ≤ L := Nat.sub_le _ _
    have h := ContinuousLinearMap.le_opNorm
      (ContinuousLinearMap.adjoint
        (HDepth.phi (fun k => 1 + c • (matOp (B k) * matOp (A k))) L (L - (L - (l + 1)))))
      (WithLp.toLp 2 v)
    rw [← netD_eq_phi c A B v _ hk, norm_toLp_eq hn, norm_toLp_eq hn, norm_adjoint_eq] at h
    have hh := h.trans (mul_le_mul_of_nonneg_right
      (hphi L le_rfl (L - (L - (l + 1))) (Nat.sub_le _ _))
      (mul_nonneg hs.le (nrm_nonneg v)))
    apply (mul_le_mul_iff_right₀ hs).mp
    change Real.sqrt n * nrm (netD c L A B v (L - (l + 1))) ≤ _
    calc _ ≤ M * (Real.sqrt n * nrm v) := hh
      _ ≤ Real.sqrt n * (M * K) := by nlinarith [mul_le_mul_of_nonneg_left hv (mul_nonneg hM hs.le)]

#print axioms interval_signal_bounds

end TensorEngine.BlockDepthTwo
