/- The exact dense adjoint identity, expressed in scalar CDC limit histories. -/
import TensorEngine.Proofs.Blocks.CDCRecursion

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

/-- The scalar class limit preserves the dense adjoint identity. This is an identity for the full
    output/input cross moments; identifying the Gaussian correction coefficients requires more. -/
theorem class_adjoint_limit (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K t k : ℕ} (ht : t < K) (hk : k < K)
    (hmat : S.mat t = S.mat k) (htf : S.tr t = false) (hkt : S.tr k = true) :
    (S.size (S.source (S.mat k)) : ℝ) *
        classLimit S K (S.source (S.mat k)) (fun r => r ⟨k, hk⟩ * inputTest S t ht.le r) =
      (S.size (S.target (S.mat k)) : ℝ) *
        classLimit S K (S.target (S.mat k)) (fun r => inputTest S k hk.le r * r ⟨t, ht⟩) := by
  have hsrc : S.inputClass t = S.source (S.mat k) := by
    simp only [Spec.inputClass, htf, hmat, Bool.false_eq_true, ↓reduceIte]
  have htgt : S.inputClass k = S.target (S.mat k) := by
    simp only [Spec.inputClass, hkt, ↓reduceIte]
  have hko : S.outputClass k = S.source (S.mat k) := by
    simp only [Spec.outputClass, hkt, ↓reduceIte]
  have hto : S.outputClass t = S.target (S.mat k) := by
    simp only [Spec.outputClass, htf, hmat, Bool.false_eq_true, ↓reduceIte]
  have hL (u : Fin K → Fin D → ℝ) :
      zLeft (S := S.blocks) t k ht.le hk u =
        (S.size (S.source (S.mat k)) : ℝ) *
          classTest S (S.source (S.mat k)) (fun r => r ⟨k, hk⟩ * inputTest S t ht.le r) u := by
    have he (b : Fin D) :
        (S.history (S.source (S.mat k)) u b) ⟨k, hk⟩ *
            inputTest S t ht.le (S.history (S.source (S.mat k)) u b) =
          u ⟨k, hk⟩ b * inpRows (S := S.blocks) t (fun v => u (Fin.castLE ht.le v)) b := by
      rw [← hsrc, inputTest_history]
      simp only [Spec.history, hko, hsrc, ↓reduceIte]
    unfold classTest
    simp_rw [he]
    rw [sum_fin_pad (S.size (S.source (S.mat k))) (S.size_le _)]
    change _ = (S.size (S.source (S.mat k)) : ℝ) * (_ / S.size (S.source (S.mat k)))
    have hn : (S.size (S.source (S.mat k)) : ℝ) ≠ 0 := by exact_mod_cast (S.size_pos _).ne'
    rw [mul_div_cancel₀ _ hn]
    rfl
  have hR (u : Fin K → Fin D → ℝ) :
      zRight (S := S.blocks) t k ht hk.le u =
        (S.size (S.target (S.mat k)) : ℝ) *
          classTest S (S.target (S.mat k)) (fun r => inputTest S k hk.le r * r ⟨t, ht⟩) u := by
    have he (a : Fin D) :
        inputTest S k hk.le (S.history (S.target (S.mat k)) u a) *
            (S.history (S.target (S.mat k)) u a) ⟨t, ht⟩ =
          inpRows (S := S.blocks) k (fun v => u (Fin.castLE hk.le v)) a * u ⟨t, ht⟩ a := by
      rw [← htgt, inputTest_history]
      simp only [Spec.history, hto, htgt, ↓reduceIte]
    unfold classTest
    simp_rw [he]
    rw [sum_fin_pad (S.size (S.target (S.mat k))) (S.size_le _)]
    have hn : (S.size (S.target (S.mat k)) : ℝ) ≠ 0 := by exact_mod_cast (S.size_pos _).ne'
    rw [mul_div_cancel₀ _ hn]
    rfl
  have h := class_zdot_limit (S := S.blocks) hPL hMF ht hk hmat htf hkt
  unfold blockLimit at h
  simp_rw [hL, hR] at h
  simpa only [classLimit, blockLimit, integral_const_mul] using h

/-- Equivalently, the transpose cross moment carries the target/source dimension ratio. -/
theorem class_adjoint_ratio (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K t k : ℕ} (ht : t < K) (hk : k < K)
    (hmat : S.mat t = S.mat k) (htf : S.tr t = false) (hkt : S.tr k = true) :
    classLimit S K (S.source (S.mat k)) (fun r => r ⟨k, hk⟩ * inputTest S t ht.le r) =
      ((S.size (S.target (S.mat k)) : ℝ) / S.size (S.source (S.mat k))) *
        classLimit S K (S.target (S.mat k)) (fun r => inputTest S k hk.le r * r ⟨t, ht⟩) := by
  have h := class_adjoint_limit S hPL hMF ht hk hmat htf hkt
  have hn : (S.size (S.source (S.mat k)) : ℝ) ≠ 0 := by exact_mod_cast (S.size_pos _).ne'
  apply (mul_left_cancel₀ hn)
  rw [h]
  field_simp

#print axioms class_adjoint_limit
#print axioms class_adjoint_ratio

end TensorEngine.Blocks.CDC
