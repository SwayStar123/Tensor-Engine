/- The aspect-ratio correction normal equations in the original, unnormalized scalar inputs. -/
import TensorEngine.Proofs.Blocks.CDCZdotEquations

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

/-- TP3's derivative-free correction equations for the actual original inputs. The coefficient
    is input dimension / output dimension; source normalization cancels between opposite uses.
    The two sides may be evaluated at any active channels of their respective classes. -/
theorem blockDot_normal_original (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) (i : Fin k)
    (hop : cls S.mat S.tr i = oppClass S.mat S.tr k)
    (a b : Fin D) (ha : a.val < S.blocks.outD k) (hb : b.val < S.blocks.inD k) :
    (∫ ξ, inputTest S i (i.isLt.trans k.isLt).le
      (S.history (S.outputClass k) (blockZ S.blocks K ξ) a) * blockDot S k a ξ
      ∂stdPi (K * (D * D))) =
      ((S.blocks.inD k : ℝ) / S.blocks.outD k) *
        ∫ ξ, blockHat S ⟨i, i.isLt.trans k.isLt⟩ b ξ * actualInput S k b ξ
          ∂stdPi (K * (D * D)) := by
  have h := blockDot_normal S hPL hMF k i hop a ha
  rw [← integral_blockHat_scalarInputAt S hPL hMF ⟨i, i.isLt.trans k.isLt⟩ k b hb
    (outputClass_of_opp S hop)] at h
  have hm := ((Programs.cls_eq_opp_iff S.mat S.tr).mp hop).1
  simp only [scalarInput, dite_eq_left (i.isLt.trans k.isLt), scalarInputAt_eq, hm] at h
  let q : ℝ := 1 / Real.sqrt (S.size (S.source (S.mat k)))
  have hq : q ≠ 0 := by
    apply one_div_ne_zero
    apply Real.sqrt_ne_zero'.mpr
    exact_mod_cast S.size_pos (S.source (S.mat k))
  apply mul_left_cancel₀ hq
  have hL : (∫ ξ, (q * inputTest S i (i.isLt.trans k.isLt).le
      (S.history (S.outputClass k) (blockZ S.blocks K ξ) a)) * blockDot S k a ξ
      ∂stdPi (K * (D * D))) =
      q * ∫ ξ, inputTest S i (i.isLt.trans k.isLt).le
        (S.history (S.outputClass k) (blockZ S.blocks K ξ) a) * blockDot S k a ξ
        ∂stdPi (K * (D * D)) := by
    simp_rw [mul_assoc]
    exact integral_const_mul q _
  have hR : (∫ ξ, blockHat S ⟨i, i.isLt.trans k.isLt⟩ b ξ * (q * actualInput S k b ξ)
      ∂stdPi (K * (D * D))) =
      q * ∫ ξ, blockHat S ⟨i, i.isLt.trans k.isLt⟩ b ξ * actualInput S k b ξ
        ∂stdPi (K * (D * D)) := by
    simp_rw [mul_left_comm _ q]
    exact integral_const_mul q _
  change _ = _ at hL hR
  change (∫ ξ, (q * _) * _ ∂stdPi (K * (D * D))) =
    ((S.blocks.inD k : ℝ) / S.blocks.outD k) *
      (∫ ξ, _ * (q * _) ∂stdPi (K * (D * D))) at h
  rw [hL, hR] at h
  rw [h]
  ring

#print axioms blockDot_normal_original

end TensorEngine.Blocks.CDC
