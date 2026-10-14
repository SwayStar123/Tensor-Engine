/- The residual network's T-step training program converges (master theorem for mean-square stable NETSOR⊤+
   programs): every degree-1 pseudo-Lipschitz average of the G-vars and every moment converges in probability to its
   limit row-map value, with no nondegeneracy hypothesis. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Degenerate.Frozen
import TensorEngine.Proofs.ResidualLimit.RowsPL
import TensorEngine.Proofs.ResidualLimit.RowsStab

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.ResNet

open TensorEngine.Programs.GenX
open Limits (PseudoLipschitz)

section Limit

variable {act dact dl : ℝ → ℝ} {B : ℝ} (c ηu ηW ηv s0 σv : ℝ) (L T : ℕ)

lemma lip_continuous {g : ℝ → ℝ} (hg : Lip g) : Continuous g := by
  obtain ⟨L, hL0, hL⟩ := hg
  refine Metric.continuous_iff.2 fun x ε hε => ⟨ε / (L + 1), by positivity, fun y hy => ?_⟩
  rw [Real.dist_eq] at hy ⊢
  calc |g y - g x| ≤ L * |y - x| := hL y x
    _ ≤ L * (ε / (L + 1)) := mul_le_mul_of_nonneg_left hy.le hL0
    _ < ε := by
        rw [mul_div_assoc', div_lt_iff₀ (by positivity)]
        nlinarith

theorem resT_limit (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl) :
    (∀ (f : (Fin (tK L T) → ℝ) → ℝ) (Lf : ℝ), PseudoLipschitz f Lf 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (L + 3) n {Ws | ε ≤ |(∑ i, f (GenX.gvarsT (rMat L T) (rTr L T)
          (GenX.xM (rSig s0 σv) (rPhi act dact dl c ηu ηW ηv L T) (rPsi act dact dl c ηu ηW ηv L T)) n (tK L T) Ws i)) / n
        - ∫ ξ, f (GenX.zG (rMat L T) (rTr L T) (rSig s0 σv) (rPhi act dact dl c ηu ηW ηv L T) (tK L T)
            (GenX.thetaStarG (rMat L T) (rTr L T) (rSig s0 σv) (rPhi act dact dl c ηu ηW ηv L T)
              (rPsi act dact dl c ηu ηW ηv L T) (tK L T) (tK L T)) ξ) ∂(stdPi (tK L T))|}) atTop (𝓝 0)) ∧
    (∀ b ≤ tK L T, ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (L + 3) n {Ws | ε ≤ |GenX.momF (rPsi act dact dl c ηu ηW ηv L T)
          (GenX.gvarsT (rMat L T) (rTr L T) (GenX.xM (rSig s0 σv) (rPhi act dact dl c ηu ηW ηv L T)
            (rPsi act dact dl c ηu ηW ηv L T)) n (tK L T) Ws) b
        - GenX.momStar (rMat L T) (rTr L T) (rSig s0 σv) (rPhi act dact dl c ηu ηW ηv L T)
            (rPsi act dact dl c ηu ηW ηv L T) (tK L T) b|}) atTop (𝓝 0)) := by
  have h := netsorGenM_master_frozen (rMat L T) (rTr L T) (rSig s0 σv)
    (jointPL_rPsi c ηu ηW ηv L T ha hd hl) (K := tK L T)
    (fun k _ => msStab_rPhi c ηu ηW ηv L T ha hd hB (lip_continuous hl) _)
    (fun b _ => avgStab_rPsi c ηu ηW ηv L T ha hd hB (lip_continuous hl) _)
  exact ⟨h.1, fun b hb ε hε => h.2 b hb ε hε⟩

end Limit

end TensorEngine.Programs.ResNet
