/- The pre-norm residual network's T-step training program converges (master theorem for mean-square stable NETSOR⊤+
   programs): every degree-1 pseudo-Lipschitz average of the G-vars and every moment converges in probability to its
   limit row-map value, with no nondegeneracy hypothesis. The norm's scale function sc is abstract and Lipschitz (the
   executed norm has sc(m) = 1/sqrt(m + ε)); its moment-dependent coefficients are handled by the `MsStab`/`Plx`
   calculus (`RowsStab.lean`, `RowsPL.lean`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.PreNormLimit.RowsPL
import TensorEngine.Proofs.PreNormLimit.RowsStab
import TensorEngine.Proofs.Programs.Degenerate.Frozen

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.PreNorm

open TensorEngine.Programs TensorEngine.Programs.GenX
open Limits (PseudoLipschitz)

section Limit

variable {act dact dl sc : ℝ → ℝ} {B : ℝ} (c ηu ηW ηv γ s0 σv : ℝ) (L T : ℕ)

/-- A Lipschitz function of one real variable is continuous. -/
lemma lip_continuous {g : ℝ → ℝ} (hg : Lip g) : Continuous g := by
  obtain ⟨L, hL0, hL⟩ := hg
  refine Metric.continuous_iff.2 fun x ε hε => ⟨ε / (L + 1), by positivity, fun y hy => ?_⟩
  rw [Real.dist_eq] at hy ⊢
  calc |g y - g x| ≤ L * |y - x| := hL y x
    _ ≤ L * (ε / (L + 1)) := mul_le_mul_of_nonneg_left hy.le hL0
    _ < ε := by
        rw [mul_div_assoc', div_lt_iff₀ (by positivity)]
        nlinarith

/-- **Infinite-width limit of the pre-norm network's training program.** For act, act', ℓ' and sc Lipschitz and act'
    bounded: every degree-1 pseudo-Lipschitz average of the G-vars converges in probability to the expectation under the
    limit row map, and every moment converges to its limit value. -/
theorem preT_limit (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl) (hsc : Lip sc) :
    (∀ (f : (Fin (tK L T) → ℝ) → ℝ) (Lf : ℝ), PseudoLipschitz f Lf 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (L + 3) n {Ws | ε ≤ |(∑ i, f (GenX.gvarsT (rMat L T) (rTr L T)
          (GenX.xM (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T) (rPsi act dact dl sc c ηu ηW ηv γ L T))
            n (tK L T) Ws i)) / n
        - ∫ ξ, f (GenX.zG (rMat L T) (rTr L T) (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T) (tK L T)
            (GenX.thetaStarG (rMat L T) (rTr L T) (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T)
              (rPsi act dact dl sc c ηu ηW ηv γ L T) (tK L T) (tK L T)) ξ) ∂(stdPi (tK L T))|}) atTop (𝓝 0)) ∧
    (∀ b ≤ tK L T, ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (L + 3) n {Ws | ε ≤ |GenX.momF (rPsi act dact dl sc c ηu ηW ηv γ L T)
          (GenX.gvarsT (rMat L T) (rTr L T) (GenX.xM (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T)
            (rPsi act dact dl sc c ηu ηW ηv γ L T)) n (tK L T) Ws) b
        - GenX.momStar (rMat L T) (rTr L T) (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T)
            (rPsi act dact dl sc c ηu ηW ηv γ L T) (tK L T) b|}) atTop (𝓝 0)) := by
  have h := netsorGenM_master_frozen (rMat L T) (rTr L T) (rSig s0 σv)
    (jointPL_rPsi c ηu ηW ηv γ L T ha hd hl hsc) (K := tK L T)
    (fun k _ => msStab_rPhi c ηu ηW ηv γ L T ha hd hB (lip_continuous hl) (lip_continuous hsc) _)
    (fun b _ => avgStab_rPsi c ηu ηW ηv γ L T ha hd hB (lip_continuous hl) (lip_continuous hsc) _)
  exact ⟨h.1, fun b hb ε hε => h.2 b hb ε hε⟩

end Limit

end TensorEngine.Programs.PreNorm
