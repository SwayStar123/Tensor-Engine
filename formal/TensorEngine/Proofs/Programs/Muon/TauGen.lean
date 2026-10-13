/- Generic tools for τ*_w > 0 (`TauPos.lean`): the Cholesky identity of `cholRec` at nonzero pivots, integrals over a
   later stage of the limit row map of functions of the first q coordinates, and the sum-of-squares form of
   tr(C P C Q) for Gram matrices P = ℓ ℓᵀ, Q = m mᵀ. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MRowCvp
import TensorEngine.Proofs.Programs.Kernel

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX.Muon

/-! ### The Cholesky identity -/

section Chol

variable {N : ℕ} (c : ℕ → Fin N) (Γ : ℕ → ℕ → ℝ)

/-- At a nonzero pivot L_ss, Γ_ks = Σ_(t ≤ s, class of k) L_st L_kt (s ≤ k in the class of k). -/
lemma chol_identity {k s : ℕ} (hsk : s ≤ k) (hc : c s = c k) (hpiv : cholRec c Γ s s ≠ 0) :
    Γ k s = ∑ t : Fin (s + 1), if c t = c k then cholRec c Γ s t * cholRec c Γ k t else 0 := by
  rw [Fin.sum_univ_castSucc]
  simp only [Fin.val_castSucc, Fin.val_last, if_pos hc]
  rcases hsk.lt_or_eq with h | rfl
  · rw [cholRec_lt_same c Γ h hc]
    field_simp
    ring
  · have hd := cholRec_diag c Γ s
    have hpos : 0 < Γ s s - ∑ t : Fin s, (if c t = c s then cholRec c Γ s t ^ 2 else 0) := by
      by_contra hn
      exact hpiv (by rw [hd]; exact Real.sqrt_eq_zero'.2 (not_lt.1 hn))
    have hsq : cholRec c Γ s s * cholRec c Γ s s
        = Γ s s - ∑ t : Fin s, (if c t = c s then cholRec c Γ s t ^ 2 else 0) := by
      rw [hd, Real.mul_self_sqrt hpos.le]
    have hsum : (∑ t : Fin s, if c t = c s then cholRec c Γ s t * cholRec c Γ s t else 0)
        = ∑ t : Fin s, if c t = c s then cholRec c Γ s t ^ 2 else 0 :=
      Finset.sum_congr rfl fun t _ => by split_ifs <;> ring
    rw [hsum, hsq]
    ring

end Chol

/-! ### Integrals over a later stage -/

section Stage

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (hφ : JointPL φ)
include hφ

/-- A continuous function of the first q G-var coordinates has the same integral at every later stage. -/
theorem integral_stage (K q : ℕ) (F : (Fin q → ℝ) → ℝ) (hF : Continuous F) :
    ∀ j (h : q ≤ j), ∫ ξ, F (fun c : Fin q => zG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) ξ (Fin.castLE h c))
        ∂(stdPi j) = ∫ η, F (zG mat tr σ φ q (thetaStarG mat tr σ φ ψ K q) η) ∂(stdPi q) := by
  intro j h
  induction j, h using Nat.le_induction with
  | base => rfl
  | succ j hj ih =>
      have hrest : restP (thetaStarG mat tr σ φ ψ K (j + 1)) = thetaStarG mat tr σ φ ψ K j := restP_growP _ _
      have hfun : ∀ ξ : Fin (j + 1) → ℝ,
          F (fun c : Fin q => zG mat tr σ φ (j + 1) (thetaStarG mat tr σ φ ψ K (j + 1)) ξ
              (Fin.castLE (hj.trans (Nat.le_succ j)) c))
            = (fun η => F (fun c : Fin q => zG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) η (Fin.castLE hj c)))
              (Fin.init ξ) := by
        intro ξ
        simp only
        rw [← hrest, ← init_zGM mat tr σ φ]
        rfl
      simp_rw [hfun]
      have hc : Continuous fun η => F (fun c : Fin q => zG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) η
          (Fin.castLE hj c)) :=
        hF.comp (continuous_pi fun c => (continuous_apply (Fin.castLE hj c)).comp
          (continuous_zGM mat tr σ hφ (thetaStarG mat tr σ φ ψ K j)))
      rw [← integral_map (measurable_init j).aemeasurable hc.aestronglyMeasurable, stdPi_map_init, ih]

end Stage

/-! ### tr(C P C Q) as a sum of squares -/

/-- With P_sr = Σ_t ℓ_st ℓ_rt and Q_sr = Σ_t m_st m_rt: Σ_(s,r) c_s c_r P_sr Q_sr = Σ_(t,t') (Σ_s c_s ℓ_st m_st')². -/
lemma sum_sq_form {K : ℕ} (c : Fin K → ℝ) (l m : Fin K → Fin K → ℝ) :
    ∑ s, ∑ r, c s * c r * (∑ t, l s t * l r t) * (∑ t', m s t' * m r t')
      = ∑ t, ∑ t', (∑ s, c s * l s t * m s t') ^ 2 := by
  symm
  calc ∑ t, ∑ t', (∑ s, c s * l s t * m s t') ^ 2
      = ∑ t, ∑ t', ∑ s, ∑ r, (c s * l s t * m s t') * (c r * l r t * m r t') := by
        simp only [sq, Finset.sum_mul_sum]
    _ = ∑ t, ∑ s, ∑ t', ∑ r, (c s * l s t * m s t') * (c r * l r t * m r t') :=
        Finset.sum_congr rfl fun t _ => Finset.sum_comm
    _ = ∑ s, ∑ t, ∑ t', ∑ r, (c s * l s t * m s t') * (c r * l r t * m r t') := Finset.sum_comm
    _ = ∑ s, ∑ t, ∑ r, ∑ t', (c s * l s t * m s t') * (c r * l r t * m r t') :=
        Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun t _ => Finset.sum_comm
    _ = ∑ s, ∑ r, ∑ t, ∑ t', (c s * l s t * m s t') * (c r * l r t * m r t') :=
        Finset.sum_congr rfl fun s _ => Finset.sum_comm
    _ = _ := Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun r _ => by
        rw [mul_assoc, Finset.sum_mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun t _ => ?_
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun t' _ => by ring

end TensorEngine.Programs.GenX.Muon
