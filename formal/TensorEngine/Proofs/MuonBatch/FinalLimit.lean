/- τ*_w > 0 for the executed batch Muon program (by induction on w) and the limit of T executed batch Muon steps with
   no hypothesis on the limit: act, act' and ℓ' Lipschitz; act injective and bounded; act' never 0 and not constant;
   ℓ' never 0; η ≠ 0; ε0 ≥ 0; μ ≠ −1; B ≥ 1 and the Gram matrix of the training inputs nonsingular. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.MuonBatch.Final
import TensorEngine.Proofs.MuonBatch.Tau

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open SpanBatch

open Limits (PseudoLipschitz)
open TensorEngine.Programs.GenX.Muon (exists_pos_lt nzExec nzClip lip_nzClip)

section ExecPos

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam ε0 : ℝ}

/-- The limit moments of the executed program. -/
local notation "MS" => muMomStar C μ ks (nzExec ε0) act dact dl η lam

lemma stepOf_div_le_of_lt_bS (hB : 0 < C.B) {a w : ℕ} (h : a < C.lay.bS ((w + 1) * C.B)) :
    C.lay.stepOf a / C.B ≤ w := by
  have h1 : C.lay.stepOf a < (w + 1) * C.B := by
    unfold Lay.stepOf
    unfold Lay.bS at h
    by_cases hae : C.lay.e ≤ a
    · have : a - C.lay.e < C.lay.bsz * ((w + 1) * C.B) := by omega
      exact Nat.div_lt_of_lt_mul this
    · have : a - C.lay.e = 0 := by omega
      rw [this, Nat.zero_div]
      exact Nat.mul_pos (Nat.succ_pos w) hB
  have h2 : C.lay.stepOf a < C.B * (w + 1) := by rw [mul_comm]; exact h1
  have := Nat.div_lt_of_lt_mul h2
  omega

variable (ha : Lip act) (hd : Lip dact) (hl : ∀ b, Lip (dl b)) (hε : 0 ≤ ε0) (hB : 0 < C.B)
  (hin : FwdCond C act dact) (hη : η ≠ 0)
  (hdact : ∀ x, dact x ≠ 0) (hdact2 : ∃ y1 y2, dact y1 ≠ dact y2) (hdl : ∀ b < C.B, ∀ f, dl b f ≠ 0)
  (hbd : ∃ B, ∀ x, |act x| ≤ B)
include ha hd hl hε hB hin hη hdact hdact2 hdl hbd

/-- **τ*_w > 0 for the executed program**, every w < T (μ ≠ −1). By induction on w: with κ below τ*_(w') for all
    w' < w, the clipped program agrees with the executed one on the moments τ*_w reads, and its τ*_w > 0
    (`tau_pos`). -/
theorem tau_exec_pos (hμ : μ ≠ -1) : ∀ w < C.T, 0 < tauB C μ MS w := by
  intro w
  induction w using Nat.strong_induction_on with
  | _ w ih =>
  intro hw
  obtain ⟨κ, hκ, hlt⟩ := exists_pos_lt (fun w' => tauB C μ MS w') w fun w' hw' => ih w' hw' (hw'.trans hw)
  have hNS : (w + 1) * C.B ≤ C.lay.S := Nat.mul_le_mul_right _ hw
  have hbK : C.lay.bS ((w + 1) * C.B) ≤ C.lay.tK := C.lay.bS_le_tK (hNS.trans (S_le_nb C))
  have hmom : ∀ b < C.lay.bS ((w + 1) * C.B),
      MS b = muMomStar C μ ks (nzClip κ ε0) act dact dl η lam b := fun b hb =>
    (momStar_clip_eq hB κ (lt_of_lt_of_le hb hbK) fun a ha w' hw' =>
      (hlt w' (lt_of_lt_of_le hw' (stepOf_div_le_of_lt_bS hB (lt_of_le_of_lt ha hb)))).le).symm
  rw [tauB_congr _ _ hNS hmom]
  exact tau_pos ha hd hl (lip_nzClip hκ hε) hB hin hη hdact hdact2 hdl hbd hμ hw

/-- **A clipping level below every limit Frobenius moment**: κ > 0 with τ*_w > κ (w < T), so the clipped program is
    nondegenerate, its limit moments are the executed program's, and its τ*_w exceed κ. -/
lemma exists_clip (hμ : μ ≠ -1) : ∃ κ : ℝ, 0 < κ ∧
    NonDegenerateG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzClip κ ε0) act dact dl η lam)
      (muPsi C μ ks (nzClip κ ε0) act dact dl η lam) C.lay.tK ∧
    (∀ a < C.lay.tK, ∀ w < C.lay.stepOf a / C.B, κ ≤ tauB C μ MS w) ∧
    (∀ b < C.lay.tK, muMomStar C μ ks (nzClip κ ε0) act dact dl η lam b = MS b) ∧
    (∀ w < C.T, κ < tauB C μ (muMomStar C μ ks (nzClip κ ε0) act dact dl η lam) w) ∧
    ∀ w < C.T, κ < tauB C μ MS w := by
  have hτ := tau_exec_pos (ks := ks) (lam := lam) ha hd hl hε hB hin hη hdact hdact2 hdl hbd hμ
  obtain ⟨κ, hκ, hlt⟩ := exists_pos_lt (fun w => tauB C μ MS w) C.T hτ
  have hc : ∀ a < C.lay.tK, ∀ w < C.lay.stepOf a / C.B, κ ≤ tauB C μ MS w := fun a ha' w hw =>
    (hlt w (lt_of_lt_of_le hw (stepOf_div_le hB ha'))).le
  have hnz := lip_nzClip (ε0 := ε0) hκ hε
  have hND := mu_nonDegenerate (jointPL_muPhi (C := C) (μ := μ) (ks := ks) (η := η) (lam := lam) ha hd hl hnz)
    hB hin hη hdact hdact2 hdl hbd
  have hmom : ∀ b < C.lay.tK, muMomStar C μ ks (nzClip κ ε0) act dact dl η lam b = MS b := fun b hb =>
    momStar_clip_eq hB κ hb fun a ha' => hc a (lt_of_le_of_lt ha' hb)
  have hτc : ∀ w < C.T, κ < tauB C μ (muMomStar C μ ks (nzClip κ ε0) act dact dl η lam) w := by
    intro w hw
    have hNS : (w + 1) * C.B ≤ C.lay.S := Nat.mul_le_mul_right _ hw
    rw [tauB_congr _ MS hNS fun b hb => hmom b (lt_of_lt_of_le hb (C.lay.bS_le_tK (hNS.trans (S_le_nb C))))]
    exact hlt w hw
  exact ⟨κ, hκ, hND, hc, hmom, hτc, hlt⟩

/-- **T executed batch Muon steps in the limit**, with no hypothesis on the limit. -/
theorem muon_exec_limit_full (hμ : μ ≠ -1) :
    (∀ w < C.T, 0 < tauB C μ MS w) ∧
    (∀ b < C.lay.tK, ∀ ε > 0, Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
        |muMo C μ ks (nzExec ε0) act dact dl η lam Ws b - MS b|}) atTop (𝓝 0)) ∧
    (∀ (f : (Fin C.lay.tK → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
        |(∑ i, f (muG C μ ks (nzExec ε0) act dact dl η lam Ws i)) / n
        - ∫ ξ, f (zG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK
            (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzExec ε0) act dact dl η lam)
              (muPsi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK C.lay.tK) ξ) ∂(Programs.stdPi C.lay.tK)|})
        atTop (𝓝 0)) ∧
    (∀ t ≤ C.T, ∀ b < C.B, ∀ ε > 0, Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
        |BatchLimit.netOut act (muState C μ ks act dact dl η lam Ws ε0 t).2.1 (muState C μ ks act dact dl η lam Ws ε0 t).1
          (muState C μ ks act dact dl η lam Ws ε0 t).2.2.1 (C.x b) - MS (C.lay.outIdx (t * C.B + b))|})
        atTop (𝓝 0)) := by
  have hτ := tau_exec_pos (ks := ks) (lam := lam) ha hd hl hε hB hin hη hdact hdact2 hdl hbd hμ
  obtain ⟨κ, hκ, hND, hc, hmom, hτc, -⟩ := exists_clip (ks := ks) (lam := lam) ha hd hl hε hB hin hη hdact hdact2 hdl
    hbd hμ
  obtain ⟨h1, h2, h3⟩ := muon_exec_limit hB ha hd hl hκ hε hND hτc
  refine ⟨hτ, fun b hb => ?_, fun f L p hf => ?_, fun t ht b hb => ?_⟩
  · rw [← hmom b hb]; exact h1 b hb
  · have hz := zG_clip_eq hB κ (le_refl C.lay.tK) hc
    have h := h2 f L p hf
    rw [hz] at h
    exact h
  · have hk : C.lay.outIdx (t * C.B + b) < C.lay.tK :=
      C.lay.idx_lt_tK (by unfold Lay.bsz; omega) (lt_nb ht hb)
    rw [← hmom _ hk]
    exact h3 t ht b hb

end ExecPos

end TensorEngine.Programs.GenX.MuonBatch
