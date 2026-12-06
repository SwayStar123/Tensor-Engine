/- The limit of T executed batch Muon steps with the clip internal to the proof, and nondegeneracy.

   Inside the proof κ is any positive number below every τ*_w (w < T, `tau_exec_pos`): the clipped program
   (normalisation 1/(√max(τ, κ) + ε0)) then has the same limit as the executed one (`thetaStarG_congr_at`: the two agree
   at the limit moments), it is nondegenerate (`mu_nonDegenerate`), and `muon_exec_limit` transfers its limit to the
   executed program. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.MuonBatch.Limit
import TensorEngine.Proofs.Programs.Degenerate.FrozenDefs
import TensorEngine.Proofs.MuonBatch.Pivots

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open Limits (PseudoLipschitz)
open TensorEngine.Programs.GenX.Muon (nzExec nzClip lip_nzClip)

section Nondeg

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ}

/-- **The batch Muon program is nondegenerate** (any normalisation map for which it is jointly pseudo-Lipschitz). -/
theorem mu_nonDegenerate (hφ : JointPL (muPhi C μ ks nz act dact dl η lam)) (hB : 0 < C.B)
    (hin : FwdCond C act dact) (hη : η ≠ 0)
    (hdact : ∀ x, dact x ≠ 0) (hdact2 : ∃ y1 y2, dact y1 ≠ dact y2) (hdl : ∀ b < C.B, ∀ f, dl b f ≠ 0)
    (hbd : ∃ B, ∀ x, |act x| ≤ B) :
    NonDegenerateG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam)
      (muPsi C μ ks nz act dact dl η lam) C.lay.tK := by
  have hpiv := mu_pivots hφ hB hin hη hdact hdact2 hdl hbd
  have hSnb : C.lay.S < C.lay.nb := by show C.T * C.B < C.T * C.B + C.B; omega
  intro u j huj hj hm
  have hu : u < C.lay.tK := huj.trans hj
  by_cases hWu : C.lay.isW u
  · rcases (C.lay.isW_iff).1 hWu with ⟨p, rfl⟩ | ⟨p, hpS, rfl⟩
    · have hp1 : p + 1 < C.lay.nb := by
        by_contra hT
        have hWj : C.lay.isW j := by
          by_contra h
          rw [C.lay.tMat_fIdx] at hm
          exact C.lay.tMat_ne_zero hj h hm.symm
        rcases (C.lay.isW_iff).1 hWj with ⟨p2, rfl⟩ | ⟨p2, hp2, rfl⟩
        · have h12 : p < p2 := by
            by_contra h
            rcases (not_lt.1 h).lt_or_eq with h | h
            · exact absurd huj (not_lt.2 (C.lay.fIdx_lt_fIdx h).le)
            · rw [h] at huj; exact lt_irrefl _ huj
          exact absurd hj (not_lt.2 (C.lay.tK_le_fIdx (by omega)))
        · have : p ≤ p2 := by
            by_contra h
            exact absurd huj (not_lt.2 (C.lay.bIdx_lt_fIdx (not_le.1 h)).le)
          omega
      exact (hpiv p hp1).1
    · exact (hpiv p (by omega)).2 hpS
  · exfalso
    by_cases hWj : C.lay.isW j
    · have h0 : C.lay.tMat j = 0 := by unfold Lay.tMat; rw [if_pos hWj]
      exact C.lay.tMat_ne_zero hu hWu (hm.trans h0)
    · exact absurd (C.lay.tMat_inj hu hj hWu hWj hm) huj.ne

end Nondeg

section Clip

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam ε0 : ℝ}

/-- The limit moments of the executed program. -/
local notation "MS" => muMomStar C μ ks (nzExec ε0) act dact dl η lam

/-- The stored limit moments of the executed program at stage a. -/
local notation "ME" a:max => fun b : Fin a => pg (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1)
  (muPhi C μ ks (nzExec ε0) act dact dl η lam) (muPsi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK a) 4 b b

lemma stepOf_div_le (hB : 0 < C.B) {a : ℕ} (ha : a < C.lay.tK) : C.lay.stepOf a / C.B ≤ C.T := by
  have hnb : 0 < C.lay.nb := by show 0 < C.T * C.B + C.B; omega
  exact div_le_T (C := C) (C.lay.stepOf_lt_nb hnb ha)

/-- At the executed program's limit moments of stage a, the executed and the clipped maps agree when the clip is
    inactive at the cores the stage reads. -/
lemma clip_agree (hB : 0 < C.B) (κ : ℝ) {a : ℕ} (ha : a < C.lay.tK)
    (hc : ∀ w < C.lay.stepOf a / C.B, κ ≤ tauB C μ MS w) (u : Fin a → ℝ) :
    muPhi C μ ks (nzExec ε0) act dact dl η lam a (ME a) u
        = muPhi C μ ks (nzClip κ ε0) act dact dl η lam a (ME a) u ∧
    muPsi C μ ks (nzExec ε0) act dact dl η lam a (ME a) u
        = muPsi C μ ks (nzClip κ ε0) act dact dl η lam a (ME a) u := by
  have hcore : ∀ w < C.lay.stepOf a / C.B,
      coreB C μ ks (nzExec ε0) (eg (ME a)) w = coreB C μ ks (nzClip κ ε0) (eg (ME a)) w := by
    intro w hw
    have hwk := step_bound hw
    have hea : C.lay.e ≤ a := by
      by_contra h
      have : C.lay.stepOf a = 0 := by
        unfold Lay.stepOf
        have : a - C.lay.e = 0 := by omega
        rw [this, Nat.zero_div]
      rw [this] at hw
      simp at hw
    have hwT : w < C.T := lt_of_lt_of_le hw (stepOf_div_le hB ha)
    refine (core_clip_eq _ w ?_).symm
    rw [tauB_congr _ MS (N_le_S' (t := C.T) le_rfl hwT) fun b hb => ?_]
    · exact hc w hw
    · have hba : b < a := lt_of_lt_of_le hb ((C.lay.bS_le_bS hwk).trans (C.lay.bS_stepOf_le hea))
      simp only [eg, dif_pos hba]
      exact momStar_eq C.lay.tMat C.lay.tTr (fun _ => 1) _ _ hba
  exact ⟨muPhi_nz _ _ a _ u hcore, muPsi_nz _ _ a _ u hcore⟩

lemma theta_clip_eq (hB : 0 < C.B) (κ : ℝ) {k : ℕ} (hk : k ≤ C.lay.tK)
    (hc : ∀ a < k, ∀ w < C.lay.stepOf a / C.B, κ ≤ tauB C μ MS w) :
    thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzClip κ ε0) act dact dl η lam)
        (muPsi C μ ks (nzClip κ ε0) act dact dl η lam) C.lay.tK k
      = thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzExec ε0) act dact dl η lam)
        (muPsi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK k :=
  thetaStarG_congr_at C.lay.tMat C.lay.tTr (fun _ => 1) C.lay.tK k fun a ha u =>
    clip_agree hB κ (lt_of_lt_of_le ha hk) (hc a ha) u

lemma zG_clip_eq (hB : 0 < C.B) (κ : ℝ) {k : ℕ} (hk : k ≤ C.lay.tK)
    (hc : ∀ a < k, ∀ w < C.lay.stepOf a / C.B, κ ≤ tauB C μ MS w) :
    zG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzClip κ ε0) act dact dl η lam) k
        (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzClip κ ε0) act dact dl η lam)
          (muPsi C μ ks (nzClip κ ε0) act dact dl η lam) C.lay.tK k)
      = zG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzExec ε0) act dact dl η lam) k
        (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzExec ε0) act dact dl η lam)
          (muPsi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK k) := by
  rw [theta_clip_eq hB κ hk hc]
  refine (zG_congr_phi C.lay.tMat C.lay.tTr (fun _ => 1) _ fun a ha u => ?_).symm
  have hm : (fun b : Fin a => pg (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1)
      (muPhi C μ ks (nzExec ε0) act dact dl η lam) (muPsi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK k) 4 b b)
      = ME a := funext fun b => pg_thetaStarGM_stage C.lay.tMat C.lay.tTr (fun _ => 1) _ _ ha.le 4 b.isLt b.isLt
  rw [hm]
  exact (clip_agree hB κ (lt_of_lt_of_le ha hk) (hc a ha) u).1

lemma momStar_clip_eq (hB : 0 < C.B) (κ : ℝ) {b : ℕ} (hb : b < C.lay.tK)
    (hc : ∀ a ≤ b, ∀ w < C.lay.stepOf a / C.B, κ ≤ tauB C μ MS w) :
    muMomStar C μ ks (nzClip κ ε0) act dact dl η lam b = MS b := by
  change momStar C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzClip κ ε0) act dact dl η lam)
      (muPsi C μ ks (nzClip κ ε0) act dact dl η lam) C.lay.tK b =
    momStar C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzExec ε0) act dact dl η lam)
      (muPsi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK b
  unfold momStar
  rw [zG_clip_eq hB κ hb.le fun a ha => hc a ha.le, theta_clip_eq hB κ hb.le fun a ha => hc a ha.le]
  congr 1
  funext ξ
  exact (clip_agree hB κ hb (hc b le_rfl) _).2.symm

end Clip

end TensorEngine.Programs.GenX.MuonBatch
