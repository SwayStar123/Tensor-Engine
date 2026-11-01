/- The limit of T executed batch Muon steps with no pivot, rank or input condition. The executed program's inputs are
   mean-square stable and its moments have stable averages at its limit moments (`MuonBatch/Stab.lean`) when act' is
   bounded and the executed normalisation τ ↦ 1/(√τ + ε0) is continuous at every limit Frobenius moment τ*_w the
   program reads: ε0 > 0, or τ*_w > 0 for every w < T (`nz_cont`). So the frozen master theorem applies
   (`GenX.netsorGenM_master_frozen_lt`; the moment map at the horizon is read by no instruction). Degree-1 tests and
   every moment; no clip, so no condition on the limit when ε0 > 0. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.MuonBatch.Final
import TensorEngine.Proofs.MuonBatch.Stab
import TensorEngine.Proofs.Programs.Degenerate.Frozen

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open Limits (PseudoLipschitz)
open TensorEngine.Programs.GenX.Muon (nzExec continuousAt_nzExec)

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam ε0 : ℝ}

/-- The limit moments of the executed program. -/
local notation "MS" => muMomStar C μ ks (nzExec ε0) act dact dl η lam

/-- The limit moments of the executed program at stage k. -/
local notation "MK" k:max => fun c : Fin k => momStar C.lay.tMat C.lay.tTr (fun _ => 1)
  (muPhi C μ ks (nzExec ε0) act dact dl η lam) (muPsi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK c

/-- The executed normalisation is continuous at the limit Frobenius moments of the first W ≤ T steps, read at a stage
    k that holds their moments. -/
lemma nz_cont (hε : 0 ≤ ε0) (hτ : 0 < ε0 ∨ ∀ w < C.T, 0 < tauB C μ MS w) {k W : ℕ} (hW : W ≤ C.T)
    (hk : ∀ w < W, C.lay.bS ((w + 1) * C.B) ≤ k) : ∀ w < W, ContinuousAt (nzExec ε0) (tauB C μ (eg (MK k)) w) := by
  intro w hw
  refine continuousAt_nzExec hε (hτ.imp id fun h => ?_)
  have hwT : w < C.T := lt_of_lt_of_le hw hW
  rw [tauB_congr _ MS (N_le_S' (t := C.T) le_rfl hwT) fun b hb => ?_]
  · exact h w hwT
  · have hbk : b < k := lt_of_lt_of_le hb (hk w hw)
    simp only [eg, dif_pos hbk]
    rfl

lemma nz_cont_stage (hε : 0 ≤ ε0) (hτ : 0 < ε0 ∨ ∀ w < C.T, 0 < tauB C μ MS w) (hB : 0 < C.B) {k : ℕ}
    (hk : k < C.lay.tK) : ∀ w < C.lay.stepOf k / C.B, ContinuousAt (nzExec ε0) (tauB C μ (eg (MK k)) w) :=
  nz_cont hε hτ (stepOf_div_le hB hk) fun w hw => by
    have hea : C.lay.e ≤ k := by
      by_contra h
      have : C.lay.stepOf k = 0 := by
        unfold Lay.stepOf
        rw [show k - C.lay.e = 0 by omega, Nat.zero_div]
      rw [this, Nat.zero_div] at hw
      exact Nat.not_lt_zero _ hw
    exact (C.lay.bS_le_bS (step_bound hw)).trans (C.lay.bS_stepOf_le hea)

variable {Bd : ℝ} (ha : Lip act) (hd : Lip dact) (hdB : ∀ x, |dact x| ≤ Bd) (hl : ∀ b, Lip (dl b)) (hε : 0 ≤ ε0)
  (hτ : 0 < ε0 ∨ ∀ w < C.T, 0 < tauB C μ (muMomStar C μ ks (nzExec ε0) act dact dl η lam) w) (hB : 0 < C.B)
include ha hd hdB hl hε hτ hB

/-- **T executed batch Muon steps in the limit, no pivot or input condition**: every moment, every degree-1
    pseudo-Lipschitz average of the G-vars and the executed outputs on the training inputs converge in probability. -/
theorem muon_frozen_limit :
    (∀ b < C.lay.tK, ∀ ε > 0, Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
        |muMo C μ ks (nzExec ε0) act dact dl η lam Ws b - MS b|}) atTop (𝓝 0)) ∧
    (∀ (f : (Fin C.lay.tK → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε > 0,
      Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
        |(∑ i, f (muG C μ ks (nzExec ε0) act dact dl η lam Ws i)) / n
        - ∫ ξ, f (zG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK
            (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzExec ε0) act dact dl η lam)
              (muPsi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK C.lay.tK) ξ) ∂(Programs.stdPi C.lay.tK)|})
        atTop (𝓝 0)) ∧
    (∀ t ≤ C.T, ∀ b < C.B, ∀ ε > 0, Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
        |BatchLimit.netOut act (muState C μ ks act dact dl η lam Ws ε0 t).2.1
          (muState C μ ks act dact dl η lam Ws ε0 t).1 (muState C μ ks act dact dl η lam Ws ε0 t).2.2.1 (C.x b)
          - MS (C.lay.outIdx (t * C.B + b))|})
        atTop (𝓝 0)) := by
  have hlc : ∀ b, Continuous (dl b) := fun b => (hl b).continuous
  have hφS : ∀ k < C.lay.tK, MsStab (muPhi C μ ks (nzExec ε0) act dact dl η lam k) (MK k) := fun k hk => by
    have hc := nz_cont_stage (C := C) (μ := μ) (ks := ks) (act := act) (dact := dact) (dl := dl) (η := η)
      (lam := lam) hε hτ hB hk
    exact msStab_muPhi ha hd hdB hlc hc
  have hψS : ∀ b < C.lay.tK, AvgStab (muPsi C μ ks (nzExec ε0) act dact dl η lam b) (MK b) := fun b hb => by
    have hc := nz_cont_stage (C := C) (μ := μ) (ks := ks) (act := act) (dact := dact) (dl := dl) (η := η)
      (lam := lam) hε hτ hB hb
    exact avgStab_muPsi ha hd hdB hlc hc
  have h := netsorGenM_master_frozen_lt C.lay.tMat C.lay.tTr (fun _ => 1) hφS hψS
  refine ⟨fun b hb ε hε' => h.2 b hb ε hε', fun f L hf ε hε' => h.1 f L hf ε hε', fun t ht b hb ε hε' => ?_⟩
  have hp : C.lay.S + 1 < C.lay.bsz := by
    unfold Lay.bsz
    omega
  have hk : C.lay.outIdx (t * C.B + b) < C.lay.tK := C.lay.idx_lt_tK hp (lt_nb ht hb)
  refine (h.2 _ hk ε hε').congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  rw [(muState_out (C := C) (μ := μ) (ks := ks) (act := act) (dact := dact) (dl := dl) (η := η) (lam := lam)
    (ε0 := ε0) (Ws := Ws) hB ht hb).1]
  rfl

end TensorEngine.Programs.GenX.MuonBatch
