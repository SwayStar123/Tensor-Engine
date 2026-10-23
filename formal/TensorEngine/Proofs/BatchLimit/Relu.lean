/- The relu batch program under the two program-level hypotheses of the piecewise master theorem (round 3's
   `NonSmooth` area): nondegeneracy of the pivots (`NonDegenerateG`) and no atom at the kinks (`KinksOK`). Round 3
   discharges both for ONE training input (`relu_t_nonDegenerate`, `relu_t_kinksOK`); for B > 1 they are assumed here
   (they depend on the inputs: e.g. repeated inputs give zero pivots), and the conclusions are those of
   `netsor_relu_mlp_t_steps` for the batch program: pseudo-Lipschitz averages of EVERY degree, every moment, and the
   executed outputs on every batch and evaluation input. -/
import TensorEngine.Proofs.BatchLimit.Limit
import TensorEngine.Proofs.BatchLimit.ReluEval

open Filter Topology

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX (Lip NonDegenerateG rankStable_of_nonDegenerate momF)
open TensorEngine.Programs.GenX.NonSmooth (KinksOK netsorPW_master netsorPW_moments heav pwFun)
open Limits (PseudoLipschitz)

namespace Cfg

variable {c : Cfg}

/-- **T batch SGD steps of a relu MLP at infinite width, given nondegenerate pivots and no kink atoms.** -/
theorem relu_limit_of_pivots (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    (hND : NonDegenerateG c.tMat c.tTr (fun _ => 1) c.tPhi c.tPsi c.K)
    (hKO : KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K) :
    (∀ (f : (Fin c.K → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |c.avgEmp Ws f - c.avgLim f|}) atTop (𝓝 0)) ∧
    (∀ b ≤ c.K, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n
      {Ws | ε ≤ |momF c.tPsi (c.tG Ws) b - c.momLim b|}) atTop (𝓝 0)) ∧
    (∀ t ≤ c.T, ∀ b : ℕ, b < c.P → ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |netOut c.act
        (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 (c.inp b)
      - c.momLim (c.outIdx (t * c.P + b))|}) atTop (𝓝 0)) := by
  have hφ := tPhiE_wf hl
  have hψ := tPsiE_wf hl
  have hND' : NonDegenerateG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K := by
    rw [pwFun_tPhiE hact hdact, pwFun_tPsiE hact hdact]
    exact hND
  have hRS := rankStable_of_nonDegenerate _ _ _ hND'
  have hmaster := netsorPW_master c.tMat c.tTr (fun _ => 1) hφ hψ c.K hRS hKO
  have hmom := fun b (hb : b ≤ c.K) => netsorPW_moments c.tMat c.tTr (fun _ => 1) hφ hψ c.K hRS hKO hb
  rw [pwFun_tPhiE hact hdact, pwFun_tPsiE hact hdact] at hmaster hmom
  have hmom' : ∀ b ≤ c.K, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n
      {Ws | ε ≤ |momF c.tPsi (c.tG Ws) b - c.momLim b|}) atTop (𝓝 0) := fun b hb ε hε => hmom b hb ε hε
  refine ⟨hmaster, hmom', fun t ht b hb ε hε => ?_⟩
  have hk : c.outIdx (t * c.P + b) < c.K := c.outIdx_lt_K (c.sub_lt_nb ht hb)
  refine (hmom' (c.outIdx (t * c.P + b)) hk.le ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  rw [(c.tState_out Ws ht hb).1]

end Cfg

end TensorEngine.BatchLimit
