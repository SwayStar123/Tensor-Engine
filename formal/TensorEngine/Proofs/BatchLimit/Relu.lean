/- The relu batch program at infinite width under the no-atom hypothesis of the piecewise master theorem
   (`KinksOK`; round 3 discharges it for ONE training input, `relu_t_kinksOK`; for B > 1 it is assumed). With no pivot
   hypothesis (`relu_limit`, round 6: the frozen route, `netsorPW_master_frozen`, with the stability of `ReluStab.lean`)
   degree-1 pseudo-Lipschitz averages, every moment and the executed outputs on every batch and evaluation input
   converge, repeated or dependent inputs included. Under nondegenerate pivots (`NonDegenerateG`) averages of EVERY
   degree converge (`relu_limit_of_pivots`, the rank-stable piecewise master theorem). -/
import TensorEngine.Proofs.BatchLimit.Limit
import TensorEngine.Proofs.BatchLimit.ReluStab

open Filter Topology

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX (Lip NonDegenerateG rankStable_of_nonDegenerate momF)
open TensorEngine.Programs.GenX.NonSmooth (KinksOK netsorPW_master netsorPW_moments netsorPW_master_frozen heav pwFun)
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

/-- **T batch SGD steps of a relu MLP at infinite width, no pivot hypothesis**: under no atom at the kinks, degree-1
    pseudo-Lipschitz averages, every moment and the executed outputs converge. -/
theorem relu_limit (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    (hKO : KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K) :
    (∀ (f : (Fin c.K → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |c.avgEmp Ws f - c.avgLim f|}) atTop (𝓝 0)) ∧
    (∀ b ≤ c.K, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n
      {Ws | ε ≤ |momF c.tPsi (c.tG Ws) b - c.momLim b|}) atTop (𝓝 0)) ∧
    (∀ t ≤ c.T, ∀ b : ℕ, b < c.P → ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |netOut c.act
        (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 (c.inp b)
      - c.momLim (c.outIdx (t * c.P + b))|}) atTop (𝓝 0)) := by
  have h := netsorPW_master_frozen (tPhiE_wf hl) (tPsiE_wf hl) hKO
    (fun k hk => by
      rw [congrFun (pwFun_tPhiE hact hdact) k]
      exact stabAlong_tPhi hact hdact hl hKO hk)
    (fun b hb => by
      rw [congrFun (pwFun_tPsiE hact hdact) b]
      exact avgStabAlong_tPsi hact hdact hl hKO hb)
  rw [pwFun_tPhiE hact hdact, pwFun_tPsiE hact hdact] at h
  refine ⟨h.1, fun b hb ε hε => h.2 b hb ε hε, fun t ht b hb ε hε => ?_⟩
  have hk : c.outIdx (t * c.P + b) < c.K := c.outIdx_lt_K (c.sub_lt_nb ht hb)
  refine (h.2 (c.outIdx (t * c.P + b)) hk.le ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  rw [(c.tState_out Ws ht hb).1]
  rfl

end Cfg

end TensorEngine.BatchLimit
