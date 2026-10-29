/- The relu batch program at infinite width under the no-atom hypothesis of the piecewise master theorem
   (`KinksOK`; round 3 discharges it for ONE training input, `relu_t_kinksOK`; for B > 1 it is assumed). With no pivot
   hypothesis (`relu_limit`, round 6: the frozen route, `netsorPW_master_frozen`, with the stability of `ReluStab.lean`)
   degree-1 pseudo-Lipschitz averages, every moment and the executed outputs on every batch and evaluation input
   converge, repeated or dependent inputs included. Under nondegenerate pivots (`NonDegenerateG`) averages of EVERY
   degree converge (`relu_limit_of_pivots`, the rank-stable piecewise master theorem). -/
import TensorEngine.Proofs.BatchLimit.Limit
import TensorEngine.Proofs.BatchLimit.ReluKinks
import TensorEngine.Proofs.BatchLimit.Trained

open Filter Topology

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX (Lip NonDegenerateG rankStable_of_nonDegenerate momF StabAlong AvgStabAlong
  avgStabAlong_congr avgStabAlong_mul stabAlong_comp stabAlong_lip)
open TensorEngine.Programs.GenX.NonSmooth (KinksOK netsorPW_master netsorPW_moments netsorPW_master_frozen
  netsorPW_avg_frozen heav pwFun fnE eval_fnE wf_fnE nk_fnE cstE eval_cstE wf_cstE noKink_cstE limPt_eq)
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

lemma stabAlong_tPhi' (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    (hKO : KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K) :
    ∀ k < c.K, StabAlong (c.frz k) (pwFun c.tPhiE k) (c.mst k) := fun k hk => by
  rw [congrFun (pwFun_tPhiE hact hdact) k]
  exact stabAlong_tPhi hact hdact hl hKO hk

lemma avgStabAlong_tPsi' (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    (hKO : KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K) :
    ∀ b ≤ c.K, AvgStabAlong (c.frz b) (pwFun c.tPsiE b) (c.mst b) := fun b hb => by
  rw [congrFun (pwFun_tPsiE hact hdact) b]
  exact avgStabAlong_tPsi hact hdact hl hKO hb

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
  have h := netsorPW_master_frozen (tPhiE_wf hl) (tPsiE_wf hl) hKO (stabAlong_tPhi' hact hdact hl hKO)
    (avgStabAlong_tPsi' hact hdact hl hKO)
  rw [pwFun_tPhiE hact hdact, pwFun_tPsiE hact hdact] at h
  refine ⟨h.1, fun b hb ε hε => h.2 b hb ε hε, fun t ht b hb ε hε => ?_⟩
  have hk : c.outIdx (t * c.P + b) < c.K := c.outIdx_lt_K (c.sub_lt_nb ht hb)
  refine (h.2 (c.outIdx (t * c.P + b)) hk.le ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  rw [(c.tState_out Ws ht hb).1]
  rfl

/-- Averages of φ(Q(row, moments)) over the executed rows, for a quantity Q evaluated by the expression e at the
    horizon and stable along the frozen arrays: the generic step of `relu_trained_avg`. -/
lemma relu_avg_of (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    (hKO : KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K) {φ : ℝ → ℝ} (hφ : Lip φ)
    (Q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (e : GenX.NonSmooth.PExpr (c.K + c.K)) (he : e.WF)
    (hek : e.NoKinkAtom (stdPi c.K) (c.lpt c.K)) (hQe : ∀ m u : Fin c.K → ℝ, Q (eg u) (eg m) = e.eval (Fin.append m u))
    (hQ : StabAlong (c.frz c.K) (fun (m u : Fin c.K → ℝ) => Q (eg u) (eg m)) (c.mst c.K)) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ (Q (c.tRw Ws i)
        (eg fun b : Fin c.K => momF c.tPsi (c.tG Ws) b))) / n
      - ∫ ξ, φ (Q (eg (c.zRow ξ)) c.mStar) ∂(stdPi c.K)|}) atTop (𝓝 0) := by
  have hr1 := reg_of hl hKO le_rfl (fnE φ e) (wf_fnE hφ he) (nk_fnE φ hek)
    (q := fun u => φ (Q (eg u) (eg (c.mst c.K)))) fun u => by rw [eval_fnE, hQe]
  have hr2 := reg_of hl hKO le_rfl (cstE 1) (wf_cstE 1) (noKink_cstE _ _ 1) (q := fun _ => (1 : ℝ)) fun _ => rfl
  have hF := avgStabAlong_congr (avgStabAlong_mul (stabAlong_comp hφ hQ)
    (stabAlong_lip (r := fun _ => (1 : ℝ)) (L := 0) fun u v => by simp) hr1 hr2) fun m u => mul_one _
  have h := netsorPW_avg_frozen (tPhiE_wf hl) (tPsiE_wf hl) hKO (stabAlong_tPhi' hact hdact hl hKO)
    (avgStabAlong_tPsi' hact hdact hl hKO) hF (fnE φ e) (wf_fnE hφ he) (nk_fnE φ hek)
    fun m u => by rw [eval_fnE, hQe]
  rw [pwFun_tPhiE hact hdact, pwFun_tPsiE hact hdact] at h
  refine CvP.congr_lim ?_ h
  congr 1
  funext ξ
  rw [limPt_eq, eval_fnE, ← hQe, pwFun_tPhiE hact hdact, pwFun_tPsiE hact hdact]
  rfl

/-- **The empirical distribution of the trained first layer, second layer and readout weights of the executed relu
    network on a fixed input after t ≤ T batch SGD steps converges** (no pivot hypothesis, no atom at the kinks): for
    every Lipschitz φ, the average over the n coordinates of φ(h1), φ(h2), φ(v) converges in probability to the
    Gaussian expectation of φ of the limit expression. -/
theorem relu_trained_avg (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    (hKO : KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K) {t : ℕ} (ht : t ≤ c.T) {b : ℕ} (hb : b < c.P)
    {φ : ℝ → ℝ} (hφ : Lip φ) :
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ (netH1 (c.tState Ws t).1 (c.inp b) i)) / n
      - ∫ ξ, φ (c.h1F (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) ∧
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ (netH2 c.act (c.tState Ws t).2.1
        (c.tState Ws t).1 (c.inp b) i)) / n
      - ∫ ξ, φ (c.h2F (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) ∧
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ ((c.tState Ws t).2.2 i)) / n
      - ∫ ξ, φ (c.vF (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) := by
  have hs : t * c.P + b < c.nb := c.sub_lt_nb ht hb
  have nk1 := nk_h1E_top hact hdact hl hKO hs
  have ha2 := atoms_h2E_top hact hdact hl hKO hs
  refine ⟨fun ε hε => ?_, fun ε hε => ?_, fun ε hε => ?_⟩
  · have h := relu_avg_of hact hdact hl hKO hφ (fun u m => c.h1F u m (t * c.P + b)) _ (wf_h1E c.K _) nk1
      (fun m u => (eval_h1E hact hdact c.K m u _).symm) (stabAlong_h1F hact hdact hl hKO le_rfl _ nk1) ε hε
    refine h.congr' (Eventually.of_forall fun n => ?_)
    congr 1
    ext Ws
    simp only [Set.mem_setOf_eq]
    simp only [h1F_tMo_eq Ws hs, (c.tState_out Ws ht hb).2.1]
  · have nk2 := nk_h2E_of (t * c.P + b) ha2
    have h := relu_avg_of hact hdact hl hKO hφ (fun u m => c.h2F u m (t * c.P + b)) _ (wf_h2E c.K hl _) nk2
      (fun m u => (eval_h2E hact hdact c.K m u _).symm) (stabAlong_h2F hact hdact hl hKO le_rfl _ nk2) ε hε
    refine h.congr' (Eventually.of_forall fun n => ?_)
    congr 1
    ext Ws
    simp only [Set.mem_setOf_eq]
    simp only [h2F_tMo_eq Ws hs, (c.tState_out Ws ht hb).2.2.1]
  · have nkv := nk_vE_of (t * c.P + b) ha2
    have h := relu_avg_of hact hdact hl hKO hφ (fun u m => c.vF u m (t * c.P + b)) _ (wf_vE c.K hl _) nkv
      (fun m u => (eval_vE hact hdact c.K m u _).symm) (stabAlong_vF hact hdact hl hKO le_rfl _ nkv) ε hε
    refine h.congr' (Eventually.of_forall fun n => ?_)
    congr 1
    ext Ws
    simp only [Set.mem_setOf_eq]
    simp only [vF_tMo_eq Ws hs, (c.tState_out Ws ht hb).2.2.2]

end Cfg

end TensorEngine.BatchLimit
