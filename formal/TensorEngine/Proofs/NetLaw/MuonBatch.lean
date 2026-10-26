/- The iid network law for T executed steps of batch Muon (`MuonBatch`): the output limit of `muon_batch_limit` holds
   when U (n × d), W (n × n), v (n) have iid N(0, 1) entries and the Muon buffer starts at 0 (`netLawD`): the
   program's state `muState` is the run from any weights (`muRunD`) started at the network read from distinct blocks
   (`muState_eq`), the run is measurable (`measurable_muRunD`), and `netLawD_tendsto_std` transports. -/
import TensorEngine.Proofs.MuonBatch.Dedup
import TensorEngine.Proofs.MuonBatch.FinalLimit
import TensorEngine.Proofs.MuonBatch.Trained
import TensorEngine.Proofs.NetLaw.Batch
import TensorEngine.Proofs.NetLaw.Muon

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open TensorEngine.Programs.GenX.Muon (muonStep nzExec measurable_orthogonalise)

variable (C : Cfg) (μ : ℝ) (ks : ℕ) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam ε0 : ℝ) {n : ℕ}

/-- T batch Muon steps (μP SGD on U and v, Muon on W) from any weights, buffer 0. -/
def muRunD (θ : (Fin n → Fin C.d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) :
    ℕ → (Fin n → Fin C.d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) × (Fin n → Fin n → ℝ)
  | 0 => (θ.1, θ.2.1, θ.2.2, fun _ _ => 0)
  | t + 1 =>
      let S := muRunD θ t
      let G := bGradW C act dact dl S.2.1 S.1 S.2.2.1
      (bStepU C act dact dl η S.2.1 S.1 S.2.2.1, (muonStep μ ks lam ε0 S.2.1 G S.2.2.2).1,
       bStepV C act dl η S.2.1 S.1 S.2.2.1, (muonStep μ ks lam ε0 S.2.1 G S.2.2.2).2)

lemma d_lt_tK : C.d + 1 < C.lay.tK + 1 := by have := e_le_tK' C; have he : C.lay.e = C.d + 1 := rfl; omega

/-- The program's state is the run from the network read from blocks 0 (W), 1, ..., d (U's columns), d + 1 (v). -/
lemma muState_eq (Ws : Idx (C.lay.tK + 1) n → ℝ) (t : ℕ) :
    muState C μ ks act dact dl η lam Ws ε0 t = muRunD C μ ks act dact dl η lam ε0 (stdNetworkD (d_lt_tK C) Ws) t := by
  induction t with
  | zero =>
    simp only [muState, muRunD, stdNetworkD, blockNetworkD]
    refine Prod.ext (funext fun i => funext fun j => ?_) (Prod.ext rfl (Prod.ext (funext fun i => ?_) rfl))
    · simp [muRw_init C act dact dl μ ks _ η lam Ws j.isLt.le i, gaussianColumn, blk]
    · simp [muRw_init C act dact dl μ ks _ η lam Ws le_rfl i, gaussianColumn, blk]
  | succ t ih => simp only [muState, muRunD, ih]

lemma measurable_muRunD (ha : Continuous act) (hd : Continuous dact) (hl : ∀ b, Continuous (dl b)) (t : ℕ) :
    Measurable fun θ : (Fin n → Fin C.d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) =>
      muRunD C μ ks act dact dl η lam ε0 θ t := by
  have ho := measurable_orthogonalise (n := n) ks (ε0 / Real.sqrt n)
  have ha' := ha.measurable
  have hd' := hd.measurable
  have hl' := fun b => (hl b).measurable
  induction t with
  | zero => simp only [muRunD]; fun_prop
  | succ t ih =>
    have hU := ih.fst
    have hW := ih.snd.fst
    have hv := ih.snd.snd.fst
    have hM := ih.snd.snd.snd
    have hG : Measurable fun θ : (Fin n → Fin C.d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) =>
        bGradW C act dact dl (muRunD C μ ks act dact dl η lam ε0 θ t).2.1 (muRunD C μ ks act dact dl η lam ε0 θ t).1
          (muRunD C μ ks act dact dl η lam ε0 θ t).2.2.1 := by
      unfold bGradW
      simp only [BatchLimit.netGradW, BatchLimit.netDelta2, BatchLimit.netOut, BatchLimit.netH2, BatchLimit.netH1,
        Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
      fun_prop
    have hO := ho.comp (show Measurable fun θ : (Fin n → Fin C.d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) =>
        fun i' j' => bGradW C act dact dl (muRunD C μ ks act dact dl η lam ε0 θ t).2.1
          (muRunD C μ ks act dact dl η lam ε0 θ t).1 (muRunD C μ ks act dact dl η lam ε0 θ t).2.2.1 i' j' +
          μ * (μ * (muRunD C μ ks act dact dl η lam ε0 θ t).2.2.2 i' j' + bGradW C act dact dl
            (muRunD C μ ks act dact dl η lam ε0 θ t).2.1 (muRunD C μ ks act dact dl η lam ε0 θ t).1
            (muRunD C μ ks act dact dl η lam ε0 θ t).2.2.1 i' j') by fun_prop)
    simp only [muRunD, muonStep]
    unfold bStepU bStepV bGradU bGradV
    simp only [BatchLimit.netGradU, BatchLimit.netGradV, BatchLimit.netDx1, BatchLimit.netDelta2, BatchLimit.netOut,
      BatchLimit.netH2, BatchLimit.netH1, Ops.linear, Ops.linearT, Ops.dot, Ops.sumFin_eq_sum]
    fun_prop

/-- The trained quantities of the run from any weights (those of `trainQ`). -/
def trainQD (θ : (Fin n → Fin C.d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (k : Fin 3) (t b : ℕ) (i : Fin n) : ℝ :=
  ![BatchLimit.netH1 (muRunD C μ ks act dact dl η lam ε0 θ t).1 (C.x b) i,
    BatchLimit.netH2 act (muRunD C μ ks act dact dl η lam ε0 θ t).2.1 (muRunD C μ ks act dact dl η lam ε0 θ t).1
      (C.x b) i, (muRunD C μ ks act dact dl η lam ε0 θ t).2.2.1 i] k

variable {C μ ks act dact dl η lam ε0}

/-- **iid network law: the executed outputs of T batch Muon steps converge in probability** to the limit moments, on
    every training input, from iid N(0, 1) weights (`netLawD`) and buffer 0, under the hypotheses of
    `muon_exec_limit_full`. -/
theorem muon_batch_out_netLaw (ha : Lip act) (hd : Lip dact) (hl : ∀ b, Lip (dl b)) (hε : 0 ≤ ε0) (hB : 0 < C.B)
    (hin : FwdCond C act dact) (hη : η ≠ 0) (hdact : ∀ x, dact x ≠ 0) (hdact2 : ∃ y1 y2, dact y1 ≠ dact y2) (hdl : ∀ b < C.B, ∀ f, dl b f ≠ 0)
    (hbd : ∃ B, ∀ x, |act x| ≤ B) (hμ : μ ≠ -1) {t : ℕ} (ht : t ≤ C.T) {b : ℕ} (hb : b < C.B) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD C.d n {θ | ε ≤
      |BatchLimit.netOut act (muRunD C μ ks act dact dl η lam ε0 θ t).2.1 (muRunD C μ ks act dact dl η lam ε0 θ t).1
          (muRunD C μ ks act dact dl η lam ε0 θ t).2.2.1 (C.x b)
        - muMomStar C μ ks (nzExec ε0) act dact dl η lam (C.lay.outIdx (t * C.B + b))|}) atTop (𝓝 0) := by
  have hK' := d_lt_tK C
  have h := (muon_exec_limit_full (ks := ks) (lam := lam) ha hd hl hε hB hin hη hdact hdact2 hdl hbd hμ).2.2.2
    t ht b hb
  refine netLawD_tendsto_std hK'
    (fun n θ => BatchLimit.netOut act (muRunD C μ ks act dact dl η lam ε0 θ t).2.1
      (muRunD C μ ks act dact dl η lam ε0 θ t).1 (muRunD C μ ks act dact dl η lam ε0 θ t).2.2.1 (C.x b))
    (fun n => ?_) (by simpa only [muState_eq] using h)
  have hr := measurable_muRunD C μ ks act dact dl η lam ε0 (n := n) ha.continuous hd.continuous
    (fun b => (hl b).continuous) t
  have hact := ha.continuous.measurable
  simp only [BatchLimit.netOut, BatchLimit.netH2, BatchLimit.netH1, Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
  fun_prop

/-- **iid network law: the trained-quantity averages of T batch Muon steps converge in probability**
    (`trained_avg_limit` from iid N(0, 1) weights and buffer 0). -/
theorem muon_batch_avg_netLaw (ha : Lip act) (hd : Lip dact) (hl : ∀ b, Lip (dl b)) (hε : 0 ≤ ε0) (hB : 0 < C.B)
    (hin : FwdCond C act dact) (hη : η ≠ 0) (hdact : ∀ x, dact x ≠ 0) (hdact2 : ∃ y1 y2, dact y1 ≠ dact y2)
    (hdl : ∀ b < C.B, ∀ f, dl b f ≠ 0) (hbd : ∃ B, ∀ x, |act x| ≤ B) (hμ : μ ≠ -1) {t : ℕ} (ht : t ≤ C.T) {b : ℕ}
    (hb : b < C.B) (k : Fin 3) {φ : ℝ → ℝ} (hφ : Lip φ) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD C.d n {θ | ε ≤
      |(∑ i, φ (trainQD C μ ks act dact dl η lam ε0 θ k t b i)) / n
        - ∫ ξ, φ (trainB C μ ks act dact dl η lam (nzExec ε0) k t b (eg (zG C.lay.tMat C.lay.tTr (fun _ => 1)
            (muPhi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK
            (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzExec ε0) act dact dl η lam)
              (muPsi C μ ks (nzExec ε0) act dact dl η lam) C.lay.tK C.lay.tK) ξ))
            (muMomStar C μ ks (nzExec ε0) act dact dl η lam)) ∂(stdPi C.lay.tK)|}) atTop (𝓝 0) := by
  refine netLawD_tendsto_std (d_lt_tK C) (fun n θ => (∑ i, φ (trainQD C μ ks act dact dl η lam ε0 θ k t b i)) / n)
    (fun n => ?_) ?_
  · have hr := measurable_muRunD C μ ks act dact dl η lam ε0 (n := n) ha.continuous hd.continuous
      (fun b => (hl b).continuous) t
    have hact := ha.continuous.measurable
    have hp := hφ.continuous.measurable
    refine (Finset.measurable_sum _ fun i _ => hp.comp ?_).div_const _
    fin_cases k <;> simp only [trainQD, BatchLimit.netH2, BatchLimit.netH1, Ops.linear, Ops.dot, Ops.sumFin_eq_sum] <;>
      fun_prop
  · simpa only [trainQ, trainQD, muState_eq] using
      trained_avg_limit ha hd hl hε hB hin hη hdact hdact2 hdl hbd hμ ht hb k hφ

end TensorEngine.Programs.GenX.MuonBatch
