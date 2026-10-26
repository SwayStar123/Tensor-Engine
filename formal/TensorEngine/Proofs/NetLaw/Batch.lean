/- The iid network law for the batch SGD program (`BatchLimit`, inputs in ℝ^d, B > 1 allowed): the output and
   trained-average limits of `batch_mlp_t_steps_executed_free` and `batch_mlp_trained_averages` hold when U (n × d),
   W (n × n), v (n) have iid N(0, 1) entries (`netLawD`), not only when they are read from the program's arrays.

   * transport by `netLawD_tendsto_std` (`NetLaw.Transport`);
   * the program's initial G-vars are those columns (`Cfg.tRw_init`), so its initial state is `blockNetworkD`;
   * the executed run from any weights (`Cfg.netRun`) is measurable and is the program's `tState` from its arrays. -/
import TensorEngine.Proofs.BatchLimit.Dedup
import TensorEngine.Proofs.BatchLimit.Relu
import TensorEngine.Proofs.BatchLimit.Trained
import TensorEngine.Proofs.NetLaw.Transport

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.BatchLimit.Cfg

open TensorEngine.Programs

variable (c : Cfg)

/-- T batch SGD steps from any weights (`stepU/W/V`). -/
def netRun {n : ℕ} :
    ((Fin n → Fin c.d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) → ℕ →
      (Fin n → Fin c.d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)
  | θ, 0 => θ
  | θ, t + 1 => (c.stepU (netRun θ t).2.1 (netRun θ t).1 (netRun θ t).2.2,
      c.stepW (netRun θ t).2.1 (netRun θ t).1 (netRun θ t).2.2,
      c.stepV (netRun θ t).2.1 (netRun θ t).1 (netRun θ t).2.2)

lemma tState_eq_netRun {n : ℕ} (Ws : Idx (c.K + 1) n → ℝ) (t : ℕ) :
    c.tState Ws t = c.netRun (c.tState Ws 0) t := by
  induction t with
  | zero => rfl
  | succ t ih => simp only [tState, netRun, ih]

lemma measurable_netRun (ha : Measurable c.act) (hd : Measurable c.dact) (hl : ∀ b, Measurable (c.dl b)) {n : ℕ}
    (t : ℕ) : Measurable fun θ : (Fin n → Fin c.d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => c.netRun θ t := by
  induction t with
  | zero => exact measurable_id
  | succ t ih =>
    simp only [netRun]
    unfold stepU stepW stepV
    simp only [netGradU, netGradW, netGradV, netDx1, netDelta2, netOut, netH2, netH1,
      Ops.linear, Ops.linearT, Ops.dot, Ops.sumFin_eq_sum]
    fun_prop

lemma o_lt_K : c.d + 1 < c.K + 1 := by unfold K o; omega

/-- The program's initial state is the network read from blocks 0 (W), 1, ..., d (U's columns), d + 1 (v). -/
lemma tState_zero {n : ℕ} (Ws : Idx (c.K + 1) n → ℝ) :
    c.tState Ws 0 = GenX.stdNetworkD c.o_lt_K Ws := by
  simp only [tState, GenX.stdNetworkD, GenX.blockNetworkD]
  refine Prod.ext (funext fun i => funext fun j => ?_) (Prod.ext rfl (funext fun i => ?_))
  · simp [c.tRw_init Ws j.isLt.le, GenX.gaussianColumn, blk]
  · simp [c.tRw_init Ws le_rfl, GenX.gaussianColumn, blk]

/-- A convergence in probability of an observable of the run from the program's arrays holds for the run from iid
    N(0, 1) weights. -/
theorem netRun_netLawD {t : ℕ}
    (F : ∀ n, (Fin n → Fin c.d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) → ℝ)
    (hF : ∀ n, Measurable fun θ => F n (c.netRun θ t)) {L : ℝ}
    (h : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |F n (c.tState Ws t) - L|}) atTop (𝓝 0)) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |F n (c.netRun θ t) - L|}) atTop (𝓝 0) :=
  GenX.netLawD_tendsto_std c.o_lt_K (fun n θ => F n (c.netRun θ t)) hF
    (by simpa only [← c.tState_zero, ← c.tState_eq_netRun] using h)

section Limits

variable {c} (ha : GenX.Lip c.act) (hd : GenX.Lip c.dact) {B : ℝ} (hB : ∀ x, |c.dact x| ≤ B)
  (hl : ∀ b, GenX.Lip (c.dl b)) {t : ℕ} (ht : t ≤ c.T) {b : ℕ} (hb : b < c.P)
include ha hd hB hl ht hb

/-- **iid network law: the executed outputs of T batch SGD steps converge in probability** to the limit moments, on
    every batch and evaluation input, from iid N(0, 1) weights (`netLawD`). -/
theorem out_limit_netLawD : ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |netOut c.act (c.netRun θ t).2.1 (c.netRun θ t).1 (c.netRun θ t).2.2
      (c.inp b) - c.momLim (c.outIdx (t * c.P + b))|}) atTop (𝓝 0) := by
  refine c.netRun_netLawD (fun n θ => netOut c.act θ.2.1 θ.1 θ.2.2 (c.inp b)) (fun n => ?_)
    (c.exec_out_limit_free ha hd hB hl ht hb)
  have hr := c.measurable_netRun ha.continuous.measurable hd.continuous.measurable
    (fun b => (hl b).continuous.measurable) (n := n) t
  have hact := ha.continuous.measurable
  simp only [netOut, netH2, netH1, Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
  fun_prop

/-- **iid network law: Lipschitz averages of the trained first layer, second layer and readout weights converge in
    probability** (`trained_avg_limit_free` from iid N(0, 1) weights). -/
theorem avg_limit_netLawD {φ : ℝ → ℝ} (hφ : GenX.Lip φ) :
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |(∑ i, φ (netH1 (c.netRun θ t).1 (c.inp b) i)) / n
      - ∫ ξ, φ (c.h1F (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) ∧
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |(∑ i, φ (netH2 c.act (c.netRun θ t).2.1
        (c.netRun θ t).1 (c.inp b) i)) / n
      - ∫ ξ, φ (c.h2F (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) ∧
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |(∑ i, φ ((c.netRun θ t).2.2 i)) / n
      - ∫ ξ, φ (c.vF (eg (c.zRow ξ)) c.mStar (t * c.P + b)) ∂(stdPi c.K)|}) atTop (𝓝 0)) := by
  obtain ⟨h1, h2, h3⟩ := c.trained_avg_limit_free ha hd hB hl ht hb hφ
  have hr := fun n => c.measurable_netRun ha.continuous.measurable hd.continuous.measurable
    (fun b => (hl b).continuous.measurable) (n := n) t
  have hact := ha.continuous.measurable
  have hp := hφ.continuous.measurable
  refine ⟨c.netRun_netLawD (fun n θ => (∑ i, φ (netH1 θ.1 (c.inp b) i)) / n) (fun n => ?_) h1,
    c.netRun_netLawD (fun n θ => (∑ i, φ (netH2 c.act θ.2.1 θ.1 (c.inp b) i)) / n) (fun n => ?_) h2,
    c.netRun_netLawD (fun n θ => (∑ i, φ (θ.2.2 i)) / n) (fun n => ?_) h3⟩ <;>
    have := hr n <;> (try simp only [netH2, netH1, Ops.linear, Ops.dot, Ops.sumFin_eq_sum]) <;> fun_prop

end Limits

open GenX.NonSmooth (KinksOK heav measurable_heav) in
/-- **iid network law for relu batch SGD** (`batch_relu_mlp_t_steps`, under its nondegeneracy and no-atom
    hypotheses): the executed outputs on every batch and evaluation input converge from iid N(0, 1) weights. -/
theorem relu_out_limit_netLawD {c : Cfg} (hact : c.act = Ops.relu) (hdact : c.dact = heav)
    (hl : ∀ b, GenX.Lip (c.dl b))
    (hND : GenX.NonDegenerateG c.tMat c.tTr (fun _ => 1) c.tPhi c.tPsi c.K)
    (hKO : KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K) {t : ℕ} (ht : t ≤ c.T) {b : ℕ} (hb : b < c.P) :
    ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |netOut c.act (c.netRun θ t).2.1 (c.netRun θ t).1 (c.netRun θ t).2.2
      (c.inp b) - c.momLim (c.outIdx (t * c.P + b))|}) atTop (𝓝 0) := by
  have ha : Measurable c.act := by rw [hact]; unfold Ops.relu; fun_prop
  refine c.netRun_netLawD (fun n θ => netOut c.act θ.2.1 θ.1 θ.2.2 (c.inp b)) (fun n => ?_)
    ((c.relu_limit_of_pivots hact hdact hl hND hKO).2.2 t ht b hb)
  have hr := c.measurable_netRun ha (by rw [hdact]; exact measurable_heav) (fun b => (hl b).continuous.measurable)
    (n := n) t
  simp only [netOut, netH2, netH1, Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
  fun_prop

end TensorEngine.BatchLimit.Cfg
