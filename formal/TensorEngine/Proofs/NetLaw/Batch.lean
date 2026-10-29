/- The iid network law for the batch SGD program (`BatchLimit`, inputs in ℝ^d, B > 1 allowed): the output and
   trained-average limits of `batch_mlp_t_steps_executed_free` and `batch_mlp_trained_averages` (and their relu
   versions) hold when U (n × d), W (n × n), v (n) have iid N(0, 1) entries (`netLawD`), not only when they are read
   from the program's arrays. The transfer (`out_netLawD`, `avg_netLawD`) needs only measurable act, act', ℓ'_b.

   * transport by `netLawD_tendsto_std` (`NetLaw.Transport`);
   * the program's initial G-vars are those columns (`Cfg.tRw_init`), so its initial state is `blockNetworkD`;
   * the executed run from any weights (`Cfg.netRun`) is measurable and is the program's `tState` from its arrays. -/
import TensorEngine.OpsReal.Elementwise
import TensorEngine.Proofs.BatchLimit.Dedup
import TensorEngine.Proofs.NetLaw.Transport
import TensorEngine.Proofs.Programs.NonSmooth.Reg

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

variable {c} (ha : Measurable c.act) (hd : Measurable c.dact) (hl : ∀ b, Measurable (c.dl b)) {t b : ℕ}
include ha hd hl

/-- **iid network law for the executed output**: its convergence in probability from the program's arrays holds from
    iid N(0, 1) weights (`netLawD`). -/
theorem out_netLawD {L : ℝ}
    (h : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |netOut c.act (c.tState Ws t).2.1
      (c.tState Ws t).1 (c.tState Ws t).2.2 (c.inp b) - L|}) atTop (𝓝 0)) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |netOut c.act (c.netRun θ t).2.1 (c.netRun θ t).1
      (c.netRun θ t).2.2 (c.inp b) - L|}) atTop (𝓝 0) := by
  refine c.netRun_netLawD (fun n θ => netOut c.act θ.2.1 θ.1 θ.2.2 (c.inp b)) (fun n => ?_) h
  have hr := c.measurable_netRun ha hd hl (n := n) t
  simp only [netOut, netH2, netH1, Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
  fun_prop

/-- **iid network law for the trained averages**: convergence in probability of the averages of a measurable φ of the
    first layer, second layer and readout weights from the program's arrays holds from iid N(0, 1) weights. -/
theorem avg_netLawD {φ : ℝ → ℝ} (hφ : Measurable φ) {L₁ L₂ L₃ : ℝ}
    (h : (∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ (netH1 (c.tState Ws t).1
        (c.inp b) i)) / n - L₁|}) atTop (𝓝 0)) ∧
      (∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ (netH2 c.act (c.tState Ws t).2.1
        (c.tState Ws t).1 (c.inp b) i)) / n - L₂|}) atTop (𝓝 0)) ∧
      (∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ ((c.tState Ws t).2.2 i)) / n
        - L₃|}) atTop (𝓝 0))) :
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |(∑ i, φ (netH1 (c.netRun θ t).1 (c.inp b) i)) / n
      - L₁|}) atTop (𝓝 0)) ∧
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |(∑ i, φ (netH2 c.act (c.netRun θ t).2.1
        (c.netRun θ t).1 (c.inp b) i)) / n - L₂|}) atTop (𝓝 0)) ∧
    (∀ ε : ℝ, 0 < ε → Tendsto (fun n => GenX.netLawD c.d n {θ | ε ≤ |(∑ i, φ ((c.netRun θ t).2.2 i)) / n
      - L₃|}) atTop (𝓝 0)) := by
  have hr := fun n => c.measurable_netRun ha hd hl (n := n) t
  refine ⟨c.netRun_netLawD (fun n θ => (∑ i, φ (netH1 θ.1 (c.inp b) i)) / n) (fun n => ?_) h.1,
    c.netRun_netLawD (fun n θ => (∑ i, φ (netH2 c.act θ.2.1 θ.1 (c.inp b) i)) / n) (fun n => ?_) h.2.1,
    c.netRun_netLawD (fun n θ => (∑ i, φ (θ.2.2 i)) / n) (fun n => ?_) h.2.2⟩ <;>
    have := hr n <;> (try simp only [netH2, netH1, Ops.linear, Ops.dot, Ops.sumFin_eq_sum]) <;> fun_prop

end Limits

open GenX.NonSmooth (heav measurable_heav) in
/-- relu and relu' = `heav` are measurable, so the relu network's limits transfer by `out_netLawD`, `avg_netLawD`. -/
lemma relu_measurable {c : Cfg} (hact : c.act = Ops.relu) (hdact : c.dact = heav) :
    Measurable c.act ∧ Measurable c.dact := by
  rw [hact, hdact]
  exact ⟨by unfold Ops.relu; fun_prop, measurable_heav⟩

end TensorEngine.BatchLimit.Cfg
