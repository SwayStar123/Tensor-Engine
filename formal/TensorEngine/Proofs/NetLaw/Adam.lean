/- The iid network law for T executed μP Adam steps (`AdamMlp`): the limit theorems of `adam_mlp_t_steps_limit` hold
   when the network's initial weights U (n × 2), W (n × n), v (n) have iid N(0, 1) entries and zero Adam moments
   (`netLaw`, `networkState`), not only when they are read from the program's arrays (`AdamMlp.init`).

   * the program's first two G-vars are the Gaussian columns of its blocks 1 and 2 (`aA_zero_eq_gaussianColumn`,
     `aA_one_eq_gaussianColumn`), so `init` is the network read from blocks 0, 1, 2 with U's second column 0;
   * U's second column is unused (x0 = (1, 0)): filling it from the unused block 3 changes no trained quantity
     (`run_replace_second`), so the observables of `init` are those of `blockNetwork`;
   * the run is a measurable function of the weights (`measurable_run`), and the read-off map pushes the array law
     forward to `netLaw` (`netLaw_tendsto_blk`). -/
import TensorEngine.Proofs.NetLaw.Transport
import TensorEngine.Proofs.Programs.Adam.Limit
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlpLimit

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX Limits InProb

variable (c : Cfg) {n : ℕ}

/-- The fields of the run are measurable functions of the initial weights (Adam's division and square root are
    measurable everywhere, so no positivity of the denominators is needed). -/
lemma measurable_run (ha : Measurable c.act) (hd : Measurable c.dact) (hl : Measurable c.dl) (t : ℕ) :
    Measurable (fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (networkState θ) t).U) ∧
    Measurable (fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (networkState θ) t).W) ∧
    Measurable (fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (networkState θ) t).v) ∧
    Measurable (fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (networkState θ) t).mU) ∧
    Measurable (fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (networkState θ) t).wU) ∧
    Measurable (fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (networkState θ) t).mW) ∧
    Measurable (fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (networkState θ) t).wW) ∧
    Measurable (fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (networkState θ) t).mv) ∧
    Measurable (fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (networkState θ) t).wv) := by
  induction t with
  | zero => simp only [run, networkState]; refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> fun_prop
  | succ t ih =>
    obtain ⟨hU, hW, hv, hmU, hwU, hmW, hwW, hmv, hwv⟩ := ih
    simp only [run, step, netGradU, netGradW, netGradV, netDx1, netDelta2, netOut, netH2, netH1, Training.adamUpd,
      Ops.linear, Ops.linearT, Ops.dot, Ops.sumFin_eq_sum]
    have hs : Measurable Real.sqrt := Real.continuous_sqrt.measurable
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> fun_prop

/-- The selectable trained quantities of a network state (those of `netQ`). -/
def stateQ (S : Net n) (k : Fin 5) (i : Fin n) : ℝ :=
  ![netH1 S.U x0 i, c.act (netH1 S.U x0 i), netH2 c.act S.W S.U x0 i, S.v i,
    netDelta2 c.act c.dact c.dl S.W S.U S.v x0 i] k

lemma measurable_stateQ (ha : Measurable c.act) (hd : Measurable c.dact) (hl : Measurable c.dl) (t : ℕ)
    (k : Fin 5) (i : Fin n) :
    Measurable fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) =>
      stateQ c (run c (networkState θ) t) k i := by
  obtain ⟨hU, hW, hv, -⟩ := measurable_run c ha hd hl (n := n) t
  fin_cases k <;>
    simp only [stateQ, netDelta2, netOut, netH2, netH1, Ops.linear, Ops.dot, Ops.sumFin_eq_sum] <;> fun_prop

/-- Filling U's unused second column changes no selectable quantity. -/
lemma stateQ_replace_second (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (z : Fin n → ℝ)
    (t : ℕ) (k : Fin 5) (i : Fin n) :
    stateQ c (run c (networkState (replaceSecond θ.1 z, θ.2)) t) k i = stateQ c (run c (networkState θ) t) k i := by
  obtain ⟨hU, hW, hv, -⟩ := run_replace_second c θ z t
  fin_cases k <;> simp [stateQ, hU, hW, hv, netOut_replace_second, netH1_replace_second, netDelta2, netH2]

variable (T : ℕ)

lemma three_lt : 3 < K T + 1 := by unfold K; omega

lemma aA_eq_gaussianColumn (Ws : Idx (K T + 1) n → ℝ) {k : ℕ} (hk : k < 2) :
    (fun i => aA c T Ws i k) = gaussianColumn Ws ⟨k + 1, by unfold K; omega⟩ := by
  funext i
  have hW : ¬ IsW k := by unfold IsW; omega
  have hmat : aMat T k = ⟨k + 1, by unfold K; omega⟩ := by
    unfold aMat; rw [if_neg hW]; exact Fin.ext (by simp; unfold K; omega)
  have htr : aTr k = false := by unfold aTr; simp; omega
  have hphi : ∀ u z : ℕ → ℝ, phiRow c k u z = 1 := fun u z => by
    unfold phiRow; rw [if_neg (by omega), if_neg (by omega)]
  rw [aA_col c T Ws (by unfold K; omega) i]
  simp only [htr, Bool.false_eq_true, if_false, hmat, hphi, gaussianColumn]

/-- The network read from blocks 0, 1, 2, 3 is `init` with U's unused second column filled from block 3. -/
lemma blockNetwork_eq (Ws : Idx (K T + 1) n → ℝ) :
    blockNetwork (three_lt T) Ws =
      (replaceSecond (fun i => ![aA c T Ws i 0, 0]) (gaussianColumn Ws (blkI (three_lt T) 3)), blk Ws 0,
        fun i => aA c T Ws i 1) := by
  have h0 := aA_eq_gaussianColumn c T Ws (k := 0) (by omega)
  have h1 := aA_eq_gaussianColumn c T Ws (k := 1) (by omega)
  simp only [blockNetwork, programNetworkWeights, networkWeights]
  refine Prod.ext ?_ (Prod.ext rfl ?_)
  · funext i j
    fin_cases j <;> simp [replaceSecond, ← h0, blkI]
  · exact (congrArg (fun f => f) h1).symm.trans (by rfl)

lemma init_eq_networkState (Ws : Idx (K T + 1) n → ℝ) :
    init c T Ws = networkState ((fun i => ![aA c T Ws i 0, 0]), blk Ws 0, fun i => aA c T Ws i 1) := rfl

/-- An observable of `init` is the same observable of the network read from blocks 0, 1, 2, 3. -/
lemma init_observable (Ws : Idx (K T + 1) n → ℝ) (t : ℕ) (F : Net n → ℝ)
    (hF : ∀ (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (z : Fin n → ℝ),
      F (run c (networkState (replaceSecond θ.1 z, θ.2)) t) = F (run c (networkState θ) t)) :
    F (run c (networkState (blockNetwork (three_lt T) Ws)) t) =
      F (run c (init c T Ws) t) := by
  rw [blockNetwork_eq, init_eq_networkState]
  exact hF ((fun i => ![aA c T Ws i 0, 0]), blk Ws 0, fun i => aA c T Ws i 1) _

/-! ### Transfer to the iid network law (any measurable configuration, any program-array limit) -/

section Transfer

variable {c T} (ha : Measurable c.act) (hd : Measurable c.dact) (hl : Measurable c.dl)
include ha hd hl

/-- An output limit of the run from `init` holds for the run from iid N(0, 1) weights and zero moments. -/
theorem out_netLaw {t : ℕ} {L : ℝ} (h : ToConst (M := K T + 1) (fun _ Ws => netOut c.act (run c (init c T Ws) t).W
      (run c (init c T Ws) t).U (run c (init c T Ws) t).v x0) L) : ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => netLaw n {θ | ε ≤ |netOut c.act (run c (networkState θ) t).W (run c (networkState θ) t).U
        (run c (networkState θ) t).v x0 - L|}) atTop (𝓝 0) := by
  refine netLaw_tendsto_blk (three_lt T)
    (fun n θ => netOut c.act (run c (networkState θ) t).W (run c (networkState θ) t).U (run c (networkState θ) t).v x0)
    (fun n => ?_) ?_
  · obtain ⟨hU, hW, hv, -⟩ := measurable_run c (n := n) ha hd hl t
    simp only [netOut, netH2, netH1, Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
    fun_prop
  · convert h using 3 with n Ws
    exact init_observable c T Ws t (fun S => netOut c.act S.W S.U S.v x0) (fun θ z => run_out_replace_second c θ z t)

/-- An average limit of the trained quantities of the run from `init` holds for the run from iid N(0, 1) weights. -/
theorem avg_netLaw {D : ℕ} (sel : Fin D → Fin 5 × ℕ) {f : (Fin D → ℝ) → ℝ} (hf : Continuous f) {L : ℝ}
    (h : ToConst (M := K T + 1) (fun n Ws => (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n) L) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLaw n
      {θ | ε ≤ |(∑ i, f fun d => stateQ c (run c (networkState θ) (sel d).2) (sel d).1 i) / n - L|}) atTop (𝓝 0) := by
  refine netLaw_tendsto_blk (three_lt T)
    (fun n θ => (∑ i, f fun d => stateQ c (run c (networkState θ) (sel d).2) (sel d).1 i) / n) (fun n => ?_) ?_
  · refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
    exact hf.measurable.comp (measurable_pi_iff.2 fun d => measurable_stateQ c ha hd hl (sel d).2 (sel d).1 i)
  · convert h using 3 with n Ws
    refine congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun i _ => congrArg f (funext fun d => ?_))
    exact init_observable c T Ws (sel d).2 (fun S => stateQ c S (sel d).1 i)
      (fun θ z => stateQ_replace_second c θ z (sel d).2 (sel d).1 i)

end Transfer

section Limit

variable {c T} (hc : Reg c)
  (hRS : RankStableG (aMat T) aTr (fun _ => 1) (idealPhi c (Fstar c T) (Gstar c T))
    (idealPsi c (Fstar c T) (Gstar c T)) (K T))
include hc hRS

/-- **iid network law: the executed output after t ≤ T μP Adam steps converges in probability** to
    E[v*_t act(h2*_t)] when U, W, v have iid N(0, 1) entries (`netLaw`) and the Adam moments start at 0. -/
theorem adam_out_limit_netLaw {t : ℕ} (ht : t ≤ T) : ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => netLaw n {θ | ε ≤ |netOut c.act (run c (networkState θ) t).W (run c (networkState θ) t).U
        (run c (networkState θ) t).v x0
      - ∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
          ∂(stdPi (K T))|}) atTop (𝓝 0) :=
  out_netLaw (Lip.continuous hc.act).measurable (Lip.continuous hc.dact).measurable
    (Lip.continuous hc.dl).measurable (adam_out_limit hc hRS ht)

/-- **iid network law: every degree-1 pseudo-Lipschitz average of the trained quantities converges in probability**
    (h1_t, act(h1_t), h2_t, v_t, δh2_t after t ≤ T executed μP Adam steps from iid N(0, 1) weights). -/
theorem adam_avg_limit_netLaw {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) : ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => netLaw n {θ | ε ≤ |(∑ i, f fun d => stateQ c (run c (networkState θ) (sel d).2) (sel d).1 i) / n
      - ∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
          (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))|}) atTop (𝓝 0) :=
  avg_netLaw (Lip.continuous hc.act).measurable (Lip.continuous hc.dact).measurable
    (Lip.continuous hc.dl).measurable sel hf.continuous (adam_net_avg_limit hc hRS sel hsel hf)

end Limit

end TensorEngine.Programs.AdamMlp
