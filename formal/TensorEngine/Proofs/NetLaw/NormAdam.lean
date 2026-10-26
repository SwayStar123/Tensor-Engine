/- The iid network law for T executed μP Adam steps of the RMS-normalised MLP (`NormAdam`), as `NetLaw/Adam.lean` for
   `AdamMlp`: the limits of `norm_mlp_adam_t_steps_limit` hold when U (n × 2), W (n × n), v (n) have iid N(0, 1) entries
   and zero Adam moments (`netLaw`, `AdamMlp.networkState`), not only when read from the program's arrays (`init`).

   * the program's first two G-vars are the Gaussian columns of blocks 1 and 2 (`aA_eq_gaussianColumn`), so `init` is
     the network read from blocks 0, 1, 2 with U's second column 0;
   * U's second column is unused (x0 = (1, 0)): every normalised-network quantity reads U only through `netH1 U x0`,
     so filling the column changes no trained quantity (`run_replace_second`);
   * the run is a measurable function of the weights (`measurable_run`), and `netLaw_tendsto_blk` transports. -/
import TensorEngine.Proofs.NetLaw.Transport
import TensorEngine.Proofs.NormAdam.Limit
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlpLimit

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX Limits InProb

variable (c : Cfg) {n : ℕ}

/-! ### U's second column is unused -/

section Replace

variable (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v z : Fin n → ℝ)

lemma netAN_replace_second : NormNet.netAN c.act (replaceSecond U z) x0 = NormNet.netAN c.act U x0 := by
  funext i
  simp only [NormNet.netAN, netH1_replace_second]

lemma netX1_replace_second :
    NormNet.netX1 c.act c.εNorm c.γ (replaceSecond U z) x0 = NormNet.netX1 c.act c.εNorm c.γ U x0 := by
  simp only [NormNet.netX1, netAN_replace_second]

lemma netH2N_replace_second :
    NormNet.netH2N c.act c.εNorm c.γ W (replaceSecond U z) x0 = NormNet.netH2N c.act c.εNorm c.γ W U x0 := by
  simp only [NormNet.netH2N, netX1_replace_second]

lemma netOutN_replace_second :
    NormNet.netOutN c.act c.εNorm c.γ W (replaceSecond U z) v x0 = NormNet.netOutN c.act c.εNorm c.γ W U v x0 := by
  simp only [NormNet.netOutN, netH2N_replace_second]

lemma netDelta2N_replace_second :
    NormNet.netDelta2N c.act c.dact c.dl c.εNorm c.γ W (replaceSecond U z) v x0 =
      NormNet.netDelta2N c.act c.dact c.dl c.εNorm c.γ W U v x0 := by
  unfold NormNet.netDelta2N
  rw [netOutN_replace_second, netH2N_replace_second]

lemma netDAN_replace_second :
    NormNet.netDAN c.act c.dact c.dl c.εNorm c.γ W (replaceSecond U z) v x0 =
      NormNet.netDAN c.act c.dact c.dl c.εNorm c.γ W U v x0 := by
  unfold NormNet.netDAN NormNet.netDx1N
  rw [netDelta2N_replace_second, netAN_replace_second]

end Replace

/-- One step from a state whose U-moments vanish in column 1 commutes with filling that column. -/
lemma step_replace_second (S : Net n) (z : Fin n → ℝ) (t : ℕ) (hm : ∀ i, S.mU i 1 = 0) (hw : ∀ i, S.wU i 1 = 0) :
    NormAdam.step c { S with U := replaceSecond S.U z } t =
      { NormAdam.step c S t with U := replaceSecond (NormAdam.step c S t).U z } := by
  have hgu : NormAdam.gradU c { S with U := replaceSecond S.U z } = NormAdam.gradU c S := by
    funext i j
    simp only [NormAdam.gradU, NormNet.netGradUN, netH1_replace_second, netDAN_replace_second]
  have hgw : NormAdam.gradW c { S with U := replaceSecond S.U z } = NormAdam.gradW c S := by
    funext i j
    simp only [NormAdam.gradW, NormNet.netGradWN, netDelta2N_replace_second, netX1_replace_second]
  have hgv : NormAdam.gradV c { S with U := replaceSecond S.U z } = NormAdam.gradV c S := by
    funext i
    simp only [NormAdam.gradV, NormNet.netGradVN, netOutN_replace_second, netH2N_replace_second]
  have hgu1 (i : Fin n) : NormAdam.gradU c S i 1 = 0 := by
    simp [NormAdam.gradU, NormNet.netGradUN]
  unfold NormAdam.step
  rw [hgu, hgw, hgv]
  dsimp only
  congr 1
  funext i j
  fin_cases j
  · simp [replaceSecond]
  · simp [replaceSecond, hgu1, hm, hw, Training.adamUpd]

/-- Filling U's unused second column changes only that column of the run (its U-moments stay 0 there). -/
lemma run_replace_second (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (z : Fin n → ℝ) (t : ℕ) :
    run c (AdamMlp.networkState (replaceSecond θ.1 z, θ.2)) t =
        { run c (AdamMlp.networkState θ) t with U := replaceSecond (run c (AdamMlp.networkState θ) t).U z } ∧
      (∀ i, (run c (AdamMlp.networkState θ) t).mU i 1 = 0) ∧ (∀ i, (run c (AdamMlp.networkState θ) t).wU i 1 = 0) := by
  induction t with
  | zero => exact ⟨rfl, fun i => rfl, fun i => rfl⟩
  | succ t ih =>
    obtain ⟨h, hm, hw⟩ := ih
    have hs := step_replace_second c (run c (AdamMlp.networkState θ) t) z t hm hw
    refine ⟨?_, fun i => ?_, fun i => ?_⟩
    · simp only [run, NormAdam.run] at h hs ⊢
      rw [h, hs]
    · simp [run, NormAdam.run, NormAdam.step, NormAdam.gradU, NormNet.netGradUN, hm i]
    · simp [run, NormAdam.run, NormAdam.step, NormAdam.gradU, NormNet.netGradUN, hw i]

/-- The fields of the run are measurable functions of the initial weights. -/
lemma measurable_run (ha : Measurable c.act) (hd : Measurable c.dact) (hl : Measurable c.dl) (t : ℕ) :
    Measurable (fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (AdamMlp.networkState θ) t).U) ∧
    Measurable (fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (AdamMlp.networkState θ) t).W) ∧
    Measurable (fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (AdamMlp.networkState θ) t).v) ∧
    Measurable (fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (AdamMlp.networkState θ) t).mU) ∧
    Measurable (fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (AdamMlp.networkState θ) t).wU) ∧
    Measurable (fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (AdamMlp.networkState θ) t).mW) ∧
    Measurable (fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (AdamMlp.networkState θ) t).wW) ∧
    Measurable (fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (AdamMlp.networkState θ) t).mv) ∧
    Measurable (fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (AdamMlp.networkState θ) t).wv) := by
  induction t with
  | zero => simp only [run, NormAdam.run, AdamMlp.networkState]; refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> fun_prop
  | succ t ih =>
    obtain ⟨hU, hW, hv, hmU, hwU, hmW, hwW, hmv, hwv⟩ := ih
    simp only [run, NormAdam.run, NormAdam.step, NormAdam.gradU, NormAdam.gradW, NormAdam.gradV,
      NormNet.netGradUN, NormNet.netGradWN, NormNet.netGradVN, NormNet.netDAN, NormNet.netDx1N, NormNet.netDelta2N,
      NormNet.netOutN, NormNet.netH2N, NormNet.netX1, NormNet.netAN, netH1, Ops.rmsnormGainVjp, Ops.rmsnormVjp,
      Ops.rmsnormGain, Ops.rmsnorm, Ops.meanSquare, Training.adamUpd, Ops.linear, Ops.linearT, Ops.dot,
      Ops.sumFin_eq_sum, Ops.sqrt_real, Ops.ofNat_real]
    have hs : Measurable Real.sqrt := Real.continuous_sqrt.measurable
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> fun_prop

/-- The selectable trained quantities of a network state (those of `netQ`). -/
def stateQ (S : Net n) (k : Fin 5) (i : Fin n) : ℝ :=
  ![netH1 S.U x0 i, NormNet.netX1 c.act c.εNorm c.γ S.U x0 i, NormNet.netH2N c.act c.εNorm c.γ S.W S.U x0 i, S.v i,
    NormNet.netDelta2N c.act c.dact c.dl c.εNorm c.γ S.W S.U S.v x0 i] k

lemma measurable_stateQ (ha : Measurable c.act) (hd : Measurable c.dact) (hl : Measurable c.dl) (t : ℕ)
    (k : Fin 5) (i : Fin n) :
    Measurable fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) =>
      stateQ c (run c (AdamMlp.networkState θ) t) k i := by
  obtain ⟨hU, hW, hv, -⟩ := measurable_run c ha hd hl (n := n) t
  have hs : Measurable Real.sqrt := Real.continuous_sqrt.measurable
  fin_cases k <;>
    simp only [stateQ, NormNet.netDelta2N, NormNet.netOutN, NormNet.netH2N, NormNet.netX1, NormNet.netAN, netH1,
      Ops.rmsnormGain, Ops.rmsnorm, Ops.meanSquare, Ops.linear, Ops.dot, Ops.sumFin_eq_sum, Ops.sqrt_real,
      Ops.ofNat_real] <;> fun_prop

lemma stateQ_replace_second (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (z : Fin n → ℝ)
    (t : ℕ) (k : Fin 5) (i : Fin n) :
    stateQ c (run c (AdamMlp.networkState (replaceSecond θ.1 z, θ.2)) t) k i = stateQ c (run c (AdamMlp.networkState θ) t) k i := by
  rw [(run_replace_second c θ z t).1]
  fin_cases k <;> simp [stateQ, netH1_replace_second, netX1_replace_second, netH2N_replace_second,
    netDelta2N_replace_second]

lemma out_replace_second (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (z : Fin n → ℝ) (t : ℕ) :
    let a := run c (AdamMlp.networkState θ) t
    let b := run c (AdamMlp.networkState (replaceSecond θ.1 z, θ.2)) t
    NormNet.netOutN c.act c.εNorm c.γ b.W b.U b.v x0 = NormNet.netOutN c.act c.εNorm c.γ a.W a.U a.v x0 := by
  dsimp only
  rw [(run_replace_second c θ z t).1]
  exact netOutN_replace_second c _ _ _ _

/-! ### `init` is the network read from blocks 0, 1, 2, 3 -/

variable (T : ℕ)

lemma three_lt : 3 < K T + 1 := by unfold K; omega

lemma aA_eq_gaussianColumn (Ws : Idx (K T + 1) n → ℝ) {k : ℕ} (hk : k < 2) :
    (fun i => aA c T Ws i k) = gaussianColumn Ws ⟨k + 1, by unfold K; omega⟩ := by
  funext i
  have hW : ¬ IsW k := by unfold IsW; omega
  have hmat : aMat T k = ⟨k + 1, by unfold K; omega⟩ := by
    unfold aMat; simp only [hW, ↓reduceIte]; exact Fin.ext (by simp; unfold K; omega)
  have htr : aTr k = false := by unfold aTr; simp; omega
  have hphi : ∀ u z : ℕ → ℝ, phiRow c k u z = 1 := fun u z => by
    unfold phiRow; simp only [show ¬(2 ≤ k ∧ (k - 2) % 5 = 1) by omega, show ¬(2 ≤ k ∧ (k - 2) % 5 = 3) by omega,
      ↓reduceIte]
  rw [aA_col c T Ws (by unfold K; omega) i]
  simp only [htr, Bool.false_eq_true, ↓reduceIte, hmat, hphi, gaussianColumn]

/-- An observable of `init` is the same observable of the network read from blocks 0, 1, 2, 3. -/
lemma init_observable (Ws : Idx (K T + 1) n → ℝ) (t : ℕ) (F : Net n → ℝ)
    (hF : ∀ (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (z : Fin n → ℝ),
      F (run c (AdamMlp.networkState (replaceSecond θ.1 z, θ.2)) t) = F (run c (AdamMlp.networkState θ) t)) :
    F (run c (AdamMlp.networkState (blockNetwork (three_lt T) Ws)) t) =
      F (run c (init c T Ws) t) := by
  have h0 := aA_eq_gaussianColumn c T Ws (k := 0) (by omega)
  have h1 := aA_eq_gaussianColumn c T Ws (k := 1) (by omega)
  have e : blockNetwork (three_lt T) Ws =
      (replaceSecond (fun i => ![aA c T Ws i 0, 0]) (gaussianColumn Ws (blkI (three_lt T) 3)), blk Ws 0,
        fun i => aA c T Ws i 1) := by
    simp only [blockNetwork, programNetworkWeights, networkWeights]
    refine Prod.ext ?_ (Prod.ext rfl ?_)
    · funext i j
      fin_cases j <;> simp [replaceSecond, ← h0, blkI]
    · exact h1.symm
  rw [e]
  exact hF ((fun i => ![aA c T Ws i 0, 0]), blk Ws 0, fun i => aA c T Ws i 1) _

/-! ### The limits under the iid network law -/

section Limit

variable {c T} (hc : Reg c)
  (hRS : RankStableG (aMat T) aTr (fun _ => 1) (idealPhi c (Fstar c T) (Gstar c T))
    (idealPsi c (Fstar c T) (Gstar c T)) (K T))
include hc hRS

/-- **iid network law: the executed output after t ≤ T μP Adam steps converges in probability** to
    E[v*_t act(h2*_t)]. -/
theorem norm_adam_out_limit_netLaw {t : ℕ} (ht : t ≤ T) : ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => netLaw n {θ | ε ≤ |NormNet.netOutN c.act c.εNorm c.γ (run c (AdamMlp.networkState θ) t).W
        (run c (AdamMlp.networkState θ) t).U (run c (AdamMlp.networkState θ) t).v x0
      - ∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
          ∂(stdPi (K T))|}) atTop (𝓝 0) := by
  refine netLaw_tendsto_blk (three_lt T)
    (fun n θ => NormNet.netOutN c.act c.εNorm c.γ (run c (AdamMlp.networkState θ) t).W (run c (AdamMlp.networkState θ) t).U
      (run c (AdamMlp.networkState θ) t).v x0) (fun n => ?_) ?_
  · obtain ⟨hU, hW, hv, -⟩ := measurable_run c (n := n) (Lip.continuous hc.act).measurable
      (Lip.continuous hc.dact).measurable (Lip.continuous hc.dl).measurable t
    have ha := (Lip.continuous hc.act).measurable
    have hs : Measurable Real.sqrt := Real.continuous_sqrt.measurable
    simp only [NormNet.netOutN, NormNet.netH2N, NormNet.netX1, NormNet.netAN, netH1, Ops.rmsnormGain, Ops.rmsnorm,
      Ops.meanSquare, Ops.linear, Ops.dot, Ops.sumFin_eq_sum, Ops.sqrt_real, Ops.ofNat_real]
    fun_prop
  · have e : (fun n (Ws : Idx (K T + 1) n → ℝ) => NormNet.netOutN c.act c.εNorm c.γ
        (run c (AdamMlp.networkState (blockNetwork (three_lt T) Ws)) t).W
        (run c (AdamMlp.networkState (blockNetwork (three_lt T) Ws)) t).U
        (run c (AdamMlp.networkState (blockNetwork (three_lt T) Ws)) t).v x0) =
        fun (n : ℕ) Ws => NormNet.netOutN c.act c.εNorm c.γ (run c (init c T Ws) t).W (run c (init c T Ws) t).U
          (run c (init c T Ws) t).v x0 := by
      funext n Ws
      exact init_observable c T Ws t (fun S => NormNet.netOutN c.act c.εNorm c.γ S.W S.U S.v x0)
        (fun θ z => out_replace_second c θ z t)
    rw [e]
    exact norm_adam_out_limit hc hRS ht

/-- **iid network law: every degree-1 pseudo-Lipschitz average of the trained quantities converges in
    probability** (h1_t, x1_t, h2_t, v_t, δh2_t after t ≤ T executed μP Adam steps from iid N(0, 1) weights). -/
theorem norm_adam_avg_limit_netLaw {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) : ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => netLaw n {θ | ε ≤ |(∑ i, f fun d => stateQ c (run c (AdamMlp.networkState θ) (sel d).2) (sel d).1 i) / n
      - ∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
          (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))|}) atTop (𝓝 0) := by
  have hq := fun (n : ℕ) d i => measurable_stateQ c (Lip.continuous hc.act).measurable
    (Lip.continuous hc.dact).measurable (Lip.continuous hc.dl).measurable (n := n) (sel d).2 (sel d).1 i
  refine netLaw_tendsto_blk (three_lt T)
    (fun n θ => (∑ i, f fun d => stateQ c (run c (AdamMlp.networkState θ) (sel d).2) (sel d).1 i) / n)
    (fun n => ?_) ?_
  · refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
    exact hf.continuous.measurable.comp (measurable_pi_iff.2 fun d => hq n d i)
  · have e : (fun n (Ws : Idx (K T + 1) n → ℝ) => (∑ i, f fun d => stateQ c
        (run c (AdamMlp.networkState (blockNetwork (three_lt T) Ws)) (sel d).2)
          (sel d).1 i) / n) = fun (n : ℕ) Ws => (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n := by
      funext n Ws
      congr 2
      funext i
      congr 1
      funext d
      rw [init_observable c T Ws (sel d).2 (fun S => stateQ c S (sel d).1 i)
        (fun θ z => stateQ_replace_second c θ z (sel d).2 (sel d).1 i)]
      generalize (sel d).1 = k
      fin_cases k <;> rfl
    rw [e]
    exact norm_adam_net_avg_limit hc hRS sel hsel hf

end Limit

end TensorEngine.Programs.NormAdamExec
