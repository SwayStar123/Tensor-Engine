/- The iid network law for T executed μP Adam steps of the RMS-normalised MLP (`NormAdam`), as `NetLaw/Adam.lean` for
   `AdamMlp`: the limits of `norm_mlp_adam_t_steps_limit` hold when U (n × 2), W (n × n), v (n) have iid N(0, 1) entries
   and zero Adam moments (`netLawD 2`, `AdamMlp.networkState`), not only when read from the program's arrays (`init`).

   * the program's first two G-vars are the Gaussian columns of blocks 1 and 2 (`aA_eq_gaussianColumn`), so `init` is
     the network read from blocks 0, 1, 2 with U's second column 0;
   * U's second column is unused (x0 = (1, 0)): every normalised-network quantity reads U only through `netH1 U x0`,
     so filling the column changes no trained quantity (`run_replace_second`);
   * the run is a measurable function of the weights (`measurable_run`), and `netLaw_tendsto_cols` transports. -/
import TensorEngine.Proofs.NetLaw.NormNet
import TensorEngine.Proofs.NormAdam.Limit

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX Limits InProb
open AdamMlp (networkState)

variable (c : Cfg) {n : ℕ}

/-- One step from a state whose U-moments vanish in column 1 commutes with filling that column. -/
lemma step_replace_second (S : Net n) (z : Fin n → ℝ) (t : ℕ) (hm : ∀ i, S.mU i 1 = 0) (hw : ∀ i, S.wU i 1 = 0) :
    NormAdam.step c { S with U := replaceSecond S.U z } t =
      { NormAdam.step c S t with U := replaceSecond (NormAdam.step c S t).U z } := by
  have hgu : NormAdam.gradU c { S with U := replaceSecond S.U z } = NormAdam.gradU c S := by
    funext i j
    simp only [NormAdam.gradU, NormNet.netGradUN, netH1_replace_second, NormNet.netDAN_replace_second]
  have hgw : NormAdam.gradW c { S with U := replaceSecond S.U z } = NormAdam.gradW c S := by
    funext i j
    simp only [NormAdam.gradW, NormNet.netGradWN, NormNet.netDelta2N_replace_second, NormNet.netX1_replace_second]
  have hgv : NormAdam.gradV c { S with U := replaceSecond S.U z } = NormAdam.gradV c S := by
    funext i
    simp only [NormAdam.gradV, NormNet.netGradVN, NormNet.netOutN_replace_second, NormNet.netH2N_replace_second]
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
    run c (networkState (replaceSecond θ.1 z, θ.2)) t =
        { run c (networkState θ) t with U := replaceSecond (run c (networkState θ) t).U z } ∧
      (∀ i, (run c (networkState θ) t).mU i 1 = 0) ∧ (∀ i, (run c (networkState θ) t).wU i 1 = 0) := by
  induction t with
  | zero => exact ⟨rfl, fun i => rfl, fun i => rfl⟩
  | succ t ih =>
    obtain ⟨h, hm, hw⟩ := ih
    have hs := step_replace_second c (run c (networkState θ) t) z t hm hw
    refine ⟨?_, fun i => ?_, fun i => ?_⟩
    · simp only [run, NormAdam.run] at h hs ⊢
      rw [h, hs]
    · simp [run, NormAdam.run, NormAdam.step, NormAdam.gradU, NormNet.netGradUN, hm i]
    · simp [run, NormAdam.run, NormAdam.step, NormAdam.gradU, NormNet.netGradUN, hw i]

/-- The fields of the run are measurable functions of the initial weights. -/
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
  | zero =>
    simp only [run, NormAdam.run, networkState]
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> fun_prop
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
      stateQ c (run c (networkState θ) t) k i := by
  obtain ⟨hU, hW, hv, -⟩ := measurable_run c ha hd hl (n := n) t
  have hs : Measurable Real.sqrt := Real.continuous_sqrt.measurable
  fin_cases k <;>
    simp only [stateQ, NormNet.netDelta2N, NormNet.netOutN, NormNet.netH2N, NormNet.netX1, NormNet.netAN, netH1,
      Ops.rmsnormGain, Ops.rmsnorm, Ops.meanSquare, Ops.linear, Ops.dot, Ops.sumFin_eq_sum, Ops.sqrt_real,
      Ops.ofNat_real] <;> fun_prop

lemma stateQ_replace_second (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (z : Fin n → ℝ)
    (t : ℕ) (k : Fin 5) (i : Fin n) :
    stateQ c (run c (networkState (replaceSecond θ.1 z, θ.2)) t) k i =
      stateQ c (run c (networkState θ) t) k i := by
  rw [(run_replace_second c θ z t).1]
  fin_cases k <;> simp [stateQ, netH1_replace_second, NormNet.netX1_replace_second, NormNet.netH2N_replace_second,
    NormNet.netDelta2N_replace_second]

lemma out_replace_second (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (z : Fin n → ℝ) (t : ℕ) :
    let a := run c (networkState θ) t
    let b := run c (networkState (replaceSecond θ.1 z, θ.2)) t
    NormNet.netOutN c.act c.εNorm c.γ b.W b.U b.v x0 = NormNet.netOutN c.act c.εNorm c.γ a.W a.U a.v x0 := by
  dsimp only
  rw [(run_replace_second c θ z t).1]
  exact NormNet.netOutN_replace_second _ _ _ _ _ _ _

/-! ### `init` is the network read from blocks 0, 1, 2 -/

variable (T : ℕ)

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

/-! ### Transfer to the iid network law (any measurable configuration, any program-array limit) -/

section Transfer

variable {c T} (ha : Measurable c.act) (hd : Measurable c.dact) (hl : Measurable c.dl)
include ha hd hl

/-- An output limit of the run from `init` holds for the run from iid N(0, 1) weights and zero moments. -/
theorem out_netLaw {t : ℕ} {L : ℝ} (h : ToConst (M := K T + 1) (fun _ Ws => NormNet.netOutN c.act c.εNorm c.γ
      (run c (init c T Ws) t).W (run c (init c T Ws) t).U (run c (init c T Ws) t).v x0) L) : ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => netLawD 2 n {θ | ε ≤ |NormNet.netOutN c.act c.εNorm c.γ (run c (networkState θ) t).W
        (run c (networkState θ) t).U (run c (networkState θ) t).v x0 - L|}) atTop (𝓝 0) := by
  refine netLaw_tendsto_cols (by unfold K; omega)
    (fun n θ => NormNet.netOutN c.act c.εNorm c.γ (run c (networkState θ) t).W (run c (networkState θ) t).U
      (run c (networkState θ) t).v x0) (fun n => ?_) (fun n θ z => out_replace_second c θ z t)
    (fun n Ws i k => aA c T Ws i k)
    (fun n Ws => aA_eq_gaussianColumn c T Ws (k := 0) (by omega))
    (fun n Ws => aA_eq_gaussianColumn c T Ws (k := 1) (by omega)) h
  obtain ⟨hU, hW, hv, -⟩ := measurable_run c (n := n) ha hd hl t
  have hs : Measurable Real.sqrt := Real.continuous_sqrt.measurable
  simp only [NormNet.netOutN, NormNet.netH2N, NormNet.netX1, NormNet.netAN, netH1, Ops.rmsnormGain, Ops.rmsnorm,
    Ops.meanSquare, Ops.linear, Ops.dot, Ops.sumFin_eq_sum, Ops.sqrt_real, Ops.ofNat_real]
  fun_prop

/-- An average limit of the trained quantities of the run from `init` holds for the run from iid N(0, 1) weights. -/
theorem avg_netLaw {D : ℕ} (sel : Fin D → Fin 5 × ℕ) {f : (Fin D → ℝ) → ℝ} (hf : Continuous f) {L : ℝ}
    (h : ToConst (M := K T + 1) (fun n Ws => (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n) L) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD 2 n
      {θ | ε ≤ |(∑ i, f fun d => stateQ c (run c (networkState θ) (sel d).2) (sel d).1 i) / n - L|}) atTop (𝓝 0) :=
  netLaw_tendsto_avg_cols (by unfold K; omega)
    (fun n θ d i => stateQ c (run c (networkState θ) (sel d).2) (sel d).1 i)
    (fun n d i => measurable_stateQ c ha hd hl (sel d).2 (sel d).1 i)
    (fun n θ z => funext fun d => funext fun i => stateQ_replace_second c θ z (sel d).2 (sel d).1 i) hf
    (fun n Ws i k => aA c T Ws i k)
    (fun n Ws => aA_eq_gaussianColumn c T Ws (k := 0) (by omega))
    (fun n Ws => aA_eq_gaussianColumn c T Ws (k := 1) (by omega)) h

end Transfer

/-! ### The limits under the iid network law -/

section Limit

variable {c T} (hc : Reg c)
  (hRS : RankStableG (aMat T) aTr (fun _ => 1) (idealPhi c (Fstar c T) (Gstar c T))
    (idealPsi c (Fstar c T) (Gstar c T)) (K T))
include hc hRS

/-- **iid network law: the executed output after t ≤ T μP Adam steps converges in probability** to
    E[v*_t act(h2*_t)]. -/
theorem norm_adam_out_limit_netLaw {t : ℕ} (ht : t ≤ T) : ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => netLawD 2 n {θ | ε ≤ |NormNet.netOutN c.act c.εNorm c.γ (run c (networkState θ) t).W
        (run c (networkState θ) t).U (run c (networkState θ) t).v x0
      - ∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
          ∂(stdPi (K T))|}) atTop (𝓝 0) :=
  out_netLaw (Lip.continuous hc.act).measurable (Lip.continuous hc.dact).measurable
    (Lip.continuous hc.dl).measurable (norm_adam_out_limit hc hRS ht)

/-- **iid network law: every degree-1 pseudo-Lipschitz average of the trained quantities converges in
    probability** (h1_t, x1_t, h2_t, v_t, δh2_t after t ≤ T executed μP Adam steps from iid N(0, 1) weights). -/
theorem norm_adam_avg_limit_netLaw {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) : ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => netLawD 2 n {θ | ε ≤ |(∑ i, f fun d => stateQ c (run c (networkState θ) (sel d).2) (sel d).1 i) / n
      - ∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
          (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))|}) atTop (𝓝 0) :=
  avg_netLaw (Lip.continuous hc.act).measurable (Lip.continuous hc.dact).measurable
    (Lip.continuous hc.dl).measurable sel hf.continuous (norm_adam_net_avg_limit hc hRS sel hsel hf)

end Limit

end TensorEngine.Programs.NormAdamExec
