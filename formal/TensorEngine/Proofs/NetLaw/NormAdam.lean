/- The iid network law for T executed μP Adam steps of the RMS-normalised MLP (`NormAdam`), as `NetLaw/Adam.lean` for
   `AdamMlp`: the limits of `norm_mlp_adam_t_steps_limit` hold when U (n × 2), W (n × n), v (n) have iid N(0, 1)
   entries, the gain starts at γ and the Adam moments at 0 (`netLawD 2`, `NormAdam.netState`), not only when read from the
   program's arrays (`init`).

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

variable (c : NormAdam.Cfg) {n : ℕ}

section Replace

variable (S : Net n) (z : Fin n → ℝ)

lemma actN_replace_second : NormAdam.actN c { S with U := replaceSecond S.U z } = NormAdam.actN c S :=
  NormNet.netAN_replace_second _ _ _

lemma x1N_replace_second : NormAdam.x1N c { S with U := replaceSecond S.U z } = NormAdam.x1N c S := by
  unfold NormAdam.x1N
  rw [actN_replace_second]

lemma h2N_replace_second : NormAdam.h2N c { S with U := replaceSecond S.U z } = NormAdam.h2N c S := by
  unfold NormAdam.h2N
  rw [x1N_replace_second]

lemma outN_replace_second : NormAdam.outN c { S with U := replaceSecond S.U z } = NormAdam.outN c S := by
  unfold NormAdam.outN
  rw [h2N_replace_second]

lemma delta2N_replace_second : NormAdam.delta2N c { S with U := replaceSecond S.U z } = NormAdam.delta2N c S := by
  unfold NormAdam.delta2N
  rw [outN_replace_second, h2N_replace_second]

lemma dx1N_replace_second : NormAdam.dx1N c { S with U := replaceSecond S.U z } = NormAdam.dx1N c S := by
  unfold NormAdam.dx1N
  rw [delta2N_replace_second]

lemma dAN_replace_second : NormAdam.dAN c { S with U := replaceSecond S.U z } = NormAdam.dAN c S := by
  unfold NormAdam.dAN
  rw [dx1N_replace_second, actN_replace_second]

end Replace

/-- One step from a state whose U-moments vanish in column 1 commutes with filling that column. -/
lemma step_replace_second (S : Net n) (z : Fin n → ℝ) (t : ℕ) (hm : ∀ i, S.mU i 1 = 0) (hw : ∀ i, S.wU i 1 = 0) :
    NormAdam.step c { S with U := replaceSecond S.U z } t =
      { NormAdam.step c S t with U := replaceSecond (NormAdam.step c S t).U z } := by
  have hgu : NormAdam.gradU c { S with U := replaceSecond S.U z } = NormAdam.gradU c S := by
    funext i j
    simp only [NormAdam.gradU, netH1_replace_second, dAN_replace_second]
  have hgw : NormAdam.gradW c { S with U := replaceSecond S.U z } = NormAdam.gradW c S := by
    funext i j
    simp only [NormAdam.gradW, delta2N_replace_second, x1N_replace_second]
  have hgv : NormAdam.gradV c { S with U := replaceSecond S.U z } = NormAdam.gradV c S := by
    funext i
    simp only [NormAdam.gradV, outN_replace_second, h2N_replace_second]
  have hgg : NormAdam.gradG c { S with U := replaceSecond S.U z } = NormAdam.gradG c S := by
    funext i
    simp only [NormAdam.gradG, dx1N_replace_second, actN_replace_second]
  have hgu1 (i : Fin n) : NormAdam.gradU c S i 1 = 0 := by
    simp [NormAdam.gradU]
  unfold NormAdam.step
  rw [hgu, hgw, hgv, hgg]
  dsimp only
  congr 2
  funext i j
  fin_cases j
  · simp [replaceSecond]
  · simp [replaceSecond, hgu1, hm, hw, Training.adamUpd]

/-- Filling U's unused second column changes only that column of the run (its U-moments stay 0 there). -/
lemma run_replace_second (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (z : Fin n → ℝ) (t : ℕ) :
    run c (NormAdam.netState c (replaceSecond θ.1 z, θ.2)) t =
        { run c (NormAdam.netState c θ) t with U := replaceSecond (run c (NormAdam.netState c θ) t).U z } ∧
      (∀ i, (run c (NormAdam.netState c θ) t).mU i 1 = 0) ∧ (∀ i, (run c (NormAdam.netState c θ) t).wU i 1 = 0) := by
  induction t with
  | zero => exact ⟨rfl, fun i => rfl, fun i => rfl⟩
  | succ t ih =>
    obtain ⟨h, hm, hw⟩ := ih
    have hs := step_replace_second c (run c (NormAdam.netState c θ) t) z t hm hw
    refine ⟨?_, fun i => ?_, fun i => ?_⟩
    · simp only [run, NormAdam.run] at h hs ⊢
      rw [h, hs]
    · simp [run, NormAdam.run, NormAdam.step, NormAdam.gradU, hm i]
    · simp [run, NormAdam.run, NormAdam.step, NormAdam.gradU, hw i]

/-- The fields of the run are measurable functions of the initial weights. -/
lemma measurable_run (ha : Measurable c.act) (hd : Measurable c.dact) (hl : Measurable c.dl) (t : ℕ) :
    let R := fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => run c (NormAdam.netState c θ) t
    Measurable (fun θ => (R θ).U) ∧ Measurable (fun θ => (R θ).W) ∧ Measurable (fun θ => (R θ).v) ∧
    Measurable (fun θ => (R θ).g) ∧ Measurable (fun θ => (R θ).mU) ∧ Measurable (fun θ => (R θ).wU) ∧
    Measurable (fun θ => (R θ).mW) ∧ Measurable (fun θ => (R θ).wW) ∧ Measurable (fun θ => (R θ).mv) ∧
    Measurable (fun θ => (R θ).wv) ∧ Measurable (fun θ => (R θ).mg) ∧ Measurable (fun θ => (R θ).wg) := by
  intro R
  induction t with
  | zero =>
    simp only [R, run, NormAdam.run, NormAdam.netState]
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> fun_prop
  | succ t ih =>
    obtain ⟨hU, hW, hv, hg, hmU, hwU, hmW, hwW, hmv, hwv, hmg, hwg⟩ := ih
    simp only [R, run, NormAdam.run, NormAdam.step, NormAdam.gradU, NormAdam.gradW, NormAdam.gradV,
      NormAdam.gradG, NormAdam.dAN, NormAdam.dx1N, NormAdam.delta2N, NormAdam.outN, NormAdam.h2N, NormAdam.x1N,
      NormAdam.actN, NormNet.netAN, netH1, Ops.rmsnormGainVjp, Ops.rmsnormVjp, Ops.rmsnormGain, Ops.rmsnorm,
      Ops.meanSquare, Training.adamUpd, Ops.linear, Ops.linearT, Ops.dot, Ops.sumFin_eq_sum, Ops.sqrt_real,
      Ops.ofNat_real] at *
    have hs : Measurable Real.sqrt := Real.continuous_sqrt.measurable
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> fun_prop

lemma measurable_stateQ (ha : Measurable c.act) (hd : Measurable c.dact) (hl : Measurable c.dl) (t : ℕ)
    (k : Fin 6) (i : Fin n) :
    Measurable fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) =>
      stateQ c (run c (NormAdam.netState c θ) t) k i := by
  obtain ⟨hU, hW, hv, hg, -⟩ := measurable_run c ha hd hl (n := n) t
  have hs : Measurable Real.sqrt := Real.continuous_sqrt.measurable
  fin_cases k <;>
    simp only [stateQ, NormAdam.delta2N, NormAdam.outN, NormAdam.h2N, NormAdam.x1N, NormAdam.actN,
      NormNet.netAN, netH1, Ops.rmsnormGain, Ops.rmsnorm, Ops.meanSquare, Ops.linear, Ops.dot, Ops.sumFin_eq_sum,
      Ops.sqrt_real, Ops.ofNat_real] at * <;> fun_prop

lemma stateQ_replace_second (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (z : Fin n → ℝ)
    (t : ℕ) (k : Fin 6) (i : Fin n) :
    stateQ c (run c (NormAdam.netState c (replaceSecond θ.1 z, θ.2)) t) k i =
      stateQ c (run c (NormAdam.netState c θ) t) k i := by
  rw [(run_replace_second c θ z t).1]
  fin_cases k <;> simp [stateQ, netH1_replace_second, x1N_replace_second, h2N_replace_second,
    delta2N_replace_second]

lemma out_replace_second (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (z : Fin n → ℝ) (t : ℕ) :
    NormAdam.outN c (run c (NormAdam.netState c (replaceSecond θ.1 z, θ.2)) t) =
      NormAdam.outN c (run c (NormAdam.netState c θ) t) := by
  rw [(run_replace_second c θ z t).1]
  exact outN_replace_second _ _ _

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
theorem out_netLaw {t : ℕ} {L : ℝ} (h : ToConst (M := K T + 1) (fun _ Ws => NormAdam.outN c (run c (init c T Ws) t))
    L) : ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => netLawD 2 n {θ | ε ≤ |NormAdam.outN c (run c (NormAdam.netState c θ) t) - L|}) atTop (𝓝 0) := by
  refine netLaw_tendsto_cols (by unfold K; omega)
    (fun n θ => NormAdam.outN c (run c (NormAdam.netState c θ) t)) (fun n => ?_)
    (fun n θ z => out_replace_second c θ z t)
    (fun n Ws i k => aA c T Ws i k)
    (fun n Ws => aA_eq_gaussianColumn c T Ws (k := 0) (by omega))
    (fun n Ws => aA_eq_gaussianColumn c T Ws (k := 1) (by omega)) h
  obtain ⟨hU, hW, hv, hg, -⟩ := measurable_run c (n := n) ha hd hl t
  have hs : Measurable Real.sqrt := Real.continuous_sqrt.measurable
  simp only [NormAdam.outN, NormAdam.h2N, NormAdam.x1N, NormAdam.actN, NormNet.netAN, netH1, Ops.rmsnormGain,
    Ops.rmsnorm, Ops.meanSquare, Ops.linear, Ops.dot, Ops.sumFin_eq_sum, Ops.sqrt_real, Ops.ofNat_real] at *
  fun_prop

/-- An average limit of the trained quantities of the run from `init` holds for the run from iid N(0, 1) weights. -/
theorem avg_netLaw {D : ℕ} (sel : Fin D → Fin 6 × ℕ) {f : (Fin D → ℝ) → ℝ} (hf : Continuous f) {L : ℝ}
    (h : ToConst (M := K T + 1) (fun n Ws => (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n) L) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD 2 n
      {θ | ε ≤ |(∑ i, f fun d => stateQ c (run c (NormAdam.netState c θ) (sel d).2) (sel d).1 i) / n - L|}) atTop
      (𝓝 0) :=
  netLaw_tendsto_avg_cols (by unfold K; omega)
    (fun n θ d i => stateQ c (run c (NormAdam.netState c θ) (sel d).2) (sel d).1 i)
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
    Tendsto (fun n => netLawD 2 n {θ | ε ≤ |NormAdam.outN c (run c (NormAdam.netState c θ) t)
      - ∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
          ∂(stdPi (K T))|}) atTop (𝓝 0) :=
  out_netLaw (Lip.continuous hc.act).measurable (Lip.continuous hc.dact).measurable
    (Lip.continuous hc.dl).measurable (norm_adam_out_limit hc hRS ht)

/-- **iid network law: every degree-1 pseudo-Lipschitz average of the trained quantities converges in
    probability** (h1_t, x1_t, h2_t, v_t, δh2_t after t ≤ T executed μP Adam steps from iid N(0, 1) weights). -/
theorem norm_adam_avg_limit_netLaw {D : ℕ} (sel : Fin D → Fin 6 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) : ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => netLawD 2 n {θ | ε ≤
      |(∑ i, f fun d => stateQ c (run c (NormAdam.netState c θ) (sel d).2) (sel d).1 i) / n
      - ∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
          (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))|}) atTop (𝓝 0) :=
  avg_netLaw (Lip.continuous hc.act).measurable (Lip.continuous hc.dact).measurable
    (Lip.continuous hc.dl).measurable sel hf.continuous (norm_adam_net_avg_limit hc hRS sel hsel hf)

end Limit

end TensorEngine.Programs.NormAdamExec
