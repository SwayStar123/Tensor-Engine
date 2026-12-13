/- T executed Adam steps of an AdamNet ARE the executed program (exact, every width, every weight value). Starting
   from the program's arrays (`W0`, `g0`), the shipped Adam run `Net.run` keeps the entry form W_t = W_0 − lr Σ_s
   adS(history) (`run_W`, `run_w`). By strong induction on t, and within a step on the rank of the instruction, the
   outputs of the matrix uses, the moments and the vector parameters of every step t ≤ T are the program's rows,
   events and vector parameters (`exec_eq`), hence so is every row expression (`reW_exRun`). -/
import TensorEngine.Proofs.AdamNet.Prog

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX

/-- A matrix of entry form W_0 − (η/√n) Q acts by W_0 x/√n − η (1/n) Σ_j Q_ij x_j. -/
lemma act_of_entry {n : ℕ} (η : ℝ) {Wt B Q : Fin n → Fin n → ℝ} (h : ∀ i j, Wt i j = B i j - η / Real.sqrt n * Q i j)
    (x : Fin n → ℝ) (i : Fin n) :
    (∑ j, Wt i j * x j) * (1 / Real.sqrt n) = (∑ j, B i j * x j) * (1 / Real.sqrt n) - η * ((∑ j, Q i j * x j) / n) := by
  have hs : (∑ j, Wt i j * x j) = (∑ j, B i j * x j) - η / Real.sqrt n * ∑ j, Q i j * x j := by
    simp_rw [h, Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [hs, sub_mul, div_eq_mul_one_div (∑ j, Q i j * x j), ← inv_sqrt_mul_inv_sqrt n]
  ring

/-- Its transposed action. -/
lemma actT_of_entry {n : ℕ} (η : ℝ) {Wt B Q : Fin n → Fin n → ℝ} (h : ∀ i j, Wt i j = B i j - η / Real.sqrt n * Q i j)
    (y : Fin n → ℝ) (j : Fin n) :
    (∑ l, y l * Wt l j) * (1 / Real.sqrt n) = (∑ l, y l * B l j) * (1 / Real.sqrt n) - η * ((∑ l, Q l j * y l) / n) := by
  have hs : (∑ l, y l * Wt l j) = (∑ l, y l * B l j) - η / Real.sqrt n * ∑ l, Q l j * y l := by
    simp_rw [h, Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun l _ => by ring
  rw [hs, sub_mul, div_eq_mul_one_div (∑ l, Q l j * y l), ← inv_sqrt_mul_inv_sqrt n]
  ring

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat] {net : Net Tag Mat Vec}

namespace Net

variable {T : ℕ} {n : ℕ} {Ws : Idx (net.nMat T) n → ℝ}

/-- The executed state after t steps is the program's: outputs of the matrix uses, moments, vector parameters. -/
def ExecAt (net : Net Tag Mat Vec) (T : ℕ) {n : ℕ} (Ws : Idx (net.nMat T) n → ℝ) (t : ℕ) : Prop :=
  (∀ b i, net.fbW (net.exRun T Ws t).W (net.exRun T Ws t).w b i = net.fbR (net.aA T Ws i) (net.aZ T Ws i) t b) ∧
  (∀ b i, net.momW (net.exRun T Ws t).W (net.exRun T Ws t).w b = net.momR (net.aZ T Ws i) t b) ∧
  ∀ v i, (net.exRun T Ws t).w v i = net.vparR (net.aA T Ws i) (net.aZ T Ws i) v t

/-- A row expression reading ranks below ρ at step t is the program's, given the outputs and moments of those ranks
    and the vector parameters. -/
lemma reW_of_rank (hwf : net.WF) {t ρ : ℕ}
    (hfb : ∀ b, net.N.rk b < ρ → ∀ i, net.fbW (net.exRun T Ws t).W (net.exRun T Ws t).w b i =
      net.fbR (net.aA T Ws i) (net.aZ T Ws i) t b)
    (hm : ∀ b, net.N.rk b < ρ → ∀ i, net.momW (net.exRun T Ws t).W (net.exRun T Ws t).w b =
      net.momR (net.aZ T Ws i) t b)
    (hv : ∀ v i, (net.exRun T Ws t).w v i = net.vparR (net.aA T Ws i) (net.aZ T Ws i) v t)
    {e : RE Tag Vec} (he : e.Reads fun b => net.N.rk b < ρ) (i : Fin n) :
    net.reW (net.exRun T Ws t).W (net.exRun T Ws t).w e i = net.reR (net.aA T Ws i) (net.aZ T Ws i) t e := by
  have hw : (fun v => (net.exRun T Ws t).w v i) = fun v => net.vparR (net.aA T Ws i) (net.aZ T Ws i) v t :=
    funext fun v => hv v i
  unfold reW reR
  rw [hw]
  exact ev_congr hwf _ (fun b hb => hfb b hb i) (fun b hb => hm b hb i) he

lemma reW_of_execAt {t : ℕ} (h : ExecAt net T Ws t) (e : RE Tag Vec) (i : Fin n) :
    net.reW (net.exRun T Ws t).W (net.exRun T Ws t).w e i = net.reR (net.aA T Ws i) (net.aZ T Ws i) t e := by
  obtain ⟨hf, hm, hv⟩ := h
  have h1 : (fun b => net.fbW (net.exRun T Ws t).W (net.exRun T Ws t).w b i) =
      net.fbR (net.aA T Ws i) (net.aZ T Ws i) t := funext fun b => hf b i
  have h2 : net.momW (net.exRun T Ws t).W (net.exRun T Ws t).w = net.momR (net.aZ T Ws i) t :=
    funext fun b => hm b i
  have h3 : (fun v => (net.exRun T Ws t).w v i) = fun v => net.vparR (net.aA T Ws i) (net.aZ T Ws i) v t :=
    funext fun v => hv v i
  unfold reW reR
  rw [h1, h2, h3]

section Step

variable {t : ℕ} (ih : ∀ r < t, ExecAt net T Ws r)

include ih

/-- The rows of the earlier steps, with the run unfolded. -/
lemma reW_run {r : ℕ} (hr : r < t) (e : RE Tag Vec) (i : Fin n) :
    net.reW (net.run (net.W0 T Ws) (net.g0 T Ws) r).W (net.run (net.W0 T Ws) (net.g0 T Ws) r).w e i =
      net.reR (net.aA T Ws i) (net.aZ T Ws i) r e :=
  reW_of_execAt (ih r hr) e i

/-- The vector parameters after t steps, from the rows of the earlier steps. -/
lemma execAt_vpar (v : Vec) (i : Fin n) :
    (net.exRun T Ws t).w v i = net.vparR (net.aA T Ws i) (net.aZ T Ws i) v t := by
  have hn : 0 < n := Fin.pos i
  have hv : net.initVec (net.g0 T Ws) v i = net.initR (net.aA T Ws i) v := by
    rcases h : net.vinit v with _ | c
    · simp only [initVec, initR, h]
      exact (aA_vslot net T Ws v i).symm
    · simp only [initVec, initR, h]
  refine (net.run_w _ _ hn t v i).trans ?_
  rw [vparR_eq, hv]
  congr 2
  refine accUpd_congr _ fun r hr => ?_
  simp only [vOuterW, vOuterR, reW_run ih hr]

/-- The accumulated Adam update of an entry of matrix k, from the rows of the earlier steps. -/
lemma execAt_kern (k : Mat) (i j : Fin n) :
    accUpd (net.acfg (net.meps k)) t (fun r => net.mOuterW (net.exRun T Ws r).W (net.exRun T Ws r).w k i j) =
      net.kern k t (net.aA T Ws i) (net.aZ T Ws i) (net.aA T Ws j) (net.aZ T Ws j) := by
  refine accUpd_congr _ fun r hr => ?_
  simp only [mOuterW, mOuterR, reW_of_execAt (ih r hr)]

lemma execAt_W (k : Mat) (i j : Fin n) :
    (net.exRun T Ws t).W k i j = net.W0 T Ws k i j - net.mlr k / Real.sqrt n *
      net.kern k t (net.aA T Ws i) (net.aZ T Ws i) (net.aA T Ws j) (net.aZ T Ws j) := by
  refine (net.run_W _ _ (Fin.pos i) t k i j).trans ?_
  exact congrArg (fun q => net.W0 T Ws k i j - net.mlr k / Real.sqrt n * q) (execAt_kern ih k i j)

/-- The outputs and moments of step t, by induction on the rank of the instruction. -/
lemma execAt_rank (hwf : net.WF) (ht : t ≤ T) (b : Tag) :
    (∀ i, net.fbW (net.exRun T Ws t).W (net.exRun T Ws t).w b i = net.fbR (net.aA T Ws i) (net.aZ T Ws i) t b) ∧
    ∀ i, net.momW (net.exRun T Ws t).W (net.exRun T Ws t).w b = net.momR (net.aZ T Ws i) t b := by
  induction hrk : net.N.rk b using Nat.strong_induction_on generalizing b with
  | _ ρ ihρ =>
  have hx : ∀ {e : RE Tag Vec}, (e.Reads fun b' => net.N.rk b' < net.N.rk b) → ∀ j,
      net.reW (net.exRun T Ws t).W (net.exRun T Ws t).w e j =
        net.reR (net.aA T Ws j) (net.aZ T Ws j) t e := fun he j =>
    reW_of_rank hwf (fun b' hb' i => (ihρ _ (hrk ▸ hb') b' rfl).1 i)
      (fun b' hb' i => (ihρ _ (hrk ▸ hb') b' rfl).2 i) (fun v i => execAt_vpar ih v i) he j
  have hR := hwf b
  rcases hb : net.ins b with ⟨k, e₀⟩ | ⟨k, e₀⟩ | e₀ | ⟨e₀, e₁⟩
  · rw [hb] at hR
    refine ⟨fun i => ?_, fun i => ?_⟩
    · rw [fbW, pass_fwd hwf _ _ hb]
      simp only [fbR, hb]
      rw [aA_fwd Ws hwf hb ht i, aZ_fwd T Ws hwf hb i]
      simp only [oQ_fwd, Ops.linear_apply, hx hR]
      exact act_of_entry (net.mlr k) (Wt := (net.exRun T Ws t).W k) (B := net.W0 T Ws k)
        (Q := fun i j => net.kern k t (net.aA T Ws i) (net.aZ T Ws i) (net.aA T Ws j) (net.aZ T Ws j))
        (fun i j => execAt_W ih k i j) _ i
    · rw [momW, pass_fwd hwf _ _ hb]
      simp only [momR, hb]
  · rw [hb] at hR
    refine ⟨fun j => ?_, fun j => ?_⟩
    · rw [fbW, pass_bwd hwf _ _ hb]
      simp only [fbR, hb]
      rw [aA_bwd Ws hwf hb ht j, aZ_bwd T Ws hwf hb j]
      simp only [oQ_bwd, Ops.linearT_apply, hx hR]
      exact actT_of_entry (net.mlr k) (Wt := (net.exRun T Ws t).W k) (B := net.W0 T Ws k)
        (Q := fun i j => net.kern k t (net.aA T Ws i) (net.aZ T Ws i) (net.aA T Ws j) (net.aZ T Ws j))
        (fun i j => execAt_W ih k i j) _ j
    · rw [momW, pass_bwd hwf _ _ hb]
      simp only [momR, hb]
  · refine ⟨fun i => ?_, fun i => ?_⟩
    · rw [fbW, pass_row _ _ hb]
      simp only [fbR, hb, Pi.zero_apply]
    · rw [momW, pass_row _ _ hb]
      simp only [momR, hb]
  · rw [hb] at hR
    refine ⟨fun i => ?_, fun i => ?_⟩
    · rw [fbW, pass_mom hwf _ _ hb]
      simp only [fbR, hb, Pi.zero_apply]
    · rw [momW, pass_mom hwf _ _ hb, momR, aZ_mom T Ws hwf hb i]
      simp only [hb, psiR_mom hb, hx hR.1, hx hR.2]

end Step

/-- The executed state of every step t ≤ T is the program's. -/
theorem execAt_all (hwf : net.WF) : ∀ t ≤ T, ExecAt net T Ws t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro ht
  have ih' : ∀ r < t, ExecAt net T Ws r := fun r hr => ih r hr (by omega)
  exact ⟨fun b i => (execAt_rank ih' hwf ht b).1 i, fun b i => (execAt_rank ih' hwf ht b).2 i,
    fun v i => execAt_vpar ih' v i⟩

/-- **T executed Adam steps of an AdamNet are the executed program.** At every coordinate i, after t ≤ T steps, the
    outputs of the matrix uses, the moments and the vector parameters are the program's rows, events and vector
    parameters. -/
theorem exec_eq (hwf : net.WF) {T t : ℕ} (ht : t ≤ T) {n : ℕ} (Ws : Idx (net.nMat T) n → ℝ) (i : Fin n) :
    (∀ b, net.fbW (net.exRun T Ws t).W (net.exRun T Ws t).w b i = net.fbR (net.aA T Ws i) (net.aZ T Ws i) t b) ∧
    (∀ b, net.momW (net.exRun T Ws t).W (net.exRun T Ws t).w b = net.momR (net.aZ T Ws i) t b) ∧
    (∀ v, (net.exRun T Ws t).w v i = net.vparR (net.aA T Ws i) (net.aZ T Ws i) v t) :=
  let h := execAt_all hwf (Ws := Ws) t ht
  ⟨fun b => h.1 b i, fun b => h.2.1 b i, fun v => h.2.2 v i⟩

/-- Every row expression of the executed run is the program's. -/
theorem reW_exRun (hwf : net.WF) {T t : ℕ} (ht : t ≤ T) {n : ℕ} (Ws : Idx (net.nMat T) n → ℝ) (e : RE Tag Vec)
    (i : Fin n) :
    net.reW (net.exRun T Ws t).W (net.exRun T Ws t).w e i = net.reR (net.aA T Ws i) (net.aZ T Ws i) t e :=
  reW_of_execAt (execAt_all hwf t ht) e i

end Net

end TensorEngine.Programs.AdamNet
