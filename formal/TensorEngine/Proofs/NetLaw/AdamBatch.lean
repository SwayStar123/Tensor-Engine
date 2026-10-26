/- The iid network law for T executed μP Adam steps on a batch (`AdamBatch`): the limits of `adam_batch_limit` hold
   when U (n × d), W (n × n), v (n) have iid N(0, 1) entries and zero Adam moments (`netLawD`, `networkStateD`), not
   only when read from the program's arrays (`init`): `init` is the network read from blocks 0, 1, ..., d + 1
   (`init_eq`), the run is measurable (`measurable_run`), and `GenX.netLawD_tendsto` transports. -/
import TensorEngine.Proofs.AdamBatch.Limit
import TensorEngine.Proofs.NetLaw.Batch

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX Limits InProb

variable {d : ℕ} (c : Cfg d) {n : ℕ}

/-- Network weights as an Adam state with zero moments. -/
def networkStateD (θ : (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) : Net n d :=
  ⟨θ.1, θ.2.1, θ.2.2, 0, 0, 0, 0, 0, 0⟩

section Meas

variable {c} (ha : Measurable c.act) (hd : Measurable c.dact) (hl : ∀ b < c.B, Measurable (c.dl b))
include ha hd hl

lemma measurable_grads {α : Type*} [MeasurableSpace α] {W : α → Fin n → Fin n → ℝ} {U : α → Fin n → Fin d → ℝ}
    {v : α → Fin n → ℝ} (hW : Measurable W) (hU : Measurable U) (hv : Measurable v) :
    Measurable (fun a => gradU c.act c.dact c.B c.xs c.dl (W a) (U a) (v a)) ∧
    Measurable (fun a => gradW c.act c.dact c.B c.xs c.dl (W a) (U a) (v a)) ∧
    Measurable (fun a => gradV c.act c.B c.xs c.dl (W a) (U a) (v a)) := by
  refine ⟨measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_,
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_, measurable_pi_iff.2 fun i => ?_⟩ <;>
    refine (Finset.measurable_sum _ fun b hb => ?_).div_const _ <;>
    have := hl b (mem_range.1 hb) <;>
    simp only [BatchLimit.netGradU, BatchLimit.netGradW, BatchLimit.netGradV, BatchLimit.netDx1,
      BatchLimit.netDelta2, BatchLimit.netOut, BatchLimit.netH2, BatchLimit.netH1, Ops.linear, Ops.linearT, Ops.dot,
      Ops.sumFin_eq_sum] <;> fun_prop

/-- The fields of the run are measurable functions of the initial weights. -/
lemma measurable_run (t : ℕ) :
    Measurable (fun θ : (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (networkStateD θ) t).U) ∧
    Measurable (fun θ : (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (networkStateD θ) t).W) ∧
    Measurable (fun θ : (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (networkStateD θ) t).v) ∧
    Measurable (fun θ : (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (networkStateD θ) t).mU) ∧
    Measurable (fun θ : (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (networkStateD θ) t).wU) ∧
    Measurable (fun θ : (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (networkStateD θ) t).mW) ∧
    Measurable (fun θ : (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (networkStateD θ) t).wW) ∧
    Measurable (fun θ : (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (networkStateD θ) t).mv) ∧
    Measurable (fun θ : (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (run c (networkStateD θ) t).wv) := by
  induction t with
  | zero =>
    simp only [run, networkStateD]
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> fun_prop
  | succ t ih =>
    obtain ⟨hU, hW, hv, hmU, hwU, hmW, hwW, hmv, hwv⟩ := ih
    obtain ⟨hgU, hgW, hgV⟩ := measurable_grads ha hd hl hW hU hv
    simp only [run, step, Training.adamUpd]
    have hs : Measurable Real.sqrt := Real.continuous_sqrt.measurable
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> fun_prop

end Meas

variable (T : ℕ)

lemma o_lt_K : d + 1 < K c.B d T + 1 := by unfold K; have := c.Bpos; nlinarith

/-- `init` is the network read from blocks 0 (W), 1, ..., d (U's columns), d + 1 (v), with zero moments. -/
lemma init_eq (Ws : Idx (K c.B d T + 1) n → ℝ) :
    init c T Ws = networkStateD (blockNetworkD Ws 0 ⟨d + 1, o_lt_K c T⟩
      (fun j => ⟨j + 1, by have := o_lt_K c T; omega⟩)) := by
  have hK := o_lt_K c T
  have hcol : ∀ k (hk : k ≤ d), (fun i => aA c T Ws i k) = gaussianColumn Ws ⟨k + 1, by omega⟩ := fun k hk => by
    funext i
    have hW : ¬ IsW d k := by unfold IsW; omega
    have hmat : aMat c.B d T k = ⟨k + 1, by omega⟩ := by
      unfold aMat
      simp only [hW, ↓reduceIte]
      exact Fin.ext (by simp; omega)
    have htr : aTr d k = false := by unfold aTr; simp; omega
    have hphi : ∀ u z : ℕ → ℝ, phiRow c k u z = 1 := fun u z => by
      unfold phiRow
      simp only [show ¬ (d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 0) by omega,
        show ¬ (d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 2) by omega, ↓reduceIte]
    rw [aA_col c T Ws (by omega) i]
    simp only [htr, Bool.false_eq_true, ↓reduceIte, hmat, hphi, gaussianColumn]
  simp only [init, networkStateD, blockNetworkD, Net.mk.injEq, and_true, true_and]
  exact ⟨funext fun i => funext fun j => congrFun (hcol j j.isLt.le) i, funext fun i => congrFun (hcol d le_rfl) i⟩

section Limit

variable {c T} (hc : Reg c)
  (hRS : RankStableG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c (Fstar c T) (Gstar c T))
    (idealPsi c (Fstar c T) (Gstar c T)) (K c.B d T))
include hc hRS

omit hc hRS in
/-- A program-array limit of an observable of the run from `init` holds for the run from iid N(0, 1) weights. -/
lemma netLawD_of {F : ∀ n, Net n d → ℝ} (hF : ∀ n, Measurable fun θ : (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) ×
      (Fin n → ℝ) => F n (networkStateD θ)) {L : ℝ}
    (h : ToConst (M := K c.B d T + 1) (fun n Ws => F n (init c T Ws)) L) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD d n {θ | ε ≤ |F n (networkStateD θ) - L|}) atTop (𝓝 0) := by
  have hK := o_lt_K c T
  refine netLawD_tendsto (M := K c.B d T + 1) (w₀ := 0) (wv := ⟨d + 1, hK⟩) (wU := fun j => ⟨j + 1, by omega⟩)
    (fun j j' h => Fin.ext (by simpa using h)) (fun j h => by simp [Fin.ext_iff] at h)
    (fun j h => by simp [Fin.ext_iff] at h; omega) (by simp [Fin.ext_iff]) (fun n θ => F n (networkStateD θ)) hF ?_
  simpa only [init_eq, ToConst, InProb.ToZero] using h

/-- **iid network law: the executed output on every training input after t ≤ T batch Adam steps converges in
    probability** to E[v*_t act(h2*_(t,b))]. -/
theorem adam_batch_out_netLaw {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) : ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => netLawD d n {θ | ε ≤ |BatchLimit.netOut c.act (run c (networkStateD θ) t).W
        (run c (networkStateD θ) t).U (run c (networkStateD θ) t).v (c.xs b)
      - ∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t b)
          ∂(stdPi (K c.B d T))|}) atTop (𝓝 0) := by
  refine netLawD_of (F := fun n S => BatchLimit.netOut c.act (run c S t).W (run c S t).U (run c S t).v (c.xs b))
    (fun n => ?_) (adam_out_limit hc hRS ht hb)
  have hl : ∀ b < c.B, Measurable (c.dl b) := fun b hb => (Lip.continuous (hc.dl b hb)).measurable
  have ha := (Lip.continuous hc.act).measurable
  obtain ⟨hU, hW, hv, -⟩ := measurable_run ha (Lip.continuous hc.dact).measurable hl (n := n) t
  simp only [BatchLimit.netOut, BatchLimit.netH2, BatchLimit.netH1, Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
  fun_prop

/-- **iid network law: every degree-1 pseudo-Lipschitz average of the trained quantities converges in
    probability** (h1, act(h1), h2, v, δh2 on every training input after t ≤ T steps, from iid N(0, 1) weights). -/
theorem adam_batch_avg_netLaw {D : ℕ} (sel : Fin D → Fin 5 × ℕ × ℕ) (hsel : ∀ e, (sel e).2.1 ≤ T)
    (hselB : ∀ e, (sel e).2.2 < c.B) {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD d n {θ | ε ≤ |(∑ i, f fun e =>
        netQState c (run c (networkStateD θ) (sel e).2.1) (sel e).1 (sel e).2.2 i) / n
      - ∫ ξ, f (fun e => trainQ c (sel e).1 (sel e).2.1 (sel e).2.2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K c.B d T))|}) atTop (𝓝 0) := by
  refine netLawD_of
    (F := fun n S => (∑ i, f fun e => netQState c (run c S (sel e).2.1) (sel e).1 (sel e).2.2 i) / n)
    (fun n => ?_) (adam_net_avg_limit hc hRS sel hsel hselB hf)
  have hl : ∀ b < c.B, Measurable (c.dl b) := fun b hb => (Lip.continuous (hc.dl b hb)).measurable
  have ha := (Lip.continuous hc.act).measurable
  have hd := (Lip.continuous hc.dact).measurable
  refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
  refine hf.continuous.measurable.comp (measurable_pi_iff.2 fun e => ?_)
  obtain ⟨hU, hW, hv, -⟩ := measurable_run ha hd hl (n := n) (sel e).2.1
  have hle := hl _ (hselB e)
  generalize (sel e).1 = k
  fin_cases k <;>
    simp only [netQState, BatchLimit.netDelta2, BatchLimit.netOut, BatchLimit.netH2, BatchLimit.netH1, Ops.linear,
      Ops.dot, Ops.sumFin_eq_sum] <;> fun_prop

end Limit

end TensorEngine.Programs.AdamBatch
