/- The iid network law for T executed μP Adam steps on a batch (`AdamBatch`): the limits of `adam_batch_limit` hold
   when U (n × d), W (n × n), v (n) have iid N(0, 1) entries and zero Adam moments (`netLawD`, `networkStateD`), not
   only when read from the program's arrays (`init`): `init` is the network read from blocks 0, 1, ..., d + 1
   (`init_eq`), the run is measurable (`measurable_run`), and `GenX.netLawD_tendsto_std` transports. -/
import TensorEngine.Proofs.AdamBatch.NetLimit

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
    init c T Ws = networkStateD (stdNetworkD (o_lt_K c T) Ws) := by
  simp only [init, networkStateD, stdNetworkD, blockNetworkD, Net.mk.injEq, and_true]
  exact ⟨funext fun i => funext fun j => rfl, rfl, funext fun i => rfl⟩

section Limit

variable {c T}

/-- An observable of the network read from the program arrays is measurable in the arrays. -/
lemma measurable_init_obs {F : ∀ n, Net n d → ℝ} (hF : ∀ n, Measurable fun θ : (Fin n → Fin d → ℝ) ×
    (Fin n → Fin n → ℝ) × (Fin n → ℝ) => F n (networkStateD θ)) (n : ℕ) :
    Measurable fun Ws : Idx (K c.B d T + 1) n → ℝ => F n (init c T Ws) := by
  simp only [init_eq]
  exact (hF n).comp (measurable_blockNetworkD _ _ _)

/-- A program-array limit of an observable of the run from `init` holds for the run from iid N(0, 1) weights. -/
lemma netLawD_of {F : ∀ n, Net n d → ℝ} (hF : ∀ n, Measurable fun θ : (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) ×
      (Fin n → ℝ) => F n (networkStateD θ)) {Lim : ℝ}
    (h : ToConst (M := K c.B d T + 1) (fun n Ws => F n (init c T Ws)) Lim) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD d n {θ | ε ≤ |F n (networkStateD θ) - Lim|}) atTop (𝓝 0) := by
  refine netLawD_tendsto_std (o_lt_K c T) (fun n θ => F n (networkStateD θ)) hF ?_
  simpa only [init_eq, ToConst, InProb.ToZero] using h

section Gen

variable (ha : Measurable c.act) (hd : Measurable c.dact) (hl : ∀ b < c.B, Measurable (c.dl b))
include ha hd hl

/-- The executed output on a training input after t steps is a measurable function of the initial weights. -/
lemma measurable_netOut (t b : ℕ) :
    Measurable fun θ : (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) =>
      BatchLimit.netOut c.act (run c (networkStateD θ) t).W (run c (networkStateD θ) t).U
        (run c (networkStateD θ) t).v (c.xs b) := by
  obtain ⟨hU, hW, hv, -⟩ := measurable_run ha hd hl (n := n) t
  simp only [BatchLimit.netOut, BatchLimit.netH2, BatchLimit.netH1, Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
  fun_prop

/-- **iid network law from the program-array limit**: the executed output on a training input after t batch Adam
    steps converges in probability to the limit Lim of the output of the run from the program arrays. -/
theorem adam_batch_out_netLaw_of {t b : ℕ} {Lim : ℝ}
    (h : ToConst (M := K c.B d T + 1) (fun _ Ws => BatchLimit.netOut c.act (run c (init c T Ws) t).W
        (run c (init c T Ws) t).U (run c (init c T Ws) t).v (c.xs b)) Lim) : ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => netLawD d n {θ | ε ≤ |BatchLimit.netOut c.act (run c (networkStateD θ) t).W
        (run c (networkStateD θ) t).U (run c (networkStateD θ) t).v (c.xs b) - Lim|}) atTop (𝓝 0) :=
  netLawD_of (F := fun _ S => BatchLimit.netOut c.act (run c S t).W (run c S t).U (run c S t).v (c.xs b))
    (fun _ => measurable_netOut ha hd hl t b) h

/-- A degree-1 pseudo-Lipschitz average of the trained quantities is a measurable function of the initial
    weights. -/
lemma measurable_netAvg {D : ℕ} (sel : Fin D → Fin 5 × ℕ × ℕ) (hselB : ∀ e, (sel e).2.2 < c.B)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    Measurable fun θ : (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) =>
      (∑ i, f fun e => netQState c (run c (networkStateD θ) (sel e).2.1) (sel e).1 (sel e).2.2 i) / n := by
  refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
  refine hf.continuous.measurable.comp (measurable_pi_iff.2 fun e => ?_)
  obtain ⟨hU, hW, hv, -⟩ := measurable_run ha hd hl (n := n) (sel e).2.1
  have hle := hl _ (hselB e)
  generalize (sel e).1 = k
  fin_cases k <;>
    simp only [netQState, BatchLimit.netDelta2, BatchLimit.netOut, BatchLimit.netH2, BatchLimit.netH1, Ops.linear,
      Ops.dot, Ops.sumFin_eq_sum] <;> fun_prop

/-- **iid network law from the program-array limit**: a degree-1 pseudo-Lipschitz average of the trained quantities
    converges in probability to the limit Lim of the average from the program arrays. -/
theorem adam_batch_avg_netLaw_of {D : ℕ} (sel : Fin D → Fin 5 × ℕ × ℕ) (hselB : ∀ e, (sel e).2.2 < c.B)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) {Lim : ℝ}
    (h : ToConst (M := K c.B d T + 1)
      (fun n Ws => (∑ i, f fun e => netQ c T Ws (sel e).1 (sel e).2.1 (sel e).2.2 i) / n) Lim) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD d n {θ | ε ≤ |(∑ i, f fun e =>
        netQState c (run c (networkStateD θ) (sel e).2.1) (sel e).1 (sel e).2.2 i) / n - Lim|}) atTop (𝓝 0) :=
  netLawD_of
    (F := fun n S => (∑ i, f fun e => netQState c (run c S (sel e).2.1) (sel e).1 (sel e).2.2 i) / n)
    (fun _ => measurable_netAvg ha hd hl sel hselB hf) h

end Gen

section Smooth

variable (hc : RegA c) (hdb : ∃ B, ∀ x, |c.dact x| ≤ B) (hd : Lip c.dact)
include hc hdb hd

/-- **iid network law: the executed output on every training input after t ≤ T batch Adam steps converges in
    probability** to E[v*_t act(h2*_(t,b))] (act' Lipschitz and bounded). -/
theorem adam_batch_out_netLaw {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) : ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => netLawD d n {θ | ε ≤ |BatchLimit.netOut c.act (run c (networkStateD θ) t).W
        (run c (networkStateD θ) t).U (run c (networkStateD θ) t).v (c.xs b)
      - ∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t b)
          ∂(stdPi (K c.B d T))|}) atTop (𝓝 0) :=
  adam_batch_out_netLaw_of (Lip.continuous hc.act).measurable (Lip.continuous hd).measurable
    (fun b hb => (Lip.continuous (hc.dl b hb)).measurable) (adam_out_limit hc hdb hd ht hb)

/-- **iid network law: every degree-1 pseudo-Lipschitz average of the trained quantities converges in
    probability** (h1, act(h1), h2, v, δh2 on every training input after t ≤ T steps, from iid N(0, 1) weights). -/
theorem adam_batch_avg_netLaw {D : ℕ} (sel : Fin D → Fin 5 × ℕ × ℕ) (hsel : ∀ e, (sel e).2.1 ≤ T)
    (hselB : ∀ e, (sel e).2.2 < c.B) {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD d n {θ | ε ≤ |(∑ i, f fun e =>
        netQState c (run c (networkStateD θ) (sel e).2.1) (sel e).1 (sel e).2.2 i) / n
      - ∫ ξ, f (fun e => trainQ c (sel e).1 (sel e).2.1 (sel e).2.2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K c.B d T))|}) atTop (𝓝 0) :=
  adam_batch_avg_netLaw_of (Lip.continuous hc.act).measurable (Lip.continuous hd).measurable
    (fun b hb => (Lip.continuous (hc.dl b hb)).measurable) sel hselB hf
    (adam_net_avg_limit hc hdb hd sel hsel hselB hf)

end Smooth

end Limit

end TensorEngine.Programs.AdamBatch
