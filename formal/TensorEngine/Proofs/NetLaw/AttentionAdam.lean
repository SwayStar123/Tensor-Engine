/- The iid network law for T executed μP Adam steps of softmax attention (`AttentionAdam`): the limits of
   `AttentionAdam.Prog.limits` and `net_avg_limit` hold when W_Q, W_K, W_V, W_O, the embedding U and the readout v
   have iid N(0, 1) entries (`GenX.attnLawD`) and zero Adam moments, not only when read from the program's arrays:
   the executed run is the run from the standard read-off (`exRun_eq`: the embedding columns and v_0 are the
   program's Gaussian columns), the run is measurable (`measurable_run`), and `GenX.attnLawD_tendsto` transports. -/
import TensorEngine.Proofs.AttentionAdam.Limit
import TensorEngine.Proofs.NetLaw.AttnLaw

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX Limits InProb AttnNet Ops

variable {S d : ℕ}

/-- The network weights of an attention weight tuple. -/
def attnNet {n : ℕ} (θ : AttnW d n) : NW n := ⟨θ.1, θ.2.1, θ.2.2.1, θ.2.2.2.2.1, θ.2.2.2.2.2⟩

/-- The tokens H_p = Σ_c x_pc u_c of the embedding U. -/
def attnTok (x : Fin S → Fin d → ℝ) {n : ℕ} (θ : AttnW d n) : Fin S → Fin n → ℝ :=
  fun p i => ∑ a, x p a * θ.2.2.2.1 i a

/-- The μP Adam run (`Prog.lrv`, `Prog.epsv`) from the weights θ with zero moments. -/
def netRun (c : Cfg S d) {n : ℕ} (θ : AttnW d n) (t : ℕ) : State n :=
  run c.adam (lrv c n) (epsv c n) c.dl (attnTok c.x θ) (attnNet θ) t

/-! ### The program's arrays are the standard read-off -/

lemma d_lt_K (T : ℕ) : d + 4 < K S d T + 4 := by
  have h : d + 1 ≤ K S d T := by
    unfold K base R
    nlinarith
  omega

section ReadOff

variable (c : Cfg S d) (T : ℕ) {n : ℕ} (Ws : Idx (K S d T + 4) n → ℝ)

/-- A G-var of a slot read with input 1 by its own matrix is that block's Gaussian column. -/
lemma aA_own {s : Slot S d} (hs : idx s < K S d T) (htr : aTr S d (idx s) = false) (hφ : ∀ u z, phiSlot c s u z = 1)
    (hmat : aMat S d T (idx s) = ⟨idx s + 4, by omega⟩) (i : Fin n) :
    aA c T Ws i (idx s) = gaussianColumn Ws ⟨idx s + 4, by omega⟩ i := by
  rw [aA_col c T Ws hs i, htr, hmat]
  simp only [Bool.false_eq_true, ↓reduceIte, phiRow_idx, hφ, gaussianColumn]

lemma aA_emb (a : Fin d) (i : Fin n) :
    aA c T Ws i (idx (.emb a : Slot S d))
      = gaussianColumn Ws ⟨a + 4, by have := d_lt_K (S := S) (d := d) T; omega⟩ i := by
  have hi : idx (.emb a : Slot S d) = a := by simp [idx, base, Slot.major, Slot.minor]
  have hs : idx (.emb a : Slot S d) < K S d T := idx_lt_K T (by simp [Slot.major])
  rw [aA_own c T Ws hs (by simp only [aTr, dec_idx]) (fun _ _ => rfl)
    (by simp only [aMat, dec_idx]; exact Fin.ext (min_eq_left (by omega)))]
  simp only [hi]

lemma aA_rd (i : Fin n) :
    aA c T Ws i (idx (.rd : Slot S d)) = gaussianColumn Ws ⟨d + 4, d_lt_K T⟩ i := by
  have hi : idx (.rd : Slot S d) = d := by simp [idx, base, Slot.major, Slot.minor]
  have hs : idx (.rd : Slot S d) < K S d T := idx_lt_K T (by simp [Slot.major])
  rw [aA_own c T Ws hs (by simp only [aTr, dec_idx]) (fun _ _ => rfl)
    (by simp only [aMat, dec_idx]; exact Fin.ext (min_eq_left (by omega)))]
  simp only [hi]

lemma Htok_eq : Htok c T Ws = attnTok c.x (stdAttnD (d_lt_K T) Ws) := by
  funext p i
  simp only [Htok, hR, aA_emb, attnTok, stdAttnD, blockNetworkD]

/-- **The executed run is the run from the standard read-off of the program's array.** -/
lemma exRun_eq (t : ℕ) : exRun c T Ws t = netRun c (stdAttnD (d_lt_K T) Ws) t := by
  have hW : W0 c T Ws = attnNet (stdAttnD (d_lt_K T) Ws) := by
    simp only [W0, attnNet, stdAttnD, blockNetworkD, aA_rd]
  rw [exRun, netRun, Htok_eq, hW]

end ReadOff

/-- A measurable matrix state: its weight and both moments. -/
def MeasMS {α : Type*} [MeasurableSpace α] {m k : ℕ} (M : α → MatrixState m k) : Prop :=
  Measurable (fun x => (M x).weight) ∧ Measurable (fun x => (M x).first) ∧ Measurable (fun x => (M x).second)

/-- A matrix Adam step on a measurable gradient keeps the state measurable. -/
lemma MeasMS.step {α : Type*} [MeasurableSpace α] {m k : ℕ} {M : α → MatrixState m k} (hM : MeasMS M)
    (a : AdamMlp.Cfg) (lr : ℝ) (s : ℕ) {g : α → Fin m → Fin k → ℝ} (hg : Measurable g) :
    MeasMS fun x => matrixStep a lr s (g x) (M x) := by
  obtain ⟨hw, h1, h2⟩ := hM
  have hs : Measurable Real.sqrt := Real.continuous_sqrt.measurable
  simp only [MeasMS, matrixStep, Training.adamUpd]
  refine ⟨?_, ?_, ?_⟩ <;> fun_prop

lemma measurable_attnTok (x : Fin S → Fin d → ℝ) (n : ℕ) : Measurable fun θ : AttnW d n => attnTok x θ := by
  unfold attnTok
  fun_prop

/-- Every matrix of the run is measurable in the initial weights. -/
lemma measurable_run (c : Cfg S d) (hdl : ∀ p, Measurable (c.dl p)) (n t : ℕ) :
    MeasMS (fun θ : AttnW d n => (netRun c θ t).WQ) ∧ MeasMS (fun θ : AttnW d n => (netRun c θ t).WK) ∧
      MeasMS (fun θ : AttnW d n => (netRun c θ t).WV) ∧ MeasMS (fun θ : AttnW d n => (netRun c θ t).WO) ∧
      MeasMS (fun θ : AttnW d n => (netRun c θ t).v) := by
  induction t with
  | zero =>
    simp only [MeasMS, netRun, run, init, matrixInit, attnNet]
    refine ⟨⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩⟩ <;> fun_prop
  | succ t ih =>
    obtain ⟨hQ, hK, hV, hO, hv⟩ := ih
    have hvw : Measurable fun θ : AttnW d n => (netRun c θ t).weights.v :=
      measurable_pi_iff.2 fun i => (measurable_pi_apply 0).comp ((measurable_pi_apply i).comp hv.1)
    obtain ⟨gQ, gK, gV, gO, gv⟩ := measurable_grads (W := fun θ => (netRun c θ t).weights) hQ.1 hK.1 hV.1 hO.1 hvw
      (measurable_attnTok c.x n) hdl
    have gv' : Measurable fun θ : AttnW d n => fun (i : Fin n) (_ : Fin 1) => AttnNet.gv c.dl (netRun c θ t).weights
        (attnTok c.x θ) i :=
      measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun _ => (measurable_pi_apply i).comp gv
    exact ⟨hQ.step _ _ _ gQ, hK.step _ _ _ gK, hV.step _ _ _ gV, hO.step _ _ _ gO, hv.step _ _ _ gv'⟩

lemma measurable_weights (c : Cfg S d) (hdl : ∀ p, Measurable (c.dl p)) (n t : ℕ) :
    (Measurable fun θ : AttnW d n => (netRun c θ t).weights.WQ) ∧
      (Measurable fun θ : AttnW d n => (netRun c θ t).weights.WK) ∧
      (Measurable fun θ : AttnW d n => (netRun c θ t).weights.WV) ∧
      (Measurable fun θ : AttnW d n => (netRun c θ t).weights.WO) ∧
      Measurable fun θ : AttnW d n => (netRun c θ t).weights.v := by
  obtain ⟨hQ, hK, hV, hO, hv⟩ := measurable_run c hdl n t
  exact ⟨hQ.1, hK.1, hV.1, hO.1,
    measurable_pi_iff.2 fun i => (measurable_pi_apply 0).comp ((measurable_pi_apply i).comp hv.1)⟩

/-! ### The limits under the iid network law -/

section Limit

variable {c : Cfg S d} {T : ℕ} (hc : Reg c)
include hc

omit hc in
/-- A program-array limit of an observable of the network after t steps holds under the iid network law. -/
lemma netLaw_run {t : ℕ} {F : ∀ n, NW n → (Fin S → Fin n → ℝ) → ℝ}
    (hF : ∀ n, Measurable fun θ : AttnW d n => F n (netRun c θ t).weights (attnTok c.x θ)) {L : ℝ}
    (h : ToConst (M := K S d T + 4) (fun n Ws => F n (exRun c T Ws t).weights (Htok c T Ws)) L) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => attnLawD d n
      {θ | ε ≤ |F n (netRun c θ t).weights (attnTok c.x θ) - L|}) atTop (𝓝 0) := by
  refine attnLawD_tendsto (d_lt_K (S := S) T) (fun n θ => F n (netRun c θ t).weights (attnTok c.x θ)) hF ?_
  simp only [exRun_eq, Htok_eq] at h
  exact h

lemma measurable_dl (p : Fin S) : Measurable (c.dl p) := (Lip.continuous (hc.dl p)).measurable

/-- **iid network law: the attention Adam limit.** The outputs, scores and attention weights after t ≤ T steps and
    attendBackP for t < T of the run from iid N(0, 1) weights converge in probability to their limits. -/
theorem limits_netLaw (t : ℕ) (ht : t ≤ T) :
    (∀ p, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => attnLawD d n {θ | ε ≤ |nF (netRun c θ t).weights (attnTok c.x θ) p
      - momLim c T (.fm t p)|}) atTop (𝓝 0)) ∧
    (∀ p q, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => attnLawD d n {θ | ε ≤ |nSc (netRun c θ t).weights
      (attnTok c.x θ) p q - momLim c T (.sc t p q)|}) atTop (𝓝 0)) ∧
    (∀ p q, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => attnLawD d n {θ | ε ≤ |nP (netRun c θ t).weights (attnTok c.x θ) p q
      - causalSoftmaxRow p (fun k => momLim c T (.sc t p k)) q|}) atTop (𝓝 0)) ∧
    (t < T → ∀ p q, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => attnLawD d n {θ | ε ≤ |bPm c.dl (netRun c θ t).weights
      (attnTok c.x θ) p q - momLim c T (.dp t p q)|}) atTop (𝓝 0)) := by
  have hdl := measurable_dl hc
  have hm : ∀ n, _ := fun n => measurable_weights c hdl n t
  have hH := measurable_attnTok c.x
  obtain ⟨hF, hS, hP, hB⟩ := limits hc t ht
  refine ⟨fun p => netLaw_run (F := fun n W H => nF W H p) (fun n => ?_) (hF p),
    fun p q => netLaw_run (F := fun n W H => nSc W H p q) (fun n => ?_) (hS p q),
    fun p q => netLaw_run (F := fun n W H => nP W H p q) (fun n => ?_) (hP p q),
    fun h p q => netLaw_run (F := fun n W H => bPm c.dl W H p q) (fun n => ?_) (hB h p q)⟩
  · obtain ⟨hQ, hK, hV, hO, hv⟩ := hm n
    exact (measurable_pi_apply p).comp (measurable_nF hQ hK hV hO hv (hH n))
  · obtain ⟨hQ, hK, -, -, -⟩ := hm n
    exact (measurable_pi_apply q).comp ((measurable_pi_apply p).comp (measurable_nSc hQ hK (hH n)))
  · obtain ⟨hQ, hK, -, -, -⟩ := hm n
    exact (measurable_pi_apply q).comp ((measurable_pi_apply p).comp (measurable_nP hQ hK (hH n)))
  · obtain ⟨hQ, hK, hV, hO, hv⟩ := hm n
    exact (measurable_pi_apply q).comp ((measurable_pi_apply p).comp (measurable_bPm hQ hK hV hO hv (hH n) hdl))

/-- **iid network law: the row averages.** Every degree-1 pseudo-Lipschitz average of the fields (`fldW`) of the
    run from iid N(0, 1) weights converges in probability to its expectation over the limit rows. -/
theorem avg_netLaw {D : ℕ} (sel : Fin D → Fld × ℕ × Fin S) (hsel : ∀ k, (sel k).1.InRange T (sel k).2.1)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => attnLawD d n {θ | ε ≤ |(∑ i, f fun k =>
        fldW c (netRun c θ (sel k).2.1).weights (attnTok c.x θ) (sel k).1 (sel k).2.2 i) / n
      - ∫ ξ, f (fun k => fldR c (sel k).1 (sel k).2.1 (sel k).2.2 (uStar c T (Ostar c T) ξ)
        (zStar c T (Ostar c T) ξ)) ∂(stdPi (K S d T))|}) atTop (𝓝 0) := by
  have hdl := measurable_dl hc
  refine attnLawD_tendsto (d_lt_K (S := S) T) (fun n θ => (∑ i, f fun k =>
      fldW c (netRun c θ (sel k).2.1).weights (attnTok c.x θ) (sel k).1 (sel k).2.2 i) / n) (fun n => ?_)
    (by
      have h := net_avg_limit hc sel hsel hf
      simp only [netFld, exRun_eq, Htok_eq] at h
      exact h)
  refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
  refine hf.continuous.measurable.comp (measurable_pi_iff.2 fun k => ?_)
  obtain ⟨hQ, hK, hV, hO, hv⟩ := measurable_weights c hdl n (sel k).2.1
  exact (measurable_pi_apply i).comp ((measurable_pi_apply _).comp
    (measurable_fldW hQ hK hV hO hv (measurable_attnTok c.x n) hdl _))

end Limit

end TensorEngine.Programs.AttentionAdam.Prog
