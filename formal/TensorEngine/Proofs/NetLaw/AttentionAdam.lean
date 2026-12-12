/- The iid network law for T executed μP Adam steps of softmax attention (`AttentionAdam`): the limits of
   `AttentionAdam.AsNet` hold when W_Q, W_K, W_V, W_O, the embedding U and the readout v have iid N(0, 1) entries
   (`GenX.attnLawD`) and zero Adam moments, not only when read from the net's arrays. The standard read-off (W_Q, W_K,
   W_V, W_O the net's matrix blocks, U's columns and v the net's Gaussian columns) is the reindexing `ι` of the
   `d + 5` blocks of `stdAttnD`, so `toConst_reindex` and `attnLawD_tendsto` transport the limits; the observables are
   measurable in the weights (`Net.measurable_run`). -/
import TensorEngine.Proofs.AdamNet.Meas
import TensorEngine.Proofs.AttentionAdam.NetLimit
import TensorEngine.Proofs.NetLaw.AttnLaw

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.AsNet

open GenX Limits InProb AttnNet Ops AdamNet

variable {S d : ℕ}

/-- The network weights of an attention weight tuple. -/
def attnNet {n : ℕ} (θ : AttnW d n) : NW n := ⟨θ.1, θ.2.1, θ.2.2.1, θ.2.2.2.2.1, θ.2.2.2.2.2⟩

/-- The tokens H_p = Σ_c x_pc u_c of the embedding U. -/
def attnTok (x : Fin S → Fin d → ℝ) {n : ℕ} (θ : AttnW d n) : Fin S → Fin n → ℝ :=
  fun p i => ∑ a, x p a * θ.2.2.2.1 i a

/-- The μP Adam run from the weights θ with zero moments. -/
def netRun (c : Cfg S d) {n : ℕ} (θ : AttnW d n) (t : ℕ) : AttentionAdam.State n :=
  AttentionAdam.run c.adam (lrv c n) (epsv c n) c.dl (attnTok c.x θ) (attnNet θ) t

/-- The IR's matrices and vector inits of the weights θ. -/
def irW {n : ℕ} (θ : AttnW d n) : Mt → Fin n → Fin n → ℝ := ![θ.1, θ.2.1, θ.2.2.1, θ.2.2.2.2.1]

/-- The IR's vector inits of the weights θ. -/
def irg {n : ℕ} (θ : AttnW d n) : Vc d → Fin n → ℝ := Sum.elim (fun a i => θ.2.2.2.1 i a) fun _ => θ.2.2.2.2.2

/-- The run from the weights θ is the net's run (`toIR_run` for the free inits). -/
theorem toIR_netRun (c : Cfg S d) {n : ℕ} (θ : AttnW d n) :
    ∀ t, toIR (fun a i => θ.2.2.2.1 i a) (netRun c θ t) = (net c).run (irW θ) (irg θ) t
  | 0 => by
      refine congrArg₂ AdamNet.State.mk (funext fun k => ?_) (funext fun v => ?_)
      · fin_cases k <;> rfl
      · rcases v with a | u <;> rfl
  | t + 1 => by
      show toIR _ (AttentionAdam.step c.adam (lrv c n) (epsv c n) c.dl (attnTok c.x θ) t (netRun c θ t)) = _
      rw [show attnTok c.x θ = tokU c (fun a i => θ.2.2.2.1 i a) from rfl, toIR_step, toIR_netRun c θ t]
      rfl

lemma netRun_weights (c : Cfg S d) {n : ℕ} (θ : AttnW d n) (t : ℕ) :
    (netRun c θ t).weights = wNW ((net c).run (irW θ) (irg θ) t).W ((net c).run (irW θ) (irg θ) t).w := by
  rw [← toIR_netRun c θ t]
  rfl

lemma netRun_tok (c : Cfg S d) {n : ℕ} (θ : AttnW d n) (t : ℕ) :
    attnTok c.x θ = wTok c ((net c).run (irW θ) (irg θ) t).w := by
  rw [← toIR_netRun c θ t]
  rfl

/-! ### The program's arrays are the standard read-off -/

variable (c : Cfg S d) (T : ℕ)

/-- Block w of the `d + 5` blocks of `stdAttnD`: W_Q, W_K, W_V, W_O, then U's columns, then v, as the net's blocks. -/
def ι (w : Fin (d + 5)) : Fin ((net c).nMat T) :=
  if h : (w : ℕ) < 4 then (net c).matIdx T ⟨w, h⟩
  else if h' : (w : ℕ) < d + 4 then (net c).freshIdx T ((net c).vslot (.inl ⟨w - 4, by omega⟩))
  else (net c).freshIdx T ((net c).vslot rdV)

lemma ι_injective : Function.Injective (ι c T) := by
  intro a b h
  apply Fin.ext
  unfold ι at h
  split_ifs at h with h1 h2 h3 h4 h5 h6 h7 h8 h9 <;> first
    | (have := Net.matIdx_inj h; simp only [Fin.mk.injEq] at this; exact this)
    | exact absurd h (Net.matIdx_ne_freshIdx _ _)
    | exact absurd h.symm (Net.matIdx_ne_freshIdx _ _)
    | (have := Net.freshIdx_vslot_inj h; first
        | (simp only [Sum.inl.injEq, Fin.mk.injEq] at this; omega)
        | exact absurd this (by simp))
    | omega

variable {c T}

/-- The weights read from the net's arrays. -/
def attnOf {n : ℕ} (Ws : Idx ((net c).nMat T) n → ℝ) : AttnW d n :=
  ((net c).W0 T Ws 0, (net c).W0 T Ws 1, (net c).W0 T Ws 2,
    (fun i a => (net c).g0 T Ws (.inl a) i, (net c).W0 T Ws 3, (net c).g0 T Ws rdV))

lemma measurable_attnOf (n : ℕ) : Measurable (attnOf (c := c) (T := T) (n := n)) :=
  (measurable_blk _).prodMk ((measurable_blk _).prodMk ((measurable_blk _).prodMk
    ((measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun a =>
        (measurable_pi_apply i).comp (measurable_gaussianColumn _)).prodMk
      ((measurable_blk _).prodMk (measurable_gaussianColumn _)))))

lemma exec_eq {n : ℕ} (Ws : Idx ((net c).nMat T) n → ℝ) (t : ℕ) : exec c T Ws t = netRun c (attnOf Ws) t := rfl

lemma ι_mat (k : Fin 4) : ι c T ⟨k, by omega⟩ = (net c).matIdx T k := by
  simp [ι]

lemma ι_emb (a : Fin d) : ι c T ⟨a + 4, by omega⟩ = (net c).freshIdx T ((net c).vslot (.inl a)) := by
  have h1 : ¬ ((a : ℕ) + 4 < 4) := by omega
  have h2 : (a : ℕ) + 4 < d + 4 := by omega
  simp only [ι, h1, h2, ↓reduceDIte]
  exact congrArg (fun x => (net c).freshIdx T ((net c).vslot (.inl x))) (Fin.ext (by simp))

lemma ι_rd : ι c T ⟨d + 4, by omega⟩ = (net c).freshIdx T ((net c).vslot rdV) := by
  have h1 : ¬ (d + 4 < 4 ∧ True) ∨ True := Or.inr trivial
  simp [ι]

lemma stdAttnD_ι {n : ℕ} (Ws : Idx ((net c).nMat T) n → ℝ) :
    stdAttnD (d := d) (M := d + 5) (by omega) (fun x : Idx (d + 5) n => Ws (ι c T x.1, x.2.1, x.2.2)) = attnOf Ws := by
  have h0 := ι_mat (c := c) (T := T) 0
  have h1 := ι_mat (c := c) (T := T) 1
  have h2 := ι_mat (c := c) (T := T) 2
  have h3 := ι_mat (c := c) (T := T) 3
  simp only [stdAttnD, attnOf, blockNetworkD, gaussianColumn, Net.W0, Net.g0]
  refine Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ ?_))))
  · funext i j
    exact congrArg (fun b => Ws (b, i, j)) h0
  · funext i j
    exact congrArg (fun b => Ws (b, i, j)) h1
  · funext i j
    exact congrArg (fun b => Ws (b, i, j)) h2
  · funext i a
    simp only [Ops.linear_apply]
    rw [← ι_emb a]
    rfl
  · funext i j
    exact congrArg (fun b => Ws (b, i, j)) h3
  · funext i
    simp only [Ops.linear_apply]
    rw [← ι_rd]
    rfl

/-- **Transport to the iid attention law**: a limit of a measurable observable of the weights read from the net's
    arrays holds under `attnLawD`. -/
lemma netLaw_obs {Φ : ∀ n, AttnW d n → ℝ} (hΦ : ∀ n, Measurable (Φ n)) {L : ℝ}
    (h : ToConst (M := (net c).nMat T) (fun n Ws => Φ n (attnOf Ws)) L) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => attnLawD d n {θ | ε ≤ |Φ n θ - L|}) atTop (𝓝 0) := by
  refine attnLawD_tendsto (M := d + 5) (by omega) Φ hΦ ?_
  have hX := toConst_reindex (ι := ι c T) (ι_injective c T) (X₁ := fun n Ws => Φ n (stdAttnD (by omega) Ws))
    (X₂ := fun n Ws => Φ n (attnOf Ws)) (L := L) (fun n Ws => by rw [stdAttnD_ι])
    (fun n => (hΦ n).comp (measurable_attnOf n)) h
  exact hX

/-! ### Measurability in the weights -/

lemma measurable_irW (n : ℕ) (k : Mt) (i j : Fin n) : Measurable fun θ : AttnW d n => irW θ k i j := by
  fin_cases k <;> simp only [irW] <;> fun_prop

lemma measurable_irg (n : ℕ) (v : Vc d) (i : Fin n) : Measurable fun θ : AttnW d n => irg θ v i := by
  rcases v with a | u <;> simp only [irg, Sum.elim_inl, Sum.elim_inr] <;> fun_prop

section Meas

variable (hc : Reg c) (n t : ℕ)
include hc

lemma measurable_runMom (a : Tg S) :
    Measurable fun θ : AttnW d n =>
      (net c).momW ((net c).run (irW θ) (irg θ) t).W ((net c).run (irW θ) (irg θ) t).w a := by
  have hM := Net.measurable_run (net_reg hc).pw (measurable_irW n) (measurable_irg n) t
  exact Net.measurable_momW (net_reg hc).pw.ins hM.W hM.w a

lemma measurable_runRow {e : RE (Tg S) (Vc d)} (he : e.Reg (net c).Bdd) (i : Fin n) :
    Measurable fun θ : AttnW d n =>
      (net c).reW ((net c).run (irW θ) (irg θ) t).W ((net c).run (irW θ) (irg θ) t).w e i := by
  have hM := Net.measurable_run (net_reg hc).pw (measurable_irW n) (measurable_irg n) t
  exact Net.measurable_reW (net_reg hc).pw.ins hM.W hM.w he.pw i

end Meas

/-! ### The limits under the iid network law -/

section Limit

variable (hc : Reg c)
include hc

/-- **iid network law: the attention Adam limit.** The outputs, scores, attention weights and attendBackP after
    t ≤ T steps of the run from iid N(0, 1) weights converge in probability to their limits. -/
theorem limits_netLaw (t : ℕ) (ht : t ≤ T) :
    (∀ p, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => attnLawD d n {θ | ε ≤ |nF (netRun c θ t).weights (attnTok c.x θ) p
      - momLim c T t (.f p)|}) atTop (𝓝 0)) ∧
    (∀ p q, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => attnLawD d n {θ | ε ≤ |nSc (netRun c θ t).weights
      (attnTok c.x θ) p q - momLim c T t (.s p q)|}) atTop (𝓝 0)) ∧
    (∀ p q, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => attnLawD d n {θ | ε ≤ |nP (netRun c θ t).weights (attnTok c.x θ) p q
      - causalSoftmaxRow p (fun k => momLim c T t (.s p k)) q|}) atTop (𝓝 0)) ∧
    (∀ p q, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => attnLawD d n {θ | ε ≤ |bPm c.dl (netRun c θ t).weights
      (attnTok c.x θ) p q - momLim c T t (.dp p q)|}) atTop (𝓝 0)) := by
  obtain ⟨hF, hS, hP, hB⟩ := limits (T := T) hc ht
  have hm : ∀ (a : Tg S) n, Measurable fun θ : AttnW d n =>
      (net c).momW ((net c).run (irW θ) (irg θ) t).W ((net c).run (irW θ) (irg θ) t).w a :=
    fun a n => measurable_runMom hc n t a
  refine ⟨fun p => netLaw_obs (Φ := fun n θ => nF (netRun c θ t).weights (attnTok c.x θ) p) (fun n => ?_) (hF p),
    fun p q => netLaw_obs (Φ := fun n θ => nSc (netRun c θ t).weights (attnTok c.x θ) p q) (fun n => ?_) (hS p q),
    fun p q => netLaw_obs (Φ := fun n θ => nP (netRun c θ t).weights (attnTok c.x θ) p q) (fun n => ?_) (hP p q),
    fun p q => netLaw_obs (Φ := fun n θ => bPm c.dl (netRun c θ t).weights (attnTok c.x θ) p q) (fun n => ?_)
      (hB p q)⟩
  · simpa only [netRun_weights, ← netRun_tok c _ t, momW_f] using hm (.f p) n
  · simpa only [netRun_weights, ← netRun_tok c _ t, momW_s] using hm (.s p q) n
  · have hs : Measurable fun θ : AttnW d n => fun j => nSc (netRun c θ t).weights (attnTok c.x θ) p j :=
      measurable_pi_iff.2 fun j => by simpa only [netRun_weights, ← netRun_tok c _ t, momW_s] using hm (.s p j) n
    exact (softmaxRow_pl p q).continuous.measurable.comp hs
  · simpa only [netRun_weights, ← netRun_tok c _ t, momW_dp] using hm (.dp p q) n

/-- **iid network law: field averages.** Every degree-1 pseudo-Lipschitz average of the fields after t ≤ T steps
    converges in probability to its expectation over the net's limit rows. -/
theorem avg_netLaw {D : ℕ} (sel : Fin D → Fld × ℕ × Fin S) (hsel : ∀ k, (sel k).2.1 ≤ T) {f : (Fin D → ℝ) → ℝ}
    {L : ℝ} (hf : PseudoLipschitz f L 1) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n => attnLawD d n {θ | ε ≤ |(∑ i, f fun k => fldW c (netRun c θ (sel k).2.1).weights
      (attnTok c.x θ) (sel k).1 (sel k).2.2 i) / n - fldLim c T sel f|}) atTop (𝓝 0) := by
  refine netLaw_obs (Φ := fun n θ => (∑ i, f fun k => fldW c (netRun c θ (sel k).2.1).weights
      (attnTok c.x θ) (sel k).1 (sel k).2.2 i) / n) (fun n => ?_) (avg_limit hc sel hsel hf) ε hε
  refine (Finset.measurable_sum _ fun i _ => (hf.continuous.measurable.comp (measurable_pi_iff.2 fun k => ?_))).div_const _
  simp only [netRun_weights, netRun_tok c _ (sel k).2.1, fldW_eq]
  exact measurable_runRow hc n (sel k).2.1 (fldRE_reg _ _) i

end Limit

end TensorEngine.Programs.AttentionAdam.AsNet
