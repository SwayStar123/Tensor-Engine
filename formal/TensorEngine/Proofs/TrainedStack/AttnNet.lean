/- The attention sublayers of the trained [attention, MLP] stack as layers along the width ray (`PNAttn`): block l's norm
   gain, its W_q, W_k, W_v, W_o (n × n `LinLayer`s: init matrix, grown part and step), QK-norm (optional: its ε and two
   gain vectors over the head dimension), the score multiplier κ(N) and a layout of H fixed heads. Each sublayer goes
   from the init (every gain 1) to init + grown part + step. From the layers' gains on the operator-norm event (`AGs`)
   every attention sublayer at a width is within ONE set of envelopes built from bounds of the gains (`attnEnv_ags`);
   AdamW's executed histories with the engine's scales give the gains (`ags_of_adamw`). -/
import TensorEngine.Proofs.TrainedStack.AttnQK
import TensorEngine.Proofs.TrainedStack.AdamW

set_option linter.unusedSectionVars false

open MeasureTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

variable {Ω : ℝ → Type}

/-- The attention layers of the stack; `qk` is QK-norm's ε (none: plain attention). -/
structure PNAttn (Ω : ℝ → Type) (n : ℝ → ℕ) (H : ℕ) (D : ℝ → ℕ) where
  Wq : ℕ → LinLayer Ω n n
  Wk : ℕ → LinLayer Ω n n
  Wv : ℕ → LinLayer Ω n n
  Wo : ℕ → LinLayer Ω n n
  gn : ℕ → GainVec Ω n
  gq : ℕ → GainVec Ω D
  gk : ℕ → GainVec Ω D
  qk : Option ℝ
  κ : ℝ → ℝ
  e : ∀ N, Fin (n N) ≃ Fin H × Fin (D N)

/-- A trained gain: 1 plus the grown part and the step. -/
def gain1 {m : ℝ → ℕ} (g : GainVec Ω m) (N : ℝ) (ω : Ω N) : Fin (m N) → ℝ := fun a => 1 + g.G N ω a + g.Δ N ω a

/-- A layer's trained matrix: init + grown part + step. -/
def trained {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (N : ℝ) (ω : Ω N) : Fin (m N) → Fin (nn N) → ℝ :=
  fun a b => L.W0' N ω a b + L.G N ω a b + L.ΔW N ω a b

namespace PNAttn

variable {n D : ℝ → ℕ} {H : ℕ} (Ma : PNAttn Ω n H D)

/-- The score feature map at QK-norm's gain γ (the identity for plain attention). -/
noncomputable def feat (N : ℝ) (γ : Fin (D N) → ℝ) : (Fin (n N) → ℝ) → Fin (n N) → ℝ :=
  match Ma.qk with
  | none => id
  | some ε => qkNorm (Ma.e N) ε γ

/-- Block l's base point (the init). -/
noncomputable def par0 (N : ℝ) (ω : Ω N) (l : ℕ) : AttnPar (n N) :=
  ⟨fun _ => 1, (Ma.Wq l).W0' N ω, (Ma.Wk l).W0' N ω, (Ma.Wv l).W0' N ω, (Ma.Wo l).W0' N ω, Ma.feat N fun _ => 1,
    Ma.feat N fun _ => 1⟩

/-- Block l's trained point. -/
noncomputable def par1 (N : ℝ) (ω : Ω N) (l : ℕ) : AttnPar (n N) :=
  ⟨gain1 (Ma.gn l) N ω, trained (Ma.Wq l) N ω, trained (Ma.Wk l) N ω, trained (Ma.Wv l) N ω, trained (Ma.Wo l) N ω,
    Ma.feat N (gain1 (Ma.gq l) N ω), Ma.feat N (gain1 (Ma.gk l) N ω)⟩

/-- Block l's configuration: the norm's ε, the score multiplier and the layers' multipliers. -/
def cfg (eps N : ℝ) (l : ℕ) : AttnCfg := ⟨eps, Ma.κ N, (Ma.Wq l).kf N, (Ma.Wk l).kf N, (Ma.Wv l).kf N, (Ma.Wo l).kf N⟩

/-- Block l's attention sublayer on T tokens. -/
noncomputable def sub (eps : ℝ) (T : ℕ) (N : ℝ) (ω : Ω N) (l : ℕ) : Sub T (n N) :=
  attnSub (Ma.cfg eps N l) (Ma.e N) (Ma.par0 N ω l) (Ma.par1 N ω l)

/-- The feature maps' constants with QK-norm's gains within 1 + b and their steps within b. -/
noncomputable def featρ (b : ℝ) : ℝ :=
  match Ma.qk with
  | none => 1
  | some ε => (1 + b) / Real.sqrt ε

noncomputable def featμ (b : ℝ) : ℝ :=
  match Ma.qk with
  | none => 0
  | some ε => b / Real.sqrt ε

theorem featG_feat (hqk : ∀ ε, Ma.qk = some ε → 0 < ε) (N : ℝ) {γ : Fin (D N) → ℝ} {b : ℝ}
    (hγ : ∀ o, |γ o| ≤ 1 + b) : FeatG (n N) (Ma.feat N γ) (Ma.featρ b) := by
  cases h : Ma.qk with
  | none => simp only [feat, featρ, h]; exact featG_id
  | some ε => simp only [feat, featρ, h]; exact featG_qkNorm (Ma.e N) (hqk ε h) hγ

theorem featS_feat (hqk : ∀ ε, Ma.qk = some ε → 0 < ε) (N : ℝ) {γ γ' : Fin (D N) → ℝ} {b : ℝ}
    (hγ : ∀ o, |γ' o - γ o| ≤ b) : FeatS (n N) (Ma.feat N γ) (Ma.feat N γ') (Ma.featμ b) := by
  cases h : Ma.qk with
  | none => simp only [feat, featμ, h]; exact featS_id
  | some ε => simp only [feat, featμ, h]; exact featS_qkNorm (Ma.e N) (hqk ε h) hγ

/-- The envelope constants from bounds Cg, Cs, Ct of the matrices' gains and Cb of the gain vectors' changes. -/
noncomputable def envK (Cg Cs Ct Cb : ℝ) : AttnConst :=
  ⟨1 + Cb, Real.sqrt (3 * (Cg + Cs + Ct)), Real.sqrt (3 * (Cg + Cs + Ct)), Real.sqrt (3 * (Cg + Cs + Ct)),
    Real.sqrt (3 * (Cg + Cs + Ct)), Ma.featρ Cb, Cb, Real.sqrt (2 * (Cs + Ct)), Real.sqrt (2 * (Cs + Ct)),
    Real.sqrt (2 * (Cs + Ct)), Real.sqrt (2 * (Cs + Ct)), Ma.featμ Cb⟩

end PNAttn

/-! ### the envelopes from the layers' gains -/

theorem linear_add3 {m nn : ℕ} (k : ℝ) (W0 G ΔW : Fin m → Fin nn → ℝ) (x : Fin nn → ℝ) :
    Ops.linear k (fun a b => W0 a b + G a b + ΔW a b) x
      = fun a => Ops.linear k W0 x a + Ops.linear k G x a + Ops.linear k ΔW x a := by
  funext a; simp only [Ops.linear_apply, add_mul, Finset.sum_add_distrib]

/-- A layer's gains bound the squared gains of its init matrix, its trained matrix and their difference. -/
theorem opG_gains {m nn : ℕ} {k : ℝ} {W0 G ΔW : Fin m → Fin nn → ℝ} {g s t : ℝ} (h : Gains k W0 G ΔW g s t)
    {Cg Cs Ct : ℝ} (hg : g ≤ Cg) (hs : s ≤ Cs) (ht : t ≤ Ct) :
    OpG k W0 (Real.sqrt (3 * (Cg + Cs + Ct))) ∧
      OpG k (fun a b => W0 a b + G a b + ΔW a b) (Real.sqrt (3 * (Cg + Cs + Ct))) ∧
      OpG k (fun a b => (W0 a b + G a b + ΔW a b) - W0 a b) (Real.sqrt (2 * (Cs + Ct))) := by
  have h0 := h.n0
  have h1 := h.ns
  have h2 := h.nt
  have eA : Real.sqrt (3 * (Cg + Cs + Ct)) ^ 2 = 3 * (Cg + Cs + Ct) := Real.sq_sqrt (by linarith)
  have eD : Real.sqrt (2 * (Cs + Ct)) ^ 2 = 2 * (Cs + Ct) := Real.sq_sqrt (by linarith)
  refine ⟨fun x => ?_, fun x => ?_, fun x => ?_⟩
  · rw [eA]
    have := h.g0 x
    have := ms_nonneg nn x
    nlinarith
  · rw [eA, linear_add3]
    have a := ms_add3 m (Ops.linear k W0 x) (Ops.linear k G x) (Ops.linear k ΔW x)
    have := h.g0 x
    have := h.gt x
    have := h.gs x
    have := ms_nonneg nn x
    nlinarith
  · rw [eD]
    have e : (fun a b => (W0 a b + G a b + ΔW a b) - W0 a b) = fun a b => G a b + ΔW a b := by
      funext a b; ring
    have e2 : Ops.linear k (fun a b => G a b + ΔW a b) x = fun a => Ops.linear k G x a + Ops.linear k ΔW x a := by
      funext a; simp only [Ops.linear_apply, add_mul, Finset.sum_add_distrib]
    rw [e, e2]
    have a := ms_add2 m (Ops.linear k G x) (Ops.linear k ΔW x)
    have := h.gt x
    have := h.gs x
    have := ms_nonneg nn x
    nlinarith

theorem gain1_bounds {m : ℝ → ℕ} (g : GainVec Ω m) (N : ℝ) (ω : Ω N) {b : ℝ}
    (hb : ∀ a, |g.G N ω a| + |g.Δ N ω a| ≤ b) : (∀ a, |gain1 g N ω a| ≤ 1 + b) ∧ ∀ a, |gain1 g N ω a - 1| ≤ b := by
  refine ⟨fun a => ?_, fun a => ?_⟩
  · calc |gain1 g N ω a| ≤ |1 + g.G N ω a| + |g.Δ N ω a| := abs_add_le _ _
      _ ≤ |(1 : ℝ)| + |g.G N ω a| + |g.Δ N ω a| := by gcongr; exact abs_add_le _ _
      _ ≤ 1 + b := by rw [abs_one]; linarith [hb a]
  · have e : gain1 g N ω a - 1 = g.G N ω a + g.Δ N ω a := by simp only [gain1]; ring
    rw [e]
    exact (abs_add_le _ _).trans (hb a)

variable {n D : ℝ → ℕ} {H : ℕ}

/-- The attention layers' gains on E: W_q, W_k, W_v, W_o of every block l < L(N) with the gains (gW, sW, tW) at every
    draw of E, the gain vectors' changes (the norm's and QK-norm's) with entries at most bG; along the ray gW = O(1), the
    steps' and grown parts' gains O(N^uS) and bG² = O(N^uG). -/
structure AGs (Ma : PNAttn Ω n H D) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) (uS uG : ℝ) (gW sW tW bG : ℝ → ℝ) : Prop where
  q : ∀ N, ∀ ω ∈ E N, ∀ l < Lb N,
    Gains ((Ma.Wq l).kf N) ((Ma.Wq l).W0' N ω) ((Ma.Wq l).G N ω) ((Ma.Wq l).ΔW N ω) (gW N) (sW N) (tW N)
  k : ∀ N, ∀ ω ∈ E N, ∀ l < Lb N,
    Gains ((Ma.Wk l).kf N) ((Ma.Wk l).W0' N ω) ((Ma.Wk l).G N ω) ((Ma.Wk l).ΔW N ω) (gW N) (sW N) (tW N)
  v : ∀ N, ∀ ω ∈ E N, ∀ l < Lb N,
    Gains ((Ma.Wv l).kf N) ((Ma.Wv l).W0' N ω) ((Ma.Wv l).G N ω) ((Ma.Wv l).ΔW N ω) (gW N) (sW N) (tW N)
  o : ∀ N, ∀ ω ∈ E N, ∀ l < Lb N,
    Gains ((Ma.Wo l).kf N) ((Ma.Wo l).W0' N ω) ((Ma.Wo l).G N ω) ((Ma.Wo l).ΔW N ω) (gW N) (sW N) (tW N)
  gn : ∀ N, ∀ ω ∈ E N, ∀ l < Lb N, ∀ a, |(Ma.gn l).G N ω a| + |(Ma.gn l).Δ N ω a| ≤ bG N
  gq : ∀ N, ∀ ω ∈ E N, ∀ l < Lb N, ∀ a, |(Ma.gq l).G N ω a| + |(Ma.gq l).Δ N ω a| ≤ bG N
  gk : ∀ N, ∀ ω ∈ E N, ∀ l < Lb N, ∀ a, |(Ma.gk l).G N ω a| + |(Ma.gk l).Δ N ω a| ≤ bG N
  nn : ∀ N, 0 ≤ gW N ∧ 0 ≤ sW N ∧ 0 ≤ tW N ∧ 0 ≤ bG N
  ug : UB gW 0
  us : UB sW uS
  ut : UB tW uS
  ub : UB (fun N => bG N ^ 2) uG

/-- **Every attention sublayer within one set of envelopes**: at a draw of E, block l < L(N) goes from its init to its
    trained point within `envK Cg Cs Ct Cb` whenever the gains at N are at most Cg, Cs, Ct, Cb. -/
theorem attnEnv_ags {Ma : PNAttn Ω n H D} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {uS uG : ℝ} {gW sW tW bG : ℝ → ℝ}
    (AG : AGs Ma Lb E uS uG gW sW tW bG) {eps : ℝ} (heps : 0 < eps) (hqk : ∀ ε, Ma.qk = some ε → 0 < ε) {N : ℝ}
    {ω : Ω N} (hω : ω ∈ E N) {l : ℕ} (hl : l < Lb N) {Cg Cs Ct Cb : ℝ} (hg : gW N ≤ Cg) (hs : sW N ≤ Cs)
    (ht : tW N ≤ Ct) (hb : bG N ≤ Cb) :
    AttnEnv (Ma.cfg eps N l) (Ma.par0 N ω l) (Ma.par1 N ω l) (Ma.envK Cg Cs Ct Cb) := by
  have hb0 : 0 ≤ Cb := (AG.nn N).2.2.2.trans hb
  have oq := opG_gains (AG.q N ω hω l hl) hg hs ht
  have ok := opG_gains (AG.k N ω hω l hl) hg hs ht
  have ov := opG_gains (AG.v N ω hω l hl) hg hs ht
  have oo := opG_gains (AG.o N ω hω l hl) hg hs ht
  have bn := gain1_bounds (Ma.gn l) N ω fun a => (AG.gn N ω hω l hl a).trans hb
  have bq := gain1_bounds (Ma.gq l) N ω fun a => (AG.gq N ω hω l hl a).trans hb
  have bk := gain1_bounds (Ma.gk l) N ω fun a => (AG.gk N ω hω l hl a).trans hb
  have one : ∀ {m : ℕ} (a : Fin m), |(fun _ : Fin m => (1 : ℝ)) a| ≤ 1 + Cb := fun a => by simp; linarith
  exact
    { eps := heps
      g := one
      g' := bn.1
      δg := bn.2
      q' := oq.2.1
      k := ok.1
      k' := ok.2.1
      v := ov.1
      v' := ov.2.1
      o := oo.1
      o' := oo.2.1
      δq := oq.2.2
      δk := ok.2.2
      δv := ov.2.2
      δo := oo.2.2
      fq := Ma.featG_feat hqk N one
      fq' := Ma.featG_feat hqk N bq.1
      fk := Ma.featG_feat hqk N one
      fk' := Ma.featG_feat hqk N bk.1
      δfq := Ma.featS_feat hqk N bq.2
      δfk := Ma.featS_feat hqk N bk.2 }

/-! ### the gains from AdamW's histories -/

variable [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

variable {A : Finset String} {r : String → ℝ}

/-- The operator-norm event: on E every attention init matrix of the blocks l < L(N) has its bound with constant 64 sd². -/
def PAHop (Ma : PNAttn Ω n H D) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) : Prop :=
  ∀ N, ∀ ω ∈ E N, ∀ l < Lb N,
    Trained.OpBound (n N) (n N) (64 * (Ma.Wq l).sd N ^ 2) ((Ma.Wq l).W0' N ω) ∧
    Trained.OpBound (n N) (n N) (64 * (Ma.Wk l).sd N ^ 2) ((Ma.Wk l).W0' N ω) ∧
    Trained.OpBound (n N) (n N) (64 * (Ma.Wv l).sd N ^ 2) ((Ma.Wv l).W0' N ω) ∧
    Trained.OpBound (n N) (n N) (64 * (Ma.Wo l).sd N ^ 2) ((Ma.Wo l).W0' N ω)

/-- The attention layers' hypotheses along the ray: the width n Θ(N^width), the engine's scales (multipliers O(1), init
    sd² O(N^-width), κ² n² O(1): the score multiplier 1/D at a fixed head count), QK-norm's ε > 0, and AdamW's executed
    steps of every matrix and gain vector (`AWLay`, `AWVec`: any gradient sequences, learning-rate and decay schedules)
    with learning rates |η| ≤ m: m² O(N^(2 val mu)) for the matrices, O(N^uG) for the gain vectors. -/
structure PAAdam (Ma : PNAttn Ω n H D) (A : Finset String) (r : String → ℝ) (mu : Exp) (uG : ℝ) : Prop where
  pos : ∀ N, 0 < n N
  hn : SizeTheta A r n (PreNorm.width 1)
  blk : ∀ l, ((Ma.Wq l).kf = (Ma.Wq 0).kf ∧ (Ma.Wq l).sd = (Ma.Wq 0).sd) ∧
    ((Ma.Wk l).kf = (Ma.Wk 0).kf ∧ (Ma.Wk l).sd = (Ma.Wk 0).sd) ∧
    ((Ma.Wv l).kf = (Ma.Wv 0).kf ∧ (Ma.Wv l).sd = (Ma.Wv 0).sd) ∧
    ((Ma.Wo l).kf = (Ma.Wo 0).kf ∧ (Ma.Wo l).sd = (Ma.Wo 0).sd)
  kq : Upper A r (fun N => (Ma.Wq 0).kf N ^ 2) one
  kk : Upper A r (fun N => (Ma.Wk 0).kf N ^ 2) one
  kv : Upper A r (fun N => (Ma.Wv 0).kf N ^ 2) one
  ko : Upper A r (fun N => (Ma.Wo 0).kf N ^ 2) one
  sq : Upper A r (fun N => (Ma.Wq 0).sd N ^ 2) (PreNorm.width (-1/2))
  sk : Upper A r (fun N => (Ma.Wk 0).sd N ^ 2) (PreNorm.width (-1/2))
  sv : Upper A r (fun N => (Ma.Wv 0).sd N ^ 2) (PreNorm.width (-1/2))
  so : Upper A r (fun N => (Ma.Wo 0).sd N ^ 2) (PreNorm.width (-1/2))
  hκ : Upper A r (fun N => (Ma.κ N * n N) ^ 2) one
  hqk : ∀ ε, Ma.qk = some ε → 0 < ε
  adam : ∃ (b1 b2 ε : ℝ) (t : ℕ) (mW mG : ℝ → ℝ), 0 ≤ b1 ∧ b1 ^ 2 < b2 ∧ b2 < 1 ∧ 0 ≤ ε ∧ 1 ≤ t ∧
    (∀ l, AWLay (Ma.Wq l) b1 b2 ε t mW ∧ AWLay (Ma.Wk l) b1 b2 ε t mW ∧ AWLay (Ma.Wv l) b1 b2 ε t mW ∧
      AWLay (Ma.Wo l) b1 b2 ε t mW) ∧
    (∀ l, AWVec (Ma.gn l) b1 b2 ε t mG ∧ AWVec (Ma.gq l) b1 b2 ε t mG ∧ AWVec (Ma.gk l) b1 b2 ε t mG) ∧
    Upper A r (fun N => mW N ^ 2) mu ∧ UB (fun N => mG N ^ 2) uG

/-- **The attention layers' gains from AdamW's histories**: on the operator-norm event, with the engine's scales the
    matrices' init gains are O(1), the steps' and grown parts' O(N^max(0, 2 val mu + 2 val width)) (O(1) at the hidden
    learning rate width^-1; the decay keeps a multiple of the init matrix), the gain vectors' changes O(N^max(0, uG))
    squared. -/
theorem ags_of_adamw {Ma : PNAttn Ω n H D} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {mu : Exp} {uG : ℝ}
    (Ha : PAAdam Ma A r mu uG) (hop : PAHop Ma Lb E) :
    ∃ gW sW tW bG : ℝ → ℝ,
      AGs Ma Lb E (max 0 (2 * val A r mu + 2 * val A r (PreNorm.width 1))) (max 0 uG) gW sW tW bG := by
  obtain ⟨b1, b2, ε, t, mW, mG, hb1, hb, hb2, hε, ht, aW, aG, uW, uG'⟩ := Ha.adam
  set β := Actions.adamBound b1 b2
  have hB : 0 ≤ β := Actions.adamBound_nonneg hb1 hb hb2
  set Ws : List (ℕ → LinLayer Ω n n) := [Ma.Wq, Ma.Wk, Ma.Wv, Ma.Wo]
  set gW : ℝ → ℝ := fun N => (Ws.map fun W => gOp (W 0) N).sum
  set sW : ℝ → ℝ := fun N => (Ws.map fun W => awS (W 0) β t mW N).sum
  set tW : ℝ → ℝ := fun N => (Ws.map fun W => awT (W 0) β t mW N).sum
  -- one matrix kind: its gains, at most the sums
  have kind : ∀ W ∈ Ws, (∀ l, AWLay (W l) b1 b2 ε t mW) → (∀ l, (W l).kf = (W 0).kf ∧ (W l).sd = (W 0).sd) →
      ∀ N, ∀ ω : Ω N, ∀ l, Trained.OpBound (n N) (n N) (64 * (W l).sd N ^ 2) ((W l).W0' N ω) →
        Gains ((W l).kf N) ((W l).W0' N ω) ((W l).G N ω) ((W l).ΔW N ω) (gW N) (sW N) (tW N) := by
    intro W hW ha hblk N ω l hop1
    have le : ∀ f : (ℕ → LinLayer Ω n n) → ℝ, (∀ W', 0 ≤ f W') → f W ≤ (Ws.map f).sum := fun f hf =>
      List.single_le_sum (fun x hx => by obtain ⟨W', -, rfl⟩ := List.mem_map.1 hx; exact hf W')
        _ (List.mem_map_of_mem hW)
    exact (awLay_gains (ha l) hb1 hb hb2 hε ht (hblk l) ω (Ha.pos N) (Ha.pos N) hop1).mono
      (le (fun W' => gOp (W' 0) N) fun W' => gOp_nonneg _ N) (le (fun W' => awS (W' 0) β t mW N) fun W' => awS_nonneg _ β t mW N)
      (le (fun W' => awT (W' 0) β t mW N) fun W' => awT_nonneg _ β t mW N)
  have ub : ∀ W ∈ Ws, Upper A r (fun N => (W 0).kf N ^ 2) one → Upper A r (fun N => (W 0).sd N ^ 2) (PreNorm.width (-1/2)) →
      UB (gOp (W 0)) 0 ∧ UB (awS (W 0) β t mW) (max 0 (2 * val A r mu + 2 * val A r (PreNorm.width 1))) ∧
        UB (awT (W 0) β t mW) (max 0 (2 * val A r mu + 2 * val A r (PreNorm.width 1))) := fun W _ hk hs =>
    have h := ub_hidden Ha.hn Ha.hn hk hs uW
    have u := ub_aw (t := t) (h 1 β).1 fun c => (h c β).2.2
    ⟨(h 1 β).1, u.1, u.2⟩
  have uq := ub Ma.Wq (by simp [Ws]) Ha.kq Ha.sq
  have uk := ub Ma.Wk (by simp [Ws]) Ha.kk Ha.sk
  have uv := ub Ma.Wv (by simp [Ws]) Ha.kv Ha.sv
  have uo := ub Ma.Wo (by simp [Ws]) Ha.ko Ha.so
  have bnd : ∀ {k : ℝ → ℕ} (g : ℕ → GainVec Ω k), (∀ l, AWVec (g l) b1 b2 ε t mG) →
      ∀ N (ω : Ω N) l a, |(g l).G N ω a| + |(g l).Δ N ω a| ≤ 4 + 3 * t * mG N * β := by
    intro k g sel N ω l a
    obtain ⟨η, wd, hη, hs⟩ := sel l
    exact awVec_entries hs hb1 hb hb2 hε ht mG hη N ω a
  have hmG : ∀ N, 0 ≤ mG N := fun N => by
    obtain ⟨η, wd, hη, -⟩ := (aG 0).1
    exact (abs_nonneg _).trans (hη t ht le_rfl N).1
  refine ⟨gW, sW, tW, fun N => 4 + 3 * t * mG N * β,
    { q := fun N ω hω l hl => kind Ma.Wq (by simp [Ws]) (fun l => (aW l).1) (fun l => (Ha.blk l).1) N ω l (hop N ω hω l hl).1
      k := fun N ω hω l hl => kind Ma.Wk (by simp [Ws]) (fun l => (aW l).2.1) (fun l => (Ha.blk l).2.1) N ω l
        (hop N ω hω l hl).2.1
      v := fun N ω hω l hl => kind Ma.Wv (by simp [Ws]) (fun l => (aW l).2.2.1) (fun l => (Ha.blk l).2.2.1) N ω l
        (hop N ω hω l hl).2.2.1
      o := fun N ω hω l hl => kind Ma.Wo (by simp [Ws]) (fun l => (aW l).2.2.2) (fun l => (Ha.blk l).2.2.2) N ω l
        (hop N ω hω l hl).2.2.2
      gn := fun N ω _ l _ a => bnd Ma.gn (fun l => (aG l).1) N ω l a
      gq := fun N ω _ l _ a => bnd Ma.gq (fun l => (aG l).2.1) N ω l a
      gk := fun N ω _ l _ a => bnd Ma.gk (fun l => (aG l).2.2) N ω l a
      nn := fun N => ⟨?_, ?_, ?_, by have := hmG N; positivity⟩
      ug := ((uq.1.add uk.1).add uv.1 |>.add uo.1).of_le fun N _ => le_of_eq (by simp [gW, Ws]; ring)
      us := ((uq.2.1.add uk.2.1).add uv.2.1 |>.add uo.2.1).of_le fun N _ => le_of_eq (by simp [sW, Ws]; ring)
      ut := ((uq.2.2.add uk.2.2).add uv.2.2 |>.add uo.2.2).of_le fun N _ => le_of_eq (by simp [tW, Ws]; ring)
      ub := ub_awVec uG' t β }⟩
  · exact List.sum_nonneg fun x hx => by obtain ⟨W', -, rfl⟩ := List.mem_map.1 hx; exact gOp_nonneg _ N
  · exact List.sum_nonneg fun x hx => by obtain ⟨W', -, rfl⟩ := List.mem_map.1 hx; exact awS_nonneg _ β t mW N
  · exact List.sum_nonneg fun x hx => by obtain ⟨W', -, rfl⟩ := List.mem_map.1 hx; exact awT_nonneg _ β t mW N

end TensorEngine.Rules.TrainedDeep
