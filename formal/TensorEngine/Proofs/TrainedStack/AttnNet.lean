/- The attention sublayers of the trained [attention, MLP] stack as layers along the width ray (`PNAttn`): block l's norm
   gain, its W_q, W_k, W_v, W_o (n × n `LinLayer`s: init matrix, grown part and step), QK-norm (optional: its ε and two
   gain vectors over the head dimension), the score multiplier κ(N) and a layout of H fixed heads. Each sublayer goes
   from the init (every gain 1) to init + grown part + step. From the layers' gains on the operator-norm event (`AGs`)
   every attention sublayer at a width is within ONE set of envelopes built from bounds of the gains (`attnEnv_ags`);
   Adam's executed histories with the engine's scales give the gains with the blocks' exponents (`ags_of_adam`). -/
import TensorEngine.Proofs.TrainedStack.AttnQK
import TensorEngine.Proofs.TrainedStack.Gain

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

/-! ### the gains from Adam's histories -/

variable [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- One layer trained by Adam, at a draw where its init matrix has its operator-norm bound: the gains gOp (init),
    gEnt of the step's entry bound and of the grown part's (`gains_of`, `adamStep_entries`). -/
theorem lay_gains {m' nn : ℝ → ℕ} {L : LinLayer Ω m' nn} {b1 b2 ε : ℝ} {t : ℕ} {η : ℕ → ℝ → ℝ}
    (ha : AdamStep L b1 b2 ε t η) (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 ≤ ε) (ht : 1 ≤ t)
    (mm : ℝ → ℝ) (hη : ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ mm N) {N : ℝ} (ω : Ω N) (hm : 0 < m' N)
    (hn : 0 < nn N) (hop : Trained.OpBound (m' N) (nn N) (64 * L.sd N ^ 2) (L.W0' N ω)) :
    Gains (L.kf N) (L.W0' N ω) (L.G N ω) (L.ΔW N ω) (gOp L N)
      (gEnt L (fun N => mm N * Actions.adamBound b1 b2) N) (gEnt L (fun N => t * mm N * Actions.adamBound b1 b2) N) :=
  have h := adamStep_entries ha hb1 hb hb2 hε ht mm hη N ω
  gains_of hm hn (L.kf N) (L.sd N) _ _ _ _ _ hop h.1 h.2

theorem Gains.mono {m nn : ℕ} {k : ℝ} {W0 G ΔW : Fin m → Fin nn → ℝ} {g s t g' s' t' : ℝ} (h : Gains k W0 G ΔW g s t)
    (hg : g ≤ g') (hs : s ≤ s') (ht : t ≤ t') : Gains k W0 G ΔW g' s' t' :=
  ⟨fun v => (h.g0 v).trans (mul_le_mul_of_nonneg_right hg (ms_nonneg _ _)),
    fun v => (h.gs v).trans (mul_le_mul_of_nonneg_right hs (ms_nonneg _ _)),
    fun v => (h.gt v).trans (mul_le_mul_of_nonneg_right ht (ms_nonneg _ _)), h.n0.trans hg, h.ns.trans hs,
    h.nt.trans ht⟩

variable {A : Finset String} {r : String → ℝ}

/-- The operator-norm event: on E every attention init matrix of the blocks l < L(N) has its bound with constant 64 sd². -/
def PAHop (Ma : PNAttn Ω n H D) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) : Prop :=
  ∀ N, ∀ ω ∈ E N, ∀ l < Lb N,
    Trained.OpBound (n N) (n N) (64 * (Ma.Wq l).sd N ^ 2) ((Ma.Wq l).W0' N ω) ∧
    Trained.OpBound (n N) (n N) (64 * (Ma.Wk l).sd N ^ 2) ((Ma.Wk l).W0' N ω) ∧
    Trained.OpBound (n N) (n N) (64 * (Ma.Wv l).sd N ^ 2) ((Ma.Wv l).W0' N ω) ∧
    Trained.OpBound (n N) (n N) (64 * (Ma.Wo l).sd N ^ 2) ((Ma.Wo l).W0' N ω)

/-- The attention layers' hypotheses along the ray: the width n Θ(N^width), the engine's scales (multipliers O(1), init
    sd² O(N^-width), κ² n² O(1): the score multiplier 1/D at a fixed head count), QK-norm's ε > 0, and Adam's executed
    steps of every matrix and gain vector (any gradient sequences) with learning rates |η| ≤ m: m² O(N^(2 val mu)) for
    the matrices, O(N^uG) for the gain vectors. -/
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
  adam : ∃ (b1 b2 ε : ℝ) (t : ℕ) (ηq ηk ηv ηo ηn ηgq ηgk : ℕ → ℝ → ℝ) (mq mk mv mo mn mgq mgk : ℝ → ℝ),
    0 ≤ b1 ∧ b1 ^ 2 < b2 ∧ b2 < 1 ∧ 0 ≤ ε ∧ 1 ≤ t ∧
    (∀ s, 1 ≤ s → s ≤ t → ∀ N, |ηq s N| ≤ mq N ∧ |ηk s N| ≤ mk N ∧ |ηv s N| ≤ mv N ∧ |ηo s N| ≤ mo N ∧
      |ηn s N| ≤ mn N ∧ |ηgq s N| ≤ mgq N ∧ |ηgk s N| ≤ mgk N) ∧
    (∀ l, AdamStep (Ma.Wq l) b1 b2 ε t ηq ∧ AdamStep (Ma.Wk l) b1 b2 ε t ηk ∧ AdamStep (Ma.Wv l) b1 b2 ε t ηv ∧
      AdamStep (Ma.Wo l) b1 b2 ε t ηo) ∧
    (∀ l, AdamVec (Ma.gn l) b1 b2 ε t ηn ∧ AdamVec (Ma.gq l) b1 b2 ε t ηgq ∧ AdamVec (Ma.gk l) b1 b2 ε t ηgk) ∧
    Upper A r (fun N => mq N ^ 2) mu ∧ Upper A r (fun N => mk N ^ 2) mu ∧ Upper A r (fun N => mv N ^ 2) mu ∧
    Upper A r (fun N => mo N ^ 2) mu ∧ UB (fun N => mn N ^ 2) uG ∧ UB (fun N => mgq N ^ 2) uG ∧
    UB (fun N => mgk N ^ 2) uG

/-- A hidden layer (fan-in and fan-out Θ(N^width)) of the engine's scales trained by Adam: gOp = O(1), the step's and
    grown part's gEnt O(N^(2 val mu + 2 val width)). -/
theorem ub_hidden {m' nn : ℝ → ℕ} {L : LinLayer Ω m' nn} (hm : SizeTheta A r m' (PreNorm.width 1))
    (hn : SizeTheta A r nn (PreNorm.width 1)) (hk : Upper A r (fun N => L.kf N ^ 2) one)
    (hs : Upper A r (fun N => L.sd N ^ 2) (PreNorm.width (-1/2))) {mu : Exp} {mm : ℝ → ℝ}
    (hmm : Upper A r (fun N => mm N ^ 2) mu) (t β : ℝ) :
    UB (gOp L) 0 ∧ UB (gEnt L fun N => mm N * β) (2 * val A r mu + 2 * val A r (PreNorm.width 1)) ∧
      UB (gEnt L fun N => t * mm N * β) (2 * val A r mu + 2 * val A r (PreNorm.width 1)) := by
  have v1 : val A r (PreNorm.width (-1/2)) = -1/2 * val A r (PreNorm.width 1) := by rw [val_width]; push_cast; ring
  have hk' := ub_of_upper hk
  rw [val_one] at hk'
  have hs' := ub_of_upper hs
  rw [v1] at hs'
  have hf := ub_fan hn hm (w := val A r (PreNorm.width 1)) le_rfl (by linarith)
  have hn2 := (ub_size hn).pow_two (size_nonneg nn)
  have hm' := ub_of_upper hmm
  refine ⟨(ub_gOp L hk' hs' hf).mono (by linarith), (ub_gEnt L _ hk' (ub_sq_mul β hm') hn2).mono (by linarith),
    (ub_gEnt L _ hk' (ub_sq_mul2 t β hm') hn2).mono (by linarith)⟩

/-- **The attention layers' gains from Adam's histories**: on the operator-norm event, with the engine's scales the
    matrices' init gains are O(1) and the steps' and grown parts' O(N^(2 val mu + 2 val width)) (0 at the hidden learning
    rate width^-1), the gain vectors' changes O(N^uG) squared. -/
theorem ags_of_adam {Ma : PNAttn Ω n H D} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {mu : Exp} {uG : ℝ}
    (Ha : PAAdam Ma A r mu uG) (hop : PAHop Ma Lb E) :
    ∃ gW sW tW bG : ℝ → ℝ, AGs Ma Lb E (2 * val A r mu + 2 * val A r (PreNorm.width 1)) uG gW sW tW bG := by
  obtain ⟨b1, b2, ε, t, ηq, ηk, ηv, ηo, ηn, ηgq, ηgk, mq, mk, mv, mo, mn, mgq, mgk, hb1, hb, hb2, hε, ht, hη, aW, aG,
    uq, uk, uv, uo, un, ugq, ugk⟩ := Ha.adam
  set β := Actions.adamBound b1 b2 with hβ
  have hB : 0 ≤ β := Actions.adamBound_nonneg hb1 hb hb2
  have htR : (1 : ℝ) ≤ t := by exact_mod_cast ht
  have m0 : ∀ N, 0 ≤ mn N ∧ 0 ≤ mgq N ∧ 0 ≤ mgk N := fun N => by
    obtain ⟨-, -, -, -, h5, h6, h7⟩ := hη t ht le_rfl N
    exact ⟨(abs_nonneg _).trans h5, (abs_nonneg _).trans h6, (abs_nonneg _).trans h7⟩
  set gW : ℝ → ℝ := fun N => gOp (Ma.Wq 0) N + gOp (Ma.Wk 0) N + gOp (Ma.Wv 0) N + gOp (Ma.Wo 0) N
  set sW : ℝ → ℝ := fun N => gEnt (Ma.Wq 0) (fun N => mq N * β) N + gEnt (Ma.Wk 0) (fun N => mk N * β) N
    + gEnt (Ma.Wv 0) (fun N => mv N * β) N + gEnt (Ma.Wo 0) (fun N => mo N * β) N
  set tW : ℝ → ℝ := fun N => gEnt (Ma.Wq 0) (fun N => t * mq N * β) N + gEnt (Ma.Wk 0) (fun N => t * mk N * β) N
    + gEnt (Ma.Wv 0) (fun N => t * mv N * β) N + gEnt (Ma.Wo 0) (fun N => t * mo N * β) N
  set bG : ℝ → ℝ := fun N => (t + 1) * β * (mn N + mgq N + mgk N)
  have pg := fun L N => gOp_nonneg (Ω := Ω) (m' := n) (nn := n) L N
  have pe := fun L B N => gEnt_nonneg (Ω := Ω) (m' := n) (nn := n) L B N
  -- one matrix of block l, transported to block 0's multiplier and init scale
  have lay : ∀ (Wx : ℕ → LinLayer Ω n n) (ηx : ℕ → ℕ → ℝ → ℝ) (mx : ℝ → ℝ),
      (∀ l, AdamStep (Wx l) b1 b2 ε t (ηx l)) → (∀ s, 1 ≤ s → s ≤ t → ∀ N l, |ηx l s N| ≤ mx N) →
      (∀ l, (Wx l).kf = (Wx 0).kf ∧ (Wx l).sd = (Wx 0).sd) →
      ∀ N, ∀ ω : Ω N, ∀ l, Trained.OpBound (n N) (n N) (64 * (Wx l).sd N ^ 2) ((Wx l).W0' N ω) →
        Gains ((Wx l).kf N) ((Wx l).W0' N ω) ((Wx l).G N ω) ((Wx l).ΔW N ω) (gOp (Wx 0) N)
          (gEnt (Wx 0) (fun N => mx N * β) N) (gEnt (Wx 0) (fun N => t * mx N * β) N) := by
    intro Wx ηx mx ha hηx hblk N ω l hop
    have h := lay_gains (ha l) hb1 hb hb2 hε ht mx (fun s h1 h2 N => hηx s h1 h2 N l) ω (Ha.pos N) (Ha.pos N) hop
    rwa [gOp_congr (Wx l) (Wx 0) (hblk l).1 (hblk l).2, gEnt_congr (Wx l) (Wx 0) _ (hblk l).1,
      gEnt_congr (Wx l) (Wx 0) _ (hblk l).1] at h
  have ent : ∀ {m : ℝ → ℕ} (g : GainVec Ω m) (ηx : ℕ → ℝ → ℝ) (mx : ℝ → ℝ), AdamVec g b1 b2 ε t ηx →
      (∀ s, 1 ≤ s → s ≤ t → ∀ N, |ηx s N| ≤ mx N) → ∀ N ω a, |g.G N ω a| + |g.Δ N ω a| ≤ (t + 1) * β * mx N := by
    intro m g ηx mx ha hηx N ω a
    have h := adamVec_entries ha hb1 hb hb2 hε ht mx hηx N ω
    have := h.1 a
    have := h.2 a
    nlinarith
  refine ⟨gW, sW, tW, bG, ?_⟩
  refine
    { q := fun N ω hω l hl => ?_
      k := fun N ω hω l hl => ?_
      v := fun N ω hω l hl => ?_
      o := fun N ω hω l hl => ?_
      gn := fun N ω _ l _ a => ?_
      gq := fun N ω _ l _ a => ?_
      gk := fun N ω _ l _ a => ?_
      nn := fun N => ⟨?_, ?_, ?_, ?_⟩
      ug := ?_
      us := ?_
      ut := ?_
      ub := ?_ }
  · refine (lay Ma.Wq (fun _ => ηq) mq (fun l => (aW l).1) (fun s h1 h2 N _ => (hη s h1 h2 N).1)
      (fun l => (Ha.blk l).1) N ω l (hop N ω hω l hl).1).mono ?_ ?_ ?_ <;>
      simp only [gW, sW, tW] <;> linarith [pg (Ma.Wk 0) N, pg (Ma.Wv 0) N, pg (Ma.Wo 0) N,
        pe (Ma.Wk 0) (fun N => mk N * β) N, pe (Ma.Wv 0) (fun N => mv N * β) N, pe (Ma.Wo 0) (fun N => mo N * β) N,
        pe (Ma.Wk 0) (fun N => t * mk N * β) N, pe (Ma.Wv 0) (fun N => t * mv N * β) N,
        pe (Ma.Wo 0) (fun N => t * mo N * β) N]
  · refine (lay Ma.Wk (fun _ => ηk) mk (fun l => (aW l).2.1) (fun s h1 h2 N _ => (hη s h1 h2 N).2.1)
      (fun l => (Ha.blk l).2.1) N ω l (hop N ω hω l hl).2.1).mono ?_ ?_ ?_ <;>
      simp only [gW, sW, tW] <;> linarith [pg (Ma.Wq 0) N, pg (Ma.Wv 0) N, pg (Ma.Wo 0) N,
        pe (Ma.Wq 0) (fun N => mq N * β) N, pe (Ma.Wv 0) (fun N => mv N * β) N, pe (Ma.Wo 0) (fun N => mo N * β) N,
        pe (Ma.Wq 0) (fun N => t * mq N * β) N, pe (Ma.Wv 0) (fun N => t * mv N * β) N,
        pe (Ma.Wo 0) (fun N => t * mo N * β) N]
  · refine (lay Ma.Wv (fun _ => ηv) mv (fun l => (aW l).2.2.1) (fun s h1 h2 N _ => (hη s h1 h2 N).2.2.1)
      (fun l => (Ha.blk l).2.2.1) N ω l (hop N ω hω l hl).2.2.1).mono ?_ ?_ ?_ <;>
      simp only [gW, sW, tW] <;> linarith [pg (Ma.Wq 0) N, pg (Ma.Wk 0) N, pg (Ma.Wo 0) N,
        pe (Ma.Wq 0) (fun N => mq N * β) N, pe (Ma.Wk 0) (fun N => mk N * β) N, pe (Ma.Wo 0) (fun N => mo N * β) N,
        pe (Ma.Wq 0) (fun N => t * mq N * β) N, pe (Ma.Wk 0) (fun N => t * mk N * β) N,
        pe (Ma.Wo 0) (fun N => t * mo N * β) N]
  · refine (lay Ma.Wo (fun _ => ηo) mo (fun l => (aW l).2.2.2) (fun s h1 h2 N _ => (hη s h1 h2 N).2.2.2.1)
      (fun l => (Ha.blk l).2.2.2) N ω l (hop N ω hω l hl).2.2.2).mono ?_ ?_ ?_ <;>
      simp only [gW, sW, tW] <;> linarith [pg (Ma.Wq 0) N, pg (Ma.Wk 0) N, pg (Ma.Wv 0) N,
        pe (Ma.Wq 0) (fun N => mq N * β) N, pe (Ma.Wk 0) (fun N => mk N * β) N, pe (Ma.Wv 0) (fun N => mv N * β) N,
        pe (Ma.Wq 0) (fun N => t * mq N * β) N, pe (Ma.Wk 0) (fun N => t * mk N * β) N,
        pe (Ma.Wv 0) (fun N => t * mv N * β) N]
  · have := ent (Ma.gn l) ηn mn (aG l).1 (fun s h1 h2 N => (hη s h1 h2 N).2.2.2.2.1) N ω a
    obtain ⟨_, h2, h3⟩ := m0 N
    have := mul_nonneg (mul_nonneg (by linarith : (0 : ℝ) ≤ t + 1) hB) (add_nonneg h2 h3)
    simp only [bG]; nlinarith
  · have := ent (Ma.gq l) ηgq mgq (aG l).2.1 (fun s h1 h2 N => (hη s h1 h2 N).2.2.2.2.2.1) N ω a
    obtain ⟨h1, _, h3⟩ := m0 N
    have := mul_nonneg (mul_nonneg (by linarith : (0 : ℝ) ≤ t + 1) hB) (add_nonneg h1 h3)
    simp only [bG]; nlinarith
  · have := ent (Ma.gk l) ηgk mgk (aG l).2.2 (fun s h1 h2 N => (hη s h1 h2 N).2.2.2.2.2.2) N ω a
    obtain ⟨h1, h2, _⟩ := m0 N
    have := mul_nonneg (mul_nonneg (by linarith : (0 : ℝ) ≤ t + 1) hB) (add_nonneg h1 h2)
    simp only [bG]; nlinarith
  · simp only [gW]; linarith [pg (Ma.Wq 0) N, pg (Ma.Wk 0) N, pg (Ma.Wv 0) N, pg (Ma.Wo 0) N]
  · simp only [sW]; linarith [pe (Ma.Wq 0) (fun N => mq N * β) N, pe (Ma.Wk 0) (fun N => mk N * β) N,
      pe (Ma.Wv 0) (fun N => mv N * β) N, pe (Ma.Wo 0) (fun N => mo N * β) N]
  · simp only [tW]; linarith [pe (Ma.Wq 0) (fun N => t * mq N * β) N, pe (Ma.Wk 0) (fun N => t * mk N * β) N,
      pe (Ma.Wv 0) (fun N => t * mv N * β) N, pe (Ma.Wo 0) (fun N => t * mo N * β) N]
  · obtain ⟨h1, h2, h3⟩ := m0 N
    simp only [bG]; have := add_nonneg (add_nonneg h1 h2) h3; positivity
  · have a := ub_hidden Ha.hn Ha.hn Ha.kq Ha.sq uq t β
    have b := ub_hidden Ha.hn Ha.hn Ha.kk Ha.sk uk t β
    have c := ub_hidden Ha.hn Ha.hn Ha.kv Ha.sv uv t β
    have d := ub_hidden Ha.hn Ha.hn Ha.ko Ha.so uo t β
    exact ((a.1.add b.1).add c.1).add d.1
  · have a := ub_hidden Ha.hn Ha.hn Ha.kq Ha.sq uq t β
    have b := ub_hidden Ha.hn Ha.hn Ha.kk Ha.sk uk t β
    have c := ub_hidden Ha.hn Ha.hn Ha.kv Ha.sv uv t β
    have d := ub_hidden Ha.hn Ha.hn Ha.ko Ha.so uo t β
    exact ((a.2.1.add b.2.1).add c.2.1).add d.2.1
  · have a := ub_hidden Ha.hn Ha.hn Ha.kq Ha.sq uq t β
    have b := ub_hidden Ha.hn Ha.hn Ha.kk Ha.sk uk t β
    have c := ub_hidden Ha.hn Ha.hn Ha.kv Ha.sv uv t β
    have d := ub_hidden Ha.hn Ha.hn Ha.ko Ha.so uo t β
    exact ((a.2.2.add b.2.2).add c.2.2).add d.2.2
  · -- bG² ≤ 3 ((t + 1) β)² (mn² + mgq² + mgk²)
    have h := ((un.add ugq).add ugk).const_mul (3 * ((t + 1) * β) ^ 2) (by positivity)
    refine h.of_le fun N _ => ?_
    simp only [bG]
    nlinarith [sq_nonneg (mn N - mgq N), sq_nonneg (mgq N - mgk N), sq_nonneg (mn N - mgk N),
      sq_nonneg ((t + 1) * β)]

end TensorEngine.Rules.TrainedDeep
