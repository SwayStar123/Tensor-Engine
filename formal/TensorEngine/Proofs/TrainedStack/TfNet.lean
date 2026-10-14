/- The trained pre-norm transformer stack along the width ray (`PNTf`): the embedding W_e (d0 → n), L(N) blocks of
   [attention, MLP] (the attention layers of `PNAttn`; the MLP's norm gain, W_up (n → m), W_down (m → n) and an
   activation φ), the branch multiplier k(N) and the norms' ε. Its forward stream on T tokens at the init (`fwd false`)
   and with every layer at init + grown part + step (`fwd true`) are the base stream and the base stream plus the change
   of the exact pair stack (`fwd_init`, `fwd_trained`). With the engine's alpha = 1 scales and Adam's executed histories
   of ANY gradient sequences, on the operator-norm event of the init matrices, the trained stream's displacement and the
   init stream are bounded by constants independent of the width, the depth, the sequence length and the tokens within a
   mean-square bound (`tf_trained_one`). -/
import TensorEngine.Proofs.TrainedStack.AttnNet
import TensorEngine.Proofs.TrainedStack.MlpSub

set_option linter.unusedSectionVars false

open MeasureTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

variable {Ω : ℝ → Type}

/-- The transformer stack: the attention layers, the embedding, the MLP layers and gain, the activation, the branch
    multiplier and the norms' ε. -/
structure PNTf (Ω : ℝ → Type) (d0 n m : ℝ → ℕ) (H : ℕ) (D : ℝ → ℕ) extends PNAttn Ω n H D where
  We : LinLayer Ω n d0
  Wu : ℕ → LinLayer Ω m n
  Wd : ℕ → LinLayer Ω n m
  gm : ℕ → GainVec Ω n
  φ : ℝ → ℝ
  kres : ℝ → ℝ
  eps : ℝ

namespace PNTf

variable {d0 n m D : ℝ → ℕ} {H : ℕ} (Mt : PNTf Ω d0 n m H D)

/-- Block l's MLP at the init and at the trained point, and its configuration. -/
noncomputable def mpar0 (N : ℝ) (ω : Ω N) (l : ℕ) : MlpPar (n N) (m N) :=
  ⟨fun _ => 1, (Mt.Wu l).W0' N ω, (Mt.Wd l).W0' N ω⟩
noncomputable def mpar1 (N : ℝ) (ω : Ω N) (l : ℕ) : MlpPar (n N) (m N) :=
  ⟨gain1 (Mt.gm l) N ω, trained (Mt.Wu l) N ω, trained (Mt.Wd l) N ω⟩
def mcfg (N : ℝ) (l : ℕ) : MlpCfg := ⟨Mt.eps, (Mt.Wu l).kf N, (Mt.Wd l).kf N⟩

/-- The exact pair stack [attention_0, MLP_0, attention_1, MLP_1, ...] on T tokens. -/
noncomputable def blocks (T : ℕ) (N : ℝ) (ω : Ω N) : ℕ → Sub T (n N) :=
  alt (Mt.toPNAttn.sub Mt.eps T N ω) fun l => mlpSub (Mt.mcfg N l) Mt.φ (Mt.mpar0 N ω l) (Mt.mpar1 N ω l)

/-- Sublayer l's output at the init (`false`) or the trained (`true`) parameters. -/
noncomputable def out (tr : Bool) (T : ℕ) (N : ℝ) (ω : Ω N) (l : ℕ) :
    (Fin T → Fin (n N) → ℝ) → Fin T → Fin (n N) → ℝ :=
  if l % 2 = 0 then
    attn (Mt.toPNAttn.cfg Mt.eps N (l / 2)) (Mt.e N)
      (cond tr (Mt.toPNAttn.par1 N ω (l / 2)) (Mt.toPNAttn.par0 N ω (l / 2)))
  else fun X i => mlp (Mt.mcfg N (l / 2)) Mt.φ (cond tr (Mt.mpar1 N ω (l / 2)) (Mt.mpar0 N ω (l / 2))) (X i)

/-- The embedded tokens at the init or the trained embedding. -/
noncomputable def emb (tr : Bool) (N : ℝ) (ω : Ω N) {T : ℕ} (X : Fin T → Fin (d0 N) → ℝ) : Fin T → Fin (n N) → ℝ :=
  fun i => Ops.linear (Mt.We.kf N) (cond tr (trained Mt.We N ω) (Mt.We.W0' N ω)) (X i)

/-- **The network's stream** on T tokens: the embedding, then [attention, MLP] × L with the branch multiplier. -/
noncomputable def fwd (tr : Bool) (N : ℝ) (ω : Ω N) {T : ℕ} (X : Fin T → Fin (d0 N) → ℝ) :
    ℕ → Fin T → Fin (n N) → ℝ :=
  stream (Mt.out tr T N ω) (Mt.kres N) (Mt.emb tr N ω X)

theorem blocks_b (T : ℕ) (N : ℝ) (ω : Ω N) (l : ℕ) : (Mt.blocks T N ω l).b = Mt.out false T N ω l := by
  unfold blocks alt out
  split_ifs <;> rfl

theorem blocks_sum (T : ℕ) (N : ℝ) (ω : Ω N) (l : ℕ) (X V : Fin T → Fin (n N) → ℝ) (i : Fin T) (a : Fin (n N)) :
    (Mt.blocks T N ω l).db X V 0 i a + (Mt.blocks T N ω l).db X V 1 i a + (Mt.blocks T N ω l).db X V 2 i a
      = Mt.out true T N ω l (fun j c => X j c + V j c) i a - (Mt.blocks T N ω l).b X i a := by
  unfold blocks alt out
  split_ifs
  · exact attnSub_sum _ _ _ _ X V i a
  · exact mlpSub_sum _ _ _ _ X V i a

/-- The base stream of the pair stack is the init network's stream. -/
theorem fwd_init (N : ℝ) (ω : Ω N) {T : ℕ} (X : Fin T → Fin (d0 N) → ℝ) (j : ℕ) :
    Mt.fwd false N ω X j = subx (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X)
      (fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a) j := by
  rw [subx_eq_stream]
  have hb : (fun l => (Mt.blocks T N ω l).b) = Mt.out false T N ω := funext (Mt.blocks_b T N ω)
  rw [hb]
  rfl

/-- **Exactness**: the base stream plus the change is the trained network's stream. -/
theorem fwd_trained (N : ℝ) (ω : Ω N) {T : ℕ} (X : Fin T → Fin (d0 N) → ℝ) (j : ℕ) :
    Mt.fwd true N ω X j = fun i a =>
      subx (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X)
        (fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a) j i a +
      subs (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X)
        (fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a) j i a := by
  rw [sub_exact (Mt.blocks T N ω) (Mt.out true T N ω) (Mt.blocks_sum T N ω)]
  have he : (fun i a => Mt.emb false N ω X i a + (Mt.emb true N ω X i a - Mt.emb false N ω X i a))
      = Mt.emb true N ω X := by funext i a; ring
  rw [he]
  rfl

end PNTf

/-! ### the MLP's envelopes from its layers' gains -/

variable {d0 n m D : ℝ → ℕ} {H : ℕ}

/-- The embedding's and the MLP layers' gains on E: the embedding (gE, sE, tE), W_up and W_down of every block l < L(N)
    with (gW, sW, tW), the MLP gains' changes with entries at most bG; along the ray the embedding's are O(1), gW = O(1),
    the blocks' steps and grown parts O(N^uS), bG² = O(N^uG). -/
structure MGs (Mt : PNTf Ω d0 n m H D) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) (uS uG : ℝ)
    (gE sE tE gW sW tW bG : ℝ → ℝ) : Prop where
  e : ∀ N, ∀ ω ∈ E N, Gains (Mt.We.kf N) (Mt.We.W0' N ω) (Mt.We.G N ω) (Mt.We.ΔW N ω) (gE N) (sE N) (tE N)
  u : ∀ N, ∀ ω ∈ E N, ∀ l < Lb N,
    Gains ((Mt.Wu l).kf N) ((Mt.Wu l).W0' N ω) ((Mt.Wu l).G N ω) ((Mt.Wu l).ΔW N ω) (gW N) (sW N) (tW N)
  d : ∀ N, ∀ ω ∈ E N, ∀ l < Lb N,
    Gains ((Mt.Wd l).kf N) ((Mt.Wd l).W0' N ω) ((Mt.Wd l).G N ω) ((Mt.Wd l).ΔW N ω) (gW N) (sW N) (tW N)
  gm : ∀ N, ∀ ω ∈ E N, ∀ l < Lb N, ∀ a, |(Mt.gm l).G N ω a| + |(Mt.gm l).Δ N ω a| ≤ bG N
  nn : ∀ N, 0 ≤ gE N ∧ 0 ≤ sE N ∧ 0 ≤ tE N ∧ 0 ≤ gW N ∧ 0 ≤ sW N ∧ 0 ≤ tW N ∧ 0 ≤ bG N
  ue : UB gE 0 ∧ UB sE 0 ∧ UB tE 0
  ug : UB gW 0
  us : UB sW uS
  ut : UB tW uS
  ub : UB (fun N => bG N ^ 2) uG

/-- The MLP envelope constants from bounds of the gains and the activation's Lipschitz constant. -/
noncomputable def mlpK (Cg Cs Ct Cb Lφ : ℝ) : MlpConst :=
  ⟨1 + Cb, Real.sqrt (3 * (Cg + Cs + Ct)), Real.sqrt (3 * (Cg + Cs + Ct)), Cb, Real.sqrt (2 * (Cs + Ct)),
    Real.sqrt (2 * (Cs + Ct)), Lφ⟩

/-- **Every MLP sublayer within one set of envelopes**, at a draw of E and a width where the gains are at most the
    constants. -/
theorem mlpEnv_mgs {Mt : PNTf Ω d0 n m H D} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {uS uG : ℝ}
    {gE sE tE gW sW tW bG : ℝ → ℝ} (MG : MGs Mt Lb E uS uG gE sE tE gW sW tW bG) (heps : 0 < Mt.eps) {Lφ : ℝ}
    (hφ : ActOK Mt.φ Lφ) {N : ℝ} {ω : Ω N} (hω : ω ∈ E N) {l : ℕ} (hl : l < Lb N) {Cg Cs Ct Cb : ℝ}
    (hg : gW N ≤ Cg) (hs : sW N ≤ Cs) (ht : tW N ≤ Ct) (hb : bG N ≤ Cb) :
    MlpEnv (Mt.mcfg N l) Mt.φ (Mt.mpar0 N ω l) (Mt.mpar1 N ω l) (mlpK Cg Cs Ct Cb Lφ) := by
  have hb0 : 0 ≤ Cb := (MG.nn N).2.2.2.2.2.2.trans hb
  have ou := opG_gains (MG.u N ω hω l hl) hg hs ht
  have od := opG_gains (MG.d N ω hω l hl) hg hs ht
  have bm := gain1_bounds (Mt.gm l) N ω fun a => (MG.gm N ω hω l hl a).trans hb
  exact
    { eps := heps
      g := fun a => by simp only [PNTf.mpar0, mlpK, abs_one]; linarith
      g' := bm.1
      δg := bm.2
      a := ou.1
      a' := ou.2.1
      b := od.1
      b' := od.2.1
      δa := ou.2.2
      δb := od.2.2
      act := hφ }

/-! ### the gains from Adam's histories -/

variable [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {A : Finset String} {r : String → ℝ}

/-- The operator-norm event: on E the embedding's and the MLP's init matrices of the blocks l < L(N) have their bounds. -/
def PMHop (Mt : PNTf Ω d0 n m H D) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) : Prop :=
  ∀ N, ∀ ω ∈ E N, Trained.OpBound (n N) (d0 N) (64 * Mt.We.sd N ^ 2) (Mt.We.W0' N ω) ∧
    ∀ l < Lb N, Trained.OpBound (m N) (n N) (64 * (Mt.Wu l).sd N ^ 2) ((Mt.Wu l).W0' N ω) ∧
      Trained.OpBound (n N) (m N) (64 * (Mt.Wd l).sd N ^ 2) ((Mt.Wd l).W0' N ω)

/-- The embedding's and the MLP's hypotheses along the ray: sizes (d0 Θ(1), n and m Θ(N^width)), the engine's scales
    (multipliers O(1); init sd² O(1) for the embedding, O(N^-width) for the MLP), and Adam's executed steps of every
    matrix and MLP gain (any gradient sequences) with learning rates |η| ≤ m: m² O(1) for the embedding, O(N^(2 val mu))
    for the MLP matrices, O(N^uG) for the gains. -/
structure PMAdam (Mt : PNTf Ω d0 n m H D) (A : Finset String) (r : String → ℝ) (mu : Exp) (uG : ℝ) : Prop where
  pos : ∀ N, 0 < d0 N ∧ 0 < n N ∧ 0 < m N
  hd0 : SizeTheta A r d0 one
  hn : SizeTheta A r n (PreNorm.width 1)
  hm : SizeTheta A r m (PreNorm.width 1)
  blk : ∀ l, ((Mt.Wu l).kf = (Mt.Wu 0).kf ∧ (Mt.Wu l).sd = (Mt.Wu 0).sd) ∧
    ((Mt.Wd l).kf = (Mt.Wd 0).kf ∧ (Mt.Wd l).sd = (Mt.Wd 0).sd)
  kE : Upper A r (fun N => Mt.We.kf N ^ 2) one
  ku : Upper A r (fun N => (Mt.Wu 0).kf N ^ 2) one
  kd : Upper A r (fun N => (Mt.Wd 0).kf N ^ 2) one
  sE : Upper A r (fun N => Mt.We.sd N ^ 2) one
  su : Upper A r (fun N => (Mt.Wu 0).sd N ^ 2) (PreNorm.width (-1/2))
  sd : Upper A r (fun N => (Mt.Wd 0).sd N ^ 2) (PreNorm.width (-1/2))
  adam : ∃ (b1 b2 ε : ℝ) (t : ℕ) (ηE ηU ηD ηM : ℕ → ℝ → ℝ) (mE mU mD mM : ℝ → ℝ),
    0 ≤ b1 ∧ b1 ^ 2 < b2 ∧ b2 < 1 ∧ 0 ≤ ε ∧ 1 ≤ t ∧
    (∀ s, 1 ≤ s → s ≤ t → ∀ N, |ηE s N| ≤ mE N ∧ |ηU s N| ≤ mU N ∧ |ηD s N| ≤ mD N ∧ |ηM s N| ≤ mM N) ∧
    AdamStep Mt.We b1 b2 ε t ηE ∧ (∀ l, AdamStep (Mt.Wu l) b1 b2 ε t ηU ∧ AdamStep (Mt.Wd l) b1 b2 ε t ηD) ∧
    (∀ l, AdamVec (Mt.gm l) b1 b2 ε t ηM) ∧
    Upper A r (fun N => mE N ^ 2) one ∧ Upper A r (fun N => mU N ^ 2) mu ∧ Upper A r (fun N => mD N ^ 2) mu ∧
    UB (fun N => mM N ^ 2) uG

/-- **The embedding's and the MLP layers' gains from Adam's histories**, on the operator-norm event. -/
theorem mgs_of_adam (hr : ∀ a, 0 ≤ r a) {Mt : PNTf Ω d0 n m H D} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {mu : Exp}
    {uG : ℝ} (Hm : PMAdam Mt A r mu uG) (hop : PMHop Mt Lb E) :
    ∃ gE sE tE gW sW tW bG : ℝ → ℝ,
      MGs Mt Lb E (2 * val A r mu + 2 * val A r (PreNorm.width 1)) uG gE sE tE gW sW tW bG := by
  obtain ⟨b1, b2, ε, t, ηE, ηU, ηD, ηM, mE, mU, mD, mM, hb1, hb, hb2, hε, ht, hη, aE, aW, aG, uE, uU, uD, uM⟩ :=
    Hm.adam
  set β := Actions.adamBound b1 b2 with hβ
  have hB : 0 ≤ β := Actions.adamBound_nonneg hb1 hb hb2
  have htR : (1 : ℝ) ≤ t := by exact_mod_cast ht
  have mM0 : ∀ N, 0 ≤ mM N := fun N => (abs_nonneg _).trans (hη t ht le_rfl N).2.2.2
  set gW : ℝ → ℝ := fun N => gOp (Mt.Wu 0) N + gOp (Mt.Wd 0) N
  set sW : ℝ → ℝ := fun N => gEnt (Mt.Wu 0) (fun N => mU N * β) N + gEnt (Mt.Wd 0) (fun N => mD N * β) N
  set tW : ℝ → ℝ := fun N => gEnt (Mt.Wu 0) (fun N => t * mU N * β) N + gEnt (Mt.Wd 0) (fun N => t * mD N * β) N
  have pu := fun N => gOp_nonneg (Mt.Wu 0) N
  have pd := fun N => gOp_nonneg (Mt.Wd 0) N
  have eu := fun B N => gEnt_nonneg (Mt.Wu 0) B N
  have ed := fun B N => gEnt_nonneg (Mt.Wd 0) B N
  refine ⟨gOp Mt.We, gEnt Mt.We fun N => mE N * β, gEnt Mt.We fun N => t * mE N * β, gW, sW, tW,
    fun N => (t + 1) * β * mM N, ?_⟩
  refine
    { e := fun N ω hω => lay_gains aE hb1 hb hb2 hε ht mE (fun s h1 h2 N => (hη s h1 h2 N).1) ω (Hm.pos N).2.1
        (Hm.pos N).1 (hop N ω hω).1
      u := fun N ω hω l hl => ?_
      d := fun N ω hω l hl => ?_
      gm := fun N ω _ l _ a => ?_
      nn := fun N => ⟨gOp_nonneg _ _, gEnt_nonneg _ _ _, gEnt_nonneg _ _ _, ?_, ?_, ?_, ?_⟩
      ue := ?_
      ug := ?_
      us := ?_
      ut := ?_
      ub := ?_ }
  · have h := lay_gains (aW l).1 hb1 hb hb2 hε ht mU (fun s h1 h2 N => (hη s h1 h2 N).2.1) ω (Hm.pos N).2.2
      (Hm.pos N).2.1 ((hop N ω hω).2 l hl).1
    rw [gOp_congr (Mt.Wu l) (Mt.Wu 0) (Hm.blk l).1.1 (Hm.blk l).1.2, gEnt_congr (Mt.Wu l) (Mt.Wu 0) _ (Hm.blk l).1.1,
      gEnt_congr (Mt.Wu l) (Mt.Wu 0) _ (Hm.blk l).1.1] at h
    refine h.mono ?_ ?_ ?_ <;> simp only [gW, sW, tW]
    · linarith [pd N]
    · linarith [ed (fun N => mD N * β) N]
    · linarith [ed (fun N => t * mD N * β) N]
  · have h := lay_gains (aW l).2 hb1 hb hb2 hε ht mD (fun s h1 h2 N => (hη s h1 h2 N).2.2.1) ω (Hm.pos N).2.1
      (Hm.pos N).2.2 ((hop N ω hω).2 l hl).2
    rw [gOp_congr (Mt.Wd l) (Mt.Wd 0) (Hm.blk l).2.1 (Hm.blk l).2.2, gEnt_congr (Mt.Wd l) (Mt.Wd 0) _ (Hm.blk l).2.1,
      gEnt_congr (Mt.Wd l) (Mt.Wd 0) _ (Hm.blk l).2.1] at h
    refine h.mono ?_ ?_ ?_ <;> simp only [gW, sW, tW]
    · linarith [pu N]
    · linarith [eu (fun N => mU N * β) N]
    · linarith [eu (fun N => t * mU N * β) N]
  · have h := adamVec_entries (aG l) hb1 hb hb2 hε ht mM (fun s h1 h2 N => (hη s h1 h2 N).2.2.2) N ω
    have := h.1 a
    have := h.2 a
    nlinarith
  · simp only [gW]; linarith [pu N, pd N]
  · simp only [sW]; linarith [eu (fun N => mU N * β) N, ed (fun N => mD N * β) N]
  · simp only [tW]; linarith [eu (fun N => t * mU N * β) N, ed (fun N => t * mD N * β) N]
  · have := mM0 N; positivity
  · have v0 : val A r one = 0 := val_one A r
    have vw0 : 0 ≤ val A r (PreNorm.width 1) := val_nonneg_single hr "width"
    have hk := ub_of_upper Hm.kE
    have hs := ub_of_upper Hm.sE
    have hm' := ub_of_upper uE
    rw [v0] at hk hs hm'
    have hd2 := (ub_size Hm.hd0).pow_two (size_nonneg d0)
    rw [v0] at hd2
    have hf := ub_fan Hm.hd0 Hm.hn (w := 0) (by rw [v0]) (by rw [v0]; linarith)
    exact ⟨(ub_gOp Mt.We hk hs hf).mono (by norm_num), (ub_gEnt Mt.We _ hk (ub_sq_mul β hm') hd2).mono (by norm_num),
      (ub_gEnt Mt.We _ hk (ub_sq_mul2 t β hm') hd2).mono (by norm_num)⟩
  · exact (ub_hidden Hm.hm Hm.hn Hm.ku Hm.su uU t β).1.add (ub_hidden Hm.hn Hm.hm Hm.kd Hm.sd uD t β).1
  · exact (ub_hidden Hm.hm Hm.hn Hm.ku Hm.su uU t β).2.1.add (ub_hidden Hm.hn Hm.hm Hm.kd Hm.sd uD t β).2.1
  · exact (ub_hidden Hm.hm Hm.hn Hm.ku Hm.su uU t β).2.2.add (ub_hidden Hm.hn Hm.hm Hm.kd Hm.sd uD t β).2.2
  · exact (uM.const_mul ((((t : ℝ) + 1) * β) ^ 2) (by positivity)).of_le fun N _ => le_of_eq (by ring)

/-! ### the theorem -/

/-- The operator-norm event of all the transformer's init matrices. -/
def PTHop (Mt : PNTf Ω d0 n m H D) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) : Prop := PAHop Mt.toPNAttn Lb E ∧ PMHop Mt Lb E

/-- The transformer's hypotheses: the attention layers' (`PAAdam`), the embedding's and the MLP's (`PMAdam`), L(N) ≥ 1
    blocks Θ(N^depth), the branch multiplier k² O(N^(2 val kexp)), the norms' ε > 0 and an activation with |φ a| ≤ |a|
    and a Lipschitz constant (relu, gelu: `actOK_relu`, `actOK_gelu`). -/
structure PTAdam (Mt : PNTf Ω d0 n m H D) (Lb : ℝ → ℕ) (A : Finset String) (r : String → ℝ) (mu kexp : Exp)
    (uG : ℝ) : Prop where
  attn : PAAdam Mt.toPNAttn A r mu uG
  mlp : PMAdam Mt A r mu uG
  pos : ∀ N, 0 < Lb N
  hL : SizeTheta A r Lb (PreNorm.depth 1)
  kres : Upper A r (fun N => Mt.kres N ^ 2) kexp
  heps : 0 < Mt.eps
  act : ∃ Lφ, ActOK Mt.φ Lφ

theorem UB.bound0 {q : ℝ → ℝ} (h : UB q 0) : ∃ C, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N → q N ≤ C := by
  obtain ⟨C, hC, h⟩ := h
  exact ⟨C, hC, fun N hN => by simpa using h N hN⟩

/-- A nonnegative function whose square is O(1) is at most a constant. -/
theorem UB.bound0_sq {q : ℝ → ℝ} (h : UB (fun N => q N ^ 2) 0) : ∃ C, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N → q N ≤ C := by
  obtain ⟨C, hC, h⟩ := h.bound0
  exact ⟨Real.sqrt C, Real.sqrt_nonneg _, fun N hN => (le_abs_self _).trans (Real.abs_le_sqrt (h N hN))⟩

/-- **The trained transformer stack at alpha = 1, Adam, no orthogonality hypothesis.** For every network of the shape
    (`PNTf`: plain or QK-norm attention with a fixed head count H, any activation of `ActOK`) whose hypotheses `PTAdam`
    hold with the engine's alpha = 1 scales (hidden learning rate width^-1, branch multiplier depth^-1, gains' learning
    rates O(1), score multiplier O(1/n)), on any event E where the init matrices have their operator-norm bounds
    (`PTHop`), and every input bound Cx: there are constants S and Xs such that at every width N ≥ 1, every draw of E,
    every sequence length T and all tokens with mean square at most Cx,
    the trained stream after t Adam steps (ANY gradient sequences) moves from the init stream by mxs ≤ S at every one of
    the 2L(N) sublayers, and the init stream stays within mxs ≤ Xs. -/
theorem tf_trained_one (hr : ∀ a, 0 ≤ r a) {Mt : PNTf Ω d0 n m H D} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (Ht : PTAdam Mt Lb A r (PreNorm.width (-1)) (PreNorm.depth (-1)) 0) (hop : PTHop Mt Lb E) (Cx : ℝ) :
    ∃ S Xs : ℝ, ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ (T : ℕ) (X : Fin T → Fin (d0 N) → ℝ), (∀ i, ms (d0 N) (X i) ≤ Cx) →
      ∀ j ≤ 2 * Lb N, mxs T (n N) (fun i a => Mt.fwd true N ω X j i a - Mt.fwd false N ω X j i a) ≤ S ∧
        mxs T (n N) (Mt.fwd false N ω X j) ≤ Xs := by
  have hu : 2 * val A r (PreNorm.width (-1)) + 2 * val A r (PreNorm.width 1) = 0 := by
    rw [val_width (-1)]; push_cast; ring
  obtain ⟨gW, sW, tW, bG, AG⟩ := ags_of_adam Ht.attn hop.1
  rw [hu] at AG
  obtain ⟨gE, sE, tE, gM, sM, tM, bM, MG⟩ := mgs_of_adam hr Ht.mlp hop.2
  rw [hu] at MG
  obtain ⟨Lφ, hφ⟩ := Ht.act
  have heps := Ht.heps
  -- every gain at most a constant for N ≥ 1
  obtain ⟨Cga, -, hga⟩ := AG.ug.bound0
  obtain ⟨Csa, -, hsa⟩ := AG.us.bound0
  obtain ⟨Cta, -, hta⟩ := AG.ut.bound0
  obtain ⟨Cba, -, hba⟩ := AG.ub.bound0_sq
  obtain ⟨Cgm, -, hgm⟩ := MG.ug.bound0
  obtain ⟨Csm, -, hsm⟩ := MG.us.bound0
  obtain ⟨Ctm, -, htm⟩ := MG.ut.bound0
  obtain ⟨Cbm, -, hbm⟩ := MG.ub.bound0_sq
  obtain ⟨CgE, hCgE, hgE⟩ := MG.ue.1.bound0
  obtain ⟨CsE, hCsE, hsE⟩ := MG.ue.2.1.bound0
  obtain ⟨CtE, hCtE, htE⟩ := MG.ue.2.2.bound0
  -- the score multiplier: ν = |κ| n at most V
  have hκ := ub_of_upper Ht.attn.hκ
  rw [val_one, mul_zero] at hκ
  obtain ⟨V, hV0, hV⟩ := UB.bound0_sq (q := fun N => |Mt.κ N| * n N)
    (hκ.of_le fun N _ => le_of_eq (by rw [mul_pow, sq_abs, mul_pow]))
  -- the branch multiplier: k² L² at most Ck
  have hk : UB (fun N => Mt.kres N ^ 2 * (Lb N : ℝ) ^ 2) 0 := by
    have a := ub_of_upper Ht.kres
    have b := (ub_size Ht.hL).pow_two (size_nonneg Lb)
    rw [val_depth] at a
    exact (UB.mul a b (fun N _ => sq_nonneg _) (fun N _ => by positivity)).mono (by push_cast; linarith)
  obtain ⟨Ck, hCk, hCkN⟩ := hk.bound0
  -- the constants
  set Ka := Mt.toPNAttn.envK Cga Csa Cta Cba
  set cs : AttnCfg := ⟨Mt.eps, V, 0, 0, 0, 0⟩
  set Km := mlpK Cgm Csm Ctm Cbm Lφ
  set mc : MlpCfg := ⟨Mt.eps, 0, 0⟩
  set Cx' := max Cx 0
  set c1 := 4 * Ck * (Ka.Λ cs 1 H + Km.Λ mc)
  set c2 := 4 * Ck * ((Ka.U0 H + Km.U0) + (Ka.U1 cs 1 H + 0))
  have hΛa := Ka.Λ_nonneg cs 1 H heps
  have hΛm := Km.Λ_nonneg mc heps
  have hU0a := Ka.U0_nonneg H
  have hU0m := Km.U0_nonneg
  have hU1a := Ka.U1_nonneg cs 1 H
  have hFa := Ka.F_nonneg H
  have hFm := Km.F_nonneg
  have hCx' : 0 ≤ Cx' := le_max_right _ _
  refine ⟨(4 * (2 * (CsE + CtE) * Cx') + 4 * c2) * Real.exp (4 * c1),
    2 * (CgE * Cx') + 2 * (4 * Ck * (Ka.F H + Km.F)), ?_⟩
  intro N hN ω hω T X hX j hj
  have hXi : ∀ i, ms (d0 N) (X i) ≤ Cx' := fun i => (hX i).trans (le_max_left _ _)
  -- every sublayer within the constants' envelopes
  have hXs : ∀ l < Lb N,
      SubBound (Mt.toPNAttn.sub Mt.eps T N ω l) (Ka.F H) (Ka.U0 H) (Ka.U1 cs 1 H) (Ka.Λ cs 1 H) := fun l hl => by
    have hE := attnEnv_ags AG heps Ht.attn.hqk hω hl (hga N hN) (hsa N hN) (hta N hN) (hba N hN)
    have hν : AttnConst.ν (Mt.toPNAttn.cfg Mt.eps N l) (n N) ≤ AttnConst.ν cs 1 := by
      simp only [AttnConst.ν, PNAttn.cfg, cs, Nat.cast_one, mul_one, abs_of_nonneg hV0]
      exact hV N hN
    exact (attnSub_bound (T := T) (e := Mt.e N) hE).mono le_rfl le_rfl (Ka.U1_mono _ _ H hν)
      (Ka.Λ_mono _ _ H hν rfl heps.le)
  have hYs : ∀ l < Lb N, SubBound (T := T) (mlpSub (Mt.mcfg N l) Mt.φ (Mt.mpar0 N ω l) (Mt.mpar1 N ω l)) Km.F Km.U0 0
      (Km.Λ mc) := fun l hl =>
    mlpSub_bound (mlpEnv_mgs MG heps hφ hω hl (hgm N hN) (hsm N hN) (htm N hN) (hbm N hN))
  set x0 := Mt.emb false N ω X
  set s0 : Fin T → Fin (n N) → ℝ := fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a
  have hP := pair_stream (Mt.toPNAttn.sub Mt.eps T N ω)
    (fun l => mlpSub (Mt.mcfg N l) Mt.φ (Mt.mpar0 N ω l) (Mt.mpar1 N ω l)) (Mt.kres N) x0 s0 (Lb N) (Ht.pos N)
    hXs hYs hFa hFm hU0a hU0m hU1a le_rfl hΛa hΛm le_rfl le_rfl
  -- the embedding: the init tokens and their change
  have oE := opG_gains (MG.e N ω hω) (hgE N hN) (hsE N hN) (htE N hN)
  have hx0 : mxs T (n N) x0 ≤ CgE * Cx' := by
    refine mxs_le (fun i => ?_) (by positivity)
    have h := (MG.e N ω hω).g0 (X i)
    have := mul_le_mul (hgE N hN) (hXi i) (ms_nonneg _ _) (by positivity)
    exact h.trans this
  have hs0 : mxs T (n N) s0 ≤ 2 * (CsE + CtE) * Cx' := by
    refine mxs_le (fun i => ?_) (by positivity)
    have h := oE.2.2 (X i)
    rw [Real.sq_sqrt (by positivity)] at h
    have e : (fun a => s0 i a) = Ops.linear (Mt.We.kf N)
        (fun a b => (Mt.We.W0' N ω a b + Mt.We.G N ω a b + Mt.We.ΔW N ω a b) - Mt.We.W0' N ω a b) (X i) :=
      linear_subW _ _ _ _
    show ms (n N) (fun a => s0 i a) ≤ _
    rw [e]
    exact h.trans (mul_le_mul_of_nonneg_left (hXi i) (by positivity))
  have hkL : Mt.kres N ^ 2 * ((2 * Lb N : ℕ) : ℝ) ^ 2 ≤ 4 * Ck := by
    have := hCkN N hN
    push_cast
    nlinarith
  have hkL0 : 0 ≤ Mt.kres N ^ 2 * ((2 * Lb N : ℕ) : ℝ) ^ 2 := by positivity
  refine ⟨?_, ?_⟩
  · have e : (fun i a => Mt.fwd true N ω X j i a - Mt.fwd false N ω X j i a) = subs (Mt.blocks T N ω) (Mt.kres N) x0 s0 j := by
      funext i a
      rw [Mt.fwd_trained, Mt.fwd_init]
      dsimp only
      ring
    rw [e]
    refine (hP.1 j hj).trans ?_
    have a1 : Mt.kres N ^ 2 * ((2 * Lb N : ℕ) : ℝ) ^ 2 * ((Ka.U0 H + Km.U0) + (Ka.U1 cs 1 H + 0)) ≤ c2 :=
      mul_le_mul_of_nonneg_right hkL (by positivity)
    have a2 : Mt.kres N ^ 2 * ((2 * Lb N : ℕ) : ℝ) ^ 2 * (Ka.Λ cs 1 H + Km.Λ mc) ≤ c1 :=
      mul_le_mul_of_nonneg_right hkL (by positivity)
    refine mul_le_mul (by linarith) (Real.exp_le_exp.2 (by linarith)) (Real.exp_pos _).le (by positivity)
  · rw [Mt.fwd_init]
    refine (hP.2 j hj).trans ?_
    have a1 : Mt.kres N ^ 2 * (((2 * Lb N : ℕ) : ℝ) ^ 2 * (Ka.F H + Km.F)) ≤ 4 * Ck * (Ka.F H + Km.F) := by
      rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right hkL (by positivity)
    linarith

end TensorEngine.Rules.TrainedDeep
