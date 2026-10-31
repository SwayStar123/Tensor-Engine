/- The executed trained pre-norm MLP stack x_(l+1) = x_l + c W_b,l φ(W_a,l rmsnormGain(x_l)) (`prenorm_mlp_stack`, no
   attention) under AdamW at the engine's alpha = 1 scales (S3a, task 45). The network is the MLP half of `PNTf`: its
   embedding, MLP layers, gains, activation and branch multiplier (the attention fields are not read). `substack_blocks`
   gives, for any stack of sublayers with a vanishing local channel, the stream's displacement and, per block, the own
   and total movement of the stream; `mlp_trained_one` instantiates it with `mlpSub` in every block and the AdamW
   envelopes of `TfNet` (`mgs_of_adamw`, `mlpEnv_mgs`) and `mlp_trained_one_natural` adds the Gaussian tail of the
   operator-norm event (`PMEvent`, 2L + 1 matrices). -/
import TensorEngine.Proofs.TrainedStack.HalfStack
import TensorEngine.Proofs.TrainedStack.TfGauss

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp Trained

/-! ### a sublayer stack without a local channel: displacement, per-block and own movement -/

section Stack

variable {T n : ℕ}

/-- **Per-block movement of the stream.** L sublayers with the four bounds (F, U0, 0, Λ) along the trajectory, and
    k² L² Λ ≤ c1, k² L² U0 ≤ c2 (alpha = 1: k = O(1/L)). With B at least the Gronwall bound (4 mxs s_0 + 4 c2) exp(4 c1):
    the stream's change is at most B and its base stream at most 2 mxs x_0 + 2 k² L² F at every j ≤ L; every block's own
    change moves its output by k² U0 (mxs), every block moves the stream's change by at most 4 k² (U0 + Λ B), and the
    own changes sum coherently to k² L² U0. -/
theorem substack_blocks (S : ℕ → Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ) {F U0 Λ c1 c2 B : ℝ} (L : ℕ)
    (hL : 0 < L) (hF : 0 ≤ F) (hU0 : 0 ≤ U0) (hΛ : 0 ≤ Λ) (hS : ∀ l < L, SubBound (S l) F U0 0 Λ)
    (hc1 : k ^ 2 * (L : ℝ) ^ 2 * Λ ≤ c1) (hc2 : k ^ 2 * (L : ℝ) ^ 2 * U0 ≤ c2)
    (hB : (4 * mxs T n s0 + 4 * c2) * Real.exp (4 * c1) ≤ B) :
    (∀ j ≤ L, mxs T n (subs S k x0 s0 j) ≤ B) ∧
    (∀ j ≤ L, mxs T n (subx S k x0 s0 j) ≤ 2 * mxs T n x0 + 2 * (k ^ 2 * ((L : ℝ) ^ 2 * F))) ∧
    (∀ l < L, mxs T n (fun i a => k * (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 0 i a) ≤ k ^ 2 * U0) ∧
    (∀ l < L, mxs T n (fun i a => subs S k x0 s0 (l + 1) i a - subs S k x0 s0 l i a) ≤ 4 * (k ^ 2 * (U0 + Λ * B))) ∧
    ∀ j ≤ L, mxs T n (fun i a => ∑ l ∈ range j, k * (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 0 i a)
      ≤ k ^ 2 * ((L : ℝ) ^ 2 * U0) := by
  have hok : ∀ l < L, SubOK S k x0 s0 F U0 0 Λ l := fun l hl => (hS l hl).ok k x0 s0
  have hss := substack_ss_uniform S k x0 s0 L hL hU0 le_rfl hΛ hc1 (by simpa using hc2) le_rfl
    (fun l hl _ => hok l hl)
  have hs : ∀ j ≤ L, mxs T n (subs S k x0 s0 j) ≤ B := fun j hj => (hss j hj).trans hB
  have hk := sq_nonneg k
  have hB0 : 0 ≤ B := le_trans (by have := mxs_nonneg s0; have : 0 ≤ c2 := le_trans (by positivity) hc2; positivity) hB
  refine ⟨hs, fun j hj => substack_xs_bound S k x0 s0 L hF hok hj, fun l hl => ?_, fun l hl => ?_, fun j hj => ?_⟩
  · rw [mxs_smul]
    exact mul_le_mul_of_nonneg_left (hok l hl).2.1 hk
  · have e : (fun i a => subs S k x0 s0 (l + 1) i a - subs S k x0 s0 l i a) = fun i a => k *
        ((S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 0 i a + (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 1 i a
          + (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2 i a) := by
      funext i a
      rw [subs_succ]
      beta_reduce
      ring
    rw [e]
    obtain ⟨-, h0, h1, h2⟩ := hok l hl
    have hsl : mxs T n (subs S k x0 s0 l) ≤ B := hs l hl.le
    have hΛB : Λ * mxs T n (subs S k x0 s0 l) ≤ Λ * B := mul_le_mul_of_nonneg_left hsl hΛ
    refine mxs_le (fun i => ?_) (mul_nonneg (by norm_num) (mul_nonneg hk (by positivity)))
    set u := (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 0 i
    set v := (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 1 i
    set w := (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2 i
    have hu : ms n u ≤ U0 := (ms_le_mxs _ i).trans h0
    have hv : ms n v ≤ 0 := (ms_le_mxs _ i).trans h1
    have hw : ms n w ≤ Λ * B := (ms_le_mxs _ i).trans (h2.trans hΛB)
    have a1 : ms n (fun a => u a + v a + w a) ≤ 2 * ms n (fun a => u a + v a) + 2 * ms n w := ms_add2 n _ _
    have a2 : ms n (fun a => u a + v a) ≤ 2 * ms n u + 2 * ms n v := ms_add2 n _ _
    have a3 : ms n (fun a => k * (u a + v a + w a)) = k ^ 2 * ms n (fun a => u a + v a + w a) := ms_smul n k _
    have a4 : 0 ≤ ms n v := ms_nonneg n v
    have a5 : 0 ≤ Λ * B := mul_nonneg hΛ hB0
    rw [a3]
    have := mul_le_mul_of_nonneg_left (show ms n (fun a => u a + v a + w a) ≤ 4 * (U0 + Λ * B) by linarith) hk
    linarith
  · have e : (fun i a => ∑ l ∈ range j, k * (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 0 i a)
        = fun i a => k * subsum S k x0 s0 j 0 i a := by
      funext i a
      rw [← Finset.mul_sum]
      rfl
    rw [e, mxs_smul]
    exact mul_le_mul_of_nonneg_left (mxs_subsum_le S k x0 s0 hj hU0 0 fun l hl => (hok l (by omega)).2.1) hk

end Stack

/-! ### the executed MLP stack -/

variable {Ω : ℝ → Type} {d0 n m D : ℝ → ℕ} {H : ℕ}

namespace PNTf

variable (Mt : PNTf Ω d0 n m H D)

/-- Block l's output at the init (`false`) or the trained (`true`) parameters. -/
noncomputable def mout (tr : Bool) (T : ℕ) (N : ℝ) (ω : Ω N) (l : ℕ) :
    (Fin T → Fin (n N) → ℝ) → Fin T → Fin (n N) → ℝ :=
  fun X i => mlp (Mt.mcfg N l) Mt.φ (cond tr (Mt.mpar1 N ω l) (Mt.mpar0 N ω l)) (X i)

/-- The MLP stack's stream on T tokens: the embedding, then x_(l+1) = x_l + k mout(x_l). -/
noncomputable def mfwd (tr : Bool) (N : ℝ) (ω : Ω N) {T : ℕ} (X : Fin T → Fin (d0 N) → ℝ) :
    ℕ → Fin T → Fin (n N) → ℝ :=
  stream (Mt.mout tr T N ω) (Mt.kres N) (Mt.emb tr N ω X)

/-- The exact MLP sublayers from the init to the trained parameters. -/
noncomputable def mblocks (T : ℕ) (N : ℝ) (ω : Ω N) (l : ℕ) : Sub T (n N) :=
  mlpSub (Mt.mcfg N l) Mt.φ (Mt.mpar0 N ω l) (Mt.mpar1 N ω l)

/-- The trained stream's displacement from the init stream after j blocks. -/
noncomputable def mdisp (N : ℝ) (ω : Ω N) {T : ℕ} (X : Fin T → Fin (d0 N) → ℝ) (j : ℕ) : Fin T → Fin (n N) → ℝ :=
  fun i a => Mt.mfwd true N ω X j i a - Mt.mfwd false N ω X j i a

/-- Block l's displacement increment: how much block l moves the displacement. -/
noncomputable def minc (N : ℝ) (ω : Ω N) {T : ℕ} (X : Fin T → Fin (d0 N) → ℝ) (l : ℕ) : Fin T → Fin (n N) → ℝ :=
  fun i a => Mt.mdisp N ω X (l + 1) i a - Mt.mdisp N ω X l i a

/-- Block l's own update at the init stream: k (f(x_l; trained) - f(x_l; init)). -/
noncomputable def mown (N : ℝ) (ω : Ω N) {T : ℕ} (X : Fin T → Fin (d0 N) → ℝ) (l : ℕ) : Fin T → Fin (n N) → ℝ :=
  fun i a => Mt.kres N * (Mt.mout true T N ω l (Mt.mfwd false N ω X l) i a
    - Mt.mout false T N ω l (Mt.mfwd false N ω X l) i a)

theorem mblocks_b (T : ℕ) (N : ℝ) (ω : Ω N) (l : ℕ) : (Mt.mblocks T N ω l).b = Mt.mout false T N ω l := rfl

theorem mfwd_init (N : ℝ) (ω : Ω N) {T : ℕ} (X : Fin T → Fin (d0 N) → ℝ) (j : ℕ) :
    Mt.mfwd false N ω X j = subx (Mt.mblocks T N ω) (Mt.kres N) (Mt.emb false N ω X)
      (fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a) j := by
  rw [subx_eq_stream]
  have hb : (fun l => (Mt.mblocks T N ω l).b) = Mt.mout false T N ω := funext (Mt.mblocks_b T N ω)
  rw [hb]
  rfl

/-- **Exactness**: the base stream plus the change is the trained network's stream. -/
theorem mdisp_eq (N : ℝ) (ω : Ω N) {T : ℕ} (X : Fin T → Fin (d0 N) → ℝ) (j : ℕ) :
    Mt.mdisp N ω X j = subs (Mt.mblocks T N ω) (Mt.kres N) (Mt.emb false N ω X)
      (fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a) j := by
  have h := sub_exact (Mt.mblocks T N ω) (Mt.mout true T N ω) (fun l X V i a => mlpSub_sum _ _ _ _ X V i a)
    (Mt.kres N) (Mt.emb false N ω X) (fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a) j
  have he : (fun i a => Mt.emb false N ω X i a + (Mt.emb true N ω X i a - Mt.emb false N ω X i a))
      = Mt.emb true N ω X := by funext i a; ring
  rw [he] at h
  funext i a
  have h1 := congrFun (congrFun h i) a
  have h2 : Mt.mfwd true N ω X j i a = stream (Mt.mout true T N ω) (Mt.kres N) (Mt.emb true N ω X) j i a := rfl
  have h3 := congrFun (congrFun (Mt.mfwd_init N ω X j) i) a
  simp only [mdisp, h2, ← h1, h3]
  ring

end PNTf

/-! ### the theorem -/

variable [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {A : Finset String} {r : String → ℝ}

/-- The MLP stack's hypotheses: the embedding's and the MLP layers' (`PMAdamW`: sizes, the engine's scales, AdamW's
    executed steps), L(N) >= 1 blocks Θ(N^depth), the branch multiplier k² O(N^(2 val kexp)), the norm's ε > 0 and an
    activation of `ActOK`. The engine's alpha = 1 values of `PreNorm.ops` (`mlp_rule_scales`) are mu = width^-1 and
    kexp = depth^-1. -/
structure PMStack (Mt : PNTf Ω d0 n m H D) (Lb : ℝ → ℕ) (A : Finset String) (r : String → ℝ) (mu kexp : Exp)
    (uG : ℝ) : Prop where
  mlp : PMAdamW Mt A r mu uG
  pos : ∀ N, 0 < Lb N
  hL : SizeTheta A r Lb (PreNorm.depth 1)
  kres : Upper A r (fun N => Mt.kres N ^ 2) kexp
  heps : 0 < Mt.eps
  act : ∃ Lφ, ActOK Mt.φ Lφ

/-- The transformer's hypotheses contain the MLP stack's, so `TfWitness`'s satisfiable networks satisfy `PMStack`. -/
theorem PMStack.of_ptAdamW {Mt : PNTf Ω d0 n m H D} {Lb : ℝ → ℕ} {mu kexp : Exp} {uG : ℝ}
    (Ht : PTAdamW Mt Lb A r mu kexp uG) : PMStack Mt Lb A r mu kexp uG :=
  ⟨Ht.mlp, Ht.pos, Ht.hL, Ht.kres, Ht.heps, Ht.act⟩

/-- **The trained MLP stack at alpha = 1, AdamW, no orthogonality hypothesis.** For the stack x_(l+1) = x_l + k
    W_b φ(W_a rmsnormGain(x_l)) whose hypotheses `PMStack` hold with the engine's scales (hidden learning rate
    width^-1, branch multiplier depth^-1, gains' learning rates O(1)), on any event E where the init matrices have their
    operator-norm bounds (`PMHop`), and every input bound Cx: there are constants S, Xs, B such that at every width
    N >= 1, every draw of E, every sequence length T and all tokens with mean square at most Cx, after t AdamW steps
    (ANY gradient sequences): the trained stream's displacement is at most S and the init stream at most Xs at every
    block count j <= L(N); every block's own update (`mown`) and every block's total movement of the displacement
    (`minc`) are at most B / L(N)² (mxs), i.e. O(1/L) in norm; and the own updates sum, coherently, to at most B. -/
theorem mlp_trained_one (hr : ∀ a, 0 ≤ r a) {Mt : PNTf Ω d0 n m H D} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (Hs : PMStack Mt Lb A r (PreNorm.width (-1)) (PreNorm.depth (-1)) 0) (hop : PMHop Mt Lb E) (Cx : ℝ) :
    ∃ S Xs B : ℝ, ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ (T : ℕ) (X : Fin T → Fin (d0 N) → ℝ), (∀ i, ms (d0 N) (X i) ≤ Cx) →
      (∀ j ≤ Lb N, mxs T (n N) (Mt.mdisp N ω X j) ≤ S ∧ mxs T (n N) (Mt.mfwd false N ω X j) ≤ Xs) ∧
      (∀ l < Lb N, mxs T (n N) (Mt.mown N ω X l) ≤ B / (Lb N : ℝ) ^ 2 ∧
        mxs T (n N) (Mt.minc N ω X l) ≤ B / (Lb N : ℝ) ^ 2) ∧
      ∀ j ≤ Lb N, mxs T (n N) (fun i a => ∑ l ∈ range j, Mt.mown N ω X l i a) ≤ B := by
  have hu : 2 * val A r (PreNorm.width (-1)) + 2 * val A r (PreNorm.width 1) = 0 := by
    rw [val_width (-1)]; push_cast; ring
  obtain ⟨gE, sE, tE, gM, sM, tM, bM, MG⟩ := mgs_of_adamw hr Hs.mlp hop
  rw [hu, max_self] at MG
  obtain ⟨Lφ, hφ⟩ := Hs.act
  have heps := Hs.heps
  obtain ⟨Cgm, -, hgm⟩ := MG.ug.bound0
  obtain ⟨Csm, -, hsm⟩ := MG.us.bound0
  obtain ⟨Ctm, -, htm⟩ := MG.ut.bound0
  obtain ⟨Cbm, -, hbm⟩ := MG.ub.bound0_sq
  obtain ⟨CgE, hCgE, hgE⟩ := MG.ue.1.bound0
  obtain ⟨CsE, hCsE, hsE⟩ := MG.ue.2.1.bound0
  obtain ⟨CtE, hCtE, htE⟩ := MG.ue.2.2.bound0
  -- the branch multiplier: k² L² at most Ck
  have hk : UB (fun N => Mt.kres N ^ 2 * (Lb N : ℝ) ^ 2) 0 := by
    have a := ub_of_upper Hs.kres
    have b := (ub_size Hs.hL).pow_two (size_nonneg Lb)
    rw [val_depth] at a
    exact (UB.mul a b (fun N _ => sq_nonneg _) (fun N _ => by positivity)).mono (by push_cast; linarith)
  obtain ⟨Ck, hCk, hCkN⟩ := hk.bound0
  set Km := mlpK Cgm Csm Ctm Cbm Lφ
  set mc : MlpCfg := ⟨Mt.eps, 0, 0⟩
  set Cx' := max Cx 0
  have hΛ := Km.Λ_nonneg mc heps
  have hU0 := Km.U0_nonneg
  have hF := Km.F_nonneg
  have hCx' : 0 ≤ Cx' := le_max_right _ _
  set c1 := Ck * Km.Λ mc
  set c2 := Ck * Km.U0
  set S := (4 * (2 * (CsE + CtE) * Cx') + 4 * c2) * Real.exp (4 * c1)
  set B := 4 * Ck * (Km.U0 + Km.Λ mc * S)
  have hS0 : 0 ≤ S := by positivity
  refine ⟨S, 2 * (CgE * Cx') + 2 * (Ck * Km.F), B, ?_⟩
  intro N hN ω hω T X hX
  have hXi : ∀ i, ms (d0 N) (X i) ≤ Cx' := fun i => (hX i).trans (le_max_left _ _)
  have hYs : ∀ l < Lb N, SubBound (T := T) (Mt.mblocks T N ω l) Km.F Km.U0 0 (Km.Λ mc) := fun l hl =>
    mlpSub_bound (mlpEnv_mgs MG heps hφ hω hl (hgm N hN) (hsm N hN) (htm N hN) (hbm N hN))
  set x0 := Mt.emb false N ω X
  set s0 : Fin T → Fin (n N) → ℝ := fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a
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
  have hkL := hCkN N hN
  have hL0 : (0 : ℝ) < Lb N := by exact_mod_cast Hs.pos N
  have hk0 := sq_nonneg (Mt.kres N)
  obtain ⟨hdisp, hbase, hown, hinc, hsum⟩ := substack_blocks (Mt.mblocks T N ω) (Mt.kres N) x0 s0 (F := Km.F)
    (U0 := Km.U0) (Λ := Km.Λ mc) (c1 := c1) (c2 := c2) (B := S) (Lb N) (Hs.pos N) hF hU0 hΛ hYs
    (mul_le_mul_of_nonneg_right hkL hΛ) (mul_le_mul_of_nonneg_right hkL hU0)
    (mul_le_mul (by linarith) le_rfl (Real.exp_pos _).le (by positivity))
  have hown' : ∀ l, Mt.mown N ω X l = fun i a => Mt.kres N *
      (Mt.mblocks T N ω l).db (subx (Mt.mblocks T N ω) (Mt.kres N) x0 s0 l)
        (subs (Mt.mblocks T N ω) (Mt.kres N) x0 s0 l) 0 i a := fun l => by
    funext i a
    simp only [PNTf.mown, Mt.mfwd_init]
    rfl
  refine ⟨fun j hj => ⟨?_, ?_⟩, fun l hl => ⟨?_, ?_⟩, fun j hj => ?_⟩
  · rw [Mt.mdisp_eq]
    exact hdisp j hj
  · rw [Mt.mfwd_init]
    refine (hbase j hj).trans ?_
    have := mul_le_mul_of_nonneg_right hkL hF
    linarith
  · rw [hown', le_div_iff₀ (by positivity)]
    calc _ ≤ Mt.kres N ^ 2 * Km.U0 * (Lb N : ℝ) ^ 2 := mul_le_mul_of_nonneg_right (hown l hl) (by positivity)
      _ = Mt.kres N ^ 2 * (Lb N : ℝ) ^ 2 * Km.U0 := by ring
      _ ≤ Ck * Km.U0 := mul_le_mul_of_nonneg_right hkL hU0
      _ ≤ B := by nlinarith [mul_nonneg hCk hU0, mul_nonneg hCk (mul_nonneg hΛ hS0)]
  · show mxs T (n N) (fun i a => Mt.mdisp N ω X (l + 1) i a - Mt.mdisp N ω X l i a) ≤ _
    simp only [Mt.mdisp_eq]
    rw [le_div_iff₀ (by positivity)]
    calc _ ≤ 4 * (Mt.kres N ^ 2 * (Km.U0 + Km.Λ mc * S)) * (Lb N : ℝ) ^ 2 :=
          mul_le_mul_of_nonneg_right (hinc l hl) (by positivity)
      _ = 4 * (Mt.kres N ^ 2 * (Lb N : ℝ) ^ 2) * (Km.U0 + Km.Λ mc * S) := by ring
      _ ≤ 4 * Ck * (Km.U0 + Km.Λ mc * S) := by
          have := mul_le_mul_of_nonneg_right hkL (add_nonneg hU0 (mul_nonneg hΛ hS0))
          linarith
  · simp only [hown']
    refine (hsum j hj).trans ?_
    calc _ = Mt.kres N ^ 2 * (Lb N : ℝ) ^ 2 * Km.U0 := by ring
      _ ≤ Ck * Km.U0 := mul_le_mul_of_nonneg_right hkL hU0
      _ ≤ B := by nlinarith [mul_nonneg hCk hU0, mul_nonneg hCk (mul_nonneg hΛ hS0)]

/-- The engine's alpha = 1 rule table (`PreNorm.ops`) carries the scales `PMStack` assumes: W_e's init and step Θ(1)
    (`sE`, `mE`), W_a's and W_b's init width^-1/2 and step width^-1 (`su`, `sd`, `mu`), the branch multiplier depth^-1
    (`kexp`). -/
theorem mlp_rule_scales :
    (PreNorm.ops.map fun g => g.p.map fun p => (p.sigma, p.mu))[0]? = some (some (some one, some one)) ∧
    (PreNorm.ops.map fun g => g.p.map fun p => (p.sigma, p.mu))[3]?
      = some (some (some (PreNorm.width (-1/2)), some (PreNorm.width (-1)))) ∧
    (PreNorm.ops.map fun g => g.p.map fun p => (p.sigma, p.mu))[5]?
      = some (some (some (PreNorm.width (-1/2)), some (PreNorm.width (-1)))) ∧
    (PreNorm.ops.map fun g => g.ctx.factor)[6]? = some (some (PreNorm.depth (-1))) :=
  ⟨rfl, rfl, rfl, rfl⟩

/-! ### Gaussian init -/

/-- The init matrices' Gaussian matrices: the embedding's and, per block, W_up's and W_down's. -/
structure PMZ (Ω : ℝ → Type) (d0 n m : ℝ → ℕ) where
  e : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ
  u : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ
  d : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ

/-- The init matrices are sd times the Gaussian matrices (blocks l < L(N)). -/
def PMIsGauss (Mt : PNTf Ω d0 n m H D) (Lb : ℝ → ℕ) (Z : PMZ Ω d0 n m) : Prop :=
  (∀ N i j ω, Mt.We.W0 N i j ω = Mt.We.sd N * Z.e N i j ω) ∧
  (∀ N, ∀ l < Lb N, ∀ i j ω, (Mt.Wu l).W0 N i j ω = (Mt.Wu l).sd N * Z.u l N i j ω) ∧
  (∀ N, ∀ l < Lb N, ∀ i j ω, (Mt.Wd l).W0 N i j ω = (Mt.Wd l).sd N * Z.d l N i j ω)

/-- The operator-norm event of the 2L + 1 Gaussian matrices. -/
def PMEvent (Lb : ℝ → ℕ) (Z : PMZ Ω d0 n m) (N : ℝ) : Set (Ω N) :=
  GaussEv Z.e N ∩ ⋂ l ∈ Finset.range (Lb N), (GaussEv (Z.u l) N ∩ GaussEv (Z.d l) N)

theorem mem_pmEvent {Lb : ℝ → ℕ} {Z : PMZ Ω d0 n m} {N : ℝ} {ω : Ω N} :
    ω ∈ PMEvent Lb Z N ↔ ω ∈ GaussEv Z.e N ∧ ∀ l < Lb N, ω ∈ GaussEv (Z.u l) N ∧ ω ∈ GaussEv (Z.d l) N := by
  simp only [PMEvent, Set.mem_inter_iff, Set.mem_iInter, Finset.mem_range]

/-- **Gaussian init matrices have their operator-norm bounds on `PMEvent`.** -/
theorem pmHop_of_gauss {Mt : PNTf Ω d0 n m H D} {Lb : ℝ → ℕ} {Z : PMZ Ω d0 n m} (hg : PMIsGauss Mt Lb Z) :
    PMHop Mt Lb (PMEvent Lb Z) := by
  obtain ⟨he, hu, hd⟩ := hg
  intro N ω hω
  obtain ⟨hE, hb⟩ := mem_pmEvent.1 hω
  exact ⟨opBound_of_eq (fun i j => he N i j ω) hE, fun l hl =>
    ⟨opBound_of_eq (fun i j => hu N l hl i j ω) (hb l hl).1, opBound_of_eq (fun i j => hd N l hl i j ω) (hb l hl).2⟩⟩

/-- The Gaussian matrices' independence and laws (blocks l < L(N)). -/
def PMLaw (Lb : ℝ → ℕ) (Z : PMZ Ω d0 n m) : Prop :=
  (∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Z.e N q.1 q.2) ∧ ∀ i j, HasLaw (Z.e N i j) (gaussianReal 0 1)) ∧
  ∀ N, ∀ l < Lb N,
    (iIndepFun (fun q : Fin (m N) × Fin (n N) => Z.u l N q.1 q.2) ∧ ∀ i j, HasLaw (Z.u l N i j) (gaussianReal 0 1)) ∧
    (iIndepFun (fun q : Fin (n N) × Fin (m N) => Z.d l N q.1 q.2) ∧ ∀ i j, HasLaw (Z.d l N i j) (gaussianReal 0 1))

/-- **The union bound**: P(E^c) ≤ the embedding's tail + L (2 MLP tails). -/
theorem measure_pmEvent_compl {Lb : ℝ → ℕ} {Z : PMZ Ω d0 n m} (hz : PMLaw Lb Z) (N : ℝ) :
    volume (PMEvent Lb Z N)ᶜ ≤ gtail (d0 N) (n N) + (Lb N : ENNReal) * (2 * gtail (n N) (m N)) := by
  have hsub : (PMEvent Lb Z N)ᶜ ⊆
      (GaussEv Z.e N)ᶜ ∪ ⋃ l ∈ Finset.range (Lb N), ((GaussEv (Z.u l) N)ᶜ ∪ (GaussEv (Z.d l) N)ᶜ) := by
    intro ω hω
    simp only [PMEvent, Set.compl_inter, Set.compl_iInter, Set.mem_union, Set.mem_iUnion] at hω
    simpa only [Set.mem_union, Set.mem_iUnion] using hω
  have hb : ∀ l < Lb N, volume ((GaussEv (Z.u l) N)ᶜ ∪ (GaussEv (Z.d l) N)ᶜ) ≤ 2 * gtail (n N) (m N) := by
    intro l hl
    obtain ⟨⟨iu, lu⟩, ⟨id, ld⟩⟩ := hz.2 N l hl
    have tu := measure_gaussEv_compl_at (Z.u l) N iu lu
    have td := measure_gaussEv_compl_at (Z.d l) N id ld
    rw [add_comm (m N) (n N)] at td
    refine (measure_union_le _ _).trans ?_
    simp only [gtail]
    calc _ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)) + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)) :=
          add_le_add tu td
      _ = _ := by rw [two_mul]
  calc volume (PMEvent Lb Z N)ᶜ ≤ volume ((GaussEv Z.e N)ᶜ ∪ ⋃ l ∈ Finset.range (Lb N),
        ((GaussEv (Z.u l) N)ᶜ ∪ (GaussEv (Z.d l) N)ᶜ)) := measure_mono hsub
    _ ≤ volume (GaussEv Z.e N)ᶜ + volume (⋃ l ∈ Finset.range (Lb N),
        ((GaussEv (Z.u l) N)ᶜ ∪ (GaussEv (Z.d l) N)ᶜ)) := measure_union_le _ _
    _ ≤ gtail (d0 N) (n N) + ∑ l ∈ Finset.range (Lb N), volume ((GaussEv (Z.u l) N)ᶜ ∪ (GaussEv (Z.d l) N)ᶜ) :=
        add_le_add (measure_gaussEv_compl_at Z.e N (hz.1 N).1 (hz.1 N).2) (measure_biUnion_finset_le _ _)
    _ ≤ gtail (d0 N) (n N) + ∑ _l ∈ Finset.range (Lb N), 2 * gtail (n N) (m N) := by
        gcongr with l hl
        exact hb l (Finset.mem_range.1 hl)
    _ = _ := by rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]

/-- **The trained MLP stack at alpha = 1, Gaussian init, AdamW** (natural form): `mlp_trained_one` on the
    operator-norm event of the 2L + 1 Gaussian init matrices, whose complement has probability at most the union bound. -/
theorem mlp_trained_one_natural (hr : ∀ a, 0 ≤ r a) {Mt : PNTf Ω d0 n m H D} {Lb : ℝ → ℕ}
    (Hs : PMStack Mt Lb A r (PreNorm.width (-1)) (PreNorm.depth (-1)) 0) {Z : PMZ Ω d0 n m}
    (hg : PMIsGauss Mt Lb Z) (hz : PMLaw Lb Z) (Cx : ℝ) :
    (∃ S Xs B : ℝ, ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ PMEvent Lb Z N, ∀ (T : ℕ) (X : Fin T → Fin (d0 N) → ℝ),
      (∀ i, ms (d0 N) (X i) ≤ Cx) →
      (∀ j ≤ Lb N, mxs T (n N) (Mt.mdisp N ω X j) ≤ S ∧ mxs T (n N) (Mt.mfwd false N ω X j) ≤ Xs) ∧
      (∀ l < Lb N, mxs T (n N) (Mt.mown N ω X l) ≤ B / (Lb N : ℝ) ^ 2 ∧
        mxs T (n N) (Mt.minc N ω X l) ≤ B / (Lb N : ℝ) ^ 2) ∧
      ∀ j ≤ Lb N, mxs T (n N) (fun i a => ∑ l ∈ range j, Mt.mown N ω X l i a) ≤ B) ∧
    ∀ N : ℝ, volume (PMEvent Lb Z N)ᶜ ≤ gtail (d0 N) (n N) + (Lb N : ENNReal) * (2 * gtail (n N) (m N)) :=
  ⟨mlp_trained_one hr Hs (pmHop_of_gauss hg) Cx, measure_pmEvent_compl hz⟩

end TensorEngine.Rules.TrainedDeep
