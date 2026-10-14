/- The trained transformer at alpha = 1/2 from measurable hypotheses. Under AdamW's executed histories on the
   operator-norm event, the displacement is bounded by the prefix bound of the executed prop channel and the own
   channels' depth sums (`tf_trained_half_prefix`, any branch multiplier). The sublayers' Lipschitz bounds
   (`attnSub_bound`, `mlpSub_bound`) and k² L = O(1) give the diagonal of `prefix_of_cross`, so a cumulative cross bound
   may replace the prefix bound (`tf_trained_half_cross`); that hypothesis is a width-first one (at a fixed width its
   small-depth terms fluctuate like √L). -/
import TensorEngine.Proofs.TrainedStack.HalfStack

open MeasureTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

variable {Ω : ℝ → Type}

namespace PNTf

variable {d0 n m D : ℝ → ℕ} {H : ℕ} (Mt : PNTf Ω d0 n m H D)

/-- The embedding's change, the stream's change before sublayer l and sublayer l's prop channel along the trajectory. -/
noncomputable def s0 (N : ℝ) (ω : Ω N) {T : ℕ} (X : Fin T → Fin (d0 N) → ℝ) : Fin T → Fin (n N) → ℝ :=
  fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a
noncomputable def chg (N : ℝ) (ω : Ω N) {T : ℕ} (X : Fin T → Fin (d0 N) → ℝ) (l : ℕ) : Fin T → Fin (n N) → ℝ :=
  subs (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X) (Mt.s0 N ω X) l
noncomputable def prop (N : ℝ) (ω : Ω N) {T : ℕ} (X : Fin T → Fin (d0 N) → ℝ) (l : ℕ) : Fin T → Fin (n N) → ℝ :=
  (Mt.blocks T N ω l).db (subx (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X) (Mt.s0 N ω X) l) (Mt.chg N ω X l) 2

end PNTf

variable [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m D : ℝ → ℕ} {H : ℕ} {A : Finset String} {r : String → ℝ}

/-- **The trained transformer from the prefix bound of its prop channel.** For every network of the shape (`PNTf`)
    whose hypotheses `PTAdamW` hold (any learning-rate and branch-multiplier exponents) on the operator-norm event E, and
    constants Cx, c2, K ≥ 0: there is S such that at every width N ≥ 1, draw of E, length T and tokens with mean
    square ≤ Cx, if the own channels' depth sums are at most c2 and the prop channel is prefix-incoherent with K over
    the 2L sublayers, the trained stream stays within mxs ≤ S of the init stream at every sublayer. -/
theorem tf_trained_half_prefix (hr : ∀ a, 0 ≤ r a) {Mt : PNTf Ω d0 n m H D} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    {mu kexp : Exp} {uG : ℝ} (Ht : PTAdamW Mt Lb A r mu kexp uG) (hop : PTHop Mt Lb E) (Cx c2 K : ℝ) (hK : 0 ≤ K) :
    ∃ S : ℝ, ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ (T : ℕ) (X : Fin T → Fin (d0 N) → ℝ), (∀ i, ms (d0 N) (X i) ≤ Cx) →
      (∀ j ≤ 2 * Lb N, Mt.kres N ^ 2 * mxs T (n N) (subsum (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X)
          (Mt.s0 N ω X) j 0)
        + Mt.kres N ^ 2 * mxs T (n N) (subsum (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X) (Mt.s0 N ω X) j 1)
        ≤ c2) →
      Prefix (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X) (Mt.s0 N ω X) (Mt.prop N ω X) (2 * Lb N) K →
      ∀ j ≤ 2 * Lb N, mxs T (n N) (fun i a => Mt.fwd true N ω X j i a - Mt.fwd false N ω X j i a) ≤ S := by
  obtain ⟨gE, sE, tE, gM, sM, tM, bM, MG⟩ := mgs_of_adamw hr Ht.mlp hop.2
  obtain ⟨CsE, hCsE, hsE⟩ := MG.ue.2.1.bound0
  obtain ⟨CtE, hCtE, htE⟩ := MG.ue.2.2.bound0
  obtain ⟨CgE, hCgE, hgE⟩ := MG.ue.1.bound0
  set Cx' := max Cx 0
  have hCx' : 0 ≤ Cx' := le_max_right _ _
  refine ⟨(4 * (2 * (CsE + CtE) * Cx') + 4 * c2) * Real.exp (4 * K), ?_⟩
  intro N hN ω hω T X hX hown hP j hj
  have hXi : ∀ i, ms (d0 N) (X i) ≤ Cx' := fun i => (hX i).trans (le_max_left _ _)
  have hL : 0 < 2 * Lb N := by have := Ht.pos N; omega
  have hss := substack_half (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X) (Mt.s0 N ω X) (2 * Lb N) hL hK hown hP
    j hj
  have oE := opG_gains (MG.e N ω hω) (hgE N hN) (hsE N hN) (htE N hN)
  have hs0 : mxs T (n N) (Mt.s0 N ω X) ≤ 2 * (CsE + CtE) * Cx' := by
    refine mxs_le (fun i => ?_) (by positivity)
    have h := oE.2.2 (X i)
    rw [Real.sq_sqrt (by positivity)] at h
    have e : (fun a => Mt.s0 N ω X i a) = Ops.linear (Mt.We.kf N)
        (fun a b => (Mt.We.W0' N ω a b + Mt.We.G N ω a b + Mt.We.ΔW N ω a b) - Mt.We.W0' N ω a b) (X i) :=
      linear_subW _ _ _ _
    show ms (n N) (fun a => Mt.s0 N ω X i a) ≤ _
    rw [e]
    exact h.trans (mul_le_mul_of_nonneg_left (hXi i) (by positivity))
  have e : (fun i a => Mt.fwd true N ω X j i a - Mt.fwd false N ω X j i a)
      = subs (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X) (Mt.s0 N ω X) j := by
    funext i a
    rw [Mt.fwd_trained, Mt.fwd_init]
    dsimp only
    rw [add_sub_cancel_left]
    rfl
  rw [e]
  refine hss.trans (mul_le_mul_of_nonneg_right ?_ (Real.exp_pos _).le)
  linarith

/-- **The trained transformer at alpha = 1/2 from the prop channel's cross bound.** For every network of the shape
    (`PNTf`) whose hypotheses `PTAdamW` hold with the branch multiplier k² = O(L^-1) (alpha = 1/2), learning rates whose
    steps have bounded gains (2 val mu + 2 val width ≤ 0, as the engine's L^-1/2 n^-1) and bounded gains' rates, on the
    operator-norm event E, and constants Cx, c2 and b ≥ 0: there is S such that at every width N ≥ 1, draw of E,
    length T and tokens with mean square ≤ Cx, if the own channels' depth sums are at most c2 and the prop channel's
    cumulative cross terms obey Σ_{j<J} ⟨S_j, k P_j⟩_n ≤ (b/2L) Σ_{j<J} √(mxs s_j) √(ms S_j) at every token
    (S_j = Σ_{l<j} k P_l), the trained stream stays within mxs ≤ S of the init stream at all 2L sublayers. -/
theorem tf_trained_half_cross (hr : ∀ a, 0 ≤ r a) {Mt : PNTf Ω d0 n m H D} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    {mu : Exp} (hmu : 2 * val A r mu + 2 * val A r (PreNorm.width 1) ≤ 0)
    (Ht : PTAdamW Mt Lb A r mu (PreNorm.depth (-1/2)) 0) (hop : PTHop Mt Lb E) (Cx c2 b : ℝ) (hb : 0 ≤ b) :
    ∃ S : ℝ, ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ (T : ℕ) (X : Fin T → Fin (d0 N) → ℝ), (∀ i, ms (d0 N) (X i) ≤ Cx) →
      (∀ j ≤ 2 * Lb N, Mt.kres N ^ 2 * mxs T (n N) (subsum (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X)
          (Mt.s0 N ω X) j 0)
        + Mt.kres N ^ 2 * mxs T (n N) (subsum (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X) (Mt.s0 N ω X) j 1)
        ≤ c2) →
      (∀ J ≤ 2 * Lb N, ∀ i, ∑ j ∈ range J, crossN (fun c => ∑ l ∈ range j, Mt.kres N * Mt.prop N ω X l i c)
          (fun c => Mt.kres N * Mt.prop N ω X j i c)
        ≤ b / ((2 * Lb N : ℕ) : ℝ) * ∑ j ∈ range J, Real.sqrt (mxs T (n N) (Mt.chg N ω X j))
          * Real.sqrt (ms (n N) (fun c => ∑ l ∈ range j, Mt.kres N * Mt.prop N ω X l i c))) →
      ∀ j ≤ 2 * Lb N, mxs T (n N) (fun i a => Mt.fwd true N ω X j i a - Mt.fwd false N ω X j i a) ≤ S := by
  obtain ⟨gW, sW, tW, bG, AG⟩ := ags_of_adamw Ht.attn hop.1
  rw [max_eq_left hmu, max_self] at AG
  obtain ⟨gE, sE, tE, gM, sM, tM, bM, MG⟩ := mgs_of_adamw hr Ht.mlp hop.2
  rw [max_eq_left hmu, max_self] at MG
  obtain ⟨Lφ, hφ⟩ := Ht.act
  have heps := Ht.heps
  obtain ⟨Cga, -, hga⟩ := AG.ug.bound0
  obtain ⟨Csa, -, hsa⟩ := AG.us.bound0
  obtain ⟨Cta, -, hta⟩ := AG.ut.bound0
  obtain ⟨Cba, -, hba⟩ := AG.ub.bound0_sq
  obtain ⟨Cgm, -, hgm⟩ := MG.ug.bound0
  obtain ⟨Csm, -, hsm⟩ := MG.us.bound0
  obtain ⟨Ctm, -, htm⟩ := MG.ut.bound0
  obtain ⟨Cbm, -, hbm⟩ := MG.ub.bound0_sq
  have hκ := ub_of_upper Ht.attn.hκ
  rw [val_one, mul_zero] at hκ
  obtain ⟨V, hV0, hV⟩ := UB.bound0_sq (q := fun N => |Mt.κ N| * n N)
    (hκ.of_le fun N _ => le_of_eq (by rw [mul_pow, sq_abs, mul_pow]))
  -- the branch multiplier: k² L at most Ck
  have hk : UB (fun N => Mt.kres N ^ 2 * (Lb N : ℝ)) 0 := by
    have a := ub_of_upper Ht.kres
    have b := ub_size Ht.hL
    rw [val_depth] at a
    exact (UB.mul a b (fun N _ => sq_nonneg _) (fun N _ => by positivity)).mono (by push_cast; linarith)
  obtain ⟨Ck, hCk, hCkN⟩ := hk.bound0
  set Ka := Mt.toPNAttn.envK Cga Csa Cta Cba
  set cs : AttnCfg := ⟨Mt.eps, V, 0, 0, 0, 0⟩
  set Km := mlpK Cgm Csm Ctm Cbm Lφ
  set mc : MlpCfg := ⟨Mt.eps, 0, 0⟩
  set Λ := Ka.Λ cs 1 H + Km.Λ mc
  have hΛ : 0 ≤ Λ := add_nonneg (Ka.Λ_nonneg cs 1 H heps) (Km.Λ_nonneg mc heps)
  set a := 2 * Ck * Λ
  have ha : 0 ≤ a := by positivity
  obtain ⟨S, hS⟩ := tf_trained_half_prefix hr Ht hop Cx c2 ((b + Real.sqrt (b ^ 2 + a)) ^ 2) (sq_nonneg _)
  refine ⟨S, ?_⟩
  intro N hN ω hω T X hX hown hcross j hj
  have hL : 0 < 2 * Lb N := by have := Ht.pos N; omega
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
  have hlip : ∀ l < 2 * Lb N, ∀ X' V, mxs T (n N) ((Mt.blocks T N ω l).db X' V 2) ≤ Λ * mxs T (n N) V :=
    fun l hl X' V => by
      have hV := mxs_nonneg V
      rcases Nat.even_or_odd' l with ⟨p, rfl | rfl⟩
      · have h := (hXs p (by omega) X' V).2.2.2
        rw [← alt_even (Mt.toPNAttn.sub Mt.eps T N ω)
          (fun l => mlpSub (Mt.mcfg N l) Mt.φ (Mt.mpar0 N ω l) (Mt.mpar1 N ω l)) p] at h
        exact h.trans (mul_le_mul_of_nonneg_right (by linarith [Km.Λ_nonneg mc heps]) hV)
      · have h := (hYs p (by omega) X' V).2.2.2
        rw [← alt_odd (Mt.toPNAttn.sub Mt.eps T N ω)
          (fun l => mlpSub (Mt.mcfg N l) Mt.φ (Mt.mpar0 N ω l) (Mt.mpar1 N ω l)) p] at h
        exact h.trans (mul_le_mul_of_nonneg_right (by linarith [Ka.Λ_nonneg cs 1 H heps]) hV)
  -- the diagonal: ms(k P_j) ≤ k² Λ mxs s_j ≤ (a / 2L) mxs s_j
  have hLR : (0 : ℝ) < ((2 * Lb N : ℕ) : ℝ) := by exact_mod_cast hL
  have hkL : Mt.kres N ^ 2 * Λ ≤ a / ((2 * Lb N : ℕ) : ℝ) := by
    rw [le_div_iff₀ hLR]
    have := hCkN N hN
    push_cast
    nlinarith [mul_le_mul_of_nonneg_right this hΛ]
  have hm : ∀ l < 2 * Lb N, ∀ i, ms (n N) (fun c => Mt.kres N * Mt.prop N ω X l i c)
      ≤ a / ((2 * Lb N : ℕ) : ℝ) * mxs T (n N) (Mt.chg N ω X l) := fun l hl i => by
    rw [ms_smul]
    have h1 := ms_le_mxs (Mt.prop N ω X l) i
    have h2 := hlip l hl (subx (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X) (Mt.s0 N ω X) l) (Mt.chg N ω X l)
    have hs := mxs_nonneg (Mt.chg N ω X l)
    calc Mt.kres N ^ 2 * ms (n N) (Mt.prop N ω X l i) ≤ Mt.kres N ^ 2 * (Λ * mxs T (n N) (Mt.chg N ω X l)) :=
          mul_le_mul_of_nonneg_left (h1.trans h2) (sq_nonneg _)
      _ = Mt.kres N ^ 2 * Λ * mxs T (n N) (Mt.chg N ω X l) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right hkL hs
  have hP := prefix_of_cross (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X) (Mt.s0 N ω X) (Mt.prop N ω X) hL ha
    hb hm hcross
  exact hS N hN ω hω T X hX hown hP j hj

end TensorEngine.Rules.TrainedDeep
