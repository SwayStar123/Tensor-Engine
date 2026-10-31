/- At zero learning rates an AdamNet is static (η = 0).

   Executed: no weight moves, so the pass, the rows and the vector parameters of step t are those of step 0
   (`run_W_zero`, `run_w_zero`, `pass_run_zero`, `reW_run_zero`).
   Program rows (u, z) (`Static`: the output of every matrix use and every moment at step t ≤ T equal those of step 0):
   every row expression is the same at every step (`reR_static`), a gradient history is constant, so the accumulated
   Adam update of an entry is t times its first step `adS₁` (`kern_static`, Align's `adS_const_hist`).
   Limit: the executed identity and the averaged limit (`AvgLimit`, A5's `avg_limit`) force the limit rows of the frozen
   ideal program to be static a.e. (`static_ae`), and the limit event of a use at step t to be t times the step-1
   direction `dir` a.e. (`zStar_static`), `dir` being Align's `ownVec` (`dir_fwd_eq_ownVec`, `dir_bwd_eq_ownVec`). -/
import TensorEngine.Proofs.AdamNet.Align
import TensorEngine.Proofs.AdamNet.Consistent

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type} [Fintype Tag] (net : Net Tag Mat Vec)

/-- Every group has learning rate 0. -/
structure Net.ZeroLr : Prop where
  mat : ∀ k, net.mlr k = 0
  vec : ∀ v, net.vlr v = 0

namespace Net

/-! ### Executed: no weight moves -/

section Executed

variable {net} {n : ℕ} (hz : net.ZeroLr) (W₀ : Mat → Fin n → Fin n → ℝ) (g : Vec → Fin n → ℝ)
include hz

/-- The matrices stay at their init. -/
theorem run_W_zero (hn : 0 < n) (t : ℕ) : (net.run W₀ g t).W = W₀ := by
  funext k i j
  rw [run_W net W₀ g hn, hz.mat k, zero_div, zero_mul, sub_zero]

/-- The vector parameters stay at their init. -/
theorem run_w_zero (hn : 0 < n) (t : ℕ) : (net.run W₀ g t).w = net.initVec g := by
  funext v i
  rw [run_w net W₀ g hn, hz.vec v, zero_mul, sub_zero]

/-- The weights of step t are those of step 0. -/
theorem run_static (hn : 0 < n) (t : ℕ) :
    (net.run W₀ g t).W = (net.run W₀ g 0).W ∧ (net.run W₀ g t).w = (net.run W₀ g 0).w :=
  ⟨(run_W_zero hz W₀ g hn t).trans (run_W_zero hz W₀ g hn 0).symm,
    (run_w_zero hz W₀ g hn t).trans (run_w_zero hz W₀ g hn 0).symm⟩

/-- **The forward-backward pass at step t is the pass at step 0.** -/
theorem pass_run_zero (hn : 0 < n) (t : ℕ) :
    net.pass (net.run W₀ g t).W (net.run W₀ g t).w = net.pass (net.run W₀ g 0).W (net.run W₀ g 0).w := by
  obtain ⟨hW, hw⟩ := run_static hz W₀ g hn t
  rw [hW, hw]

/-- Every row expression at step t is the one at step 0. -/
theorem reW_run_zero (hn : 0 < n) (t : ℕ) (e : RE Tag Vec) :
    net.reW (net.run W₀ g t).W (net.run W₀ g t).w e = net.reW (net.run W₀ g 0).W (net.run W₀ g 0).w e := by
  obtain ⟨hW, hw⟩ := run_static hz W₀ g hn t
  rw [hW, hw]

end Executed

/-! ### Program rows: static rows, constant gradient histories -/

lemma stepReg_acfg {net : Net Tag Mat Vec} (hreg : net.Reg) (hβ : 0 ≤ net.β₁ ∧ net.β₁ < 1) {ε : ℝ} (hε : 0 < ε) :
    StepReg (net.acfg ε) :=
  ⟨hβ.1, hβ.2, hreg.β₂pos.le, hreg.β₂lt, hε⟩

section Static

variable [Fintype Vec] {net} {T t : ℕ} {u z u' z' : ℕ → ℝ}

/-- The rows (u, z) are static up to step T: the output of every matrix use and every moment at a step t ≤ T are
    those of step 0. -/
def Static (net : Net Tag Mat Vec) (T : ℕ) (u z : ℕ → ℝ) : Prop :=
  (∀ t ≤ T, ∀ b k e, (net.ins b = .fwd k e ∨ net.ins b = .bwd k e) → u (net.slot b t) = u (net.slot b 0)) ∧
  ∀ t ≤ T, ∀ b e e', net.ins b = .mom e e' → z (net.slot b t) = z (net.slot b 0)

section Zero

variable (hz : net.ZeroLr) (hs : net.Static T u z) (ht : t ≤ T)
include hz hs ht

lemma fbR_static (b : Tag) : net.fbR u z t b = net.fbR u z 0 b := by
  rcases hi : net.ins b with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
  · simp only [fbR, hi, hz.mat k, zero_mul, sub_zero]
    exact hs.1 t ht b k e (Or.inl hi)
  · simp only [fbR, hi, hz.mat k, zero_mul, sub_zero]
    exact hs.1 t ht b k e (Or.inr hi)
  · simp only [fbR, hi]
  · simp only [fbR, hi]

omit hz in
lemma momR_static (b : Tag) : net.momR z t b = net.momR z 0 b := by
  rcases hi : net.ins b with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
  · simp only [momR, hi]
  · simp only [momR, hi]
  · simp only [momR, hi]
  · simp only [momR, hi]
    exact hs.2 t ht b e e' hi

/-- **Every row expression is the same at every step** (the vector parameters do not move either). -/
theorem reR_static (e : RE Tag Vec) : net.reR u z t e = net.reR u z 0 e := by
  have hw : ∀ v t, net.vparR u z v t = net.initR u v := fun v t => by
    rw [vparR_eq, hz.vec v, zero_mul, sub_zero]
  simp only [reR, hw, funext (fbR_static hz hs ht), funext (momR_static hs ht)]

end Zero

variable (hz : net.ZeroLr) (k : Mat) (hu : net.Static T u z) (hu' : net.Static T u' z') (ht : t ≤ T)
include hz hu hu' ht

/-- **The accumulated Adam update of an entry is t times its first step**: the gradient history is constant. -/
theorem kern_static (hc : StepReg (net.acfg (net.meps k))) :
    net.kern k t u z u' z' = t * adS₁ (net.acfg (net.meps k)) (net.mOuterR k 0 u z u' z') := by
  have hg : ∀ r ≤ T, net.mOuterR k r u z u' z' = net.mOuterR k 0 u z u' z' := fun r hr => by
    simp only [mOuterR, reR_static hz hu hr, reR_static hz hu' hr]
  unfold kern accUpd
  have hs : ∀ s : Fin t, AdamMlp.adS (net.acfg (net.meps k)) (fun r : Fin (s + 1) => net.mOuterR k r u z u' z') =
      adS₁ (net.acfg (net.meps k)) (net.mOuterR k 0 u z u' z') := fun s => by
    have : (fun r : Fin (s + 1) => net.mOuterR k r u z u' z') = fun _ => net.mOuterR k 0 u z u' z' :=
      funext fun r => hg r (by omega)
    rw [this, adS_const_hist _ hc, adS₁_eq _ hc]
  simp only [hs, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]

end Static

/-! ### Limit: the frozen ideal program is static -/

section Limit

variable [Fintype Vec] [Fintype Mat] {net}

/-- The averaged limit of the executed network at horizon T for the outer functions Of: A5's `avg_limit`
    (`Of = net.Ostar T`), the one limit fact used here. -/
def AvgLimit (net : Net Tag Mat Vec) (T : ℕ) (Of : net.OuterFns) : Prop :=
  ∀ {D : ℕ} (sel : Fin D → RE Tag Vec × ℕ), (∀ d, (sel d).1.Reg net.Bdd ∧ (sel d).2 ≤ T) →
    ∀ {f : (Fin D → ℝ) → ℝ} {L : ℝ}, PseudoLipschitz f L 1 →
      InProb.ToConst (M := net.nMat T)
        (fun n Ws =>
          (∑ i, f fun d => net.reW (net.exRun T Ws (sel d).2).W (net.exRun T Ws (sel d).2).w (sel d).1 i) / n)
        (∫ ξ, f (fun d => net.reR (net.uStar T Of ξ) (net.zStar T Of ξ) (sel d).2 (sel d).1) ∂(stdPi (net.K T)))

lemma eq_zero_of_toConst {M : ℕ} {X : InProb.RV M} {c : ℝ} (hc : InProb.ToConst X c) (h : ∀ n Ws, X n Ws = 0) :
    c = 0 :=
  le_antisymm (InProb.le_of_toConst hc (InProb.toConst_const 0) fun n Ws => (h n Ws).le)
    (InProb.le_of_toConst (InProb.toConst_const 0) hc fun n Ws => (h n Ws).ge)

lemma pl_sq_sub : ∃ L, PseudoLipschitz (fun x : Fin 2 → ℝ => (x 0 - x 1) ^ 2) L 1 := by
  have h : PseudoLipschitz (fun x : Fin 2 → ℝ => x 0 - x 1) 2 0 := fun x y => by
    have h0 : |x 0 - y 0| ≤ ‖x - y‖ := by simpa using norm_le_pi_norm (x - y) 0
    have h1 : |x 1 - y 1| ≤ ‖x - y‖ := by simpa using norm_le_pi_norm (x - y) 1
    calc |x 0 - x 1 - (y 0 - y 1)| = |(x 0 - y 0) - (x 1 - y 1)| := by ring_nf
      _ ≤ |x 0 - y 0| + |x 1 - y 1| := abs_sub _ _
      _ ≤ 2 * (1 + ‖x‖ + ‖y‖) ^ 0 * ‖x - y‖ := by
        rw [pow_zero]
        linarith
  exact ⟨_, h.sq⟩

variable {T t : ℕ} {Of : net.OuterFns}

/-- **The limit rows of a regular expression are the same at every step, a.e.**: the executed network is static
    (`reW_run_zero`), so the averages of (row_t − row_0)² vanish, so does their limit. -/
theorem rows_static_ae (hreg : net.Reg) (hO : net.OuterPL Of) (hz : net.ZeroLr) (hA : net.AvgLimit T Of)
    {e : RE Tag Vec} (he : e.Reg net.Bdd) (ht : t ≤ T) :
    ∀ᵐ ξ ∂(stdPi (net.K T)), net.reR (net.uStar T Of ξ) (net.zStar T Of ξ) t e =
      net.reR (net.uStar T Of ξ) (net.zStar T Of ξ) 0 e := by
  have hP : ∀ s, Plx fun ξ => net.reR (net.uStar T Of ξ) (net.zStar T Of ξ) s e := fun s =>
    net.genPL_reR hreg s he _ _ _ (plx_uStar hreg T hO) (plx_zStar hreg T hO)
  obtain ⟨L, hL⟩ := pl_sq_sub
  have hc := hA (D := 2) ![(e, t), (e, 0)] (fun d => by fin_cases d <;> simp [he, ht]) hL
  have h0 := eq_zero_of_toConst hc fun n Ws => by
    refine div_eq_zero_iff.2 (Or.inl (sum_eq_zero fun i _ => ?_))
    have := reW_run_zero hz (net.W0 T Ws) (net.g0 T Ws) (Fin.pos i) t e
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, exRun, this, sub_self]
    norm_num
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one] at h0
  have hd : Plx fun ξ => net.reR (net.uStar T Of ξ) (net.zStar T Of ξ) t e -
      net.reR (net.uStar T Of ξ) (net.zStar T Of ξ) 0 e := (hP t).sub (hP 0)
  have hint : Integrable (fun ξ => (net.reR (net.uStar T Of ξ) (net.zStar T Of ξ) t e -
      net.reR (net.uStar T Of ξ) (net.zStar T Of ξ) 0 e) ^ 2) (stdPi (net.K T)) := by
    simpa only [sq] using integrable_mul_plx hd hd
  filter_upwards [(integral_eq_zero_iff_of_nonneg (fun ξ => sq_nonneg _) hint).1 h0] with ξ hξ
  exact sub_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 hξ)

/-- The expression reading the moment of instruction b. -/
def momExp (b : Tag) : RE Tag Vec := .scl (k := 1) (fun m => m 0) (fun _ => b) (.cst 1)

omit [Fintype Vec] [Fintype Mat] in
lemma reg_momExp (b : Tag) : (momExp b : RE Tag Vec).Reg net.Bdd :=
  ⟨⟨1, 0, pseudoLipschitz_coord 0⟩, trivial⟩

omit [Fintype Mat] in
/-- The row of a matrix use is its G-var (zero lr). -/
lemma reR_row_use (hz : net.ZeroLr) {u z : ℕ → ℝ} {b : Tag} {k : Mat} {e : RE Tag Vec} {t : ℕ}
    (h : net.ins b = .fwd k e ∨ net.ins b = .bwd k e) : net.reR u z t (.row b) = u (net.slot b t) := by
  unfold reR ev RE.eval
  rw [rowVal]
  rcases h with h | h
  · simp only [h, fbR, hz.mat k, zero_mul, sub_zero]
  · simp only [h, fbR, hz.mat k, zero_mul, sub_zero]

omit [Fintype Mat] in
lemma reR_momExp {u z : ℕ → ℝ} {b : Tag} {e e' : RE Tag Vec} {t : ℕ} (h : net.ins b = .mom e e') :
    net.reR u z t (momExp b) = z (net.slot b t) := by
  simp only [reR, ev, momExp, RE.eval, mul_one, momR, h]

variable (hreg : net.Reg) (hO : net.OuterPL Of) (hz : net.ZeroLr) (hA : net.AvgLimit T Of)
include hreg hO hz hA

/-- **The limit rows of the frozen ideal program are static, a.e.**: the G-var of every matrix use and every moment at
    a step t ≤ T equal those of step 0. -/
theorem static_ae : ∀ᵐ ξ ∂(stdPi (net.K T)), net.Static T (net.uStar T Of ξ) (net.zStar T Of ξ) := by
  have h1 := ae_all_iff.2 fun p : Fin (T + 1) × Tag =>
    rows_static_ae hreg hO hz hA (e := .row p.2) trivial (t := p.1) (Nat.lt_succ_iff.1 p.1.2)
  have h2 := ae_all_iff.2 fun p : Fin (T + 1) × Tag =>
    rows_static_ae hreg hO hz hA (e := momExp p.2) (reg_momExp p.2) (t := p.1) (Nat.lt_succ_iff.1 p.1.2)
  filter_upwards [h1, h2] with ξ hξ1 hξ2
  refine ⟨fun t ht b k e hb => ?_, fun t ht b e e' hb => ?_⟩
  · have := hξ1 (⟨t, Nat.lt_succ_of_le ht⟩, b)
    simpa only [reR_row_use hz hb] using this
  · have := hξ2 (⟨t, Nat.lt_succ_of_le ht⟩, b)
    simpa only [reR_momExp hb] using this

omit hreg hO hz hA in
/-- The limit event of a moment is the stored moment. -/
lemma zStar_mom {a : Tag} {e e' : RE Tag Vec} (h : net.ins a = .mom e e') (t : ℕ) (ξ : Fin (net.K T) → ℝ) :
    net.zStar T Of ξ (net.slot a t) = net.mStar T Of (net.slot a t) := by
  show net.idealZ Of (net.uStar T Of ξ) (net.mStar T Of) (net.slot a t) = _
  rw [idealZ_eq]
  simp only [evIdeal, lab_slot, h]

/-- **The limit moments are the same at every step**: `momR (mStar) t a = momR (mStar) 0 a`. -/
theorem momR_mStar_static (ht : t ≤ T) (a : Tag) : net.momR (net.mStar T Of) t a = net.momR (net.mStar T Of) 0 a := by
  obtain ⟨ξ, hξ⟩ := (static_ae hreg hO hz hA).exists
  rcases hi : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
  · simp only [momR, hi]
  · simp only [momR, hi]
  · simp only [momR, hi]
  · simp only [momR, hi]
    rw [← zStar_mom hi t ξ, ← zStar_mom hi 0 ξ]
    exact hξ.2 t ht a e e' hi

omit hreg hO hz hA in
/-- The step-s limit row of the expressions f at the Gaussian row ξ. -/
abbrev rowsAt (T : ℕ) (Of : net.OuterFns) (s : ℕ) {P : ℕ} (f : Fin P → RE Tag Vec) (ξ : Fin (net.K T) → ℝ)
    (p : Fin P) : ℝ :=
  net.reR (net.uStar T Of ξ) (net.zStar T Of ξ) s (f p)

omit hreg hO hz hA in
/-- The step-0 entry (ξ, ξ') of the gradient of matrix k between two limit rows: Σ_p l_p(ξ) r_p(ξ'). -/
abbrev entry0 (T : ℕ) (Of : net.OuterFns) (k : Mat) (ξ ξ' : Fin (net.K T) → ℝ) : ℝ :=
  net.mOuterR k 0 (net.uStar T Of ξ) (net.zStar T Of ξ) (net.uStar T Of ξ') (net.zStar T Of ξ')

omit hreg hO hz hA in
/-- **The step-1 direction** of a use of matrix k on e (`tr`: transposed) at the limit row ξ:
    E_ξ' [adS₁(entry of the step-0 gradient) · input e at step 0]. The own update of the use at step t is t η times it
    at η = 0. -/
def dir (T : ℕ) (Of : net.OuterFns) (k : Mat) (tr : Bool) (e : RE Tag Vec) (ξ : Fin (net.K T) → ℝ) : ℝ :=
  ∫ ξ', adS₁ (net.acfg (net.meps k)) (if tr then entry0 T Of k ξ' ξ else entry0 T Of k ξ ξ') *
    net.reR (net.uStar T Of ξ') (net.zStar T Of ξ') 0 e ∂(stdPi (net.K T))

/-- **At zero lr the limit event of a use at step t is t times the step-1 direction, a.e.** (the limit of the own
    update divided by lr). -/
theorem zStar_static (hcons : net.Consistent T Of) (hβ : 0 ≤ net.β₁ ∧ net.β₁ < 1) {a : Tag} {k : Mat}
    {e : RE Tag Vec} {tr : Bool} (h : net.ins a = .fwd k e ∧ tr = false ∨ net.ins a = .bwd k e ∧ tr = true)
    (ht : t ≤ T) :
    ∀ᵐ ξ ∂(stdPi (net.K T)), net.zStar T Of ξ (net.slot a t) = t * net.dir T Of k tr e ξ := by
  have hst := static_ae hreg hO hz hA
  have hc := stepReg_acfg hreg hβ (hreg.meps k)
  filter_upwards [hst] with ξ hξ
  have h1 : net.zStar T Of ξ (net.slot a t) = ∫ ξ', net.oQ k t
      (net.oRow k tr e t (net.uStar T Of ξ) (net.zStar T Of ξ))
      (net.oRow k tr e t (net.uStar T Of ξ') (net.zStar T Of ξ')) ∂(stdPi (net.K T)) := idealZ_use hcons h _ _
  rw [h1, dir, ← integral_const_mul]
  refine integral_congr_ae (hst.mono fun ξ' hξ' => ?_)
  rcases h with ⟨_, rfl⟩ | ⟨_, rfl⟩
  · simp only [Bool.false_eq_true, ↓reduceIte]
    rw [oQ_fwd, kern_static hz k hξ hξ' ht hc, reR_static hz hξ' ht]
    ring
  · simp only [↓reduceIte]
    rw [oQ_bwd, kern_static hz k hξ' hξ ht hc, reR_static hz hξ' ht]
    ring

/-- **The limit own-update energy at zero lr is t² times that of the step-1 direction.** -/
theorem integral_zStar_sq (hcons : net.Consistent T Of) (hβ : 0 ≤ net.β₁ ∧ net.β₁ < 1) {a : Tag} {k : Mat}
    {e : RE Tag Vec} {tr : Bool} (h : net.ins a = .fwd k e ∧ tr = false ∨ net.ins a = .bwd k e ∧ tr = true)
    (ht : t ≤ T) :
    ∫ ξ, net.zStar T Of ξ (net.slot a t) ^ 2 ∂(stdPi (net.K T)) =
      t ^ 2 * ∫ ξ, net.dir T Of k tr e ξ ^ 2 ∂(stdPi (net.K T)) := by
  rw [← integral_const_mul]
  exact integral_congr_ae ((zStar_static hreg hO hz hA hcons hβ h ht).mono fun ξ hξ => by
    beta_reduce
    rw [hξ, mul_pow])

omit hz hA in
/-- The step-s limit rows of finitely many regular expressions are square-integrable. -/
lemma l2Vec_rows (s : ℕ) {P : ℕ} {f : Fin P → RE Tag Vec} (hf : ∀ p, (f p).Reg net.Bdd) :
    L2Vec (stdPi (net.K T)) (net.rowsAt T Of s f) := by
  have hP : ∀ p, Plx fun ξ => net.rowsAt T Of s f ξ p := fun p =>
    net.genPL_reR hreg s (hf p) _ _ _ (plx_uStar hreg T hO) (plx_zStar hreg T hO)
  have hcont : ∀ p, Continuous fun ξ => net.rowsAt T Of s f ξ p := fun p => by
    obtain ⟨L, q, hL⟩ := (hP p).pl
    exact hL.continuous
  refine ⟨Measurable.of_eval fun p => (hcont p).measurable, fun p => ?_⟩
  rw [memLp_two_iff_integrable_sq (hcont p).aestronglyMeasurable]
  simpa only [sq] using integrable_mul_plx (hP p) (hP p)

omit hz hA in
/-- **Some own-update vector coordinate has positive energy** when Σ_pq E[L_p L_q] E[R_p R_q] > 0 for the step-0
    limit rows L = fl, R = fr (Align's `integral_ownVec_sq_pos`, coordinatewise). -/
theorem exists_ownVec_sq_pos {P : ℕ} {fl fr : Fin P → RE Tag Vec} (hfl : ∀ p, (fl p).Reg net.Bdd)
    (hfr : ∀ p, (fr p).Reg net.Bdd) {c : AdamMlp.Cfg} (hc : StepReg c)
    (hpos : 0 < ∑ p, ∑ q, (∫ ξ, net.rowsAt T Of 0 fl ξ p * net.rowsAt T Of 0 fl ξ q ∂(stdPi (net.K T))) *
      ∫ ξ, net.rowsAt T Of 0 fr ξ p * net.rowsAt T Of 0 fr ξ q ∂(stdPi (net.K T))) :
    ∃ p, 0 < ∫ ξ, ownVec c (stdPi (net.K T)) (net.rowsAt T Of 0 fl) (net.rowsAt T Of 0 fr) ξ p ^ 2
      ∂(stdPi (net.K T)) := by
  have hL := l2Vec_rows hreg hO (T := T) (Of := Of) 0 hfl
  have hR := l2Vec_rows hreg hO (T := T) (Of := Of) 0 hfr
  have hsum := integral_ownVec_sq_pos hc hL hR hpos
  have hint : ∀ p, Integrable
      (fun ξ => ownVec c (stdPi (net.K T)) (net.rowsAt T Of 0 fl) (net.rowsAt T Of 0 fr) ξ p ^ 2)
      (stdPi (net.K T)) := fun p =>
    Integrable.of_bound ((measurable_ownVec hc hL hR p).pow_const 2).aestronglyMeasurable
      ((∫ ξ', |net.rowsAt T Of 0 fr ξ' p| ∂(stdPi (net.K T))) ^ 2) (Filter.Eventually.of_forall fun ξ => by
        rw [Real.norm_eq_abs, abs_pow]
        exact pow_le_pow_left₀ (abs_nonneg _) (abs_ownVec_le hc hR ξ p) 2)
  rw [integral_finsetSum _ fun p _ => hint p] at hsum
  by_contra hne
  simp only [not_exists, not_lt] at hne
  exact absurd hsum (not_lt.2 (sum_nonpos fun p _ => hne p))

omit hreg hO hz hA in
/-- **A forward use on the input r_p: its step-1 direction is Align's own-update vector** of the gradient factors
    L = (l_q at step 0), R = (r_q at step 0), at coordinate p. -/
theorem dir_fwd_eq_ownVec (k : Mat) (p : Fin (net.oP k)) (ξ : Fin (net.K T) → ℝ) :
    net.dir T Of k false ((net.mgrad k).r p) ξ = ownVec (net.acfg (net.meps k)) (stdPi (net.K T))
      (net.rowsAt T Of 0 (net.mgrad k).l) (net.rowsAt T Of 0 (net.mgrad k).r) ξ p := by
  unfold dir ownVec
  simp only [Bool.false_eq_true, ↓reduceIte]
  rfl

omit hreg hO hz hA in
/-- **A transposed use on the input l_p: its step-1 direction is Align's own-update vector with the roles of L and R
    exchanged.** -/
theorem dir_bwd_eq_ownVec (k : Mat) (p : Fin (net.oP k)) (ξ : Fin (net.K T) → ℝ) :
    net.dir T Of k true ((net.mgrad k).l p) ξ = ownVec (net.acfg (net.meps k)) (stdPi (net.K T))
      (net.rowsAt T Of 0 (net.mgrad k).r) (net.rowsAt T Of 0 (net.mgrad k).l) ξ p := by
  unfold dir ownVec
  simp only [↓reduceIte]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ' => ?_)
  simp only [entry0, mOuterR, pairing, rowsAt]
  simp only [mul_comm]

end Limit

end Net

end TensorEngine.Programs.AdamNet
