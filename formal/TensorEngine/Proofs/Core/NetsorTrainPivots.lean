/- The trained tape's pivots at T = 2 (P487 Theorem 1). A step-1 forward use of a trained matrix reads its init input
   moved along a fresh row coordinate (an earlier trained G-var's step-1 coordinate, or, for a column-only
   pre-activation, a marked backward G-var's init coordinate through the columns' common gradient, scaled by the rate
   sum of (8)), so its input is no multiple of its init input's and its limit pivot is nonzero (`pivot_ne_of_indep`).
   Every other stage a later use divides by is an init stage (`Prog.pivot_pos`, `Prog.bwd_pivot`) or a moment stage,
   whose empirical pivot is zero. -/
import TensorEngine.Proofs.Core.NetsorSeed
import TensorEngine.Proofs.Core.NetsorTrainBackward

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

/-- `f` is affine in coordinate `t`, with slope `s ξ` at `ξ`. -/
def AffIn {a : ℕ} (t : Fin a) (f s : (Fin a → ℝ) → ℝ) : Prop :=
  ∀ ξ x, f (Function.update ξ t x) = f ξ + s ξ * (x - ξ t)

theorem AffIn.add {a : ℕ} {t : Fin a} {f g s r : (Fin a → ℝ) → ℝ} (hf : AffIn t f s) (hg : AffIn t g r) :
    AffIn t (fun ξ => f ξ + g ξ) fun ξ => s ξ + r ξ := fun ξ x => by
  show f _ + g _ = _
  rw [hf, hg]
  ring

/-- A product with a function that does not read `t`. -/
theorem AffIn.mul_free {a : ℕ} {t : Fin a} {f s c : (Fin a → ℝ) → ℝ} (hf : AffIn t f s) (hc : AffIn t c 0) :
    AffIn t (fun ξ => c ξ * f ξ) fun ξ => c ξ * s ξ := fun ξ x => by
  show c _ * f _ = _
  rw [hf, hc]
  simp only [Pi.zero_apply, zero_mul, add_zero]
  ring

theorem AffIn.list_sum {a : ℕ} {t : Fin a} {α : Type*} (l : List α) {f s : α → (Fin a → ℝ) → ℝ}
    (h : ∀ x ∈ l, AffIn t (f x) (s x)) :
    AffIn t (fun ξ => (l.map fun x => f x ξ).sum) fun ξ => (l.map fun x => s x ξ).sum := by
  induction l with
  | nil => exact fun ξ x => by simp
  | cons y l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (h y (by simp)).add (ih fun x hx => h x (by simp [hx]))

/-- A nonconstant continuous map of a function affine in coordinate `t`, with nonzero slope on a set of positive
    measure, is not a.e. equal to a function that does not read `t`. -/
theorem comp_ne_ae {a : ℕ} (t : Fin a) {F : ℝ → ℝ} (hF : Continuous F) (hnc : ∀ γ, ∃ y, F y ≠ γ)
    {f g s : (Fin a → ℝ) → ℝ} (hf : Measurable f) (hg : Measurable g) (haf : AffIn t f s) (hgt : AffIn t g 0)
    (hA : stdPi a {ξ | s ξ ≠ 0} ≠ 0) : ¬ (fun ξ => F (f ξ)) =ᵐ[stdPi a] g := by
  have hu : ∀ c : ℝ, Measurable fun ξ : Fin a → ℝ => Function.update ξ t c := fun c => measurable_update_left
  have hset : {ξ | s ξ ≠ 0} = {ξ | f (Function.update ξ t 1) ≠ f (Function.update ξ t 0)} := by
    ext ξ
    simp only [Set.mem_ofPred_eq, ne_eq, haf ξ]
    constructor <;> intro h h' <;> apply h
    · linarith
    · simp [h']
  rw [hset] at hA
  rw [Filter.EventuallyEq, ae_iff]
  have hS : MeasurableSet {ξ | ¬ F (f ξ) = g ξ} := (measurableSet_eq_fun (hF.measurable.comp hf) hg).compl
  have hAm : MeasurableSet {ξ | f (Function.update ξ t 1) ≠ f (Function.update ξ t 0)} :=
    (measurableSet_eq_fun (hf.comp (hu 1)) (hf.comp (hu 0))).compl
  refine stdPi_pos_of_sections t hS hAm (fun ξ x => by simp) hA fun ξ hξ => ?_
  have hs : s ξ ≠ 0 := fun h0 => hξ (by simp [haf ξ, h0])
  obtain ⟨y, hy⟩ := hnc (g ξ)
  have hsec : {x : ℝ | Function.update ξ t x ∈ {ξ | ¬ F (f ξ) = g ξ}} =
      {x | F (f ξ + s ξ * (x - ξ t)) ≠ g ξ} := by
    ext x
    have := hgt ξ x
    simp only [Pi.zero_apply, zero_mul, add_zero] at this
    simp [haf ξ x, this]
  rw [hsec]
  refine (IsOpen.measure_pos volume (isOpen_ne_fun (hF.comp (continuous_const.add
    (continuous_const.mul (continuous_id.sub continuous_const)))) continuous_const) ⟨ξ t + (y - f ξ) / s ξ, ?_⟩).ne'
  show F (f ξ + s ξ * (ξ t + (y - f ξ) / s ξ - ξ t)) ≠ g ξ
  rwa [add_sub_cancel_left, mul_div_cancel₀ _ hs, add_sub_cancel]

/-- A function affine in `t`, with nonzero slope on a set of positive measure, lies in an open set holding 1 with
    positive probability. -/
theorem stdPi_aff_mem_pos {a : ℕ} (t : Fin a) {f s : (Fin a → ℝ) → ℝ} (hf : Measurable f) (haf : AffIn t f s)
    (hA : stdPi a {ξ | s ξ ≠ 0} ≠ 0) {U : Set ℝ} (hU : IsOpen U) (h1 : (1 : ℝ) ∈ U) : stdPi a {ξ | f ξ ∈ U} ≠ 0 := by
  have hu : ∀ c : ℝ, Measurable fun ξ : Fin a → ℝ => Function.update ξ t c := fun c => measurable_update_left
  have hset : {ξ | s ξ ≠ 0} = {ξ | f (Function.update ξ t 1) ≠ f (Function.update ξ t 0)} := by
    ext ξ
    simp only [Set.mem_ofPred_eq, ne_eq, haf ξ]
    constructor <;> intro h h' <;> apply h
    · linarith
    · simp [h']
  rw [hset] at hA
  refine stdPi_pos_of_sections t (hf hU.measurableSet)
    (measurableSet_eq_fun (hf.comp (hu 1)) (hf.comp (hu 0))).compl (fun ξ x => by simp) hA fun ξ hξ => ?_
  have hs : s ξ ≠ 0 := fun h0 => hξ (by simp [haf ξ, h0])
  have hsec : {x : ℝ | Function.update ξ t x ∈ {ξ | f ξ ∈ U}} = (fun x => f ξ + s ξ * (x - ξ t)) ⁻¹' U := by
    ext x
    simp [haf ξ x]
  rw [hsec]
  refine (IsOpen.measure_pos volume (hU.preimage (continuous_const.add (continuous_const.mul
    (continuous_id.sub continuous_const)))) ⟨ξ t + (1 - f ξ) / s ξ, ?_⟩).ne'
  show f ξ + s ξ * (ξ t + (1 - f ξ) / s ξ - ξ t) ∈ U
  rwa [add_sub_cancel_left, mul_div_cancel₀ _ hs, add_sub_cancel]

theorem AffIn.of_eq {a : ℕ} {t : Fin a} {f f' s : (Fin a → ℝ) → ℝ} (h : ∀ ξ, f ξ = f' ξ) (hf : AffIn t f' s) :
    AffIn t f s := fun ξ x => by rw [h, h, hf]

theorem AffIn.add_free {a : ℕ} {t : Fin a} {f g s : (Fin a → ℝ) → ℝ} (hf : AffIn t f s) (hg : AffIn t g 0) :
    AffIn t (fun ξ => f ξ + g ξ) s := fun ξ x => by
  have := (hf.add hg) ξ x
  simpa using this

/-- A sum over distinct leaves, one affine in `t` with constant slope and the rest free of `t`, has that slope. -/
theorem AffIn.unique_leaf {a : ℕ} {t : Fin a} {α : Type*} [DecidableEq α] {l : List α} (hl : l.Nodup) {x0 : α}
    (hx0 : x0 ∈ l) {F : α → (Fin a → ℝ) → ℝ} {c : ℝ} (h0 : AffIn t (F x0) fun _ => c)
    (hfree : ∀ x ∈ l, x ≠ x0 → AffIn t (F x) 0) : AffIn t (fun ξ => (l.map fun x => F x ξ).sum) fun _ => c := by
  have h := AffIn.list_sum l (s := fun x _ => if x = x0 then c else 0) fun x hx => by
    by_cases he : x = x0
    · subst he
      simpa using h0
    · simp only [he, ite_false]
      exact hfree x hx he
  have hs : (l.map fun x => if x = x0 then c else 0).sum = c := by
    rw [List.sum_map_eq_nsmul_single x0 _ fun x' hx' _ => by simp [hx'], List.count_eq_one_of_mem hl hx0]
    simp
  intro ξ x
  have := h ξ x
  simp only [hs] at this
  exact this

end TensorEngine.Programs.GenX.NonSmooth

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX TensorEngine.Programs.GenX.ParamControlled
  TensorEngine.Programs.GenX.NonSmooth TensorEngine.Rate

variable {p : Prog} {μ : Model}

/-- (8) for input `x` with leaves below `b`: a pre-activation that, through at most one map, reads only columns
    `c q * v w` has a nonzero rate sum Σ η_q κ_q²; the column's constant indexes both κ and η (`Prog.vecGrad`). -/
def Prog.RateOk (p : Prog) (μ : Model) (x : Expr) (b : ℕ) : Prop :=
  ∀ l, x.preArg.leaves p.params.length p.vecs.length b = some l → (∀ e ∈ l, e.key.1 = true) →
    (l.map fun e => match e with | .mul (.c q) _ => μ.η q * μ.κ q ^ 2 | _ => 0).sum ≠ 0

/-- **(8)** (P487): every forward instruction whose matrix has a transposed use satisfies `RateOk`. Sufficient, not
    necessary (P487 Theorem 3). -/
def Prog.RateNondeg (p : Prog) (μ : Model) : Prop :=
  ∀ k i, k < p.forward → p.instrs[k]? = some i → (p.useOf i.mat true).isSome → p.RateOk μ i.input k

/-- (8) holds for every input when every learning rate has one sign. -/
theorem Prog.rateOk_of_sign (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    (hη : (∀ q < p.params.length, 0 < μ.η q) ∨ ∀ q < p.params.length, μ.η q < 0) (x : Expr) (b : ℕ) :
    p.RateOk μ x b := by
  intro l hl hcol
  obtain ⟨hne, hv⟩ := Expr.leaves_valid hl
  have hterm : ∀ x ∈ l, ∃ q < p.params.length,
      (match x with | .mul (.c q) _ => μ.η q * μ.κ q ^ 2 | _ => 0) = μ.η q * μ.κ q ^ 2 := fun x hx => by
    rcases hv x hx with ⟨j, -, rfl⟩ | ⟨q, hq, w, -, rfl⟩
    · simpa [Expr.key] using hcol _ hx
    · exact ⟨q, hq, rfl⟩
  rcases hη with hη | hη
  · refine (List.sum_pos _ (fun y hy => ?_) (by simpa using hne)).ne'
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
    obtain ⟨q, hq, he⟩ := hterm x hx
    have := hκ q hq
    rw [he]
    exact mul_pos (hη q hq) (by positivity)
  · refine (neg_pos.1 ?_).ne
    rw [List.sum_neg, List.map_map]
    refine List.sum_pos _ (fun y hy => ?_) (by simpa using hne)
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
    obtain ⟨q, hq, he⟩ := hterm x hx
    have := hκ q hq
    simp only [Function.comp_apply, he, neg_pos]
    exact mul_neg_of_neg_of_pos (hη q hq) (by positivity)

/-- (8) holds when every learning rate has one sign. -/
theorem Prog.rateNondeg_of_sign (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    (hη : (∀ q < p.params.length, 0 < μ.η q) ∨ ∀ q < p.params.length, μ.η q < 0) : p.RateNondeg μ :=
  fun _ i _ _ _ => p.rateOk_of_sign hκ hη i.input _

/-- (8) holds when every learning rate is nonzero and every column-only pre-activation reads one column (no bias). -/
theorem Prog.rateNondeg_of_single (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) (hη : ∀ q < p.params.length, μ.η q ≠ 0)
    (h1 : ∀ k i l, k < p.forward → p.instrs[k]? = some i →
      i.input.preArg.leaves p.params.length p.vecs.length k = some l → (∀ e ∈ l, e.key.1 = true) → l.length = 1) :
    p.RateNondeg μ := by
  intro k i hk hi hb l hl hcol
  obtain ⟨x, rfl⟩ := List.length_eq_one_iff.1 (h1 k i l hk hi hl hcol)
  rcases (Expr.leaves_valid hl).2 x (by simp) with ⟨j, -, rfl⟩ | ⟨q, hq, w, -, rfl⟩
  · simp [Expr.key] at hcol
  · simpa using mul_ne_zero (hη q hq) (pow_ne_zero 2 (hκ q hq))

theorem Kernel.fn_zero (k : Kernel) : k.fn 0 = 0 := by
  cases k <;> simp [Kernel.fn, Ops.relu_real, Ops.tanhAct_real, Ops.silu_real]

/-- A forward input's map: its kernel, or the identity. -/
def Expr.preMap : Expr → ℝ → ℝ
  | .act k _ => k.fn
  | _ => id

theorem Expr.preMap_cont (x : Expr) : Continuous x.preMap ∧ ∀ γ, ∃ y, x.preMap y ≠ γ := by
  cases x with
  | act k e =>
    refine ⟨k.fn_continuous, fun γ => ?_⟩
    by_cases h : k.fn 0 = γ
    · exact ⟨1, fun h1 => k.fn_one_ne (h1.trans (h.symm.trans k.fn_zero))⟩
    · exact ⟨0, h⟩
  | _ => exact ⟨continuous_id, fun γ => ⟨γ + 1, by simp [Expr.preMap]⟩⟩

/-- The derivative of a forward input's map (1 without one). -/
def Expr.preDer : Expr → ℝ → ℝ
  | .act k _ => k.vjp 1
  | _ => fun _ => 1

theorem Expr.preDer_open (x : Expr) : ∃ U : Set ℝ, IsOpen U ∧ (1 : ℝ) ∈ U ∧ ∀ y ∈ U, x.preDer y ≠ 0 := by
  cases x with
  | act k e => exact k.gate_open
  | _ => exact ⟨Set.univ, isOpen_univ, trivial, fun _ _ => one_ne_zero⟩

/-- A column gradient (`Expr.colGrad`) is a marked G-var's init row times the derivative of the input's map. -/
theorem Prog.colGrad_eval (d : ℕ) {ok : ℕ → Bool} {x g : Expr} (h : x.colGrad ok g = true) :
    ∃ j, ok j = true ∧ ∀ u m r,
      (p.lower d g).eval μ u m r = u (p.gStage d j) * x.preDer ((p.lower d x.preArg).eval μ u m r) := by
  cases x with
  | act f e =>
    cases g with
    | vjp f' dy e' =>
      cases dy with
      | g j =>
        simp only [Expr.colGrad, Bool.and_eq_true, decide_eq_true_eq] at h
        obtain ⟨⟨rfl, rfl⟩, hj⟩ := h
        refine ⟨j, hj, fun u m r => ?_⟩
        simp only [Prog.lower, Term.eval, Expr.preDer, Expr.preArg]
        exact Kernel.vjp_mul _ _ _
      | _ => simp [Expr.colGrad] at h
    | _ => simp [Expr.colGrad] at h
  | _ =>
    cases g with
    | g j => exact ⟨j, by simpa [Expr.colGrad] using h, fun u m r => by simp [Prog.lower, Term.eval, Expr.preDer]⟩
    | _ => simp [Expr.colGrad] at h

theorem Prog.exprAt_pre (d T t : ℕ) (x : Expr) (u m : ℕ → ℝ) (r : ℕ) :
    (p.exprAt d T t x).eval μ u m r = x.preMap ((p.exprAt d T t x.preArg).eval μ u m r) := by
  cases x <;> simp [Expr.preArg, Expr.preMap, Prog.exprAt_act, Term.eval]

theorem Prog.leaves_evalAt (d T t : ℕ) {np nv b : ℕ} {e : Expr} {l : List Expr} (h : e.leaves np nv b = some l)
    (u m : ℕ → ℝ) (r : ℕ) :
    (p.exprAt d T t e).eval μ u m r = (l.map fun x => (p.exprAt d T t x).eval μ u m r).sum := by
  fun_induction Expr.leaves np nv b e generalizing l with
  | case1 j hj =>
    cases h
    simp
  | case3 q i hq =>
    cases h
    simp
  | case5 x y l1 l2 h1 h2 ih1 ih2 =>
    cases h
    simp [Prog.exprAt_add, Term.eval, ih1 h2, ih2 h1]
  | _ => simp at h

/-- A column-only pre-activation at step 1: its init value plus the rate sum of (8), negated, times its columns'
    common gradient. -/
theorem Prog.cols_step1 (d : ℕ) {np nv b : ℕ} {e g : Expr} {l : List Expr} (h : e.leaves np nv b = some l)
    (hc : ∀ x ∈ l, ∃ q w, x = .mul (.c q) (.v w) ∧ p.vecGrad w = some (q, g)) (u m : ℕ → ℝ) (r : ℕ) :
    (p.exprAt d 2 1 e).eval μ u m r = (p.lower d e).eval μ u m r +
      -(l.map fun x => match x with | .mul (.c q) _ => μ.η q * μ.κ q ^ 2 | _ => 0).sum *
        (p.lower d g).eval μ u m r := by
  rw [p.leaves_evalAt d 2 1 h, p.leaves_eval d h]
  clear h
  induction l with
  | nil => simp
  | cons x l ih =>
    obtain ⟨q, w, rfl, hv⟩ := hc x (by simp)
    have hx : (p.exprAt d 2 1 (.mul (.c q) (.v w))).eval μ u m r =
        μ.κ q * u w + -(μ.η q * μ.κ q ^ 2) * (p.lower d g).eval μ u m r := by
      rw [Prog.exprAt_mul, Prog.exprAt_c, Prog.exprAt]
      simp [hv, addAll, Prog.exprAt_zero, rate2, Term.eval]
      ring
    simp only [List.map_cons, List.sum_cons, hx, ih fun y hy => hc y (by simp [hy])]
    simp [Prog.lower, Term.eval]
    ring

/-- A limit row coordinate of the trained tape is affine in its own Gaussian coordinate, with its pivot as slope. -/
theorem Prog.row_aff {a c : ℕ} (hc : c < a) :
    AffIn ⟨c, hc⟩ (fun ξ => coord ((p.trained μ).row a ξ) c) fun _ => (p.trained μ).pivotStar c := fun ξ x => by
  simp only [coord, hc, dite_true]
  rw [Spec.row, zG_update_self, Spec.pg_diag _ hc]

/-- A term reading rows below `b` does not read a row coordinate from `b` on. -/
theorem Prog.aff_free {a b R r : ℕ} {e : Term} (he : e.Below μ.dOut R b) (m : ℕ → ℝ) {t : Fin a} (ht : b ≤ t)
    (hr : r < R) : AffIn t (fun ξ => e.eval μ (coord ((p.trained μ).row a ξ)) m r) 0 := fun ξ x => by
  simp [p.trained_free he m ht hr ξ x]

theorem Prog.useOf_isSome {k : ℕ} {i : Instr} (hi : p.instrs[k]? = some i) : (p.useOf i.mat i.tr).isSome :=
  List.find?_isSome.2 ⟨i, List.mem_of_getElem? hi, by simp⟩

/-- A column's step-1 row reads only the init tape. -/
theorem Prog.col1_below (hg : p.Good) {q w : ℕ} (hw : w < p.vecs.length) (R : ℕ) :
    (p.exprAt μ.dOut 2 1 (.mul (.c q) (.v w))).Below μ.dOut R (p.off μ.dOut 2 1) := by
  have hF := hg.fwd
  have hoff := p.off_le hF (d := μ.dOut) (T := 2) 1
  have hw' : w < p.off μ.dOut 2 1 := by omega
  rw [Prog.exprAt_mul, Prog.exprAt_c, Prog.exprAt]
  simp only [one_ne_zero, ite_false]
  rcases hv : p.vecGrad w with _ | ⟨k, g⟩
  · exact ⟨trivial, hw'⟩
  · obtain ⟨r, hr, rfl⟩ := Prog.vecGrad_mem hv
    refine ⟨trivial, below_addAll hw' fun s => ⟨rate2_below _, ?_⟩⟩
    obtain rfl : s = 0 := Subsingleton.elim _ _
    exact (p.exprAt_below μ hg (T := 2) 0 r.expr (by norm_num) le_rfl (fun _ => hF) (fun h => by simp at h)
      (hg.rows r hr) R).mono (p.bnd_le_off hF Nat.zero_lt_one le_rfl fun _ => hF)

/-- A trained forward G-var's step-1 row: its own row coordinate plus a term below it. -/
theorem Prog.g1_split (hg : p.Good) {j : ℕ} {i b : Instr} (hj : j < p.forward) (hi : p.instrs[j]? = some i)
    (hb : p.useOf i.mat true = some b) :
    ∃ X : Term, X.Below μ.dOut 1 (p.gS μ.dOut 2 1 j) ∧ ∀ u m,
      (p.exprAt μ.dOut 2 1 (.g j)).eval μ u m 0 = u (p.gS μ.dOut 2 1 j) + X.eval μ u m 0 := by
  have hF := hg.fwd
  obtain ⟨-, -, -, htr⟩ := Prog.input_below hg hi
  have htr' : i.tr = false := by simp [htr, hj]
  obtain ⟨f, hf⟩ := Option.isSome_iff_exists.1 (htr' ▸ p.useOf_isSome hi)
  obtain ⟨kb, hkb⟩ := Prog.useOf_mem hb
  obtain ⟨hkl, hbb, -, hbtr⟩ := Prog.input_below hg hkb
  have hbt : b.tr = true := by simpa using (by simpa using List.find?_some hb : _ ∧ _).2
  have hFk : p.forward ≤ kb := by simpa [hbt] using hbtr.symm
  refine ⟨.mul (rate3 f.scale i.scale) (.mul (.mom (p.mS μ.dOut 2 1 j 0)) (p.exprAt μ.dOut 2 0 b.input)),
    ⟨rate3_below _ _, ?_, ?_⟩, fun u m => ?_⟩
  · simp only [Term.Below, Prog.mS, Prog.gS, Prog.islot, hj, ite_true, one_ne_zero, ite_false]
    omega
  · have hb0 := p.exprAt_below μ hg (T := 2) 0 b.input (sd := true) (by norm_num) hkl (fun _ => hFk)
      (fun h => absurd h (by simp))
      (by simpa [hFk] using hbb) 1
    refine hb0.mono ((p.bnd_le_off hF Nat.zero_lt_one hkl fun _ => hFk).trans ?_)
    simp only [Prog.gS, one_ne_zero, ite_false]
    omega
  · rw [Prog.exprAt]
    simp only [one_ne_zero, ite_false, hi, hf, hb, htr', Bool.false_eq_true]
    rw [eval_addAll_ofFn, Fin.sum_univ_one]
    rfl

theorem Expr.Below.preArg {gb vb : ℕ} {sd : Bool} {e : Expr} (h : e.Below gb vb sd) : e.preArg.Below gb vb sd := by
  cases e with
  | act k e => exact h
  | _ => exact h

theorem Expr.preArg_init {z : ℕ → Bool} {x : Expr} (h : x.init z = x) : x.preArg.init z = x.preArg := by
  cases x with
  | act k e => simpa [Expr.init, Expr.preArg] using h
  | _ => exact h

/-- An init view's leaves read no zero column. -/
theorem Expr.init_leaves {np nv bd : ℕ} {z : ℕ → Bool} :
    ∀ {e : Expr} {l : List Expr}, (e.init z).leaves np nv bd = some l →
      ∀ q w, Expr.mul (.c q) (.v w) ∈ l → z w = false
  | .add a b, l, hl => by
    simp only [Expr.init] at hl
    split_ifs at hl
    · exact Expr.init_leaves hl
    · exact Expr.init_leaves hl
    · simp only [Expr.leaves] at hl
      rcases ha : (a.init z).leaves np nv bd with _ | la <;> rcases hb : (b.init z).leaves np nv bd with _ | lb <;>
        simp only [ha, hb, reduceCtorEq, Option.some.injEq] at hl
      subst hl
      intro q w hm
      rcases List.mem_append.1 hm with h | h
      exacts [Expr.init_leaves ha q w h, Expr.init_leaves hb q w h]
  | .mul x y, l, hl => by
    simp only [Expr.init] at hl
    split_ifs at hl with h
    · simp [Expr.leaves] at hl
    · generalize x.init z = X at h hl
      generalize y.init z = Y at h hl
      intro q w hm
      cases X <;> cases Y <;> simp [Expr.leaves, Expr.zcol] at h hl
      obtain ⟨-, rfl⟩ := hl
      simp_all
  | .g j, l, hl => by
    intro q w hm
    simp only [Expr.init, Expr.leaves] at hl
    split_ifs at hl
    simp [← Option.some.inj hl] at hm
  | .act .., _, hl | .vjp .., _, hl | .map .., _, hl | .v _, _, hl | .c _, _, hl | .seed, _, hl | .lit _, _, hl
  | .mom _, _, hl => by simp [Expr.init, Expr.leaves] at hl

theorem Prog.inFresh_init {x : Expr} {b : ℕ} (h : p.inFresh x b = true) : x.init p.zeroVec = x := by
  unfold Prog.inFresh at h
  by_contra hne
  simp [hne] at h

/-- A forward input's pre-activation is, at init, a sum of distinct leaves. -/
theorem Prog.pre_leaves (hG : p.gaussFwd = true) {k : ℕ} {i : Instr} (hk : k < p.forward) (hi : p.instrs[k]? = some i) :
    i.scale < p.params.length ∧ ∃ l, (i.input.preArg.init p.zeroVec).leaves p.params.length p.vecs.length k = some l ∧
      (l.map Expr.key).Nodup := by
  have hkl := (List.getElem?_eq_some_iff.1 hi).1
  obtain rfl : p.instrs[k] = i := (List.getElem?_eq_some_iff.1 hi).2
  have h := List.all_eq_true.1 hG ⟨k, hkl⟩ (List.mem_finRange _)
  simp only [not_le.2 hk, decide_false, Bool.false_or, Bool.and_eq_true, decide_eq_true_eq] at h
  refine ⟨h.1, ?_⟩
  have hg : p.instrs[k].input.preArg.gauss p.params.length p.vecs.length p.zeroVec k = true := by
    have h2 := h.2
    cases hin : p.instrs[k].input <;> simpa [hin, Expr.pre, Expr.preArg] using h2
  unfold Expr.gauss at hg
  split at hg
  · exact ⟨_, by assumption, by simpa using hg⟩
  · exact absurd hg Bool.false_ne_true

/-- An init-tape term read at a step-1 stage does not read a row coordinate from `b` on. -/
theorem Prog.evT_free {a b : ℕ} {e : Term} (he : e.Below μ.dOut 1 b) {t : Fin a} (ht : b ≤ t) :
    AffIn t (p.evT μ a e) 0 :=
  p.aff_free he _ ht Nat.zero_lt_one

/-- A forward row reading G-vars below `b` lowers to a term below forward stage `b`. -/
theorem Prog.fwd_below {b : ℕ} (hb : b ≤ p.forward) {e : Expr} (he : e.Below b p.vecs.length false) (R : ℕ) :
    (p.lower μ.dOut e).Below μ.dOut R (p.vectors μ + b) := by
  refine p.lower_below μ (gb := b) (sd := false) (fun j hj => ?_) ?_ (fun h => absurd h (by simp)) e he
  · simp only [Prog.gStage, Prog.vectors, hj.trans_le hb, ite_true]
    omega
  · simp only [Prog.vectors]
    omega

/-- A forward instruction's input, as `Good` reads it. -/
theorem Prog.fwd_input (hg : p.Good) {k : ℕ} {i : Instr} (hk : k < p.forward) (hi : p.instrs[k]? = some i) :
    i.input.Below k p.vecs.length false := by
  simpa [not_le.2 hk] using (Prog.input_below hg hi).2.1

/-- A forward row reading G-vars below `b`, read at step 0 at a later stage, does not read a row from stage `b` on. -/
theorem Prog.pre0_free {b a : ℕ} (hb : b ≤ p.forward) {e : Expr} (he : e.Below b p.vecs.length false) {t : Fin a}
    (ht : p.vectors μ + b ≤ t) : AffIn t (p.evT μ a (p.lower μ.dOut e)) 0 :=
  p.evT_free (p.fwd_below hb he 1) ht

/-- The trained input at its own step-1 stage, at the limit row. -/
theorem Prog.inp_self (hg : p.Good) {k : ℕ} {i : Instr} (hi : p.instrs[k]? = some i) (ξ : Fin (p.gS μ.dOut 2 1 k) → ℝ) :
    inpM (p.trained μ).σ (p.trained μ).φ ((p.trained μ).star (p.gS μ.dOut 2 1 k)) (p.gS μ.dOut 2 1 k)
        (p.gS μ.dOut 2 1 k) ((p.trained μ).row (p.gS μ.dOut 2 1 k) ξ) =
      μ.κ i.scale * i.input.preMap (p.evT μ _ (p.exprAt μ.dOut 2 1 i.input.preArg) ξ) := by
  obtain ⟨hσ, hφ, -⟩ := Tape.denote_gvar (μ := μ) (p.train_gvar μ hg (T := 2) (t := 1) (by norm_num) hi)
  simp only [inpM, le_refl, ↓reduceDIte, hσ, hφ]
  exact congrArg _ (p.exprAt_pre _ _ _ _ _ _ _)

/-- The init input of a forward instruction, read at its step-1 stage's limit row. -/
theorem Prog.inp_init (hg : p.Good) {k : ℕ} {i : Instr} (hk : k < p.forward) (hi : p.instrs[k]? = some i)
    (ξ : Fin (p.gS μ.dOut 2 1 k) → ℝ) :
    inpM (p.trained μ).σ (p.trained μ).φ ((p.trained μ).star (p.gS μ.dOut 2 1 k)) (p.gS μ.dOut 2 1 k)
        (p.gStage μ.dOut k) ((p.trained μ).row (p.gS μ.dOut 2 1 k) ξ) =
      μ.κ i.scale * i.input.preMap (p.evT μ _ (p.lower μ.dOut i.input.preArg) ξ) := by
  have hst := p.train_gvar μ hg (T := 2) (t := 0) (by norm_num) hi
  rw [Prog.gS, ite_eq_left rfl, Prog.exprAt_zero] at hst
  obtain ⟨hσ, hφ, -⟩ := Tape.denote_gvar (μ := μ) hst
  have hF := hg.fwd
  have hle : p.gStage μ.dOut k ≤ p.gS μ.dOut 2 1 k := by
    simp only [Prog.gS_one, Prog.gStage, hk, ite_true, p.tape_length μ.dOut hF]
    omega
  simp only [inpM, hle, ↓reduceDIte, hσ, hφ]
  have hpre : p.evT μ _ (p.lower μ.dOut i.input) ξ = i.input.preMap (p.evT μ _ (p.lower μ.dOut i.input.preArg) ξ) := by
    rw [← p.exprAt_zero (d := μ.dOut) (T := 2) i.input, ← p.exprAt_zero (d := μ.dOut) (T := 2) i.input.preArg]
    exact p.exprAt_pre _ _ _ _ _ _ _
  rw [← hpre]
  refine congrArg _ (Term.eval_congr (a := p.gStage μ.dOut k) (fun j hj => ?_) _ (fun j hj => ?_)
    (by simpa only [Prog.gStage, hk, ite_true, Prog.vectors] using p.fwd_below hk.le (p.fwd_input hg hk hi) 1)
    0 Nat.zero_lt_one)
  · simp [coord, hj, hj.trans_le hle]
  · simp [coord, hj, hj.trans_le hle]

/-- Step 1 moves a forward pre-activation that reads trained G-vars along the latest one's step-1 row coordinate, with
    that coordinate's pivot as slope, at any stage after their step-1 stages. -/
theorem Prog.pre1_gvar (hg : p.Good) {x : Expr} {b a : ℕ} (hbF : b ≤ p.forward)
    (hab : ∀ j < b, p.gS μ.dOut 2 1 j < a) {l : List Expr}
    (hl : x.preArg.leaves p.params.length p.vecs.length b = some l) (hnd : (l.map Expr.key).Nodup)
    (htr : ∀ j, Expr.g j ∈ l → ∃ ij u, p.instrs[j]? = some ij ∧ p.useOf ij.mat true = some u)
    {j0 : ℕ} (hj0 : Expr.g j0 ∈ l) :
    ∃ j < b, Expr.g j ∈ l ∧ ∃ t : Fin a, p.vectors μ + b ≤ t ∧
      AffIn t (p.evT μ a (p.exprAt μ.dOut 2 1 x.preArg)) fun _ =>
        (p.trained μ).pivotStar (p.gS μ.dOut 2 1 j) := by
  classical
  have hF := hg.fwd
  have hv := (Expr.leaves_valid hl).2
  have hjk : ∀ j, Expr.g j ∈ l → j < b := fun j hj => by
    rcases hv _ hj with ⟨j', hj', he⟩ | ⟨q, -, w, -, he⟩
    · cases he
      exact hj'
    · cases he
  set jm := Nat.findGreatest (fun j => Expr.g j ∈ l) b
  have hjm : Expr.g jm ∈ l := Nat.findGreatest_spec (P := fun j => Expr.g j ∈ l) (hjk j0 hj0).le hj0
  have hle : ∀ j, Expr.g j ∈ l → j ≤ jm := fun j hj => Nat.le_findGreatest (hjk j hj).le hj
  have hmk := hjk jm hjm
  have hgS : ∀ {j j'}, j < j' → j' < p.forward → p.gS μ.dOut 2 1 j < p.gS μ.dOut 2 1 j' := fun hjj hj' => by
    simp only [Prog.gS_one, Prog.islot, hjj.trans hj', hj', ite_true]
    omega
  have hoff : p.off μ.dOut 2 1 ≤ p.gS μ.dOut 2 1 jm := by
    simp only [Prog.gS, one_ne_zero, ite_false]
    omega
  have hK0 : p.vectors μ + b ≤ p.off μ.dOut 2 1 := by
    have := p.off_le hF (d := μ.dOut) (T := 2) 1
    simp only [Prog.vectors]
    omega
  refine ⟨jm, hmk, hjm, ⟨p.gS μ.dOut 2 1 jm, hab jm hmk⟩, hK0.trans hoff,
    AffIn.of_eq (fun ξ => p.leaves_evalAt μ.dOut 2 1 hl _ _ 0) (AffIn.unique_leaf (List.Nodup.of_map _ hnd) hjm
      (F := fun x => p.evT μ _ (p.exprAt μ.dOut 2 1 x)) ?_ fun x hx hne => ?_)⟩
  · obtain ⟨ij, u, hij, hu⟩ := htr jm hjm
    obtain ⟨X, hX, hXe⟩ := p.g1_split (μ := μ) hg (hmk.trans_le hbF) hij hu
    exact AffIn.of_eq (fun ξ => hXe _ _) ((p.row_aff _).add_free (p.evT_free hX le_rfl))
  rcases hv x hx with ⟨j, -, rfl⟩ | ⟨q, -, w, hw, rfl⟩
  · have hj : j < jm := lt_of_le_of_ne (hle j hx) fun e => hne (by rw [e])
    obtain ⟨ij, u, hij, hu⟩ := htr j hx
    obtain ⟨X, hX, hXe⟩ := p.g1_split (μ := μ) hg ((hjk j hx).trans_le hbF) hij hu
    have hr : AffIn ⟨p.gS μ.dOut 2 1 jm, hab jm hmk⟩
        (fun ξ => coord ((p.trained μ).row a ξ) (p.gS μ.dOut 2 1 j)) 0 := fun ξ x => by
      show coord _ _ = coord _ _ + 0 * _
      rw [p.row_free (hgS hj (hmk.trans_le hbF)) ξ x, zero_mul, add_zero]
    exact AffIn.of_eq (fun ξ => hXe _ _) (hr.add_free (p.evT_free hX (hgS hj (hmk.trans_le hbF)).le))
  · exact p.evT_free (p.col1_below hg hw 1) hoff

theorem Prog.evT_meas (h : p.Env μ) {a : ℕ} (hsK : a ≤ (p.trained μ).K) (e : Term) :
    Measurable (p.evT μ a e) :=
  (Term.pb_row (S := p.trained μ) h.loss (Tape.phiPB h.loss) hsK e _ 0).1

/-- A column read at a later stage's limit row is its constant times its own Gaussian coordinate. -/
theorem Prog.col_evT (hU : p.unshared = true) {a q w : ℕ} (ha : (p.denote μ).K ≤ a) (hw : w < p.vecs.length)
    (hz : p.zeroVec w = false) (ξ : Fin a → ℝ) :
    p.evT μ a (p.lower μ.dOut (.mul (.c q) (.v w))) ξ = μ.κ q * coord ξ w := by
  simp only [Prog.evT, Prog.lower, Term.eval]
  rw [p.trained_vec hU ha (by
    simp only [Prog.vectors]
    omega) hz]

/-- A sum of distinct columns, read at a later stage's limit row, is affine in its first column's coordinate. -/
theorem Prog.cols_aff (hU : p.unshared = true) {a np k : ℕ} (ha : (p.denote μ).K ≤ a) {e : Expr} {l : List Expr}
    (hl : e.leaves np p.vecs.length k = some l) (hnd : (l.map Expr.key).Nodup) (hcol : ∀ x ∈ l, x.key.1 = true)
    (hz : ∀ q w, Expr.mul (.c q) (.v w) ∈ l → p.zeroVec w = false) :
    ∃ q < np, ∃ t : Fin a, AffIn t (p.evT μ a (p.lower μ.dOut e)) fun _ => μ.κ q := by
  obtain ⟨hne, hv⟩ := Expr.leaves_valid hl
  have hshape : ∀ x ∈ l, ∃ q < np, ∃ w < p.vecs.length, x = .mul (.c q) (.v w) := fun x hx => by
    rcases hv x hx with ⟨j, -, rfl⟩ | hc
    · simpa [Expr.key] using hcol _ hx
    · exact hc
  obtain ⟨x0, rest, rfl⟩ := List.exists_cons_of_ne_nil hne
  obtain ⟨q, hq, w, hw, rfl⟩ := hshape _ List.mem_cons_self
  have hwa : w < a := by
    have := p.tape_length μ.dOut (Prog.unshared_forward hU)
    simp only [Prog.denote, Tape.denote] at ha
    omega
  refine ⟨q, hq, ⟨w, hwa⟩, AffIn.of_eq (fun ξ => p.leaves_eval μ.dOut hl _ _ 0)
    (AffIn.unique_leaf (List.Nodup.of_map _ hnd) List.mem_cons_self (F := fun x => p.evT μ a (p.lower μ.dOut x))
      (AffIn.of_eq (fun ξ => p.col_evT hU ha hw (hz q w List.mem_cons_self) ξ) fun ξ x => ?_) fun x hx hx0 => ?_)⟩
  · simp only [coord, hwa, dite_true, Function.update_self]
    ring
  obtain ⟨q', -, w', hw', rfl⟩ := hshape x hx
  have hww : w' ≠ w := fun e => hx0 (List.inj_on_of_nodup_map hnd hx List.mem_cons_self (by simp [Expr.key, e]))
  refine AffIn.of_eq (fun ξ => p.col_evT hU ha hw' (hz q' w' hx) ξ) fun ξ x => ?_
  show _ * coord _ _ = _ * coord _ _ + 0 * _
  rw [coord_update_ne ξ hww x, zero_mul, add_zero]

/-- Step 1 moves a pre-activation that reads only columns along their common gradient's init backward row coordinate,
    with slope the negated rate sum of (8) times that coordinate's pivot and the map's derivative. -/
theorem Prog.pre1_cols (h : p.Env μ) {x : Expr} {b a : ℕ} (hbF : b ≤ p.forward) (hKa : (p.denote μ).K ≤ a)
    (haK : a ≤ (p.trained μ).K) {l : List Expr}
    (hl : x.preArg.leaves p.params.length p.vecs.length b = some l) (hnd : (l.map Expr.key).Nodup)
    (hcol : ∀ y ∈ l, y.key.1 = true) (hz : ∀ q w, Expr.mul (.c q) (.v w) ∈ l → p.zeroVec w = false) {g : Expr}
    (hc : ∀ y ∈ l, ∃ q w, y = .mul (.c q) (.v w) ∧ p.vecGrad w = some (q, g)) (hcg : x.colGrad p.bwdOk g = true)
    (hρ : (l.map fun e => match e with | .mul (.c q) _ => μ.η q * μ.κ q ^ 2 | _ => 0).sum ≠ 0) :
    ∃ t : Fin a, p.vectors μ + b ≤ t ∧ ∃ sl,
      AffIn t (p.evT μ a (p.exprAt μ.dOut 2 1 x.preArg)) sl ∧ stdPi a {ξ | sl ξ ≠ 0} ≠ 0 ∧
        ∀ ξ, sl ξ = 0 → p.evT μ a (p.exprAt μ.dOut 2 1 x.preArg) ξ = p.evT μ a (p.lower μ.dOut x.preArg) ξ := by
  set ρ := (l.map fun e => match e with | .mul (.c q) _ => μ.η q * μ.κ q ^ 2 | _ => 0).sum
  set E0 := p.evT μ a (p.lower μ.dOut x.preArg)
  obtain ⟨j, hj, hge⟩ := p.colGrad_eval (μ := μ) μ.dOut hcg
  obtain ⟨hFj, hjl, hπ⟩ := Prog.bwd_pivot h j hj
  have hF := h.good.fwd
  have hKl : (p.denote μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut := p.tape_length μ.dOut hF
  have hgK : p.gStage μ.dOut j < (p.denote μ).K := by
    simp only [Prog.gStage, ite_eq_right (not_lt.2 hFj)]
    omega
  set t : Fin a := ⟨p.gStage μ.dOut j, hgK.trans_le hKa⟩
  have hπ' : (p.trained μ).pivotStar (p.gStage μ.dOut j) ≠ 0 := by
    rw [(p.train_prefix 2).pivotStar hgK]
    exact hπ.ne'
  have hbj : p.vectors μ + b ≤ t := by
    show p.vectors μ + b ≤ p.gStage μ.dOut j
    simp only [Prog.gStage, Prog.vectors, ite_eq_right (not_lt.2 hFj)]
    omega
  have hE0 : AffIn t E0 0 := p.pre0_free hbF (Expr.leaves_below hl) hbj
  have hγ : AffIn t (fun ξ => x.preDer (E0 ξ)) 0 := fun ξ y => by
    have := hE0 ξ y
    simp only [Pi.zero_apply, zero_mul, add_zero] at this
    simp [this]
  have hconst : AffIn t (fun _ => -ρ) 0 := fun ξ y => by simp
  have hH : ∀ ξ, p.evT μ a (p.exprAt μ.dOut 2 1 x.preArg) ξ =
      -ρ * (x.preDer (E0 ξ) * coord ((p.trained μ).row a ξ) (p.gStage μ.dOut j)) + E0 ξ := fun ξ => by
    show (p.exprAt μ.dOut 2 1 x.preArg).eval μ _ _ 0 = _
    rw [p.cols_step1 μ.dOut hl hc, hge]
    simp only [E0, Prog.evT, ρ]
    ring
  refine ⟨t, hbj, fun ξ => -ρ * (x.preDer (E0 ξ) * (p.trained μ).pivotStar (p.gStage μ.dOut j)),
    AffIn.of_eq hH ((((p.row_aff _).mul_free hγ).mul_free hconst).add_free hE0), ?_, fun ξ h0 => ?_⟩
  swap
  · beta_reduce at h0
    have hd : x.preDer (E0 ξ) = 0 := by
      rcases mul_eq_zero.1 h0 with h1 | h1
      · exact absurd (neg_eq_zero.1 h1) hρ
      · exact (mul_eq_zero.1 h1).resolve_right hπ'
    rw [hH ξ, hd]
    simp
  obtain ⟨U, hUo, h1U, hU⟩ := x.preDer_open
  obtain ⟨q, hq, v, hv⟩ := p.cols_aff (μ := μ) h.unshared hKa hl hnd hcol hz
  refine fun h0 => stdPi_aff_mem_pos v (p.evT_meas h haK _) hv (by simp [h.kappa q hq]) hUo h1U
    (measure_mono_null (fun ξ hξ => ?_) h0)
  exact mul_ne_zero (neg_ne_zero.2 hρ) (mul_ne_zero (hU _ hξ) hπ')

/-- Step 1 moves a fresh pre-activation (`Prog.inFresh`) along a row coordinate its init one does not read, with a
    slope nonzero with positive probability: a trained G-var's step-1 coordinate whose pivot is nonzero, or its
    columns' gradient's init coordinate under (8). -/
theorem Prog.pre1_lead (h : p.Env μ) {x : Expr} {b a : ℕ} (hbF : b ≤ p.forward)
    (hx : x.preArg.gauss p.params.length p.vecs.length p.zeroVec b = true) (hfr : p.inFresh x b = true)
    (h8 : p.RateOk μ x b)
    (hKa : (p.denote μ).K ≤ a) (haK : a ≤ (p.trained μ).K) (hab : ∀ j < b, p.gS μ.dOut 2 1 j < a)
    (hπ : ∀ j < b, ∀ ij, p.instrs[j]? = some ij → (p.useOf ij.mat true).isSome →
      (p.trained μ).pivotStar (p.gS μ.dOut 2 1 j) ≠ 0) :
    ∃ t : Fin a, p.vectors μ + b ≤ t ∧ ∃ sl,
      AffIn t (p.evT μ a (p.exprAt μ.dOut 2 1 x.preArg)) sl ∧ stdPi a {ξ | sl ξ ≠ 0} ≠ 0 ∧
        ∀ ξ, sl ξ = 0 → p.evT μ a (p.exprAt μ.dOut 2 1 x.preArg) ξ = p.evT μ a (p.lower μ.dOut x.preArg) ξ := by
  have hxi := p.inFresh_init hfr
  obtain ⟨l, hl, hnd⟩ : ∃ l, (x.preArg.init p.zeroVec).leaves p.params.length p.vecs.length b = some l ∧
      (l.map Expr.key).Nodup := by
    unfold Expr.gauss at hx
    split at hx
    · exact ⟨_, by assumption, by simpa using hx⟩
    · exact absurd hx Bool.false_ne_true
  have hz := Expr.init_leaves hl
  rw [Expr.preArg_init hxi] at hl
  have hv := (Expr.leaves_valid hl).2
  unfold Prog.inFresh at hfr
  simp only [hxi, ne_eq, not_true_eq_false, ↓reduceIte, hl] at hfr
  by_cases hall : l.all (·.key.1) = true
  · simp only [hall, ↓reduceIte] at hfr
    have hcol : ∀ y ∈ l, y.key.1 = true := List.all_eq_true.1 hall
    have hshape : ∀ y ∈ l, ∃ q w, y = .mul (.c q) (.v w) := fun y hy => by
      rcases hv y hy with ⟨j, -, rfl⟩ | ⟨q, -, w, -, rfl⟩
      · simpa [Expr.key] using hcol _ hy
      · exact ⟨q, w, rfl⟩
    obtain ⟨y0, rest, rfl⟩ := List.exists_cons_of_ne_nil (Expr.leaves_valid hl).1
    obtain ⟨q0, v0, rfl⟩ := hshape _ List.mem_cons_self
    rcases hvg : p.vecGrad v0 with _ | ⟨q', g⟩
    · simp [hvg] at hfr
    simp only [hvg, Bool.and_eq_true] at hfr
    have hc : ∀ y ∈ Expr.mul (.c q0) (.v v0) :: rest, ∃ q w, y = .mul (.c q) (.v w) ∧ p.vecGrad w = some (q, g) :=
      fun y hy => by
        obtain ⟨q, w, rfl⟩ := hshape y hy
        exact ⟨q, w, rfl, by simpa using List.all_eq_true.1 hfr.2 _ hy⟩
    exact p.pre1_cols h hbF hKa haK hl hnd hcol hz hc hfr.1 (h8 _ hl hcol)
  simp only [hall, Bool.false_eq_true, ↓reduceIte] at hfr
  obtain ⟨y, hy, hy1⟩ : ∃ y ∈ l, y.key.1 = false := by simpa using hall
  obtain ⟨j0, hj0⟩ : ∃ j0, Expr.g j0 ∈ l := by
    rcases hv y hy with ⟨j, -, rfl⟩ | ⟨q, -, w, -, rfl⟩
    · exact ⟨j, hy⟩
    · simp [Expr.key] at hy1
  have htr : ∀ j, Expr.g j ∈ l → ∃ ij u, p.instrs[j]? = some ij ∧ p.useOf ij.mat true = some u := fun j hj => by
    have hany := List.all_eq_true.1 hfr _ hj
    rcases hij : p.instrs[j]? with _ | ij
    · simp [hij] at hany
    · obtain ⟨u, hu⟩ := Option.isSome_iff_exists.1 (by simpa [hij] using hany)
      exact ⟨ij, u, rfl, hu⟩
  obtain ⟨j, hjk, hjl, t, ht, haff⟩ := p.pre1_gvar (μ := μ) h.good hbF hab hl hnd htr hj0
  obtain ⟨ij, u, hij, hu⟩ := htr j hjl
  have hπj := hπ j hjk ij hij (by simp [hu])
  exact ⟨t, ht, _, haff, by simp [hπj], fun ξ h0 => absurd h0 hπj⟩

/-- **A trained matrix's step-1 forward use has a nonzero limit pivot** (T = 2), under (8) and fresh step-1 inputs:
    its input is no multiple of its init input's (`pivot_ne_of_indep`), since step 1 moves its pre-activation along
    a row coordinate the init one does not read. -/
theorem Prog.fwd1_pivot (h : p.Env μ) (hfr : ∀ k < p.forward, p.fwdFresh k = true)
    (h8 : p.RateNondeg μ) : ∀ k < p.forward, ∀ i, p.instrs[k]? = some i → (p.useOf i.mat true).isSome →
      (p.trained μ).pivotStar (p.gS μ.dOut 2 1 k) ≠ 0 := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
  intro hk i hi hb
  have hF := h.good.fwd
  have hKl : (p.denote μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut := p.tape_length μ.dOut hF
  have hgk : p.gStage μ.dOut k = p.vectors μ + k := by simp [Prog.gStage, Prog.vectors, hk]
  have hgK : p.gStage μ.dOut k < (p.denote μ).K := by
    rw [hgk, hKl]
    simp only [Prog.vectors]
    omega
  have hKa : (p.denote μ).K ≤ p.gS μ.dOut 2 1 k := by
    rw [Prog.gS_one]
    exact Nat.le_add_right _ _
  have haK := (List.getElem?_eq_some_iff.1 (p.train_gvar μ h.good (T := 2) (t := 1) (by norm_num) hi)).1
  obtain ⟨hsc, l, hl, hnd⟩ := p.pre_leaves h.gaussFwd hk hi
  have hfk := hfr k hk
  simp only [Prog.fwdFresh, hi, hb, Bool.not_true, Bool.false_or] at hfk
  have hab : ∀ j < k, p.gS μ.dOut 2 1 j < p.gS μ.dOut 2 1 k := fun j hj => by
    simp only [Prog.gS_one, Prog.islot, hj.trans hk, hk, ite_true]
    omega
  obtain ⟨t, ht, sl, haff, hA, -⟩ := p.pre1_lead h hk.le (by simp [Expr.gauss, hl, hnd]) hfk (h8 k i hk hi hb) hKa
    haK.le hab fun j hj => ih j hj (hj.trans hk)
  obtain ⟨hcls, hone⟩ := p.step1_cls (μ := μ) h.unshared h.good hi
  have hs : (p.trained μ).pivotStar (p.gStage μ.dOut k) ≠ 0 := by
    rw [(p.train_prefix 2).pivotStar hgK]
    exact (Prog.pivot_pos h.unshared h.gaussFwd h.kappa _ (by omega)
      (p.zeroVec_ge (by
        simp only [hgk, Prog.vectors]
        omega))).ne'
  have hE0 := p.pre0_free (μ := μ) hk.le (p.fwd_input h.good hk hi).preArg ht
  refine pivot_ne_of_indep (Tape.phiPB h.loss) (hgK.trans_le hKa) haK hcls hone hs fun c hae => ?_
  have hg : AffIn t (fun ξ => c * i.input.preMap (p.evT μ _ (p.lower μ.dOut i.input.preArg) ξ)) 0 := fun ξ x => by
    have := hE0 ξ x
    simp only [Pi.zero_apply, zero_mul, add_zero] at this
    simp [this]
  have hae' : (fun ξ => i.input.preMap (p.evT μ _ (p.exprAt μ.dOut 2 1 i.input.preArg) ξ)) =ᵐ[stdPi _]
      fun ξ => c * i.input.preMap (p.evT μ _ (p.lower μ.dOut i.input.preArg) ξ) := hae.mono fun ξ hξ => by
    have hξ' : μ.κ i.scale * i.input.preMap (p.evT μ _ (p.exprAt μ.dOut 2 1 i.input.preArg) ξ) =
        c * (μ.κ i.scale * i.input.preMap (p.evT μ _ (p.lower μ.dOut i.input.preArg) ξ)) := by
      rw [← p.inp_self h.good hi, ← p.inp_init h.good hk hi]
      exact hξ
    refine mul_left_cancel₀ (h.kappa _ hsc) ?_
    rw [hξ']
    ring
  have hcont := i.input.preMap_cont
  exact comp_ne_ae t hcont.1 hcont.2 (p.evT_meas h haK.le _)
    (measurable_const.mul (hcont.1.measurable.comp (p.evT_meas h haK.le _))) haff hg hA hae'

/-- **The trained tape's pivots premise** (T = 2; P487 Theorem 1, under (8)): every stage with a later stage on the
    same matrix has a nonzero limit pivot or an empirical pivot that vanishes with overwhelming probability. The init
    tape's vector, forward and backward stages (`Prog.pivot_pos`, `Prog.bwd_pivot`) and a trained matrix's step-1
    forward use (`Prog.fwd1_pivot`) have nonzero limit pivots; the moment and pad stages' empirical pivots are zero. -/
theorem Prog.train_pivots (h : p.Env μ)
    (hB : ∀ j < p.instrs.length, p.forward ≤ j → p.bwdOk j = true) (hfr : ∀ k < p.forward, p.fwdFresh k = true)
    (h8 : p.RateNondeg μ) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) :
    (p.trained μ).pivots I (p.trained μ).K := by
  intro u j huj hjK huK hmat
  have hF := h.good.fwd
  have hP := p.train_prefix (μ := μ) 2
  have hKl : (p.denote μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut := p.tape_length μ.dOut hF
  have hzero : (∀ mm v : Fin u → ℝ, (p.trained μ).φ u mm v = 0) →
      I fun n => matsLaw (p.matrices μ) n {Ws | (p.trained μ).pivot n u Ws ≠ 0} := fun hφ => by
    have : (fun n => matsLaw (p.matrices μ) n {Ws | (p.trained μ).pivot n u Ws ≠ 0}) = fun _ => 0 := by
      funext n
      have h0 : ∀ Ws, (p.trained μ).pivot n u Ws = 0 := Tape.empPivot_zero (μ := μ) hφ n
      simp [h0]
    rw [this]
    exact hI.zero
  by_cases huK0 : u < (p.denote μ).K
  · by_cases huf : u < p.vectors μ + p.forward
    · cases hz : p.zeroVec u
      · left
        show (p.trained μ).pivotStar u ≠ 0
        rw [hP.pivotStar huK0]
        exact (Prog.pivot_pos h.unshared h.gaussFwd h.kappa u huf hz).ne'
      have hs := p.stage_zero μ.dOut (show u < p.vecs.length + μ.dOut from (p.zeroVec_lt hz).trans_le (by omega)) hz
      rw [← p.train_pre μ.dOut 2 huK0] at hs
      exact Or.inr (hzero fun mm v => by simp [(Tape.denote_gvar hs).2.1, Term.eval])
    by_cases hum : u < p.vectors μ + p.forward + μ.dOut
    · have hst := Prog.mom_stage_eq (μ := μ) hF (by omega) hum
      rw [← p.train_pre μ.dOut 2 huK0,
        show p.mats.length + p.vectors μ = p.momMat μ.dOut by simp only [Prog.momMat, Prog.vectors]; omega] at hst
      exact Or.inr (hzero (Tape.denote_mom hst))
    obtain ⟨hl, -, -⟩ := Prog.bwd_stage (μ := μ) h.unshared (by omega) huK0
    have hu : u = p.gStage μ.dOut (u - p.vectors μ - μ.dOut) := by
      have hv : p.vectors μ = p.vecs.length + μ.dOut := rfl
      rw [Prog.gStage, ite_eq_right_iff.2 fun h' => absurd h' (show ¬ u - p.vectors μ - μ.dOut < p.forward by omega)]
      omega
    obtain ⟨-, -, hpos⟩ := Prog.bwd_pivot h _ (hB _ hl (by omega))
    left
    show (p.trained μ).pivotStar u ≠ 0
    rw [hP.pivotStar huK0, hu]
    exact hpos.ne'
  obtain ⟨st, hst⟩ : ∃ st, (p.train μ.dOut 2).stages[u]? = some st := ⟨_, List.getElem?_eq_getElem huK⟩
  rcases Prog.train_stage (not_lt.1 huK0) hst with ⟨e, he⟩ | ⟨t, k, i, ht0, htT, hi, rfl, rfl⟩
  · exact Or.inr (hzero (Tape.denote_mom (he ▸ hst)))
  obtain rfl : t = 1 := by omega
  obtain ⟨-, -, him, htr⟩ := Prog.input_below h.good hi
  have hmj : ((p.trained μ).mat j : ℕ) = i.mat := by
    rw [← hmat]
    exact p.trainMat_gvar hst him
  obtain ⟨t', k', i', ht0', ht', hi', rfl, hm', htr'⟩ := p.train_use h.good (by omega) hjK (hmj ▸ him)
  obtain rfl : t' = 1 := by omega
  obtain ⟨-, -, -, htr''⟩ := Prog.input_below h.good hi'
  have hne : i'.tr ≠ i.tr := fun e => by
    have := p.instr_unique h.unshared h.good hi' hi (hm'.symm.trans hmj) e
    subst this
    exact lt_irrefl _ huj
  by_cases hk : k < p.forward
  · have hit : i.tr = false := by simp [htr, hk]
    have hit' : i'.tr = true := by simpa [hit] using hne
    left
    exact p.fwd1_pivot h hfr h8 k hk i hi
      (List.find?_isSome.2 ⟨i', List.mem_of_getElem? hi', by simp [hm'.symm.trans hmj, hit']⟩)
  · have hit : i.tr = true := by simp [htr, not_lt.1 hk]
    have hk' : k' < p.forward := by
      have hit' : i'.tr = false := by simpa [hit] using hne
      simpa [hit'] using htr''
    simp only [Prog.gS_one, Prog.islot, hk', hk, ite_true, ite_false] at huj
    omega

end TensorEngine.Core.Netsor
