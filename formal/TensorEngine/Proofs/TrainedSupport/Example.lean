/- A closed instance: one residual SwiGLU, two RMS gains, one lookup and
   two-logit one-hot CE. All matrix and vector groups are trained; η is arbitrary. -/
import TensorEngine.Proofs.TrainedSupport.Motion
import TensorEngine.Proofs.TrainedSupport.CE
import TensorEngine.Proofs.NormLimit.ScaleFn

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Residual

open GenX

private abbrev E := RE (Fin 10) (Fin 5)

private def add (e f : E) : E := .sum ![e, f]
private def rms (i : Fin 10) (e : E) : E :=
  .scl (fun u : Fin 1 → ℝ => NormNet.sN 1 (u 0)) (fun _ => i) e
private def dl (e : E) : E :=
  .scl (fun u : Fin 1 → ℝ => dlogistic (u 0)) (fun _ => 5) e
private def timesMom (i : Fin 10) (e : E) : E :=
  .scl (fun u : Fin 1 → ℝ => -u 0) (fun _ => i) e

private def emb : E := .vpar 0
private def h : E := .vmul 1 (rms 0 emb)
private def gate : E := .lip Ops.silu (.row 1)
private def z : E := gate.prod (.row 2)
private def x : E := add emb (.row 3)
private def y : E := .vmul 2 (rms 4 x)
private def readout : E := add (.vpar 3) (.lip Neg.neg (.vpar 4))
-- Final RMS pullback; moment 5 is logit 0 minus logit 1, target 0.
private def g : E := dl (rms 4 (add (.vmul 2 readout) (timesMom 5 (rms 4 x))))
private def dv : E := (RE.row 6).prod gate
private def du : E := .bmul (kerFn (Ops.siluVjp 1)) (.row 1) ((RE.row 6).prod (.row 2))
private def dh : E := add (.row 7) (.row 8)
private def dx : E := add g (rms 0 (add (.vmul 1 dh) (timesMom 9 (rms 0 emb))))

private def grad (p : E × E) : AdamNet.Outer (Fin 10) (Fin 5) :=
  ⟨1, fun _ => p.1, fun _ => p.2⟩

/-- 0,1,2 are the activated, linear and down matrices. Vector slots
    0,1,2,3,4 are lookup, two gains and the two readout columns. -/
def net (η : ℝ) : Net (Fin 10) (Fin 3) (Fin 5) where
  N := ⟨Fin.val, Fin.val, Fin.val_injective, fun i => by simp, fun _ _ h => h⟩
  ins := ![.mom emb emb, .fwd 0 h, .fwd 1 h, .fwd 2 z, .mom x x, .mom readout y,
    .bwd 2 g, .bwd 1 dv, .bwd 0 du, .mom h dh]
  mgrad := fun k => grad (![(du, h), (dv, h), (g, z)] k)
  vgrad := fun k => grad (![(dx, .cst 1), (rms 0 emb, dh), (rms 4 x, dl readout), (dl y, .cst 1),
    (dl y, .cst (-1))] k)
  vinit := ![none, some 1, some 1, none, none]
  β₁ := 9/10
  β₂ := 19/20
  mlr := fun _ => η
  meps := fun _ => 1
  vlr := fun _ => η
  veps := fun _ => 1

variable (η : ℝ)

lemma wf : (net η).WF := by
  intro i
  fin_cases i <;> norm_num [net, Ins.Reads, RE.Reads, RE.prod, emb, h, z, gate, x, y,
    readout, g, dv, du, dh, add, dl, timesMom, rms, Fin.forall_fin_succ]

private lemma poly_add {e f : E} (he : e.Poly) (hf : f.Poly) : (add e f).Poly := by
  intro i
  fin_cases i
  · exact he
  · exact hf

private lemma poly_rms {e : E} (he : e.Poly) (i) : (rms i e).Poly :=
  ⟨((plx_coord (0 : Fin 1)).comp (NormNet.sN_lip one_pos)).pl, he⟩

private lemma poly_dl {e : E} (he : e.Poly) : (dl e).Poly :=
  ⟨((plx_coord (0 : Fin 1)).comp lip_dlogistic).pl, he⟩

private lemma poly_times {e : E} (he : e.Poly) (i) : (timesMom i e).Poly :=
  ⟨by simpa using ((plx_const 0).sub (plx_coord (0 : Fin 1))).pl, he⟩

private lemma poly_du : du.Poly := by
  refine ⟨?_, trivial, RE.Poly.prod trivial trivial⟩
  have hs : Lip Real.sigmoid := lip_of_deriv Real.hasDerivAt_sigmoid zero_le_one fun x => by
    rw [abs_of_nonneg (mul_nonneg (Real.sigmoid_pos x).le (sub_nonneg.mpr (Real.sigmoid_lt_one x).le))]
    nlinarith [sq_nonneg (Real.sigmoid x - 1 / 2)]
  have hx := plx_coord (0 : Fin 1)
  have hy := hx.comp hs
  have he : (kerFn (Ops.siluVjp 1)).eval = fun u =>
      Real.sigmoid (u 0) * (1 + u 0 * (1 - Real.sigmoid (u 0))) := by
    funext u
    simp [kerFn, NonSmooth.eval_fnE, NonSmooth.PExpr.eval, Ops.siluVjp_real]
  rw [he]
  exact hy.mul ((plx_const 1).add (hx.mul ((plx_const 1).sub hy)))

lemma poly : (net η).Poly := by
  have he : emb.Poly := trivial
  have hh : h.Poly := poly_rms he 0
  have hx : x.Poly := poly_add (f := .row 3) he trivial
  have hy : y.Poly := poly_rms hx 4
  have ha : gate.Poly := ⟨⟨3 / 2, by norm_num, silu_lipschitz⟩, trivial⟩
  have hz : z.Poly := ha.prod (f := .row 2) trivial
  have hdv : dv.Poly := RE.Poly.prod (e := .row 6) trivial ha
  have hdh : dh.Poly := poly_add (e := .row 7) (f := .row 8) trivial trivial
  have hr : readout.Poly := poly_add (e := .vpar 3) (f := .lip Neg.neg (.vpar 4)) trivial
    ⟨⟨1, zero_le_one, fun x y => by rw [neg_sub_neg, abs_sub_comm, one_mul]⟩, trivial⟩
  have hg : g.Poly := poly_dl (poly_rms (poly_add (e := .vmul 2 readout) hr
    (poly_times (poly_rms hx 4) 5)) 4)
  have hdx : dx.Poly := poly_add hg (poly_rms (poly_add (e := .vmul 1 dh) hdh
    (poly_times (poly_rms he 0) 9)) 0)
  refine ⟨by norm_num [net], by norm_num [net], by norm_num [net], by norm_num [net],
    fun _ => one_pos, fun _ => one_pos, ?_, ?_, ?_⟩
  · intro i
    fin_cases i
    · exact ⟨he, he⟩
    · exact hh
    · exact hh
    · exact hz
    · exact ⟨hx, hx⟩
    · exact ⟨hr, hy⟩
    · exact hg
    · exact hdv
    · exact poly_du
    · exact ⟨hh, hdh⟩
  · intro k _
    fin_cases k
    · exact ⟨poly_du, hh⟩
    · exact ⟨hdv, hh⟩
    · exact ⟨hg, hz⟩
  · intro k _
    fin_cases k
    · exact ⟨hdx, trivial⟩
    · exact ⟨poly_rms he 0, hdh⟩
    · exact ⟨poly_rms hx 4, poly_dl hr⟩
    · exact ⟨poly_dl hy, trivial⟩
    · exact ⟨poly_dl hy, trivial⟩

private abbrev single {b : Bool} (i : Fin 10) (k : Fin 3) (e : E)
    (hi : (net η).ins i = if b then .bwd k e else .fwd k e) : (net η).Mix b :=
  ⟨1, fun _ => i, fun _ => k, fun _ => e, fun _ => 1, fun _ => hi⟩

private def pick {b : Bool} (i : Fin 10) (k : Fin 3) (e : E)
    (hi : (net η).ins i = if b then .bwd k e else .fwd k e) :
    (single η (b := b) i k e hi).Pick :=
  ⟨0, one_ne_zero, fun _ _ => Subsingleton.elim _ _⟩

private abbrev back : (net η).Mix true where
  n := 2
  tag := ![7, 8]
  key := ![1, 0]
  input := ![dv, du]
  coeff := fun _ => 1
  use := by
    intro i
    fin_cases i <;> rfl

private abbrev start : (net η).Stream :=
  ⟨0, rfl, ⟨0, Fin.elim0, Fin.elim0, Fin.elim0, Fin.elim0, fun i => i.elim0⟩⟩

private abbrev finish : (net η).Stream :=
  ⟨0, rfl, single η (b := false) 3 2 z rfl⟩

variable (T : ℕ)

private def mom (i : Fin 10) (s : ℕ) := (net η).momR ((net η).regR T 0) s i
private def sc (i : Fin 10) (s : ℕ) := NormNet.sN 1 (mom η T i s)
private def co (s : ℕ) := dlogistic (mom η T 5 s)

private lemma sc_pos (i s) : 0 < sc η T i s := by
  unfold sc NormNet.sN
  positivity

private abbrev mid : (net η).Sites T :=
  ⟨1, fun _ => start η, fun s _ => sc η T 0 s, 1, 1, rfl, one_ne_zero⟩

private abbrev last : (net η).Sites T :=
  ⟨1, fun _ => finish η, fun s _ => sc η T 4 s, 2, 1, rfl, one_ne_zero⟩

private abbrev head : (last η T).Head where
  k := 2
  col := ![3, 4]
  free := by
    intro j
    fin_cases j <;> rfl
  inj := by
    intro i j h
    fin_cases i <;> fin_cases j <;> first | rfl | exact absurd h (by decide)
  fresh := by
    intro i j
    change (0 : Fin 5) ≠ ![3, 4] j
    fin_cases j <;> decide
  coeff := fun s _ => ![co η T s, -co η T s]

private lemma ce (f : ℝ) (i : Fin 2) :
    ![dlogistic f, -dlogistic f] i =
      1 * (Ops.causalSoftmaxRow 1 ![f, 0] i - if i = 0 then 1 else 0) := by
  have hp := Real.exp_pos f
  fin_cases i <;> rw [Ops.causalSoftmaxRow_eq, Fin.sum_univ_two] <;>
    norm_num [dlogistic, show (0 : Fin 2) ≤ 1 by decide] <;> field_simp <;> ring

private lemma column :
    ∃ v, (∀ j, 0 < (head η T).coeff 0 j v * 1) ∧
      ∀ s ≤ T, (head η T).coeff s 0 v ≠ 0 :=
  (head η T).ce_column 0 (by decide : 1 < 2)
    (fun s _ => ![mom η T 5 s, 0]) (fun _ _ => 0) (fun _ _ => 1)
    (fun _ _ _ => one_pos) (fun s _ _ j => ce _ j)

private def proj (s : ℕ) := co η T s * (sc η T 4 s * (-mom η T 5 s * sc η T 4 s))

private abbrev P := (net η).productRow T

section Evaluation
variable {T} {s : ℕ} (ξ : (net η).Noise T)

private lemma ev_add (a b : E) :
    P η T s (add a b) ξ = P η T s a ξ + P η T s b ξ := by
  change (∑ j : Fin 2, P η T s (![a,b] j) ξ) = _
  rw [Fin.sum_univ_two]
  rfl

private lemma ev_rms (hs : s ≤ T) (i : Fin 10) (a : E) :
    P η T s (rms i a) ξ = sc η T i s * P η T s a ξ := by
  change NormNet.sN 1 ((net η).momR ((net η).regR T ξ) s i) * P η T s a ξ = _
  rw [Net.mom_const hs i ξ 0]
  rfl

private lemma ev_dl (hs : s ≤ T) (a : E) :
    P η T s (dl a) ξ = co η T s * P η T s a ξ := by
  change dlogistic ((net η).momR ((net η).regR T ξ) s 5) * P η T s a ξ = _
  rw [Net.mom_const hs 5 ξ 0]
  rfl

private lemma ev_times (hs : s ≤ T) (i : Fin 10) (a : E) :
    P η T s (timesMom i a) ξ = -mom η T i s * P η T s a ξ := by
  change -(net η).momR ((net η).regR T ξ) s i * P η T s a ξ = _
  rw [Net.mom_const hs i ξ 0]
  rfl

private lemma ev_vmul (i : Fin 5) (a : E) :
    P η T s (.vmul i a) ξ = P η T s (.vpar i) ξ * P η T s a ξ := rfl

private lemma ev_x : P η T s x ξ = (finish η).val T s ξ := by
  rw [x, ev_add]
  change _ = P η T s emb ξ + ∑ _ : Fin 1, 1 * P η T s (.row 3) ξ
  rw [Fin.sum_univ_one, one_mul]

private lemma ev_start : (start η).val T s ξ = P η T s emb ξ := by
  change P η T s emb ξ + (∑ i : Fin 0, (i.elim0 : ℝ) * P η T s (.row i.elim0) ξ) = _
  rw [Fintype.sum_empty, add_zero]

private lemma ev_h (hs : s ≤ T) : P η T s h = (mid η T).norm s 0 := by
  funext ξ
  rw [h, ev_vmul, ev_rms η ξ hs]
  change _ = sc η T 0 s * (P η T s (.vpar 1) ξ * (start η).val T s ξ)
  rw [ev_start, mul_left_comm]

private lemma mid_grad : (mid η T).Gradient (fun s _ => (back η).out T s) := by
  intro s hs ξ
  change (∑ _ : Fin 1, P η T s (rms 0 emb) ξ * P η T s dh ξ) =
    ∑ _ : Fin 1, (sc η T 0 s * (start η).val T s ξ) * (back η).out T s ξ
  rw [Fin.sum_univ_one, Fin.sum_univ_one, ev_rms η ξ hs.le, ev_start, dh, ev_add]
  congr 1
  change _ = ∑ i : Fin 2, 1 * P η T s (.row (![7, 8] i)) ξ
  rw [Fin.sum_univ_two, one_mul, one_mul]
  rfl

private lemma pull (j : Fin (last η T).n) :
    (head η T).pull s j ξ = co η T s * P η T s readout ξ := by
  change (∑ i : Fin 2, ![co η T s, -co η T s] i * P η T s (.vpar (![3, 4] i)) ξ) = _
  rw [Fin.sum_univ_two, readout, ev_add]
  change co η T s * P η T s (.vpar 3) ξ + -co η T s * P η T s (.vpar 4) ξ =
    co η T s * (P η T s (.vpar 3) ξ + -P η T s (.vpar 4) ξ)
  ring

private lemma last_grad : (last η T).Gradient (head η T).pull := by
  intro s hs ξ
  change (∑ _ : Fin 1, P η T s (rms 4 x) ξ * P η T s (dl readout) ξ) =
    ∑ j : Fin 1, (sc η T 4 s * (finish η).val T s ξ) * (head η T).pull s j ξ
  simp only [Fin.sum_univ_one, ev_rms η ξ hs.le, ev_x, ev_dl η ξ hs.le, pull]

private lemma ev_g (hs : s ≤ T) :
    P η T s g = (head η T).cot 0 s (sc η T 4 s)
      (fun ξ => proj η T s * (finish η).val T s ξ) := by
  funext ξ
  change P η T s g ξ = sc η T 4 s *
    (P η T s (.vpar 2) ξ * ((head η T).pull s 0 ξ)) +
    proj η T s * (finish η).val T s ξ
  rw [g, ev_dl η ξ hs, ev_rms η ξ hs, ev_add, ev_vmul, ev_times η ξ hs, ev_rms η ξ hs,
    ev_x, pull, proj]
  ring

end Evaluation

/-- All interface hypotheses, including the two complete gain gradients. -/
def block : (net η).Gated T where
  mid := mid η T
  i := 0
  act := ⟨fun _ => single η (b := false) 1 0 h rfl, fun _ => pick η (b := false) 1 0 h rfl,
    0, fun _ => rfl, fun _ => one_pos⟩
  lin := single η (b := false) 2 1 h rfl
  dy := ⟨fun _ => single η (b := true) 6 2 g rfl, fun _ => pick η (b := true) 6 2 g rfl,
    2, fun _ => rfl, fun _ => one_pos⟩
  pl := pick η (b := false) 2 1 h rfl
  ms := fun s _ _ => sc_pos η T 0 s
  xa := fun _ hs _ => ev_h η hs
  xl := fun _ hs => ev_h η hs
  branchBack := ⟨fun _ => back η, fun _ => ⟨0, one_ne_zero, by
    intro j hj
    fin_cases j
    · rfl
    · exact absurd hj (by decide : (0 : Fin 3) ≠ 1)⟩, 1, fun _ => rfl, fun _ => one_pos⟩
  mg := mid_grad η
  vjp := by
    intro j ξ
    change P η T 0 dv ξ = (∑ _ : Fin 1, 1 * P η T 0 (.row 6) ξ) *
      Ops.silu (∑ _ : Fin 1, 1 * P η T 0 (.row 1) ξ)
    simp only [Fin.sum_univ_one, one_mul]
    exact RE.eval_prod (.row 6) gate _ _ _
  last := last η T
  head := head η T
  fg := last_grad η
  p := fun _ => 0
  v := (column η T).choose
  sign := 1
  first := (column η T).choose_spec.1
  fs := fun _ => sc_pos η T 4 0
  score := (column η T).choose_spec.2
  α := fun s _ => sc η T 4 s
  main := fun s _ _ => sc_pos η T 4 s
  rest := fun s _ ξ => proj η T s * (finish η).val T s ξ
  skip := fun s _ _ => .mul _ (.stream _ ((head η T).fresh 0 _))
  xd := fun _ hs _ => ev_g η hs

theorem trained_both (e : E)
    (he : e ∈ [(block η T).lin.expr, RE.lip Ops.silu ((block η T).act.row (block η T).i).expr]) :
    ∃ c > 0, RowStats (M := (net η).nMat T) (fun _ W i =>
      Ops.mulElem ((net η).trained T T ((block η T).dy.row (block η T).i).expr W i) ((net η).trained T T e W i) ^ 2) c :=
  ⟨_, (block η T).trained (poly η) (wf η) le_rfl e he⟩

/-- The witness has positive mean-square gain motion on the actual run. -/
theorem moving (ht : 1 ≤ T) (hη : η ≠ 0) :
    ∃ c > 0, RowStats (M := (net η).nMat T) (fun _ W i =>
      ((net η).trained T 1 (.vpar 1) W i - 1) ^ 2) c :=
  (block η T).movement (poly η) (wf η) ht hη

end TensorEngine.Programs.AdamNet.Residual
