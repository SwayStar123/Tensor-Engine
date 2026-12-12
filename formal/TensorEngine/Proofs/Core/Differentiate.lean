import TensorEngine.Core.Differentiate
import TensorEngine.Proofs.Core.Program

/-! Every returned derivative program computes the real derivative at every input. Both programs
are read through the very same slot evaluator as the Gaussian checker. -/

open TensorEngine.Ops

noncomputable section

namespace TensorEngine.Core.Interval

namespace Form

def eval (ρ : ℕ → ℝ) (x : ℝ) : Form → ℝ
  | .rat q => q
  | .pi => Real.pi
  | .param i => ρ i
  | .var => x
  | .add a b => eval ρ x a + eval ρ x b
  | .sub a b => eval ρ x a - eval ρ x b
  | .mul a b => eval ρ x a * eval ρ x b
  | .neg a => -eval ρ x a
  | .sq a => eval ρ x a ^ 2
  | .inv a => (eval ρ x a)⁻¹
  | .sqrt a => Real.sqrt (eval ρ x a)
  | .exp a => Real.exp (eval ρ x a)
  | .tanh a => Real.tanh (eval ρ x a)
  | .erf a => ScalarErf.erf (eval ρ x a)
  | .sin a => Real.sin (eval ρ x a)
  | .softplus a => softplusR (eval ρ x a)

lemma eval_scale (ρ : ℕ → ℝ) (x : ℝ) (r : ℚ) (a : Form) :
    eval ρ x (a.scale r) = eval ρ (r * x) a := by
  induction a <;> simp_all [scale, eval]

lemma fixed_eval (ρ : ℕ → ℝ) (x y : ℝ) {a : Form} (h : a.fixed = true) :
    eval ρ x a = eval ρ y a := by
  induction a <;> simp_all [fixed, eval]

lemma diff_sound (ρ : ℕ → ℝ) (x : ℝ) {a d : Form} (h : a.diff = some d) :
    HasDerivAt (fun z => eval ρ z a) (eval ρ x d) x := by
  induction a generalizing d with
  | rat | pi | param | var =>
    simp only [diff, Option.some.injEq] at h
    subst d
    simp [eval, hasDerivAt_id', hasDerivAt_const]
  | inv a | sqrt a =>
    simp only [diff] at h
    split at h
    · rename_i hf
      obtain rfl := Option.some.inj h
      simp only [eval, fixed_eval ρ _ x hf, Rat.cast_zero]
      exact hasDerivAt_const _ _
    cases h
  | add a b ia ib | sub a b ia ib | mul a b ia ib =>
    simp only [diff, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
    obtain ⟨da, ha, db, hb, rfl⟩ := h
    first
    | exact (ia ha).add (ib hb)
    | exact (ia ha).sub (ib hb)
    | exact (ia ha).mul (ib hb)
  | neg a ih | sq a ih | exp a ih | tanh a ih | erf a ih | sin a ih | softplus a ih =>
    simp only [diff, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
    obtain ⟨da, ha, rfl⟩ := h
    have H := ih ha
    first
    | exact H.neg
    | exact H.exp
    | refine ((hasDerivAt_tanh' _).comp x H).congr_deriv ?_
      simp [eval]
    | refine (H.pow 2).congr_deriv ?_
      norm_num [eval]
    | refine ((hasDerivAt_erf _).comp x H).congr_deriv ?_
      simp [RJ.erf1, eval, div_eq_mul_inv]
    | refine ((Real.hasDerivAt_sin _).comp x H).congr_deriv ?_
      simp [eval, ← div_eq_mul_inv, Real.sin_add_pi_div_two]
    | refine ((hasDerivAt_softplusR _).comp x H).congr_deriv ?_
      simp [eval, Ival.sigmoidR_eq]

end Form

lemma form_sound (ρ : ℕ → ℝ) (x : ℝ) :
    Ops.Sound (fun a e => a = Form.eval ρ x e) (valOps ρ x) formOps where
  rat _ := rfl
  pi := rfl
  param _ := rfl
  var := rfl
  add ha hb := by simp only [valOps, formOps, Form.eval, ha, hb]
  sub ha hb := by simp only [valOps, formOps, Form.eval, ha, hb]
  mul ha hb := by simp only [valOps, formOps, Form.eval, ha, hb]
  neg ha := by simp only [valOps, formOps, Form.eval, ha]
  abs _ h := by cases h
  sq ha := by simp only [valOps, formOps, Form.eval, ha]
  inv ha h := ⟨_, rfl, Option.some.inj h ▸ by simp only [Form.eval, ha]⟩
  sqrt ha h := ⟨_, rfl, Option.some.inj h ▸ by simp only [Form.eval, ha]⟩
  exp ha := by simp only [valOps, formOps, Form.eval, ha]
  tanh ha := by simp only [valOps, formOps, Form.eval, ha]
  erf ha := by simp only [valOps, formOps, Form.eval, ha]
  sin ha h := ⟨_, rfl, Option.some.inj h ▸ by simp only [Form.eval, ha]⟩
  softplus ha h := ⟨_, rfl, Option.some.inj h ▸ by simp only [Form.eval, ha]⟩

lemma expression_sound {p : List Instr} {k : ℕ} {a : Form} (h : expression p k = some a)
    (ρ : ℕ → ℝ) : denote p k ρ = fun x => Form.eval ρ x a := by
  obtain ⟨st, hs, rfl⟩ := Option.map_eq_some_iff.mp h
  funext x
  obtain ⟨s, hr, hrel⟩ := Ops.slot_rel (form_sound ρ x) hs
  simpa only [denote, hr, Option.elim_some] using hrel k

theorem differentiate_sound {p q : List Instr} {k j : ℕ} {r : ℚ} (h : differentiate p k r = some (q, j))
    (ρ : ℕ → ℝ) (x : ℝ) : HasDerivAt (denote p k ρ) (denote q j ρ x) (r * x) := by
  simp only [differentiate, bind, Option.bind_eq_some_iff] at h
  obtain ⟨a, ha, d, hd, he⟩ := h
  split at he
  split at he
  · rename_i hr
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj he)
    simp only [expression_sound ha, expression_sound hr, Form.eval_scale]
    exact Form.diff_sound ρ _ hd
  cases he

end TensorEngine.Core.Interval
