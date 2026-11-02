import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Elementary
import TensorEngine.Proofs.Gelu.Cdf
import TensorEngine.Proofs.LearningRateTransfer.Instance.OneStep

/-! Straight-line programs over ℝ with parameters, their real values and first and half-second x-derivatives, and
interval and interval-jet evaluation sound for every x in the input interval and every parameter in the box. -/

open TensorEngine.Ops

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance.Window.Check

/-- One instruction; its slot arguments are absolute indices of earlier slots (slot k is the k-th instruction). -/
inductive Instr
  | rat (q : ℚ)
  | pi
  | param (i : ℕ)
  | var
  | add (i j : ℕ)
  | sub (i j : ℕ)
  | mul (i j : ℕ)
  | neg (i : ℕ)
  | sq (i : ℕ)
  | inv (i : ℕ)
  | sqrt (i : ℕ)
  | exp (i : ℕ)
  | tanh (i : ℕ)
  | erf (i : ℕ)

/-- An evaluation algebra; the partial operations refuse (`none`) where their enclosure is not proved sound. -/
structure Ops (α : Type) where
  rat : ℚ → α
  pi : α
  param : ℕ → α
  var : α
  add : α → α → α
  sub : α → α → α
  mul : α → α → α
  neg : α → α
  sq : α → α
  inv : α → Option α
  sqrt : α → Option α
  exp : α → Option α
  tanh : α → Option α
  erf : α → Option α

/-- The k-th entry of a list, `d` past its end. -/
def nth {α : Type} (d : α) : List α → ℕ → α
  | [], _ => d
  | a :: _, 0 => a
  | _ :: l, k + 1 => nth d l k

lemma nth_cons_zero {α : Type} (d a : α) (l : List α) : nth d (a :: l) 0 = a := rfl

lemma nth_cons_of_ne {α : Type} (d a : α) (l : List α) {k : ℕ} (hk : k ≠ 0) :
    nth d (a :: l) k = nth d l (k - 1) := by
  obtain ⟨j, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hk
  rfl

namespace Ops

variable {α β : Type}

/-- Slot i of a reversed slot list of length n. -/
def slot (o : Ops α) (st : List α) (n i : ℕ) : α := nth o.var st (n - 1 - i)

/-- The value of one instruction given the reversed list `st` of the n earlier slots. -/
def step (o : Ops α) (st : List α) (n : ℕ) : Instr → Option α
  | .rat q => some (o.rat q)
  | .pi => some o.pi
  | .param i => some (o.param i)
  | .var => some o.var
  | .add i j => some (o.add (o.slot st n i) (o.slot st n j))
  | .sub i j => some (o.sub (o.slot st n i) (o.slot st n j))
  | .mul i j => some (o.mul (o.slot st n i) (o.slot st n j))
  | .neg i => some (o.neg (o.slot st n i))
  | .sq i => some (o.sq (o.slot st n i))
  | .inv i => o.inv (o.slot st n i)
  | .sqrt i => o.sqrt (o.slot st n i)
  | .exp i => o.exp (o.slot st n i)
  | .tanh i => o.tanh (o.slot st n i)
  | .erf i => o.erf (o.slot st n i)

/-- Runs a program, pushing each slot onto the reversed slot list. -/
def run (o : Ops α) : List Instr → List α → ℕ → Option (List α)
  | [], st, _ => some st
  | ins :: p, st, n => (o.step st n ins).bind fun a => o.run p (a :: st) (n + 1)

/-- The last slot of a program. -/
def eval (o : Ops α) (p : List Instr) : Option α := (o.run p [] 0).bind List.head?

/-- `R` relates the operations of `o` (total on related inputs) to those of `O`. -/
structure Sound (R : α → β → Prop) (o : Ops α) (O : Ops β) : Prop where
  rat : ∀ q, R (o.rat q) (O.rat q)
  pi : R o.pi O.pi
  param : ∀ i, R (o.param i) (O.param i)
  var : R o.var O.var
  add : ∀ {a b A B}, R a A → R b B → R (o.add a b) (O.add A B)
  sub : ∀ {a b A B}, R a A → R b B → R (o.sub a b) (O.sub A B)
  mul : ∀ {a b A B}, R a A → R b B → R (o.mul a b) (O.mul A B)
  neg : ∀ {a A}, R a A → R (o.neg a) (O.neg A)
  sq : ∀ {a A}, R a A → R (o.sq a) (O.sq A)
  inv : ∀ {a A B}, R a A → O.inv A = some B → ∃ b, o.inv a = some b ∧ R b B
  sqrt : ∀ {a A B}, R a A → O.sqrt A = some B → ∃ b, o.sqrt a = some b ∧ R b B
  exp : ∀ {a A B}, R a A → O.exp A = some B → ∃ b, o.exp a = some b ∧ R b B
  tanh : ∀ {a A B}, R a A → O.tanh A = some B → ∃ b, o.tanh a = some b ∧ R b B
  erf : ∀ {a A B}, R a A → O.erf A = some B → ∃ b, o.erf a = some b ∧ R b B

lemma nth_rel {R : α → β → Prop} {d : α} {D : β} (hd : R d D) :
    ∀ {st : List α} {St : List β}, List.Forall₂ R st St → ∀ k, R (nth d st k) (nth D St k)
  | _, _, .nil, _ => hd
  | _, _, .cons h _, 0 => h
  | _, _, .cons _ hs, k + 1 => nth_rel hd hs k

lemma step_rel {R : α → β → Prop} {o : Ops α} {O : Ops β} (h : Sound R o O) {st : List α} {St : List β}
    (hs : List.Forall₂ R st St) (n : ℕ) {ins : Instr} {B : β} (hB : O.step St n ins = some B) :
    ∃ b, o.step st n ins = some b ∧ R b B := by
  have hl : ∀ i, R (o.slot st n i) (O.slot St n i) := fun i => nth_rel h.var hs _
  cases ins with
  | rat q => exact ⟨_, rfl, Option.some_inj.mp hB ▸ h.rat q⟩
  | pi => exact ⟨_, rfl, Option.some_inj.mp hB ▸ h.pi⟩
  | param i => exact ⟨_, rfl, Option.some_inj.mp hB ▸ h.param i⟩
  | var => exact ⟨_, rfl, Option.some_inj.mp hB ▸ h.var⟩
  | add i j => exact ⟨_, rfl, Option.some_inj.mp hB ▸ h.add (hl i) (hl j)⟩
  | sub i j => exact ⟨_, rfl, Option.some_inj.mp hB ▸ h.sub (hl i) (hl j)⟩
  | mul i j => exact ⟨_, rfl, Option.some_inj.mp hB ▸ h.mul (hl i) (hl j)⟩
  | neg i => exact ⟨_, rfl, Option.some_inj.mp hB ▸ h.neg (hl i)⟩
  | sq i => exact ⟨_, rfl, Option.some_inj.mp hB ▸ h.sq (hl i)⟩
  | inv i => exact h.inv (hl i) hB
  | sqrt i => exact h.sqrt (hl i) hB
  | exp i => exact h.exp (hl i) hB
  | tanh i => exact h.tanh (hl i) hB
  | erf i => exact h.erf (hl i) hB

lemma run_rel {R : α → β → Prop} {o : Ops α} {O : Ops β} (h : Sound R o O) :
    ∀ (p : List Instr) {st : List α} {St St' : List β} (n : ℕ), List.Forall₂ R st St →
      O.run p St n = some St' → ∃ st', o.run p st n = some st' ∧ List.Forall₂ R st' St'
  | [], _, _, _, _, hs, hr => ⟨_, rfl, Option.some_inj.mp hr ▸ hs⟩
  | ins :: p, st, St, St', n, hs, hr => by
    obtain ⟨B, hB, hr⟩ := Option.bind_eq_some_iff.mp hr
    obtain ⟨b, hb, hbB⟩ := step_rel h hs n hB
    obtain ⟨st', h1, h2⟩ := run_rel h p (n + 1) (.cons hbB hs) hr
    exact ⟨st', by simp only [run, hb, Option.bind_some, h1], h2⟩

/-- Soundness of `eval`: a related algebra's evaluation succeeds with a related last slot. -/
theorem eval_rel {R : α → β → Prop} {o : Ops α} {O : Ops β} (h : Sound R o O) {p : List Instr} {B : β}
    (hB : O.eval p = some B) : ∃ b, o.eval p = some b ∧ R b B := by
  obtain ⟨St, hSt, hB⟩ := Option.bind_eq_some_iff.mp hB
  obtain ⟨st, hst, hrel⟩ := run_rel h p 0 .nil hSt
  cases hrel with
  | nil => simp at hB
  | cons hb _ => exact ⟨_, by simp [eval, hst], Option.some_inj.mp hB ▸ hb⟩

end Ops

/-! ### Real semantics -/

/-- Real values of the slots at parameters ρ and input x. -/
def valOps (ρ : ℕ → ℝ) (x : ℝ) : Ops ℝ where
  rat q := q
  pi := Real.pi
  param i := ρ i
  var := x
  add a b := a + b
  sub a b := a - b
  mul a b := a * b
  neg a := -a
  sq a := a ^ 2
  inv a := some a⁻¹
  sqrt a := some (Real.sqrt a)
  exp a := some (Real.exp a)
  tanh a := some (Real.tanh a)
  erf a := some (ScalarErf.erf a)

/-- The real function a program computes. -/
def denote (p : List Instr) (ρ : ℕ → ℝ) (x : ℝ) : ℝ := ((valOps ρ x).eval p).getD 0

/-- A real 2-jet: value, first derivative and half the second derivative. -/
structure RJ where
  v : ℝ
  d1 : ℝ
  d2 : ℝ

namespace RJ

/-- A constant jet. -/
def const (c : ℝ) : RJ := ⟨c, 0, 0⟩

/-- The jet of g ∘ a, given g′ = g1 and g″/2 = g2. -/
def comp (g g1 g2 : ℝ → ℝ) (a : RJ) : RJ := ⟨g a.v, g1 a.v * a.d1, g1 a.v * a.d2 + g2 a.v * a.d1 ^ 2⟩

/-- erf′ = (2/√π) e^{−t²}. -/
def erf1 (t : ℝ) : ℝ := 2 / Real.sqrt Real.pi * Real.exp (-t ^ 2)

end RJ

/-- Real jets of the slots, as functions of x. -/
def jetOps (ρ : ℕ → ℝ) : Ops (ℝ → RJ) where
  rat q := fun _ => RJ.const q
  pi := fun _ => RJ.const Real.pi
  param i := fun _ => RJ.const (ρ i)
  var := fun x => ⟨x, 1, 0⟩
  add a b := fun x => ⟨(a x).v + (b x).v, (a x).d1 + (b x).d1, (a x).d2 + (b x).d2⟩
  sub a b := fun x => ⟨(a x).v - (b x).v, (a x).d1 - (b x).d1, (a x).d2 - (b x).d2⟩
  mul a b := fun x => ⟨(a x).v * (b x).v, (a x).v * (b x).d1 + (a x).d1 * (b x).v,
    (a x).v * (b x).d2 + (a x).d1 * (b x).d1 + (a x).d2 * (b x).v⟩
  neg a := fun x => ⟨-(a x).v, -(a x).d1, -(a x).d2⟩
  sq a := fun x => ⟨(a x).v ^ 2, (a x).v * (a x).d1 * 2, (a x).v * (a x).d2 * 2 + (a x).d1 ^ 2⟩
  inv a := some fun x => (a x).comp (·⁻¹) (fun t => -(t⁻¹ ^ 2)) (fun t => t⁻¹ * t⁻¹ ^ 2)
  sqrt a := some fun x => (a x).comp Real.sqrt (fun t => 1 / 2 * (Real.sqrt t)⁻¹)
    (fun t => -(1 / 8 * (t⁻¹ * (Real.sqrt t)⁻¹)))
  exp a := some fun x => (a x).comp Real.exp Real.exp (fun t => Real.exp t * (1 / 2))
  tanh a := some fun x => (a x).comp Real.tanh (fun t => 1 - Real.tanh t ^ 2)
    (fun t => -(Real.tanh t * (1 - Real.tanh t ^ 2)))
  erf a := some fun x => (a x).comp ScalarErf.erf RJ.erf1 (fun t => -(t * RJ.erf1 t))

/-- The jet of a program's function at x. -/
def realJet (p : List Instr) (ρ : ℕ → ℝ) (x : ℝ) : RJ := ((jetOps ρ).eval p).getD (fun _ => RJ.const 0) x

/-- The first x-derivative of a program's function. -/
def deriv1 (p : List Instr) (ρ : ℕ → ℝ) (x : ℝ) : ℝ := (realJet p ρ x).d1

/-- Half the second x-derivative of a program's function. -/
def deriv2 (p : List Instr) (ρ : ℕ → ℝ) (x : ℝ) : ℝ := (realJet p ρ x).d2

lemma jet_val (ρ : ℕ → ℝ) (x : ℝ) : Ops.Sound (fun F a => (F x).v = a) (jetOps ρ) (valOps ρ x) where
  rat _ := rfl
  pi := rfl
  param _ := rfl
  var := rfl
  add ha hb := by simp only [jetOps, valOps, ← ha, ← hb]
  sub ha hb := by simp only [jetOps, valOps, ← ha, ← hb]
  mul ha hb := by simp only [jetOps, valOps, ← ha, ← hb]
  neg ha := by simp only [jetOps, valOps, ← ha]
  sq ha := by simp only [jetOps, valOps, ← ha]
  inv ha hB := ⟨_, rfl, by simp only [valOps, ← ha, Option.some_inj] at hB; exact hB⟩
  sqrt ha hB := ⟨_, rfl, by simp only [valOps, ← ha, Option.some_inj] at hB; exact hB⟩
  exp ha hB := ⟨_, rfl, by simp only [valOps, ← ha, Option.some_inj] at hB; exact hB⟩
  tanh ha hB := ⟨_, rfl, by simp only [valOps, ← ha, Option.some_inj] at hB; exact hB⟩
  erf ha hB := ⟨_, rfl, by simp only [valOps, ← ha, Option.some_inj] at hB; exact hB⟩

lemma valOps_run (ρ : ℕ → ℝ) (x : ℝ) :
    ∀ (p : List Instr) (st : List ℝ) (n : ℕ), ∃ st', (valOps ρ x).run p st n = some st'
  | [], st, _ => ⟨st, rfl⟩
  | ins :: p, st, n => by
    obtain ⟨a, ha⟩ : ∃ a, (valOps ρ x).step st n ins = some a := by cases ins <;> exact ⟨_, rfl⟩
    simpa only [Ops.run, ha, Option.bind_some] using valOps_run ρ x p (a :: st) (n + 1)

/-- The value component of the real jet is the program's function. -/
theorem realJet_v (p : List Instr) (ρ : ℕ → ℝ) (x : ℝ) : (realJet p ρ x).v = denote p ρ x := by
  obtain ⟨st, hst⟩ := valOps_run ρ x p [] 0
  obtain ⟨st', h1, h2⟩ := Ops.run_rel (jet_val ρ x) p 0 .nil hst
  unfold realJet denote Ops.eval
  rw [hst, h1]
  cases h2 with
  | nil => simp [RJ.const]
  | cons hb _ => simp [hb]

/-! ### Real derivative facts -/

/-- erf′ = (2/√π) e^{−t²}. -/
lemma hasDerivAt_erf (t : ℝ) : HasDerivAt (ScalarErf.erf : ℝ → ℝ) (RJ.erf1 t) t := by
  have h := ((Gelu.hasDerivAt_normCdf (Real.sqrt 2 * t)).comp t
    ((hasDerivAt_id t).const_mul (Real.sqrt 2))).const_mul 2 |>.sub_const 1
  have hf : (ScalarErf.erf : ℝ → ℝ) = fun u => 2 * (normCdf ∘ (Real.sqrt 2 * ·)) u - 1 :=
    funext fun _ => rfl
  rw [hf]
  convert h using 1
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hpi : Real.sqrt (2 * Real.pi) = Real.sqrt 2 * Real.sqrt Real.pi := Real.sqrt_mul (by norm_num) _
  have hs : 0 < Real.sqrt 2 := by positivity
  have hp : 0 < Real.sqrt Real.pi := Real.sqrt_pos.mpr Real.pi_pos
  simp only [RJ.erf1, normPdf, mul_pow, h2, hpi]
  field_simp

lemma hasDerivAt_erf1 (t : ℝ) : HasDerivAt RJ.erf1 (2 * -(t * RJ.erf1 t)) t := by
  refine ((((hasDerivAt_id t).pow 2).neg.exp).const_mul (2 / Real.sqrt Real.pi)).congr_deriv ?_
  simp only [RJ.erf1, Pi.neg_apply, Pi.pow_apply, id]
  ring

lemma hasDerivAt_tanh1 (t : ℝ) :
    HasDerivAt (fun t => 1 - Real.tanh t ^ 2) (2 * -(Real.tanh t * (1 - Real.tanh t ^ 2))) t := by
  refine (((hasDerivAt_tanh t).pow 2).const_sub 1).congr_deriv ?_
  simp only [d]
  ring

lemma hasDerivAt_inv1 {t : ℝ} (ht : t ≠ 0) :
    HasDerivAt (fun t : ℝ => -(t⁻¹ ^ 2)) (2 * (t⁻¹ * t⁻¹ ^ 2)) t := by
  refine (((hasDerivAt_inv ht).pow 2).neg).congr_deriv ?_
  norm_num
  field_simp

lemma hasDerivAt_sqrt' {t : ℝ} (ht : 0 < t) : HasDerivAt Real.sqrt (1 / 2 * (Real.sqrt t)⁻¹) t := by
  refine (Real.hasDerivAt_sqrt ht.ne').congr_deriv ?_
  field_simp

lemma hasDerivAt_sqrt1 {t : ℝ} (ht : 0 < t) :
    HasDerivAt (fun t => 1 / 2 * (Real.sqrt t)⁻¹) (2 * -(1 / 8 * (t⁻¹ * (Real.sqrt t)⁻¹))) t := by
  have hs : 0 < Real.sqrt t := Real.sqrt_pos.mpr ht
  refine (((hasDerivAt_sqrt' ht).inv hs.ne').const_mul (1 / 2)).congr_deriv ?_
  rw [Real.sq_sqrt ht.le]
  field_simp
  ring

lemma comp_hasDerivAt {F : ℝ → RJ} {g g1 g2 : ℝ → ℝ} {y : ℝ}
    (h0 : HasDerivAt (fun z => (F z).v) (F y).d1 y) (h1 : HasDerivAt (fun z => (F z).d1) (2 * (F y).d2) y)
    (hg : HasDerivAt g (g1 (F y).v) (F y).v) (hg1 : HasDerivAt g1 (2 * g2 (F y).v) (F y).v) :
    HasDerivAt (fun z => ((F z).comp g g1 g2).v) ((F y).comp g g1 g2).d1 y ∧
      HasDerivAt (fun z => ((F z).comp g g1 g2).d1) (2 * ((F y).comp g g1 g2).d2) y := by
  refine ⟨hg.comp y h0, ((hg1.comp y h0).mul h1).congr_deriv ?_⟩
  simp only [RJ.comp, Function.comp]
  ring

/-! ### Interval evaluation -/

namespace Ival

/-- The point 0. -/
def zero : Ival := ⟨0, 0⟩

/-- The point 1. -/
def one : Ival := ofInt 1

/-- 2/√π, the coefficient of erf′. -/
def erfC : Ival := mul (ofRat 2 2) (inv (sqrt pi))

lemma mem_zero : zero.Mem 0 := by simp [MemAt, zero]

lemma mem_one : one.Mem 1 := by simpa [one] using mem_ofInt 1

lemma mem_rat (q : ℚ) : (ofRat q q).Mem q := mem_ofRat le_rfl le_rfl

lemma ne_zero_of_invOk {I : Ival} {t : ℝ} (h : I.invOk = true) (ht : I.Mem t) : t ≠ 0 := by
  rcases Bool.or_eq_true_iff.mp h with h | h
  · exact (pos_sound h ht).ne'
  · have h0 : ¬ 0 ≤ I.hi := fun h0 => by simp [(nonneg_iff _).mpr h0] at h
    have hh : (I.hi : ℝ) < 0 := by exact_mod_cast not_le.mp h0
    exact (lt_of_le_of_lt ht.2 (div_neg_of_neg_of_pos hh (by positivity))).ne

lemma mem_erfC : erfC.Mem (2 / Real.sqrt Real.pi) := by
  have h := mem_mul (mem_rat 2) (mem_inv (mem_sqrt mem_pi) (by decide +kernel))
  rw [Rat.cast_ofNat] at h
  rw [div_eq_mul_inv]
  exact h

end Ival

/-- Interval values of the slots for parameters in `box` and x in `X`. -/
def ivalOps (box : List Ival) (X : Ival) : Ops Ival where
  rat q := Ival.ofRat q q
  pi := Ival.pi
  param i := nth Ival.zero box i
  var := X
  add := Ival.add
  sub := Ival.sub
  mul := Ival.mul
  neg := Ival.neg
  sq := Ival.sq
  inv A := bif A.invOk then some A.inv else none
  sqrt A := bif A.pos then some A.sqrt else none
  exp A := some A.exp
  tanh A := some A.tanh
  erf A := some A.erf

/-- Every parameter lies in its interval of the box. -/
def InBox (box : List Ival) (ρ : ℕ → ℝ) : Prop := ∀ i, (nth Ival.zero box i).Mem (ρ i)

lemma ival_sound {box : List Ival} {ρ : ℕ → ℝ} {X : Ival} {x : ℝ} (hρ : InBox box ρ) (hx : X.Mem x) :
    Ops.Sound (fun a A => Ival.Mem A a) (valOps ρ x) (ivalOps box X) where
  rat q := Ival.mem_rat q
  pi := Ival.mem_pi
  param i := hρ i
  var := hx
  add := Ival.memAt_add
  sub := Ival.memAt_sub
  mul := Ival.mem_mul
  neg := Ival.memAt_neg
  sq := Ival.mem_sq
  inv {a A B} ha hB := by
    cases h : A.invOk <;>
      simp only [ivalOps, h, Bool.cond_false, Bool.cond_true, reduceCtorEq, Option.some_inj] at hB
    exact ⟨_, rfl, hB ▸ Ival.mem_inv ha h⟩
  sqrt {a A B} ha hB := by
    cases h : A.pos <;>
      simp only [ivalOps, h, Bool.cond_false, Bool.cond_true, reduceCtorEq, Option.some_inj] at hB
    exact ⟨_, rfl, hB ▸ Ival.mem_sqrt ha⟩
  exp ha hB := ⟨_, rfl, Option.some_inj.mp hB ▸ Ival.mem_exp ha⟩
  tanh ha hB := ⟨_, rfl, Option.some_inj.mp hB ▸ Ival.mem_tanh ha⟩
  erf ha hB := ⟨_, rfl, Option.some_inj.mp hB ▸ Ival.mem_erf ha⟩

/-- Interval evaluation encloses the program's value at every x in `X` and every ρ in the box. -/
theorem ival_mem {box : List Ival} {ρ : ℕ → ℝ} {X : Ival} {x : ℝ} {p : List Instr} {I : Ival}
    (hρ : InBox box ρ) (hx : X.Mem x) (h : (ivalOps box X).eval p = some I) : I.Mem (denote p ρ x) := by
  obtain ⟨a, ha, hI⟩ := Ops.eval_rel (ival_sound hρ hx) h
  simpa [denote, ha] using hI

/-! ### Interval-jet evaluation -/

/-- Intervals for a value, its first derivative and half its second derivative. -/
structure IJ where
  v : Ival
  d1 : Ival
  d2 : Ival

namespace IJ

/-- Componentwise membership. -/
def Mem (A : IJ) (a : RJ) : Prop := A.v.Mem a.v ∧ A.d1.Mem a.d1 ∧ A.d2.Mem a.d2

/-- A constant jet. -/
def const (C : Ival) : IJ := ⟨C, Ival.zero, Ival.zero⟩

/-- The jet of g ∘ a from enclosures G, G1, G2 of g, g′, g″/2 at a. -/
def comp (A : IJ) (G G1 G2 : Ival) : IJ :=
  ⟨G, Ival.mul G1 A.d1, Ival.add (Ival.mul G1 A.d2) (Ival.mul G2 (Ival.sq A.d1))⟩

/-- ½. -/
def half : Ival := Ival.ofRat (1 / 2) (1 / 2)

/-- ⅛. -/
def eighth : Ival := Ival.ofRat (1 / 8) (1 / 8)

lemma mem_half : half.Mem (1 / 2) := by simpa [half] using Ival.mem_rat (1 / 2)

lemma mem_eighth : eighth.Mem (1 / 8) := by simpa [eighth] using Ival.mem_rat (1 / 8)

end IJ

/-- Interval jets of the slots for parameters in `box` and x in `X`. -/
def jetIOps (box : List Ival) (X : Ival) : Ops IJ where
  rat q := IJ.const (Ival.ofRat q q)
  pi := IJ.const Ival.pi
  param i := IJ.const (nth Ival.zero box i)
  var := ⟨X, Ival.one, Ival.zero⟩
  add A B := ⟨A.v.add B.v, A.d1.add B.d1, A.d2.add B.d2⟩
  sub A B := ⟨A.v.sub B.v, A.d1.sub B.d1, A.d2.sub B.d2⟩
  mul A B := ⟨A.v.mul B.v, (A.v.mul B.d1).add (A.d1.mul B.v),
    ((A.v.mul B.d2).add (A.d1.mul B.d1)).add (A.d2.mul B.v)⟩
  neg A := ⟨A.v.neg, A.d1.neg, A.d2.neg⟩
  sq A := ⟨A.v.sq, (A.v.mul A.d1).mulNat 2, ((A.v.mul A.d2).mulNat 2).add A.d1.sq⟩
  inv A := bif A.v.invOk then some (A.comp A.v.inv A.v.inv.sq.neg (A.v.inv.mul A.v.inv.sq)) else none
  sqrt A := bif A.v.pos && A.v.sqrt.invOk then
      some (A.comp A.v.sqrt (IJ.half.mul A.v.sqrt.inv) (IJ.eighth.mul (A.v.inv.mul A.v.sqrt.inv)).neg)
    else none
  exp A := some (A.comp A.v.exp A.v.exp (A.v.exp.mul IJ.half))
  tanh A := some (A.comp A.v.tanh (Ival.one.sub A.v.tanh.sq) (A.v.tanh.mul (Ival.one.sub A.v.tanh.sq)).neg)
  erf A := some (A.comp A.v.erf (Ival.erfC.mul A.v.sq.neg.exp) (A.v.mul (Ival.erfC.mul A.v.sq.neg.exp)).neg)

/-- `A` encloses the jet of the slot function `F` at every x of `X`, which has the stated derivatives there. -/
def JetRel (X : Ival) (F : ℝ → RJ) (A : IJ) : Prop :=
  ∀ y, X.Mem y → A.Mem (F y) ∧ HasDerivAt (fun z => (F z).v) (F y).d1 y ∧
    HasDerivAt (fun z => (F z).d1) (2 * (F y).d2) y

lemma jetRel_const {X : Ival} {c : ℝ} {C : Ival} (h : C.Mem c) : JetRel X (fun _ => RJ.const c) (IJ.const C) :=
  fun _ _ => ⟨⟨h, Ival.mem_zero, Ival.mem_zero⟩, hasDerivAt_const _ _, (hasDerivAt_const _ _).congr_deriv (by
    simp [RJ.const])⟩

lemma jetRel_comp {X : Ival} {F : ℝ → RJ} {A : IJ} {g g1 g2 : ℝ → ℝ} {G G1 G2 : Ival} (hA : JetRel X F A)
    (h : ∀ t, A.v.Mem t → G.Mem (g t) ∧ G1.Mem (g1 t) ∧ G2.Mem (g2 t) ∧ HasDerivAt g (g1 t) t ∧
      HasDerivAt g1 (2 * g2 t) t) :
    JetRel X (fun y => (F y).comp g g1 g2) (A.comp G G1 G2) := by
  intro y hy
  obtain ⟨⟨m0, m1, m2⟩, d0, d1⟩ := hA y hy
  obtain ⟨hG, hG1, hG2, dg, dg1⟩ := h _ m0
  exact ⟨⟨hG, Ival.mem_mul hG1 m1, Ival.memAt_add (Ival.mem_mul hG1 m2) (Ival.mem_mul hG2 (Ival.mem_sq m1))⟩,
    comp_hasDerivAt d0 d1 dg dg1⟩

lemma jet_sound {box : List Ival} {ρ : ℕ → ℝ} {X : Ival} (hρ : InBox box ρ) :
    Ops.Sound (JetRel X) (jetOps ρ) (jetIOps box X) where
  rat q := jetRel_const (Ival.mem_rat q)
  pi := jetRel_const Ival.mem_pi
  param i := jetRel_const (hρ i)
  var y hy := ⟨⟨hy, Ival.mem_one, Ival.mem_zero⟩, hasDerivAt_id y, (hasDerivAt_const y (1 : ℝ)).congr_deriv (by
    simp [jetOps])⟩
  add {a b A B} ha hb y hy := by
    obtain ⟨⟨a0, a1, a2⟩, da0, da1⟩ := ha y hy
    obtain ⟨⟨b0, b1, b2⟩, db0, db1⟩ := hb y hy
    exact ⟨⟨Ival.memAt_add a0 b0, Ival.memAt_add a1 b1, Ival.memAt_add a2 b2⟩, da0.add db0,
      (da1.add db1).congr_deriv (by simp only [jetOps]; ring)⟩
  sub {a b A B} ha hb y hy := by
    obtain ⟨⟨a0, a1, a2⟩, da0, da1⟩ := ha y hy
    obtain ⟨⟨b0, b1, b2⟩, db0, db1⟩ := hb y hy
    exact ⟨⟨Ival.memAt_sub a0 b0, Ival.memAt_sub a1 b1, Ival.memAt_sub a2 b2⟩, da0.sub db0,
      (da1.sub db1).congr_deriv (by simp only [jetOps]; ring)⟩
  mul {a b A B} ha hb y hy := by
    obtain ⟨⟨a0, a1, a2⟩, da0, da1⟩ := ha y hy
    obtain ⟨⟨b0, b1, b2⟩, db0, db1⟩ := hb y hy
    refine ⟨⟨Ival.mem_mul a0 b0, Ival.memAt_add (Ival.mem_mul a0 b1) (Ival.mem_mul a1 b0),
      Ival.memAt_add (Ival.memAt_add (Ival.mem_mul a0 b2) (Ival.mem_mul a1 b1)) (Ival.mem_mul a2 b0)⟩,
      (da0.mul db0).congr_deriv (by simp only [jetOps]; ring),
      ((da0.mul db1).add (da1.mul db0)).congr_deriv (by simp only [jetOps]; ring)⟩
  neg {a A} ha y hy := by
    obtain ⟨⟨a0, a1, a2⟩, da0, da1⟩ := ha y hy
    exact ⟨⟨Ival.memAt_neg a0, Ival.memAt_neg a1, Ival.memAt_neg a2⟩, da0.neg,
      da1.neg.congr_deriv (by simp only [jetOps]; ring)⟩
  sq {a A} ha y hy := by
    obtain ⟨⟨a0, a1, a2⟩, da0, da1⟩ := ha y hy
    refine ⟨⟨Ival.mem_sq a0, by simpa [jetOps, jetIOps] using Ival.memAt_mulNat (Ival.mem_mul a0 a1) 2,
      Ival.memAt_add (by simpa using Ival.memAt_mulNat (Ival.mem_mul a0 a2) 2) (Ival.mem_sq a1)⟩,
      (da0.pow 2).congr_deriv (by simp only [jetOps]; ring),
      ((da0.mul da1).mul_const 2).congr_deriv (by simp only [jetOps]; ring)⟩
  inv {a A B} ha hB := by
    cases h : A.v.invOk <;>
      simp only [jetIOps, h, Bool.cond_false, Bool.cond_true, reduceCtorEq, Option.some_inj] at hB
    refine ⟨_, rfl, hB ▸ jetRel_comp ha fun t ht => ?_⟩
    have hI := Ival.mem_inv ht h
    have ht0 := Ival.ne_zero_of_invOk h ht
    exact ⟨hI, Ival.memAt_neg (Ival.mem_sq hI), Ival.mem_mul hI (Ival.mem_sq hI),
      (hasDerivAt_inv ht0).congr_deriv (by simp [inv_pow]), hasDerivAt_inv1 ht0⟩
  sqrt {a A B} ha hB := by
    cases h : A.v.pos && A.v.sqrt.invOk <;>
      simp only [jetIOps, h, Bool.cond_false, Bool.cond_true, reduceCtorEq, Option.some_inj] at hB
    obtain ⟨hp, hs⟩ := Bool.and_eq_true_iff.mp h
    refine ⟨_, rfl, hB ▸ jetRel_comp ha fun t ht => ?_⟩
    have ht0 := Ival.pos_sound hp ht
    have hS := Ival.mem_sqrt ht
    have hSi := Ival.mem_inv hS hs
    have hI := Ival.mem_inv ht (Bool.or_eq_true_iff.mpr (Or.inl hp))
    exact ⟨hS, Ival.mem_mul IJ.mem_half hSi, Ival.memAt_neg (Ival.mem_mul IJ.mem_eighth (Ival.mem_mul hI hSi)),
      hasDerivAt_sqrt' ht0, hasDerivAt_sqrt1 ht0⟩
  exp {a A B} ha hB := by
    refine ⟨_, rfl, Option.some_inj.mp hB ▸ jetRel_comp ha fun t ht => ?_⟩
    have hE := Ival.mem_exp ht
    exact ⟨hE, hE, Ival.mem_mul hE IJ.mem_half, Real.hasDerivAt_exp t,
      (Real.hasDerivAt_exp t).congr_deriv (by ring)⟩
  tanh {a A B} ha hB := by
    refine ⟨_, rfl, Option.some_inj.mp hB ▸ jetRel_comp ha fun t ht => ?_⟩
    have hT := Ival.mem_tanh ht
    have hT1 := Ival.memAt_sub Ival.mem_one (Ival.mem_sq hT)
    exact ⟨hT, hT1, Ival.memAt_neg (Ival.mem_mul hT hT1), hasDerivAt_tanh t, hasDerivAt_tanh1 t⟩
  erf {a A B} ha hB := by
    refine ⟨_, rfl, Option.some_inj.mp hB ▸ jetRel_comp ha fun t ht => ?_⟩
    have hE1 : (Ival.erfC.mul A.v.sq.neg.exp).Mem (RJ.erf1 t) :=
      Ival.mem_mul Ival.mem_erfC (Ival.mem_exp (Ival.memAt_neg (Ival.mem_sq ht)))
    exact ⟨Ival.mem_erf ht, hE1, Ival.memAt_neg (Ival.mem_mul ht hE1), hasDerivAt_erf t, hasDerivAt_erf1 t⟩

/-- Jet evaluation over `X` encloses the value, first derivative and half second derivative of the program's
function at every x in `X` and every ρ in the box, and these are derivatives there. -/
theorem jet_mem {box : List Ival} {ρ : ℕ → ℝ} {X : Ival} {p : List Instr} {A : IJ} (hρ : InBox box ρ)
    (h : (jetIOps box X).eval p = some A) {x : ℝ} (hx : X.Mem x) :
    A.v.Mem (denote p ρ x) ∧ A.d1.Mem (deriv1 p ρ x) ∧ A.d2.Mem (deriv2 p ρ x) ∧
      HasDerivAt (denote p ρ) (deriv1 p ρ x) x ∧ HasDerivAt (deriv1 p ρ) (2 * deriv2 p ρ x) x := by
  obtain ⟨F, hF, hrel⟩ := Ops.eval_rel (jet_sound hρ) h
  have hv : denote p ρ = fun z => (F z).v := funext fun z => by rw [← realJet_v, realJet, hF, Option.getD_some]
  have hJ : realJet p ρ = F := funext fun z => by rw [realJet, hF, Option.getD_some]
  have hd : deriv1 p ρ = fun z => (F z).d1 := funext fun z => by rw [deriv1, hJ]
  obtain ⟨⟨m0, m1, m2⟩, d0, d1⟩ := hrel x hx
  rw [hv, hd, deriv2, hJ]
  exact ⟨m0, m1, m2, d0, d1⟩

end TensorEngine.LearningRateTransfer.Instance.Window.Check
