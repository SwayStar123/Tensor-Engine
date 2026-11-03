import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Elementary
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Erf
import TensorEngine.Proofs.LearningRateTransfer.Instance.OneStep

/-! Straight-line programs over ℝ with parameters, read at several output slots (shared subterms are computed once
for all outputs), their real values and first and half-second x-derivatives, and interval and interval-jet
evaluation sound for every x in the input interval and every parameter in the box. -/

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

/-- An evaluation algebra; `inv` and `sqrt` refuse (`none`) where their enclosure is not proved sound. -/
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
  exp : α → α
  tanh : α → α
  erf : α → α

/-- The k-th entry of a list, `d` past its end. -/
def nth {α : Type} (d : α) : List α → ℕ → α
  | [], _ => d
  | a :: _, 0 => a
  | _ :: l, k + 1 => nth d l k

/-- A complete binary tree of slots, the newest at the root. -/
inductive SlotTree (α : Type)
  | leaf (a : α)
  | node (a : α) (l r : SlotTree α)

/-- The evaluated slots, newest first, as complete trees with their sizes (Okasaki's skew-binary random-access list):
a push compares two sizes, and the slot d places back is O(log d) steps away, also in kernel reduction. -/
abbrev Slots (α : Type) := List (ℕ × SlotTree α)

namespace SlotTree

variable {α β : Type}

/-- Entry i (in preorder) of a tree of w slots (comparisons by truncated subtraction, which `dsimp` evaluates). -/
def get : SlotTree α → ℕ → ℕ → α
  | leaf a, _, _ => a
  | node a _ _, _, 0 => a
  | node _ l r, w, i + 1 => bif w / 2 - i == 0 then r.get (w / 2) (i - w / 2) else l.get (w / 2) i

/-- Same shape, entries related by R. -/
inductive Rel (R : α → β → Prop) : SlotTree α → SlotTree β → Prop
  | leaf {a A} : R a A → Rel R (leaf a) (leaf A)
  | node {a A l L r R'} : R a A → Rel R l L → Rel R r R' → Rel R (node a l r) (node A L R')

lemma get_rel {R : α → β → Prop} {t : SlotTree α} {T : SlotTree β} (h : Rel R t T) (w i : ℕ) :
    R (t.get w i) (T.get w i) := by
  induction h generalizing w i with
  | leaf ha => exact ha
  | node ha _ _ hl hr =>
    cases i with
    | zero => exact ha
    | succ i =>
      cases h : w / 2 - i == 0 <;> simp only [get, h, Bool.cond_true, Bool.cond_false]
      exacts [hl _ _, hr _ _]

end SlotTree

namespace Slots

variable {α β : Type}

/-- The slot d places back (`w - d = 0`: beyond the first tree), `x` past the oldest. -/
def get (x : α) : Slots α → ℕ → α
  | [], _ => x
  | (w, t) :: ts, d => bif w - d == 0 then get x ts (d - w) else t.get w d

/-- Pushes a new slot. -/
def push (a : α) : Slots α → Slots α
  | [] => [(1, .leaf a)]
  | [p] => [(1, .leaf a), p]
  | (w₁, t₁) :: (w₂, t₂) :: ts =>
    bif w₁ == w₂ then (2 * w₁ + 1, .node a t₁ t₂) :: ts
    else (1, .leaf a) :: (w₁, t₁) :: (w₂, t₂) :: ts

/-- Same sizes and shapes, entries related by R. -/
abbrev Rel (R : α → β → Prop) : Slots α → Slots β → Prop :=
  List.Forall₂ fun p P => p.1 = P.1 ∧ SlotTree.Rel R p.2 P.2

lemma get_rel {R : α → β → Prop} {x : α} {X : β} (hx : R x X) :
    ∀ {s : Slots α} {S : Slots β}, Rel R s S → ∀ d, R (get x s d) (get X S d)
  | _, _, .nil, _ => hx
  | (w, _) :: _, (_, _) :: _, .cons ⟨hw, ht⟩ hs, d => by
    obtain rfl : w = _ := hw
    cases h : w - d == 0 <;> simp only [get, h, Bool.cond_true, Bool.cond_false]
    exacts [SlotTree.get_rel ht _ _, get_rel hx hs _]

lemma push_rel {R : α → β → Prop} {a : α} {A : β} (ha : R a A) :
    ∀ {s : Slots α} {S : Slots β}, Rel R s S → Rel R (push a s) (push A S)
  | _, _, .nil => .cons ⟨rfl, .leaf ha⟩ .nil
  | _, _, .cons hp .nil => .cons ⟨rfl, .leaf ha⟩ (.cons hp .nil)
  | (w₁, _) :: (w₂, _) :: _, (_, _) :: (_, _) :: _, .cons ⟨e₁, h₁⟩ (.cons ⟨e₂, h₂⟩ hs) => by
    obtain rfl : w₁ = _ := e₁
    obtain rfl : w₂ = _ := e₂
    cases h : w₁ == w₂ <;> simp only [push, h, Bool.cond_true, Bool.cond_false]
    · exact .cons ⟨rfl, .leaf ha⟩ (.cons ⟨rfl, h₁⟩ (.cons ⟨rfl, h₂⟩ hs))
    · exact .cons ⟨rfl, .node ha h₁ h₂⟩ hs

end Slots

namespace Ops

variable {α β : Type}

/-- Slot i of the n slots `st`. -/
def slot (o : Ops α) (st : Slots α) (n i : ℕ) : α := st.get o.var (n - 1 - i)

/-- The value of one instruction given the n earlier slots `st`. -/
def step (o : Ops α) (st : Slots α) (n : ℕ) : Instr → Option α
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
  | .exp i => some (o.exp (o.slot st n i))
  | .tanh i => some (o.tanh (o.slot st n i))
  | .erf i => some (o.erf (o.slot st n i))

/-- Runs a program, pushing each slot. -/
def run (o : Ops α) : List Instr → Slots α → ℕ → Option (Slots α)
  | [], st, _ => some st
  | ins :: p, st, n => (o.step st n ins).bind fun a => o.run p (st.push a) (n + 1)

/-- The slots ks of a finished run of a program. -/
def outs (o : Ops α) (p : List Instr) (ks : List ℕ) : Option (List α) :=
  (o.run p [] 0).map fun st => ks.map (o.slot st p.length)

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
  exp : ∀ {a A}, R a A → R (o.exp a) (O.exp A)
  tanh : ∀ {a A}, R a A → R (o.tanh a) (O.tanh A)
  erf : ∀ {a A}, R a A → R (o.erf a) (O.erf A)

lemma step_rel {R : α → β → Prop} {o : Ops α} {O : Ops β} (h : Sound R o O) {st : Slots α} {St : Slots β}
    (hs : Slots.Rel R st St) (n : ℕ) {ins : Instr} {B : β} (hB : O.step St n ins = some B) :
    ∃ b, o.step st n ins = some b ∧ R b B := by
  have hl : ∀ i, R (o.slot st n i) (O.slot St n i) := fun i => Slots.get_rel h.var hs _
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
  | exp i => exact ⟨_, rfl, Option.some_inj.mp hB ▸ h.exp (hl i)⟩
  | tanh i => exact ⟨_, rfl, Option.some_inj.mp hB ▸ h.tanh (hl i)⟩
  | erf i => exact ⟨_, rfl, Option.some_inj.mp hB ▸ h.erf (hl i)⟩

lemma run_rel {R : α → β → Prop} {o : Ops α} {O : Ops β} (h : Sound R o O) :
    ∀ (p : List Instr) {st : Slots α} {St St' : Slots β} (n : ℕ), Slots.Rel R st St →
      O.run p St n = some St' → ∃ st', o.run p st n = some st' ∧ Slots.Rel R st' St'
  | [], _, _, _, _, hs, hr => ⟨_, rfl, Option.some_inj.mp hr ▸ hs⟩
  | ins :: p, st, St, St', n, hs, hr => by
    obtain ⟨B, hB, hr⟩ := Option.bind_eq_some_iff.mp hr
    obtain ⟨b, hb, hbB⟩ := step_rel h hs n hB
    obtain ⟨st', h1, h2⟩ := run_rel h p (n + 1) (Slots.push_rel hbB hs) hr
    exact ⟨st', by simp only [run, hb, Option.bind_some, h1], h2⟩

/-- A related algebra's run of a whole program succeeds with every slot related. -/
theorem slot_rel {R : α → β → Prop} {o : Ops α} {O : Ops β} (h : Sound R o O) {p : List Instr} {St : Slots β}
    (hB : O.run p [] 0 = some St) :
    ∃ st, o.run p [] 0 = some st ∧ ∀ k, R (o.slot st p.length k) (O.slot St p.length k) := by
  obtain ⟨st, hst, hrel⟩ := run_rel h p 0 .nil hB
  exact ⟨st, hst, fun k => Slots.get_rel h.var hrel _⟩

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
  exp := Real.exp
  tanh := Real.tanh
  erf := ScalarErf.erf

/-- The real function slot k of a program computes. -/
def denote (p : List Instr) (k : ℕ) (ρ : ℕ → ℝ) (x : ℝ) : ℝ :=
  ((valOps ρ x).run p [] 0).elim 0 fun st => (valOps ρ x).slot st p.length k

/-- Unfolds `denote` of a concrete program to its slots' real expressions (with the further definitions given). -/
syntax "dsimp_denote" " [" Lean.Parser.Tactic.simpLemma,* "]" : tactic

macro_rules
  | `(tactic| dsimp_denote [$xs,*]) => `(tactic| dsimp only [denote, Ops.run, Ops.step, Ops.slot, Slots.push,
      Slots.get, SlotTree.get, valOps, Nat.reduceAdd, Nat.reduceSub, Nat.reduceMul, Nat.reduceDiv, Nat.reduceBEq,
      Bool.cond_true, Bool.cond_false, Option.bind_some, Option.elim_some, List.length_cons, List.length_nil, $xs,*])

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
  exp a x := (a x).comp Real.exp Real.exp (fun t => Real.exp t * (1 / 2))
  tanh a x := (a x).comp Real.tanh (fun t => 1 - Real.tanh t ^ 2) (fun t => -(Real.tanh t * (1 - Real.tanh t ^ 2)))
  erf a x := (a x).comp ScalarErf.erf RJ.erf1 (fun t => -(t * RJ.erf1 t))

/-- The jet of slot k of a program at x. -/
def realJet (p : List Instr) (k : ℕ) (ρ : ℕ → ℝ) (x : ℝ) : RJ :=
  ((jetOps ρ).run p [] 0).elim (RJ.const 0) fun st => (jetOps ρ).slot st p.length k x

/-- The first x-derivative of slot k. -/
def deriv1 (p : List Instr) (k : ℕ) (ρ : ℕ → ℝ) (x : ℝ) : ℝ := (realJet p k ρ x).d1

/-- Half the second x-derivative of slot k. -/
def deriv2 (p : List Instr) (k : ℕ) (ρ : ℕ → ℝ) (x : ℝ) : ℝ := (realJet p k ρ x).d2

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
  inv ha hB := ⟨_, rfl, by simpa only [RJ.comp, valOps, ← ha, Option.some_inj] using hB⟩
  sqrt ha hB := ⟨_, rfl, by simpa only [RJ.comp, valOps, ← ha, Option.some_inj] using hB⟩
  exp ha := by simp only [jetOps, valOps, RJ.comp, ← ha]
  tanh ha := by simp only [jetOps, valOps, RJ.comp, ← ha]
  erf ha := by simp only [jetOps, valOps, RJ.comp, ← ha]

lemma valOps_run (ρ : ℕ → ℝ) (x : ℝ) :
    ∀ (p : List Instr) (st : Slots ℝ) (n : ℕ), ∃ st', (valOps ρ x).run p st n = some st'
  | [], st, _ => ⟨st, rfl⟩
  | ins :: p, st, n => by
    obtain ⟨a, ha⟩ : ∃ a, (valOps ρ x).step st n ins = some a := by cases ins <;> exact ⟨_, rfl⟩
    simpa only [Ops.run, ha, Option.bind_some] using valOps_run ρ x p (st.push a) (n + 1)

/-- The value component of the real jet is the slot's function. -/
theorem realJet_v (p : List Instr) (k : ℕ) (ρ : ℕ → ℝ) (x : ℝ) : (realJet p k ρ x).v = denote p k ρ x := by
  obtain ⟨st, hst⟩ := valOps_run ρ x p [] 0
  obtain ⟨st', h1, h2⟩ := Ops.run_rel (jet_val ρ x) p 0 .nil hst
  simp only [realJet, denote, h1, hst, Option.elim_some, Ops.slot]
  exact Slots.get_rel (R := fun (F : ℝ → RJ) a => (F x).v = a) rfl h2 _

/-! ### Real derivative facts -/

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
  exp := Ival.exp
  tanh := Ival.tanh
  erf := Ival.erf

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
  exp := Ival.mem_exp
  tanh := Ival.mem_tanh
  erf := Ival.mem_erf

/-- Interval evaluation encloses the value of every output slot at every x in `X` and every ρ in the box. -/
theorem ival_mem {box : List Ival} {ρ : ℕ → ℝ} {X : Ival} {p : List Instr} {ks : List ℕ} {Is : List Ival}
    (hρ : InBox box ρ) (h : (ivalOps box X).outs p ks = some Is) :
    ∃ F : ℕ → Ival, Is = ks.map F ∧ ∀ k ∈ ks, ∀ x, X.Mem x → (F k).Mem (denote p k ρ x) := by
  obtain ⟨St, hSt, rfl⟩ := Option.map_eq_some_iff.mp h
  refine ⟨_, rfl, fun k _ x hx => ?_⟩
  obtain ⟨st, hst, hrel⟩ := Ops.slot_rel (ival_sound hρ hx) hSt
  simpa only [denote, hst, Option.elim_some] using hrel k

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

/-- Both derivative enclosures are [0, 0] (the slot is constant on the input interval): the jet rules then skip
    the derivative products. -/
def isConst (A : IJ) : Bool :=
  Ival.nonneg A.d1.lo && Ival.nonneg (-A.d1.hi) && Ival.nonneg A.d2.lo && Ival.nonneg (-A.d2.hi)

/-- The jet of g ∘ a from enclosures G, G1, G2 of g, g′, g″/2 at a (G1, G2 are not evaluated for a constant a). -/
def comp (A : IJ) (G G1 G2 : Ival) : IJ :=
  bif A.isConst then ⟨G, Ival.zero, Ival.zero⟩
  else ⟨G, Ival.mul G1 A.d1, Ival.add (Ival.mul G1 A.d2) (Ival.mul G2 (Ival.sq A.d1))⟩

lemma derivs_zero {A : IJ} {a : RJ} (h : A.isConst = true) (hA : A.Mem a) : a.d1 = 0 ∧ a.d2 = 0 := by
  simp only [isConst, Bool.and_eq_true, Ival.nonneg_iff] at h
  obtain ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩ := h
  obtain ⟨-, ⟨l1, u1⟩, ⟨l2, u2⟩⟩ := hA
  have hp : (0 : ℝ) < 2 ^ P := Ival.two_pow_pos P
  have c1 : (0 : ℝ) ≤ A.d1.lo := by exact_mod_cast h1
  have c2 : (A.d1.hi : ℝ) ≤ 0 := by exact_mod_cast (neg_nonneg.mp h2)
  have c3 : (0 : ℝ) ≤ A.d2.lo := by exact_mod_cast h3
  have c4 : (A.d2.hi : ℝ) ≤ 0 := by exact_mod_cast (neg_nonneg.mp h4)
  constructor
  · exact le_antisymm (u1.trans (div_nonpos_of_nonpos_of_nonneg c2 hp.le)) ((div_nonneg c1 hp.le).trans l1)
  · exact le_antisymm (u2.trans (div_nonpos_of_nonpos_of_nonneg c4 hp.le)) ((div_nonneg c3 hp.le).trans l2)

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
  mul A B := bif A.isConst then ⟨A.v.mul B.v, A.v.mul B.d1, A.v.mul B.d2⟩
    else bif B.isConst then ⟨A.v.mul B.v, A.d1.mul B.v, A.d2.mul B.v⟩
    else ⟨A.v.mul B.v, (A.v.mul B.d1).add (A.d1.mul B.v), ((A.v.mul B.d2).add (A.d1.mul B.d1)).add (A.d2.mul B.v)⟩
  neg A := ⟨A.v.neg, A.d1.neg, A.d2.neg⟩
  sq A := ⟨A.v.sq, (A.v.mul A.d1).mulNat 2, ((A.v.mul A.d2).mulNat 2).add A.d1.sq⟩
  inv A := bif A.v.invOk then some (A.comp A.v.inv A.v.inv.sq.neg (A.v.inv.mul A.v.inv.sq)) else none
  sqrt A := bif A.v.pos && A.v.sqrt.invOk then
      some (A.comp A.v.sqrt (IJ.half.mul A.v.sqrt.inv) (IJ.eighth.mul (A.v.inv.mul A.v.sqrt.inv)).neg)
    else none
  exp A := A.comp A.v.exp A.v.exp (A.v.exp.mul IJ.half)
  tanh A := A.comp A.v.tanh (Ival.one.sub A.v.tanh.sq) (A.v.tanh.mul (Ival.one.sub A.v.tanh.sq)).neg
  erf A := A.comp A.v.erf (Ival.erfC.mul A.v.sq.neg.exp) (A.v.mul (Ival.erfC.mul A.v.sq.neg.exp)).neg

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
  refine ⟨?_, comp_hasDerivAt d0 d1 dg dg1⟩
  cases hc : A.isConst
  · simpa only [IJ.comp, hc, Bool.cond_false] using
      ⟨hG, Ival.mem_mul hG1 m1, Ival.memAt_add (Ival.mem_mul hG1 m2) (Ival.mem_mul hG2 (Ival.mem_sq m1))⟩
  · obtain ⟨z1, z2⟩ := IJ.derivs_zero hc ⟨m0, m1, m2⟩
    simpa only [IJ.comp, hc, Bool.cond_true, RJ.comp, z1, z2, mul_zero, add_zero, ne_eq, OfNat.ofNat_ne_zero,
      not_false_eq_true, zero_pow] using ⟨hG, Ival.mem_zero, Ival.mem_zero⟩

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
    refine ⟨?_, (da0.mul db0).congr_deriv (by simp only [jetOps]; ring),
      ((da0.mul db1).add (da1.mul db0)).congr_deriv (by simp only [jetOps]; ring)⟩
    cases hA : A.isConst
    · cases hB : B.isConst
      · simpa only [jetIOps, jetOps, hA, hB, Bool.cond_false] using ⟨Ival.mem_mul a0 b0,
          Ival.memAt_add (Ival.mem_mul a0 b1) (Ival.mem_mul a1 b0),
          Ival.memAt_add (Ival.memAt_add (Ival.mem_mul a0 b2) (Ival.mem_mul a1 b1)) (Ival.mem_mul a2 b0)⟩
      · obtain ⟨z1, z2⟩ := IJ.derivs_zero hB ⟨b0, b1, b2⟩
        simpa only [jetIOps, jetOps, hA, hB, Bool.cond_false, Bool.cond_true, z1, z2, mul_zero, zero_add,
          add_zero] using ⟨Ival.mem_mul a0 b0, Ival.mem_mul a1 b0, Ival.mem_mul a2 b0⟩
    · obtain ⟨z1, z2⟩ := IJ.derivs_zero hA ⟨a0, a1, a2⟩
      simpa only [jetIOps, jetOps, hA, Bool.cond_true, z1, z2, zero_mul, add_zero] using
        ⟨Ival.mem_mul a0 b0, Ival.mem_mul a0 b1, Ival.mem_mul a0 b2⟩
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
  exp ha := by
    refine jetRel_comp ha fun t ht => ?_
    have hE := Ival.mem_exp ht
    exact ⟨hE, hE, Ival.mem_mul hE IJ.mem_half, Real.hasDerivAt_exp t,
      (Real.hasDerivAt_exp t).congr_deriv (by ring)⟩
  tanh ha := by
    refine jetRel_comp ha fun t ht => ?_
    have hT := Ival.mem_tanh ht
    have hT1 := Ival.memAt_sub Ival.mem_one (Ival.mem_sq hT)
    exact ⟨hT, hT1, Ival.memAt_neg (Ival.mem_mul hT hT1), hasDerivAt_tanh t, hasDerivAt_tanh1 t⟩
  erf {a A} ha := by
    refine jetRel_comp ha fun t ht => ?_
    have hE1 : (Ival.erfC.mul A.v.sq.neg.exp).Mem (RJ.erf1 t) :=
      Ival.mem_mul Ival.mem_erfC (Ival.mem_exp (Ival.memAt_neg (Ival.mem_sq ht)))
    exact ⟨Ival.mem_erf ht, hE1, Ival.memAt_neg (Ival.mem_mul ht hE1), hasDerivAt_erf t, hasDerivAt_erf1 t⟩

/-- What a jet A says about slot k over `X`: it encloses the value, first derivative and half second derivative
at every x in `X` (every ρ in the box), and these are derivatives there. -/
def JetMem (p : List Instr) (ρ : ℕ → ℝ) (X : Ival) (k : ℕ) (A : IJ) : Prop :=
  ∀ x, X.Mem x → A.v.Mem (denote p k ρ x) ∧ A.d1.Mem (deriv1 p k ρ x) ∧ A.d2.Mem (deriv2 p k ρ x) ∧
    HasDerivAt (denote p k ρ) (deriv1 p k ρ x) x ∧ HasDerivAt (deriv1 p k ρ) (2 * deriv2 p k ρ x) x

/-- Jet evaluation over `X` gives a `JetMem` of every output slot. -/
theorem jet_mem {box : List Ival} {ρ : ℕ → ℝ} {X : Ival} {p : List Instr} {ks : List ℕ} {As : List IJ}
    (hρ : InBox box ρ) (h : (jetIOps box X).outs p ks = some As) :
    ∃ H : ℕ → IJ, As = ks.map H ∧ ∀ k ∈ ks, JetMem p ρ X k (H k) := by
  obtain ⟨St, hSt, rfl⟩ := Option.map_eq_some_iff.mp h
  obtain ⟨st, hst, hrel⟩ := Ops.slot_rel (jet_sound hρ) hSt
  refine ⟨_, rfl, fun k _ x hx => ?_⟩
  have hA := hrel k
  have hJ : realJet p k ρ = (jetOps ρ).slot st p.length k := funext fun z => by
    simp only [realJet, hst, Option.elim_some]
  have hv : denote p k ρ = fun z => ((jetOps ρ).slot st p.length k z).v :=
    funext fun z => by rw [← realJet_v, hJ]
  have hd : deriv1 p k ρ = fun z => ((jetOps ρ).slot st p.length k z).d1 := funext fun z => by rw [deriv1, hJ]
  obtain ⟨⟨m0, m1, m2⟩, d0, d1⟩ := hA x hx
  rw [hv, hd, deriv2, hJ]
  exact ⟨m0, m1, m2, d0, d1⟩

end TensorEngine.LearningRateTransfer.Instance.Window.Check
