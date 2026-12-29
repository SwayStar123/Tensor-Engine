/- Shared expression summaries over a growing array of stage results. -/
import TensorEngine.Core.Netsor

namespace TensorEngine.Core.Netsor

/-- Each stage is checked once, with random access to the preceding results. -/
abbrev StageTest (α : Type) := Nat → (Nat → α) → Instr → α

def scanStep {α : Type} (z : α) (test : StageTest α) (a : Array α) (i : Instr) : Array α :=
  a.push (test a.size (a[·]?.getD z) i)

def Prog.scan {α : Type} (p : Prog) (z : α) (test : StageTest α) : Array α :=
  p.instrs.foldl (scanStep z test) #[]

theorem scan_size {α : Type} (z : α) (test : StageTest α) (l : List Instr) (a : Array α) : (l.foldl (scanStep z test) a).size = a.size + l.length := by
  induction l generalizing a with
  | nil => simp
  | cons i l ih =>
    rw [List.foldl_cons, ih]
    simp only [scanStep, Array.size_push, List.length_cons]
    omega

theorem scan_prefix {α : Type} (z : α) (test : StageTest α) (l : List Instr) (a : Array α) {j : Nat} (hj : j < a.size) :
    (l.foldl (scanStep z test) a)[j]? = a[j]? := by
  induction l generalizing a with
  | nil => rfl
  | cons i l ih =>
    rw [List.foldl_cons, ih (scanStep z test a i) (by simp only [scanStep, Array.size_push]; omega)]
    simp [scanStep, Array.getElem?_push, Nat.ne_of_lt hj]

theorem Prog.scan_eq {p : Prog} {α : Type} (z : α) (test : StageTest α) {j : Nat} {i : Instr} (hi : p.instrs[j]? = some i) :
    (p.scan z test)[j]?.getD z = test j (fun k => if k < j then (p.scan z test)[k]?.getD z else z) i := by
  obtain ⟨hl, rfl⟩ := List.getElem?_eq_some_iff.mp hi
  let a := (p.instrs.take j).foldl (scanStep z test) #[]
  have ha : a.size = j := by simp [a, scan_size, Nat.min_eq_left (Nat.le_of_lt hl)]
  have htab : p.scan z test = (p.instrs.drop (j + 1)).foldl (scanStep z test) (scanStep z test a p.instrs[j]) := by
    unfold Prog.scan
    conv => lhs; rw [← List.take_append_drop (j + 1) p.instrs, List.take_succ_eq_append_getElem hl]
    simp only [List.foldl_append, List.foldl_cons, List.foldl_nil, a]
  have hv : (fun k => a[k]?.getD z) = fun k => if k < j then (p.scan z test)[k]?.getD z else z := by
    funext k
    by_cases hk : k < j
    · have hka : k < a.size := by omega
      have hks : k < (scanStep z test a p.instrs[j]).size := by
        simp only [scanStep, Array.size_push]
        omega
      rw [ite_eq_left hk, htab, scan_prefix z test _ _ hks, scanStep, Array.getElem?_push, ite_eq_right (Nat.ne_of_lt hka)]
    · simp [hk, Array.getElem?_eq_none (show a.size ≤ k by omega)]
  have hj : j < (scanStep z test a p.instrs[j]).size := by simp [scanStep, ha]
  conv => lhs; rw [htab, scan_prefix z test _ _ hj, scanStep, Array.getElem?_push, ha, hv]
  simp

/-! A stage fold sees an array of previous results. Its local operation can
    inspect the growing array only at the reference on the current node. -/
namespace Stages
open Dag

def bound : Expr → Nat
  | .g i | .mom i => i + 1
  | _ => 0

structure Algebra (α β : Type) where
  z : β
  step : Array α → Expr → β → β → β
  emit : Instr → β → α
  stable : ∀ (a : Array α) (v : α) (e : Expr), bound e ≤ a.size →
    ∀ x y, step (a.push v) e x y = step a e x y

variable {α β γ : Type} (A : Algebra α β)

def needStep (e : Expr) (x y : Nat) := max (bound e) (max x y)

def need : Expr → Nat := Expr.fold 0 needStep

def combine (a : Array α) (e : Expr) (l r : β × Nat) :=
  (A.step a e l.1 r.1, needStep e l.2 r.2)

def run (a : Array α) := Expr.fold (A.z, 0) (combine A a)

theorem run_eq (a : Array α) (e : Expr) :
    run A a e = (e.fold A.z (A.step a), need e) := by
  unfold run need
  induction e <;> simp only [Expr.fold, combine, *]

theorem stable (a : Array α) (v : α) (e : Expr) (h : need e ≤ a.size) :
    e.fold A.z (A.step (a.push v)) = e.fold A.z (A.step a) := by
  unfold need at h
  induction e <;> simp only [Expr.fold, needStep, Nat.max_le] at h ⊢
  all_goals rw [A.stable a v _ h.1]
  all_goals first
    | rfl
    | (rename_i l r; rw [l h.2.1, r h.2.2])
    | (rename_i ih; rw [ih h.2.1])

/-- The persistent index only holds settled nodes. Even a malformed input is
    evaluated with a local memo; out-of-scope references are not retained. -/
structure Memo (a : Array α) where
  keep : Index (Expr × (β × Nat)) := .empty
  valid : keep.All (fun p => p.2 = run A a p.1 ∧ p.2.2 ≤ a.size)
  localNodes : Index (Σ x, Answer (run A a) x) := .empty

def Memo.next {A : Algebra α β} {a : Array α} (m : Memo A a) (v : α) : Memo A (a.push v) where
  keep := m.keep
  valid := m.valid.mono fun p h => by
    have hc := h.1.trans (run_eq A a p.1)
    have hn : need p.1 ≤ a.size := by simpa only [hc] using h.2
    rw [run_eq, stable A a v _ hn, Array.size_push]
    exact ⟨hc, Nat.le_succ_of_le h.2⟩

variable {A} {a : Array α}

def Memo.put (m : Memo A a) (e : Expr) (ptr : Nat) (x : Answer (run A a) e) : Memo A a :=
  if h : x.val.2 ≤ a.size then
    {m with
      keep := m.keep.put (e, x.val) System.Platform.numBits ptr
      valid := m.valid.put ⟨x.property, h⟩ _ _}
  else {m with localNodes := m.localNodes.put ⟨e, x⟩ System.Platform.numBits ptr}

variable [Subsingleton γ]

abbrev Next (A : Algebra α β) (a : Array α) (e : Expr) (γ : Type) :=
  Answer (run A a) e → Memo A a → γ

def cached (e : Expr) (m : Memo A a) (k : Next A a e γ) (miss : Next A a e γ → γ) : γ :=
  withPtrAddr e (fun ptr =>
    let key := ptr.toNat
    let fill := fun _ : Unit => miss fun x t => k x (t.put e key x)
    match h : m.keep.get key with
    | some (x, v) =>
      match withPtrEqDecEq x e (fun _ => inferInstance) with
      | isTrue hx => k ⟨v, hx ▸ (show v = run A a x from (m.valid.get_some h).1)⟩ m
      | isFalse _ => fill ()
    | none =>
      match m.localNodes.get key with
      | some ⟨x, v⟩ =>
        match withPtrEqDecEq x e (fun _ => inferInstance) with
        | isTrue hx => k (hx ▸ v) m
        | isFalse _ => fill ()
      | none => fill ()) (fun _ _ => Subsingleton.elim _ _)

def visit (e : Expr) (m : Memo A a) (k : Next A a e γ) : γ :=
  cached e m k fun save =>
    let z := (A.z, 0)
    match e with
    | .act op x =>
      visit x m fun l s => save ⟨combine A a (.act op x) l.val z, by rw [l.property]; rfl⟩ s
    | .map op x =>
      visit x m fun l s => save ⟨combine A a (.map op x) l.val z, by rw [l.property]; rfl⟩ s
    | .mul x y =>
      visit x m fun l s => visit y s fun r t =>
        save ⟨combine A a (.mul x y) l.val r.val, by rw [l.property, r.property]; rfl⟩ t
    | .add x y =>
      visit x m fun l s => visit y s fun r t =>
        save ⟨combine A a (.add x y) l.val r.val, by rw [l.property, r.property]; rfl⟩ t
    | .vjp op x y =>
      visit x m fun l s => visit y s fun r t =>
        save ⟨combine A a (.vjp op x y) l.val r.val, by rw [l.property, r.property]; rfl⟩ t
    | .g i => save ⟨combine A a (.g i) z z, rfl⟩ m
    | .v i => save ⟨combine A a (.v i) z z, rfl⟩ m
    | .c i => save ⟨combine A a (.c i) z z, rfl⟩ m
    | .lit q => save ⟨combine A a (.lit q) z z, rfl⟩ m
    | .mom j => save ⟨combine A a (.mom j) z z, rfl⟩ m
    | .seed => save ⟨combine A a .seed z z, rfl⟩ m

variable (A)

def step (a : Array α) (i : Instr) : Array α :=
  a.push (A.emit i (i.input.fold A.z (A.step a)))

def loop (items : List Instr) (a : Array α) (m : Memo A a) : {v // v = items.foldl (step A) a} :=
  haveI : Subsingleton {v // v = items.foldl (step A) a} :=
    ⟨fun x y => Subtype.ext (x.property.trans y.property.symm)⟩
  match items with
  | [] => ⟨a, rfl⟩
  | i :: is => visit i.input m fun y t =>
    let v := A.emit i y.val.1
    let rest := loop is (a.push v) (t.next v)
    ⟨rest.val, by rw [rest.property]; simp only [v, y.property, run_eq, List.foldl_cons, step]⟩

def scan (p : Prog) : Array α := (loop A p.instrs #[] {keep := .empty, valid := trivial}).val

theorem scan_eq (p : Prog) (z : α) (test : StageTest α)
    (h : ∀ a i, step A a i = scanStep z test a i) :
    scan A p = p.scan z test := by
  rw [scan, (loop A p.instrs #[] {keep := .empty, valid := trivial}).property, funext (fun a => funext (h a))]
  rfl

end Stages

end TensorEngine.Core.Netsor
