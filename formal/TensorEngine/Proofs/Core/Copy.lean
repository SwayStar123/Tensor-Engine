/- Each projected node denotes the slices of one tensor along one label.
   A support certificate says which sources have to be constant for those
   slices to agree. Applied to the reverse program, the sources include the
   cotangent: a constant Jacobian and a constant forward value are distinct.
   The codec and the local slicing laws of the executed kernels are trusted. -/
import Mathlib.Data.List.Induction
import TensorEngine.Core.Copy

namespace TensorEngine.Core.Copy

variable {A : Type}

def Constant (x : Nat → A) := ∀ i j, x i = x j

def Same (xs : List Nat) := ∀ i ∈ xs, ∀ j ∈ xs, i = j

private theorem same {xs : List Nat} (h : uniform xs) : Same xs := by
  simp only [uniform, List.all_eq_true, beq_iff_eq] at h
  exact fun i hi j hj => (h i hi).trans (h j hj).symm

/-- Slice law of a shared map. The reindexing may read different positions in
    different slices (a gather, groups or radix digits), but the combining
    function and number of reads must be independent of the output slice. -/
def Shared (v : Nat → Nat → A) (k : Nat) (args : List Nat) :=
  ∃ (f : (Nat → A) → A) (operand : Nat → Nat) (index : Nat → Nat → Nat),
    (∀ j, operand j ∈ args) ∧ ∀ i, v k i = f (fun j => v (operand j) (index i j))

/-- The empty map is a literal broadcast. For transport the ordinary bilinear
    law is supplemented by factorisation through the column sum on a
    source-constant value. -/
def Law (v : Nat → Nat → A) (fixed : Nat → Prop) (k : Nat) : Slice → Prop
  | .port s shared => shared = true ∨ fixed s → Constant (v k)
  | .table rows => Same rows → Constant (v k)
  | .apply args => Constant (v k) ∨ Shared v k args
  | .join parts args => Same parts → Constant (v k) ∨ Shared v k args
  | .transport w t s exactSum =>
    Shared v k [w, t] ∧ (exactSum = true → Constant (v s) → Shared v k [t])
  | .unknown => True

variable {v : Nat → Nat → A} {fixed : Nat → Prop} {k : Nat}

private theorem Shared.constant {args : List Nat} (h : Shared v k args)
    (hc : ∀ a ∈ args, Constant (v a)) : Constant (v k) := by
  obtain ⟨f, op, idx, mem, eq⟩ := h
  intro i j
  rw [eq, eq]
  exact congrArg f (funext fun l => hc _ (mem l) _ _)

def Holds (v : Nat → Nat → A) (fixed : Nat → Prop) (st : Array (List Nat)) :=
  ∀ i, (∀ s ∈ read st i, fixed s) → Constant (v i)

private theorem local_sound {st : Array (List Nat)} {n : Slice}
    (h : Holds v fixed st) (bad : ¬fixed 0) (law : Law v fixed st.size n)
    (ok : ∀ s ∈ support (read st) n, fixed s) : Constant (v st.size) := by
  have map (args : List Nat) (m : Constant (v st.size) ∨ Shared v st.size args)
      (all : ∀ s ∈ (args.flatMap (read st)).eraseDups, fixed s) : Constant (v st.size) :=
    m.elim id fun hm => hm.constant fun i hi => h i fun s hs =>
      all s (List.mem_eraseDups.mpr (List.mem_flatMap.mpr ⟨i, hi, hs⟩))
  cases n with
  | unknown => exact (bad (ok 0 (by simp [support]))).elim
  | port s b =>
    apply law
    cases b <;> simp_all [support]
  | table rows =>
    simp only [support] at ok
    split at ok
    · exact law (same ‹_›)
    · exact (bad (ok 0 (by simp))).elim
  | apply args => exact map args law ok
  | join parts args =>
    simp only [support] at ok
    split at ok
    · exact map args (law (same ‹_›)) ok
    · exact (bad (ok 0 (by simp))).elim
  | transport w t s b =>
    simp only [support] at ok
    split at ok
    · rename_i eq
      simp only [Bool.and_eq_true, List.isEmpty_iff] at eq
      apply (law.2 eq.1 (h s (by simp [eq.2]))).constant
      simpa using h t ok
    · apply map [w, t] (.inr law.1)
      simpa using ok

/-- Kernel laws in program order. -/
inductive Execution (v : Nat → Nat → A) (fixed : Nat → Prop) : List Slice → Prop
  | nil : Execution v fixed []
  | snoc {ns n} : Execution v fixed ns → Law v fixed ns.length n → Execution v fixed (ns ++ [n])

private theorem size_fold (ns : List Slice) : (ns.foldl step #[]).size = ns.length := by
  induction ns using List.reverseRecOn <;> simp_all [step]

theorem support_sound {ns : List Slice} (run : Execution v fixed ns) (bad : ¬fixed 0) :
    Holds v fixed (ns.foldl step #[]) := by
  induction run with
  | nil =>
    intro i ok
    exact (bad (ok 0 (by simp [read]))).elim
  | @snoc ns n _ law ih =>
    have size : (ns.foldl step #[]).size = ns.length := by
      exact size_fold ns
    simp only [List.foldl_append, List.foldl_cons, List.foldl_nil, step]
    intro i ok
    by_cases eq : i = (ns.foldl step #[]).size
    · subst i
      apply local_sound ih bad (n := n) (by rwa [size])
      simpa [read] using ok
    · apply ih
      simpa [read, Array.getElem?_push, eq] using ok

/-- A simultaneous permutation acts on the entire evaluation state (including
    inputs and storage). A kernel step appends one value to this state. Its
    contract is naturality for arbitrary relabellings respecting its local
    indices, or matching the stored and used actions on a port. -/
def Respects (axis : Nat) : Action → Prop
  | .symmetric => True
  | .indexed axes => axis ∉ axes
  | .port s u => (s = axis ↔ u = axis)
  | .table a rows => a = axis → Same rows

theorem permute_sound (axis : Nat) (π : A → A) (ops : List (Action × (A → A)))
    (law : ∀ op ∈ ops, Respects axis op.1 → ∀ x, op.2 (π x) = π (op.2 x))
    (ok : (ops.map Prod.fst).all (allows axis)) (x : A) :
    ops.foldl (fun a op => op.2 a) (π x) = π (ops.foldl (fun a op => op.2 a) x) := by
  induction ops generalizing x with
  | nil => rfl
  | cons op ops ih =>
    simp only [List.map_cons, List.all_cons, Bool.and_eq_true] at ok
    have localLaw : Respects axis op.1 := by
      have h := ok.1
      generalize op.fst = a at h ⊢
      cases a <;> simp [allows, Respects] at h ⊢ <;> try assumption
      · simpa only [beq_iff_eq] using (iff_of_eq (congrArg (· = true) h))
      · exact fun eq => same (h.resolve_left (by simp [eq]))
    simp only [List.foldl_cons, law op (by simp) localLaw]
    exact ih (fun o ho => law o (by simp [ho])) ok.2 _

end TensorEngine.Core.Copy
