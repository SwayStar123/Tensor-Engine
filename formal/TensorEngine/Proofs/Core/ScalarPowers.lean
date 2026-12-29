/- The product DAG sent by defn.scalar.powers. Each edge reads the consumer coordinate
   projected onto an operand's physical axes, including singleton zeros. -/
import Mathlib.Algebra.BigOperators.Group.List.Basic
import TensorEngine.Core.ScalarPowers
import TensorEngine.Proofs.Core.Scalar

namespace TensorEngine.Core.Scalar.Powers

private theorem pick_map (xs ys : List Nat) (i : Nat) :
    pick xs (pick ys i) = pick (ys.map (pick xs)) i := by
  cases i with
  | zero => rfl
  | succ i =>
    simp only [pick, List.getElem?_map]
    cases ys[i]? <;> rfl

theorem project_compose (p q : Projection) (x : List Nat) :
    project (compose p q) x = project q (project p x) := by
  cases p <;> cases q <;> simp [compose, project, Function.comp_def, pick_map]

variable {M : Type} [CommMonoid M]
abbrev Values (M : Type) := Nat → List Nat → M

def evaluate (v : Values M) (x : List Nat) (es : Row) : M :=
  (es.map fun e => v e.1 (project e.2 x)).prod

/-- Slot j is the product of its operand entries, not a product of the operands at an
    unrelated common index. Slots below n are arbitrary tensors. -/
def Realizes (v : Values M) (n : Nat) : List Row → Prop
  | [] => True
  | es :: rest => (∀ x, v (n + rest.length) x = evaluate v x es) ∧ Realizes v n rest

def factor (v : Values M) (x : List Nat) (s : Table) (i : Nat) : M :=
  v i (project (get s i).2 x) ^ (get s i).1

def value (v : Values M) (x : List Nat) (s : Table) : M :=
  ((List.range s.size).map (factor v x s)).prod

private theorem change_one (f g : Nat → M) (a : M) (i : Nat) (same : ∀ j, i ≠ j → g j = f j)
    (changed : g i = f i * a) (n : Nat) (hi : i < n) :
    ((List.range n).map g).prod = ((List.range n).map f).prod * a := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [List.prod_range_succ, List.prod_range_succ]
    by_cases h : i = n
    · subst i
      rw [List.map_congr_left (f := g) (g := f) (l := List.range n)
        (fun j hj => same j (List.mem_range.mp hj).ne'), changed, mul_assoc]
    · rw [ih (by omega), same _ h, mul_right_comm]

private theorem send_sound (v : Values M) (x : List Nat) (r : Read) (es : Row) {s t : Table}
    (ok : send s r es = some t) :
    t.size = s.size ∧ value v x t = value v x s * evaluate v (project r.2 x) es ^ r.1 := by
  induction es generalizing s with
  | nil =>
    simp only [send, Option.some.injEq] at ok
    subst t
    simp [evaluate]
  | cons e es ih =>
    obtain ⟨i,q⟩ := e
    rw [send] at ok
    split at ok
    · rename_i hi
      dsimp only at ok
      split at ok
      · rename_i guard
        let u := s.set i (s[i].1 + r.1, compose r.2 q)
        have update : value v x u = value v x s * v i (project q (project r.2 x)) ^ r.1 := by
          unfold value
          rw [show u.size = s.size by simp [u]]
          apply change_one _ _ _ i _ _ _ hi
          · intro j h
            simp [factor, get, u, h]
          · simp only [factor, get, u, Array.getElem?_set, ite_true, Option.getD_some,
              Array.getElem?_eq_getElem hi, pow_add, project_compose]
            rcases guard.2 with z | eq
            · simp [z]
            · rw [eq, project_compose]
        obtain ⟨size, val⟩ := ih (s := u) ok
        refine ⟨by simpa [u] using size, ?_⟩
        rw [val, update, mul_assoc]
        simp [evaluate, mul_pow]
      · contradiction
    · contradiction

private theorem pop_value (v : Values M) (x : List Nat) (s : Table) (n : Nat) (size : s.size = n+1) :
    value v x s = value v x s.pop * factor v x s n := by
  unfold value
  rw [size, List.prod_range_succ, Array.size_pop, size, Nat.add_sub_cancel]
  congr 2
  apply List.map_congr_left
  intro i hi
  have h : i < s.size - 1 := by simpa [size] using List.mem_range.mp hi
  simp only [factor, get, Array.getElem?_pop, h, ite_true]

private theorem expand_sound (v : Values M) (x : List Nat) (n : Nat) (rows : List Row)
    {s t : Table} (size : s.size = n + rows.length) (ok : expand s rows = some t)
    (law : Realizes v n rows) : t.size = n ∧ value v x t = value v x s := by
  induction rows generalizing s with
  | nil =>
    simp only [expand, Option.some.injEq] at ok
    subst t
    exact ⟨by simpa using size, rfl⟩
  | cons es rest ih =>
    rw [expand, Option.bind_eq_some_iff] at ok
    obtain ⟨u, sent, done⟩ := ok
    obtain ⟨su, vu⟩ := send_sound v x _ _ sent
    have sz : s.size = n + rest.length + 1 := by simpa [Nat.add_assoc] using size
    obtain ⟨st, vt⟩ := ih (s := u) (by simp [su, sz]) done law.2
    refine ⟨st, ?_⟩
    rw [vt, vu, pop_value v x s _ sz]
    simp [sz, factor, law.1]

/-- Every realization, over any commutative monoid, gives the product with the collected
    leaf multiplicities. In particular formal products can track occurrences rather than values. -/
theorem collect_sound {n : Nat} {rows : List Row} {roots : Row} {s : Table}
    (ok : collect n rows roots = some s) (v : Values M) (law : Realizes v n rows) (x : List Nat) :
    s.size = n ∧ value v x s = evaluate v x roots := by
  rw [collect, Option.bind_eq_some_iff] at ok
  obtain ⟨u, sent, done⟩ := ok
  obtain ⟨su, vu⟩ := send_sound v x _ _ sent
  obtain ⟨st, vt⟩ := expand_sound v x n rows (by simpa using su) done law
  refine ⟨st, ?_⟩
  rw [vt, vu]
  have init : value v x (Array.replicate (n + rows.length) (0, none)) = 1 := by
    unfold value
    apply List.prod_eq_one
    intro a ha
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp ha
    have lt : i < n + rows.length := by simpa using List.mem_range.mp hi
    simp [factor, get, lt]
  simp [init, project]

theorem answer_sound {n : Nat} {rows : List Row} {roots : Row} {bits : Bool × Bool}
    (ok : answer n rows roots = some bits) :
    (∃ s, collect n rows roots = some s ∧ (bits.1 ↔ ∃ k ∈ counts s, 1 < k) ∧
      (bits.2 ↔ ∀ k ∈ counts s, k % 2 = 0)) ∧
    (bits.2 → ∀ v : Values ℝ, Realizes v n rows → ∀ x, 0 ≤ evaluate v x roots) := by
  rw [answer, Option.map_eq_some_iff] at ok
  obtain ⟨s, collected, rfl⟩ := ok
  obtain ⟨rep, even, pos⟩ := multiplicities_sound (counts s)
  refine ⟨⟨s, collected, rep, even⟩, ?_⟩
  intro all v law x
  rw [← (collect_sound collected v law x).2]
  let values := (List.range s.size).map fun i => (v i (project (get s i).2 x), (get s i).1)
  have nonneg := pos all values (by simp [values, counts, Function.comp_def])
  simp only [values, List.map_map, Function.comp_def] at nonneg
  exact nonneg

end TensorEngine.Core.Scalar.Powers
