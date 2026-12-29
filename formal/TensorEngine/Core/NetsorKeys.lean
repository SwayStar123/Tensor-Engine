/- Sparse, persistent sets of Gaussian leaf identities. -/
import TensorEngine.Core.Netsor

namespace TensorEngine.Core.Netsor

namespace Keys

/-- A sparse leaf set. Unchanged branches of a disjoint union remain shared. -/
inductive Set
  | empty
  | node (here : Option Unit) (left right : Set)

def bits (n : Nat) : List Bool :=
  if n = 0 then [] else decide (n % 2 = 1) :: bits (n / 2)
termination_by n
decreasing_by omega

def value : List Bool → Nat
  | [] => 0
  | b :: t => 2 * value t + b.toNat

theorem value_bits (n : Nat) : value (bits n) = n := by
  induction n using Nat.strongRecOn with
  | ind n ih =>
    rw [bits]
    split
    · simp [value, *]
    · rw [value, ih _ (by omega)]
      by_cases h : n % 2 = 1 <;> simp [h] <;> omega

theorem bits_inj (x y : Nat) : bits x = bits y ↔ x = y := by
  exact ⟨fun h => by rw [← value_bits x, h, value_bits], congrArg _⟩

def Has : Set → List Bool → Prop
  | .empty, _ => False
  | .node a _ _, [] => a = some ()
  | .node _ l _, false :: p => Has l p
  | .node _ _ r, true :: p => Has r p

def one : List Bool → Set
  | [] => .node (some ()) .empty .empty
  | false :: p => .node none (one p) .empty
  | true :: p => .node none .empty (one p)

theorem has_one (a b : List Bool) : Has (one a) b ↔ b = a := by
  induction a generalizing b with
  | nil => cases b with
    | nil => simp [Has, one]
    | cons h t => cases h <;> simp [Has, one]
  | cons h t ih =>
    cases h <;> cases b with
    | nil => simp [Has, one]
    | cons i l => cases i <;> simp [Has, one, ih]

def merge : Set → Set → Option Set
  | .empty, t => some t
  | s, .empty => some s
  | .node a l r, .node b x y =>
    if a.isSome && b.isSome then none
    else (merge l x).bind fun u => (merge r y).map fun v => .node (a.or b) u v

/-- Number of trie positions inspected by a full merge, counting even the
    branches skipped on early failure. An empty operand shares the other side. -/
def visits : Set → Set → Nat
  | .node _ l r, .node _ x y => 1 + visits l x + visits r y
  | _, _ => 1

theorem visits_singleton (s : Set) (k : List Bool) :
    visits s (one k) ≤ 2 * k.length + 3 ∧ visits (one k) s ≤ 2 * k.length + 3 := by
  induction k generalizing s with
  | nil => cases s <;> simp [visits, one]
  | cons h t ih =>
    cases s with
    | empty => cases h <;> simp [visits, one] <;> omega
    | node a l r =>
      have hl := ih l
      have hr := ih r
      cases h <;> simp only [one, visits, List.length_cons] <;> omega

theorem merge_ok {s t u : Set} (h : merge s t = some u) (k : List Bool) :
    (Has u k ↔ Has s k ∨ Has t k) ∧ ¬(Has s k ∧ Has t k) := by
  induction s generalizing t u k with
  | empty => obtain rfl := Option.some.inj h; simp [Has]
  | node a l r il ir =>
    cases t with
    | empty => obtain rfl := Option.some.inj h; simp [Has]
    | node b x y =>
      rw [merge] at h
      split at h
      · cases h
      · rename_i hab
        obtain ⟨f, hf, hv⟩ := Option.bind_eq_some_iff.mp h
        obtain ⟨g,hg,rfl⟩ := Option.map_eq_some_iff.mp hv
        cases k with
        | nil => cases a <;> cases b <;> simp_all [Has]
        | cons i z =>
          cases i
          · exact il hf z
          · exact ir hg z

theorem merge_exists {s t : Set} (h : ∀ k, ¬(Has s k ∧ Has t k)) : ∃ u, merge s t = some u := by
  induction s generalizing t with
  | empty => exact ⟨_,rfl⟩
  | node a l r il ir =>
    cases t with
    | empty => exact ⟨_,rfl⟩
    | node b x y =>
      obtain ⟨f,hf⟩ := il (t := x) (fun k => h (false :: k))
      obtain ⟨g,hg⟩ := ir (t := y) (fun k => h (true :: k))
      specialize h []
      cases a <;> cases b <;> simp_all [Has, merge]

def combine (x y : Option Set) : Option Set := x.bind fun a => y.bind (merge a)

def Represents (s : Option Set) (l : List (List Bool)) : Prop :=
  (s.isSome = true ↔ l.Nodup) ∧ ∀ t, s = some t → ∀ k, Has t k ↔ k ∈ l

theorem Represents.append {s t : Option Set} {x y : List (List Bool)} (hs : Represents s x)
    (ht : Represents t y) : Represents (combine s t) (x ++ y) := by
  have inv {u} (h : combine s t = some u) :
      ∀ k, (Has u k ↔ k ∈ x ∨ k ∈ y) ∧ ¬(k ∈ x ∧ k ∈ y) := by
    obtain ⟨a, ha, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨b, hb, hm⟩ := Option.bind_eq_some_iff.mp h
    intro k
    rw [← hs.2 _ ha k, ← ht.2 _ hb k]
    exact merge_ok hm k
  constructor
  · rw [List.nodup_append, ← hs.1, ← ht.1]
    constructor
    · intro h
      obtain ⟨u, hu⟩ := Option.isSome_iff_exists.mp h
      have nd := inv hu
      obtain ⟨a, ha, h⟩ := Option.bind_eq_some_iff.mp hu
      obtain ⟨b, hb, hm⟩ := Option.bind_eq_some_iff.mp h
      exact ⟨by simp [ha], by simp [hb], fun k hk z hz e => (nd z).2 ⟨e ▸ hk, hz⟩⟩
    · rintro ⟨hx,hy,hxy⟩
      obtain ⟨a,ha⟩ := Option.isSome_iff_exists.mp hx
      obtain ⟨b,hb⟩ := Option.isSome_iff_exists.mp hy
      obtain ⟨u, hu⟩ := merge_exists (s := a) (t := b) fun k h =>
        hxy k ((hs.2 _ ha k).mp h.1) k ((ht.2 _ hb k).mp h.2) rfl
      simp [combine, ha, hb, hu]
  · intro u hu k
    rw [List.mem_append]
    exact (inv hu k).1

end Keys

def Expr.keyStep (np nv b : Nat) (e : Expr) (x y : Option Keys.Set) : Option Keys.Set := match e with
  | .add .. => Keys.combine x y
  | _ => (e.leaves np nv b).map fun _ => Keys.one (Keys.bits (leafIndex e.key))

def Expr.keySet (np nv b : Nat) := Expr.fold none (Expr.keyStep np nv b)

def Expr.paths (l : List Expr) := ((l.map key).map leafIndex).map Keys.bits

theorem Expr.keySet_eq (np nv b : Nat) (e : Expr) :
    match e.leaves np nv b with
    | none => e.keySet np nv b = none
    | some l => Keys.Represents (e.keySet np nv b) (paths l) := by
  induction e with
  | add x y ix iy =>
    rw [leaves]
    have h : (x.add y).keySet np nv b = Keys.combine (x.keySet np nv b) (y.keySet np nv b) := rfl
    simp only [h]
    cases hx : x.leaves np nv b <;> cases hy : y.leaves np nv b <;> simp only [hx,hy] at ix iy ⊢
    · simp [ix, Keys.combine]
    · simp [ix, Keys.combine]
    · simp [iy, Keys.combine]
    · simpa only [paths, List.map_append] using ix.append iy
  | g j =>
    by_cases h : j < b
    · simp [leaves,h,keySet,fold,keyStep,Keys.Represents,paths,Keys.has_one]
    · simp [leaves,h,keySet,fold,keyStep]
  | mul x y ihx ihy =>
    clear ihx ihy
    cases x <;> cases y <;> try rfl
    rename_i q i
    by_cases h : q < np ∧ i < nv
    · simp [leaves,h.1,h.2,keySet,fold,keyStep,Keys.Represents,paths,Keys.has_one]
    · simp [leaves,h,keySet,fold,keyStep]
  | _ => rfl

/-- Each memoized subtree returns its disjoint leaf set, or failure if
    malformed or if two leaves read the same coordinate. -/
theorem Expr.keySet_gauss (np nv b : Nat) (e : Expr) :
    (e.fold none (Expr.keyStep np nv b)).isSome = e.gauss np nv b := by
  have h := e.keySet_eq np nv b
  apply Bool.eq_iff_iff.mpr
  change (e.keySet np nv b).isSome = true ↔ _
  unfold gauss
  cases hl : e.leaves np nv b <;> simp only [hl] at h
  · simp [h]
  · rw [h.1, decide_eq_true_eq]
    simp only [paths, List.Nodup, List.pairwise_map, ne_eq, Keys.bits_inj, leafIndex_inj]

end TensorEngine.Core.Netsor
