import TensorEngine.Core.Projection

namespace TensorEngine.Core.Projection

/-- Along a dependency path the coordinate can move arbitrarily at an unknown
    instruction, and by the half-turn at a rotation. Pointwise edges keep it. -/
inductive Follows {X : Type} (swap : Nat → X → X) : Edge → X → X → Prop
  | point (x) : Follows swap .point x x
  | half (k x) : Follows swap (.half k) x (swap k x)
  | other (x y) : Follows swap .other x y

inductive Reads {X : Type} (swap : Nat → X → X) (ns : List Node) : Nat → X → X → Prop
  | input {j n} (node : ns[j]? = some n) (data : n.edge = .input) (x) : Reads swap ns j x x
  | via {j n k x y z} (node : ns[j]? = some n) (operand : k ∈ n.args)
      (edge : Follows swap n.edge x y) (tail : Reads swap ns k y z) : Reads swap ns j x z

theorem preserved (axis : Nat) (ns : List Node) (a : Array Sight) (i : Nat) (hi : i < a.size) :
    atNode (ns.foldl (fun t n => t.push (see axis t n)) a) i = atNode a i := by
  induction ns generalizing a with
  | nil => rfl
  | cons n ns ih =>
    rw [List.foldl_cons, ih _ (by simpa using Nat.lt_succ_of_lt hi)]
    simp [atNode, Array.getElem?_push, Nat.ne_of_lt hi]

theorem lookup (axis : Nat) (ns : List Node) {i : Nat} {n : Node} (hi : ns[i]? = some n) :
    ∃ a : Array Sight, atNode (sweep axis ns) i = see axis a n ∧
      ∀ k, atNode a k ≠ .wide → atNode (sweep axis ns) k = atNode a k := by
  have is := List.getElem?_eq_some_iff.mp hi
  obtain ⟨hlt, rfl⟩ := is
  let a := sweep axis (ns.take i)
  have size : a.size = i := by
    have sz (xs : List Node) (b : Array Sight) :
        (xs.foldl (fun t n => t.push (see axis t n)) b).size = b.size + xs.length := by
      induction xs generalizing b with
      | nil => simp
      | cons x xs ih => rw [List.foldl_cons, ih]; simp; omega
    simp [a, sweep, sz, Nat.min_eq_left (Nat.le_of_lt hlt)]
  have split : ns = ns.take i ++ ns[i] :: ns.drop (i+1) := by
    rw [← List.drop_eq_getElem_cons hlt, List.take_append_drop]
  have eq : sweep axis ns = (ns.drop (i+1)).foldl (fun t n => t.push (see axis t n))
      (a.push (see axis a ns[i])) := by
    conv => lhs; rw [split]
    simp only [sweep, List.foldl_append, List.foldl_cons, a]
  refine ⟨a, ?_, ?_⟩
  · rw [eq, preserved axis _ _ _ (by simp [size])]
    unfold atNode
    rw [Array.getElem?_push]
    simp [size]
  · intro k hk
    have bound : k < a.size := by
      by_cases hf : k < a.size
      · exact hf
      · simp [atNode, Array.getElem?_eq_none (by omega : a.size ≤ k)] at hk
    rw [eq, preserved axis _ _ _ (by simp; omega)]
    simp [atNode, Array.getElem?_push, Nat.ne_of_lt bound]

/-- At every output coordinate all source reads lie in its own pair. The external
    half-turn is an involution on an even axis (the kernel's divisibility contract). -/
theorem paired_sound {X : Type} {axis root : Nat} {ns : List Node} (swap : Nat → X → X)
    (inv : ∀ x, swap axis (swap axis x) = x) (ok : paired axis ns root)
    {x y : X} (path : Reads swap ns root x y) : y = x ∨ y = swap axis x := by
  have main {j a b} (r : Reads swap ns j a b) (h : atNode (sweep axis ns) j ≠ .wide) :
      atNode (sweep axis ns) j ≠ .absent ∧ (b = a ∨ b = swap axis a) := by
    induction r with
    | input hn hd =>
      obtain ⟨t,eq,_⟩ := lookup axis ns hn
      simp [eq, see, hd]
    | via hn hk edge _ ih =>
      obtain ⟨t,eq,keep⟩ := lookup axis ns hn
      rw [eq] at h ⊢
      unfold see at h ⊢
      split
      · rename_i he
        rw [he] at edge
        cases edge
      · split
        · rename_i ha
          have q := of_decide_eq_true (List.all_eq_true.mp ha _ hk)
          have hh := keep _ (by rw [q]; simp)
          exact False.elim ((ih (by rw [hh,q]; simp)).1 (hh.trans q))
        · split
          · rename_i hs
            have hw := of_decide_eq_true (List.all_eq_true.mp hs.2 _ hk)
            have p := (ih (by rw [keep _ hw]; exact hw)).2
            have ec := hs.1
            refine ⟨by simp, ?_⟩
            rcases ec with ec | ec <;> rw [ec] at edge <;> cases edge
            · exact p
            · rw [inv] at p
              exact p.symm
          · simp_all
  exact (main path (by rw [of_decide_eq_true ok]; simp)).2

/-- The placed interval is exactly the indices occupied by the part in row-major Cat. -/
theorem place_sound {total g : Nat} {parts : List (Nat × Nat)} {ranges : List (Nat × Nat)}
    (ok : place total parts g = some ranges) {i n k : Nat} (part : parts[i]? = some (k,n)) :
    let start := ((parts.take i).map Prod.snd).sum
    total = (parts.map Prod.snd).sum ∧ k = g ∧ 0 < n ∧ ranges[i]? = some (start, start+n) ∧
      ∀ j, (∃ x, x < n ∧ start+x = j) ↔ start ≤ j ∧ j < start+n := by
  unfold place at ok
  dsimp only at ok
  split at ok
  · rename_i h
    cases ok
    have v := List.all_eq_true.mp h.2 _ (List.mem_of_getElem? part)
    simp at v
    have range (ps : List (Nat × Nat)) (j a : Nat) (hp : ps[j]? = some (k,n)) :
        (spans a (ps.map Prod.snd))[j]? =
          some (a + ((ps.take j).map Prod.snd).sum, a + ((ps.take j).map Prod.snd).sum + n) := by
      induction ps generalizing j a with
      | nil => simp at hp
      | cons p ps ih =>
        cases j with
        | zero => simp at hp; simp [spans, hp]
        | succ j =>
          simp only [List.getElem?_cons_succ] at hp
          simp [spans, ih j (a+p.2) hp, Nat.add_assoc]
    refine ⟨h.1.symm, v.1, v.2, by simpa using range parts i 0 part, fun j => ?_⟩
    constructor
    · rintro ⟨x,hx,he⟩
      omega
    · intro hj
      exact ⟨j - ((parts.take i).map Prod.snd).sum, by omega, by omega⟩
  · contradiction

end TensorEngine.Core.Projection
