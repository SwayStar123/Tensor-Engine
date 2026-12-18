/- A digit's semantics is the list of source coordinates it reads. A fresh axis
   reads none. Extents and the executor's rounding of crop endpoints are external. -/
import TensorEngine.Core.AxisImage

namespace TensorEngine.Core.AxisImage

abbrev Read := Nat → List (Nat × Nat)

structure Sizes where
  width : Nat → Nat
  boundary : Nat → Rat → Nat
  other : Read

def lookup (s : Sizes) (a : Array Read) (i : Nat) : Read := a[i]?.getD s.other

def eval (s : Sizes) (a : Array Read) : Op → Read
  | .source i => fun x => [(i,x)]
  | .bc => fun _ => []
  | .radix [i,j] 1 => fun x =>
    lookup s a i (x / s.width j) ++ lookup s a j (x % s.width j)
  | .crop i lo _ => fun x => lookup s a i (x + s.boundary i lo)
  | .pick i n x => fun _ => lookup s a i (if x < 0 then (x + n).toNat else x.toNat)
  | _ => s.other

def denotes (s : Sizes) (r : Read) : Digit → Prop
  | .own k => ∀ x, r x = [(k,x)]
  | .copy => ∀ x, r x = []
  | .repeated k j => ∀ x, r x = [(k,x / s.width j)]
  | .cut k i lo hi => 0 ≤ lo ∧ lo < hi ∧ hi ≤ 1 ∧ ∀ x, r x = [(k,x + s.boundary i lo)]
  | .fixed k n j => j < n ∧ ∀ x, r x = [(k,j)]
  | .spread => True

def Sound (s : Sizes) (a : Array Digit) (b : Array Read) :=
  a.size = b.size ∧ ∀ i d, a[i]? = some d → denotes s (lookup s b i) d

theorem step {s : Sizes} {a : Array Digit} {b : Array Read} (h : Sound s a b) (op : Op) :
    denotes s (eval s b op) (infer a op) := by
  unfold infer
  split
  · exact fun _ => rfl
  · exact fun _ => rfl
  · rename_i i j
    split
    · rename_i k hi hj
      intro x
      simp only [eval]
      rw [h.2 i _ hi _, h.2 j _ hj _, List.append_nil]
    · trivial
  · rename_i i lo hi
    split
    · rename_i k hk
      split
      · rename_i hg
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hg
        exact ⟨hg.1.1, hg.1.2, hg.2, fun _ => h.2 i _ hk _⟩
      · trivial
    · trivial
  · rename_i i n x
    split
    · rename_i k hk
      split
      · rename_i hg
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hg
        have eq : x % (n : Int) = if x < 0 then x + n else x := by
          split
          · rw [← Int.add_emod_right, Int.emod_eq_of_lt] <;> omega
          · exact Int.emod_eq_of_lt (by omega) hg.2
        simp only [denotes, eval, eq]
        constructor
        · split <;> omega
        · intro y
          split <;> exact h.2 i _ hk _
      · trivial
    · trivial
  · trivial

theorem sweep (s : Sizes) (ops : List Op) (a : Array Digit) (b : Array Read) (h : Sound s a b) :
    Sound s (ops.foldl (fun t o => t.push (infer t o)) a) (ops.foldl (fun t o => t.push (eval s t o)) b) := by
  induction ops generalizing a b with
  | nil => exact h
  | cons op _ ih =>
    apply ih
    refine ⟨by simp [h.1], ?_⟩
    intro i d he
    unfold lookup
    rw [Array.getElem?_push] at he ⊢
    rw [← h.1]
    split at he <;> rename_i hi
    · cases he
      simp only [hi, ↓reduceIte]
      exact step h op
    · simp only [hi, ↓reduceIte]
      exact h.2 _ _ he

theorem marked (slots : List Nat) (a : Array Bool) (i : Nat)
    (h : (slots.foldl (fun t j => t.setIfInBounds j true) a)[i]? = some true) :
    i ∈ slots ∨ a[i]? = some true := by
  induction slots generalizing a with
  | nil => exact .inr h
  | cons j slots ih =>
    rcases ih _ h with hs | ha
    · exact .inl (List.mem_cons_of_mem _ hs)
    · rw [Array.getElem?_setIfInBounds] at ha
      split at ha
      · exact .inl (by simp_all)
      · exact .inr ha

/-- The projections cover all input axes, exactly as many references as input axes. -/
theorem coverage {p : Program} {ds : List Digit} (h : classify p = .slots ds) :
    (ds.filterMap owner).length = p.inputs.length ∧
      ∀ i, i < p.inputs.length → i ∈ ds.filterMap owner := by
  unfold classify at h
  dsimp only at h
  split at h
  · rename_i hc
    cases h
    simp only [covered, Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at hc
    refine ⟨hc.1.2.1, fun i hi => ?_⟩
    have hh := hc.1.2.2 i (List.mem_range.mpr hi)
    exact (marked _ _ _ hh).resolve_right (by simp [hi])
  · split at h <;> first | contradiction | split at h <;> contradiction

/-- All selected slots, including the hidden digit of an integer pick, locate
    precisely the source coordinates of the executed digit program. -/
theorem slots_sound {p : Program} {ds : List Digit} (h : classify p = .slots ds)
    (s : Sizes) (i : Nat) :
    let b := p.ops.foldl (fun t o => t.push (eval s t o)) (#[] : Array Read)
    ∀ j d, (p.outputs ++ p.dropped)[i]? = some j → ds[i]? = some d →
      d ≠ .spread ∧ denotes s (lookup s b j) d := by
  unfold classify at h
  dsimp only at h
  split at h
  · rename_i hc
    cases h
    intro b j d hj hd
    refine ⟨?_, ?_⟩
    · have hm := List.mem_of_getElem? hd
      simp only [Bool.and_eq_true, Bool.not_eq_true'] at hc
      intro he
      subst d
      have hn := hc.1.1
      rw [List.contains_iff_mem.mpr hm] at hn
      contradiction
    · have inv := sweep s p.ops #[] #[] (by simp [Sound])
      simp only [digits, List.getElem?_map, hj, Option.map_some, Option.some.injEq] at hd
      cases hd
      cases he : (compile p.ops)[j]? with
      | none => trivial
      | some x => exact inv.2 j x he
  · split at h <;> first | contradiction | split at h <;> contradiction

/-- A nontrivial regroup keeps the same ordered outer axes, and only re-factors
    the intervening row-major block of a frame of unchanged growth and base count. -/
theorem regroup_sound {p : Program} (h : classify p = .regroup) :
    p.before = p.after ∧ ∃ pre post a b, p.block = some (a,b) ∧
      p.src = pre ++ a ++ post ∧ p.dst = pre ++ b ++ post := by
  unfold classify at h
  dsimp only at h
  split at h
  · contradiction
  · split at h
    · rename_i a b he
      split at h
      · rename_i hc
        simp only [contiguous, Bool.and_eq_true, beq_iff_eq] at hc
        exact ⟨hc.1, _, _, a, b, he, hc.2.1.2, hc.2.2⟩
      · contradiction
    · contradiction

end TensorEngine.Core.AxisImage
