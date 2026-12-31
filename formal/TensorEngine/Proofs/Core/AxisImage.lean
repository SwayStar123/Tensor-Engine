/- A digit's semantics is the list of source coordinates it reads. A fresh axis
   reads none. The width of a proportional crop is a multiple of its grid size. -/
import TensorEngine.Core.AxisImage

namespace TensorEngine.Core.AxisImage

abbrev Read := Nat → List (Nat × Nat)

structure Sizes where
  width : Nat → Nat
  extraUnits : Nat → Nat
  other : Read

def units (s : Sizes) (axis : Nat) (scaled : Bool) : Nat :=
  if scaled then s.extraUnits axis + 1 else 1

/-- At fixed width round the actual product. On a proportional grid round the
    product at the executed multiple, before dividing back to a relative interval. -/
def endpoint (s : Sizes) (axis : Nat) (scaled : Bool) (q : Rat) : Nat :=
  rounded (q * (units s axis scaled : Rat))

def lookup (s : Sizes) (a : Array Read) (i : Nat) : Read := a[i]?.getD s.other

def eval (s : Sizes) (a : Array Read) : Op → Read
  | .source i => fun x => [(i,x)]
  | .bc => fun _ => []
  | .radix [i,j] 1 => fun x =>
    lookup s a i (x / s.width j) ++ lookup s a j (x % s.width j)
  | .crop i _ scaled lo _ => fun x => lookup s a i (x + endpoint s i scaled lo)
  | .pick i n x => fun _ => lookup s a i (if x < 0 then (x + n).toNat else x.toNat)
  | _ => s.other

def denotes (s : Sizes) (r : Read) : Digit → Prop
  | .own k => ∀ x, r x = [(k,x)]
  | .copy => ∀ x, r x = []
  | .repeated k j => ∀ x, r x = [(k,x / s.width j)]
  | .cut k i n scaled lo hi =>
    lo < hi ∧ hi ≤ n ∧ ∀ x, r x = [(k,x + lo * units s i scaled)]
  | .fixed k n j => j < n ∧ ∀ x, r x = [(k,j)]
  | .spread => True

def Sound (s : Sizes) (a : Array Digit) (b : Array Read) :=
  a.size = b.size ∧ ∀ i d, a[i]? = some d → denotes s (lookup s b i) d

theorem endpoint_eq {n : Nat} {b : Bool} {lo hi : Rat} (h : validCrop n b lo hi)
    (s : Sizes) (i : Nat) :
    endpoint s i b lo = rounded lo * units s i b ∧
    endpoint s i b hi = rounded hi * units s i b := by
  cases b
  · simp [endpoint, units]
  simp [validCrop] at h
  have intProd (q : Rat) (hd : q.den = 1) :
      endpoint s i true q = rounded q * units s i true := by
    have eq : q = (q.num : Rat) := by
      exact Rat.ext (by simp) (by simp [hd])
    conv => lhs; arg 4; rw [eq]
    unfold endpoint
    rw [← Rat.intCast_natCast, ← Rat.intCast_mul]
    simp [rounded, hd, Nat.mod_one, -Rat.intCast_mul]
    by_cases hn : 0 ≤ q.num
    · rw [Int.toNat_mul hn (by omega), Int.toNat_natCast]
    · rw [Int.toNat_of_nonpos (Int.mul_nonpos_of_nonpos_of_nonneg (by omega) (by omega)),
          Int.toNat_of_nonpos (by omega : q.num ≤ 0), Nat.zero_mul]
  exact ⟨intProd lo h.2.1, intProd hi h.2.2⟩

/-- Exact image of a successful crop: every source index in the returned
    half-open interval, and no index outside it. Both ends are rounded. -/
theorem crop_sound {s : Sizes} {a : Array Digit} {b : Array Read} (h : Sound s a b)
    {i n k axis size l r : Nat} {scaled flag : Bool} {lo hi : Rat}
    (hc : infer a (.crop i n scaled lo hi) = .cut k axis size flag l r) :
    size = n ∧ axis = i ∧ flag = scaled ∧
    ∀ j, (∃ x, x < endpoint s i scaled hi - endpoint s i scaled lo ∧
      eval s b (.crop i n scaled lo hi) x = [(k,j)]) ↔
      l * units s i scaled ≤ j ∧ j < r * units s i scaled := by
  simp only [infer] at hc
  split at hc
  · rename_i u hu
    split at hc
    · rename_i hv
      cases hc
      refine ⟨rfl, rfl, rfl, fun j => ?_⟩
      obtain ⟨hl, hr⟩ := endpoint_eq hv s i
      have own : ∀ x, lookup s b i x = [(k,x)] := h.2 i _ hu
      simp only [eval, own, hl, hr, List.cons.injEq, Prod.mk.injEq]
      constructor
      · rintro ⟨x, hx, e⟩
        omega
      · intro hj
        exact ⟨j - rounded lo * units s i scaled, by omega, by simp [Nat.sub_add_cancel hj.1]⟩
    · contradiction
  · contradiction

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
  · rename_i i n scaled lo hi
    split
    · rename_i k hk
      split
      · rename_i hg
        have hl := (endpoint_eq hg s i).1
        simp only [validCrop, Bool.and_eq_true, decide_eq_true_eq] at hg
        refine ⟨hg.1.1.2, hg.1.2, fun x => ?_⟩
        simp only [eval, hl]
        exact h.2 i _ hk _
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

/-- Under an integer pick the kept digits are the other input slots in order, each own
    or cut, and the dropped digit is the fixed one: what `images._moved` regroups. -/
theorem pick_sound {p : Program} {ds : List Digit} (h : classify p = .slots ds) (hd : p.dropped ≠ []) :
    p.dropped.length = 1 ∧ ∃ kept k n j, ds = kept ++ [.fixed k n j] ∧ (∀ d ∈ kept, plain d) ∧
      kept.filterMap owner = (List.range p.inputs.length).filter (· != k) := by
  unfold classify at h
  dsimp only at h
  split at h
  · rename_i hc
    cases h
    simp only [Bool.and_eq_true, Bool.or_eq_true, List.isEmpty_iff, beq_iff_eq] at hc
    obtain ⟨one, hp⟩ := hc.2.resolve_left hd
    refine ⟨one, ?_⟩
    unfold picked at hp
    split at hp
    · rename_i k n j last
      obtain ⟨kept, hk⟩ := List.getLast?_eq_some_iff.mp last
      rw [hk, List.dropLast_concat] at hp
      simp only [Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at hp
      exact ⟨kept, k, n, j, hk, hp.1, hp.2⟩
    · contradiction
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
