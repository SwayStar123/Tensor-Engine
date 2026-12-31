/- What the core's `injective selection` decision (`Core/Selection.lean`) proves: a term it decides only moves its one
   input's entries by one-edge moves of the listed actions (`once_sound`); a slice of nonzero step and a crop read
   distinct operand positions at distinct coordinates (`slice_index_injective`, `crop_index_injective`, against
   `TermEval`'s `Action.index`); and moves of injective maps compose to an injective map (`once_injective`).
   A pick's axis is decided absent from the move's labels and a radix's outputs present (`once_sound`). Trusted, not
   proved: that a radix move is injective (it needs the output extents' product at most the input's), and that the
   term's composed read is the composition `once_injective` takes (no theorem ties `once` to `TermEval`'s `pull`). -/
import TensorEngine.Core.Selection

namespace TensorEngine.Core.Selection

open Term

/-- A term `once` decides only moves its input 0's entries, by one-edge moves of injective actions or crops. -/
theorem once_sound {t : Valued} (h : once t = true) {j : Nat} {n : Node} (hn : t.term.nodes.toList[j]? = some n) :
    (∃ ls, n = .input 0 ls) ∨
      (∃ ls a w lo hi dil b, n = .move ls [(a, b, .affine w none [⟨lo, hi, .lit 1, dil, .lit 1⟩])] ∧
        ∃ r, t.vals[j]? = some (.flip r)) ∨
      (∃ ls a axes k, n = .move ls [(a, axes, .pick k)] ∧ ∀ x ∈ axes, x ∉ ls) ∨
      (∃ ls a b ins outs, n = .move ls [(a, b, .radix ins outs)] ∧ ∀ x ∈ outs, x ∈ ls) ∨
      ∃ ls a b c, n = .move ls [(a, b, c)] ∧ injectiveAction c = true := by
  have hm := List.all_eq_true.mp h (n, j) (List.mem_zipIdx_iff_getElem?.mpr hn)
  simp only at hm
  unfold movesOnce at hm
  split at hm
  · exact .inl ⟨_, rfl⟩
  · rename_i ls a b w f
    simp only [Bool.and_eq_true, beq_iff_eq] at hm
    obtain ⟨⟨hv, hs⟩, hk⟩ := hm
    obtain ⟨lo, hi, st, dil, k⟩ := f
    simp only at hs hk
    subst hs hk
    refine .inr (.inl ⟨ls, a, w, lo, hi, dil, b, rfl, ?_⟩)
    revert hv
    cases t.vals[j]? with
    | none => simp
    | some v => cases v <;> simp
  · exact .inr (.inr (.inl ⟨_, _, _, _, rfl, by simpa using hm⟩))
  · exact .inr (.inr (.inr (.inl ⟨_, _, _, _, _, rfl, by simpa using hm⟩)))
  · exact .inr (.inr (.inr (.inr ⟨_, _, _, _, rfl, hm⟩)))
  · simp at hm

/-- Applying the position maps `f a` of a term's moves one after another is injective where every move's is. -/
theorem once_injective {α : Type} (f : Action → α → α) (as : List Action)
    (hf : ∀ a ∈ as, Function.Injective (f a)) :
    Function.Injective (as.foldr (fun a g => f a ∘ g) id) := by
  induction as with
  | nil => exact Function.injective_id
  | cons a as ih =>
    exact (hf a (List.mem_cons_self ..)).comp (ih fun b hb => hf b (List.mem_cons_of_mem _ hb))

private theorem natOf?_inj {a b : Int} {i : Nat} (ha : natOf? a = some i) (hb : natOf? b = some i) : a = b := by
  unfold natOf? at ha hb
  split at ha <;> split at hb <;> simp only [Option.some.injEq, reduceCtorEq] at ha hb
  rename_i h1 h2
  rw [← Int.toNat_of_nonneg h1, ← Int.toNat_of_nonneg h2, ha, hb]

/-- A slice of nonzero step reads distinct operand positions at distinct coordinates (`Action.index`). -/
theorem slice_index_injective {ext : Nat → Nat} {flip : Bool} {axes : List Nat} {o : Nat}
    {start stop step : Option Int} (h : injectiveAction (.slice o start stop step) = true) {x y : Nat}
    {r : List Nat} (hx : Action.index ext flip axes (.slice o start stop step) [x] = some r)
    (hy : Action.index ext flip axes (.slice o start stop step) [y] = some r) : x = y := by
  have hs : step.getD 1 ≠ 0 := by
    cases step <;> simp_all [injectiveAction]
  simp only [Action.index, List.headD_cons] at hx hy
  obtain ⟨i, hi, rfl⟩ := Option.map_eq_some_iff.mp hx
  obtain ⟨j, hj, e⟩ := Option.map_eq_some_iff.mp hy
  obtain rfl : j = i := by simpa using e
  have hxy : (x : Int) * step.getD 1 = (y : Int) * step.getD 1 := by
    have := natOf?_inj hi hj
    omega
  exact_mod_cast Int.eq_of_mul_eq_mul_right hs hxy

/-- A crop (a unit-stride, one-tap affine move) reads distinct operand positions at distinct coordinates. -/
theorem crop_index_injective {ext : Nat → Nat} {flip : Bool} {axes : List Nat} {w : Nat} {lo hi dil : Size}
    {x y : Nat} {r : List Nat}
    (hx : Action.index ext flip axes (.affine w none [⟨lo, hi, .lit 1, dil, .lit 1⟩]) [x] = some r)
    (hy : Action.index ext flip axes (.affine w none [⟨lo, hi, .lit 1, dil, .lit 1⟩]) [y] = some r) : x = y := by
  simp only [Action.index, List.headD_cons, Option.isSome_none, Bool.false_eq_true, ↓reduceIte] at hx hy
  obtain ⟨i, hi, rfl⟩ := Option.map_eq_some_iff.mp hx
  obtain ⟨j, hj, e⟩ := Option.map_eq_some_iff.mp hy
  obtain rfl : j = i := by simpa using e
  have := natOf?_inj hi hj
  cases flip <;> simp [Size.eval] at this <;> omega

-- Plants: a crop (zero-filled, `Val.flip`), a slice and digits are decided; a padding that rereads a border entry (no
-- fill value data), a pick list and a strided affine move are not.
private def plantLabel : Label := { sort := .feature, base := 4, scale := 1, extent := .lit 4 }
private def plantMove (a : Action) (v : Val) : Valued :=
  ⟨⟨#[plantLabel, plantLabel], #[.input 0 [0], .move [1] [(0, [0], a)]], 1, []⟩, #[.none, v]⟩
private def plantCrop (stride : Size) : Action := .affine 1 none [⟨.lit 1, .lit 0, stride, .lit 1, .lit 1⟩]
#guard once (plantMove (plantCrop (.lit 1)) (.flip false))
#guard once (plantMove (.slice 1 (some 1) none (some 2)) .none)
#guard once (plantMove (.radix [0] [1]) .none)
#guard !once (plantMove (plantCrop (.lit 1)) .none)
#guard !once (plantMove (.gather 1 [0, 1]) .none)
#guard !once (plantMove (plantCrop (.lit 2)) (.flip false))
#guard !once (plantMove (.slice 1 none none (some 0)) .none)
#guard !once ⟨⟨#[plantLabel], #[.input 0 [0], .move [0] [(0, [0], .pick 0)]], 1, []⟩, #[.none, .none]⟩
#guard !once (plantMove (.radix [0] [2]) .none)

end TensorEngine.Core.Selection
