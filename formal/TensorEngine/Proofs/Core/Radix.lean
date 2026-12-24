/- The row-major index of `Core/TermEval` (`flat`, `digits`), which a radix move reads by, and the read rules resting on
   it: a covering fold (`Covering.fold`, `fold_sound`) is, where the executed reshape keeps the entry count, a
   bijection of the input's entries onto the output's leaving every label outside the radix (the batch among them) at
   its coordinate; a unit position dropped from a row-major index (`flat_unit`) or picked at 0 or -1 (`pick_unit`)
   leaves it unchanged, which `squeezed` (`Core/Term.lean`) relies on. -/
import TensorEngine.Core.Covering
import TensorEngine.Core.TermEval

namespace TensorEngine.Core.Term

variable (ext : Nat → Nat)

/-- The entry count of the labels `ls` (the product `digits` divides by). -/
def entries (ls : List Nat) : Nat := (ls.map ext).foldl (· * ·) 1

private theorem foldl_mul (L : List Nat) (a : Nat) : L.foldl (· * ·) a = a * L.foldl (· * ·) 1 := by
  induction L generalizing a with
  | nil => simp
  | cons x L ih => simp only [List.foldl_cons]; rw [ih (a * x), ih (1 * x), Nat.one_mul, Nat.mul_assoc]

theorem entries_cons (l : Nat) (ls : List Nat) : entries ext (l :: ls) = ext l * entries ext ls := by
  simp only [entries, List.map_cons, List.foldl_cons, Nat.one_mul]
  exact foldl_mul _ _

private theorem flat_from (ls xs : List Nat) (a : Nat) (hl : xs.length = ls.length) :
    (ls.zip xs).foldl (fun acc (p : Nat × Nat) => acc * ext p.1 + p.2) a = a * entries ext ls + flat ext ls xs := by
  induction ls generalizing xs a with
  | nil => simp [flat, entries]
  | cons l ls ih =>
    cases xs with
    | nil => simp at hl
    | cons x xs =>
      simp only [List.length_cons, Nat.add_right_cancel_iff] at hl
      simp only [flat, List.zip_cons_cons, List.foldl_cons]
      rw [ih xs _ hl, ih xs _ hl, entries_cons, Nat.zero_mul, Nat.zero_add, Nat.add_mul, Nat.mul_assoc,
        Nat.add_assoc]

theorem flat_cons (l x : Nat) (ls xs : List Nat) (hl : xs.length = ls.length) :
    flat ext (l :: ls) (x :: xs) = x * entries ext ls + flat ext ls xs := by
  have := flat_from ext ls xs (0 * ext l + x) hl
  simp only [Nat.zero_mul, Nat.zero_add] at this
  simpa [flat, List.zip_cons_cons, List.foldl_cons] using this

/-- Coordinates `xs` inside the box of the labels `ls`. -/
def Within (ls xs : List Nat) : Prop := xs.length = ls.length ∧ ∀ p ∈ ls.zip xs, p.2 < ext p.1

theorem flat_lt {ls xs : List Nat} (h : Within ext ls xs) : flat ext ls xs < entries ext ls := by
  induction ls generalizing xs with
  | nil => simp [flat, entries]
  | cons l ls ih =>
    obtain ⟨hl, hb⟩ := h
    cases xs with
    | nil => simp at hl
    | cons x xs =>
      simp only [List.length_cons, Nat.add_right_cancel_iff] at hl
      have hx : x < ext l := hb (l, x) (by simp)
      have hrest := ih ⟨hl, fun p hp => hb p (by simp [hp])⟩
      rw [flat_cons ext l x ls xs hl, entries_cons]
      calc x * entries ext ls + flat ext ls xs < x * entries ext ls + entries ext ls := Nat.add_lt_add_left hrest _
        _ = (x + 1) * entries ext ls := by rw [Nat.add_mul, Nat.one_mul]
        _ ≤ ext l * entries ext ls := Nat.mul_le_mul_right _ hx

theorem digits_length (ls : List Nat) (n : Nat) : (digits ext ls n).length = ls.length := by
  induction ls generalizing n with
  | nil => simp [digits]
  | cons l ls ih =>
    cases ls with
    | nil => simp [digits]
    | cons m ms => simp only [digits, List.length_cons, ih]

private theorem digits_cons (l m : Nat) (ms : List Nat) (n : Nat) :
    digits ext (l :: m :: ms) n =
      (n / entries ext (m :: ms)) :: digits ext (m :: ms) (n % entries ext (m :: ms)) := rfl

theorem flat_digits {ls : List Nat} (hne : ls ≠ []) (n : Nat) : flat ext ls (digits ext ls n) = n := by
  induction ls generalizing n with
  | nil => exact absurd rfl hne
  | cons l ls ih =>
    cases ls with
    | nil => simp [digits, flat]
    | cons m ms =>
      rw [digits_cons, flat_cons ext _ _ _ _ (digits_length ext _ _), ih (List.cons_ne_nil m ms)]
      exact Nat.div_add_mod' n _

theorem digits_within {ls : List Nat} {n : Nat} (h : n < entries ext ls) : Within ext ls (digits ext ls n) := by
  refine ⟨digits_length ext ls n, ?_⟩
  induction ls generalizing n with
  | nil => simp [digits]
  | cons l ls ih =>
    cases ls with
    | nil =>
      simp only [entries, List.map_cons, List.map_nil, List.foldl_cons, List.foldl_nil, Nat.one_mul] at h
      simpa [digits] using h
    | cons m ms =>
      rw [entries_cons] at h
      have hpos : 0 < entries ext (m :: ms) := Nat.pos_of_ne_zero fun h0 => by simp [h0] at h
      rw [digits_cons]
      intro p hp
      simp only [List.zip_cons_cons, List.mem_cons] at hp
      rcases hp with rfl | hp
      · exact (Nat.div_lt_iff_lt_mul hpos).mpr h
      · exact ih (Nat.mod_lt n hpos) p hp

theorem digits_flat {ls xs : List Nat} (h : Within ext ls xs) : digits ext ls (flat ext ls xs) = xs := by
  induction ls generalizing xs with
  | nil => obtain ⟨hl, _⟩ := h; simp at hl; simp [digits, hl]
  | cons l ls ih =>
    obtain ⟨hl, hb⟩ := h
    cases xs with
    | nil => simp at hl
    | cons x xs =>
      simp only [List.length_cons, Nat.add_right_cancel_iff] at hl
      have hrest : Within ext ls xs := ⟨hl, fun p hp => hb p (by simp [hp])⟩
      cases ls with
      | nil => cases xs with
        | nil => simp [digits, flat]
        | cons _ _ => simp at hl
      | cons m ms =>
        have hlt := flat_lt ext hrest
        rw [flat_cons ext _ _ _ _ hl, digits_cons, Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hlt,
          Nat.add_zero, Nat.mul_add_mod, Nat.mod_eq_of_lt hlt, ih hrest]

/-- A unit label at coordinate 0 leaves the row-major index of the others unchanged. -/
theorem flat_unit {pre post xs ys : List Nat} {u : Nat} (hu : ext u = 1) (hl : xs.length = pre.length) :
    flat ext (pre ++ u :: post) (xs ++ 0 :: ys) = flat ext (pre ++ post) (xs ++ ys) := by
  simp only [flat, List.zip_append hl.symm, List.foldl_append, List.zip_cons_cons, List.foldl_cons, hu,
    Nat.mul_one, Nat.add_zero]

/-- A pick of 0 or -1 along a unit label reads its one coordinate. -/
theorem pick_unit {l : Nat} {k : Int} (hu : ext l = 1) (hk : k = 0 ∨ k = -1) (flip : Bool) (xs : List Nat) :
    Action.index ext flip [l] (.pick k) xs = some [0] := by
  rcases hk with rfl | rfl <;> simp [Action.index, natOf?, hu]

/-! ### The covering fold -/

theorem put_not_mem (c : Coord) {l : Nat} : ∀ {ls : List Nat} (xs : List Nat), l ∉ ls → c.put ls xs l = c l
  | [], _, _ => rfl
  | m :: ms, xs, h => by
    simp only [List.mem_cons, not_or] at h
    simp only [Coord.put]
    rw [put_not_mem _ _ h.2]
    simp [Coord.set, h.1]

theorem put_map (c : Coord) : ∀ {ls xs : List Nat}, ls.Nodup → xs.length = ls.length → ls.map (c.put ls xs) = xs
  | [], [], _, _ => rfl
  | [], _ :: _, _, h => by simp at h
  | _ :: _, [], _, h => by simp at h
  | m :: ms, x :: xs, hn, hl => by
    simp only [List.nodup_cons] at hn
    simp only [List.length_cons, Nat.add_right_cancel_iff] at hl
    simp only [List.map_cons, Coord.put, List.headD_cons, List.tail_cons]
    rw [put_not_mem _ _ hn.1, put_map _ hn.2 hl]
    simp [Coord.set]

theorem mem_zip_map (f : Coord) {l : Nat} : ∀ {ls : List Nat}, l ∈ ls → (l, f l) ∈ ls.zip (ls.map f)
  | [], h => by simp at h
  | m :: ms, h => by
    rcases List.mem_cons.mp h with rfl | h
    · simp
    · exact List.mem_cons_of_mem _ (mem_zip_map f h)

theorem within_map {ls : List Nat} {c : Coord} (h : ∀ l ∈ ls, c l < ext l) : Within ext ls (ls.map c) := by
  refine ⟨by simp, fun p hp => ?_⟩
  obtain ⟨l, hl, rfl⟩ : ∃ l ∈ ls, p = (l, c l) := by
    induction ls with
    | nil => simp at hp
    | cons m ms ih =>
      simp only [List.map_cons, List.zip_cons_cons, List.mem_cons] at hp
      rcases hp with rfl | hp
      · exact ⟨m, by simp, rfl⟩
      · obtain ⟨l, hl, e⟩ := ih (fun l hl => h l (by simp [hl])) hp
        exact ⟨l, by simp [hl], e⟩
  exact h l hl

theorem within_get {ls xs : List Nat} (h : Within ext ls xs) {c : Coord} (hn : ls.Nodup) :
    ∀ l ∈ ls, c.put ls xs l < ext l := by
  intro l hl
  have hm := mem_zip_map (c.put ls xs) hl
  rw [put_map c hn h.1] at hm
  exact h.2 _ hm

theorem put_get (c x : Coord) {ls : List Nat} (hn : ls.Nodup) {l : Nat} (hl : l ∈ ls) :
    c.put ls (ls.map x) l = x l := by
  have := put_map c hn (by simp : (ls.map x).length = ls.length)
  exact ((List.map_inj_left.mp this) l hl)

theorem flat_digits_lt {ls : List Nat} {n : Nat} (h : n < entries ext ls) : flat ext ls (digits ext ls n) = n := by
  by_cases he : ls = []
  · subst he
    simp only [entries, List.map_nil, List.foldl_nil] at h
    simp [digits, flat]
    omega
  · exact flat_digits ext he n

namespace Covering

theorem foldOf_spec {t : Term} {ls lsIn axes outs : List Nat} (h : foldOf t ls lsIn axes outs = true) :
    ls.Nodup ∧ lsIn.Nodup ∧ (axes ++ outs).Nodup ∧ (∀ l ∈ axes, l ∈ lsIn) ∧ (∀ l ∈ outs, l ∈ ls ∧ l ∉ lsIn) ∧
      (∀ l ∈ axes ++ outs, regroupable t l = true) ∧
      (∀ l ∈ ls, l ∈ outs ∨ l ∈ lsIn ∧ l ∉ axes) ∧ (∀ l ∈ lsIn, l ∈ axes ∨ l ∈ ls) := by
  simp only [foldOf, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.contains_iff_mem,
    Bool.or_eq_true, Bool.not_eq_true'] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩ := h
  refine ⟨h1, h2, h3, h4, fun l hl => ⟨(h5 l hl).1, by simpa using (h5 l hl).2⟩, h6, fun l hl => ?_, h8⟩
  rcases h7 l hl with h | h
  · exact .inl h
  · exact .inr ⟨h.1, by simpa using h.2⟩

/-- A fold the core calls covering reads, at every output coordinate in its box, one input entry with the same
    coordinates outside the radix (the batch's among them); every input entry in its box at some output coordinate;
    and each at one only. The entry count kept (`entries`) is the executed reshape's. -/
theorem fold_sound {t : Valued} {i : Nat} (h : fold t.term i = true) :
    ∃ ls a lsIn axes ins outs, node t.term t.term.root = .move ls [(a, axes, .radix ins outs)] ∧
      node t.term a = .input i lsIn ∧
      (∀ l ∈ lsIn, (labelOf t.term l).sort = .batch → l ∈ ls ∧ l ∉ axes) ∧
      ∀ ext : Nat → Nat, entries ext axes = entries ext outs →
        (∀ c : Coord, (∀ l ∈ ls, c l < ext l) →
          ∃ p, t.pull ext t.term.root a axes (.radix ins outs) c = some p ∧ ∀ l, l ∉ axes → p l = c l) ∧
        (∀ x : Coord, (∀ l ∈ lsIn, x l < ext l) → ∃ c : Coord, (∀ l ∈ ls, c l < ext l) ∧
          ∃ p, t.pull ext t.term.root a axes (.radix ins outs) c = some p ∧ ∀ l ∈ lsIn, p l = x l) ∧
        (∀ c₁ c₂ p₁ p₂ : Coord, (∀ l ∈ ls, c₁ l < ext l) → (∀ l ∈ ls, c₂ l < ext l) →
          t.pull ext t.term.root a axes (.radix ins outs) c₁ = some p₁ →
          t.pull ext t.term.root a axes (.radix ins outs) c₂ = some p₂ →
          (∀ l ∈ lsIn, p₁ l = p₂ l) → ∀ l ∈ ls, c₁ l = c₂ l) := by
  unfold fold at h
  split at h
  · rename_i ls a axes ins outs hroot
    split at h
    · rename_i j lsIn ha
      simp only [Bool.and_eq_true, beq_iff_eq] at h
      obtain ⟨rfl, hf⟩ := h
      obtain ⟨_, _, hao, hax, hout, hsort, hcopy, hcov⟩ := foldOf_spec hf
      have haxn : axes.Nodup := (List.nodup_append.mp hao).1
      have houtn : outs.Nodup := (List.nodup_append.mp hao).2.1
      have hlab : t.labelsOf a = lsIn := by simp [Valued.labelsOf, Valued.nd, ha, Node.labels]
      refine ⟨ls, a, lsIn, axes, ins, outs, hroot, ha, fun l hl hb => ?_, fun ext hc => ?_⟩
      · have hnot : l ∉ axes := fun hx => by
          have := hsort l (List.mem_append_left _ hx)
          rw [regroupable, hb] at this
          contradiction
        rcases hcov l hl with hx | hl'
        · exact absurd hx hnot
        · exact ⟨hl', hnot⟩
      -- an output coordinate in its box reads in the input's box
      have total : ∀ c : Coord, (∀ l ∈ ls, c l < ext l) →
          t.pull ext t.term.root a axes (.radix ins outs) c =
            some (c.put axes (digits ext axes (flat ext outs (outs.map c)))) := by
        intro c hb
        have hw : Within ext axes (digits ext axes (flat ext outs (outs.map c))) :=
          digits_within ext (hc ▸ flat_lt ext (within_map ext fun l ho => hb l (hout l ho).1))
        simp only [Valued.pull, Action.index, Action.reads, hlab, Option.bind_some, ite_eq_left_iff]
        refine fun hne => absurd ?_ hne
        simp only [List.all_eq_true, decide_eq_true_eq]
        intro l hl
        by_cases hx : l ∈ axes
        · exact within_get ext hw haxn l hx
        · rw [put_not_mem _ _ hx]
          rcases hcov l hl with h | h
          · exact absurd h hx
          · exact hb l h
      refine ⟨fun c hb => ⟨_, total c hb, fun l hx => put_not_mem _ _ hx⟩, fun x hx => ?_, ?_⟩
      · -- every input entry: the output coordinate of its row-major index
        have hwx := within_map ext fun l hl => hx l (hax l hl)
        have hn : flat ext axes (axes.map x) < entries ext outs := hc ▸ flat_lt ext hwx
        let c := x.put outs (digits ext outs (flat ext axes (axes.map x)))
        have hcd : outs.map c = digits ext outs (flat ext axes (axes.map x)) :=
          put_map x houtn (digits_length ext _ _)
        have hcb : ∀ l ∈ ls, c l < ext l := by
          intro l hl
          by_cases ho : l ∈ outs
          · exact within_get ext (digits_within ext hn) houtn l ho
          · show x.put outs _ l < ext l
            rw [put_not_mem _ _ ho]
            rcases hcopy l hl with h | h
            · exact absurd h ho
            · exact hx l h.1
        refine ⟨c, hcb, _, total c hcb, fun l hl => ?_⟩
        rw [hcd, flat_digits_lt ext hn, digits_flat ext hwx]
        by_cases hx' : l ∈ axes
        · exact put_get c x haxn hx'
        · rw [put_not_mem _ _ hx']
          show x.put outs _ l = x l
          exact put_not_mem _ _ fun ho => (hout l ho).2 hl
      · -- at one only: the radix's digits fix the output's, the copied labels their own
        intro c₁ c₂ p₁ p₂ hb₁ hb₂ h₁ h₂ heq l hl
        rw [total c₁ hb₁, Option.some.injEq] at h₁
        rw [total c₂ hb₂, Option.some.injEq] at h₂
        subst h₁ h₂
        rcases hcopy l hl with ho | ⟨hin, hx⟩
        · have hd : ∀ (c : Coord), (∀ l ∈ ls, c l < ext l) →
              axes.map (c.put axes (digits ext axes (flat ext outs (outs.map c)))) =
                digits ext axes (flat ext outs (outs.map c)) :=
            fun c _ => put_map c haxn (digits_length ext _ _)
          have hm : digits ext axes (flat ext outs (outs.map c₁)) = digits ext axes (flat ext outs (outs.map c₂)) := by
            rw [← hd c₁ hb₁, ← hd c₂ hb₂]
            exact List.map_inj_left.mpr fun l hl => heq l (hax l hl)
          have hlt : ∀ (c : Coord), (∀ l ∈ ls, c l < ext l) → flat ext outs (outs.map c) < entries ext axes :=
            fun c hb => hc ▸ flat_lt ext (within_map ext fun l ho => hb l (hout l ho).1)
          have hf := congrArg (flat ext axes) hm
          rw [flat_digits_lt ext (hlt c₁ hb₁), flat_digits_lt ext (hlt c₂ hb₂)] at hf
          have hmap := congrArg (digits ext outs) hf
          rw [digits_flat ext (within_map ext fun l ho => hb₁ l (hout l ho).1),
            digits_flat ext (within_map ext fun l ho => hb₂ l (hout l ho).1)] at hmap
          exact List.map_inj_left.mp hmap l ho
        · have := heq l hin
          rwa [put_not_mem _ _ hx, put_not_mem _ _ hx] at this
    · simp at h
  · simp at h

end Covering

end TensorEngine.Core.Term

#print axioms TensorEngine.Core.Term.Covering.fold_sound
#print axioms TensorEngine.Core.Term.flat_unit
#print axioms TensorEngine.Core.Term.pick_unit
