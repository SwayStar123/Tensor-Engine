/- The part of `Proofs/RuleCheck/Scale.lean` with the results about the rule model's records and helpers. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import TensorEngine.Proofs.RuleCheck.Scale
import TensorEngine.Rules.Gains

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp

variable (A : Finset String) (r : String → ℝ)

section termValue

variable {A r}

end termValue

section bounds

variable {A r}

end bounds

section claims

variable {A r}

end claims

section present

variable {A r}

end present

section counts

variable {A r}

end counts

section maxterm

variable {A r}

end maxterm

section prune

theorem pruneBelow_iff (a b : Exp) :
    pruneBelow a b = true ↔ (∀ x, get a x ≤ get b x) ∧ ∀ x, x.startsWith "$" = true → get a x = get b x := by
  have hle : Exp.one.le (b.sub a) = true ↔ ∀ x, get a x ≤ get b x := by
    rw [le_true_iff]
    simp [sub_nonneg]
  have hgap : a.knownGap b = true ↔ ∀ x, x.startsWith "$" = true → get a x = get b x := by
    unfold Exp.knownGap Exp.sub Exp.combine Exp.build
    simp only [List.all_eq_true, List.mem_filterMap, mem_sortAxes, Bool.or_eq_true, beq_iff_eq, Bool.not_eq_true']
    constructor
    · intro h x hx
      by_contra hne
      have hmem : x ∈ b.axes ++ a.axes := by
        by_contra hn
        simp only [List.mem_append, not_or] at hn
        exact hne (by rw [get_eq_zero_of_not_mem a x hn.2, get_eq_zero_of_not_mem b x hn.1])
      have := h (x, get b x - get a x) ⟨x, ⟨hmem, by simp [sub_eq_zero, Ne.symm hne]⟩, by simp [sub_eq_zero, Ne.symm hne]⟩
      simp only [sub_eq_zero, hx] at this
      rcases this with h | h <;> simp_all
    · rintro h ⟨k, q⟩ ⟨x, ⟨hx, hne⟩, hq⟩
      split_ifs at hne hq with hz
      · simp at hne
      · simp only [Option.some.injEq, Prod.mk.injEq] at hq
        obtain ⟨rfl, rfl⟩ := hq
        by_cases hs : k.startsWith "$" = true
        · have := h k hs
          simp [this] at hz
        · simp_all
  simp only [pruneBelow, Bool.and_eq_true, hle, hgap, and_comm]

theorem mem_prune_of_kept (ts : List Exp) (j : Nat) (hj : j < ts.length)
    (hkeep : ∀ k (hk : k < ts.length), k ≠ j → pruneBelow ts[j] ts[k] = true →
      (k < j ∨ pruneBelow ts[k] ts[j] = false) → False) :
    ts[j] ∈ prune ts := by
  unfold prune
  rw [List.mem_filterMap]
  refine ⟨(j, ts[j]), mem_zip_range.mpr ⟨hj, rfl⟩, ?_⟩
  simp only
  rw [if_neg]
  rw [List.any_eq_true]
  rintro ⟨⟨k, u⟩, hku, hc⟩
  obtain ⟨hk, rfl⟩ := mem_zip_range.mp hku
  simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, Bool.or_eq_true, decide_eq_true_eq, Bool.not_eq_true'] at hc
  obtain ⟨⟨hne, hle⟩, hor⟩ := hc
  exact hkeep k hk hne hle hor

/-- Every term is dominated (on every axis) by a term `_prune` keeps. -/
theorem prune_dominates (ts : List Exp) (t : Exp) (ht : t ∈ ts) :
    ∃ u ∈ prune ts, ∀ x, get t x ≤ get u x := by
  classical
  -- the axes in play, and a potential that increases strictly along strict domination
  let A0 : Finset String := (ts.flatMap Exp.axes).toFinset
  let pot : Exp → ℚ := fun u => ∑ a ∈ A0, get u a
  have hstrict : ∀ u v, u ∈ ts → v ∈ ts → (∀ x, get u x ≤ get v x) → ¬ (∀ x, get v x ≤ get u x) → pot u < pot v := by
    intro u v hu hv hle hnot
    simp only [not_forall, not_le] at hnot
    obtain ⟨x, hx⟩ := hnot
    have hxA : x ∈ A0 := by
      by_contra hxA
      have hu0 : get u x = 0 := get_eq_zero_of_not_mem u x (fun h => hxA (by
        simp only [A0, List.mem_toFinset, List.mem_flatMap]; exact ⟨u, hu, h⟩))
      have hv0 : get v x = 0 := get_eq_zero_of_not_mem v x (fun h => hxA (by
        simp only [A0, List.mem_toFinset, List.mem_flatMap]; exact ⟨v, hv, h⟩))
      rw [hu0, hv0] at hx; exact lt_irrefl _ hx
    exact Finset.sum_lt_sum (fun a _ => hle a) ⟨x, hxA, hx⟩
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem ht
  let S : Finset Nat := (Finset.range ts.length).filter fun k => ∃ hk : k < ts.length, ∀ x, get ts[i] x ≤ get ts[k] x
  have hiS : i ∈ S := by simp [S, hi]
  obtain ⟨j0, hj0S, hj0max⟩ := Finset.exists_max_image S (fun k => if hk : k < ts.length then pot ts[k] else 0) ⟨i, hiS⟩
  let S' : Finset Nat := S.filter fun k => (if hk : k < ts.length then pot ts[k] else 0) =
    (if hk : j0 < ts.length then pot ts[j0] else 0)
  have hS'ne : S'.Nonempty := ⟨j0, by simp [S', hj0S]⟩
  let j := S'.min' hS'ne
  have hjS' : j ∈ S' := Finset.min'_mem _ _
  have hjS : j ∈ S := (Finset.mem_filter.mp hjS').1
  obtain ⟨hj, hdom⟩ := (Finset.mem_filter.mp hjS).2
  refine ⟨ts[j], mem_prune_of_kept ts j hj ?_, hdom⟩
  intro k hk hne hpb hor
  have hle : ∀ x, get ts[j] x ≤ get ts[k] x := ((pruneBelow_iff _ _).mp hpb).1
  have hkS : k ∈ S := by
    simp only [S, Finset.mem_filter, Finset.mem_range]
    exact ⟨hk, hk, fun x => (hdom x).trans (hle x)⟩
  have hpotj : (if hk : j < ts.length then pot ts[j] else 0) = (if hk : j0 < ts.length then pot ts[j0] else 0) :=
    (Finset.mem_filter.mp hjS').2
  have hmaxk := hj0max k hkS
  rw [dif_pos hk] at hmaxk
  rw [dif_pos hj] at hpotj
  by_cases heq : ∀ x, get ts[k] x ≤ get ts[j] x
  · rcases hor with hlt | hnot
    · -- equal terms, an earlier index: contradicts the min
      have hpk : pot ts[k] = pot ts[j] := le_antisymm (Finset.sum_le_sum fun a _ => heq a)
        (Finset.sum_le_sum fun a _ => hle a)
      have hkS' : k ∈ S' := by
        simp only [S', Finset.mem_filter]
        exact ⟨hkS, by rw [dif_pos hk, hpk, hpotj]⟩
      have := Finset.min'_le S' k hkS'
      exact absurd hlt (not_lt.mpr this)
    · rw [(pruneBelow_iff _ _).mpr ⟨heq, fun x _ => le_antisymm (heq x) (hle x)⟩] at hnot
      exact Bool.noConfusion hnot
  · have := hstrict ts[j] ts[k] (List.getElem_mem hj) (List.getElem_mem hk) hle heq
    rw [hpotj] at this
    exact absurd hmaxk (not_le.mpr this)

/-- A bound by terms carries over to terms dominating each of them. -/
theorem upperSum_of_dominated {A : Finset String} {r : String → ℝ} (hr : ∀ a, 0 ≤ r a) {q : ℝ → ℝ}
    {ts ts' : List Exp} (h : UpperSum A r q ts) (hd : ∀ t ∈ ts, ∃ u ∈ ts', ∀ x, get t x ≤ get u x) :
    UpperSum A r q ts' := by
  obtain ⟨C, hC⟩ := h
  refine ⟨max C 0 * ts.length, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hle : (ts.map fun t => N ^ (2 * val A r t)).sum ≤ ts.length * (ts'.map fun t => N ^ (2 * val A r t)).sum := by
    have : ∀ x ∈ ts.map (fun t => N ^ (2 * val A r t)), x ≤ (ts'.map fun t => N ^ (2 * val A r t)).sum := by
      intro x hx
      obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hx
      obtain ⟨u, hu, hdom⟩ := hd t ht
      calc N ^ (2 * val A r t) ≤ N ^ (2 * val A r u) :=
            Real.rpow_le_rpow_of_exponent_le hN (by linarith [val_mono A r hr hdom])
        _ ≤ _ := List.single_le_sum (fun y hy => by
            obtain ⟨w, _, rfl⟩ := List.mem_map.mp hy
            exact Real.rpow_nonneg hN0.le _) _ (List.mem_map.mpr ⟨u, hu, rfl⟩)
    simpa using List.sum_le_length_nsmul _ _ this
  have hS0 : 0 ≤ (ts.map fun t => N ^ (2 * val A r t)).sum := List.sum_nonneg fun x hx => by
    obtain ⟨u, _, rfl⟩ := List.mem_map.mp hx
    exact Real.rpow_nonneg hN0.le _
  calc q N ≤ C * (ts.map fun t => N ^ (2 * val A r t)).sum := hC N hN
    _ ≤ max C 0 * (ts.map fun t => N ^ (2 * val A r t)).sum := mul_le_mul_of_nonneg_right (le_max_left _ _) hS0
    _ ≤ max C 0 * (ts.length * (ts'.map fun t => N ^ (2 * val A r t)).sum) :=
        mul_le_mul_of_nonneg_left hle (le_max_right _ _)
    _ = max C 0 * ts.length * (ts'.map fun t => N ^ (2 * val A r t)).sum := by ring

/-- `_prune` keeps the scale: the pruned list bounds whatever the full list bounds. -/
theorem upperSum_prune {A : Finset String} {r : String → ℝ} (hr : ∀ a, 0 ≤ r a) {q : ℝ → ℝ} {ts : List Exp}
    (h : UpperSum A r q ts) : UpperSum A r q (prune ts) :=
  upperSum_of_dominated hr h (prune_dominates ts)

end prune

end TensorEngine.Rules
