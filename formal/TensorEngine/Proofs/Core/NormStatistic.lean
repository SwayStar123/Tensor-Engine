/- The norm group the core reads off an op's bound valued term (`Core/NormStatistic.lean`): decided entries are the
   count each of the term's summations (every one a `red` sum or mean over the same labels) reduces at the traced
   sizes, the divisor of a mean statistic (`Valued.count`, `TermEval`'s `red` value); an undeclared group's dims are
   all fixed. -/
import TensorEngine.Core.NormStatistic

namespace TensorEngine.Core.NormStatistic

open Term

theorem over_spec {t : Valued} {ls : List Nat} (h : over t = some ls) :
    ∃ v, reductions t ≠ [] ∧ (ls, v) ∈ reductions t ∧ oneGroup t ls = true := by
  simp only [over, Option.bind_eq_some_iff] at h
  obtain ⟨⟨ls0, v0⟩, hd, h⟩ := h
  dsimp only at h
  split at h
  · rename_i hc
    cases h
    exact ⟨v0, fun e => by simp [e] at hd, List.mem_of_mem_head? hd, hc⟩
  · simp at h

/-- Decided entries: every reduction of the term reduces a permutation of the labels `ls`, by a sum or a mean of one
    group, each a feature label on a fixed dim with a traced size, and the entries are their count at those sizes. -/
theorem entries_sound {t : Valued} (h : entries t ≠ 0) :
    ∃ ls, over t = some ls ∧ otherSums t = false ∧
      (∀ o v, (o, v) ∈ reductions t → o.Perm ls ∧ (v == some (.how .sum) || v == some (.how .mean)) = true) ∧
      (∀ l ∈ ls, ((labelOf t.term l).sort == .feature) = true ∧ (labelOf t.term l).scale = 1 ∧ 0 < size t l) ∧
      entries t = Valued.count (size t) ls := by
  unfold entries at h ⊢
  split at h
  · rename_i ls hls
    split at h
    · rename_i hk
      have hk0 := hk
      obtain ⟨-, -, -, hg⟩ := over_spec hls
      simp only [oneGroup, known, Bool.and_eq_true, Bool.not_eq_true', List.all_eq_true, beq_iff_eq] at hg hk
      refine ⟨ls, hls, hg.1.1, fun o v hm => ?_, fun l hl => ⟨(hg.2 l hl).1, (hk l hl).1,
        by simpa using (hk l hl).2⟩, ?_⟩
      · have hov := hg.1.2 (o, v) hm
        simp only [Bool.and_eq_true] at hov
        exact ⟨List.isPerm_iff.mp hov.1, hov.2⟩
      · simp [hls, hk0]
    · exact absurd rfl h
  · exact absurd rfl h

/-- An undeclared group: its statistic reduces one group of labels (`over`), every dim fixed, one without a traced
    size. -/
theorem undeclared_sound {t : Valued} (h : undeclared t = true) :
    ∃ ls, over t = some ls ∧ (∀ l ∈ ls, (labelOf t.term l).scale = 1) ∧ ∃ l ∈ ls, size t l = 0 := by
  unfold undeclared at h
  split at h
  · rename_i ls hls
    simp only [Bool.and_eq_true, List.all_eq_true, List.any_eq_true, beq_iff_eq] at h
    exact ⟨ls, hls, h.1, h.2⟩
  · simp at h

-- Plants: a mean over one fixed dim of traced size 2 has two entries, of size 1 one, of no traced size none (and is
-- undeclared); a grouped reduction (no `Val.how`, `reads._value`) or a contraction summing a label gives none.
private def plantLabel (base : Nat) : Label := { sort := .feature, base, scale := 1, extent := .dim "f" }
private def plantMean (base : Nat) (v : Val) (extra : List Node := []) : Valued :=
  ⟨⟨#[plantLabel base], #[.input 0 [0], .red [] [0] 0 true] ++ extra.toArray, 1, []⟩, #[.none, v, .none]⟩
#guard entries (plantMean 2 (.how .mean)) == 2 && entries (plantMean 1 (.how .mean)) == 1
#guard entries (plantMean 0 (.how .mean)) == 0 && undeclared (plantMean 0 (.how .mean))
#guard entries (plantMean 2 .none) == 0
#guard entries (plantMean 2 (.how .mean) [.ein [] [0]]) == 0

end TensorEngine.Core.NormStatistic
