/- `index.table`'s soundness: a certified index-only term has the output's distinct labels, and its value
   (`Core/TermEval`'s `eval`, over ℝ) at every output entry is the operand entry the table names, at every input: the
   term is torch's index op on the encoding's table, for all values. The table itself is torch's (the declared
   membership bit, `aten_lowering.INDEX`). -/
import TensorEngine.Core.IndexTable
import TensorEngine.Proofs.Core.TermEval

namespace TensorEngine.Core.IndexTable

open TensorEngine.Core.Term

/-- The value a `source` reply reads: its input node's operand at the coordinate, a zero for none. -/
noncomputable def read (t : Valued) (env : Env ℝ) : Option (Nat × Coord) → ℝ
  | some (m, c) => match t.nd m with
    | .input i ls => env.input i (ls.map c)
    | _ => 0
  | none => 0

/-- The table entry's value: operand `i` at row-major offset `off`, in its labels' order. -/
noncomputable def gather (env : Env ℝ) (ins : List Axes) : Option (Nat × Nat) → ℝ
  | some (i, off) => env.input i ((labelsOf (ins.getD i [])).map
      (coordOf (ins.getD i []) (unflat (sizes (ins.getD i [])) off)))
  | none => 0

lemma indexOnly_node {t : Valued} (h : indexOnly t) {n : Nat} (hn : n < t.term.nodes.size) :
    (∃ i ls, t.nd n = .input i ls) ∨ ∃ ls e, t.nd n = .move ls [e] := by
  simp only [indexOnly, List.all_eq_true, List.mem_range] at h
  have := h n hn
  split at this
  · next i ls heq => exact .inl ⟨i, ls, heq⟩
  · next ls e heq => exact .inr ⟨ls, e, heq⟩
  · exact absurd this (by simp)

/-- A node of an index-only term reads, at every coordinate, what its `source` names. -/
lemma v_source {t : Valued} (ht : t.evaluable) (hi : indexOnly t) (env : Env ℝ) :
    ∀ n < t.term.nodes.size, ∀ fuel, n < fuel → ∀ c, t.v env n c = read t env (source t env.ext fuel n c) := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro hn fuel hf c
    obtain ⟨fuel, rfl⟩ : ∃ k, fuel = k + 1 := ⟨fuel - 1, by omega⟩
    rw [t.v_fix ht env hn]
    rcases indexOnly_node hi hn with ⟨i, ls, hnd⟩ | ⟨ls, ⟨a, axes, act⟩, hnd⟩
    · simp [Valued.step, source, hnd, read]
    · have ha : a < n := (t.evaluable_node ht hn).2.1 a (by simp [hnd, Node.operands])
      simp only [Valued.step, source, hnd, readAt]
      cases hp : t.pull env.ext n a axes act c with
      | none => simp [read]
      | some p => exact ih a ha (by omega) fuel (by omega) p

theorem check_sound {t : Valued} {ext : List Nat} {out : Axes} {ins : List Axes} {table : List (Option (Nat × Nat))}
    (h : check t (fun l => ext.getD l 0) out ins table = true) (env : Env ℝ) (hext : env.ext = fun l => ext.getD l 0) :
    (labelsOf out).Nodup ∧ (t.labelsOf t.term.root).Perm (labelsOf out) ∧ fits env.ext out = true ∧
      table.length = count out ∧
      ∀ o < table.length, t.eval env (coordOf out (unflat (sizes out) o)) = gather env ins (table.getD o none) := by
  simp only [check, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range, decide_eq_true_eq,
    List.isPerm_iff] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨ht, hi⟩, hnd⟩, hperm⟩, hout⟩, -⟩, hlen⟩, hall⟩ := h
  refine ⟨hnd, hperm, hext ▸ hout, hlen, fun o ho => ?_⟩
  have hroot : t.term.root < t.term.nodes.size := by
    simp only [Valued.evaluable, Bool.and_eq_true, beq_iff_eq] at ht
    omega
  have hv := v_source ht hi env t.term.root hroot (t.term.root + 1) (by omega) (coordOf out (unflat (sizes out) o))
  change t.v env t.term.root _ = _
  rw [hv, hext]
  have he := hall o ho
  simp only [entryOk] at he
  revert he
  generalize source t _ (t.term.root + 1) t.term.root _ = s
  generalize table.getD o none = e
  rcases s with _ | ⟨m, c⟩ <;> rcases e with _ | ⟨i, off⟩
  · simp [read, gather]
  · simp
  · simp
  · simp only [read, gather]
    split
    · next j ls heq =>
      simp only [Bool.and_eq_true, beq_iff_eq]
      rintro ⟨⟨rfl, rfl⟩, hmap⟩
      simp only [heq, hmap]
    · simp

end TensorEngine.Core.IndexTable
