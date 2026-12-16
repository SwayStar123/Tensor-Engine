/- A carried input is read at every output feature label along the read model's arcs; a copy or a single-source move
   reads the operand's coordinate from the node's own coordinate alone (`Action.Read`). -/
import TensorEngine.Core.Carried
import TensorEngine.Proofs.Core.Term

namespace TensorEngine.Core.Term.Carried

variable {t : Term} {i : Nat}

/-- Node `n`'s label `l` is read from a feature label of input `i` along arcs of `Term.arcs` keeping it (`keeps`),
    recurrence outputs and slot bindings; a shape read reads no value. -/
inductive Reads (t : Term) (i : Nat) : Nat → Nat → Prop
  | input {n l} : hit t i n l = true → Reads t i n l
  | arc {n l m} {e : Arc} : (∀ ls a, node t n ≠ .shape ls a) →
      (∀ ls a s at_ nx out, node t n ≠ .recur ls a s at_ nx out) → (∀ ls, node t n ≠ .slot ls) → e ∈ arcs t (node t n) → m ∈ (node t e.arg).labels →
      keeps (e.action m) l m = true → Reads t i e.arg m → Reads t i n l
  | out {n l ls a s at_ nx out} : node t n = .recur ls a s at_ nx out → Reads t i out l → Reads t i n l
  | slot {n l a m ls} : node t n = .slot ls → (a, m) ∈ slotEdges t n l → Reads t i a m → Reads t i n l

theorem next_reads {n l a m : Nat} (he : (a, m) ∈ next t n l) (h : Reads t i a m) : Reads t i n l := by
  unfold next at he
  split at he
  · simp at he
  · rename_i ls args s at_ nx out hn
    simp only [List.mem_singleton, Prod.mk.injEq] at he
    obtain ⟨rfl, rfl⟩ := he
    exact .out hn h
  · rename_i ls hn
    exact .slot hn he h
  · rename_i nd hs hr hsl
    obtain ⟨e, hea, hm⟩ := List.mem_flatMap.mp he
    obtain ⟨m', hm', heq⟩ := List.mem_map.mp hm
    simp only [Prod.mk.injEq] at heq
    obtain ⟨rfl, rfl⟩ := heq
    obtain ⟨hml, hk⟩ := List.mem_filter.mp hm'
    exact .arc (fun ls a h' => hs ls a h') (fun ls a s at_ nx out h' => hr ls a s at_ nx out h')
      (fun ls h' => hsl ls h') hea hml hk h

/-- A carried input: the output has a feature label, and each is read from the input (`Reads`). -/
theorem carried_sound {y : Dims} (h : carried t y i = some true) : y ≠ [] ∧ ∀ d ∈ y, Reads t i t.root d.2 := by
  have search_sound : ∀ fuel todo seen (goal : Prop), (∀ s ∈ todo, Reads t i s.1 s.2 → goal) →
      search t i fuel todo seen = some true → goal := by
    intro fuel
    induction fuel with
    | zero => intro todo seen goal _ ok; cases todo <;> simp [search] at ok
    | succ fuel ih =>
      intro todo seen goal inv ok
      match todo with
      | [] => simp [search] at ok
      | (n, l) :: rest =>
        have back : Reads t i n l → goal := inv (n, l) (by simp)
        have tail : ∀ s ∈ rest, Reads t i s.1 s.2 → goal := fun s hs => inv s (List.mem_cons_of_mem _ hs)
        simp only [search] at ok
        split at ok
        · exact ih rest seen goal tail ok
        · split at ok
          · rename_i hh
            exact back (.input hh)
          · refine ih _ _ goal (fun s hs' => ?_) ok
            rcases List.mem_append.mp hs' with he | hr
            · exact fun hc => back (next_reads he hc)
            · exact tail s hr
  suffices aux : ∀ (ys : List (String × Nat)) (acc : Option Bool),
      ys.foldl (fun acc (d : String × Nat) => do
        let ok ← acc
        if !ok then return false
        search t i (fuel t) [(t.root, d.2)] []) acc = some true →
      acc = some true ∧ ∀ d ∈ ys, Reads t i t.root d.2 by
    obtain ⟨h0, hall⟩ := aux y _ h
    refine ⟨fun hy => by simp [hy] at h0, hall⟩
  intro ys
  induction ys with
  | nil => intro acc h; exact ⟨h, by simp⟩
  | cons d ds ih =>
    intro acc h
    obtain ⟨hstep, hds⟩ := ih _ h
    cases acc with
    | none => simp at hstep
    | some b =>
      cases b with
      | false => simp at hstep
      | true =>
        refine ⟨rfl, ?_⟩
        intro d' hd'
        rcases List.mem_cons.mp hd' with rfl | hd'
        · simp only [bind, Option.bind, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hstep
          exact search_sound _ _ _ _ (by simp) hstep
        · exact hds d' hd'

/-- A kept label read by a copy or a single-source move: the operand coordinate it reads depends on the node's
    coordinate at `l` alone. -/
theorem keeps_reads_own {act : Action} {l m : Nat} (hk : keeps act l m = true)
    (hr : ∀ outs ins, act ≠ .radix ins outs) (ha : ∀ w tap fs, act ≠ .affine w tap fs)
    (b : Build) {y y' z : Coord} (hy : y l = y' l) : act.Read b m y z ↔ act.Read b m y' z := by
  cases act with
  | copy =>
    simp only [keeps, beq_iff_eq] at hk
    subst hk
    simp [Action.Read, hy]
  | radix ins outs => exact absurd rfl (hr outs ins)
  | affine w tap fs => exact absurd rfl (ha w tap fs)
  | roll out s tile =>
    simp only [keeps, Action.source, beq_iff_eq] at hk
    subst hk
    simp [Action.Read, hy]
  | slice out a c s =>
    simp only [keeps, Action.source, beq_iff_eq] at hk
    subst hk
    simp [Action.Read, hy]
  | gather out ids =>
    simp only [keeps, Action.source, beq_iff_eq] at hk
    subst hk
    simp [Action.Read, hy]
  | part out k axes =>
    simp only [keeps, Action.source, beq_iff_eq] at hk
    subst hk
    simp [Action.Read, hy]
  | _ => simp [keeps] at hk

end TensorEngine.Core.Term.Carried
