/- Soundness of the executable desiderata-pruning checker. -/
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Data.Rat.BigOperators
import TensorEngine.Proofs.Solver.Check

namespace TensorEngine.Solver

/-! ### Linear forms -/

lemma evalR_nil (x : ℕ → ℝ) : evalR [] x = 0 := rfl

lemma evalR_cons (e : ℕ × ℚ) (f : Form) (x : ℕ → ℝ) :
    evalR (e :: f) x = (e.2 : ℝ) * x e.1 + evalR f x := by
  simp [evalR]

lemma evalR_append (f g : Form) (x : ℕ → ℝ) : evalR (f ++ g) x = evalR f x + evalR g x := by
  simp [evalR]

lemma evalR_cast (f : Form) (q : ℕ → ℚ) : evalR f (fun i => (q i : ℝ)) = ((eval f q : ℚ) : ℝ) := by
  induction f with
  | nil => simp [evalR, eval]
  | cons e f ih =>
    rw [evalR_cons, ih]
    simp [eval]

lemma evalR_addTerm (e : ℕ × ℚ) (f : Form) (x : ℕ → ℝ) :
    evalR (addTerm e f) x = (e.2 : ℝ) * x e.1 + evalR f x := by
  induction f with
  | nil => simp [addTerm, evalR]
  | cons d f ih =>
    rw [addTerm]
    split_ifs with h
    · rw [evalR_cons, evalR_cons, h]
      push_cast
      ring
    · rw [evalR_cons, evalR_cons, ih]
      ring

lemma evalR_normalize (f : Form) (x : ℕ → ℝ) : evalR (normalize f) x = evalR f x := by
  induction f with
  | nil => rfl
  | cons e f ih =>
    rw [normalize, List.foldr_cons, evalR_addTerm, ← normalize, ih, evalR_cons]

lemma evalR_filter_ne_zero (f : Form) (x : ℕ → ℝ) :
    evalR (f.filter fun e => e.2 != 0) x = evalR f x := by
  induction f with
  | nil => rfl
  | cons e f ih =>
    simp only [List.filter_cons]
    split <;> simp_all [evalR]

lemma evalR_clean (f : Form) (x : ℕ → ℝ) : evalR (clean f) x = evalR f x := by
  rw [clean, evalR_filter_ne_zero, evalR_normalize]

lemma evalR_scale (y : ℚ) (f : Form) (x : ℕ → ℝ) :
    evalR (f.map fun e => (e.1, y * e.2)) x = (y : ℝ) * evalR f x := by
  induction f with
  | nil => simp [evalR]
  | cons e f ih =>
    rw [List.map_cons, evalR_cons, ih, evalR_cons]
    push_cast
    ring

/-- A form whose coefficients vanish off `fixed` takes the same value at points that agree on `fixed`. -/
lemma evalR_fixed (f : Form) (fixed : List ℕ) (x : ℕ → ℝ) (q : ℕ → ℚ)
    (hf : ∀ e ∈ f, e.1 ∈ fixed ∨ e.2 = 0) (hx : ∀ j ∈ fixed, x j = q j) :
    evalR f x = ((eval f q : ℚ) : ℝ) := by
  induction f with
  | nil => simp [evalR, eval]
  | cons e f ih =>
    rw [evalR_cons, ih (fun d hd => hf d (List.mem_cons_of_mem e hd))]
    simp only [eval, List.map_cons, List.sum_cons]
    push_cast
    rcases hf e List.mem_cons_self with h | h
    · rw [hx _ h]
    · simp [h]

/-! ### Weak duality -/

lemma row_valid (rows : List Row) (x : ℕ → ℝ) (hx : Feasible rows x) (r : ℕ) :
    evalR (row rows r).form x ≤ ((row rows r).bound : ℝ) := by
  unfold row
  rw [List.getD_eq_getElem?_getD]
  cases h : rows[r]? with
  | none => simp [evalR]
  | some a => exact hx a (List.mem_of_getElem? h)

lemma combine_le (rows : List Row) (x : ℕ → ℝ) (hx : Feasible rows x) (dual : List (ℕ × ℚ))
    (hy : ∀ d ∈ dual, 0 ≤ d.2) : evalR (combine rows dual) x ≤ ((dualBound rows dual : ℚ) : ℝ) := by
  induction dual with
  | nil => simp [combine, dualBound, evalR]
  | cons d dual ih =>
    have hd : (0 : ℝ) ≤ (d.2 : ℝ) := by exact_mod_cast hy d List.mem_cons_self
    have hrest := ih (fun d' hd' => hy d' (List.mem_cons_of_mem d hd'))
    have hrow := mul_le_mul_of_nonneg_left (row_valid rows x hx d.1) hd
    simp only [combine, List.flatMap_cons] at hrest ⊢
    rw [evalR_append, evalR_scale]
    simp only [dualBound, List.map_cons, List.sum_cons] at hrest ⊢
    push_cast at hrest ⊢
    linarith

/-- A checked decomposition derives its target from the paired LP rows and its optional source. -/
lemma implicationOk_sound (rows : List Row) (source : Option Row) (target : Row)
    (dual : List (Nat × Rat)) (h : implicationOk rows source target dual = true)
    (x : ℕ → ℝ) (hx : Feasible rows x)
    (hs : ∀ (r : Row), r ∈ source → evalR r.form x ≤ (r.bound : ℝ)) :
    evalR target.form x ≤ (target.bound : ℝ) := by
  simp only [implicationOk, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, List.isEmpty_iff] at h
  obtain ⟨⟨hy, hform⟩, hbound⟩ := h
  have hassumptions : Feasible (rows ++ source.toList) x := by
    intro r hr
    simp only [List.mem_append, Option.mem_toList] at hr
    exact hr.elim (hx r) (hs r)
  have hc := combine_le (rows ++ source.toList) x hassumptions dual hy
  have hzero := congrArg (fun f => evalR f x) hform
  simp only [evalR_clean, evalR_append, evalR_scale, evalR_nil] at hzero
  push_cast at hzero
  exact (le_of_eq (by linarith)).trans (hc.trans (by exact_mod_cast hbound))

lemma exists_mem_eraseIdx_iff {α : Type} (p : α → Prop) (d : List α) (source target : Nat)
    (sourceValue targetValue : α) (hs : d[source]? = some sourceValue)
    (ht : d[target]? = some targetValue) (hne : source ≠ target)
    (himp : p sourceValue → p targetValue) :
    (∃ r ∈ d, p r) ↔ ∃ r ∈ d.eraseIdx source, p r := by
  rw [List.getElem?_eq_some_iff] at hs ht
  obtain ⟨hsource, hs⟩ := hs
  obtain ⟨htarget, ht⟩ := ht
  constructor
  · rintro ⟨r, hr, hpr⟩
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hr
    by_cases his : i = source
    · subst i
      refine ⟨targetValue, List.mem_eraseIdx_iff_getElem.mpr ⟨target, htarget, hne.symm, ht⟩, ?_⟩
      apply himp
      simpa [hs] using hpr
    · exact ⟨d[i], List.mem_eraseIdx_iff_getElem.mpr ⟨i, hi, his, rfl⟩, hpr⟩
  · rintro ⟨r, hr, hpr⟩
    obtain ⟨i, hi, _, rfl⟩ := List.mem_eraseIdx_iff_getElem.mp hr
    exact ⟨d[i], List.getElem_mem hi, hpr⟩

lemma forall_mem_set_iff {α : Type} (p : α → Prop) (state : List α) (position : Nat)
    (before after : α) (hget : state[position]? = some before) (heq : p before ↔ p after) :
    (∀ d ∈ state, p d) ↔ ∀ d ∈ state.set position after, p d := by
  rw [List.getElem?_eq_some_iff] at hget
  obtain ⟨hposition, hget⟩ := hget
  constructor
  · intro hall d hd
    rcases List.mem_or_eq_of_mem_set hd with hd | rfl
    · exact hall d hd
    · exact heq.mp (hget ▸ hall state[position] (List.getElem_mem hposition))
  · intro hall d hd
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hd
    by_cases hip : i = position
    · subst i
      rw [hget]
      exact heq.mpr (hall after (List.mem_set hposition after))
    · have hsi : i < (state.set position after).length := by simpa using hi
      have hset : (state.set position after)[i] = state[i] := by
        simp [List.getElem_set hsi, Ne.symm hip]
      rw [← hset]
      exact hall (state.set position after)[i] (List.getElem_mem hsi)

lemma forall_mem_eraseIdx_iff {α : Type} (p : α → Prop) (state : List α) (position : Nat)
    (removed : α) (hget : state[position]? = some removed) (hremoved : p removed) :
    (∀ d ∈ state, p d) ↔ ∀ d ∈ state.eraseIdx position, p d := by
  rw [List.getElem?_eq_some_iff] at hget
  obtain ⟨hposition, hget⟩ := hget
  constructor
  · intro hall d hd
    obtain ⟨i, hi, _, rfl⟩ := List.mem_eraseIdx_iff_getElem.mp hd
    exact hall state[i] (List.getElem_mem hi)
  · intro hall d hd
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hd
    by_cases hip : i = position
    · subst i
      simpa [hget] using hremoved
    · exact hall state[i] (List.mem_eraseIdx_iff_getElem.mpr ⟨i, hi, hip, rfl⟩)

lemma forall_mem_eraseIdx_of_implied {α : Type} (p : α → Prop) (state : List α)
    (position source : Nat) (removed premise : α) (hremoved : state[position]? = some removed)
    (hpremise : state[source]? = some premise) (hne : position ≠ source) (himp : p premise → p removed) :
    (∀ d ∈ state, p d) ↔ ∀ d ∈ state.eraseIdx position, p d := by
  rw [List.getElem?_eq_some_iff] at hremoved hpremise
  obtain ⟨hposition, hremoved⟩ := hremoved
  obtain ⟨hsource, hpremise⟩ := hpremise
  constructor
  · intro hall d hd
    obtain ⟨i, hi, _, rfl⟩ := List.mem_eraseIdx_iff_getElem.mp hd
    exact hall state[i] (List.getElem_mem hi)
  · intro hall d hd
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hd
    by_cases hip : i = position
    · subst i
      rw [hremoved]
      apply himp
      rw [← hpremise]
      exact hall state[source] (List.mem_eraseIdx_iff_getElem.mpr ⟨source, hsource, hne.symm, rfl⟩)
    · exact hall state[i] (List.mem_eraseIdx_iff_getElem.mpr ⟨i, hi, hip, rfl⟩)

lemma pruningStep_sound (rows : List Row) (before after : List PruningDesideratum) (step : PruningStep)
    (hstep : pruningStep rows before step = some after) :
    PruningEquivalent rows before after := by
  intro x
  cases step with
  | duplicate position remove keep =>
      simp [pruningStep] at hstep
      cases hd : before[position]? with
      | none => simp [hd] at hstep
      | some d =>
        cases hr : d[remove]? with
        | none => simp [hd, hr] at hstep
        | some removed =>
          cases hk : d[keep]? with
          | none => simp [hd, hr, hk] at hstep
          | some kept =>
            simp [hd, hr, hk] at hstep
            obtain ⟨hne, heq, rfl⟩ := hstep
            unfold PruningFeasible
            apply and_congr_right
            intro _
            rw [forall_mem_set_iff _ _ _ d (d.eraseIdx remove) hd]
            apply exists_mem_eraseIdx_iff _ d remove keep removed kept hr hk hne.1
            intro h
            simpa [hne.2] using h
  | alternative position source target dual =>
      simp [pruningStep] at hstep
      cases hd : before[position]? with
      | none => simp [hd] at hstep
      | some d =>
        cases hs : d[source]? with
        | none => simp [hd, hs] at hstep
        | some sourceRow =>
          cases ht : d[target]? with
          | none => simp [hd, hs, ht] at hstep
          | some targetRow =>
            simp [hd, hs, ht] at hstep
            obtain ⟨hne, hok, rfl⟩ := hstep
            unfold PruningFeasible
            apply and_congr_right
            intro hx
            rw [forall_mem_set_iff _ _ _ d (d.eraseIdx source) hd]
            apply exists_mem_eraseIdx_iff _ d source target sourceRow targetRow hs ht hne.1
            intro hsource
            exact implicationOk_sound rows (some sourceRow) targetRow dual hne.2 x hx
              (by intro r hr; rw [Option.mem_some_iff] at hr; subst r; exact hsource)
  | always position target dual =>
      simp [pruningStep] at hstep
      cases hd : before[position]? with
      | none => simp [hd] at hstep
      | some d =>
        cases ht : d[target]? with
        | none => simp [hd, ht] at hstep
        | some targetRow =>
          simp [hd, ht] at hstep
          obtain ⟨hok, rfl⟩ := hstep
          unfold PruningFeasible
          apply and_congr_right
          intro hx
          apply forall_mem_eraseIdx_iff _ before position d hd
          exact ⟨targetRow, List.mem_of_getElem? ht,
            implicationOk_sound rows none targetRow dual hok x hx (by simp)⟩
  | desideratum position source targets duals =>
      simp [pruningStep] at hstep
      cases hr : before[position]? with
      | none => simp [hr] at hstep
      | some removed =>
        cases hp : before[source]? with
        | none => simp [hr, hp] at hstep
        | some premise =>
          simp [hr, hp] at hstep
          obtain ⟨hshape, rfl⟩ := hstep
          unfold PruningFeasible
          apply and_congr_right
          intro hx
          apply forall_mem_eraseIdx_of_implied _ before position source removed premise hr hp hshape.1.1.1
          rintro ⟨sourceRow, hsourceMem, hsourceHolds⟩
          obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hsourceMem
          have hti : i < targets.length := by omega
          have hdi : i < duals.length := by omega
          have hchecked := hshape.2 i hi
          simp [List.getElem?_eq_getElem hi, List.getElem?_eq_getElem hti,
            List.getElem?_eq_getElem hdi] at hchecked
          cases ht : removed[targets[i]]? with
          | none => simp [ht] at hchecked
          | some targetRow =>
            refine ⟨targetRow, List.mem_of_getElem? ht, ?_⟩
            exact implicationOk_sound rows (some premise[i]) targetRow duals[i] (by simpa [ht] using hchecked)
              x hx (by intro r hr; rw [Option.mem_some_iff] at hr; subst r; simpa using hsourceHolds)

lemma pruningReplay_sound (rows : List Row) (before after : List PruningDesideratum)
    (steps : List PruningStep) (h : pruningReplay rows before steps = some after) :
    PruningEquivalent rows before after := by
  induction steps generalizing before with
  | nil => simp [pruningReplay] at h; subst after; simp [PruningEquivalent]
  | cons step rest ih =>
      simp only [pruningReplay] at h
      cases hs : pruningStep rows before step with
      | none => simp [hs] at h
      | some next =>
          simp [hs] at h
          exact fun x => (pruningStep_sound rows before next step hs x).trans (ih next h x)

/-- An accepted pruning certificate preserves the feasible union denoted by its complete before/after states. -/
theorem pruningCheck_sound (baseRows : List Row) (lp : Certificate) (trace : PruningTrace)
    (h : pruningCheck baseRows lp trace = true) :
    PruningEquivalent baseRows trace.before trace.after := by
  simp only [pruningCheck, Bool.and_eq_true, decide_eq_true_eq] at h
  exact pruningReplay_sound _ _ _ _ h.2


end TensorEngine.Solver
