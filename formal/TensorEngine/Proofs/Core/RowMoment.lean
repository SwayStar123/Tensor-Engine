/- Soundness of `bounds` (Core/RowMoment.lean), which `tensor_engine/row_moment.py` calls for each row's moment bound
   and its floored-divisor read. Proved here: every bounded row's (E m²)^½ ≤ q E m, and the attained attenuation.
   Trusted: `Laws`, the kinds' moment laws for the model's rows (the Gaussian draw and map, the odd-write sum; the
   radial law is `norm_contracts` for a normaliser), and the draws' independence behind `Independent`/`Invariant`. -/
import TensorEngine.Core.RowMoment
import TensorEngine.Proofs.Core.Dependence
import TensorEngine.Proofs.Core.RowMomentLaws

namespace TensorEngine.Core.RowMoment

open Dependence

universe u v

/-- Row `i` is a chain of radial maps of a draw or linear row whose node's inputs do not depend on its draw `p`:
    flipping `p` negates it. -/
inductive Flips (ns : List Node) (cs : List Carry) (rows : List Row) : Nat → String → Prop
  | draw {i t n p} : rows[i]? = some ⟨t, .draw⟩ → n ∈ ns → n.out = t → n.param = some p → n.draw = true →
      Independent.{u, v} ns cs n p → Flips ns cs rows i p
  | linear {i t x n p} : rows[i]? = some ⟨t, .linear x⟩ → n ∈ ns → n.out = t → n.param = some p → n.draw = true →
      Independent.{u, v} ns cs n p → Flips ns cs rows i p
  | radial {i t x p} : rows[i]? = some ⟨t, .radial x⟩ → x < i → Flips ns cs rows x p → Flips ns cs rows i p

/-- The moment laws of the row kinds for a model `M i = (E m, (E m²)^½)` of row `i` (trusted): an iid Gaussian row
    (K = 1 + 2/n ≤ 3), a fresh Gaussian map (K_y = K_x (1 + 2/n)), a star-shaped radial map (K never rises), and a
    sum whose terms but one are each odd in a draw the others are invariant to (means add, norms add with factor 3). -/
structure Laws (ns : List Node) (cs : List Carry) (zeros : List String) (rows : List Row) (M : Nat → ℝ × ℝ) :
    Prop where
  draw : ∀ i t n p, rows[i]? = some ⟨t, .draw⟩ → n ∈ ns → n.out = t → n.stream = none → n.param = some p →
    n.draw = true → n.zero = false → Independent.{u, v} ns cs n p → 0 < (M i).1 ∧ (M i).2 ≤ gauss * (M i).1
  linear : ∀ i t x tx n p, rows[i]? = some ⟨t, .linear x⟩ → tensorAt rows x = some tx → n ∈ ns → n.out = t →
    n.stream = none → tx ∈ n.ins → n.param = some p → n.draw = true → n.zero = false →
    Independent.{u, v} ns cs n p → 0 < (M x).1 → 0 < (M i).1 ∧ (M i).2 * (M x).1 ≤ gauss * (M x).2 * (M i).1
  radial : ∀ i t x tx n, rows[i]? = some ⟨t, .radial x⟩ → tensorAt rows x = some tx → n ∈ ns → n.out = t →
    n.stream = none → tx ∈ n.ins → 0 < (M x).1 → 0 < (M i).1 ∧ (M i).2 * (M x).1 ≤ (M x).2 * (M i).1
  sum : ∀ i t terms n c, rows[i]? = some ⟨t, .sum terms⟩ → n ∈ ns → n.out = t → n.stream = none →
    (∀ u ∈ terms, ∃ tu, tensorAt rows u = some tu ∧ tu ∈ n.ins) →
    (terms.filter (!isZero zeros rows ·)).Nodup → c ∈ terms.filter (!isZero zeros rows ·) →
    (∀ w ∈ terms.filter (!isZero zeros rows ·), w ≠ c → ∃ p, Flips.{u, v} ns cs rows w p ∧
      ∀ u ∈ terms.filter (!isZero zeros rows ·), u ≠ w →
        ∃ tu, tensorAt rows u = some tu ∧ Invariant.{u, v} ns cs tu p) →
    (M i).1 = ((terms.filter (!isZero zeros rows ·)).map fun u => (M u).1).sum ∧
    (M i).2 ≤ (M c).2 + 3 * (((terms.filter (!isZero zeros rows ·)).filter (· != c)).map fun u => (M u).2).sum

variable {ns : List Node} {cs : List Carry} {zeros : List String} {rows : List Row} {M : Nat → ℝ × ℝ}
variable {a : Analysis} {done : List (Option Bound)} {b : Bound} {t : String} {i : Nat} {p : String}

/-! ### The fold appends one entry per row, reading only the earlier entries -/

private theorem fold_at {β γ : Type} (g : List γ → β → γ) (l : List β) :
    (l.foldl (fun d r => d ++ [g d r]) []).length = l.length ∧ ∀ i,
      (l.foldl (fun d r => d ++ [g d r]) [])[i]? = l[i]?.map (g ((l.foldl (fun d r => d ++ [g d r]) []).take i)) := by
  induction l using List.reverseRecOn with
  | nil => simp
  | append_singleton l r ih =>
    obtain ⟨hlen, hat⟩ := ih
    simp only [List.foldl_append, List.foldl_cons, List.foldl_nil, List.length_append, hlen, List.length_singleton,
      true_and]
    intro i
    rcases lt_trichotomy i l.length with h | rfl | h
    · rw [List.getElem?_append_left (by omega), List.getElem?_append_left h, hat,
        List.take_append_of_le_length (by omega)]
    · rw [List.getElem?_append_right (by omega), List.getElem?_append_right (by omega), ← hlen,
        List.take_append_of_le_length le_rfl, List.take_length]
      simp [hlen]
    · rw [List.getElem?_eq_none (by simp; omega), List.getElem?_eq_none (by simp; omega)]
      rfl

private theorem bounds_at : (bounds ns cs zeros rows)[i]? =
    rows[i]?.map (step ns (analyse ns cs) zeros rows ((bounds ns cs zeros rows).take i)) :=
  (fold_at _ rows).2 i

private theorem bound_step (h : boundAt (bounds ns cs zeros rows) i = some b) :
    ∃ r, rows[i]? = some r ∧ step ns (analyse ns cs) zeros rows ((bounds ns cs zeros rows).take i) r = some b := by
  simp only [boundAt, bounds_at, Option.join_eq_some_iff, Option.map_eq_some_iff] at h
  exact h

private theorem bound_take {x : Nat} (h : boundAt (done.take i) x = some b) : x < i ∧ boundAt done x = some b := by
  simp only [boundAt, List.getElem?_take] at h ⊢
  split at h
  · exact ⟨by omega, h⟩
  · simp at h

/-! ### What each kind's step checked -/

private theorem step_node {k : Kind} (h : step ns a zeros rows done ⟨t, k⟩ = some b) :
    ∃ n ∈ ns, n.out = t ∧ n.stream = none ∧ ns.find? (·.out == t) = some n := by
  cases hn : ns.find? (·.out == t) with
  | none => simp [step, hn] at h
  | some n =>
    refine ⟨n, List.mem_of_find?_eq_some hn, by simpa using List.find?_some hn, ?_, rfl⟩
    cases hs : n.stream with
    | none => rfl
    | some _ => simp [step, hn, hs] at h

private theorem step_zero : step ns a zeros rows done ⟨t, .zero⟩ ≠ some b := by
  intro h
  obtain ⟨n, -, -, -, hn⟩ := step_node h
  simp [step, hn] at h

private theorem step_draw (h : step ns a zeros rows done ⟨t, .draw⟩ = some b) :
    ∃ n ∈ ns, n.out = t ∧ n.stream = none ∧ ∃ p, freshDraw a n = some p ∧ b = ⟨gauss, some p⟩ := by
  obtain ⟨n, hm, ho, hs, hn⟩ := step_node h
  simp only [step, hn, hs, Option.isSome_none, Bool.false_eq_true, ↓reduceIte, Option.bind_eq_bind,
    Option.bind_some, Option.map_eq_some_iff] at h
  obtain ⟨p, hp, rfl⟩ := h
  exact ⟨n, hm, ho, hs, p, hp, rfl⟩

private theorem step_linear {x : Nat} (h : step ns a zeros rows done ⟨t, .linear x⟩ = some b) :
    ∃ n ∈ ns, n.out = t ∧ n.stream = none ∧ ∃ bx p tx, boundAt done x = some bx ∧ freshDraw a n = some p ∧
      tensorAt rows x = some tx ∧ tx ∈ n.ins ∧ b = ⟨gauss * bx.q, some p⟩ := by
  obtain ⟨n, hm, ho, hs, hn⟩ := step_node h
  simp only [step, hn, hs, Option.isSome_none, Bool.false_eq_true, ↓reduceIte, Option.bind_eq_bind,
    Option.bind_some, Option.bind_eq_some_iff] at h
  obtain ⟨bx, hbx, p, hp, h⟩ := h
  split at h
  · rename_i hx
    obtain ⟨tx, htx, hin⟩ := (Option.any_eq_true _ _).mp hx
    cases h
    exact ⟨n, hm, ho, hs, bx, p, tx, hbx, hp, htx, List.contains_iff_mem.mp hin, rfl⟩
  · cases h

private theorem step_radial {x : Nat} (h : step ns a zeros rows done ⟨t, .radial x⟩ = some b) :
    ∃ n ∈ ns, n.out = t ∧ n.stream = none ∧ ∃ tx, boundAt done x = some b ∧ tensorAt rows x = some tx ∧
      tx ∈ n.ins := by
  obtain ⟨n, hm, ho, hs, hn⟩ := step_node h
  simp only [step, hn, hs, Option.isSome_none, Bool.false_eq_true, ↓reduceIte, Option.bind_eq_bind,
    Option.bind_some, Option.bind_eq_some_iff] at h
  obtain ⟨bx, hbx, h⟩ := h
  split at h
  · rename_i hx
    obtain ⟨tx, htx, hin⟩ := (Option.any_eq_true _ _).mp hx
    cases h
    exact ⟨n, hm, ho, hs, tx, hbx, htx, List.contains_iff_mem.mp hin⟩
  · cases h

private theorem step_sum {terms : List Nat} (h : step ns a zeros rows done ⟨t, .sum terms⟩ = some b) :
    ∃ n ∈ ns, n.out = t ∧ n.stream = none ∧
      (terms.filter (!isZero zeros rows ·)).eraseDups.length = (terms.filter (!isZero zeros rows ·)).length ∧
      (∀ u ∈ terms, ∃ tu, tensorAt rows u = some tu ∧ tu ∈ n.ins) ∧ ∃ c bc qs,
      (terms.filter (!isZero zeros rows ·)).find? (fun c => (terms.filter (!isZero zeros rows ·)).all fun t =>
        t == c || write a rows done (terms.filter (!isZero zeros rows ·)) t) = some c ∧
      boundAt done c = some bc ∧
      ((terms.filter (!isZero zeros rows ·)).filter (· != c)).mapM (fun t => (boundAt done t).map (3 * ·.q)) =
        some qs ∧ b = ⟨qs.foldl max bc.q, none⟩ := by
  obtain ⟨n, hm, ho, hs, hn⟩ := step_node h
  simp only [step, hn, hs, Option.isSome_none, Bool.false_eq_true, ↓reduceIte, Option.bind_eq_bind,
    Option.bind_some] at h
  generalize terms.filter (!isZero zeros rows ·) = live at h ⊢
  split at h
  · simp at h
  · rename_i hc
    simp only [Bool.not_eq_true, Bool.not_eq_false', Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at hc
    simp only [Option.bind_eq_some_iff, Option.some.injEq] at h
    obtain ⟨c, hcf, bc, hbc, qs, hqs, rfl⟩ := h
    refine ⟨n, hm, ho, hs, hc.1, fun u hu => ?_, c, bc, qs, hcf, hbc, hqs, rfl⟩
    obtain ⟨tu, htu, hin⟩ := (Option.any_eq_true _ _).mp (hc.2 u hu)
    exact ⟨tu, htu, List.contains_iff_mem.mp hin⟩

private theorem fresh_draw {n : Node} (h : freshDraw a n = some p) :
    n.param = some p ∧ n.draw = true ∧ a.fresh n p = true := by
  simp only [freshDraw, Option.filter_eq_some_iff, Bool.and_eq_true, Bool.not_eq_true'] at h
  exact ⟨h.1, h.2.1.1, h.2.2⟩

private theorem draws_dependents {ts : List String} (h : (p, ts) ∈ (analyse ns cs).draws) :
    dependents ns cs p = some ts := by
  obtain ⟨r, _, hr⟩ := List.mem_filterMap.mp h
  split at hr
  · obtain ⟨xs, hd, heq⟩ := Option.map_eq_some_iff.mp hr
    cases heq
    exact hd
  · cases hr

/-! ### List facts for the sum -/

private theorem length_eraseDups_le (l : List Nat) : l.eraseDups.length ≤ l.length := by
  induction h : l.length using Nat.strong_induction_on generalizing l with
  | _ k ih =>
    cases l with
    | nil => simp
    | cons x xs =>
      rw [List.eraseDups_cons, List.length_cons]
      have hf := List.length_filter_le (fun y => !y == x) xs
      simp only [List.length_cons] at h
      have := ih _ (by omega) (xs.filter fun y => !y == x) rfl
      omega

private theorem nodup_of_eraseDups (l : List Nat) (h : l.eraseDups.length = l.length) : l.Nodup := by
  induction hk : l.length using Nat.strong_induction_on generalizing l with
  | _ k ih =>
    cases l with
    | nil => simp
    | cons x xs =>
      rw [List.eraseDups_cons, List.length_cons, List.length_cons] at h
      have hf := List.length_filter_le (fun y => !y == x) xs
      have hle := length_eraseDups_le (xs.filter fun y => !y == x)
      have heq : (xs.filter fun y => !y == x).length = xs.length := by omega
      have hall := List.length_filter_eq_length_iff.mp heq
      rw [List.filter_eq_self.mpr hall] at h
      refine List.nodup_cons.mpr ⟨fun hx => by simpa using hall x hx, ih _ (by simp at hk; omega) xs (by omega) rfl⟩

private theorem foldl_max (qs : List ℚ) (q₀ : ℚ) : q₀ ≤ qs.foldl max q₀ ∧ ∀ x ∈ qs, x ≤ qs.foldl max q₀ := by
  induction qs generalizing q₀ with
  | nil => simp
  | cons y ys ih =>
    obtain ⟨h₀, hs⟩ := ih (max q₀ y)
    refine ⟨(le_max_left _ _).trans h₀, fun x hx => ?_⟩
    rcases List.mem_cons.mp hx with rfl | hx
    · exact (le_max_right _ _).trans h₀
    · exact hs x hx

private theorem mapM_mem {g : Nat → Option ℚ} :
    ∀ {l : List Nat} {qs}, l.mapM g = some qs → ∀ x ∈ l, ∃ y, g x = some y ∧ y ∈ qs
  | [], _, _, x, hx => by simp at hx
  | y :: ys, qs, h, x, hx => by
    simp only [List.mapM_cons, Option.bind_eq_bind, Option.pure_def, Option.bind_eq_some_iff,
      Option.some.injEq] at h
    obtain ⟨z, hz, zs, hzs, rfl⟩ := h
    rcases List.mem_cons.mp hx with rfl | hx
    · exact ⟨z, hz, List.mem_cons_self ..⟩
    · obtain ⟨w, hw, hm⟩ := mapM_mem hzs x hx
      exact ⟨w, hw, List.mem_cons_of_mem _ hm⟩

private theorem write_facts {live : List Nat} {w : Nat} (h : write a rows done live w = true) :
    ∃ bw p ts, boundAt done w = some bw ∧ bw.flip = some p ∧ (p, ts) ∈ a.draws ∧
      ∀ u ∈ live, u ≠ w → ∃ tu, tensorAt rows u = some tu ∧ tu ∉ ts := by
  obtain ⟨p, hp, hd⟩ := (Option.any_eq_true _ _).mp h
  obtain ⟨bw, hbw, hf⟩ := Option.bind_eq_some_iff.mp hp
  obtain ⟨⟨q, ts⟩, hm, he⟩ := List.any_eq_true.mp hd
  obtain ⟨hpq, hall⟩ := Bool.and_eq_true_iff.mp he
  cases eq_of_beq hpq
  refine ⟨bw, p, ts, hbw, hf, hm, fun u hu hne => ?_⟩
  have hu := List.all_eq_true.mp hall u hu
  simp only [Bool.or_eq_true, beq_iff_eq, hne, false_or] at hu
  obtain ⟨tu, htu, hn⟩ := (Option.any_eq_true _ _).mp hu
  exact ⟨tu, htu, by simpa using hn⟩

/-- A bound's flip is a flip. -/
theorem flip_sound (h : boundAt (bounds ns cs zeros rows) i = some b) (hp : b.flip = some p) :
    Flips.{u, v} ns cs rows i p := by
  induction i using Nat.strong_induction_on generalizing b with
  | _ i ih =>
    obtain ⟨⟨t, k⟩, hr, hs⟩ := bound_step h
    cases k with
    | zero => exact absurd hs step_zero
    | draw =>
      obtain ⟨n, hm, ho, -, q, hq, rfl⟩ := step_draw hs
      cases hp
      obtain ⟨hpar, hdraw, hf⟩ := fresh_draw hq
      exact .draw hr hm ho hpar hdraw (fresh_independent hf)
    | linear x =>
      obtain ⟨n, hm, ho, -, bx, q, tx, -, hq, -, -, rfl⟩ := step_linear hs
      cases hp
      obtain ⟨hpar, hdraw, hf⟩ := fresh_draw hq
      exact .linear hr hm ho hpar hdraw (fresh_independent hf)
    | radial x =>
      obtain ⟨n, -, -, -, -, hbx, -, -⟩ := step_radial hs
      obtain ⟨hx, hbx⟩ := bound_take hbx
      exact .radial hr hx (ih x hx hbx hp)
    | sum terms =>
      obtain ⟨-, -, -, -, -, -, c, bc, qs, -, -, -, rfl⟩ := step_sum hs
      cases hp

/-- `bounds` is sound: under the kinds' laws a bounded row has a positive mean and (E m²)^½ ≤ q E m. -/
theorem sound (hl : Laws.{u, v} ns cs zeros rows M) (h : boundAt (bounds ns cs zeros rows) i = some b) :
    0 < (M i).1 ∧ (M i).2 ≤ b.q * (M i).1 := by
  induction i using Nat.strong_induction_on generalizing b with
  | _ i ih =>
    obtain ⟨⟨t, k⟩, hr, hs⟩ := bound_step h
    have hg : (0 : ℝ) ≤ gauss := by norm_num [gauss]
    cases k with
    | zero => exact absurd hs step_zero
    | draw =>
      obtain ⟨n, hm, ho, hst, q, hq, rfl⟩ := step_draw hs
      obtain ⟨hpar, hdraw, hf⟩ := fresh_draw hq
      exact hl.draw i t n q hr hm ho hst hpar hdraw ((fresh_facts hf).2.1 n hm hpar).2 (fresh_independent hf)
    | linear x =>
      obtain ⟨n, hm, ho, hst, bx, q, tx, hbx, hq, htx, hin, rfl⟩ := step_linear hs
      obtain ⟨hpar, hdraw, hf⟩ := fresh_draw hq
      obtain ⟨hx, hbx⟩ := bound_take hbx
      obtain ⟨hx0, hxq⟩ := ih x hx hbx
      obtain ⟨hi0, hil⟩ := hl.linear i t x tx n q hr htx hm ho hst hin hpar hdraw
        ((fresh_facts hf).2.1 n hm hpar).2 (fresh_independent hf) hx0
      refine ⟨hi0, le_of_mul_le_mul_right ?_ hx0⟩
      have := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hxq hg) hi0.le
      push_cast
      linarith
    | radial x =>
      obtain ⟨n, hm, ho, hst, tx, hbx, htx, hin⟩ := step_radial hs
      obtain ⟨hx, hbx⟩ := bound_take hbx
      obtain ⟨hx0, hxq⟩ := ih x hx hbx
      obtain ⟨hi0, hil⟩ := hl.radial i t x tx n hr htx hm ho hst hin hx0
      refine ⟨hi0, le_of_mul_le_mul_right ?_ hx0⟩
      have := mul_le_mul_of_nonneg_right hxq hi0.le
      linarith
    | sum terms =>
      obtain ⟨n, hm, ho, hst, hnd, hins, c, bc, qs, hcf, hbc, hqs, rfl⟩ := step_sum hs
      set live := terms.filter (!isZero zeros rows ·) with hlive
      set rest := live.filter (· != c) with hrest
      set Q := qs.foldl max bc.q with hQ
      have hnd := nodup_of_eraseDups live hnd
      have hc := List.mem_of_find?_eq_some hcf
      have hcw : ∀ w ∈ live, w ≠ c → write (analyse ns cs) rows ((bounds ns cs zeros rows).take i) live w := by
        intro w hw hne
        have hall := List.find?_some hcf
        simpa [hne] using List.all_eq_true.mp hall w hw
      obtain ⟨hA, hS⟩ := hl.sum i t terms n c hr hm ho hst hins hnd hc fun w hw hne => by
        obtain ⟨bw, p, ts, hbw, hf, hd, hu⟩ := write_facts (hcw w hw hne)
        refine ⟨p, flip_sound (bound_take hbw).2 hf, fun u hu' hne' => ?_⟩
        obtain ⟨tu, htu, hn⟩ := hu u hu' hne'
        exact ⟨tu, htu, invariant_of_not_dependent (draws_dependents hd) hn⟩
      obtain ⟨hc0, hcq⟩ := ih c (bound_take hbc).1 (bound_take hbc).2
      have hQc : (bc.q : ℝ) ≤ Q := Rat.cast_le.mpr (foldl_max qs bc.q).1
      have hw : ∀ w ∈ rest, 0 ≤ (M w).1 ∧ 3 * (M w).2 ≤ Q * (M w).1 := by
        intro w hw
        obtain ⟨y, hy, hyq⟩ := mapM_mem hqs w hw
        obtain ⟨bw, hbw, rfl⟩ := Option.map_eq_some_iff.mp hy
        obtain ⟨hw0, hwq⟩ := ih w (bound_take hbw).1 (bound_take hbw).2
        have h3 : ((3 * bw.q : ℚ) : ℝ) ≤ Q := Rat.cast_le.mpr ((foldl_max qs bc.q).2 _ hyq)
        push_cast at h3
        refine ⟨hw0.le, ?_⟩
        nlinarith
      have hsplit : (live.map fun u => (M u).1).sum = (M c).1 + (rest.map fun u => (M u).1).sum := by
        rw [((List.perm_cons_erase hc).map _).sum_eq, hnd.erase_eq_filter c]
        simp [hrest]
      have hr0 : 0 ≤ (rest.map fun u => (M u).1).sum :=
        List.sum_nonneg fun x hx => by
          obtain ⟨w, hw', rfl⟩ := List.mem_map.mp hx
          exact (hw w hw').1
      have hr3 : 3 * (rest.map fun u => (M u).2).sum ≤ Q * (rest.map fun u => (M u).1).sum := by
        rw [← List.sum_map_mul_left, ← List.sum_map_mul_left]
        exact List.sum_le_sum fun w hw' => (hw w hw').2
      rw [hA, hsplit]
      have := mul_le_mul_of_nonneg_right hQc hc0.le
      constructor
      · linarith
      · show (M i).2 ≤ (Q : ℝ) * _
        nlinarith

/-- The read: a floored divisor over a bounded row attains its attenuation, E[m/(m+ε)] ≥ min(1, E m/ε) / (q² + 1). -/
theorem read_sound {Ω : Type*} [MeasurableSpace Ω] {μ : MeasureTheory.Measure Ω}
    [MeasureTheory.IsProbabilityMeasure μ] {m : Ω → ℝ} {ε : ℝ} (hε : 0 < ε) (h0 : ∀ ω, 0 ≤ m ω)
    (hm : MeasureTheory.Integrable m μ) (hm2 : MeasureTheory.Integrable (fun ω => m ω ^ 2) μ)
    (hA : (M i).1 = ∫ ω, m ω ∂μ) (hQ : (M i).2 ^ 2 = ∫ ω, m ω ^ 2 ∂μ) (hQ0 : 0 ≤ (M i).2)
    (hl : Laws.{u, v} ns cs zeros rows M) (h : boundAt (bounds ns cs zeros rows) i = some b) :
    min 1 ((∫ ω, m ω ∂μ) / ε) / ((b.q : ℝ) ^ 2 + 1) ≤ ∫ ω, m ω / (m ω + ε) ∂μ := by
  obtain ⟨h0', hq⟩ := sound hl h
  refine atten_read hε h0 hm hm2 (hA ▸ h0') ?_
  rw [← hA, ← hQ, ← mul_pow]
  exact pow_le_pow_left₀ hQ0 hq 2

end TensorEngine.Core.RowMoment
