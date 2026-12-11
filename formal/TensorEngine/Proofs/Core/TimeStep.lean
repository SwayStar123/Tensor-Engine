/- Soundness of the onset recurrence's step (`Core/TimeStep.lean`): in the staircase class (`staircaseClass`: every step
   of degree 0, onsets in [1, K], every read copy's readings at or above its eps through step K+1) the run is the
   static staircase through step K+1 whatever the readings, every update exactly `mu`, the run with every eps dropped
   the same state, and from K+1 on fixed readings leave the state closed (`staircase_collapse`); with the rule
   evaluator in the loop the class is checked on the undamped run's own readings (`staircase_feedback`). This bounds
   the engine's model only: H3 (static onsets sound), H4 (Adam β₂ ≥ β₁² or β₁ = 0) and H5 (ε ≤ λ|W| for stepping
   parameters) are about real training and stay stated by the engine. Covers claims 1, 2 and 4 of Thm A, not 3 (eps
   attained at the smallest reading). `Witness` shows the class is not empty. -/
import TensorEngine.Core.TimeStep
import TensorEngine.Proofs.Core.Scale

namespace TensorEngine.Core.Time

open TensorEngine.Rules TensorEngine.Core

/-- Canonical monomials: what the protocol parser builds (`Exp.normalize`). -/
def Normal (s : Scale) : Prop := ∀ G ∈ s, ∀ m ∈ G, Exp.normalize m = m

instance (s : Scale) : Decidable (Normal s) := by
  unfold Normal
  infer_instance

theorem mem_copies {names : List String} {q : Key} : q ∈ copies names ↔ q.1 ∈ names := by
  unfold copies
  simp only [List.mem_flatMap, List.mem_cons, List.not_mem_nil, or_false]
  constructor
  · rintro ⟨n, hn, h⟩
    rcases h with rfl | rfl <;> exact hn
  · intro h
    refine ⟨q.1, h, ?_⟩
    obtain ⟨a, b⟩ := q
    rcases (by decide : ∀ b : Fin 2, b = 0 ∨ b = 1) b with rfl | rfl <;> simp

/-- `allM` in `Except` answers true exactly when every element does. -/
theorem allM_ok {α : Type} (p : α → Except String Bool) :
    ∀ l : List α, l.allM p = .ok true ↔ ∀ a ∈ l, p a = .ok true
  | [] => by simp [List.allM, pure, Except.pure]
  | a :: l => by
    rw [List.allM]
    cases h : p a with
    | error e => simp [h, bind, Except.bind]
    | ok b =>
      cases b with
      | false => simp [h, bind, Except.bind, pure, Except.pure]
      | true => simp [h, bind, Except.bind, allM_ok p l]

/-- A `foldlM` whose steps cannot fail is the `foldl`. -/
theorem foldlM_ok {α β : Type} (f : β → α → Except String β) (G : β → α → β) :
    ∀ (l : List α) (b : β), (∀ b, ∀ a ∈ l, f b a = .ok (G b a)) → l.foldlM f b = .ok (l.foldl G b)
  | [], b, _ => rfl
  | a :: l, b, h => by
    simp only [List.foldlM, h b a (by simp), bind, Except.bind, List.foldl]
    exact foldlM_ok f G l _ fun b a ha => h b a (by simp [ha])


/-- A zero multiple adds nothing to a canonical scale. -/
theorem add_smul_zero {mu : Scale} (hmu : Normal mu) (s : Scale) : Scale.add mu (Scale.smul 0 s) = mu := by
  simp only [Scale.smul, ite_true]
  exact Scale.add_one_of_canonical fun G hG m hm => ⟨m, hmu G hG m hm⟩

/-- In the class a step reads exactly `mu`, whatever the gradient, history and sizing. -/
theorem stepOrder_mu {d : StepDesc} {g : Scale} (h : Option Scale) (hdeg : d.degree = 0)
    (hdamp : d.damped.all (0 ≤ ·) = true) (hmu : Normal d.mu)
    (heps : ∀ e, d.eps = some e → Scale.le e g = .ok true) :
    stepOrder d (some g) h = .ok (some d.mu) := by
  have h0 : ¬ d.degree < 0 := by rw [hdeg]; decide
  have hc : (decide ((0 : Rat) ≥ 0) && d.damped.all (0 ≤ ·)) = true := by simpa [hdeg] using hdamp
  unfold stepOrder
  simp only [hdeg, lt_irrefl, ite_false, hc, ite_true, add_smul_zero hmu]
  cases he : d.eps with
  | none => simp [pure, Except.pure]
  | some e =>
    cases hd : d.damped with
    | none => simp [pure, Except.pure]
    | some δ =>
      simp [heps e he, leMax, bind, Except.bind, pure, Except.pure]

/-- One key's step in the class: the staircase's update and the gradient it read. -/
theorem stepKey_staircase (p : Param) (k : Nat) (r : Key → Option Scale) (x : State) (q : Key)
    (hdeg : p.desc.degree = 0) (hdamp : p.desc.damped.all (0 ≤ ·) = true) (hmu : Normal p.desc.mu)
    (hr : reads p k = true → (∃ a, r (q.1, 0) = some a) ∧
      ∃ g, r q = some g ∧ ∀ e, p.desc.eps = some e → Scale.le e g = .ok true) :
    stepKey p k r x q = .ok (if (reads p k || p.stepping && p.moved.any (· ≤ k)) = true then some p.desc.mu else none,
      if reads p k then r q else none) := by
  by_cases hk : reads p k = true
  · obtain ⟨⟨a, ha⟩, g, hg, heps⟩ := hr hk
    simp [stepKey, hk, ha, hg, stepOrder_mu _ hdeg hdamp hmu heps, bind, Except.bind, pure, Except.pure]
  · have hk' : reads p k = false := by simpa using hk
    by_cases hs : (p.stepping && p.moved.any (· ≤ k)) = true
    · simp [stepKey, hk', hs, bind, Except.bind, pure, Except.pure]
    · simp [stepKey, hk', hs, stepOrder, bind, Except.bind, pure, Except.pure]

private theorem foldl_set (x : State) (U G : Key → Option Scale) : ∀ (l : List Key) (y : State),
    l.foldl (fun y q => ({ grown := put y.grown q (join (x.grown q) (U q)),
                           history := put y.history q (join (x.history q) (G q)),
                           update := put y.update q (U q) } : State)) y =
      ⟨fun q => if q ∈ l then join (x.grown q) (U q) else y.grown q,
       fun q => if q ∈ l then join (x.history q) (G q) else y.history q,
       fun q => if q ∈ l then U q else y.update q⟩
  | [], y => by simp
  | a :: l, y => by
    rw [List.foldl_cons, foldl_set x U G l]
    congr 1 <;> funext q <;> by_cases hq : q = a <;> by_cases hl : q ∈ l <;> simp [put, hq, hl]

/-- A round whose every key steps to `(U q, G q)`. -/
theorem round_ok {ps : String → Param} {names : List String} {k : Nat} {r : Key → Option Scale} {x : State}
    {U G : Key → Option Scale} (hstep : ∀ q ∈ copies names, stepKey (ps q.1) k r x q = .ok (U q, G q)) :
    round ps names k r x = .ok ⟨fun q => if q ∈ copies names then join (x.grown q) (U q) else x.grown q,
      fun q => if q ∈ copies names then join (x.history q) (G q) else x.history q,
      fun q => if q ∈ copies names then U q else none⟩ := by
  unfold round
  rw [foldlM_ok _ (fun y q => ({ grown := put y.grown q (join (x.grown q) (U q)),
                                 history := put y.history q (join (x.history q) (G q)),
                                 update := put y.update q (U q) } : State))
      (copies names) _ fun y q hq => by simp [hstep q hq, bind, Except.bind, pure, Except.pure], foldl_set]

/-- Step `k`'s readings are present at every read copy, each at or above its eps. -/
def H2 (ps : String → Param) (names : List String) (k : Nat) (r : Key → Option Scale) : Prop :=
  ∀ q ∈ copies names, reads (ps q.1) k = true → (∃ a, r (q.1, 0) = some a) ∧
    ∃ g, r q = some g ∧ ∀ e, (ps q.1).desc.eps = some e → Scale.le e g = .ok true

theorem h2At_H2 {ps : String → Param} {names : List String} {k : Nat} {r : Key → Option Scale}
    (h : h2At ps names k r = .ok true) : H2 ps names k r := by
  intro q hq hk
  have hq := (allM_ok _ _).mp h q hq
  simp only [hk, Bool.not_true] at hq
  cases h0 : r (q.1, 0) with
  | none => simp [h0, pure, Except.pure] at hq
  | some a =>
    cases hg : r q with
    | none => simp [h0, hg, pure, Except.pure] at hq
    | some g =>
      refine ⟨⟨a, rfl⟩, g, rfl, fun e he => ?_⟩
      simpa [h0, hg, he, bind, Except.bind, pure, Except.pure] using hq

theorem class_facts {ps : String → Param} {names : List String} {K : Nat} {rs : Nat → Key → Option Scale}
    (h : staircaseClass ps names K rs = .ok true) :
    (∀ n ∈ names, (ps n).desc.degree = 0 ∧ (ps n).desc.damped.all (0 ≤ ·) = true) ∧
    (∀ n ∈ names, ∀ j, (ps n).onset = some j → 1 ≤ j ∧ j ≤ K) ∧
    (∀ n ∈ names, ∀ j, (ps n).moved = some j → 1 ≤ j ∧ j ≤ K) ∧
    ∀ k, 1 ≤ k → k ≤ K + 1 → h2At ps names k (rs k) = .ok true := by
  unfold staircaseClass at h
  by_cases hc : (h1 ps names && names.all fun n =>
      ((ps n).onset.all fun j => 1 ≤ j && j ≤ K) && (ps n).moved.all fun j => 1 ≤ j && j ≤ K)  = true
  · simp only [hc, Bool.not_true] at h
    simp only [h1, Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at hc
    refine ⟨fun n hn => (hc.1 n hn), fun n hn j hj => ?_, fun n hn j hj => ?_, fun k hk hK => ?_⟩
    · have := (hc.2 n hn).1
      simp [hj] at this
      exact this
    · have := (hc.2 n hn).2
      simp [hj] at this
      exact this
    · have := (allM_ok _ _).mp h (k - 1) (List.mem_range.mpr (by omega))
      rwa [Nat.sub_add_cancel hk] at this
  · simp [hc, pure, Except.pure] at h

/-- Every step is the steady order: degree 0, damping degree at least 0 or none, `mu` canonical. -/
def Good (ps : String → Param) (names : List String) : Prop :=
  ∀ n ∈ names, (ps n).desc.degree = 0 ∧ (ps n).desc.damped.all (0 ≤ ·) = true ∧ Normal (ps n).desc.mu

/-- The state step `k` leaves: grown and update the staircase, history joined with the gradients read. -/
def stepState (ps : String → Param) (names : List String) (k : Nat) (r : Key → Option Scale) (x : State) : State :=
  ⟨staircase ps names k,
   fun q => if q.1 ∈ names then join (x.history q) (if reads (ps q.1) k then r q else none) else x.history q,
   staircase ps names k⟩

theorem staircase_of_not_mem {ps : String → Param} {names : List String} {k : Nat} {q : Key} (h : q.1 ∉ names) :
    staircase ps names k q = none := by
  simp [staircase, h]

theorem reads_mono {p : Param} {k : Nat} (h : reads p k = true) : reads p (k + 1) = true := by
  unfold reads at *
  cases ho : p.onset with
  | none => simp [ho] at h
  | some j => simp only [ho, Option.any_some, decide_eq_true_eq] at h ⊢; omega

theorem moved_mono {p : Param} {k : Nat} (h : p.moved.any (· ≤ k) = true) : p.moved.any (· ≤ k + 1) = true := by
  cases ho : p.moved with
  | none => simp [ho] at h
  | some j => simp only [ho, Option.any_some, decide_eq_true_eq] at h ⊢; omega

theorem join_self (a : Scale) : join (some a) (some a) = some a := by
  simp [join]

theorem join_staircase (ps : String → Param) (names : List String) (k : Nat) (q : Key) :
    join (staircase ps names k q) (staircase ps names (k + 1) q) = staircase ps names (k + 1) q := by
  by_cases hk : (q.1 ∈ names ∧ (reads (ps q.1) k || (ps q.1).stepping && (ps q.1).moved.any (· ≤ k)) = true)
  · have hk' : (q.1 ∈ names ∧ (reads (ps q.1) (k + 1) || (ps q.1).stepping && (ps q.1).moved.any (· ≤ k + 1)) = true) := by
      refine ⟨hk.1, ?_⟩
      have := hk.2
      simp only [Bool.or_eq_true, Bool.and_eq_true] at this ⊢
      rcases this with h | ⟨h1, h2⟩
      · exact Or.inl (reads_mono h)
      · exact Or.inr ⟨h1, moved_mono h2⟩
    simp only [staircase, hk, hk', and_self, ite_true, join_self]
  · have h0 : staircase ps names k q = none := by
      simp only [staircase]
      exact ite_eq_right_iff.mpr fun h => absurd h hk
    rw [h0]
    rfl

theorem round_eq {ps : String → Param} {names : List String} {k : Nat} {r : Key → Option Scale} {x : State}
    (hg : Good ps names) (hH : H2 ps names k r) (hgrown : x.grown = staircase ps names (k - 1)) (hk : 1 ≤ k) :
    round ps names k r x = .ok (stepState ps names k r x) := by
  have hstep : ∀ q ∈ copies names, stepKey (ps q.1) k r x q =
      .ok (staircase ps names k q, if reads (ps q.1) k then r q else none) := by
    intro q hq
    have hn := mem_copies.mp hq
    obtain ⟨h0, h1, h2⟩ := hg _ hn
    rw [stepKey_staircase _ _ _ _ _ h0 h1 h2 (hH q hq)]
    simp [staircase, hn]
  rw [round_ok hstep]
  have hk' : k - 1 + 1 = k := by omega
  have hgr : ∀ q, join (x.grown q) (staircase ps names k q) = staircase ps names k q := by
    intro q
    have := join_staircase ps names (k - 1) q
    rwa [hk', ← hgrown] at this
  simp only [stepState]
  congr 2
  · funext q
    by_cases hq : q ∈ copies names
    · simp [hq, hgr]
    · have : q.1 ∉ names := fun h => hq (mem_copies.mpr h)
      simp [hq, hgrown, staircase_of_not_mem this]
  · funext q
    simp only [mem_copies]
  · funext q
    by_cases hq : q ∈ copies names
    · simp [hq]
    · have : q.1 ∉ names := fun h => hq (mem_copies.mpr h)
      simp [hq, staircase_of_not_mem this]

theorem join_idem (h g : Option Scale) : join (join h g) g = join h g := by
  rcases h with _ | a <;> rcases g with _ | b
  · rfl
  · exact join_self b
  · rfl
  · by_cases hb : b.all (· ∈ a) = true
    · simp [join, hb]
    · simp only [join, hb, Scale.max]
      simp
      intro x hx _ h
      exact (h hx).elim

theorem any_stable {o : Option Nat} {K k : Nat} (hj : ∀ j, o = some j → j ≤ K) (hk : K ≤ k) :
    o.any (· ≤ k) = o.any (· ≤ K) := by
  cases ho : o with
  | none => rfl
  | some j =>
    have := hj j ho
    simp only [Option.any_some]
    exact decide_eq_decide.mpr ⟨fun _ => by omega, fun _ => by omega⟩

theorem any_zero {o : Option Nat} (hj : ∀ j, o = some j → 1 ≤ j) : o.any (· ≤ 0) = false := by
  cases ho : o with
  | none => rfl
  | some j =>
    have := hj j ho
    simp only [Option.any_some, decide_eq_false_iff_not]
    omega

/-- Onsets and `moved` in [1, K]: the staircase is empty at 0 and constant from K. -/
def InK (ps : String → Param) (names : List String) (K : Nat) : Prop :=
  ∀ n ∈ names, (∀ j, (ps n).onset = some j → 1 ≤ j ∧ j ≤ K) ∧ ∀ j, (ps n).moved = some j → 1 ≤ j ∧ j ≤ K

theorem staircase_zero {ps : String → Param} {names : List String} {K : Nat} (h : InK ps names K) :
    staircase ps names 0 = fun _ => none := by
  funext q
  by_cases hq : q.1 ∈ names
  · have h1 := any_zero fun j hj => ((h _ hq).1 j hj).1
    have h2 := any_zero fun j hj => ((h _ hq).2 j hj).1
    simp only [staircase, reads, h1, h2, Bool.and_false, Bool.or_self]
    simp
  · exact staircase_of_not_mem hq

theorem staircase_stable {ps : String → Param} {names : List String} {K k : Nat} (h : InK ps names K)
    (hk : K ≤ k) : staircase ps names k = staircase ps names K := by
  funext q
  by_cases hq : q.1 ∈ names
  · have h1 := any_stable (fun j hj => ((h _ hq).1 j hj).2) hk
    have h2 := any_stable (fun j hj => ((h _ hq).2 j hj).2) hk
    simp [staircase, hq, reads, h1, h2]
  · simp [staircase_of_not_mem hq]

theorem H2_stable {ps : String → Param} {names : List String} {K k : Nat} {r : Key → Option Scale}
    (h : InK ps names K) (hk : K ≤ k) (hH : H2 ps names (K + 1) r) : H2 ps names (k + 1) r := by
  intro q hq hr
  have hn := mem_copies.mp hq
  have e1 := any_stable (fun j hj => ((h _ hn).1 j hj).2) (show K ≤ k + 1 by omega)
  have e2 := any_stable (fun j hj => ((h _ hn).1 j hj).2) (show K ≤ K + 1 by omega)
  exact hH q hq (by simpa [reads, e1, ← e2] using hr)

theorem undamped_mu (d : StepDesc) : (undamped d).mu = d.mu := by
  unfold undamped
  split <;> rfl

theorem undamped_eps {d : StepDesc} (h : d.degree = 0) : (undamped d).eps = none := by
  simp [undamped, h]

theorem staircase_undamped (ps : String → Param) (names : List String) (k : Nat) :
    staircase (undampedPs ps) names k = staircase ps names k := by
  funext q
  simp [staircase, undampedPs, undamped_mu, reads]

theorem good_undamped {ps : String → Param} {names : List String} (h : Good ps names) :
    Good (undampedPs ps) names := by
  intro n hn
  obtain ⟨h0, h1, h2⟩ := h n hn
  have hd : (undamped (ps n).desc).degree = (ps n).desc.degree := by unfold undamped; split <;> rfl
  have hm : (undamped (ps n).desc).damped = (ps n).desc.damped := by unfold undamped; split <;> rfl
  simp only [undampedPs, hd, hm, undamped_mu]
  exact ⟨h0, h1, h2⟩

theorem H2_undamped {ps : String → Param} {names : List String} {k : Nat} {r : Key → Option Scale}
    (hg : Good ps names) (hH : H2 ps names k r) : H2 (undampedPs ps) names k r := by
  intro q hq hr
  obtain ⟨a, g, hg', _⟩ := hH q hq hr
  refine ⟨a, g, hg', fun e he => ?_⟩
  simp [undampedPs, undamped_eps (hg _ (mem_copies.mp hq)).1] at he

theorem stepState_undamped (ps : String → Param) (names : List String) (k : Nat) (r : Key → Option Scale)
    (x : State) : stepState (undampedPs ps) names k r x = stepState ps names k r x := by
  unfold stepState
  rw [staircase_undamped]
  rfl

theorem run_succ {ps : String → Param} {names : List String} {rs : Nat → Key → Option Scale} {k : Nat}
    {x y : State} (hx : run ps names rs k = .ok x) (hr : round ps names (k + 1) (rs (k + 1)) x = .ok y) :
    run ps names rs (k + 1) = .ok y := by
  simp [run, hx, hr, bind, Except.bind]

/-- Staircase collapse (transient_irrelevance Thm A, in the engine's exponent model). In the class, the recurrence's
    trajectory from the zero state is the static staircase through step K+1 whatever the readings `rs`: the grown
    state is the staircase, every update is exactly `mu` from its onset (a larger one would throw), and the run with
    every eps dropped is the same state. From K+1 on, readings that stay fixed leave the whole state closed. -/
theorem staircase_collapse (ps : String → Param) (names : List String)
    (rs : Nat → Key → Option Scale) (K : Nat) (hmu : ∀ n ∈ names, Normal (ps n).desc.mu)
    (hclass : staircaseClass ps names K rs = .ok true) :
    (∀ k ≤ K + 1, ∃ x, run ps names rs k = .ok x ∧ x.grown = staircase ps names k ∧
        (1 ≤ k → x.update = staircase ps names k) ∧ run (undampedPs ps) names rs k = .ok x) ∧
    ((∀ k ≥ K + 1, rs k = rs (K + 1)) → ∀ k ≥ K + 1, run ps names rs k = run ps names rs (K + 1)) := by
  obtain ⟨hd, honset, hmoved, h2⟩ := class_facts hclass
  have hK : InK ps names K := fun n hn => ⟨honset n hn, hmoved n hn⟩
  have hgood : Good ps names := fun n hn => ⟨(hd n hn).1, (hd n hn).2, hmu n hn⟩
  have hgoodU := good_undamped hgood
  have hH : ∀ k, 1 ≤ k → k ≤ K + 1 → H2 ps names k (rs k) := fun k h1 h2' => h2At_H2 (h2 k h1 h2')
  have step : ∀ k x, k + 1 ≤ K + 1 → x.grown = staircase ps names k →
      round ps names (k + 1) (rs (k + 1)) x = .ok (stepState ps names (k + 1) (rs (k + 1)) x) := fun k x hk hx =>
    round_eq hgood (hH (k + 1) (by omega) hk) (by simpa using hx) (by omega)
  have stepU : ∀ k x, k + 1 ≤ K + 1 → x.grown = staircase ps names k →
      round (undampedPs ps) names (k + 1) (rs (k + 1)) x = .ok (stepState ps names (k + 1) (rs (k + 1)) x) :=
    fun k x hk hx => by
      rw [← stepState_undamped]
      exact round_eq hgoodU (H2_undamped hgood (hH (k + 1) (by omega) hk))
        (by simpa [staircase_undamped] using hx) (by omega)
  have main : ∀ k ≤ K + 1, ∃ x, run ps names rs k = .ok x ∧ x.grown = staircase ps names k ∧
      (1 ≤ k → x.update = staircase ps names k) ∧ run (undampedPs ps) names rs k = .ok x := by
    intro k
    induction k with
    | zero =>
      intro _
      exact ⟨State.zero, rfl, (staircase_zero hK).symm, fun h => absurd h (by omega), rfl⟩
    | succ k ih =>
      intro hk
      obtain ⟨x, hx, hgx, _, hxU⟩ := ih (by omega)
      exact ⟨stepState ps names (k + 1) (rs (k + 1)) x, run_succ hx (step k x hk hgx), rfl, fun _ => rfl,
        run_succ hxU (stepU k x hk hgx)⟩
  refine ⟨main, fun hst k hk => ?_⟩
  obtain ⟨x, hx, hgx, _, _⟩ := main K (by omega)
  have hy : run ps names rs (K + 1) = .ok (stepState ps names (K + 1) (rs (K + 1)) x) := by
    exact run_succ hx (step K x (by omega) hgx)
  rw [hy]
  induction k, hk using Nat.le_induction with
  | base => exact hy
  | succ k hk ih =>
    have hst' := hst (k + 1) (by omega)
    have e1 := staircase_stable hK (show K ≤ k by omega)
    have e2 := staircase_stable hK (show K ≤ K + 1 by omega)
    have hgy : (stepState ps names (K + 1) (rs (K + 1)) x).grown = staircase ps names (k + 1 - 1) := by
      simp [stepState, e1, e2]
    have hr : round ps names (k + 1) (rs (k + 1)) (stepState ps names (K + 1) (rs (K + 1)) x) =
        .ok (stepState ps names (K + 1) (rs (K + 1)) x) := by
      rw [hst', round_eq hgood (H2_stable hK (by omega) (hH (K + 1) (by omega) le_rfl)) (hst' ▸ hgy) (by omega)]
      congr 1
      simp only [stepState]
      congr 1
      · exact (staircase_stable hK (show K ≤ k + 1 by omega)).trans (staircase_stable hK (show K ≤ K + 1 by omega)).symm
      · funext q
        by_cases hq : q.1 ∈ names
        · have := any_stable (fun j hj => ((hK _ hq).1 j hj).2) (show K ≤ k + 1 by omega)
          have h' := any_stable (fun j hj => ((hK _ hq).1 j hj).2) (show K ≤ K + 1 by omega)
          simp only [hq, ite_true, reads, this, ← h']
          exact join_idem _ _
        · simp [hq]
      · exact (staircase_stable hK (show K ≤ k + 1 by omega)).trans (staircase_stable hK (show K ≤ K + 1 by omega)).symm
    exact run_succ ih hr

theorem runF_succ {ps : String → Param} {names : List String}
    {F : Nat → List (Key → Option Scale) → Key → Option Scale} {k : Nat} {xs : List State} {y : State}
    (hxs : runF ps names F k = .ok xs)
    (hr : round ps names (k + 1) (F (k + 1) (xs.map (·.grown))) (xs.headD State.zero) = .ok y) :
    runF ps names F (k + 1) = .ok (y :: xs) := by
  simp only [runF, hxs, bind, Except.bind]
  rw [hr]
  rfl

/-- Staircase collapse with the rule evaluator in the loop (`F k` reads off the grown states before step `k`,
    newest first), the class checked at the readings the undamped run is fed: the damped and undamped runs coincide
    through step K+1, and the grown state after step `j` is the staircase. -/
theorem staircase_feedback (ps : String → Param) (names : List String)
    (F : Nat → List (Key → Option Scale) → Key → Option Scale) (K : Nat)
    (hmu : ∀ n ∈ names, Normal (ps n).desc.mu)
    (hclass : staircaseClass ps names K (fed (undampedPs ps) names F) = .ok true) :
    ∀ k ≤ K + 1, runF ps names F k = runF (undampedPs ps) names F k ∧
      ∃ xs, runF ps names F k = .ok xs ∧ ∀ j ≤ k, (xs.getD (k - j) State.zero).grown = staircase ps names j := by
  obtain ⟨hd, honset, hmoved, h2⟩ := class_facts hclass
  have hK : InK ps names K := fun n hn => ⟨honset n hn, hmoved n hn⟩
  have hgood : Good ps names := fun n hn => ⟨(hd n hn).1, (hd n hn).2, hmu n hn⟩
  have hgoodU := good_undamped hgood
  have main : ∀ k ≤ K + 1, ∃ xs, runF ps names F k = .ok xs ∧ runF (undampedPs ps) names F k = .ok xs ∧
      ∀ j ≤ k, (xs.getD (k - j) State.zero).grown = staircase ps names j := by
    intro k
    induction k with
    | zero =>
      intro _
      refine ⟨[State.zero], rfl, rfl, fun j hj => ?_⟩
      obtain rfl : j = 0 := by omega
      exact (staircase_zero hK).symm
    | succ k ih =>
      intro hk
      obtain ⟨xs, hxs, hxsU, hgr⟩ := ih (by omega)
      have hx : (xs.headD State.zero).grown = staircase ps names k := by
        have := hgr k le_rfl
        cases xs <;> simpa using this
      have hfed : fed (undampedPs ps) names F (k + 1) = F (k + 1) (xs.map (·.grown)) := by
        simp [fed, hxsU]
      have hH : H2 ps names (k + 1) (F (k + 1) (xs.map (·.grown))) := by
        rw [← hfed]
        exact h2At_H2 (h2 (k + 1) (by omega) hk)
      refine ⟨stepState ps names (k + 1) (F (k + 1) (xs.map (·.grown))) (xs.headD State.zero) :: xs,
        runF_succ hxs (round_eq hgood hH hx (by omega)), runF_succ hxsU ?_, fun j hj => ?_⟩
      · rw [← stepState_undamped]
        exact round_eq hgoodU (H2_undamped hgood hH) (by simpa [staircase_undamped] using hx) (by omega)
      · by_cases hjk : j = k + 1
        · subst hjk
          rw [Nat.sub_self]
          rfl
        · have : k + 1 - j = (k - j) + 1 := by omega
          rw [this]
          simpa using hgr j (by omega)
  intro k hk
  obtain ⟨xs, h1, h2', h3⟩ := main k hk
  exact ⟨h1.trans h2'.symm, xs, h1, h3⟩

/-! The class is not empty: two parameters, a stepping one moved at step 1 before its onset 2 and a zero-init one,
    both damped by an eps, sized at an envelope, with readings that differ from step to step (so the history is a real
    max) and K = 2. -/
namespace Witness

def lo : Scale := [[[("width", 1 / 2)]]]
def g2 : Scale := [[[("width", 1)]]]
def g3 : Scale := [[[("width", 1)]], [[("width", 2)]]]

def stepping : Param :=
  { desc := { degree := 0, damped := some 1, matched := false, mu := [[[("depth", -1)]]],
              sized := [[[("width", 1)]], [[("depth", 2)]]], eps := some lo },
    onset := some 2, stepping := true, moved := some 1 }

def zeroInit : Param :=
  { desc := { degree := 0, damped := some 1, matched := false, mu := [[[("width", -1 / 2)]]],
              sized := [[[("width", 1)]], [[("depth", 1)]]], eps := some lo },
    onset := some 2, stepping := false, moved := none }

def ps : String → Param := fun n => if n = "a" then stepping else zeroInit

def readings : Nat → Key → Option Scale := fun k _ => if k = 2 then some g2 else if k = 3 then some g3 else none

theorem inClass : staircaseClass ps ["a", "b"] 2 readings = .ok true := by decide +kernel

/-- The run is the staircase, with the history the max of the two different readings. -/
theorem collapses : ∃ x, run ps ["a", "b"] readings 3 = .ok x ∧ x.grown = staircase ps ["a", "b"] 3 ∧
    x.history ("a", 0) = some (g2 ++ g3) := by
  have hmu : ∀ n ∈ ["a", "b"], Normal (ps n).desc.mu := by decide +kernel
  obtain ⟨x, hx, hg, _⟩ := (staircase_collapse ps ["a", "b"] readings 2 hmu inClass).1 3 (by omega)
  have h : (run ps ["a", "b"] readings 3).map (·.history ("a", 0)) = .ok (some (g2 ++ g3)) := by decide +kernel
  rw [hx] at h
  exact ⟨x, hx, hg, Except.ok.inj h⟩

end Witness

end TensorEngine.Core.Time