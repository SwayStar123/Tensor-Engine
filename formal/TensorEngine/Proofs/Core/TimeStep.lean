/- Soundness of the onset recurrence's step (`Core/TimeStep.lean`): in the staircase class (`staircaseClass`: every step
   of degree 0, onsets in [1, K], every read copy's readings at or above its eps through step K+1) the run is the
   static staircase through step K+1 whatever the readings, every update exactly `mu`, the run with every eps dropped
   the same state (its upper marks and attained orders too: they follow from the readings alone), and from K+1 on
   fixed readings leave grown, history and update closed (`staircase_collapse`); with the rule evaluator in the loop
   the class is checked on the undamped run's own readings (`staircase_feedback`). This bounds
   the engine's model only: H3 (static onsets sound), H4 (Adam β₂ ≥ β₁² or β₁ = 0) and H5 (ε ≤ λ|W| for stepping
   parameters, `ZERO_GRADIENT_FULL_STEP`) are about real training and stay stated by the engine. Covers claims 1, 2 and 4 of Thm A, not 3 (eps
   attained at the smallest reading). `Witness` shows the class is not empty. -/
import TensorEngine.Proofs.Core.TimeRound

namespace TensorEngine.Core.Time

open TensorEngine.Rules TensorEngine.Core

/-- Canonical monomials: each is a normalisation, which is what the protocol parser builds (`Exp.normalize`). -/
def Canonical (s : Scale) : Prop := ∀ G ∈ s, ∀ m ∈ G, ∃ pairs, Exp.normalize pairs = m

/-- Monomials already normal (decidable; `Canonical` for a concrete scale). -/
def Normal (s : Scale) : Prop := ∀ G ∈ s, ∀ m ∈ G, Exp.normalize m = m

instance (s : Scale) : Decidable (Normal s) := by
  unfold Normal
  infer_instance

theorem Normal.canonical {s : Scale} (h : Normal s) : Canonical s := fun G hG m hm => ⟨m, h G hG m hm⟩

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
theorem add_smul_zero {mu : Scale} (hmu : Canonical mu) (s : Scale) : Scale.add mu (Scale.smul 0 s) = mu := by
  simp only [Scale.smul, ite_true]
  exact Scale.add_one_of_canonical hmu

/-- In the class a step reads exactly `mu`, whatever the gradient, history and sizing. -/
theorem stepOrder_mu {d : StepDesc} {g : Scale} (h : Option Scale) (hdeg : d.degree = 0)
    (hdamp : d.damped.all (0 ≤ ·) = true) (hmu : Canonical d.mu)
    (heps : ∀ e, d.eps = some e → Scale.le e g = .ok true) :
    stepOrder d (some g) h = .ok (some d.mu) := by
  have h0 : ¬ d.degree < 0 := by rw [hdeg]; decide
  have hc : (decide ((0 : Rat) ≥ 0) && d.damped.all (0 ≤ ·)) = true := by simpa [hdeg] using hdamp
  unfold stepOrder
  simp only [hdeg, lt_irrefl, ite_false, hc, ite_true, steadyUpdate, add_smul_zero hmu]
  cases he : d.eps with
  | none => simp [pure, Except.pure]
  | some e =>
    cases hd : d.damped with
    | none => simp [pure, Except.pure]
    | some δ =>
      simp [heps e he, leMax, bind, Except.bind, pure, Except.pure]

/-- The reading `g` is an upper one in the class, where a step reads `mu` with or without its history: marked by the
    caller, or the history exceeds `g` and an earlier reading was upper. -/
def classUpper (x : State) (up : Bool) (q : Key) (g : Scale) : Bool :=
  up || (x.history q).any fun s => !holds (Scale.le s g) && x.historyUpper q

theorem same_self (a : Scale) : same a a = true := by
  simp [same]

/-- One key's step in the class: the staircase's update and the gradient it read, attained unless an upper reading. -/
theorem stepKey_staircase (p : Param) (k : Nat) (r : Key → Option Scale) (x : State) (up : Bool) (q : Key)
    (hdeg : p.desc.degree = 0) (hdamp : p.desc.damped.all (0 ≤ ·) = true) (hmu : Canonical p.desc.mu)
    (hr : reads p k = true → (∃ a, r (q.1, 0) = some a) ∧
      ∃ g, r q = some g ∧ ∀ e, p.desc.eps = some e → Scale.le e g = .ok true) :
    stepKey p k r x up q = .ok ⟨if (reads p k || p.stepping && p.moved.any (· ≤ k)) = true then some p.desc.mu else none,
      if reads p k then r q else none, (if reads p k then r q else none).any (classUpper x up q),
      !(if reads p k then r q else none).any (classUpper x up q)⟩ := by
  by_cases hk : reads p k = true
  · obtain ⟨⟨a, ha⟩, g, hg, heps⟩ := hr hk
    have hs := stepOrder_mu (x.history q) hdeg hdamp hmu heps
    have hs' := stepOrder_mu none hdeg hdamp hmu heps
    simp [stepKey, hk, ha, hg, hs, upperRead, hs', same_self, stepAttained, hdeg, classUpper, bind, Except.bind,
      pure, Except.pure]
  · have hk' : reads p k = false := by simpa using hk
    by_cases hs : (p.stepping && p.moved.any (· ≤ k)) = true
    · simp [stepKey, hk', hs, pure, Except.pure]
    · simp [stepKey, hk', hs, stepOrder, bind, Except.bind, pure, Except.pure]

private theorem foldl_set (x : State) (S : Key → Step) : ∀ (l : List Key) (y : State),
    l.foldl (fun y q => absorb x (S q) y q) y =
      ⟨fun q => if q ∈ l then join (x.grown q) (S q).update else y.grown q,
       fun q => if q ∈ l then join (x.history q) (S q).read else y.history q,
       fun q => if q ∈ l then (S q).update else y.update q,
       fun q => if q ∈ l then x.historyUpper q || (S q).upper else y.historyUpper q,
       fun q => if q ∈ l then join (x.attained q) (if (S q).attained then (S q).update else none) else y.attained q,
       fun q => if q ∈ l then !(S q).attained else y.bounded q⟩
  | [], y => by simp
  | a :: l, y => by
    rw [List.foldl_cons, foldl_set x S l]
    congr 1 <;> funext q <;> by_cases hq : q = a <;> by_cases hl : q ∈ l <;> simp [put, absorb, hq, hl]

theorem overKeys_nil {ps : String → Param} {y : State} {l : List Key}
    (h : ∀ q ∈ l, overstepped (ps q.1) (y.update q) = .ok false) : overKeys ps y l = .ok [] := by
  unfold overKeys
  rw [foldlM_ok _ (fun acc _ => acc) l [] fun acc q hq => by simp [h q hq, bind, Except.bind, pure, Except.pure]]
  induction l with
  | nil => rfl
  | cons a l _ => simp

/-- A round whose every key steps to `S q` and over-steps nowhere. -/
theorem round_ok {ps : String → Param} {names : List String} {k : Nat} {r : Key → Option Scale}
    {up : String → Bool} {x : State} {S : Key → Step}
    (hstep : ∀ q ∈ copies names, stepKey (ps q.1) k r x (up q.1) q = .ok (S q))
    (hover : ∀ q ∈ copies names, overstepped (ps q.1) (S q).update = .ok false) :
    round ps names k r up x = .ok ⟨fun q => if q ∈ copies names then join (x.grown q) (S q).update else x.grown q,
      fun q => if q ∈ copies names then join (x.history q) (S q).read else x.history q,
      fun q => if q ∈ copies names then (S q).update else none,
      fun q => if q ∈ copies names then x.historyUpper q || (S q).upper else x.historyUpper q,
      fun q => if q ∈ copies names then join (x.attained q) (if (S q).attained then (S q).update else none)
        else x.attained q,
      fun q => if q ∈ copies names then !(S q).attained else false⟩ := by
  unfold round
  rw [foldlM_ok _ (fun y q => absorb x (S q) y q) (copies names) _ fun y q hq => by
    simp [hstep q hq, bind, Except.bind, pure, Except.pure], foldl_set]
  simp only [pure, Except.pure, bind, Except.bind]
  rw [overKeys_nil]
  · rfl
  · intro q hq
    simpa [hq] using hover q hq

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
  ∀ n ∈ names, (ps n).desc.degree = 0 ∧ (ps n).desc.damped.all (0 ≤ ·) = true ∧ Canonical (ps n).desc.mu

/-- The state step `k` leaves: grown and update the staircase, history joined with the gradients read, the marks of
    the readings that were upper. -/
def stepState (ps : String → Param) (names : List String) (k : Nat) (r : Key → Option Scale) (up : String → Bool)
    (x : State) : State :=
  let G := fun q : Key => if reads (ps q.1) k then r q else none
  let upper := fun q : Key => (G q).any (classUpper x (up q.1) q)
  ⟨staircase ps names k,
   fun q => if q.1 ∈ names then join (x.history q) (G q) else x.history q,
   staircase ps names k,
   fun q => if q.1 ∈ names then x.historyUpper q || upper q else x.historyUpper q,
   fun q => if q.1 ∈ names then join (x.attained q) (if !upper q then staircase ps names k q else none)
     else x.attained q,
   fun q => if q.1 ∈ names then upper q else false⟩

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
  simp [join, merge]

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

theorem round_eq {ps : String → Param} {names : List String} {k : Nat} {r : Key → Option Scale}
    {up : String → Bool} {x : State}
    (hg : Good ps names) (hH : H2 ps names k r) (hgrown : x.grown = staircase ps names (k - 1)) (hk : 1 ≤ k) :
    round ps names k r up x = .ok (stepState ps names k r up x) := by
  have hstep : ∀ q ∈ copies names, stepKey (ps q.1) k r x (up q.1) q =
      .ok ⟨staircase ps names k q, if reads (ps q.1) k then r q else none,
        (if reads (ps q.1) k then r q else none).any (classUpper x (up q.1) q),
        !(if reads (ps q.1) k then r q else none).any (classUpper x (up q.1) q)⟩ := by
    intro q hq
    have hn := mem_copies.mp hq
    obtain ⟨h0, h1, h2⟩ := hg _ hn
    rw [stepKey_staircase _ _ _ _ _ _ h0 h1 h2 (hH q hq)]
    simp [staircase, hn]
  have hover : ∀ q ∈ copies names, overstepped (ps q.1) (staircase ps names k q) = .ok false := by
    intro q hq
    dsimp only [staircase]
    split <;> simp [overstepped, pure, Except.pure]
  rw [round_ok hstep hover]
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
  · funext q
    simp only [mem_copies]
  · funext q
    simp only [mem_copies]
  · funext q
    simp only [mem_copies, Bool.not_not]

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
    (up : String → Bool) (x : State) :
    stepState (undampedPs ps) names k r up x = stepState ps names k r up x := by
  unfold stepState
  rw [staircase_undamped]
  rfl

theorem run_succ {ps : String → Param} {names : List String} {rs : Nat → Key → Option Scale}
    {ups : Nat → String → Bool} {k : Nat} {x y : State} (hx : run ps names rs ups k = .ok x)
    (hr : round ps names (k + 1) (rs (k + 1)) (ups (k + 1)) x = .ok y) : run ps names rs ups (k + 1) = .ok y := by
  simp [run, hx, hr, bind, Except.bind]

/-- Staircase collapse (transient_irrelevance Thm A, in the engine's exponent model). In the class, the recurrence's
    trajectory from the zero state is the static staircase through step K+1 whatever the readings `rs` and upper marks
    `ups`: the grown state is the staircase, every update is exactly `mu` from its onset (a larger one would throw),
    and the run with every eps dropped is the same state. From K+1 on, readings that stay fixed leave grown, history
    and update closed. -/
theorem staircase_collapse (ps : String → Param) (names : List String)
    (rs : Nat → Key → Option Scale) (ups : Nat → String → Bool) (K : Nat) (hmu : ∀ n ∈ names, Canonical (ps n).desc.mu)
    (hclass : staircaseClass ps names K rs = .ok true) :
    (∀ k ≤ K + 1, ∃ x, run ps names rs ups k = .ok x ∧ x.grown = staircase ps names k ∧
        (1 ≤ k → x.update = staircase ps names k) ∧ run (undampedPs ps) names rs ups k = .ok x) ∧
    ((∀ k ≥ K + 1, rs k = rs (K + 1)) → ∀ k ≥ K + 1, ∃ y y', run ps names rs ups k = .ok y ∧
        run ps names rs ups (K + 1) = .ok y' ∧ y.grown = y'.grown ∧ y.history = y'.history ∧
        y.update = y'.update) := by
  obtain ⟨hd, honset, hmoved, h2⟩ := class_facts hclass
  have hK : InK ps names K := fun n hn => ⟨honset n hn, hmoved n hn⟩
  have hgood : Good ps names := fun n hn => ⟨(hd n hn).1, (hd n hn).2, hmu n hn⟩
  have hgoodU := good_undamped hgood
  have hH : ∀ k, 1 ≤ k → k ≤ K + 1 → H2 ps names k (rs k) := fun k h1 h2' => h2At_H2 (h2 k h1 h2')
  have step : ∀ k x, k + 1 ≤ K + 1 → x.grown = staircase ps names k →
      round ps names (k + 1) (rs (k + 1)) (ups (k + 1)) x =
        .ok (stepState ps names (k + 1) (rs (k + 1)) (ups (k + 1)) x) := fun k x hk hx =>
    round_eq hgood (hH (k + 1) (by omega) hk) (by simpa using hx) (by omega)
  have stepU : ∀ k x, k + 1 ≤ K + 1 → x.grown = staircase ps names k →
      round (undampedPs ps) names (k + 1) (rs (k + 1)) (ups (k + 1)) x =
        .ok (stepState ps names (k + 1) (rs (k + 1)) (ups (k + 1)) x) :=
    fun k x hk hx => by
      rw [← stepState_undamped]
      exact round_eq hgoodU (H2_undamped hgood (hH (k + 1) (by omega) hk))
        (by simpa [staircase_undamped] using hx) (by omega)
  have main : ∀ k ≤ K + 1, ∃ x, run ps names rs ups k = .ok x ∧ x.grown = staircase ps names k ∧
      (1 ≤ k → x.update = staircase ps names k) ∧ run (undampedPs ps) names rs ups k = .ok x := by
    intro k
    induction k with
    | zero =>
      intro _
      exact ⟨State.zero, rfl, (staircase_zero hK).symm, fun h => absurd h (by omega), rfl⟩
    | succ k ih =>
      intro hk
      obtain ⟨x, hx, hgx, _, hxU⟩ := ih (by omega)
      exact ⟨stepState ps names (k + 1) (rs (k + 1)) (ups (k + 1)) x, run_succ hx (step k x hk hgx), rfl,
        fun _ => rfl, run_succ hxU (stepU k x hk hgx)⟩
  refine ⟨main, fun hst k hk => ?_⟩
  obtain ⟨x, hx, hgx, _, _⟩ := main K (by omega)
  have hy : run ps names rs ups (K + 1) = .ok (stepState ps names (K + 1) (rs (K + 1)) (ups (K + 1)) x) :=
    run_succ hx (step K x (by omega) hgx)
  have key : ∀ k ≥ K + 1, ∃ y, run ps names rs ups k = .ok y ∧
      y.grown = (stepState ps names (K + 1) (rs (K + 1)) (ups (K + 1)) x).grown ∧
      y.history = (stepState ps names (K + 1) (rs (K + 1)) (ups (K + 1)) x).history ∧
      y.update = (stepState ps names (K + 1) (rs (K + 1)) (ups (K + 1)) x).update := by
    intro k hk
    induction k, hk using Nat.le_induction with
    | base => exact ⟨_, hy, rfl, rfl, rfl⟩
    | succ k hk ih =>
      obtain ⟨y, hyk, hg, hh, hu⟩ := ih
      have hst' := hst (k + 1) (by omega)
      have e1 := staircase_stable hK (show K ≤ k by omega)
      have e2 := staircase_stable hK (show K ≤ K + 1 by omega)
      have e3 := staircase_stable hK (show K ≤ k + 1 by omega)
      have hgy : y.grown = staircase ps names (k + 1 - 1) := by
        rw [hg]
        simp [stepState, e1, e2]
      have hr := round_eq (up := ups (k + 1)) (r := rs (k + 1)) hgood
        (H2_stable hK (by omega) (hst' ▸ hH (K + 1) (by omega) le_rfl)) hgy (by omega)
      refine ⟨_, run_succ hyk hr, ?_, ?_, ?_⟩
      · simp [stepState, e2, e3]
      · funext q
        by_cases hq : q.1 ∈ names
        · have h1 := any_stable (fun j hj => ((hK _ hq).1 j hj).2) (show K ≤ k + 1 by omega)
          have h2 := any_stable (fun j hj => ((hK _ hq).1 j hj).2) (show K ≤ K + 1 by omega)
          have hq' := congrFun hh q
          simp only [stepState, hq, ite_true, reads, h1, ← h2, hst'] at hq' ⊢
          rw [hq']
          exact join_idem _ _
        · have hq' := congrFun hh q
          simp only [stepState, hq, ite_false] at hq' ⊢
          exact hq'
      · simp [stepState, e2, e3]
  obtain ⟨y, h1, h2, h3, h4⟩ := key k hk
  exact ⟨y, _, h1, hy, h2, h3, h4⟩

/-- The trajectory with the rule evaluator in the loop: `F k` reads off the states before step `k`, newest first,
    `U k` marks upper readings off them. Each round leaves the core's text for the next round to parse. -/
def runF (ps : String → Param) (names : List String) (F : Nat → List State → Key → Option Scale)
    (U : Nat → List State → String → Bool) : Nat → Except String (List State)
  | 0 => pure [State.zero]
  | k + 1 => do
    let xs ← runF ps names F U k
    let x ← round ps names (k + 1) (F (k + 1) xs) (U (k + 1) xs) (xs.headD State.zero)
    return (← TimeApi.roundTrip names x) :: xs

/-- The readings `runF` feeds step `k` (none where an earlier step failed). -/
def fed (ps : String → Param) (names : List String) (F : Nat → List State → Key → Option Scale)
    (U : Nat → List State → String → Bool) (k : Nat) : Key → Option Scale :=
  match runF ps names F U (k - 1) with
  | .ok xs => F k xs
  | .error _ => fun _ => none

theorem runF_succ {ps : String → Param} {names : List String}
    {F : Nat → List State → Key → Option Scale} {U : Nat → List State → String → Bool}
    {k : Nat} {xs : List State} {y : State} (hxs : runF ps names F U k = .ok xs)
    (hr : round ps names (k + 1) (F (k + 1) xs) (U (k + 1) xs) (xs.headD State.zero) = .ok y)
    (hn : ValidNames names) (hy : Valid names y) : runF ps names F U (k + 1) =
      if TimeApi.fits names y then .ok (y :: xs) else .error Protocol.countError := by
  simp only [runF, hxs, bind, Except.bind]
  simp only [hr, roundTrip_eq hn hy]
  cases TimeApi.fits names y <;> rfl

/-- A concrete overflow in the first k steps: a computed scale would not fit the next request. -/
def overflow (ps : String → Param) (names : List String) (F : Nat → List State → Key → Option Scale)
    (U : Nat → List State → String → Bool) (k : Nat) : Prop :=
  ∃ j < k, ∃ xs y, runF ps names F U j = .ok xs ∧
    round ps names (j + 1) (F (j + 1) xs) (U (j + 1) xs) (xs.headD State.zero) = .ok y ∧
    TimeApi.fits names y = false

/-- Staircase collapse with the rule evaluator in the loop (`F k` and `U k` read off the whole states before step
    `k`, newest first, so a reading may depend on any earlier update), the class checked at the readings the undamped
    run is fed: both runs coincide through step K+1, including any refusal at the protocol count limit.
    Every admitted prefix has the staircase grown state. The parameter and reading parsers guarantee `hnames`,
    `hp` and `hr` (`Post.params_valid`, `Post.orders_valid`). The state passes through the core codec. -/
theorem staircase_feedback (ps : String → Param) (names : List String)
    (F : Nat → List State → Key → Option Scale) (U : Nat → List State → String → Bool) (K : Nat)
    (hnames : ValidNames names) (hp : ∀ n ∈ names, ValidDesc (ps n).desc)
    (hr : ∀ k, 1 ≤ k → k ≤ K + 1 → ValidOrders names (fed (undampedPs ps) names F U k))
    (hclass : staircaseClass ps names K (fed (undampedPs ps) names F U) = .ok true) :
    ∀ k ≤ K + 1, runF ps names F U k = runF (undampedPs ps) names F U k ∧
      ((runF ps names F U k = .error Protocol.countError ∧ overflow ps names F U k) ∨
       ∃ xs, runF ps names F U k = .ok xs ∧
         Valid names (xs.headD State.zero) ∧ ∀ j ≤ k, (xs.getD (k - j) State.zero).grown = staircase ps names j) := by
  have hmu : ∀ n ∈ names, Canonical (ps n).desc.mu := fun n hn g hg m hm =>
    ⟨m, ((hp n hn).mu.2 g hg m hm).1⟩
  obtain ⟨hd, honset, hmoved, h2⟩ := class_facts hclass
  have hK : InK ps names K := fun n hn => ⟨honset n hn, hmoved n hn⟩
  have hgood : Good ps names := fun n hn => ⟨(hd n hn).1, (hd n hn).2, hmu n hn⟩
  have hgoodU := good_undamped hgood
  intro k
  induction k with
  | zero =>
    intro _
    refine ⟨rfl, .inr ⟨[State.zero], rfl, valid_zero names, fun j hj => ?_⟩⟩
    obtain rfl : j = 0 := by omega
    exact (staircase_zero hK).symm
  | succ k ih =>
    intro hk
    obtain ⟨heq, hres⟩ := ih (by omega)
    rcases hres with ⟨herr, j, hj, hj'⟩ | ⟨xs, hxs, hv, hgr⟩
    · simp only [runF, ← heq, herr, bind, Except.bind]
      exact ⟨trivial, .inl ⟨trivial, j, by omega, hj'⟩⟩
    have hxsU := heq.symm.trans hxs
    have hx : (xs.headD State.zero).grown = staircase ps names k := by
      have := hgr k le_rfl
      cases xs <;> simpa using this
    have hfed : fed (undampedPs ps) names F U (k + 1) = F (k + 1) xs := by
      simp [fed, hxsU]
    have hH : H2 ps names (k + 1) (F (k + 1) xs) := by
      rw [← hfed]
      exact h2At_H2 (h2 (k + 1) (by omega) hk)
    have hr' : ValidOrders names (F (k + 1) xs) := hfed ▸ hr (k + 1) (by omega) hk
    have step := round_eq (up := U (k + 1) xs) hgood hH hx (by omega)
    have hy := valid_round hp hr' hv step
    have h1 := runF_succ hxs step hnames hy
    have h2 := runF_succ hxsU (y := stepState ps names (k + 1) (F (k + 1) xs) (U (k + 1) xs)
      (xs.headD State.zero)) (by
        rw [← stepState_undamped]
        exact round_eq hgoodU (H2_undamped hgood hH) (by simpa [staircase_undamped] using hx) (by omega)) hnames hy
    refine ⟨h1.trans h2.symm, ?_⟩
    split at h1
    case isFalse hcap =>
      exact .inl ⟨h1, k, by omega, xs, _, hxs, step, by simpa using hcap⟩
    refine .inr ⟨_, h1, hy, fun j hj => ?_⟩
    by_cases hjk : j = k + 1
    · subst hjk
      rw [Nat.sub_self]
      rfl
    · have : k + 1 - j = (k - j) + 1 := by omega
      rw [this]
      simpa using hgr j (by omega)

/-! The class is not empty: two parameters, a stepping one moved at step 1 before its onset 2 and a zero-init one,
    both damped by an eps, sized at an envelope, with readings that differ from step to step (so the history is a real
    max) and K = 2. -/
namespace Witness

def lo : Scale := [[[("width", 1 / 2)]]]
def g2 : Scale := [[[("width", 1)]]]
def g3 : Scale := [[[("depth", 1), ("width", 1 / 2)]]]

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
theorem collapses : ∃ x, run ps ["a", "b"] readings (fun _ _ => false) 3 = .ok x ∧ x.grown = staircase ps ["a", "b"] 3 ∧
    x.history ("a", 0) = some (g2 ++ g3) := by
  have hmu : ∀ n ∈ ["a", "b"], Canonical (ps n).desc.mu :=
    fun n hn => ((by decide +kernel : ∀ n ∈ ["a", "b"], Normal (ps n).desc.mu) n hn).canonical
  obtain ⟨x, hx, hg, _⟩ := (staircase_collapse ps ["a", "b"] readings (fun _ _ => false) 2 hmu inClass).1 3 (by omega)
  have h : (run ps ["a", "b"] readings (fun _ _ => false) 3).map (·.history ("a", 0)) =
      .ok (some (g2 ++ g3)) := by decide +kernel
  rw [hx] at h
  exact ⟨x, hx, hg, Except.ok.inj h⟩

end Witness

end TensorEngine.Core.Time