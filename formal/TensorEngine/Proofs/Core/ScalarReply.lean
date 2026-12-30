/- Contracts of the typed scalar reply, before text serialization. -/
import Mathlib.Tactic.Linarith
import TensorEngine.Proofs.Core.ScalarDivisions
import TensorEngine.Proofs.Core.ScalarEntry
import TensorEngine.Proofs.Core.ScalarForm
import TensorEngine.Proofs.Core.ScalarProject
import TensorEngine.Proofs.Core.ScalarSignals

namespace TensorEngine.Core.Scalar

/-- The wrapper binds the row to this normalizer's axis, the finite input
    entries and any extra logit. Unknown coverage is not a finite witness. -/
structure RowExecution (sink masked empty : Bool) (x : Option ℝ) where
  logits : List ℝ
  exp : ℝ → ℝ
  nn : ∀ t, 0 ≤ exp t
  atZero : exp 0 = 1
  sinkSlot : sink → logits ≠ []
  plain : masked = false → logits ≠ []
  witness : empty = false → logits ≠ []
  value : ∀ m ∈ logits, (∀ a ∈ logits, a ≤ m) →
    let weights := logits.map (fun z => exp (z-m))
    ∃ a : ℝ, (a = 0 ∨ a ∈ weights) ∧ x = some (a / weights.sum)

theorem row_execution_sound {sink masked empty x} (r : RowExecution sink masked empty x) :
    Contains (rowFact sink masked empty).range x ∧
    ((rowFact sink masked empty).safe → ∃ m ∈ r.logits, (∀ a ∈ r.logits, a ≤ m) ∧
      0 < (r.logits.map (fun z => r.exp (z-m))).sum) := by
  by_cases ok : rowSafe masked empty sink
  · have ne : (sink ∨ ¬masked ∨ ¬empty) → r.logits ≠ [] := by
      rintro (s | m | e)
      · exact r.sinkSlot s
      · exact r.plain (by simpa using m)
      · exact r.witness (by simpa using e)
    have pos := softmax_safe r.logits ne r.exp r.nn r.atZero ok
    refine ⟨?_,fun _ => pos⟩
    obtain ⟨m,hm,mx,den⟩ := pos
    obtain ⟨a,member,hx⟩ := r.value m hm mx
    let weights := r.logits.map fun z => r.exp (z-m)
    have positive : ∀ t ∈ weights, 0 ≤ t := by
      intro t ht
      obtain ⟨y,_,rfl⟩ := List.mem_map.mp ht
      exact r.nn _
    have bound : 0 ≤ a ∧ a ≤ weights.sum := by
      rcases member with rfl | ha
      · exact ⟨le_rfl,den.le⟩
      have ha' : a ∈ weights := ha
      refine ⟨positive _ ha', ?_⟩
      obtain ⟨l,u,e⟩ := List.append_of_mem ha'
      rw [e, List.sum_append, List.sum_cons]
      rw [e] at positive
      have hl := List.sum_nonneg (l := l) (fun t h => positive t (by simp [h]))
      have hu := List.sum_nonneg (l := u) (fun t h => positive t (by simp [h]))
      linarith
    have low := div_nonneg bound.1 den.le
    have high := (div_le_one den).2 bound.2
    rw [hx]
    simp only [rowFact, ok, ite_true]
    exact ⟨rfl,⟨fun _ => low,by simp,by simp,by simp⟩,by simpa using And.intro low high⟩
  · simp [rowFact, ok, unknown_contains]

/-- A normalised program's row is the one at its weight node. -/
theorem normalized_weight {ns : Array Node} {ls : Array (List Nat)} {r} (h : normalized ns ls = some r) :
    normalizedRow ns ls (weightOf ns) = some r := by
  unfold normalized at h
  unfold weightOf
  cases hb : ns.back? with
  | none => simp [hb] at h
  | some n =>
    simp only [hb, Option.bind_eq_bind, Option.bind_some] at h ⊢
    split at h
    · obtain ⟨a, -, h⟩ := Option.bind_eq_some_iff.mp h
      split at h
      · obtain ⟨row, hr, h⟩ := Option.bind_eq_some_iff.mp h
        obtain ⟨_, -, h⟩ := Option.bind_eq_some_iff.mp h
        obtain ⟨_, -, h⟩ := Option.bind_eq_some_iff.mp h
        obtain ⟨b, -, h⟩ := Option.bind_eq_some_iff.mp h
        split at h
        · simp only [Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at h
          obtain ⟨_, -, _, -, _, -, _, -, _, -, rfl⟩ := h
          exact hr
        · simp at h
      · simp at h
    · rename_i other
      obtain ⟨row, hr, h⟩ := Option.bind_eq_some_iff.mp h
      simp only [Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at h
      obtain ⟨_, -, rfl⟩ := h
      split
      · rename_i c w e
        exact absurd (Option.some.inj e) (other c w)
      · exact hr

/-- Python supplies value sets, aligned cells and row measurements. The
    activation laws and conversion, selection, grouping and alias premises
    are exactly those of Kernel, Exec, Coordinates, RowExecution and RowSum. -/
structure Interpretation (p : Program) (e : Env) (masked empty : Bool) where
  kernel : Kernel
  cells : Functions
  values : Values
  exec : Executes kernel e p.nodes values
  coordinates : Coordinates cells p.nodes
  rows : ∀ i k b, normalized p.nodes.toArray p.labels = some (i,k,b) →
    ∀ x, values (p.nodes.length-1) x → RowExecution b masked empty x
  divisors : ∀ s k sink x d, normalizedRow p.nodes.toArray p.labels (weightOf p.nodes.toArray) = some (s,k,sink) →
    p.nodes.toArray[weightOf p.nodes.toArray]? = some ⟨.co "div", [x, d]⟩ → ∀ y, values d (some y) →
    RowSum (rowSafe masked empty sink = true ∨ ∀ z, values s z → z ≠ none) y

/-- The row weight's own division is guarded by its row, every other one by `divisorsSafe`. -/
theorem divisions_of_row {p e m b} (r : Interpretation p e m b) {s k sink}
    (skip : Divisions p r.values (some (weightOf p.nodes.toArray)))
    (row : normalizedRow p.nodes.toArray p.labels (weightOf p.nodes.toArray) = some (s,k,sink))
    (present : rowSafe m b sink = true ∨ ∀ z, r.values s z → z ≠ none) :
    Divisions p r.values none :=
  divisions_of_weight skip row fun x d get y hy => (r.divisors s k sink x d row get y hy).pos present

/-- The flag is exactly a dominance seed over the facts (not over executions). -/
theorem anyDominated_iff (e : Env) (ns : List Node) :
    anyDominated (facts e ns) = true ↔ Origin e ns .dominated := by
  constructor
  · intro h
    obtain ⟨i, lt, hi⟩ := Array.any_eq_true.mp h
    have b := (signals_sound e ns i).dominated
    simp only [atNode, Array.getElem?_eq_getElem lt, Option.getD_some] at b
    exact b hi
  · rintro ⟨pre, n, post, rfl, seed⟩
    have at_ := facts_at e pre post n
    have lt : pre.length < (facts e (pre ++ n :: post)).size := by simp [facts_size]
    refine Array.any_eq_true.mpr ⟨pre.length, lt, ?_⟩
    have hd : (transfer e (facts e pre) n).dominated = true := by
      obtain ⟨op, args⟩ := n
      cases op with
      | clamp q =>
        obtain ⟨z, pos⟩ := seed
        simp only [List.getD_eq_getElem?_getD] at z
        simp [transfer, normFloor, z, pos]
      | co fn =>
        by_cases hf : fn = "rsqrt"
        · subst hf
          obtain ⟨k, rms, hform, hz⟩ := seed
          simp only [List.getD_eq_getElem?_getD] at hform
          simp [transfer, reciprocalRoot, hform, hz]
        · simp [Seed, hf] at seed
      | _ => simp [Seed] at seed
    simp only [atNode, Array.getElem?_eq_getElem lt, Option.getD_some] at at_
    rw [at_]
    exact hd

/-- Every exposed field: the guarded range (including signs and bounds), placement,
    and the normalization flags of the final scalar instruction. A row quotient
    contributes its own interval, never a norm certificate. `safe` guards every `div` node's divisor and every
    reciprocal root's operand but the row weight's, and every node's own guard but its row weight's computation.
    `dominated` is provenance only: it holds exactly when some clamp or reciprocal root has a seed (`Seed`) over the
    facts' zero-slice bits. Those bits carry zero inputs' slices through the transfer rules but miss slices an op
    creates (`x - x`), and have no execution semantics: that no flag means no epsilon-set normaliser is not proved
    (the derivation states `zero slices tracked`). -/
structure Correct {p e m b} (r : Interpretation p e m b) (a : Summary) : Prop where
  allNodes : Models (facts e p.nodes) r.values
  guards : Guards p e r.values
  divisions : a.value.safe → Divisions p r.values none
  nodes : a.value.safe → Contained e p.nodes (rowSkip p.nodes.toArray p.labels)
  output : ∀ x, r.values (p.nodes.length-1) x → Contains a.value.range x
  placed : a.entries → p.arity = 1 ∧ AffineEntry (r.cells (p.nodes.length-1))
  origins : Carries (Origin e p.nodes) a.value
  spelled : a.value.form = .normalized → Spells p.nodes (p.nodes.length-1) .normalized
  dominated : a.value.dominated = true ↔ Origin e p.nodes .dominated
  signals :
    match normalized p.nodes.toArray p.labels with
    | some (_,_,sink) => a.value.floor = none ∧ a.value.form = .other ∧
        ∀ x, r.values (p.nodes.length-1) x → a.value.safe →
          ∃ xs : List ℝ, xs ≠ [] ∧ (sink = true ∨ m = false ∨ b = false)
    | none =>
      let endFact := (facts e p.nodes).back?.getD top
      a.value.floor = endFact.floor ∧ a.value.form = endFact.form

theorem analyze_sound {p e m b} (r : Interpretation p e m b) :
    Correct r (analyze p e m b) := by
  have h := facts_sound r.exec
  have out : ∀ x, r.values (p.nodes.length-1) x →
      Contains ((facts e p.nodes).back?.getD top).range x := by
    intro x hx
    rw [Array.back?_eq_getElem?, facts_size]
    exact h _ _ hx
  have dom := anyDominated_iff e p.nodes
  unfold analyze
  dsimp only
  split
  · rename_i i k sink eq
    refine ⟨h,guards_sound r.exec,?_,fun safe => contained_of (Bool.and_eq_true_iff.mp safe).2,
      fun x hx => (row_execution_sound (r.rows i k sink eq x hx)).1,
      by simp,⟨by simp [rowFact],dom.mp⟩,by simp [rowFact],dom,?_⟩
    · intro safe
      obtain ⟨row, ok⟩ := Bool.and_eq_true_iff.mp safe
      have d := divisorsSafe_sound r.exec ok
      simp only [rowSkip, normalized_weight eq, Option.map_some] at d
      exact divisions_of_row r d (normalized_weight eq) (.inl (by simpa [rowFact] using row))
    rw [eq]
    refine ⟨rfl,rfl,?_⟩
    intro x hx safe
    have row : (rowFact sink m b).safe := (Bool.and_eq_true_iff.mp safe).1
    obtain ⟨u,hu,_⟩ := (row_execution_sound (r.rows i k sink eq x hx)).2 row
    exact ⟨_,List.ne_nil_of_mem hu,by simpa [rowFact,rowSafe,or_assoc] using row⟩
  · rename_i no
    have noRow : normalized p.nodes.toArray p.labels = none := by
      cases eq : normalized p.nodes.toArray p.labels with
      | none => rfl
      | some v =>
        obtain ⟨i,k,s⟩ := v
        exact (no i k s eq).elim
    have backed : Carries (Origin e p.nodes) ((facts e p.nodes).back?.getD top) := by
      rw [Array.back?_eq_getElem?, facts_size]
      exact signals_sound e p.nodes _
    have whole : ∀ t : Fact, t.safe && divisorsSafe e (facts e p.nodes) p.nodes none →
        Divisions p r.values none := fun _ ok => divisorsSafe_sound r.exec (Bool.and_eq_true_iff.mp ok).2
    have spelled : ((facts e p.nodes).back?.getD top).form = .normalized →
        Spells p.nodes (p.nodes.length-1) .normalized := fun f =>
      facts_spelled e p.nodes (p.nodes.length-1) .normalized (by rwa [Array.back?_eq_getElem?, facts_size] at f)
    refine ⟨h,guards_sound r.exec,?_,?_,?_,keeps_sound r.coordinates p.labels p.arity,?_,?_,dom,?_⟩
    · split
      · rename_i weights data last
        split
        · rename_i scores k' sink' row
          intro safe
          simp only [Bool.and_eq_true] at safe
          have w : weightOf p.nodes.toArray = weights := by simp [weightOf, last]
          rw [← w] at row safe
          refine divisions_of_row r (by simpa using divisorsSafe_sound r.exec safe.2) row (.inr fun z hz => ?_)
          rintro rfl
          have c := h _ _ hz
          simp only [Contains, safe.1.1.1.2] at c
          exact Bool.noConfusion c
        · exact whole _
      · exact whole _
    · have whole : ∀ t : Fact, t.safe && divisorsSafe e (facts e p.nodes) p.nodes none →
          Contained e p.nodes (rowSkip p.nodes.toArray p.labels) :=
        fun _ ok => (contained_of (Bool.and_eq_true_iff.mp ok).2).any _
      split
      · rename_i weights data last
        split
        · rename_i scores k' sink' row
          intro safe
          simp only [Bool.and_eq_true] at safe
          have w : weightOf p.nodes.toArray = weights := by simp [weightOf, last]
          have skip : rowSkip p.nodes.toArray p.labels = some (weights, scores) := by simp [rowSkip, w, row]
          rw [skip]
          exact contained_of safe.2
        · exact whole _
      · exact whole _
    · intro x hx
      split <;> first | exact out x hx | skip
      split <;> first | exact out x hx | exact unknown_contains _
    · split <;> first | exact ⟨backed.floor,dom.mp⟩ | skip
      split
      · exact ⟨backed.floor,dom.mp⟩
      · exact ⟨backed.floor,dom.mp⟩
    · split <;> first | exact spelled | skip
      split
      · exact spelled
      · exact spelled
    · simp only [noRow]
      split <;> first | exact ⟨rfl,rfl⟩ | skip
      split <;> exact ⟨rfl,rfl⟩

end TensorEngine.Core.Scalar
