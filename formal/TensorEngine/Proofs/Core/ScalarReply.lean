/- Contracts of the typed scalar reply, before text serialization. -/
import Mathlib.Tactic.Linarith
import TensorEngine.Proofs.Core.ScalarEntry
import TensorEngine.Proofs.Core.ScalarProject
import TensorEngine.Proofs.Core.ScalarSignals
import TensorEngine.Proofs.Core.ScalarTerm

namespace TensorEngine.Core.Scalar

/-- At each division in a defined computation, the operands' actual
    values satisfy the guard, not just the abstract signs at the output. -/
def Guards (p : Program) (env : Env) (v : Values) : Prop :=
  ∀ pre n post, p.nodes = pre ++ n :: post →
    let st := facts env pre
    (transfer env st n).safe →
      (n.op = .co "div" → ∀ y, v (n.args.getD 1 st.size) (some y) → y ≠ 0) ∧
      (n.op = .co "rsqrt" → ∀ y, v (n.args.getD 0 st.size) (some y) → 0 < y)

theorem guards_sound {p : Program} {env v K} (run : Executes K env p.nodes v) :
    Guards p env v := by
  intro pre n post eq st ok
  have model : Models st v := facts_sound (K := K) (fun l a r h => run l a (r ++ n :: post)
    (by simp [eq,h]))
  constructor
  · intro hn y hy
    simp only [transfer, hn] at ok
    exact divide_sound (model_sign model hy) ok
  · intro hn y hy
    simp only [transfer, hn] at ok
    exact rsqrt_sound (model_sign model hy) ok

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

/-- Python supplies value sets, aligned cells and row measurements. The
    activation laws and conversion, selection, grouping and alias premises
    are exactly those of Kernel, Exec, Coordinates and RowExecution. -/
structure Interpretation (p : Program) (e : Env) (masked empty : Bool) where
  kernel : Kernel
  cells : Functions
  values : Values
  exec : Executes kernel e p.nodes values
  coordinates : Coordinates cells p.nodes
  rows : ∀ i k b, normalized p.nodes.toArray p.labels = some (i,k,b) →
    ∀ x, values (p.nodes.length-1) x → RowExecution b masked empty x

/-- Every exposed field: the guarded range (including signs and bounds), placement,
    and the normalization flags of the final scalar instruction. A row quotient
    contributes its own interval, never a norm certificate. -/
structure Correct {p e m b} (r : Interpretation p e m b) (a : Summary) : Prop where
  allNodes : Models (facts e p.nodes) r.values
  guards : Guards p e r.values
  output : ∀ x, r.values (p.nodes.length-1) x → Contains a.value.range x
  placed : a.entries → p.arity = 1 ∧ AffineEntry (r.cells (p.nodes.length-1))
  origins : Backed (Origin e p.nodes) a.value
  signals :
    match normalized p.nodes.toArray p.labels with
    | some (_,_,sink) => a.value.floor = none ∧ a.value.dominated = false ∧ a.value.form = .other ∧
        ∀ x, r.values (p.nodes.length-1) x → a.value.safe →
          ∃ xs : List ℝ, xs ≠ [] ∧ (sink = true ∨ m = false ∨ b = false)
    | none =>
      let endFact := (facts e p.nodes).back?.getD top
      a.value.floor = endFact.floor ∧ a.value.dominated = endFact.dominated ∧ a.value.form = endFact.form

theorem analyze_sound {p e m b} (r : Interpretation p e m b) :
    Correct r (analyze p e m b) := by
  have h := facts_sound r.exec
  have out : ∀ x, r.values (p.nodes.length-1) x →
      Contains ((facts e p.nodes).back?.getD top).range x := by
    intro x hx
    rw [Array.back?_eq_getElem?, facts_size]
    exact h _ _ hx
  unfold analyze
  dsimp only
  split
  · rename_i i k sink eq
    refine ⟨h,guards_sound r.exec,fun x hx => (row_execution_sound (r.rows i k sink eq x hx)).1,
      by simp,⟨⟨by simp [rowFact],by simp [rowFact]⟩,by simp [rowFact]⟩,?_⟩
    rw [eq]
    refine ⟨rfl,rfl,rfl,?_⟩
    intro x hx safe
    obtain ⟨u,hu,_⟩ := (row_execution_sound (r.rows i k sink eq x hx)).2 safe
    exact ⟨_,List.ne_nil_of_mem hu,by simpa [rowFact,rowSafe,or_assoc] using safe⟩
  · rename_i no
    have none : normalized p.nodes.toArray p.labels = none := by
      cases eq : normalized p.nodes.toArray p.labels with
      | none => rfl
      | some v =>
        obtain ⟨i,k,s⟩ := v
        exact (no i k s eq).elim
    have backed : Backed (Origin e p.nodes) ((facts e p.nodes).back?.getD top) := by
      rw [Array.back?_eq_getElem?, facts_size]
      exact signals_sound e p.nodes _
    refine ⟨h,guards_sound r.exec,?_,keeps_sound r.coordinates p.labels p.arity,?_,?_⟩
    · intro x hx
      split <;> first | exact out x hx | skip
      split <;> first | exact out x hx | exact unknown_contains _
    · split <;> first | exact backed | skip
      split
      · exact ⟨⟨backed.floor,backed.dominated⟩,backed.rms⟩
      · exact backed
    · simp only [none]
      split <;> first | exact ⟨rfl,rfl,rfl⟩ | skip
      split <;> exact ⟨rfl,rfl,rfl⟩

end TensorEngine.Core.Scalar
