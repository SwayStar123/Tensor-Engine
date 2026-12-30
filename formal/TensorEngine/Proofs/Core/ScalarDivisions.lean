/- The divisor guard's meaning: every division's divisor and every reciprocal root's operand is nonzero (positive) in
   every execution, a row weight's by its row's denominator. -/
import TensorEngine.Proofs.Core.ScalarKeys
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

/-- At every node but `skip`, each value of a division's divisor is nonzero and each of a reciprocal root's operand
    positive: the divisor guard's meaning, for the whole program and not only its root. -/
def Divisions (p : Program) (v : Values) (skip : Option Nat) : Prop :=
  ∀ pre n post, p.nodes = pre ++ n :: post → skip ≠ some pre.length →
    (n.op = .co "div" → ∀ y, v (n.args.getD 1 pre.length) (some y) → y ≠ 0) ∧
    (n.op = .co "rsqrt" → ∀ y, v (n.args.getD 0 pre.length) (some y) → 0 < y)

theorem facts_prefix (env : Env) (l r : List Node) {i} (h : i < l.length) :
    (facts env (l ++ r))[i]? = (facts env l)[i]? := by
  induction r using List.reverseRecOn with
  | nil => simp
  | append_singleton r x ih =>
    have push : facts env (l ++ (r ++ [x])) =
        (facts env (l ++ r)).push (transfer env (facts env (l ++ r)) x) := by
      simp [facts, ← List.append_assoc, List.foldl_append]
    have ne : i ≠ (facts env (l ++ r)).size := by
      rw [facts_size]
      simp
      omega
    simp only [push, Array.getElem?_push, ne, ite_false, ih]

theorem facts_at (env : Env) (pre post : List Node) (n : Node) :
    atNode (facts env (pre ++ n :: post)) pre.length = transfer env (facts env pre) n := by
  have split : pre ++ n :: post = (pre ++ [n]) ++ post := by simp
  have push : facts env (pre ++ [n]) = (facts env pre).push (transfer env (facts env pre) n) := by
    simp [facts, List.foldl_append]
  rw [atNode, split, facts_prefix env _ _ (by simp), push, Array.getElem?_push, facts_size]
  simp

/-- `divisorsSafe`: every division and reciprocal root but the skipped division is guarded in every execution. -/
theorem divisorsSafe_sound {p : Program} {K env v skip} (run : Executes K env p.nodes v)
    (ok : divisorsSafe (facts env p.nodes) p.nodes skip = true) : Divisions p v skip := by
  intro pre n post eq ne
  have mem : (n, pre.length) ∈ p.nodes.zipIdx := List.mem_zipIdx_iff_getElem?.mpr (by simp [eq])
  have h := List.all_eq_true.mp ok _ mem
  simp only at h
  rw [eq, facts_at] at h
  have size : (facts env pre).size = pre.length := facts_size env pre
  rcases Bool.or_eq_true_iff.mp h with safe | rest
  · have g := guards_sound run pre n post eq safe
    simp only [size] at g
    exact g
  · obtain ⟨root, div⟩ := Bool.and_eq_true_iff.mp rest
    constructor
    · intro hd
      simp only [hd, Op.isDiv, Bool.not_true, Bool.false_or, beq_iff_eq] at div
      exact absurd div ne
    · intro hr
      simp [hr, Op.isRsqrt] at root

/-- A row's denominator entry: the sum of exp (z - m) over its row's real logits z, m their maximum, under the
    kernel's exponential (nonnegative, one at zero). `present` is the evidence that the row has a real logit. -/
structure RowSum (present : Prop) (y : ℝ) where
  logits : List ℝ
  exp : ℝ → ℝ
  nn : ∀ t, 0 ≤ exp t
  atZero : exp 0 = 1
  nonempty : present → logits ≠ []
  value : ∀ m ∈ logits, (∀ a ∈ logits, a ≤ m) → y = (logits.map fun z => exp (z - m)).sum

theorem RowSum.pos {P : Prop} {y : ℝ} (r : RowSum P y) (h : P) : 0 < y := by
  obtain ⟨m, hm, top, pos⟩ := softmax_safe (masked := false) (empty := true) (sink := false) r.logits
    (fun _ => r.nonempty h) r.exp r.nn r.atZero rfl
  rw [r.value m hm top]
  exact pos

/-- A division `quotient` reads as a row weight has the row's denominator as its divisor; no reciprocal root is one. -/
theorem quotient_shape {ns : Array Node} {w a d : Nat} {n : Node} (h : quotient ns w = some (a,d))
    (hn : ns[w]? = some n) : (n.op = .co "div" → ∃ x, n.args = [x, d]) ∧ n.op ≠ .co "rsqrt" := by
  obtain ⟨op, args⟩ := n
  have lt := (Array.getElem?_eq_some_iff.mp hn).1
  unfold quotient at h
  rw [show ns.size = (ns.size - 1) + 1 by omega, productFactors, hn] at h
  constructor
  · rintro rfl
    rcases args with _ | ⟨x, _ | ⟨d', _ | ⟨_, _⟩⟩⟩ <;> simp [inverse, hn] at h
    refine ⟨x, ?_⟩
    cases hx : productFactors ns (ns.size - 1) x with
    | none => simp [hx] at h
    | some fs => rcases fs with _ | ⟨f | f, _ | ⟨g, rest⟩⟩ <;> simp_all
  · rintro rfl
    simp [inverse, hn] at h

theorem rowAt_quotient {ns : Array Node} {reads w r} (h : rowAt ns reads w = some r) :
    ∃ a d, quotient ns w = some (a,d) := by
  simp only [rowAt, Option.bind_eq_bind] at h
  cases hq : quotient ns w with
  | none => simp [hq] at h
  | some q => exact ⟨q.1, q.2, rfl⟩

/-- A row weight's own division, if any, divides by a positive row sum: every division is then guarded. -/
theorem divisions_of_weight {p : Program} {v : Values} {w : Nat} {r}
    (skip : Divisions p v (some w)) (row : rowAt p.nodes.toArray (readNodes p.nodes.toArray p.labels) w = some r)
    (pos : ∀ x d, p.nodes.toArray[w]? = some ⟨.co "div", [x, d]⟩ → ∀ y, v d (some y) → 0 < y) :
    Divisions p v none := by
  intro pre n post eq _
  by_cases hw : pre.length = w
  · have get : p.nodes.toArray[w]? = some n := by
      rw [← hw]
      simp [eq]
    obtain ⟨a, d, hq⟩ := rowAt_quotient row
    obtain ⟨shape, notRoot⟩ := quotient_shape hq get
    refine ⟨fun hd y hy => ?_, fun hr => absurd hr notRoot⟩
    obtain ⟨x, args⟩ := shape hd
    obtain ⟨op, as⟩ := n
    simp only at hd args
    subst hd args
    exact (pos x d get y hy).ne'
  · exact skip pre n post eq (by simpa [eq_comm] using hw)

end TensorEngine.Core.Scalar
