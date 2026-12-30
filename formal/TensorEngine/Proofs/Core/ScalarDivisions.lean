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

/-- A node's guard over any facts modelling the values: its division's divisor is nonzero, its root's operand
    positive. -/
theorem own_guard {env st v} {n : Node} (model : Models st v) (ok : (transfer env st n).safe = true) :
    (n.op = .co "div" → ∀ y, v (n.args.getD 1 st.size) (some y) → y ≠ 0) ∧
    (n.op = .co "rsqrt" → ∀ y, v (n.args.getD 0 st.size) (some y) → 0 < y) := by
  constructor
  · intro hn y hy
    simp only [transfer, hn] at ok
    exact divide_sound (model_sign model hy) ok
  · intro hn y hy
    simp only [transfer, hn] at ok
    exact rsqrt_sound (model_sign model hy) ok

theorem prefix_models {p : Program} {env v K} (run : Executes K env p.nodes v) {pre n post}
    (eq : p.nodes = pre ++ n :: post) : Models (facts env pre) v :=
  facts_sound (K := K) (fun l a r h => run l a (r ++ n :: post) (by simp [eq,h]))

theorem guards_sound {p : Program} {env v K} (run : Executes K env p.nodes v) :
    Guards p env v :=
  fun _ _ _ eq ok => own_guard (prefix_models run eq) ok

theorem models_bare {st : Array Fact} {v : Values} (h : Models st v) : Models (st.map Fact.bare) v := by
  intro i y hy
  have c := h i y hy
  unfold atNode at c ⊢
  cases e : st[i]? <;> simp_all [Fact.bare]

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
theorem extract_facts (env : Env) (ns : List Node) {i : Nat} (h : i ≤ ns.length) :
    (facts env ns).extract 0 i = facts env (ns.take i) := by
  apply Array.ext_getElem?
  intro j
  rw [Array.getElem?_extract, facts_size]
  by_cases lt : j < i
  · have whole : ns = ns.take i ++ ns.drop i := (List.take_append_drop i ns).symm
    rw [if_pos (by omega), Nat.zero_add]
    conv_lhs => rw [whole]
    exact facts_prefix env _ _ (by simp; omega)
  · rw [if_neg (by omega)]
    symm
    apply Array.getElem?_eq_none
    rw [facts_size]
    simp
    omega

theorem divisorsSafe_sound {p : Program} {K env v skip} (run : Executes K env p.nodes v)
    (ok : divisorsSafe env (facts env p.nodes) p.nodes skip = true) : Divisions p v (skip.map Prod.fst) := by
  intro pre n post eq ne
  have mem : (n, pre.length) ∈ p.nodes.zipIdx := List.mem_zipIdx_iff_getElem?.mpr (by simp [eq])
  have h := List.all_eq_true.mp ok _ mem
  simp only at h
  rcases Bool.or_eq_true_iff.mp h with own | rest
  · have st : (facts env p.nodes).extract 0 pre.length = facts env pre := by
      rw [extract_facts env _ (by simp [eq])]
      simp [eq]
    rw [st] at own
    have g := own_guard (models_bare (prefix_models run eq)) own
    simp only [Array.size_map, facts_size] at g
    exact g
  · cases skip with
    | none => simp at rest
    | some ws =>
      obtain ⟨w, s⟩ := ws
      simp only at rest
      rcases Bool.or_eq_true_iff.mp rest with weight | other
      · obtain ⟨_, at_⟩ := Bool.and_eq_true_iff.mp weight
        exact absurd (by simp [beq_iff_eq.mp at_]) ne
      · simp only [Bool.and_eq_true, Bool.not_eq_true'] at other
        obtain ⟨⟨⟨div, root⟩, -⟩, -⟩ := other
        constructor
        · intro hd
          simp [hd, Op.isDiv] at div
        · intro hr
          simp [hr, Op.isRsqrt] at root

/-- Node `a` is read by `w`, or is `w`. -/
inductive Feeds (ns : List Node) (w : Nat) : Nat → Prop
  | weight : Feeds ns w w
  | arg {i n a} : ns[i]? = some n → a ∈ n.args → Feeds ns w i → Feeds ns w a

private theorem set_marks {P : Nat → Prop} (acc : Array Bool) (k : Nat) (hk : P k)
    (h : ∀ j, acc.getD j false = true → P j) : ∀ j, (acc.setIfInBounds k true).getD j false = true → P j := by
  intro j hj
  simp only [Array.getD_eq_getD_getElem?, Array.getElem?_setIfInBounds] at hj h
  split at hj
  · subst_vars
    exact hk
  · exact h j hj

theorem ancestors_feeds {ns : List Node} {w j : Nat} (h : (ancestors ns w).getD j false = true) : Feeds ns w j := by
  let P := fun acc : Array Bool => ∀ j, acc.getD j false = true → Feeds ns w j
  have init : P ((Array.replicate ns.length false).setIfInBounds w true) :=
    set_marks _ w .weight fun j hj => by
      simp only [Array.getD_eq_getD_getElem?, Array.getElem?_replicate] at hj
      split at hj <;> simp at hj
  have step : ∀ l : List (Node × Nat), (∀ p ∈ l, ns[p.2]? = some p.1) → ∀ acc, P acc →
      P (l.foldr (fun (n, i) acc => if acc.getD i false then n.args.foldl (·.setIfInBounds · true) acc else acc)
        acc) := by
    intro l
    induction l with
    | nil => exact fun _ _ h => h
    | cons p l ih =>
      intro mem acc h
      have rest := ih (fun q hq => mem q (List.mem_cons_of_mem _ hq)) acc h
      simp only [List.foldr_cons]
      split
      · rename_i marked
        have fi := rest _ marked
        have get := mem p List.mem_cons_self
        have args : ∀ (as : List Nat), (∀ a ∈ as, a ∈ p.1.args) → ∀ acc, P acc →
            P (as.foldl (·.setIfInBounds · true) acc) := by
          intro as
          induction as with
          | nil => exact fun _ _ h => h
          | cons a as ih' =>
            intro sub acc h
            exact ih' (fun b hb => sub b (List.mem_cons_of_mem _ hb)) _
              (set_marks _ a (.arg get (sub a List.mem_cons_self) fi) h)
        exact args _ (fun _ h => h) _ rest
      · exact rest
  exact step _ (fun p hp => by
    obtain ⟨n, i⟩ := p
    exact List.mem_zipIdx_iff_getElem?.mp hp) _ init j h

/-- Node `i`'s own guard: its transfer over the facts before it, their failures forgotten. -/
def Own (e : Env) (ns : List Node) (i : Nat) : Prop :=
  ∃ n, ns[i]? = some n ∧ (transfer e ((facts e (ns.take i)).map Fact.bare) n).safe = true

/-- Every node passes its own guard, but a row weight `w` and the nodes after its scores `s` that it reads. -/
def Contained (e : Env) (ns : List Node) (skip : Option (Nat × Nat)) : Prop :=
  ∀ i < ns.length, Own e ns i ∨ ∃ w s, skip = some (w, s) ∧ (i = w ∨ s < i ∧ Feeds ns w i)

theorem contained_of {e ns skip} (ok : divisorsSafe e (facts e ns) ns skip = true) : Contained e ns skip := by
  intro i lt
  have mem : (ns[i], i) ∈ ns.zipIdx := List.mem_zipIdx_iff_getElem?.mpr (by simp)
  have h := List.all_eq_true.mp ok _ mem
  simp only at h
  rcases Bool.or_eq_true_iff.mp h with own | rest
  · rw [extract_facts e ns lt.le] at own
    exact .inl ⟨_, by simp [lt], own⟩
  · cases skip with
    | none => simp at rest
    | some ws =>
      obtain ⟨w, s⟩ := ws
      simp only at rest
      rcases Bool.or_eq_true_iff.mp rest with weight | other
      · exact .inr ⟨w, s, rfl, .inl (beq_iff_eq.mp (Bool.and_eq_true_iff.mp weight).2).symm⟩
      · simp only [Bool.and_eq_true, decide_eq_true_eq] at other
        exact .inr ⟨w, s, rfl, .inr ⟨other.1.2, ancestors_feeds (by simpa using other.2)⟩⟩

theorem Contained.any {e ns} (h : Contained e ns none) (skip : Option (Nat × Nat)) : Contained e ns skip :=
  fun i lt => (h i lt).imp_right fun ⟨_, _, no, _⟩ => nomatch no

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
