/- The product DAG sent by defn.scalar.powers. Each edge reads the consumer coordinate
   projected onto an operand's physical axes, including singleton zeros. -/
import Mathlib.Algebra.BigOperators.Group.List.Basic
import TensorEngine.Core.ScalarPowers
import TensorEngine.Proofs.Core.ScalarReply

namespace TensorEngine.Core.Scalar.Powers

/-- A real, the hidden sentinel (-∞), or an undefined result such as 0 * -∞. -/
abbrev EntryValue := Option (Option ℝ)
abbrev Entries := Nat → EntryValue → Prop

def RealEntry (x : EntryValue) := ∃ a : ℝ, x = some (some a)

def Admits (d : Domain) (x : EntryValue) : Prop :=
  match d with
  | .real => RealEntry x
  | .masked => x ≠ none
  | .unknown => True

/-- Only the behavior relevant to transporting hidden entries. The arithmetic
    implication is the finite-intermediate premise, not a floating-point theorem. -/
def Produces (ports : Array Domain) (v : Entries) (n : Node) (x : EntryValue) : Prop :=
  match flow n.op with
  | .input k => Admits (readDomain ports k) x
  | .mask => x = some none
  | .copy => RealEntry x ∨ ∃ i ∈ n.args, v i x
  | .indicator => x = some (some 0) ∨ x = some (some 1)
  | .arithmetic => (∀ i ∈ n.args, ∀ y, v i y → RealEntry y) → RealEntry x
  | .unknown => True

private theorem propagate_sound {ports st v n x}
    (prev : ∀ i, ∀ y, v i y → Admits (readDomain st i) y)
    (step : Produces ports v n x) : Admits (propagate ports st n) x := by
  unfold propagate
  dsimp only
  split
  · trivial
  rename_i valid
  have known : ∀ i ∈ n.args, readDomain st i ≠ .unknown := by
    intro i hi e
    exact valid (List.any_eq_true.mpr ⟨i,hi,by rw [e]; rfl⟩)
  have real : (n.args.all fun i => readDomain st i == .real) →
      ∀ i ∈ n.args, ∀ y, v i y → RealEntry y := by
    intro all i hi y h
    have eq := List.all_eq_true.mp all i hi
    have e : readDomain st i = .real := by
      cases h : readDomain st i <;> rw [h] at eq <;> first | rfl | contradiction
    simpa [Admits, e] using prev i y h
  unfold Produces at step
  cases h : flow n.op <;> simp only [h] at step <;> try dsimp only
  · exact step
  · simp [Admits, step]
  · split
    · rename_i all
      exact step.elim id fun ⟨i,hi,hx⟩ => real all i hi x hx
    · rcases step with ⟨a,rfl⟩ | ⟨i,hi,hx⟩
      · simp [Admits]
      have h := prev i x hx
      have ne := known i hi
      cases e : readDomain st i <;> simp [e,Admits,RealEntry] at ne h ⊢
      · obtain ⟨a,rfl⟩ := h
        simp
      · exact h
  · rcases step with rfl | rfl <;> simp [Admits,RealEntry]
  · split
    · exact step (real ‹_›)
    · trivial
  · trivial

private theorem domains_sound {ns : List Node} {ports v}
    (steps : ∀ l n r, ns = l ++ n :: r → ∀ x, v l.length x → Produces ports v n x) :
    (domains ports ns).size = ns.length ∧
    ∀ i, ∀ x, v i x → Admits (readDomain (domains ports ns) i) x := by
  induction ns using List.reverseRecOn with
  | nil => exact ⟨rfl, fun i x _ => by simp [readDomain,domains,Admits]⟩
  | append_singleton pre n ih =>
    obtain ⟨size,ok⟩ := ih (fun l a r eq => steps l a (r ++ [n]) (by simp [eq]))
    simp only [domains, List.foldl_append, List.foldl_cons, List.foldl_nil] at *
    refine ⟨by simp [size], fun i x h => ?_⟩
    unfold readDomain
    rw [Array.getElem?_push,size]
    split
    · subst i
      exact propagate_sound ok (steps pre n [] rfl x h)
    exact ok i x h

/-- The non-row case holds at every node. The row case uses the same visible-logit
    execution and coverage as Scalar.analyze, not finiteness of the hidden logits. -/
theorem domain_sound {ports} {p : Program} {m e} {v : Entries}
    (steps : normalized p.nodes.toArray p.labels = none →
      ∀ l n r, p.nodes = l ++ n :: r → ∀ x, v l.length x → Produces ports v n x)
    (row : ∀ i k b, normalized p.nodes.toArray p.labels = some (i,k,b) →
      ∀ x, v (p.nodes.length-1) x → ∃ y, x = some y ∧ Nonempty (RowExecution b m e y))
    {x} (hx : v (p.nodes.length-1) x) : Admits (domain ports p m e) x := by
  unfold domain
  split
  · trivial
  split
  · rename_i i k b eq
    split
    · rename_i safe
      obtain ⟨y,rfl,⟨r⟩⟩ := row i k b eq x hx
      have h := (row_execution_sound r).1
      cases y with
      | none => simp [Contains,rowFact,safe] at h
      | some a => exact ⟨a,rfl⟩
    · trivial
  · exact (domains_sound (steps ‹_›)).2 _ x hx

private theorem pick_map (xs ys : List Nat) (i : Nat) :
    pick xs (pick ys i) = pick (ys.map (pick xs)) i := by
  cases i with
  | zero => rfl
  | succ i =>
    simp only [pick, List.getElem?_map]
    cases ys[i]? <;> rfl

theorem project_compose (p q : Projection) (x : List Nat) :
    project (compose p q) x = project q (project p x) := by
  cases p <;> cases q <;> simp [compose, project, Function.comp_def, pick_map]

variable {M : Type} [CommMonoid M]
abbrev Values (M : Type) := Nat → List Nat → M

/-- All axes of a projected port have width one. The run, if present, must
    bind the one axis left by the fixed labels in its recorded physical rank. -/
def Admissible (v : View) : Prop :=
  v.widths.length = v.axes.length ∧ (∀ i ∈ v.axes, i ≤ v.outRank) ∧ v.widths.count 0 ≤ 1 ∧
  (∀ w ∈ v.widths, w ≤ 1) ∧ (∀ r ∈ v.rank, r = v.widths.length) ∧
  (0 ∈ v.widths → ∃ r, v.rank = some r ∧ r - (v.widths.length - v.widths.count 0) = 1)

theorem valid_sound (p : View) (h : p.valid) : Admissible p := by
  obtain ⟨rank, ws, n, axes⟩ := p
  simp only [Admissible]
  simp only [View.valid, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨len, bounds⟩, runs⟩, widths⟩, size⟩ := h
  refine ⟨len, bounds, runs, widths, ?_, ?_⟩
  · cases rank <;> simp_all
  · intro present
    have pos := List.count_pos_iff.mpr present
    have le := List.count_le_length (a := 0) (l := ws)
    cases rank with
    | none => simp [present] at size
    | some r =>
      simp at size
      exact ⟨r, rfl, by omega⟩

def rowValue (v : Values M) (x : List Nat) (es : Row) : M :=
  (es.map fun e => v e.1 (project e.2.2 x) ^ e.2.1).prod

def evaluate (v : Values M) (x : List Nat) (args : Product) : M :=
  (args.map fun a => rowValue v (project a.1.projection x) a.2).prod

def factor (v : Values M) (x : List Nat) (s : Table) (i : Nat) : M :=
  v i (project (get s i).2 x) ^ (get s i).1

def value (v : Values M) (x : List Nat) (s : Table) : M :=
  ((List.range s.size).map (factor v x s)).prod

private theorem change_one (f g : Nat → M) (a : M) (i : Nat) (same : ∀ j, i ≠ j → g j = f j)
    (changed : g i = f i * a) (n : Nat) (hi : i < n) :
    ((List.range n).map g).prod = ((List.range n).map f).prod * a := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [List.prod_range_succ, List.prod_range_succ]
    by_cases h : i = n
    · subst i
      rw [List.map_congr_left (f := g) (g := f) (l := List.range n)
        (fun j hj => same j (List.mem_range.mp hj).ne'), changed, mul_assoc]
    · rw [ih (by omega), same _ h, mul_right_comm]

private theorem send_sound (v : Values M) (x : List Nat) (p : Projection) (es : Row) {s t : Table}
    (ok : send s p es = some t) :
    t.size = s.size ∧ value v x t = value v x s * rowValue v (project p x) es := by
  induction es generalizing s with
  | nil =>
    simp only [send, Option.some.injEq] at ok
    subst t
    simp [rowValue]
  | cons e es ih =>
    obtain ⟨i,n,q⟩ := e
    rw [send] at ok
    split at ok
    · rename_i hi
      dsimp only at ok
      split at ok
      · rename_i guard
        let u := s.set i (s[i].1 + n, compose p q)
        have update : value v x u = value v x s * v i (project q (project p x)) ^ n := by
          unfold value
          rw [show u.size = s.size by simp [u]]
          apply change_one _ _ _ i _ _ _ hi
          · intro j h
            simp [factor, get, u, h]
          · simp only [factor, get, u, Array.getElem?_set, ite_true, Option.getD_some,
              Array.getElem?_eq_getElem hi, pow_add, project_compose]
            rcases guard.2 with z | eq
            · simp [z]
            · rw [eq, project_compose]
        obtain ⟨size, val⟩ := ih (s := u) ok
        refine ⟨by simpa [u] using size, ?_⟩
        rw [val, update, mul_assoc]
        simp [rowValue]
      · contradiction
    · contradiction

private theorem merge_sound (v : Values M) (x : List Nat) (args : Product) {s t : Table}
    (ok : merge s args = some t) :
    (∀ a ∈ args, Admissible a.1) ∧ t.size = s.size ∧
    value v x t = value v x s * evaluate v x args := by
  induction args generalizing s with
  | nil =>
    simp only [merge, Option.some.injEq] at ok
    subst t
    simp [evaluate]
  | cons a rest ih =>
    obtain ⟨p, row⟩ := a
    rw [merge] at ok
    split at ok
    · rename_i good
      rw [Option.bind_eq_some_iff] at ok
      obtain ⟨u, sent, done⟩ := ok
      obtain ⟨su, vu⟩ := send_sound v x _ _ sent
      obtain ⟨valid, st, vt⟩ := ih done
      refine ⟨by simpa only [List.forall_mem_cons] using And.intro (valid_sound p good) valid, st.trans su, ?_⟩
      rw [vt, vu, mul_assoc]
      simp [evaluate]
    · contradiction

/-- At every coordinate the returned row represents precisely the product of the
    projected operand rows. Hence the row can itself be reused as a factor. -/
theorem collect_sound {n : Nat} {args : Product} {s : Table} {bits : Bool × Bool}
    (ok : answer n args = some (s, bits)) (v : Values M) (x : List Nat) :
    (∀ a ∈ args, Admissible a.1) ∧ s.size = n ∧ rowValue v x (summary s) = evaluate v x args := by
  rw [answer, Option.map_eq_some_iff] at ok
  obtain ⟨t, collected, eq⟩ := ok
  cases eq
  obtain ⟨valid, sz, val⟩ := merge_sound v x _ collected
  have init : value v x (Array.replicate n (0, none)) = 1 := by
    unfold value
    apply List.prod_eq_one
    intro a ha
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp ha
    have lt : i < n := by simpa using List.mem_range.mp hi
    simp [factor, get, lt]
  rw [init, one_mul] at val
  refine ⟨valid, by simpa using sz, ?_⟩
  simp only [rowValue, summary, List.map_map, Function.comp_def]
  exact val

theorem answer_sound {n : Nat} {args : Product} {s : Table} {bits : Bool × Bool}
    (ok : answer n args = some (s, bits)) :
    (bits.1 ↔ ∃ k ∈ counts s, 1 < k) ∧ (bits.2 ↔ ∀ k ∈ counts s, k % 2 = 0) ∧
    (bits.2 → ∀ v : Values ℝ, ∀ x, 0 ≤ evaluate v x args) := by
  have h := ok
  rw [answer, Option.map_eq_some_iff] at h
  obtain ⟨t, _, eq⟩ := h
  cases eq
  obtain ⟨rep, even, pos⟩ := multiplicities_sound (counts s)
  refine ⟨rep, even, ?_⟩
  intro all v x
  rw [← (collect_sound ok v x).2.2]
  let values := (List.range s.size).map fun i => (v i (project (get s i).2 x), (get s i).1)
  have nonneg := pos all values (by simp [values, counts, Function.comp_def])
  simpa only [values, rowValue, summary, List.map_map, Function.comp_def] using nonneg

/-- A rounded product may lose magnitude, even to zero, but not reverse a weak sign.
    This relation is reflexive on leaves. No NaN or infinity inhabits it. -/
def Preserves (a x : ℝ) : Prop := (0 ≤ a → 0 ≤ x) ∧ (a ≤ 0 → x ≤ 0)

/-- Apply once per binary product, including products of already rounded factors.
    The returned row remains a sign witness for its next consumer. -/
theorem rounded_sound {n : Nat} {l r : View × Row} {s : Table} {bits : Bool × Bool}
    (ok : answer n [l, r] = some (s, bits)) (v : Values ℝ) (i : List Nat) {x y z : ℝ}
    (hx : Preserves (rowValue v (project l.1.projection i) l.2) x)
    (hy : Preserves (rowValue v (project r.1.projection i) r.2) y) (step : RoundProduct x y z) :
    Preserves (rowValue v i (summary s)) z ∧ (bits.2 → 0 ≤ z) := by
  have keeps : Preserves (evaluate v i [l, r]) z := by
    simp only [evaluate, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one]
    constructor
    · intro h
      apply step.1
      rcases mul_nonneg_iff.mp h with ⟨a,b⟩ | ⟨a,b⟩
      · exact mul_nonneg (hx.1 a) (hy.1 b)
      · exact mul_nonneg_of_nonpos_of_nonpos (hx.2 a) (hy.2 b)
    · intro h
      apply step.2
      rcases mul_nonpos_iff.mp h with ⟨a,b⟩ | ⟨a,b⟩
      · exact mul_nonpos_of_nonneg_of_nonpos (hx.1 a) (hy.2 b)
      · exact mul_nonpos_of_nonpos_of_nonneg (hx.2 a) (hy.1 b)
  rw [(collect_sound ok v i).2.2]
  exact ⟨keeps, fun even => keeps.1 ((answer_sound ok).2.2 even v i)⟩

end TensorEngine.Core.Scalar.Powers
