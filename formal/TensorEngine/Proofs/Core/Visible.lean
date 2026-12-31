/- The closure behind the core's key visibility (`Cert.decideVisibles`): an op it reads with no hidden key reads, through
   its program's inputs, only tensors finite before it (`FiniteBefore`), its row is the root's over a direct input or
   one masked by `k ≤ j` on its key axis (`Scalar.plainLogits`), and `analyze` reads its row with
   `masked = empty = false`.
   Assumed, not proved: `finiteInputs` (graph inputs, parameters, tables and buffers are finite reals: the base case,
   echoed as a premise stated at each such row); that each program's `rel <= k j 0 0` is the predicate `k ≤ j`
   (`TermBind.ofProgram` evaluates it so, `rel_keeps_key_zero`; the witness checks it at one point); that a finite
   range means the executed floats hold a real (over ℝ `Contains` excludes `none`, the model's mask, via
   `analyze_sound`; overflow and rounding are the analysis' presumption); and the row execution `analyze_sound` takes
   (`Scalar.RowExecution`: its `plain` premise, a row of finite logits keeping a key, is what the two facts above
   give, not proved from them here). -/
import TensorEngine.Core.CertData

namespace TensorEngine.Core.Cert

/-- Tensor `x` is finite before op `k` of `ops`: no op makes it, or the last op before `k` making it reads only
    tensors finite before it, keeps its row's keys and its program keeps them finite. -/
inductive FiniteBefore (ops : List GOp) : Nat → String → Prop
  | input {k x} : (∀ g ∈ ops, g.out ≠ x) → FiniteBefore ops k x
  | made {k x} (j : Nat) (g : GOp) (p : Scalar.Program × Scalar.Labelling) (hj : j < k) (hg : ops[j]? = some g)
      (hout : g.out = x) (last : ∀ i h, j < i → i < k → ops[i]? = some h → h.out ≠ x)
      (ins : ∀ y ∈ g.ins.take g.arity, FiniteBefore ops j y) (mask : g.maskFault = none) (hp : g.term = some p)
      (fin : finiteOut p.1 = true) : FiniteBefore ops k x

/-- A tensor finite before op `n` stays so before `n + 1` unless op `n` makes it again. -/
theorem FiniteBefore.lift {ops : List GOp} {n : Nat} {x : String} (h : FiniteBefore ops n x)
    (other : ∀ g, ops[n]? = some g → g.out ≠ x) : FiniteBefore ops (n + 1) x := by
  cases h with
  | input none => exact .input none
  | made j g p hj hg hout last ins mask hp fin =>
    refine .made j g p (by omega) hg hout (fun i h ji ik hi => ?_) ins mask hp fin
    rcases Nat.lt_succ_iff_lt_or_eq.mp ik with ik | rfl
    · exact last i h ji ik hi
    · exact other h hi

/-- What `visibleSweep`'s table says after the first `n` ops: a tensor with no reason is finite before `n`, an absent
    one no earlier op makes. -/
def Table (ops : List GOp) (n : Nat) (fin : List (String × Option String)) : Prop :=
  ∀ x, (fin.lookup x = some none → FiniteBefore ops n x) ∧
    (fin.lookup x = none → ∀ j h, j < n → ops[j]? = some h → h.out ≠ x)

theorem lookup_cons_self (x : String) (b : Option String) (fin : List (String × Option String)) :
    ((x, b) :: fin).lookup x = some b := by
  simp [List.lookup]

theorem lookup_cons_other {x y : String} (b : Option String) (fin : List (String × Option String)) (h : y ≠ x) :
    ((y, b) :: fin).lookup x = fin.lookup x := by
  have : (x == y) = false := by simpa using fun e => h e.symm
  simp [List.lookup, this]

/-- A tensor the table gives no reason is finite before `n`. -/
theorem unfinite_none {ops : List GOp} {n : Nat} {fin : List (String × Option String)} (table : Table ops n fin)
    {x : String} (h : unfinite (fun x => ops.any (·.out == x)) fin x = none) : FiniteBefore ops n x := by
  unfold unfinite at h
  cases e : fin.lookup x with
  | some why =>
    rw [e] at h
    exact (table x).1 (by rw [e, show why = none from h])
  | none =>
    rw [e] at h
    simp only [ite_eq_right_iff, reduceCtorEq, imp_false, Bool.not_eq_true, List.any_eq_false, beq_iff_eq] at h
    exact .input fun g hg => h g hg

theorem orElse_none {a b : Option String} (h : (a.orElse fun _ => b) = none) : a = none ∧ b = none := by
  cases a <;> simp_all [Option.orElse]

/-- Each op the sweep reads with no hidden key reads only tensors finite before it and keeps its row's keys. -/
theorem visibleSweep_sound (ops : List GOp) :
    ∀ (gs : List GOp) (n : Nat) (fin : List (String × Option String)), ops.drop n = gs → Table ops n fin →
      ∀ k g, (visibleSweep (fun x => ops.any (·.out == x)) fin gs)[k]? = some g → g.hidden = none →
        (∀ x ∈ g.ins.take g.arity, FiniteBefore ops (n + k) x) ∧ g.maskFault = none := by
  intro gs
  induction gs with
  | nil => intro _ _ _ _ k g hk; simp [visibleSweep] at hk
  | cons o gs ih =>
    intro n fin hdrop table k g hk hidden
    have hn : ops[n]? = some o := by
      have := congrArg List.head? hdrop
      simpa [List.head?_drop] using this
    -- where the op's decision found no input with a reason, each input is finite before it
    have reads : (o.ins.take o.arity).findSome?
        (fun x => (unfinite (fun x => ops.any (·.out == x)) fin x).map (x, ·)) = none →
        ∀ y ∈ o.ins.take o.arity, FiniteBefore ops n y := by
      intro none y hy
      have ok := List.findSome?_eq_none_iff.mp none y hy
      exact unfinite_none table (by simpa using ok)
    cases k with
    | zero =>
      simp only [visibleSweep, List.getElem?_cons_zero, Option.some.injEq] at hk
      subst hk
      obtain ⟨root, mask⟩ := orElse_none hidden
      simp only [Option.map_eq_none_iff] at root
      exact ⟨by simpa using reads root, mask⟩
    | succ k =>
      simp only [visibleSweep, List.getElem?_cons_succ] at hk
      have step := ih (n + 1) _ (by rw [← List.drop_drop, hdrop]; rfl) ?_ k g hk hidden
      · simpa [Nat.add_assoc, Nat.add_comm 1 k] using step
      intro y
      by_cases e : o.out = y
      · subst e
        rw [lookup_cons_self]
        refine ⟨fun hb => ?_, fun h => by cases h⟩
        simp only [Option.some.injEq] at hb
        obtain ⟨hb, own⟩ := orElse_none hb
        obtain ⟨root, mask⟩ := orElse_none hb
        simp only [Option.map_eq_none_iff] at root
        cases ht : o.term with
        | none => simp [ht] at own
        | some p =>
          simp only [ht] at own
          have fin : finiteOut p.1 = true := by
            cases e : finiteOut p.1
            · simp [e] at own
            · rfl
          exact .made n o p (by omega) hn rfl (fun i h ni ik _ => by omega) (reads root) mask ht fin
      · rw [lookup_cons_other _ _ e]
        refine ⟨fun hb => ((table y).1 hb).lift fun h hh => ?_, fun hnone j h hj hh => ?_⟩
        · rw [hn] at hh
          cases hh
          exact e
        · rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
          · exact (table y).2 hnone j h hj hh
          · rw [hn] at hh
            cases hh
            exact e

/-- The relation a row's own mask reads (`TermBind.ofProgram`'s `rel <= k j 0 0`) holds at key 0, at every extent and
    every other coordinate. -/
theorem rel_keeps_key_zero (ext : Nat → Nat) (c : Term.Coord) (k j : Nat) :
    (Term.Ix.bin .le (.coord k) (.coord j)).eval ext (c.set k 0) = 1 := by
  by_cases h : j = k <;> simp [Term.Ix.eval, Term.Bin.apply, Term.ofBool, Term.Coord.set, h]

/-- The core's key visibility: where it reads op `k` with no hidden key, every tensor its program reads is finite
    before it (`FiniteBefore`), a normalised row of its program is the root's over a direct input or one masked by
    `k ≤ j` on its key axis, and `analyze` reads that row with `masked = empty = false`. -/
theorem decideVisibles_closure (ops : List GOp) (k : Nat) (g : GOp) (hg : (decideVisibles ops)[k]? = some g)
    (hidden : g.hidden = none) :
    (∀ x ∈ g.ins.take g.arity, FiniteBefore ops k x) ∧
      (∀ p lab, g.term = some (p, lab) → (Scalar.normalized p.nodes.toArray p.labels).isSome →
        (Scalar.normalizedRow p.nodes.toArray p.labels (p.nodes.toArray.size - 1)).any
          fun r => Scalar.plainLogits p.nodes.toArray r.1 r.2.1) ∧
      ∀ p masked empty, g.program = some (p, masked, empty) → masked = false ∧ empty = false := by
  obtain ⟨ins, mask⟩ :=
    visibleSweep_sound ops ops 0 [] rfl (fun x => ⟨by simp, fun _ j _ hj => by omega⟩) k g hg hidden
  refine ⟨fun x hx => by simpa using ins x hx, fun p lab ht hrow => ?_, fun p masked empty hp => ?_⟩
  · cases e : (Scalar.normalizedRow p.nodes.toArray p.labels (p.nodes.toArray.size - 1)).any
        (fun r => Scalar.plainLogits p.nodes.toArray r.1 r.2.1) with
    | true => rfl
    | false =>
      simp only [GOp.maskFault, ht] at mask
      simp only [hrow] at mask
      have h := mask () (by simp)
      simp only [List.size_toArray] at e
      rw [e] at h
      cases h
  · simp only [GOp.program, hidden, Option.isSome_none, Option.map_eq_some_iff] at hp
    obtain ⟨_, _, e⟩ := hp
    simp only [Prod.mk.injEq] at e
    exact ⟨e.2.1.symm, e.2.2.symm⟩

end TensorEngine.Core.Cert
