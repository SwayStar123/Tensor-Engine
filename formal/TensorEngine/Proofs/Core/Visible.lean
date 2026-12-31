/- Soundness of the core's key visibility (`Cert.decideVisibles`): an op it reads with no hidden key reads only tensors
   finite by construction, graph inputs or outputs of earlier ops whose own inputs are finite and whose program's exact
   analysis is safe with a finite range (`finiteOut`), down to the graph inputs. Over ℝ a finite range excludes `none`,
   the model's value of a mask (`Contains`), on any execution whose inputs are reals (`analyze_sound`). Its row then
   reads `masked = empty = false`, so `Scalar.rowSafe` holds and `analyze` gives the normalised row its [0, 1] fact
   (`Scalar.row_execution_sound`; its `plain` premise, a row of finite logits keeping a key under the program's own
   mask, is `Scalar.plainLogits`' structural test: `k ≤ j` on the key axis keeps key 0). Proved: the closure.
   Not proved: that the executed floats agree (no −∞ from overflow or a non-finite table entry), the presumption
   every op's analysis makes of its inputs. -/
import TensorEngine.Core.CertData

namespace TensorEngine.Core.Cert

/-- Tensor `x` is finite before op `k` of `ops`: no op makes it, or the last op before `k` making it reads only
    tensors finite before it and its program keeps them finite. -/
inductive FiniteBefore (ops : List GOp) : Nat → String → Prop
  | input {k x} : (∀ g ∈ ops, g.out ≠ x) → FiniteBefore ops k x
  | made {k x} (j : Nat) (g : GOp) (p : Scalar.Program × Scalar.Labelling) (hj : j < k) (hg : ops[j]? = some g)
      (hout : g.out = x) (last : ∀ i h, j < i → i < k → ops[i]? = some h → h.out ≠ x)
      (ins : ∀ y ∈ g.ins.take g.encs.length, FiniteBefore ops j y) (hp : g.term = some p)
      (fin : finiteOut p.1 = true) : FiniteBefore ops k x

/-- A tensor finite before op `n` stays so before `n + 1` unless op `n` makes it again. -/
theorem FiniteBefore.lift {ops : List GOp} {n : Nat} {x : String} (h : FiniteBefore ops n x)
    (other : ∀ g, ops[n]? = some g → g.out ≠ x) : FiniteBefore ops (n + 1) x := by
  cases h with
  | input none => exact .input none
  | made j g p hj hg hout last ins hp fin =>
    refine .made j g p (by omega) hg hout (fun i h ji ik hi => ?_) ins hp fin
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

/-- Each op the sweep reads with no hidden key reads only tensors finite before it. -/
theorem visibleSweep_sound (ops : List GOp) :
    ∀ (gs : List GOp) (n : Nat) (fin : List (String × Option String)), ops.drop n = gs → Table ops n fin →
      ∀ k g, (visibleSweep (fun x => ops.any (·.out == x)) fin gs)[k]? = some g → g.hidden = none →
        ∀ x ∈ g.ins.take g.encs.length, FiniteBefore ops (n + k) x := by
  intro gs
  induction gs with
  | nil => intro _ _ _ _ k g hk; simp [visibleSweep] at hk
  | cons o gs ih =>
    intro n fin hdrop table k g hk hidden x hx
    have hn : ops[n]? = some o := by
      have := congrArg List.head? hdrop
      simpa [List.head?_drop] using this
    -- where the op's decision found no input with a reason, each input is finite before it
    have reads : (o.ins.take o.encs.length).findSome?
        (fun x => (unfinite (fun x => ops.any (·.out == x)) fin x).map (x, ·)) = none →
        ∀ y ∈ o.ins.take o.encs.length, FiniteBefore ops n y := by
      intro none y hy
      have ok := List.findSome?_eq_none_iff.mp none y hy
      exact unfinite_none table (by simpa using ok)
    cases k with
    | zero =>
      simp only [visibleSweep, List.getElem?_cons_zero, Option.some.injEq] at hk
      subst hk
      simp only [Option.map_eq_none_iff] at hidden
      simpa using reads hidden x hx
    | succ k =>
      simp only [visibleSweep, List.getElem?_cons_succ] at hk
      have step := ih (n + 1) _ (by rw [← List.drop_drop, hdrop]; rfl) ?_ k g hk hidden x hx
      · simpa [Nat.add_assoc, Nat.add_comm 1 k] using step
      intro y
      by_cases e : o.out = y
      · subst e
        rw [lookup_cons_self]
        refine ⟨fun hb => ?_, fun h => by cases h⟩
        simp only [Option.some.injEq] at hb
        cases hroot : (o.ins.take o.encs.length).findSome?
            (fun x => (unfinite (fun x => ops.any (·.out == x)) fin x).map (x, ·)) with
        | some r => simp [hroot, Option.orElse] at hb
        | none =>
          simp only [hroot, Option.map_none, Option.orElse] at hb
          cases ht : o.term with
          | none => simp [ht] at hb
          | some p =>
            simp only [ht] at hb
            have own : finiteOut p.1 = true := by
              cases e : finiteOut p.1
              · simp [e] at hb
              · rfl
            exact .made n o p (by omega) hn rfl (fun i h ni ik _ => by omega) (reads hroot) ht own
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

/-- The core's key visibility: where it reads op `k` with no hidden key, every tensor the op reads is finite before
    it (`FiniteBefore`), and its program's row reads every key visible (`masked = empty = false`). -/
theorem decideVisibles_sound (ops : List GOp) (k : Nat) (g : GOp) (hg : (decideVisibles ops)[k]? = some g)
    (hidden : g.hidden = none) :
    (∀ x ∈ g.ins.take g.encs.length, FiniteBefore ops k x) ∧
      ∀ p masked empty, g.program = some (p, masked, empty) → masked = false ∧ empty = false := by
  refine ⟨fun x hx => ?_, fun p masked empty hp => ?_⟩
  · have := visibleSweep_sound ops ops 0 [] rfl (fun x => ⟨by simp, fun _ j _ hj => by omega⟩) k g hg hidden x hx
    simpa using this
  · simp only [GOp.program, hidden, Option.isSome_none, Option.map_eq_some_iff] at hp
    obtain ⟨_, _, e⟩ := hp
    simp only [Prod.mk.injEq] at e
    exact ⟨e.2.1.symm, e.2.2.symm⟩

end TensorEngine.Core.Cert
