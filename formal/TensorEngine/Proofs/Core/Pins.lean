/- A settled exponent is an input, a product of earlier settled exponents, or a certified optimum holding
   only pins with one of those two justifications (`Core/Chain.lean`). -/
import TensorEngine.Core.Pins
import TensorEngine.Proofs.Core.Support
import TensorEngine.Proofs.Core.Verdict

namespace TensorEngine.Core.Cert

open TensorEngine.Solver

/-- An init or multiplier at a value given to the derivation, at a point meeting every row. -/
def Given (c : Cert) (i : Nat) : Prop :=
  (∃ k o, c.vars[i]? = some (k, o) ∧ (k = "sigma" ∨ k = "alpha")) ∧
  (∃ q, (i, q) ∈ c.given ∧ c.lp.at i = q) ∧ Feasible c.lp.rows (fun j => ((c.lp.at j : ℚ) : ℝ))

/-- The unique earlier solve along the axis settles this very variable and contributes its weighted exponent. -/
def Factor (prior : List Solved) (c : Cert) (i : Nat) (aw : String × Rat) (q : Rat) : Prop :=
  ∃ s v, prior.filter (fun t => t.cert.weights == [(aw.1, 1)]) = [s] ∧ sameGraph c s.cert = true ∧
    c.vars[i]? = some v ∧ s.cert.vars[i]? = some v ∧ i ∈ s.settled ∧ q = aw.2 * s.cert.lp.at i

/-- On this ray only: one factor per weight, with the exponents adding to the pinned value. -/
def Product (prior : List Solved) (c : Cert) (i : Nat) : Prop :=
  (∀ a, c.weights ≠ [(a, 1)]) ∧ c.weights ≠ [] ∧
    ∃ qs, List.Forall₂ (Factor prior c i) c.weights qs ∧ c.lp.at i = qs.sum

variable {prior : List Solved} {c : Cert} {i : Nat}

private theorem part_ok (hv : c.vars[i]?.isSome) (aw : String × Rat) (q : Rat)
    (h : part prior c i aw = .ok q) : Factor prior c i aw q := by
  obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp hv
  unfold part at h
  split at h
  · rename_i s hs
    split at h
    · cases h
    · rename_i hg
      split at h
      · cases h
      · rename_i hi
        have graph : sameGraph c s.cert = true := by simpa using hg
        have vars : c.vars = s.cert.vars := by
          simp only [sameGraph, Bool.and_eq_true] at graph
          exact beq_iff_eq.mp graph.1
        exact ⟨s, v, hs, graph, hv, vars ▸ hv, by simpa using hi, (Except.ok.inj h).symm⟩
  · cases h

/-- A justified pin is listed once and is no step's target. -/
theorem justify_fault {how : String} (h : justify prior c i = .ok how) : pinFault c i = none := by
  unfold justify at h
  split at h
  · cases h
  · rename_i hf
    cases hp : pinFault c i with
    | none => rfl
    | some why => exact absurd hp (hf why)

theorem justify_ok {how : String} (h : justify prior c i = .ok how) :
    Given c i ∨ Product prior c i := by
  unfold justify at h
  split at h
  · cases h
  · split at h
    · rename_i hg
      simp only [Bool.and_eq_true, Option.any_eq_true, Bool.or_eq_true, beq_iff_eq, List.contains_iff_mem] at hg
      obtain ⟨⟨⟨k, o⟩, hv, hk⟩, hq⟩ := hg
      split at h
      · rename_i hn
        exact Or.inl ⟨⟨k, o, hv, hk⟩, ⟨_, hq, rfl⟩, violated_none _ (by simpa using hn)⟩
      · cases h
    · split at h
      · cases h
      · rename_i hr
        simp only [Bool.or_eq_true, not_or, Bool.not_eq_true, Option.isNone_eq_false_iff,
          List.isEmpty_eq_false_iff] at hr
        split at h
        · cases h
        · rename_i qs hqs
          split at h
          · rename_i he
            refine Or.inr ⟨fun a => ne_of_apply_ne singleAxis ?_, hr.1.2, qs, ?_, (beq_iff_eq.mp he).symm⟩
            · rw [hr.1.1]
              exact Bool.false_ne_true
            · exact (Support.mapM_ok hqs).imp (part_ok hr.2)
          · cases h

theorem pinWhy_none (h : pinWhy prior c i = none) : Given c i ∨ Product prior c i := by
  unfold pinWhy at h
  split at h
  · exact justify_ok (by assumption)
  · cases h

end TensorEngine.Core.Cert
