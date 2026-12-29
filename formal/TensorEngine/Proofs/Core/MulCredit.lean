/- What the step checker requires of a product VJP. The independent-entry credit is exact, not an
   unconditional upper credit. The table check is about required names, not independence itself. -/
import TensorEngine.Proofs.Core.StepCoef

namespace TensorEngine.Core.Cert

open TensorEngine.Rules TensorEngine.Generated

def mulCondition : String :=
  "gradient independence: the init weights independent of the changes reaching them (GIA)"

private theorem find_filtered {α : Type} (p q : α → Bool) (l : List α) :
    (l.find? fun a => p a && q a) = (l.filter p).find? q := by
  rw [List.find?_filter]
  congr 1
  funext a
  cases p a <;> cases q a <;> rfl

/-- The upper-side credit lookup still requires GIA in the collected premises and at this edge. -/
theorem mul_backward_credit_iff (c : Cert) (out : String) (ps : List String) :
    creditFault c .upper [out] ps Claims.MUL_BACKWARD.name = none ↔
      mulCondition ∈ ps ∧ c.premised out mulCondition = true := by
  let p := fun r : Credit => r.claim == Claims.MUL_BACKWARD.name
  have table : (credits.filter p).map (fun r => (r.side, r.conditions)) = [(.exact, [mulCondition])] := by
    decide +kernel
  obtain ⟨cr, ht, hc⟩ := List.map_eq_singleton_iff.mp table
  obtain ⟨hs, hp⟩ := Prod.mk.inj hc
  unfold creditFault
  simp only [Bool.and_assoc]
  rw [find_filtered p (fun r => r.fits .upper && (conditionFault c [out] ps r).isNone) credits, ht]
  simp only [List.find?_cons, hs, hp, Credit.fits, beq_self_eq_true, Bool.true_or, Bool.true_and,
    conditionFault, conditionStated, List.all_cons, List.all_nil, Bool.and_true, List.isEmpty_cons, Bool.not_false]
  by_cases h : mulCondition ∈ ps <;> cases c.premised out mulCondition <;> simp [h]

/-- Any strictly accepted step whose backward rows include this claim passes both checks. -/
theorem mul_backward_required {c : Cert} (strict : c.whatIf = []) {d : Derived} {out : String}
    (read : (Claims.MUL_BACKWARD.name, out) ∈ d.rows) {settled : List Nat} {refuse : Nat → Rejection}
    {stated : Option Rat} (h : coefVerdict c settled refuse stated (.ok d) = none) :
    mulCondition ∈ d.premises.map (·.premise) ∧ c.premised out mulCondition = true := by
  obtain ⟨d', he, _, _, ok⟩ := coefVerdict_sound h
  obtain rfl := Except.ok.inj he
  rcases (Derived.uncredited_sound ok).1 _ _ read with h' | h' | h'
  · exact absurd h' (by decide +kernel)
  · simp [Cert.accepts, strict] at h'
  · exact (mul_backward_credit_iff c out _).mp h'

-- Both generated edges replay and are listed as attained. Merely declaring the GIA label cannot
-- credit them: the replay still collects no such premise. A supplied row premise passes the lookup.
#guard Id.run do
  let .ok base := parse "" | return false
  let .ok g := gop ["kind=mul", "in=a;b", "enc=_;_", "out=z"] | return false
  let c := { base with ops := [g], axis := "width", stated := [mulCondition] }
  let env : Env := { op := { kind := "mul", outputName := "z" }, xs := [[("width", 2)], [("width", 3)]],
                     g := some [("width", -1)], p := none, ctx := {} }
  let .inputs [a, b] := Gen.mul.backward | return false
  let check (i : Nat) (e : Expr) (value : Rat) :=
    match rowRun c 0 g {} .backward "backward" (some i) env e with
    | .error _ => false
    | .ok (ts, names, ps) =>
      let d : Derived := { value, rows := names.map (·, g.out), premises := ps }
      let supplied := { d with premises := [{ premise := mulCondition }] }
      ts == [[("width", value)]] && names == [Claims.MUL_BACKWARD.name] && ps.isEmpty &&
        (d.uncredited c).any (·.family == "credit mul_backward") &&
        (coefVerdict c [] (fun _ => .other "unused") (some value) (.ok supplied)).isNone
  return check 0 a 2 && check 1 b 1

end TensorEngine.Core.Cert
