/- The part of `Proofs/RuleCheck/Delta.lean` with the lemmas that use neither the proven claims nor the rule model. -/
import TensorEngine.Proofs.RuleCheck.Scale

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

/-- The scale of an optional change: an exponent, or no change at all (the quantity is 0). -/
def OptScale (A : Finset String) (r : String → ℝ) (q : ℝ → ℝ) : Option Exp → Prop
  | some e => Upper A r q e
  | none => ∀ N : ℝ, 1 ≤ N → q N = 0

theorem upperSum_nil_of_zero {q : ℝ → ℝ} (h : ∀ N : ℝ, 1 ≤ N → q N ≤ 0) : UpperSum A r q [] :=
  ⟨0, fun N hN => by simpa using h N hN⟩

theorem lookupE_mem {inputs : List (String × Option Exp)} {n : String} {v : Exp}
    (h : lookupE (inputs.filterMap fun (n, v) => v.map fun x => (n, x)) n = some v) : (n, some v) ∈ inputs := by
  unfold lookupE at h
  obtain ⟨q, hq, rfl⟩ := Option.map_eq_some_iff.mp h
  have hmem := List.mem_of_find?_eq_some hq
  have hn : q.1 = n := by simpa using List.find?_some hq
  obtain ⟨a, ha, hfa⟩ := List.mem_filterMap.mp hmem
  obtain ⟨n', o⟩ := a
  cases o with
  | none => simp at hfa
  | some w =>
    simp at hfa
    subst hfa
    simp at hn
    subst hn
    exact ha

/-- The kept terms' inputs have the scales of the inputs present (every coefficient ≥ 0). -/
theorem scaled_of_inputs (Q : String → ℝ → ℝ) (inputs : List (String × Option Exp)) (t : List (String × Rat))
    (hpos : ∀ p ∈ t, 0 ≤ p.2) (hU : ∀ n v, (n, some v) ∈ inputs → Upper A r (Q n) v) :
    Scaled A r Q (inputs.filterMap fun (n, v) => v.map fun x => (n, x)) t := by
  intro p hp v hv
  refine ⟨fun _ => hU p.1 v (lookupE_mem hv), fun hneg => absurd (hpos p hp) (not_le.mpr hneg)⟩

/-- A dropped term (one of its inputs absent from the environment) vanishes when the absent inputs' quantities are 0
    and every coefficient is positive. -/
theorem drop_of_absent (Q : String → ℝ → ℝ) (env : List (String × Exp)) (t : List (String × Rat))
    (hpos : ∀ p ∈ t, 0 < p.2) (hzero : ∀ n, (∀ x, (n, x) ∉ env) → ∀ N : ℝ, 1 ≤ N → Q n N = 0)
    (hdrop : (t.all fun (n, _) => env.any (·.1 == n)) = false) : ∀ N : ℝ, 1 ≤ N → termProd Q N t = 0 := by
  intro N hN
  obtain ⟨p, hp, hnot⟩ : ∃ p ∈ t, ¬ (env.any (·.1 == p.1)) = true := by
    simpa [List.all_eq_false] using hdrop
  have habs : ∀ x, (p.1, x) ∉ env := fun x hx => hnot (List.any_eq_true.mpr ⟨_, hx, by simp⟩)
  exact termProd_eq_zero Q N t p hp (hpos p hp) (hzero p.1 habs N hN)

end TensorEngine.Rules
