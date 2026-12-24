/- The certificate checker's moment alternatives (`Generated.momentAlternatives`, read by `Cert.alternative` and
   `reread`): where the core does not show a claim's moment premise, the claim's reading gives way to the alternative's
   claims, each credited for its own side, on the alternative's premises. Each row's claims bound the replaced claim's
   terms from both sides there (Theta): the row is not read as the replaced identity. -/
import TensorEngine.Generated.Rests
import TensorEngine.Proofs.Positivity

namespace TensorEngine.Core.Cert

open MeasureTheory

/-- The table is exactly the rows whose Theta lemma follows: a new row fails here until it has one. Every row has
    premises and claims. -/
theorem momentAlternatives_eq : Generated.momentAlternatives =
    [⟨"add_forward", "orthogonal addends", ["init sum separation"],
      [("add_bound", .upper), ("noncancel_correlated", .lower)]⟩] := rfl

/-- `add_forward`'s row: on `init sum separation` (exactly two summands, E[XY] ≥ -ρ RMS(X) RMS(Y) with 0 ≤ ρ < 1)
    `noncancel_correlated` (lower) and `add_bound` (upper) bound E[(X + Y)²] between 1 - ρ > 0 and 2 times
    `add_forward`'s terms E[X²] + E[Y²]: the same terms up to constants, not its identity. From the two claims' credited
    statements. -/
theorem add_forward_alternative {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (X Y : Ω → ℝ) (ρ : ℝ) (hX : MemLp X 2 volume) (hY : MemLp Y 2 volume) (hρ : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hsep : -(ρ * Real.sqrt ((∫ ω, X ω ^ 2) * ∫ ω, Y ω ^ 2)) ≤ ∫ ω, X ω * Y ω) :
    0 < 1 - ρ ∧
      (1 - ρ) * ((∫ ω, X ω ^ 2) + ∫ ω, Y ω ^ 2) ≤ ∫ ω, (Ops.biasAdd (X ω) (Y ω)) ^ 2 ∧
      ∫ ω, (Ops.biasAdd (X ω) (Y ω)) ^ 2 ≤ 2 * ((∫ ω, X ω ^ 2) + ∫ ω, Y ω ^ 2) := by
  refine ⟨by linarith, (noncancel_correlated_identity_holds X Y ρ hX hY hρ hsep).1, ?_⟩
  have hX2 : Integrable (fun ω => X ω ^ 2) := hX.integrable_sq
  have hY2 : Integrable (fun ω => Y ω ^ 2) := hY.integrable_sq
  rw [← integral_add hX2 hY2, ← integral_const_mul]
  exact integral_mono_of_nonneg (ae_of_all _ fun _ => sq_nonneg _) ((hX2.add hY2).const_mul 2)
    (ae_of_all _ fun ω => add_bound_identity_holds.1 (X ω) (Y ω))

end TensorEngine.Core.Cert
