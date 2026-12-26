/- The certificate checker's moment alternatives (`Generated.momentAlternatives`, read by `Cert.alternative` and
   `reread`): where the core does not show a claim's moment premise, the claim's reading gives way to the alternative's
   claims, each credited for its own side, on the alternative's premises. Each row's claims bound the replaced claim's
   terms from both sides there (Theta): the row is not read as the replaced identity. -/
import TensorEngine.Generated.Rests
import TensorEngine.Proofs.Positivity
import TensorEngine.Proofs.Monomial.Bounds

namespace TensorEngine.Core.Cert

open MeasureTheory

/-- The table is exactly the rows whose Theta lemma follows: a new row fails here until it has one. Every row has
    premises and claims. -/
theorem momentAlternatives_eq : Generated.momentAlternatives =
    [⟨"add_forward", "orthogonal addends", ["init sum separation"],
      [("add_bound", .upper), ("noncancel_correlated", .lower)]⟩,
     ⟨"mul_forward", "independent product factors",
      ["monomial domain", "monomial moments", "monomial small ball", "monomial scales"],
      [("monomial_exponent", .exact)]⟩] := rfl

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

open Monomial in
/-- `mul_forward`'s row: for any coupling of the two factors, on `monomial_exponent`'s domain, moment and small-ball
    premises at powers (1, 1) (its `monomial scales` give the exponent), ‖XY‖₂ lies between π^½ a₀ a₁ > 0 and
    Π H_i times `mul_forward`'s term ‖X‖₂ ‖Y‖₂: the same term up to constants, not its identity. From the claim's two
    proved halves (`monomial_upper`, `monomial_lower`). -/
theorem mul_forward_alternative {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (X : Fin 2 → Ω → ℝ) (hX : ∀ i, MemLp (X i) 2 volume) (hs : ∀ i, 0 < lpNorm (X i) 2 volume)
    (w : Fin 2 → ℝ) (hw : ∀ i, 0 ≤ w i) (hsum : ∑ i, w i ≤ 1)
    (hF : ∀ i, MemLp (factor (X i) 1) (order (w i)) volume)
    (a : Fin 2 → ℝ) (π : ℝ) (ha : ∀ i, 0 < a i) (hπ : 0 < π)
    (hevent : π ≤ volume.real {ω | ∀ i : Fin 2, 0 < (1 : ℝ) → a i ≤ unit (X i) ω}) :
    let XY := fun ω => Ops.mulElem (X 0 ω) (X 1 ω)
    let S := lpNorm (X 0) 2 volume * lpNorm (X 1) 2 volume
    0 < π ^ ((1 : ℝ) / 2) * (a 0 * a 1) ∧
      π ^ ((1 : ℝ) / 2) * (a 0 * a 1) * S ≤ lpNorm XY 2 volume ∧
      lpNorm XY 2 volume ≤ (∏ i, lpNorm (factor (X i) 1) (order (w i)) volume) * S := by
  intro XY S
  have hnz : ∀ᵐ ω, ∀ i : Fin 2, (fun _ => (1 : ℝ)) i < 0 → X i ω ≠ 0 :=
    ae_of_all _ fun _ i h => absurd h (by norm_num)
  have upper := monomial_upper_identity_holds 2 X (fun _ => 1) hX hs hnz w hw hsum hF
  have lower := (monomial_lower_identity_holds 2 X (fun _ => 1) hX hs hnz upper.1).2.2 a π
    (fun i _ => ha i) hπ hevent
  have hraw : lpNorm (raw X fun _ => 1) 2 volume = lpNorm XY 2 volume := by
    have : raw X (fun _ => 1) = fun ω => ‖XY ω‖ := by
      funext ω
      simp [raw, XY, Ops.mulElem, Fin.prod_univ_two]
    rw [this]
    exact congrArg ENNReal.toReal
      (eLpNorm_norm XY ((hX 0).aestronglyMeasurable.mul (hX 1).aestronglyMeasurable))
  have hscale : scale X (fun _ => 1) = S := by simp [scale, S, Fin.prod_univ_two]
  have hnum : numerator (fun _ => 1) a = a 0 * a 1 := by simp [numerator, Fin.prod_univ_two]
  have hdeg : (1 + degree (fun _ : Fin 2 => (1 : ℝ))) / 2 = 1 / 2 := by simp [degree]
  rw [hraw, hscale, hnum, hdeg] at lower
  rw [hraw, hscale] at upper
  refine ⟨mul_pos (Real.rpow_pos_of_pos hπ _) (mul_pos (ha 0) (ha 1)), by linarith, ?_⟩
  linarith [upper.2.2]

end TensorEngine.Core.Cert
