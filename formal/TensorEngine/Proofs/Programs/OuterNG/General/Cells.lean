/- Theorem T's glued coupling without measurable selection (Part I §8): near-optimal S-couplings at countably many
   x⁰-cell representatives, lifted to matrix couplings (`exists_matsCoupling_lt`) and glued over x⁰ by a countable
   kernel (`exists_cell_coupling`). -/
import TensorEngine.Proofs.Programs.OuterNG.General.Perturb
import TensorEngine.Proofs.Programs.OuterNG.Gluing

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS OuterRate

variable {M V d : ℕ}

/-- A strict bound on the conditional tensor `W_p` of `S(x⁰, W)` and `S(x⁰, G)` gives a coupling of the matrix laws
    with `L^p` cost of `traceDistance (S(x⁰, W)) (S(x⁰, G))` below the same bound. -/
theorem exists_matsCoupling_lt (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (E : EntryLaws M) {p : ℝ}
    (hp : 0 < p) {n : ℕ} (x₀ : Fin n → Fin V → ℝ) {b : ℝ≥0∞}
    (h : tensorWasserstein p ((Univ.prodLaw (E.law n)).map fun W => matMulOutputs P K c (x₀, W))
      ((matsLaw M n).map fun G => matMulOutputs P K c (x₀, G)) < b) :
    ∃ Γ : Measure ((Idx M n → ℝ) × (Idx M n → ℝ)), Γ.fst = Univ.prodLaw (E.law n) ∧ Γ.snd = matsLaw M n ∧
      eLpNorm (fun z => traceDistance (matMulOutputs P K c (x₀, z.1)) (matMulOutputs P K c (x₀, z.2)))
        (ENNReal.ofReal p) Γ < b := by
  sorry

/-- **Cell gluing** at one width: a coupling of `(x⁰, W, G)` with the Setup 2.6.4 and Setup 2.6.3 draws as marginals
    and a measurable `η`-close representative map `r` keeping points off `B` off `B`, such that a strict conditional
    bound `b` off `B` bounds the `L^p` cost at the representatives off `B` by `b`. -/
theorem exists_cell_coupling (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (E : EntryLaws M) {p : ℝ}
    (hp : 0 < p) (n : ℕ) (B : Set (Fin n → Fin V → ℝ)) {η : ℝ} (hη : 0 < η) (b : ℝ≥0∞) :
    ∃ (π : Measure ((Fin n → Fin V → ℝ) × (Idx M n → ℝ) × (Idx M n → ℝ)))
      (r : (Fin n → Fin V → ℝ) → (Fin n → Fin V → ℝ)),
      IsProbabilityMeasure π ∧ Measurable r ∧ (∀ x, ‖x - r x‖ ≤ η) ∧ (∀ x ∉ B, r x ∉ B) ∧
      π.map (fun z => (z.1, z.2.1)) = drawLaw E V n ∧ π.map (fun z => (z.1, z.2.2)) = primitiveLaw M V n ∧
      ((∀ x₀ ∉ B, tensorWasserstein p ((Univ.prodLaw (E.law n)).map fun W => matMulOutputs P K c (x₀, W))
          ((matsLaw M n).map fun G => matMulOutputs P K c (x₀, G)) < b) →
        ∫⁻ z in Prod.fst ⁻¹' Bᶜ, ENNReal.ofReal (traceDistance (matMulOutputs P K c (r z.1, z.2.1))
          (matMulOutputs P K c (r z.1, z.2.2))) ^ p ∂π ≤ b ^ p) := by
  sorry

end TensorEngine.Programs.OuterNG
