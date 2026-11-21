import TensorEngine.Proofs.Programs.BPLikePlus.ClassExecution

open MeasureTheory ProbabilityTheory
open scoped Matrix MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal.ClassSeeds

open Programs

variable {C : Type} [DecidableEq C] {S : Spec C} {D T : ℕ} (E : ClassSeeds S D T) (ρ : C → ℝ)

abbrev rowMean (c : C) : Fin T → ℝ := E.decode c 0

/-- Congruence of the padded raw covariance by the linear part of the classwise affine read. -/
def rowCov (c : C) : Matrix (Fin T) (Fin T) ℝ :=
  let B : Matrix (Fin T) (Fin T) ℝ := Matrix.of fun i j => E.decode c (Pi.single j 1) i - E.rowMean c i
  B * E.encoded.classCov ρ T c * Bᵀ

abbrev rowLaw (c : C) := IV.ivRow (E.rowMean c) (E.rowCov ρ c)

local notation "α" => E.encoded.alpha ρ

/-- TP2 [F:544–564] in the coordinates of the sampled inputs and the executed MatMuls. -/
structure Covariance : Prop where
  psd : ∀ c, (E.rowCov ρ c).PosSemidef
  inputs : ∀ c i j, E.rowCov ρ c (Fin.castLE E.prefix_le (E.slot ⟨c, i⟩))
    (Fin.castLE E.prefix_le (E.slot ⟨c, j⟩)) = E.cov c i j
  mixed : ∀ c i (j : Fin T), D ≤ j.val →
    E.rowCov ρ c (Fin.castLE E.prefix_le (E.slot ⟨c, i⟩)) j = 0
  matmuls : ∀ c (i j : Fin T), D ≤ i.val → D ≤ j.val →
    E.rowCov ρ c i j = if S.outputClass i = c ∧ S.sameClass i j then
      S.hatScale ρ i * ∫ u, (S.σ i * S.φ i (fun b => α b) (fun t => u (Fin.castLE i.isLt.le t))) *
        (S.σ j * S.φ j (fun b => α b) (fun t => u (Fin.castLE j.isLt.le t))) ∂(E.rowLaw ρ (S.inputClass i))
      else 0

local notation "H" => E.encoded.feedbackHats ρ T
local notation "Z" => E.encoded.feedbackRow ρ T

/-- The decoded limit has mean μ on input slots, zero on outputs, and the affine Gaussian covariance. -/
theorem decoded_class_law (c : C) (hK : (E.encoded.classCov ρ T c).PosSemidef)
    (hZ : HasLaw (Z c) (IV.ivRow 0 (E.encoded.classCov ρ T c)) H) :
    HasLaw (fun h => E.decode c (Z c h)) (E.rowLaw ρ c) H := by
  sorry

/-- Disjoint seed labels kill every mixed term before the change of variables in the MatMul integrals. -/
theorem decoded_covariance {L : ℝ} {p : ℕ} (P : FeedbackPLProgram E.encoded T L p) (hρ : ∀ c, 0 < ρ c)
    (hc : ∀ c, (E.encoded.classCov ρ T c).PosSemidef ∧ HasLaw (Z c) (IV.ivRow 0 (E.encoded.classCov ρ T c)) H)
    (hu : ∀ c, HasLaw (fun h => E.decode c (Z c h)) (E.rowLaw ρ c) H) : E.Covariance ρ := by
  sorry

end TensorEngine.VardimReal.ClassSeeds
