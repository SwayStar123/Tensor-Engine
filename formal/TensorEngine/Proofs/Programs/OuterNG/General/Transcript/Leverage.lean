import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Geometry
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Interpolator

open MeasureTheory Filter
open scoped Matrix ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

def goodLeverage (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (L : ℝ) :
    Set (Inputs V n × Rows n K) :=
  {z | ∀ e, leverage P c z.1 z.2 e ≤ L}

lemma measurableSet_goodLeverage (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (n K : ℕ) (L : ℝ) :
    MeasurableSet (goodLeverage (n := n) (K := K) P c L) := by
  sorry

/-- G2 at constant scalars, on the scaled per-orientation input Gram readouts. -/
lemma input_gram_rate (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ)
    (E : EntryLaws M) (w : Fin M) (t : Bool) (k l : Fin K)
    (hk : ∃ s, P.step k = .matMul w t s) (hl : ∃ s, P.step l = .matMul w t s) :
    OTilde (fun n => drawLaw E V n) (-(1 / 2 : ℝ)) fun n x =>
      let A := blockInputs P c x.1 (matMulOutputs P K c x) w t
      (A.transpose * A) k l / n -
        ∫ ξ, P.encoded.ketIn c ξ k * P.encoded.ketIn c ξ l ∂stdPi K := by
  sorry

lemma spanProjection_diagonal_of_gram {m : ℕ} (A : Matrix (Fin n) (Fin m) ℝ) {lam : ℝ} (hlam : 0 < lam)
    (hgram : ∀ u : Fin m → ℝ, lam * dotProduct u u ≤ dotProduct (A.mulVec u) (A.mulVec u)) (i : Fin n) :
    spanProjection A i i ≤ dotProduct (A i) (A i) / lam := by
  sorry

/-- Joint bad-event probabilities, uniformly over the angle; not conditional tail bounds given T. -/
lemma uniform_leverage (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (c : Fin d → ℝ) (hnd : NonDegenerateKets P K c) (E : EntryLaws M) {γ : ℝ} (hγ : 0 < γ) :
    ∃ C₀ : ℝ, 0 < C₀ ∧ ∀ A : ℝ, ∃ C : ℝ, ∀ᶠ n : ℕ in atTop, ∀ θ : ℝ,
      mixLaw E V n {z | ((mixDraw θ z).1, matMulOutputs P K c (mixDraw θ z)) ∉
        goodLeverage P c (C₀ * (n : ℝ)^(-1 + 2 * γ))} ≤ ENNReal.ofReal (C * (n : ℝ)^(-A)) := by
  sorry

end TensorEngine.Programs.OuterNG.Transcript
