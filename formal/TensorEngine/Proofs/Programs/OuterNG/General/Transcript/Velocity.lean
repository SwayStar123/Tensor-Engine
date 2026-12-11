import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Pairing
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.PathRegularity

open MeasureTheory Filter Set
open scoped ENNReal RealInnerProductSpace

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

def transcriptPath (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (θ : ℝ)
    (z : MixDraw M V n) : EuclideanSpace ℝ (Fin n × Fin K) :=
  euclideanRows (matMulOutputs P K c (mixDraw θ z))

def transcriptVelocity (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (θ : ℝ)
    (z : MixDraw M V n) : EuclideanSpace ℝ (Fin n × Fin K) :=
  deriv (fun t => transcriptPath P K c t z) θ

lemma path_regular (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ)
    (E : EntryLaws M) (n : ℕ) (τ : ℝ) :
    MeshRegular (mixLaw E V n) (transcriptPath P K c) (transcriptVelocity P K c) τ := by
  exact stoppedProgramPath_regular P hs c E n τ

/-- Centre only the terms of order zero and one in H, with the e-th mean removed from both terms. -/
lemma truncated_pairing (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ)
    (E : EntryLaws M) (n : ℕ) (θ L : ℝ) (hb : 0 < Real.cos θ)
    (φ : Inputs V n × Rows n K → EuclideanSpace ℝ (Fin n × Fin K)) (hφ : boundedTest φ) :
    let μ := mixLaw E V n
    let a := Real.sin θ
    let b := Real.cos θ
    (∫ z, ∑ e, (b * z.1.2 e - a * z.2 e) * goodTest P c L φ e (mixDraw θ z) ∂μ) =
      b * ∫ r in (0 : ℝ)..1, ∑ e, ∫ z,
        let u := z.2 e
        let x := a * u
        (u * x^2 * (1 - r) - a * x) *
          iteratedDeriv 2 (meanTest (goodTest P c L φ e) z.1 (a • z.2) b e) (r * x)
        ∂drawLaw E V n := by
  sorry

/-- Bound the cubic term through the projected likelihood; keep all vectors at the same base draw. -/
lemma common_base_synthesis (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ)
    (E : EntryLaws M) {κ ρ γ ε p : ℝ} (hκ : 0 < κ) (hκ' : κ < 1 / 2)
    (hρ : 0 < ρ) (hγ : 0 < γ) (hgap : ρ + γ < κ) (hε : 0 < ε) (hp : 2 ≤ p)
    {C₀ : ℝ} (hC₀ : 0 < C₀) :
    ∃ C : ℝ, ∀ᶠ n : ℕ in atTop, ∀ θ ∈ Icc 0 (stopAngle κ n), ∀ r ∈ Icc (0 : ℝ) 1,
      ∀ φ : Inputs V n × Rows n K → EuclideanSpace ℝ (Fin n × Fin K), boundedTest φ →
      let a := Real.sin θ
      let b := Real.cos θ
      let L := C₀ * (n : ℝ)^(-1 + 2 * γ)
      let μ := drawLaw (truncated E ρ) V n
      |∑ e, ∫ z, let u := z.2 e
                 let x := a * u
                 (u * x^2 * (1 - r) - a * x) *
                   iteratedDeriv 2 (meanTest (goodTest P c L φ e) z.1 (a • z.2) b e) (r * x) ∂μ|
        ≤ (ENNReal.ofReal (C * (n : ℝ)^(2 * γ + ε) / b^2) *
          eLpNorm (fun z => φ ((mixDraw θ z).1, matMulOutputs P K c (mixDraw θ z)))
            (ENNReal.ofReal (p / (p - 1))) (mixLaw (truncated E ρ) V n)).toReal := by
  sorry

/-- Uniform Euclidean projected speed, only up to the cut b ≥ n^(−1/2+κ). -/
lemma stopped_velocity (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ)
    (hnd : NonDegenerateKets P K c) (E : EntryLaws M) {κ ρ γ ε p : ℝ}
    (hκ : 0 < κ) (hκ' : κ < 1 / 2) (hρ : 0 < ρ) (hγ : 0 < γ) (hgap : ρ + γ < κ)
    (hε : 0 < ε) (hp : 2 ≤ p) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ᶠ n : ℕ in atTop, ∀ θ ∈ Icc 0 (stopAngle κ n),
      let b := Real.cos θ
      (n : ℝ)^(-(1 / 2 : ℝ) + κ) ≤ b ∧
        eLpNorm (markedMean (mixLaw (truncated E ρ) V n) (fun z => z.1.1)
          (transcriptPath P K c θ) (transcriptVelocity P K c θ)) (ENNReal.ofReal p)
          (mixLaw (truncated E ρ) V n) ≤ ENNReal.ofReal (C * (1 + (n : ℝ)^(2 * γ + ε) / b)) := by
  sorry

end TensorEngine.Programs.OuterNG.Transcript
