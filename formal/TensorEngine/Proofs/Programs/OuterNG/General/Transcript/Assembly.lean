import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Velocity

open MeasureTheory Filter Set
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d K : ℕ}

def markedOutputs (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) {n : ℕ}
    (ν : Measure (PrimitiveDraw M V n)) : Measure (Inputs V n × Rows n K) :=
  markedLaw ν Prod.fst (matMulOutputs P K c)

def cutOutputs (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (E : EntryLaws M)
    (κ : ℝ) (n : ℕ) : Measure (Inputs V n × Rows n K) :=
  markedLaw (mixLaw E V n) (fun z => z.1.1) (fun z => matMulOutputs P K c (mixDraw (stopAngle κ n) z))

def Cost {n : ℕ} {μ ν : Measure (Inputs V n × Rows n K)} (π : MarkedPlan μ ν) (p : ℝ) : ℝ≥0∞ :=
  eLpNorm (fun z => traceDistance z.2.1 z.2.2) (ENNReal.ofReal p) π.law

def MarkedRate (V K : ℕ) (μ ν : (n : ℕ) → Measure (Inputs V n × Rows n K)) (p δ : ℝ) : Prop :=
  ∃ (π : ∀ n, MarkedPlan (μ n) (ν n)) (C : ℝ), ∀ᶠ n : ℕ in atTop,
    Cost (π n) p ≤ ENNReal.ofReal (C * (n : ℝ)^(-(1 / 2 : ℝ) + δ))

lemma marked_rate_symm {μ ν : (n : ℕ) → Measure (Inputs V n × Rows n K)} {p δ : ℝ}
    (h : MarkedRate V K μ ν p δ) : MarkedRate V K ν μ p δ := by
  sorry

lemma marked_rate_trans {μ ν ξ : (n : ℕ) → Measure (Inputs V n × Rows n K)} {p δ : ℝ}
    (hp : 1 ≤ p) (hμν : MarkedRate V K μ ν p δ) (hνξ : MarkedRate V K ν ξ p δ) :
    MarkedRate V K μ ξ p δ := by
  sorry

lemma marked_rate_relax {μ ν : (n : ℕ) → Measure (Inputs V n × Rows n K)} {p p' δ δ' : ℝ}
    (hp : 1 ≤ p) (hpp : p ≤ p') (hδδ : δ ≤ δ') (h : MarkedRate V K μ ν p' δ) :
    MarkedRate V K μ ν p δ' := by
  sorry

/-- Transport a raw mesh plan back to rows and pay the integral of the secant on the cut interval. -/
lemma gaussian_to_cut (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (E : EntryLaws M)
    {κ γ ε p δ : ℝ} (hκ : 0 < κ) (hκ' : κ < 1 / 2) (hp : 2 ≤ p)
    (hslack : 2 * γ + ε < δ) (hδ : 0 < δ)
    (hreg : ∀ n, MeshRegular (mixLaw E V n) (transcriptPath P K c) (transcriptVelocity P K c) (stopAngle κ n))
    (hvel : ∃ C : ℝ, 0 ≤ C ∧ ∀ᶠ n : ℕ in atTop, ∀ θ ∈ Icc 0 (stopAngle κ n),
      let b := Real.cos θ
      (n : ℝ)^(-(1 / 2 : ℝ) + κ) ≤ b ∧
        eLpNorm (markedMean (mixLaw E V n) (fun z => z.1.1) (transcriptPath P K c θ)
          (transcriptVelocity P K c θ)) (ENNReal.ofReal p) (mixLaw E V n)
          ≤ ENNReal.ofReal (C * (1 + (n : ℝ)^(2 * γ + ε) / b))) :
    MarkedRate V K (fun n => markedOutputs P K c (primitiveLaw M V n)) (cutOutputs P K c E κ) p δ := by
  sorry

lemma cut_to_truncated (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (E : EntryLaws M)
    (κ ε p : ℝ)
    (hcost : ∃ C : ℝ, ∀ᶠ n : ℕ in atTop,
      eLpNorm (fun z => traceDistance (matMulOutputs P K c (mixDraw (stopAngle κ n) z))
        (matMulOutputs P K c z.1)) (ENNReal.ofReal p) (mixLaw E V n)
          ≤ ENNReal.ofReal (C * (n : ℝ)^(-(1 / 2 : ℝ) + κ + ε))) :
    MarkedRate V K (cutOutputs P K c E κ)
      (fun n => markedOutputs P K c (drawLaw E V n)) p (κ + ε) := by
  sorry

lemma truncated_to_original (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (E : EntryLaws M)
    (ρ p δ : ℝ)
    (hcost : ∃ C : ℝ, ∀ᶠ n : ℕ in atTop,
      eLpNorm (fun x => traceDistance (matMulOutputs P K c x) (matMulOutputs P K c (truncateDraw E ρ x)))
          (ENNReal.ofReal p) (drawLaw E V n)
        ≤ ENNReal.ofReal (C * (n : ℝ)^(-(1 / 2 : ℝ) + δ))) :
    MarkedRate V K (fun n => markedOutputs P K c (drawLaw (truncated E ρ) V n))
      (fun n => markedOutputs P K c (drawLaw E V n)) p δ := by
  sorry

/-- Theorem B: the original two marked marginals with a shared initial draw and small tensor cost. -/
theorem theorem_B (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (E : EntryLaws M)
    (c : Fin d → ℝ) (hnd : NonDegenerateKets P K c) {p δ : ℝ} (hp : 1 ≤ p) (hδ : 0 < δ) :
    MarkedRate V K (fun n => markedOutputs P K c (drawLaw E V n))
      (fun n => markedOutputs P K c (primitiveLaw M V n)) p δ := by
  let κ := min (δ / 4) (1 / 8)
  let ρ := κ / 4
  let γ := κ / 4
  let ε := κ / 2
  let p' := max p 2
  have hκ : 0 < κ := lt_min (by linarith) (by norm_num)
  have hκδ : κ ≤ δ / 4 := min_le_left _ _
  have hκ' : κ < 1 / 2 := (min_le_right _ _).trans_lt (by norm_num)
  have hρ : 0 < ρ := div_pos hκ (by norm_num)
  have hγ : 0 < γ := div_pos hκ (by norm_num)
  have hε : 0 < ε := div_pos hκ (by norm_num)
  have hgap : ρ + γ < κ := by
    dsimp [ρ, γ]
    linarith
  have hp' : 2 ≤ p' := le_max_right _ _
  have hpp' : p ≤ p' := le_max_left _ _
  have hp₁ : 1 ≤ p' := (by norm_num : (1 : ℝ) ≤ 2).trans hp'
  have hslack : 2 * γ + ε < δ := by
    dsimp [γ, ε]
    linarith
  have hend : κ + ε ≤ δ := by
    dsimp [ε]
    linarith
  have hmesh := gaussian_to_cut P K c (truncated E ρ) hκ hκ' hp' hslack hδ
    (fun n => path_regular P hs c (truncated E ρ) n _) (stopped_velocity P hs c hnd E hκ hκ' hρ hγ hgap hε hp')
  have hcut := cut_to_truncated P K c (truncated E ρ) κ ε p'
    (stopped_endpoint_cost P hs c (truncated E ρ) hκ hκ' hε hp₁)
  have hclip := truncated_to_original P K c E ρ p' δ
    (truncation_cost P hs c E hρ hp₁ ((1 / 2 : ℝ) - δ) |>.imp fun C h => by
      rw [show -((1 / 2 : ℝ) - δ) = -(1 / 2 : ℝ) + δ by ring] at h
      exact h)
  have h := marked_rate_trans hp₁ (marked_rate_trans hp₁ hmesh
    (marked_rate_relax hp₁ le_rfl hend hcut)) hclip
  exact marked_rate_relax hp hpp' le_rfl (marked_rate_symm h)

end TensorEngine.Programs.OuterNG.Transcript
