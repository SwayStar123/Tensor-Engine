import TensorEngine.Proofs.RankFree.CodedWitness

open MeasureTheory Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

/-- The code of the fixed finite-menu witness. -/
def codedWitnessCode : Row 7 → ℝ := Classical.choose coded_coordinate_spike

/-- The decoder paired with the fixed code. -/
def codedWitnessDecoder : ℝ → ℝ → ℝ :=
  Classical.choose (Classical.choose_spec coded_coordinate_spike)

/-- The row tents selected by the fixed decoder. -/
def codedWitnessTent : Row 5 → ℝ → ℝ :=
  Classical.choose (Classical.choose_spec (Classical.choose_spec coded_coordinate_spike))

/-- The named nine-use program witnessing the failure of scalar control only at the center. -/
def codedWitnessProgram : Program 7 9 3 :=
  codedProgram codedWitnessCode codedWitnessDecoder codedWitnessTent

/-- A single named regular program exhibits the fourth-moment spike. -/
lemma coded_named_witness :
    CodedRegular codedWitnessProgram ∧
      ∃ c₀ > (0 : ℝ≥0∞), ∃ c₁ > (0 : ℝ), ∀ᶠ n in atTop,
        c₀ ≤ matsLaw 7 n {W | c₁ * (n : ℝ) ^ (1 / 5 : ℝ) ≤
          mom 4 (GenX.colOf (codedWitnessProgram.rows 9 n W) 8)} := by
  obtain ⟨hreg, c₀, hc₀, c₁, hc₁, h⟩ :=
    Classical.choose_spec (Classical.choose_spec (Classical.choose_spec coded_coordinate_spike))
  exact ⟨hreg, c₀, hc₀, moment_of_coordinate_spike codedWitnessProgram hc₁ h⟩

end TensorEngine.Programs.RankFree
