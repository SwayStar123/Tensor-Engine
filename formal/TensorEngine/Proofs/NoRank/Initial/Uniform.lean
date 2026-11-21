import TensorEngine.Proofs.Programs.NoRank.ScalarLimit

open MeasureTheory Filter Topology Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.NoRank.Initial

open ProgramsAS (atS gS coefS JointPLS)
open Limits (PseudoLipschitz)

/-- Complete convergence on each compact parameter cube, with its deterministic limit function. -/
def UniformLimit {r : ℕ} {X : ℕ → Type*} [∀ n, MeasurableSpace (X n)]
    (ν : ∀ n, Measure (X n)) (T : ∀ n, (Fin r → ℝ) → X n → ℝ) (t : (Fin r → ℝ) → ℝ) : Prop :=
  Continuous t ∧ ∀ R : ℝ, 0 ≤ R → ∀ ε > 0, Rate.SummableRate fun n =>
    ν n {x | ∃ c : Fin r → ℝ, ‖c‖ ≤ R ∧ ε < |T n c x - t c|}

variable {M r : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (K : ℕ) (h : (Fin (r + K) → ℝ) → (Fin K → ℝ) → ℝ)

/-- The terminal test of the square encoding at fixed external scalars. -/
def sampleAverage (n : ℕ) (c : Fin r → ℝ) (W : Idx M n → ℝ) : ℝ :=
  let G := gS mat tr σ φ ψ c n K W
  (∑ i, h (coefS ψ c G) (G i)) / n

/-- The population counterpart of the terminal test. -/
def starAverage (c : Fin r → ℝ) : ℝ :=
  let Φ := atS φ c
  let Ψ := atS ψ c
  ∫ ξ, h (Fin.append c fun b => GenX.momStar mat tr σ Φ Ψ K b)
    (GenX.zG mat tr σ Φ K (GenX.thetaStarG mat tr σ Φ Ψ K K) ξ) ∂(stdPi K)

local notation "T" => sampleAverage mat tr σ φ ψ K h
local notation "t" => starAverage mat tr σ φ ψ K h

variable {L : ℝ} {p : ℕ} (hφ : JointPLS φ) (hψ : JointPLS ψ) (hh : PseudoLipschitz (stacked h) L p)
include hφ hψ hh

/-- P67 (42) bounds the second moment of the terminal average uniformly over deterministic parameters. -/
theorem average_square_bound (R : ℝ) (hR : 0 ≤ R) :
    ∃ B : ℝ, ∀ n, 0 < n → ∀ c : Fin r → ℝ, ‖c‖ ≤ R →
      Integrable (T n c) (matsLaw M n) ∧ Integrable (fun W => (T n c W) ^ 2) (matsLaw M n) ∧
        (∫ W, (T n c W) ^ 2 ∂(matsLaw M n)) ≤ B := by
  sorry

/-- P67 Theorem 2, (53)–(58), controls the uniform bias required in P68 R2 via mean absolute error. -/
theorem average_compact_center :
    Continuous t ∧ ∀ R : ℝ, 0 ≤ R → ∀ ε > 0,
      ∀ᶠ n in atTop, ∀ c : Fin r → ℝ, ‖c‖ ≤ R →
        (∫ W, |T n c W - t c| ∂(matsLaw M n)) < ε := by
  sorry

/-- Gaussian enlargement gives any fixed polynomial tail uniformly in the deterministic parameter. -/
theorem average_parameter_tail (R : ℝ) (hR : 0 ≤ R) (ε : ℝ) (hε : 0 < ε) (s : ℕ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ᶠ n in atTop, ∀ c : Fin r → ℝ, ‖c‖ ≤ R →
      matsLaw M n {W | ε ≤ |T n c W - t c|} ≤ ENNReal.ofReal (C / (n : ℝ) ^ s) := by
  sorry

/-- P68 R2 and P73 (22)–(26) applied to the deterministic parameter family before substitution. -/
theorem average_cube_complete : UniformLimit (matsLaw M) T t := by
  refine ⟨(average_compact_center mat tr σ φ ψ K h hφ hψ hh).1, ?_⟩
  sorry

end TensorEngine.Programs.NoRank.Initial
