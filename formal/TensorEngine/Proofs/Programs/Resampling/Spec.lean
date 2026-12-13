/- NETSOR⊤+ programs, local class 𝒜 and stagewise pivot hypotheses. -/
import TensorEngine.Proofs.Programs.Degenerate.FrozenDefs
import TensorEngine.Proofs.Programs.Resampling.ClassA
import TensorEngine.Proofs.Programs.Resampling.Pivots

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

/-- Borel maps, continuous at the limiting pair a.e., with polynomial row growth locally in the parameters. -/
structure LocalRegAt {P : Type*} [NormedAddCommGroup P] [MeasurableSpace P] {k : ℕ}
    (f : P → (Fin k → ℝ) → ℝ) (p₀ : P) (z : (Fin k → ℝ) → Fin k → ℝ) : Prop where
  measurable : Measurable (Function.uncurry f)
  continuous : ∀ᵐ ξ ∂(stdPi k), ContinuousAt (Function.uncurry f) (p₀, z ξ)
  growth : ∃ δ > 0, ∃ (C : ℝ) (p : ℕ), 0 ≤ C ∧
    ∀ m u, ‖m - p₀‖ ≤ δ → |f m u| ≤ C * (1 + ‖u‖) ^ p

/-- Layout and maps of a fixed NETSOR⊤⁺ horizon. -/
structure Spec (M : ℕ) where
  mat : ℕ → Fin M
  tr : ℕ → Bool
  σ : ℕ → ℝ
  φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ
  ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ
  K : ℕ

variable {M : ℕ} (p : Spec M)

/-- Global regularity of the layout's input and moment maps. -/
abbrev Spec.Global : Prop := ClassA p.mat p.tr p.σ p.φ p.ψ p.K

/-- Limit parameter array at stage k. -/
abbrev Spec.star (k : ℕ) := thetaStarG p.mat p.tr p.σ p.φ p.ψ p.K k

/-- Limit row at stage k. -/
abbrev Spec.row (k : ℕ) := zG p.mat p.tr p.σ p.φ k (p.star k)

/-- Limit moment, including the final readout moment. -/
abbrev Spec.mstar (b : ℕ) := momStar p.mat p.tr p.σ p.φ p.ψ p.K b

/-- Executed rows at stage k, with actual program feedback. -/
abbrev Spec.rows (k n : ℕ) (W : Idx M n → ℝ) :=
  gvarsT p.mat p.tr (xM p.σ p.φ p.ψ) n k W

/-- Executed moment read from the stage-k rows. -/
abbrev Spec.moment (k b n : ℕ) (W : Idx M n → ℝ) := momF p.ψ (p.rows k n W) b

/-- Empirical pivot of the executed program. -/
abbrev Spec.pivot (n a : ℕ) := empPivot p.mat p.tr p.σ p.φ p.ψ n a

/-- Pivot of the limiting Gram matrix. -/
abbrev Spec.pivotStar (a : ℕ) :=
  cholRec (cls p.mat p.tr) (gramG p.mat p.tr p.σ p.φ a (p.star a)) a a

/-- Local-in-moment analogue of ClassA. -/
structure ClassALoc : Prop where
  measurablePhiTail : ∀ a, p.K ≤ a → Measurable (stacked (p.φ a))
  measurablePsiTail : ∀ a, p.K < a → Measurable (stacked (p.ψ a))
  input : ∀ a < p.K, LocalRegAt (p.φ a) (fun b => p.mstar b) (p.row a)
  moment : ∀ b ≤ p.K, LocalRegAt (p.ψ b) (fun c => p.mstar c) (p.row b)

/-- Rank stability of the fixed program at rate I. -/
abbrev Spec.rank (I : (ℕ → ℝ≥0∞) → Prop) := RankStableI I p.mat p.tr p.σ p.φ p.ψ p.K

/-- Stagewise rank hypothesis for the fixed program. -/
abbrev Spec.pivots (I : (ℕ → ℝ≥0∞) → Prop) (k : ℕ) := PivotsOKI I p.mat p.tr p.σ p.φ p.ψ p.K k

/-- A row test reading all moments, including m_K. -/
abbrev Spec.Test := (Fin (p.K + 1) → ℝ) → (Fin p.K → ℝ) → ℝ

/-- Empirical average of a moment-reading test. -/
def Spec.average (f : p.Test) (n : ℕ) (W : Idx M n → ℝ) : ℝ :=
  (∑ i, f (fun b => p.moment p.K b n W) (p.rows p.K n W i)) / n

/-- Gaussian readout of a moment-reading test. -/
def Spec.expect (f : p.Test) : ℝ := ∫ ξ, f (fun b => p.mstar b) (p.row p.K ξ) ∂(stdPi p.K)

/-- Global tests use the polynomial bound on the product of the moment and row spaces. -/
def Spec.GlobalTest (f : p.Test) : Prop :=
  Measurable (Function.uncurry f) ∧
  (∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ v, |Function.uncurry f v| ≤ C * (1 + ‖v‖) ^ q) ∧
  ∀ᵐ ξ ∂(stdPi p.K), ContinuousAt (Function.uncurry f) ((fun b => p.mstar b), p.row p.K ξ)

/-- Local test regularity at the final moment vector and row. -/
abbrev Spec.LocalTest (f : p.Test) := LocalRegAt f (fun b => p.mstar b) (p.row p.K)

/-- Readout convergence for all local tests and moments. -/
def LocalConclusion (I : (ℕ → ℝ≥0∞) → Prop) : Prop :=
  (∀ b ≤ p.K, CvI I (matsLaw M) (p.moment p.K b) (p.mstar b)) ∧
  ∀ f : p.Test, p.LocalTest f → CvI I (matsLaw M) (p.average f) (p.expect f)

/-- Stagewise convergence of moments and row tests, with moment-reading tests at the terminal stage. -/
def GlobalStage (I : (ℕ → ℝ≥0∞) → Prop) : Prop :=
  ∀ {M : ℕ} (p : Spec M), p.Global → ∀ k ≤ p.K, p.pivots I k →
    (∀ b ≤ k, CvI I (matsLaw M) (p.moment k b) (p.mstar b)) ∧
    (∀ f : (Fin k → ℝ) → ℝ, Measurable f → RegAt f (p.row k) →
      CvI I (matsLaw M) (fun n W => (∑ i, f (p.rows k n W i)) / n)
        (∫ ξ, f (p.row k ξ) ∂(stdPi k))) ∧
    (k = p.K → ∀ f : p.Test, p.GlobalTest f → CvI I (matsLaw M) (p.average f) (p.expect f))

end TensorEngine.Programs.GenX.ParamControlled
