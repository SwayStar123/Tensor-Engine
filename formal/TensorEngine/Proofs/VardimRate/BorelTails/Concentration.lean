import TensorEngine.Proofs.VardimRate.BorelTails.Model
import TensorEngine.Proofs.Programs.Measurable.ProductIneq

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs

/-- The two scales for unconditional i.i.d. truncation. -/
inductive TailScale
  | power (β : ℝ)
  | logarithmic (γ : ℝ)

/-- Real exponent scale, evaluated on nonnegative arguments. -/
def TailScale.eval : TailScale → ℝ → ℝ
  | .power β => fun x => x ^ β
  | .logarithmic γ => logScale γ

/-- Allowed range before applying dominated truncation. -/
def TailScale.Valid : TailScale → Prop
  | .power β => 0 < β ∧ β ≤ 1
  | .logarithmic γ => 1 < γ

/-- Dominated one-sided concentration with constants uniform in the dominated observable. -/
lemma dominated_iid_tail {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (H : TailScale) (hH : H.Valid) (Y : Ω → ℝ) (hY : Measurable Y) (hY₀ : ∀ x, 0 ≤ Y x)
    (K a : ℝ) (hK : 0 < K) (ha : 0 < a)
    (hdom : ∀ t ≥ 0, μ {x | t < Y x} ≤ ENNReal.ofReal (K * Real.exp (-(a * H.eval t)))) :
    ∃ C > (0 : ℝ), ∃ c > (0 : ℝ), ∀ (X : Ω → ℝ), Measurable X →
      (∀ x, 0 ≤ X x ∧ X x ≤ Y x) → ∀ (m : ℕ), 0 < m → ∀ δ : ℝ, 0 < δ → δ ≤ 1 →
        Measure.pi (fun _ : Fin m => μ)
          {x | (∫ z, X z ∂μ) + δ < (∑ i, X (x i)) / m} ≤
            ENNReal.ofReal (C * Real.exp (-(c * δ^2 * H.eval m))) := by
  sorry

/-- Gaussian marginal comparison in L¹, uniform in the means. -/
lemma gaussian_kernel_l1 (a a' s s' σ : ℝ) (hσ : 0 < σ) (hs : σ ≤ s) (hs' : σ ≤ s') :
    (∫ y, |gaussianPDFReal a (s^2).toNNReal y - gaussianPDFReal a' (s'^2).toNNReal y|) ≤
      (2 / σ) * (|a - a'| + |s - s'|) := by
  sorry

/-- Bounded Borel projected-column concentration about the independent centre, up to the trace bias. -/
lemma projected_bounded_tail {m : ℕ} (hm : 0 < m) (P : Matrix (Fin m) (Fin m) ℝ)
    (hP : P.transpose = P) (hP₂ : P * P = P) (hdiag : ∀ i, P i i ≤ 1/4)
    (a : Fin m → ℝ) (s M t : ℝ) (hs : 0 < s) (hM : 0 < M) (ht : 0 < t)
    (f : Fin m → ℝ → ℝ) (hf : ∀ i, Measurable (f i)) (hb : ∀ i x, |f i x| ≤ M) :
    stdPi m {e | t + 4 * M * P.trace / m ≤
      |((∑ i, f i (a i + s * (((1 : Matrix (Fin m) (Fin m) ℝ) - P).mulVec e) i)) -
        ∑ i, ∫ z, f i (a i + s*z) ∂gaussianReal 0 1) / m|} ≤
      ENNReal.ofReal (2 * Real.exp (-((m : ℝ) * t^2 / (4 * M^2)))) := by
  sorry

end TensorEngine.VardimReal.BorelTails
