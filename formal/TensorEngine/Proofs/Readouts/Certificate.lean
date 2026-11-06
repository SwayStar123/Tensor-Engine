import Mathlib.MeasureTheory.Function.ConvergenceInMeasure
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import TensorEngine.Proofs.Readouts.UniformLimits

/-!
# The Gaussian-projection certificate's probabilistic steps (p20 Lemmas 4.1, 4.2)

Lemma 4.1: pointwise limits in probability plus a `q`-th moment bound on the Lipschitz constants give
uniform limits in probability (on any compact metric parameter space, the box `[0,1]^m` included).
Lemma 4.2's two probabilistic steps: a conditionally Gaussian vector whose conditional covariance
converges in probability has Gaussian limiting characteristic function; and the maximum of finitely
many nonnegative variables has mean at most `N^{1/q}` times their largest `L^q` norm (the dyadic
chaining increment bound (4.8)).
-/

namespace TensorEngine.Readouts

open MeasureTheory Filter Topology

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- Lemma 4.1: the limit is `L`-Lipschitz and the convergence is uniform in probability. -/
theorem uniform_limit_in_probability {X : Type*} [MetricSpace X] [CompactSpace X]
    (B : ℕ → Ω → X → ℝ) (b : X → ℝ) (K : ℕ → Ω → ℝ) (L q : ℝ) (hq : 1 ≤ q) (hL : 0 ≤ L)
    (hBm : ∀ d x, Measurable fun ω => B d ω x) (hKm : ∀ d, Measurable (K d))
    (hK0 : ∀ d ω, 0 ≤ K d ω) (hKi : ∀ d, Integrable (fun ω => K d ω ^ q) μ)
    (hKq : ∀ d, ∫ ω, K d ω ^ q ∂μ ≤ L ^ q)
    (hlip : ∀ d ω x y, |B d ω x - B d ω y| ≤ K d ω * dist x y)
    (hpt : ∀ x, TendstoInMeasure μ (fun d ω => B d ω x) atTop (fun _ => b x)) :
    (∀ x y, |b x - b y| ≤ L * dist x y) ∧
      ∀ η > 0, Tendsto (fun d => μ {ω | ∃ x, η < |B d ω x - b x|}) atTop (𝓝 0) := by
  sorry

/-- Lemma 4.2, finite-dimensional laws: if `Y_d` is conditionally centred Gaussian given `𝓑_d` with
covariance `K_d` (its conditional characteristic function is `exp(-½ tᵀ K_d t)`) and `K_d → K` in
probability entrywise, the characteristic functions converge to `exp(-½ tᵀ K t)`. -/
theorem charFun_tendsto_of_conditional_gaussian {k : ℕ} (𝓑 : ℕ → MeasurableSpace Ω)
    (h𝓑 : ∀ d, 𝓑 d ≤ ‹MeasurableSpace Ω›) (Y : ℕ → Ω → Fin k → ℝ)
    (Kd : ℕ → Ω → Fin k → Fin k → ℝ) (K : Fin k → Fin k → ℝ)
    (hY : ∀ d, Measurable (Y d)) (hKd : ∀ d i j, Measurable fun ω => Kd d ω i j)
    (hcond : ∀ d (t : Fin k → ℝ),
      μ[fun ω => Complex.exp (Complex.I * ∑ i, t i * Y d ω i) | 𝓑 d] =ᵐ[μ]
        fun ω => Complex.exp (-(∑ i, ∑ j, t i * Kd d ω i j * t j : ℝ) / 2))
    (hK : ∀ i j, TendstoInMeasure μ (fun d ω => Kd d ω i j) atTop (fun _ => K i j)) (t : Fin k → ℝ) :
    Tendsto (fun d => ∫ ω, Complex.exp (Complex.I * ∑ i, t i * Y d ω i) ∂μ) atTop
      (𝓝 (Complex.exp (-(∑ i, ∑ j, t i * K i j * t j : ℝ) / 2))) := by
  sorry

/-- (4.8)'s engine: the mean of the largest of `N` nonnegative variables is at most `N^{1/q}` times
their largest `L^q` norm (`E max ≤ (E max^q)^{1/q} ≤ (Σ_i E Z_i^q)^{1/q}`). -/
theorem integral_sup_le_card_rpow {ι : Type*} (S : Finset ι) (hS : S.Nonempty) (Z : ι → Ω → ℝ)
    (q A : ℝ) (hq : 1 ≤ q) (hZm : ∀ i, Measurable (Z i)) (hZ0 : ∀ i ω, 0 ≤ Z i ω)
    (hZi : ∀ i, Integrable (fun ω => Z i ω ^ q) μ) (hA : ∀ i ∈ S, ∫ ω, Z i ω ^ q ∂μ ≤ A ^ q)
    (hA0 : 0 ≤ A) :
    ∫ ω, S.sup' hS (fun i => Z i ω) ∂μ ≤ (S.card : ℝ) ^ (1 / q) * A := by
  sorry

end TensorEngine.Readouts
