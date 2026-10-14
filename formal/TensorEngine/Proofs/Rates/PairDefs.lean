/- Definitions for the rate of the cross-input kernel (two inputs x, x' through the SAME weights; imported by
   `Generated/Rates.lean`): the centred Gaussian pair with covariance [[a, c], [c, b]] in Cholesky form, the
   pair kernel recursion, and the explicit constants. No proofs here; they are in `Proofs/Rates/Pair*.lean`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Probability.Distributions.Gaussian.Real
import TensorEngine.OpsReal

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Rates

/-- The mean of products (1/d) Σ_j u_j v_j (the cross-input analogue of `Ops.meanSquare`). -/
def meanProd (d : ℕ) (u v : Fin d → ℝ) : ℝ := (∑ j, u j * v j) / d

/-- A 2 × 2 covariance [[a, c], [c, b]]. -/
structure Cov2 where
  a : ℝ
  c : ℝ
  b : ℝ

/-- The Cholesky map z ↦ (√a z₀, (c/√a) z₀ + √(b − c²/a) z₁): for a > 0 and a b ≥ c² it maps a standard
    Gaussian z ∈ ℝ² to the centred Gaussian pair with covariance [[a, c], [c, b]]. -/
def chol (S : Cov2) (z : Fin 2 → ℝ) : ℝ × ℝ :=
  (Real.sqrt S.a * z 0, S.c / Real.sqrt S.a * z 0 + Real.sqrt (S.b - S.c ^ 2 / S.a) * z 1)

/-- E f(U, U') for the centred Gaussian pair (U, U') with covariance S (Cholesky form, Z ~ N(0, I₂)). -/
def gauss2 (f : ℝ × ℝ → ℝ) (S : Cov2) : ℝ :=
  ∫ z, f (chol S z) ∂(Measure.pi fun _ : Fin 2 => gaussianReal 0 1)

/-- The pair kernel: the limit covariance of the pre-activations (h^(l+1)(x), h^(l+1)(x')) of layer l + 1:
    Σ_0 = σ² [[ms x, ⟨x, x'⟩], [⟨x, x'⟩, ms x']], Σ_(l+1) = σ² E[(φ(U)², φ(U) φ(U'), φ(U')²)], (U, U') ~ Σ_l. -/
def kernel2 (σ : ℝ) (φ : ℝ → ℝ) {d0 : ℕ} (x x' : Fin d0 → ℝ) : ℕ → Cov2
  | 0 => ⟨σ ^ 2 * Ops.meanSquare d0 x, σ ^ 2 * meanProd d0 x x', σ ^ 2 * Ops.meanSquare d0 x'⟩
  | l + 1 => ⟨σ ^ 2 * gauss2 (fun y => φ y.1 ^ 2) (kernel2 σ φ x x' l),
      σ ^ 2 * gauss2 (fun y => φ y.1 * φ y.2) (kernel2 σ φ x x' l),
      σ ^ 2 * gauss2 (fun y => φ y.2 ^ 2) (kernel2 σ φ x x' l)⟩

/-- The perturbation gain of the Cholesky factor at S (a > 0, a b > c²): squared factor distance ≤
    cholGain S · ((a' − a)² + (c' − c)² + (b' − b)²) for every empirical covariance (a', c', b')
    (`Rates.chol_perturb`). -/
def cholGain (S : Cov2) : ℝ :=
  3 * (1 / S.a + ((1 + Real.sqrt S.b / Real.sqrt S.a) / Real.sqrt S.a) ^ 2
    + ((1 + 2 * |S.c / Real.sqrt S.a| * ((1 + Real.sqrt S.b / Real.sqrt S.a) / Real.sqrt S.a)
          + ((1 + Real.sqrt S.b / Real.sqrt S.a) / Real.sqrt S.a) ^ 2) / Real.sqrt (S.b - S.c ^ 2 / S.a)
        + 2 * Real.sqrt S.b + 1 / Real.sqrt S.b) ^ 2)

/-- C_l: E[(ms a^l − P11)² + (⟨a^l, a'^l⟩ − P12)² + (ms a'^l − P22)²] ≤ C_l / n for the inputs a^l, a'^l of layer
    l + 1 (Σ_l = σ² P_l), φ bounded by B and L-Lipschitz: C_0 = 0,
    C_(l+1) = 3 B⁴ + 36 B² L² cholGain(Σ_l) σ⁴ C_l. -/
def pairConst (σ : ℝ) (φ : ℝ → ℝ) (B L : ℝ) {d0 : ℕ} (x x' : Fin d0 → ℝ) : ℕ → ℝ
  | 0 => 0
  | l + 1 => 3 * B ^ 4 + 36 * B ^ 2 * L ^ 2 * cholGain (kernel2 σ φ x x' l) * σ ^ 4 * pairConst σ φ B L x x' l

/-- The constant of the pre-activations' cross term: E(⟨h, h'⟩_n − Σ_l.c)² ≤ crossConst / n. -/
def crossConst (σ : ℝ) (φ : ℝ → ℝ) (B L : ℝ) {d0 : ℕ} (x x' : Fin d0 → ℝ) (n l : ℕ) : ℝ :=
  8 * ((kernel2 σ φ x x' l).a ^ 2 + (kernel2 σ φ x x' l).b ^ 2) + (8 / n + 2) * σ ^ 4 * pairConst σ φ B L x x' l

/-- The constant of a Lψ-Lipschitz test function ψ of the pair:
    E((1/n) Σ_i ψ(h_i, h'_i) − E ψ(U, U'))² ≤ pairTestConst / n. -/
def pairTestConst (σ : ℝ) (φ : ℝ → ℝ) (B L Lψ : ℝ) {d0 : ℕ} (x x' : Fin d0 → ℝ) (n l : ℕ) : ℝ :=
  Lψ ^ 2 * (6 * ((kernel2 σ φ x x' l).a + (kernel2 σ φ x x' l).b)
    + (2 / (n * (kernel2 σ φ x x' l).a) + 2 / (n * (kernel2 σ φ x x' l).b)
      + 3 * cholGain (kernel2 σ φ x x' l)) * σ ^ 4 * pairConst σ φ B L x x' l)

end TensorEngine.Rates
