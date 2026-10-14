/- Definitions the RatesPair claims are stated about (imported by `Generated/RatesPair.lean`): O(1/n) rates for the
   Gram matrix of K inputs pushed through the SAME weights of an MLP at init (`Limits.pre`, `Limits.law`), with an
   unbounded Lipschitz activation. The limit is the K x K kernel (`kernelK`), whose Gaussian averages are taken
   over N(0, S) written as √S Z (`gaussK`, Z standard Gaussian in ℝ^K, √S = `CFC.sqrt`; for a positive semi-definite
   S the law does not depend on the factor, `RatesPair.gaussK_eq_factor`). No proofs here: they are in
   `Proofs/RatesPair/*.lean`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Proofs.Rates.PairDefs

open MeasureTheory ProbabilityTheory
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.RatesPair

/-- K × K real matrices. -/
abbrev Mat (K : ℕ) := Matrix (Fin K) (Fin K) ℝ

/-- The standard Gaussian on ℝ^K (iid N(0, 1) coordinates). -/
def stdK (K : ℕ) : Measure (Fin K → ℝ) := Measure.pi fun _ => gaussianReal 0 1

/-- E f(Y), Y ~ N(0, S): the integral of f(√S z) against the standard Gaussian, √S = `CFC.sqrt S` (for a
    positive semi-definite S it is the symmetric positive semi-definite square root; any other factor C with
    C Cᵀ = S gives the same value, `gaussK_eq_factor`). -/
def gaussK {K : ℕ} (S : Mat K) (f : (Fin K → ℝ) → ℝ) : ℝ :=
  ∫ z, f (Matrix.mulVec (CFC.sqrt S) z) ∂(stdK K)

/-- The squared Frobenius norm Σ_ab A_ab². -/
def fro2 {K : ℕ} (A : Mat K) : ℝ := ∑ a, ∑ b, A a b ^ 2

/-- The trace Σ_a A_aa. -/
def trK {K : ℕ} (A : Mat K) : ℝ := ∑ a, A a a

/-- The quadratic form vᵀ S v. -/
def quad {K : ℕ} (S : Mat K) (v : Fin K → ℝ) : ℝ := ∑ a, v a * ∑ b, S a b * v b

/-- The mean-product Gram matrix (1/d) (Σ_j u_a j u_b j)_ab of K vectors in ℝ^d. -/
def meanGram {K : ℕ} (d : ℕ) (u : Fin K → Fin d → ℝ) : Mat K :=
  fun a b => Rates.meanProd d (u a) (u b)

/-- The limit of the Gram data (1/d) ⟨a^l_a, a^l_b⟩ of the K inputs of layer l + 1 (a^0 = x, a^l = φ(h^l)):
    P_0 = meanGram x, P_(l+1) = E[φ(U_a) φ(U_b)], U ~ N(0, σ² P_l). -/
def postKernelK (σ : ℝ) (φ : ℝ → ℝ) {K d0 : ℕ} (x : Fin K → Fin d0 → ℝ) : ℕ → Mat K
  | 0 => meanGram d0 x
  | l + 1 => fun a b => gaussK (σ ^ 2 • postKernelK σ φ x l) (fun y => φ (y a) * φ (y b))

/-- The K × K kernel Σ_l = σ² P_l: the limit covariance of the pre-activations (h^(l+1)(x_a))_a of layer l + 1. -/
def kernelK (σ : ℝ) (φ : ℝ → ℝ) {K d0 : ℕ} (x : Fin K → Fin d0 → ℝ) (l : ℕ) : Mat K :=
  σ ^ 2 • postKernelK σ φ x l

/-- The empirical Gram data (1/fan_in) ⟨a^l_a, a^l_b⟩ of the K layer inputs (post_l of each input x_a). -/
def empG (d0 n : ℕ) (σ : ℝ) (φ : ℝ → ℝ) {K : ℕ} (x : Fin K → Fin d0 → ℝ) (l : ℕ)
    (ω : Limits.Space d0 n l) : Mat K :=
  fun a b => Rates.meanProd (Limits.fanIn d0 n l) (Limits.post d0 n σ φ (x a) l ω)
    (Limits.post d0 n σ φ (x b) l ω)

/-! ### Explicit constants

For a limit covariance S = Σ_l with trace tS and smallest-eigenvalue lower bound lam (v ↦ vᵀ S v ≥ lam |v|²),
a test function f with |f y − f y'| ≤ (A + B (‖y‖₁ + ‖y'‖₁)) ‖y − y'‖₁ (‖·‖₁ = Σ_a |y_a|) and K inputs. -/

/-- Variance bound of a layer's row average, the part without the empirical Gram's deviation. -/
def varC0 (A B : ℝ) (K : ℕ) (tS : ℝ) : ℝ := 3 * A ^ 2 * K ^ 2 * tS + 12 * B ^ 2 * K ^ 4 * tS ^ 2

/-- Variance bound, the factor of the deviation ‖G − S‖²_F. -/
def varC1 (A B : ℝ) (K : ℕ) (tS : ℝ) : ℝ := A ^ 2 * K ^ 3 / tS + 12 * B ^ 2 * K ^ 5

/-- The constant of the square-root perturbation: ‖√G − √S‖²_F ≤ cStar ‖G − S‖_F. -/
def cStar (K : ℕ) (tS lam : ℝ) : ℝ := 2 * Real.sqrt (tS / lam) + 2 * Real.sqrt K

/-- The Gaussian mean's dependence on the covariance: (E f(√G Z) − E f(√S Z))² ≤ meanC ‖G − S‖²_F. -/
def meanC (A B : ℝ) (K : ℕ) (tS lam : ℝ) : ℝ :=
  2 * (A + 2 * B * K * Real.sqrt tS) ^ 2 * K ^ 2 / lam + 2 * B ^ 2 * K ^ 4 * cStar K tS lam ^ 2

/-- C_l(n): E ‖empG_l − P_l‖²_F ≤ C_l(n) / n for the K layer inputs of layer l + 1 (`empG`, `postKernelK`);
    C_0 = 0, C_(l+1) = K² varC0 + K² (varC1 / n + meanC) σ⁴ C_l, evaluated at the data of Σ_l = `kernelK l`
    (trace, lower bound lam l) and the entry class f = φ(y_a) φ(y_b) with A = 2 L |φ 0|, B = L². -/
def gramConst (σ : ℝ) (φ : ℝ → ℝ) (L : ℝ) {K d0 : ℕ} (x : Fin K → Fin d0 → ℝ) (lam : ℕ → ℝ) (n : ℕ) :
    ℕ → ℝ
  | 0 => 0
  | l + 1 => K ^ 2 * varC0 (2 * L * |φ 0|) (L ^ 2) K (trK (kernelK σ φ x l))
      + K ^ 2 * (varC1 (2 * L * |φ 0|) (L ^ 2) K (trK (kernelK σ φ x l)) / n
        + meanC (2 * L * |φ 0|) (L ^ 2) K (trK (kernelK σ φ x l)) (lam l)) * σ ^ 4
        * gramConst σ φ L x lam n l

/-- The constant of one entry ⟨h_a, h_b⟩_n of the pre-activation Gram matrix:
    E (⟨h_a, h_b⟩_n − Σ_l,ab)² ≤ crossConst / n. -/
def crossConst (σ : ℝ) (φ : ℝ → ℝ) (L : ℝ) {K d0 : ℕ} (x : Fin K → Fin d0 → ℝ) (lam : ℕ → ℝ) (n : ℕ)
    (l : ℕ) (a b : Fin K) : ℝ :=
  8 * (kernelK σ φ x l a a ^ 2 + kernelK σ φ x l b b ^ 2) + (16 / n + 2) * σ ^ 4 * gramConst σ φ L x lam n l

/-- The constant of an LΨ-Lipschitz (ℓ¹) test function Ψ of the K pre-activations:
    E ((1/n) Σ_i Ψ(h_i) − E Ψ(Y))² ≤ testConst / n, Y ~ N(0, Σ_l). -/
def testConst (σ : ℝ) (φ : ℝ → ℝ) (L LΨ : ℝ) {K d0 : ℕ} (x : Fin K → Fin d0 → ℝ) (lam : ℕ → ℝ) (n : ℕ)
    (l : ℕ) : ℝ :=
  3 * LΨ ^ 2 * K ^ 2 * trK (kernelK σ φ x l)
    + (LΨ ^ 2 * K ^ 3 / (n * trK (kernelK σ φ x l)) + 2 * LΨ ^ 2 * K ^ 2 / lam l) * σ ^ 4
      * gramConst σ φ L x lam n l

/-! ### The 2 × 2 case (round 3's `Rates.Cov2`) -/

/-- The matrix [[a, c], [c, b]] of a `Cov2`. -/
def covMat (S : Rates.Cov2) : Mat 2 := Matrix.of ![![S.a, S.c], ![S.c, S.b]]

/-- Its Cholesky factor [[√a, 0], [c/√a, √(b − c²/a)]]. -/
def cholMat (S : Rates.Cov2) : Mat 2 :=
  Matrix.of ![![Real.sqrt S.a, 0], ![S.c / Real.sqrt S.a, Real.sqrt (S.b - S.c ^ 2 / S.a)]]

/-- A lower bound of the smallest eigenvalue of a nondegenerate 2 × 2 covariance: det / (a + b). -/
def pairLam (S : Rates.Cov2) : ℝ := S.a * (S.b - S.c ^ 2 / S.a) / (S.a + S.b)

end TensorEngine.RatesPair
