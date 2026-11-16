/- limit_readout_class_identities and iid_label_integration (P115 (1)-(2), step 2): the limit readout's class compression and its label integration. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.Matrix.MeasurableSpace
import Mathlib.Probability.IdentDistrib

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace KappaEstimator

theorem limit_readout_class_identities :
  ∀ {K : ℕ}, 0 < K →
    let u : Fin K → ℝ := fun _ => (K : ℝ)⁻¹
    let r0 : Fin K → Fin K → ℝ := fun y => u - Pi.single y 1
    let H0 : Matrix (Fin K) (Fin K) ℝ := Matrix.diagonal u - Matrix.vecMulVec u u
    (∀ c d : Fin K, r0 c ⬝ᵥ r0 d = (if c = d then 1 else 0) - (K : ℝ)⁻¹) ∧
    (∀ d : Fin K, Matrix.mulVec H0 (r0 d) = (K : ℝ)⁻¹ • r0 d) ∧
    (∀ c d : Fin K, r0 c ⬝ᵥ Matrix.mulVec H0 (r0 d) = (K : ℝ)⁻¹ * ((if c = d then 1 else 0) - (K : ℝ)⁻¹)) ∧
    (∀ {D : ℕ} (cls : Fin D → Fin K), Function.Injective cls →
      let C : Matrix (Fin D) (Fin D) ℝ := Matrix.of fun i j => r0 (cls i) ⬝ᵥ r0 (cls j)
      C = 1 - (K : ℝ)⁻¹ • Matrix.of (fun _ _ => (1 : ℝ)) ∧
        Matrix.mulVec C (fun _ => 1) = (1 - (D : ℝ) / K) • (fun _ => (1 : ℝ)) ∧
        ∀ x : Fin D → ℝ, ∑ i, x i = 0 → Matrix.mulVec C x = x) ∧
    ∀ {NH NT : ℕ} (lam : ℝ) (k : Matrix (Fin NH) (Fin NT) ℝ) (q : Fin NT → ℝ) (v : Fin NH → ℝ)
        (yH : Fin NH → Fin K) (yT : Fin NT → Fin K),
      let fdot : Fin NH → Fin K → ℝ := fun a => -(lam • ∑ i, (q i * k a i) • r0 (yT i))
      -(∑ a, v a * (r0 (yH a) ⬝ᵥ fdot a))
          = lam * ∑ a, ∑ i, v a * q i * k a i * ((if yH a = yT i then 1 else 0) - (K : ℝ)⁻¹) ∧
        ∑ a, v a * (fdot a ⬝ᵥ Matrix.mulVec H0 (fdot a))
          = lam ^ 2 / K * ∑ a, ∑ i, ∑ j, v a * q i * q j * k a i * k a j *
              ((if yT i = yT j then 1 else 0) - (K : ℝ)⁻¹) := by
  sorry

theorem iid_label_integration :
  ∀ {K NH NT : ℕ} (π : Fin K → ℝ), 0 < K → (∀ c, 0 ≤ π c) → ∑ c, π c = 1 →
    let u : Fin K → ℝ := fun _ => (K : ℝ)⁻¹
    let r0 : Fin K → Fin K → ℝ := fun y => u - Pi.single y 1
    let H0 : Matrix (Fin K) (Fin K) ℝ := Matrix.diagonal u - Matrix.vecMulVec u u
    let P : (n : ℕ) → (Fin n → Fin K) → ℝ := fun n y => ∏ i, π (y i)
    (∑ c, ∑ d, π c * π d * (r0 c ⬝ᵥ r0 d) = ∑ c, π c ^ 2 - (K : ℝ)⁻¹ ∧
      ∑ c, π c * (r0 c ⬝ᵥ r0 c) = 1 - (K : ℝ)⁻¹) ∧
    ∀ (lam : ℝ) (k : Matrix (Fin NH) (Fin NT) ℝ) (q : Fin NT → ℝ) (v : Fin NH → ℝ),
      let fdot : (Fin NT → Fin K) → Fin NH → Fin K → ℝ := fun yT a => -(lam • ∑ i, (q i * k a i) • r0 (yT i))
      ∑ yH : Fin NH → Fin K, ∑ yT : Fin NT → Fin K,
          P NH yH * P NT yT * -(∑ a, v a * (r0 (yH a) ⬝ᵥ fdot yT a))
        = lam * (∑ c, π c ^ 2 - (K : ℝ)⁻¹) * ∑ a, ∑ i, v a * q i * k a i ∧
      ∑ yT : Fin NT → Fin K, P NT yT * ∑ a, v a * (fdot yT a ⬝ᵥ Matrix.mulVec H0 (fdot yT a))
        = lam ^ 2 / K * ∑ a, ∑ i, ∑ j, v a * q i * q j * k a i * k a j *
            (if i = j then 1 - (K : ℝ)⁻¹ else ∑ c, π c ^ 2 - (K : ℝ)⁻¹) := by
  sorry

end KappaEstimator
end TensorEngine
