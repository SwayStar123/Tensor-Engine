import Mathlib.Topology.Algebra.InfiniteSum.Real
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Complex.Exponential
import Mathlib.Analysis.SpecialFunctions.Exp

/-!
This file records the self-contained analytic cores of Lemma 4.2.  It does not
construct dyadic multilinear interpolation or formalize conditional Gaussian
laws: those require substantial measure-theoretic infrastructure absent from
the project.  `gaussian_characteristic_limit` proves the characteristic-
function passage once the conditional-Gaussian calculation has supplied its
displayed formula.  `interpolation_chaining_bound` proves (4.9) for any
interpolation operators satisfying (4.8), and
`geometric_interpolation_chaining_bound` gives its explicit geometric tail.
Thus the requested edge-counting expectation estimate and distributional
identification are intentionally left unclaimed.
-/

namespace TensorEngine.Readouts

open Filter Topology

/-- Gaussian characteristic functions converge when their quadratic covariance forms do. -/
theorem gaussian_characteristic_limit {T : Type*} (Q : ℕ → T → ℝ) (Qlim : T → ℝ)
    (φ : ℕ → T → ℂ)
    (hφ : ∀ n t, φ n t = Complex.exp (-(Q n t : ℂ) / 2))
    (hQ : ∀ t, Tendsto (fun n ↦ Q n t) atTop (𝓝 (Qlim t))) :
    ∀ t, Tendsto (fun n ↦ φ n t) atTop
      (𝓝 (Complex.exp (-(Qlim t : ℂ) / 2))) := by
  intro t
  simp_rw [hφ]
  exact (((Complex.continuous_ofReal.tendsto (Qlim t)).comp (hQ t)).neg.div_const 2).cexp

/-- Successive interpolation bounds sum to a bound on the limiting interpolation error. -/
theorem interpolation_chaining_bound {X : Type*} [PseudoMetricSpace X]
    (I : ℕ → X) (f : X) (D : ℕ → ℝ)
    (hstep : ∀ j, dist (I j) (I (j + 1)) ≤ D (j + 1))
    (hsum : Summable D) (hlim : Tendsto I atTop (𝓝 f)) (J : ℕ) :
    dist f (I J) ≤ ∑' n : ℕ, D (J + 1 + n) := by
  rw [dist_comm]
  have htail : Summable (fun n ↦ D (n + 1)) :=
    hsum.comp_injective Nat.succ_injective
  have h := dist_le_tsum_of_dist_le_of_tendsto (fun n ↦ D (n + 1))
    (fun n ↦ by simpa [Nat.add_comm] using hstep n) htail hlim J
  simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using h

/-- A geometric increment envelope gives the explicit denominator in the chaining bound. -/
theorem geometric_interpolation_chaining_bound {X : Type*} [PseudoMetricSpace X]
    (I : ℕ → X) (f : X) (A r : ℝ) (hr0 : 0 ≤ r) (hr1 : r < 1)
    (hstep : ∀ j, dist (I j) (I (j + 1)) ≤ A * r ^ (j + 1))
    (hlim : Tendsto I atTop (𝓝 f)) (J : ℕ) :
    dist f (I J) ≤ A * r ^ (J + 1) / (1 - r) := by
  rw [dist_comm]
  have hsum : Summable (fun n : ℕ ↦ A * r ^ (n + 1)) := by
    have hrnorm : ‖r‖ < 1 := by
      simpa [Real.norm_eq_abs, abs_of_nonneg hr0]
    exact (summable_geometric_of_norm_lt_one hrnorm).mul_left A |>.comp_injective
      Nat.succ_injective
  have h := dist_le_tsum_of_dist_le_of_tendsto (fun n ↦ A * r ^ (n + 1))
    (fun n ↦ by simpa [Nat.add_comm] using hstep n) hsum hlim J
  calc
    dist (I J) f ≤ ∑' n : ℕ, A * r ^ (J + n + 1) := h
    _ = A * r ^ (J + 1) / (1 - r) := by
      rw [show (fun n : ℕ ↦ A * r ^ (J + n + 1)) =
          fun n ↦ (A * r ^ (J + 1)) * r ^ n by
        funext n
        rw [pow_add]
        ring]
      rw [tsum_mul_left, tsum_geometric_of_lt_one hr0 hr1]
      rfl

end TensorEngine.Readouts
