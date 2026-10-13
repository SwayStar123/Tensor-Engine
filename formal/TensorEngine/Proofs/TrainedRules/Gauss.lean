/- The operator-norm event of Gaussian init matrices: on it every init matrix W0 = sd Z (Z standard Gaussian) has
   |W0 v|^2 <= 64 sd^2 (m + n) |v|^2 for all v (`Mlp2Hop`), and its complement has probability at most
   (9 e^-8)^(m+n) per matrix (the rectangular operator-norm theorem `Comp3.gaussian_rect_opNorm`). -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedRules.Mlp2Thm
import TensorEngine.Proofs.Composition3.RectOpNorm

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

section Gauss

variable {m nn : ℝ → ℕ}

/-- The event on which the Gaussian matrix Z (m x n, at width N) has |Z v|^2 <= 64 (m + n) |v|^2 for every v. -/
def GaussEv (Z : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ) (N : ℝ) : Set (Ω N) :=
  {ω | ∀ u : Fin (nn N) → ℝ, ∑ i, (∑ j, Z N i j ω * u j) ^ 2 ≤ 64 * ((nn N : ℝ) + m N) * ∑ j, u j ^ 2}

/-- On the event, W0 = sd Z has the operator-norm bound with constant 64 sd^2. -/
theorem opBound_of_gaussEv (Z : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ) (sd : ℝ) (N : ℝ) (ω : Ω N)
    (hω : ω ∈ GaussEv Z N) : OpBound (m N) (nn N) (64 * sd ^ 2) (fun i j => sd * Z N i j ω) := by
  intro v
  have h := hω v
  have e : ∑ i, (∑ j, sd * Z N i j ω * v j) ^ 2 = sd ^ 2 * ∑ i, (∑ j, Z N i j ω * v j) ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    have : ∑ j, sd * Z N i j ω * v j = sd * ∑ j, Z N i j ω * v j := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
    rw [this]; ring
  rw [e]
  calc sd ^ 2 * ∑ i, (∑ j, Z N i j ω * v j) ^ 2
      ≤ sd ^ 2 * (64 * ((nn N : ℝ) + m N) * ∑ j, v j ^ 2) := mul_le_mul_of_nonneg_left h (sq_nonneg sd)
    _ = _ := by ring

/-- The complement of the event has probability at most (9 e^-8)^(n + m) (independent standard Gaussian entries). -/
theorem measure_gaussEv_compl (Z : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ)
    (hind : ∀ N, iIndepFun (fun q : Fin (m N) × Fin (nn N) => Z N q.1 q.2))
    (hlaw : ∀ N i j, HasLaw (Z N i j) (gaussianReal 0 1)) (N : ℝ) :
    volume (GaussEv Z N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (nn N + m N)) :=
  Comp3.gaussian_rect_opNorm (Z N) (hind N) (hlaw N)

end Gauss

section Mlp2

variable {d0 n1 n2 n3 : ℝ → ℕ}

/-- The event on which all three init matrices of the MLP have their operator-norm bounds. -/
def Mlp2Event (Z1 : ∀ N, Fin (n1 N) → Fin (d0 N) → Ω N → ℝ) (Z2 : ∀ N, Fin (n2 N) → Fin (n1 N) → Ω N → ℝ)
    (Z3 : ∀ N, Fin (n3 N) → Fin (n2 N) → Ω N → ℝ) (N : ℝ) : Set (Ω N) :=
  GaussEv Z1 N ∩ GaussEv Z2 N ∩ GaussEv Z3 N

/-- The init matrices are sd times standard Gaussian matrices Z1, Z2, Z3. -/
def Mlp2IsGauss (M : Mlp2Net Ω d0 n1 n2 n3) (Z1 : ∀ N, Fin (n1 N) → Fin (d0 N) → Ω N → ℝ)
    (Z2 : ∀ N, Fin (n2 N) → Fin (n1 N) → Ω N → ℝ) (Z3 : ∀ N, Fin (n3 N) → Fin (n2 N) → Ω N → ℝ) : Prop :=
  (∀ N i j ω, M.L1.W0 N i j ω = M.L1.sd N * Z1 N i j ω) ∧ (∀ N i j ω, M.L2.W0 N i j ω = M.L2.sd N * Z2 N i j ω) ∧
  (∀ N i j ω, M.L3.W0 N i j ω = M.L3.sd N * Z3 N i j ω)

/-- Gaussian init matrices have their operator-norm bounds on `Mlp2Event`. -/
theorem mlp2Hop_of_gauss (M : Mlp2Net Ω d0 n1 n2 n3) (Z1 : ∀ N, Fin (n1 N) → Fin (d0 N) → Ω N → ℝ)
    (Z2 : ∀ N, Fin (n2 N) → Fin (n1 N) → Ω N → ℝ) (Z3 : ∀ N, Fin (n3 N) → Fin (n2 N) → Ω N → ℝ)
    (hg : Mlp2IsGauss M Z1 Z2 Z3) : Mlp2Hop M (Mlp2Event Z1 Z2 Z3) := by
  obtain ⟨h1, h2, h3⟩ := hg
  refine ⟨fun N ω hω => ?_, fun N ω hω => ?_, fun N ω hω => ?_⟩
  · have := opBound_of_gaussEv Z1 (M.L1.sd N) N ω hω.1.1
    simpa only [h1] using this
  · have := opBound_of_gaussEv Z2 (M.L2.sd N) N ω hω.1.2
    simpa only [h2] using this
  · have := opBound_of_gaussEv Z3 (M.L3.sd N) N ω hω.2
    simpa only [h3] using this

end Mlp2

end TensorEngine.Rules.Trained
