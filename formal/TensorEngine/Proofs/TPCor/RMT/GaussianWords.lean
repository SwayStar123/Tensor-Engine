import Mathlib.Probability.Distributions.Gaussian.Multivariate
import TensorEngine.Proofs.Programs.Stability.Defs
import TensorEngine.Proofs.TPCor.RMT.Moments

open MeasureTheory Filter
open scoped Topology

noncomputable section

namespace TensorEngine.TPCor.RMT

/-- A real Gaussian generator in either orientation, or a member of one external algebra. -/
inductive Letter (M D : ℕ) where
  | weight (w : Fin M) (transpose : Bool)
  | external (d : Fin D)
  deriving DecidableEq

def Letter.eval {M D n : ℕ} (W : Fin M → Square n) (B : Fin D → Square n) :
    Letter M D → Square n
  | .weight w tr => if tr then (W w).conjTranspose else W w
  | .external d => B d

def wordTrace {M D n : ℕ} (v : List (Letter M D)) (W : Fin M → Square n)
    (B : Fin D → Square n) : ℝ := normalizedTrace ((v.map (Letter.eval W B)).prod)

private def opposite {M D : ℕ} (w : Fin M) (tr : Bool) : Letter M D → Bool
  | .weight w' tr' => decide (w = w' ∧ tr ≠ tr')
  | .external _ => false

/-- A matched circular pair splits a trace in two. External letters retain their order on each face. -/
def planar {M D n : ℕ} (B : Fin D → Square n) :
    ℕ → Square n → List (Letter M D) → ℝ
  | 0, A, [] => normalizedTrace A
  | 0, _, _ :: _ => 0
  | t + 1, A, [] => normalizedTrace A
  | t + 1, A, .external d :: v => planar B t (A * B d) v
  | t + 1, A, .weight w tr :: v =>
    ∑ j : Fin v.length, if opposite w tr (v.get j) then
      planar B t 1 (v.take j.val) * planar B t A (v.drop (j.val + 1)) else 0

def planarTrace {M D n : ℕ} (v : List (Letter M D)) (B : Fin D → Square n) : ℝ :=
  planar B v.length 1 v

variable {M D : ℕ}

def wordMean {n : ℕ} (v : List (Letter M D)) (B : Fin D → Square n) : ℝ :=
  ∫ G, wordTrace v (gaussianFamily G) B ∂(Programs.matsLaw M n)

/-- The two-boundary error in a Gaussian trace contraction is uniformly O(n⁻²). -/
theorem word_covariance_bound (u v : List (Letter M D)) (R : ℝ) :
    ∃ C : ℝ, ∀ (n : ℕ) (B : Fin D → Square (n + 1)),
      (∀ d, Programs.Stab.OpNormLe (B d) R) →
      |∫ G, (wordTrace u (gaussianFamily G) B - wordMean u B) *
        (wordTrace v (gaussianFamily G) B - wordMean v B) ∂(Programs.matsLaw M (n + 1))| ≤
        C / (n + 1 : ℝ) ^ 2 := by
  sorry

/-- One Gaussian integration by parts splits the head from an oppositely oriented occurrence. -/
theorem word_mean_cut (u : List (Fin D)) (w : Fin M) (t : Bool) (v : List (Letter M D)) (R : ℝ) :
    ∃ C : ℝ, ∀ (n : ℕ) (B : Fin D → Square (n + 1)),
      (∀ d, Programs.Stab.OpNormLe (B d) R) →
      let prefixLetters := u.map (Letter.external (M := M))
      |wordMean (prefixLetters ++ (.weight w t :: v)) B -
        ∑ j : Fin v.length, if opposite w t (v.get j) then
          wordMean (v.take j.val) B * wordMean (prefixLetters ++ v.drop (j.val + 1)) B
        else 0| ≤ C / (n + 1 : ℝ) := by
  sorry

/-- Gaussian integration by parts leaves the opposite-orientation planar cuts at leading order. -/
theorem word_mean_planar (v : List (Letter M D)) (R : ℝ) :
    ∃ C : ℝ, ∀ (n : ℕ) (B : Fin D → Square (n + 1)),
      (∀ d, Programs.Stab.OpNormLe (B d) R) →
      |wordMean v B - planarTrace v B| ≤ C / (n + 1 : ℝ) := by
  sorry

/-- The Gaussian rotation bound has a dimension-independent exponent for Euclidean Lipschitz tests. -/
theorem gaussian_lipschitz_tail {q : ℕ} (F : EuclideanSpace ℝ (Fin q) → ℝ) (K : NNReal)
    (hK : 0 < K) (hF : LipschitzWith K F) (t : ℝ) (ht : 0 < t) :
    let γ := ProbabilityTheory.stdGaussian (EuclideanSpace ℝ (Fin q))
    γ {x | t ≤ |F x - ∫ y, F y ∂γ|} ≤
      ENNReal.ofReal (2 * Real.exp (-(2 * t ^ 2) / (Real.pi ^ 2 * (K : ℝ) ^ 2))) := by
  sorry

/-- On a common Gaussian operator ball the fixed-test fluctuation tail has speed n². -/
theorem word_localized_tail (v : List (Letter M D)) (R ε : ℝ) (hε : 0 < ε) :
    ∃ c : ℝ, 0 < c ∧ ∀ᶠ n : ℕ in atTop, ∀ (B : Fin D → Square (n + 1)),
      (∀ d, Programs.Stab.OpNormLe (B d) R) →
      (Programs.matsLaw M (n + 1))
        {G | (∀ w, Programs.Stab.OpNormLe (gaussianFamily G w) 8) ∧
          ε ≤ |wordTrace v (gaussianFamily G) B - wordMean v B|} ≤
        ENNReal.ofReal (Real.exp (-c * (n + 1 : ℝ) ^ 2)) := by
  sorry

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

def PlanarAS (P : Measure Ω) (W : (n : ℕ) → Ω → Fin M → Square (n + 1))
    (B : (n : ℕ) → Ω → Fin D → Square (n + 1)) : Prop :=
  ∀ v, ASLimit P (fun n ω => wordTrace v (W n ω) (B n ω) - planarTrace v (B n ω)) 0

/-- The external algebra can contain arbitrary uniformly operator-bounded deterministic matrices. -/
theorem deterministic_planarAS (X : SquareDraw P M) (B : (n : ℕ) → Fin D → Square (n + 1))
    (R : ℝ) (hB : ∀ n d, Programs.Stab.OpNormLe (B n d) R) :
    PlanarAS P X.weight (fun n _ => B n) := by
  sorry

/-- For each word one Gaussian event works for all sequences in the bounded diagonal cube. -/
theorem diagonal_planar_uniform (X : SquareDraw P M) (v : List (Letter M D)) (R : ℝ) :
    ∀ᵐ ω ∂P, ∀ b : (n : ℕ) → Fin D → Fin (n + 1) → ℝ, (∀ n d i, |b n d i| ≤ R) →
      Tendsto (fun n =>
        let B := fun d => Matrix.diagonal (b n d)
        wordTrace v (X.weight n ω) B - planarTrace v B) atTop (𝓝 0) := by
  sorry

/-- Specialize the common event to diagonals read from the same draw as the weights. -/
theorem diagonal_planarAS (X : SquareDraw P M) (b : (n : ℕ) → Ω → Fin D → Fin (n + 1) → ℝ)
    (R : ℝ) (hb : ∀ n ω d i, |b n ω d i| ≤ R) :
    PlanarAS P X.weight (fun n ω d => Matrix.diagonal (b n ω d)) := by
  intro v
  exact (diagonal_planar_uniform X v R).mono fun ω hω =>
    hω (fun n => b n ω) (fun n d i => hb n ω d i)

end TensorEngine.TPCor.RMT
