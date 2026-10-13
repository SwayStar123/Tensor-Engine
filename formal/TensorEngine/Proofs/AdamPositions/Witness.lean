/- Non-vacuity of the positions model: for every number n of input coordinates and every noise dimension R there is a
   probability space carrying independent N(0, 1) variables Z_jl with the hypotheses of the positions theorems
   (`StdNoise (Z j)` for every j and independence of the vectors across j). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Independence.InfinitePi
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Sign
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import TensorEngine.Proofs.AdamPositions.Defs
import TensorEngine.Proofs.AdamPositions.General
import TensorEngine.Proofs.AdamPositions.Linear
import TensorEngine.Proofs.AdamPositions.Structure

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace AdamPositions

/-- The product space of n x R independent standard normals. -/
def NoiseSpace (n R : ℕ) : Type := Fin n → Fin R → ℝ

instance (n R : ℕ) : MeasurableSpace (NoiseSpace n R) := by unfold NoiseSpace; infer_instance

noncomputable instance (n R : ℕ) : MeasureSpace (NoiseSpace n R) :=
  ⟨Measure.infinitePi (fun _ : Fin n => Measure.infinitePi (fun _ : Fin R => gaussianReal 0 1))⟩

instance (n R : ℕ) : IsProbabilityMeasure (volume : Measure (NoiseSpace n R)) := by
  show IsProbabilityMeasure (Measure.infinitePi (fun _ : Fin n => Measure.infinitePi (fun _ : Fin R => gaussianReal 0 1)))
  infer_instance

/-- The coordinates of a point of the noise space. -/
def noise (n R : ℕ) (j : Fin n) (l : Fin R) (ω : NoiseSpace n R) : ℝ := ω j l

theorem noise_flat (n R : ℕ) :
    iIndepFun (fun (p : Fin n × Fin R) (ω : NoiseSpace n R) => ω p.1 p.2) := by
  have := iIndepFun_uncurry_infinitePi' (X := fun (_ : Fin n) (_ : Fin R) (x : ℝ) => x)
    (fun _ _ => gaussianReal 0 1) (fun _ _ => measurable_id)
  exact this

theorem noise_stdNoise (n R : ℕ) (j : Fin n) : StdNoise (noise n R j) where
  indep := (noise_flat n R).precomp (g := fun l : Fin R => (j, l)) (fun a b h => by simpa using h)
  law l := by
    refine ⟨?_, ?_⟩
    · exact (measurable_pi_apply l |>.comp (measurable_pi_apply j)).aemeasurable
    · have h1 : (volume : Measure (NoiseSpace n R)).map (fun ω : NoiseSpace n R => ω j)
          = Measure.infinitePi (fun _ : Fin R => gaussianReal 0 1) := by
        show (Measure.infinitePi (fun _ : Fin n => Measure.infinitePi (fun _ : Fin R => gaussianReal 0 1))).map
          (fun ω => ω j) = _
        exact Measure.infinitePi_map_eval _ j
      have h2 : (Measure.infinitePi (fun _ : Fin R => gaussianReal 0 1)).map (fun v : Fin R → ℝ => v l)
          = gaussianReal 0 1 := Measure.infinitePi_map_eval _ l
      show (volume : Measure (NoiseSpace n R)).map (fun ω : NoiseSpace n R => ω j l) = _
      rw [show (fun ω : NoiseSpace n R => ω j l) = (fun v : Fin R → ℝ => v l) ∘ (fun ω : NoiseSpace n R => ω j) from rfl,
        ← Measure.map_map (measurable_pi_apply l) (measurable_pi_apply j), h1, h2]

theorem noise_indep (n R : ℕ) : iIndepFun (fun j (ω : NoiseSpace n R) l => noise n R j l ω) :=
  iIndepFun_infinitePi (P := fun _ : Fin n => Measure.infinitePi (fun _ : Fin R => gaussianReal 0 1))
    (X := fun _ (v : Fin R → ℝ) => v) (fun _ => measurable_id)

/-- The headline identity on this space, two independent positions (A = identity, g = 1, q = 0): P_eff = 2, so
    E (Σ_j Z_j0 sign (Z_j0 + Z_j1))² = n (n − 1) / π + n for every n. -/
theorem witness_two_positions (n : ℕ) :
    ∫ ω : NoiseSpace n 2, (∑ j, lin (idMat 2 0) (noise n 2 j) ω *
        Real.sign (∑ k, (fun _ : Fin 2 => (1 : ℝ)) k * lin (idMat 2 k) (noise n 2 j) ω)) ^ 2
      = n * (n - 1) * (1 / Real.pi) + n := by
  have hw : posVar (idMat 2) (fun _ => (1 : ℝ)) ≠ 0 := by
    rw [posVar_idMat]; norm_num
  rw [sign_positions_second_moment (idMat 2) (fun _ => (1 : ℝ)) 0 (noise n 2) (noise_stdNoise n 2)
    (noise_indep n 2) hw, posGamma_idMat, posVar_idMat, gram_idMat]
  have : (2 / Real.pi) * 1 ^ 2 / ∑ k : Fin 2, (1 : ℝ) ^ 2 = 1 / Real.pi := by
    simp [Fin.sum_univ_two]; ring
  simp only [this]
  simp

/-- A nondegenerate instance of the linear-step law on every positive width: the
    tested row, summed gradient, and resulting action all have nonzero variance. -/
theorem witness_two_positions_linear (n : ℕ) (hn : 0 < n) :
    posGamma (idMat 2) (fun _ => (1 : ℝ)) 0 = 1 ∧
    posVar (idMat 2) (fun _ => (1 : ℝ)) = 2 ∧
    ∫ ω : NoiseSpace n 2, (∑ j, lin (idMat 2 0) (noise n 2 j) ω *
        linearFirst 1 (∑ k, (fun _ : Fin 2 => (1 : ℝ)) k * lin (idMat 2 k) (noise n 2 j) ω)) ^ 2
      = n * (n + 3) ∧
    0 < ∫ ω : NoiseSpace n 2, (∑ j, lin (idMat 2 0) (noise n 2 j) ω *
        linearFirst 1 (∑ k, (fun _ : Fin 2 => (1 : ℝ)) k * lin (idMat 2 k) (noise n 2 j) ω)) ^ 2 := by
  have hlinear := (linear_positions (idMat 2) (fun _ => (1 : ℝ)) 0 (noise n 2)
    (noise_stdNoise n 2) (noise_indep n 2) (by norm_num : (1 : ℝ) ≠ 0)).2.2.1
  have heq : ∫ ω : NoiseSpace n 2, (∑ j, lin (idMat 2 0) (noise n 2 j) ω *
        linearFirst 1 (∑ k, (fun _ : Fin 2 => (1 : ℝ)) k * lin (idMat 2 k) (noise n 2 j) ω)) ^ 2
      = n * (n + 3) := by
    rw [hlinear, gram_idMat, posVar_idMat, posGamma_idMat]
    simp
    ring
  rw [posGamma_idMat, posVar_idMat]
  refine ⟨by simp, by simp, heq, ?_⟩
  rw [heq]
  positivity

end AdamPositions
end TensorEngine
