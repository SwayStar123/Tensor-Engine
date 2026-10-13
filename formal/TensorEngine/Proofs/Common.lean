/- Lemmas used by the proofs of several areas (`TensorEngine/Proofs/<Area>.lean`).

   Shared file: edited by the integrator only. An area that needs a new general lemma proves it in its
   own Proofs file (and it may be moved here later). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import TensorEngine.OpsReal

open MeasureTheory ProbabilityTheory

namespace TensorEngine

/-! ### Exponent readings (real powers of a positive base) -/

/-- `(N ^ a) ^ 2 = N ^ (2 a)` for a positive base (exponent readings). -/
lemma rpow_sq_eq {N : ℝ} (hN : 0 < N) (a : ℝ) : (N ^ a) ^ 2 = N ^ (2 * a) := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul hN.le, mul_comm]
  norm_num

/-! ### Second moments of weighted sums of independent terms (Finset form) -/

/-- E[(Σ_j W_j x_j)²] = s² Σ_j x_j² for independent, mean-zero W_j of second moment s². -/
theorem second_moment_weighted {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (n : ℕ) (s : ℝ) (W : Fin n → Ω → ℝ) (x : Fin n → ℝ)
    (hL2 : ∀ j, MemLp (W j) 2) (hind : iIndepFun W) (hmean : ∀ j, ∫ ω, W j ω = 0)
    (hvar : ∀ j, ∫ ω, (W j ω) ^ 2 = s ^ 2) :
    ∫ ω, (∑ j, W j ω * x j) ^ 2 = s ^ 2 * ∑ j, x j ^ 2 := by
  -- Second moments of the entries: E[W_i W_j] = s² if i = j, else E[W_i] E[W_j] = 0.
  have hcross : ∀ i j, ∫ ω, W i ω * W j ω = if i = j then s ^ 2 else 0 := by
    intro i j
    split_ifs with h
    · subst h
      simpa [sq] using hvar i
    · rw [(hind.indepFun h).integral_fun_mul_eq_mul_integral (hL2 i).aestronglyMeasurable
        (hL2 j).aestronglyMeasurable, hmean i, zero_mul]
  have hint : ∀ i j, Integrable (fun ω => W i ω * W j ω) := fun i j =>
    (hL2 i).integrable_mul (hL2 j)
  calc ∫ ω, (∑ j, W j ω * x j) ^ 2
      = ∫ ω, ∑ i, ∑ j, (W i ω * W j ω) * (x i * x j) := by
        congr 1
        ext ω
        rw [sq, Finset.sum_mul_sum]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
        ring
    _ = ∑ i, ∑ j, (∫ ω, W i ω * W j ω) * (x i * x j) := by
        rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => (hint i j).mul_const _]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [integral_finsetSum _ fun j _ => (hint i j).mul_const _]
        refine Finset.sum_congr rfl fun j _ => ?_
        exact integral_mul_const _ _
    _ = s ^ 2 * ∑ j, x j ^ 2 := by
        simp only [hcross, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true,
          Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        ring

/-- E[(Σ_j p_j (m + ξ_j))²] = (Σ p)² m² + (Σ p²) s² for independent, mean-zero ξ_j of second
    moment s² and fixed weights p. -/
theorem mean_plus_noise_weighted {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (n : ℕ) (p : Fin n → ℝ) (m s : ℝ) (ξ : Fin n → Ω → ℝ)
    (hL2 : ∀ j, MemLp (ξ j) 2) (hind : iIndepFun ξ) (hmean : ∀ j, ∫ ω, ξ j ω = 0)
    (hvar : ∀ j, ∫ ω, (ξ j ω) ^ 2 = s ^ 2) :
    ∫ ω, (∑ j, p j * (m + ξ j ω)) ^ 2 = (∑ j, p j) ^ 2 * m ^ 2 + (∑ j, p j ^ 2) * s ^ 2 := by
  set X : Ω → ℝ := fun ω => ∑ j, ξ j ω * p j with hX
  have hnoise : ∫ ω, X ω ^ 2 = s ^ 2 * ∑ j, p j ^ 2 :=
    second_moment_weighted n s ξ p hL2 hind hmean hvar
  have hXL2 : MemLp X 2 := memLp_finsetSum _ fun j _ => (hL2 j).mul_const (p j)
  have hXint : Integrable X := hXL2.integrable one_le_two
  have hXmean : ∫ ω, X ω = 0 := by
    rw [hX, integral_finsetSum _ fun j _ => ((hL2 j).integrable one_le_two).mul_const _]
    simp [integral_mul_const, hmean]
  have hexpand : ∀ ω, (∑ j, p j * (m + ξ j ω)) ^ 2
      = ((∑ j, p j) * m) ^ 2 + (2 * (∑ j, p j) * m) * X ω + X ω ^ 2 := by
    intro ω
    have : ∑ j, p j * (m + ξ j ω) = (∑ j, p j) * m + X ω := by
      rw [hX, Finset.sum_mul, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [this]
    ring
  simp_rw [hexpand]
  have hlin : Integrable (fun ω => ((∑ j, p j) * m) ^ 2 + (2 * (∑ j, p j) * m) * X ω) :=
    (integrable_const _).add (hXint.const_mul _)
  rw [integral_add hlin hXL2.integrable_sq, integral_add (integrable_const _) (hXint.const_mul _),
    integral_const, integral_const_mul, hXmean, hnoise]
  simp
  ring

end TensorEngine
