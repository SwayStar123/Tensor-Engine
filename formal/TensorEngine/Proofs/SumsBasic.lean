/- The part of `Proofs/Sums.lean` with the lemmas that use neither the proven claims nor the rule model. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset

open MeasureTheory ProbabilityTheory

namespace TensorEngine

/-! ### General lemmas: sums of pairwise uncorrelated terms -/

section General

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

omit [IsProbabilityMeasure (volume : Measure Ω)] in
/-- E[(Σ_j Y_j)²] = Σ_i Σ_j E[Y_i Y_j] when every product Y_i Y_j is integrable. -/
theorem integral_sq_sum {n : ℕ} (Y : Fin n → Ω → ℝ) (hint : ∀ i j, Integrable (fun ω => Y i ω * Y j ω)) :
    ∫ ω, (∑ j, Y j ω) ^ 2 = ∑ i, ∑ j, ∫ ω, Y i ω * Y j ω := by
  calc ∫ ω, (∑ j, Y j ω) ^ 2 = ∫ ω, ∑ i, ∑ j, Y i ω * Y j ω := by
        congr 1; ext ω
        rw [sq, Finset.sum_mul_sum]
    _ = ∑ i, ∑ j, ∫ ω, Y i ω * Y j ω := by
        rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hint i j]
        exact Finset.sum_congr rfl fun i _ => integral_finsetSum _ fun j _ => hint i j

omit [IsProbabilityMeasure (volume : Measure Ω)] in
/-- Independent, mean-zero terms in L² are pairwise uncorrelated: E[ξ_i ξ_j] = E ξ_i E ξ_j = 0. -/
theorem uncorrelated_of_iIndepFun {n : ℕ} (ξ : Fin n → Ω → ℝ) (hL2 : ∀ j, MemLp (ξ j) 2)
    (hind : iIndepFun ξ) (hmean : ∀ j, ∫ ω, ξ j ω = 0) :
    ∀ i j, i ≠ j → ∫ ω, ξ i ω * ξ j ω = 0 := by
  intro i j h
  rw [(hind.indepFun h).integral_fun_mul_eq_mul_integral (hL2 i).aestronglyMeasurable
    (hL2 j).aestronglyMeasurable, hmean i, zero_mul]

/-- E[(Σ_j W_j x_j)²] = s² Σ_j E[x_j²] for random weights W_j in L² with E[W_i W_j] = 0 (i ≠ j),
    E[W_j²] = s², and random inputs x_j in L² such that each product W_i W_j is independent of x_i x_j
    (e.g. the vector W independent of the vector x). Neither mean zero nor independence among the W_j or
    among the x_j is used. -/
theorem second_moment_random_weights {n : ℕ} (s : ℝ) (W x : Fin n → Ω → ℝ)
    (hW : ∀ j, MemLp (W j) 2) (hx : ∀ j, MemLp (x j) 2)
    (horth : ∀ i j, i ≠ j → ∫ ω, W i ω * W j ω = 0) (hvar : ∀ j, ∫ ω, (W j ω) ^ 2 = s ^ 2)
    (hind : ∀ i j, IndepFun (fun ω => W i ω * W j ω) (fun ω => x i ω * x j ω)) :
    ∫ ω, (∑ j, W j ω * x j ω) ^ 2 = s ^ 2 * ∑ j, ∫ ω, (x j ω) ^ 2 := by
  have hprod : ∀ i j, ∫ ω, (W i ω * x i ω) * (W j ω * x j ω)
      = (∫ ω, W i ω * W j ω) * ∫ ω, x i ω * x j ω := by
    intro i j
    rw [← (hind i j).integral_fun_mul_eq_mul_integral ((hW i).integrable_mul (hW j)).aestronglyMeasurable
      ((hx i).integrable_mul (hx j)).aestronglyMeasurable]
    congr 1; ext ω; ring
  have hint : ∀ i j, Integrable (fun ω => (W i ω * x i ω) * (W j ω * x j ω)) := by
    intro i j
    have h := (hind i j).integrable_mul ((hW i).integrable_mul (hW j)) ((hx i).integrable_mul (hx j))
    refine h.congr (Filter.Eventually.of_forall fun ω => ?_)
    simp only [Pi.mul_apply]
    ring
  rw [integral_sq_sum (fun j ω => W j ω * x j ω) hint]
  simp only [hprod]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_eq_single i (fun j _ hji => by rw [horth i j (Ne.symm hji), zero_mul])
    (fun h => absurd (Finset.mem_univ i) h)]
  rw [show (∫ ω, W i ω * W i ω) = s ^ 2 by simpa [sq] using hvar i]
  simp [sq]

/-- E[(Σ_j W_j x_j)²] = s² Σ_j x_j² for fixed x and weights W_j in L² with E[W_i W_j] = 0 (i ≠ j) and
    E[W_j²] = s² (pairwise uncorrelated with mean zero, or more generally orthogonal in L²). -/
theorem second_moment_weighted_uncorr {n : ℕ} (s : ℝ) (W : Fin n → Ω → ℝ) (x : Fin n → ℝ)
    (hL2 : ∀ j, MemLp (W j) 2) (horth : ∀ i j, i ≠ j → ∫ ω, W i ω * W j ω = 0)
    (hvar : ∀ j, ∫ ω, (W j ω) ^ 2 = s ^ 2) :
    ∫ ω, (∑ j, W j ω * x j) ^ 2 = s ^ 2 * ∑ j, x j ^ 2 := by
  have h := second_moment_random_weights s W (fun j _ => x j) hL2 (fun j => memLp_const (x j)) horth hvar
    (fun i j => indepFun_const_right _ (x i * x j))
  simpa using h

/-- E[(Σ_j w_j (μ_j + ξ_j))²] = (Σ_j w_j μ_j)² + (Σ_j w_j²) s² for pairwise uncorrelated, mean-zero ξ_j
    in L² of second moment s², fixed weights w and means μ. -/
theorem weighted_mean_plus_noise_uncorr {n : ℕ} (w μ : Fin n → ℝ) (s : ℝ) (ξ : Fin n → Ω → ℝ)
    (hL2 : ∀ j, MemLp (ξ j) 2) (horth : ∀ i j, i ≠ j → ∫ ω, ξ i ω * ξ j ω = 0)
    (hmean : ∀ j, ∫ ω, ξ j ω = 0) (hvar : ∀ j, ∫ ω, (ξ j ω) ^ 2 = s ^ 2) :
    ∫ ω, (∑ j, w j * (μ j + ξ j ω)) ^ 2 = (∑ j, w j * μ j) ^ 2 + (∑ j, w j ^ 2) * s ^ 2 := by
  set X : Ω → ℝ := fun ω => ∑ j, ξ j ω * w j with hX
  set A : ℝ := ∑ j, w j * μ j with hA
  have hnoise : ∫ ω, X ω ^ 2 = s ^ 2 * ∑ j, w j ^ 2 :=
    second_moment_weighted_uncorr s ξ w hL2 horth hvar
  have hXL2 : MemLp X 2 := memLp_finsetSum _ fun j _ => (hL2 j).mul_const (w j)
  have hXint : Integrable X := hXL2.integrable one_le_two
  have hXmean : ∫ ω, X ω = 0 := by
    rw [hX, integral_finsetSum _ fun j _ => ((hL2 j).integrable one_le_two).mul_const _]
    simp [integral_mul_const, hmean]
  have hexpand : ∀ ω, (∑ j, w j * (μ j + ξ j ω)) ^ 2 = A ^ 2 + (2 * A) * X ω + X ω ^ 2 := by
    intro ω
    have : ∑ j, w j * (μ j + ξ j ω) = A + X ω := by
      rw [hX, hA, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [this]
    ring
  simp_rw [hexpand]
  have hlin : Integrable (fun ω => A ^ 2 + (2 * A) * X ω) :=
    (integrable_const _).add (hXint.const_mul _)
  rw [integral_add hlin hXL2.integrable_sq, integral_add (integrable_const _) (hXint.const_mul _),
    integral_const, integral_const_mul, hXmean, hnoise]
  simp
  ring

end General

/-! ### Claims -/

/-- Σ_i Σ_j (if i = j then 0 else f i j) = Σ_i Σ_j f i j - Σ_i f i i (the off-diagonal part of a double sum). -/
theorem sum_offdiag {n : ℕ} (f : Fin n → Fin n → ℝ) :
    ∑ i, ∑ j, (if i = j then 0 else f i j) = ∑ i, ∑ j, f i j - ∑ i, f i i := by
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hpt : ∀ j, (if i = j then 0 else f i j) = f i j - (if i = j then f i j else 0) := fun j => by
    split_ifs with h
    · subst h; ring
    · ring
  simp only [hpt, Finset.sum_sub_distrib, Finset.sum_ite_eq, Finset.mem_univ, ite_true]

end TensorEngine
