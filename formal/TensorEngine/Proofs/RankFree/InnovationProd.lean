import Mathlib.Probability.Independence.Integration
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.GroupWithZero.Finset
import Mathlib.Data.Finset.Max
import TensorEngine.Proofs.RankFree.InnovationCount

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.RankFree

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {n d p : ℕ} {X : Fin n → Ω → ℝ}

/-- A centered product containing a singleton label vanishes by independence. -/
lemma integral_tuple_singleton_zero (hI : iIndepFun X μ) (hm : ∀ i, Measurable (X i))
    (hmean : ∀ i, ∫ ω, X i ω ∂μ = 0) (f : Fin d → Fin n) {i : Fin n}
    (hi : (univ.filter fun j => f j = i).card = 1) :
    (∫ ω, ∏ j, X (f j) ω ∂μ) = 0 := by
  let g (u : Fin n) (x : ℝ) := x ^ (univ.filter fun j => f j = u).card
  have hgroup (ω : Ω) : (∏ j, X (f j) ω) = ∏ u, g u (X u ω) := by
    rw [← Finset.prod_fiberwise' univ f (fun u => X u ω)]
    simp [g]
  simp only [hgroup]
  rw [hI.integral_fun_prod_comp (f := g) (fun u => (hm u).aemeasurable)
    (fun u => (measurable_id.pow_const ((univ.filter fun j => f j = u).card)).aestronglyMeasurable)]
  apply Finset.prod_eq_zero (Finset.mem_univ i)
  simpa only [g, hi, pow_one] using hmean i

/-- Expand a centered even moment and retain exactly the tuples without singleton labels. -/
lemma integral_centered_sum_expand (hI : iIndepFun X μ) (hm : ∀ i, Measurable (X i))
    (hmean : ∀ i, ∫ ω, X i ω ∂μ = 0)
    (hprod : ∀ f : Fin (2 * p) → Fin n, Integrable (fun ω => ∏ j, X (f j) ω) μ) :
    (∫ ω, (∑ i, X i ω) ^ (2 * p) ∂μ) =
      ∑ f ∈ nonSingletonTuples n p, ∫ ω, ∏ j, X (f j) ω ∂μ := by
  classical
  simp only [Fintype.sum_pow]
  rw [integral_finsetSum _ (fun f _ => hprod f)]
  symm
  rw [nonSingletonTuples, Finset.sum_filter]
  refine Finset.sum_congr rfl fun f _ => ?_
  split_ifs with h
  · rfl
  · push Not at h
    obtain ⟨i, hi⟩ := h
    exact (integral_tuple_singleton_zero hI hm hmean f hi).symm

/-- A tuple product is bounded by the sum of powers of its entries. -/
lemma abs_tuple_prod_le (u : Fin d → ℝ) (hd : 0 < d) :
    |∏ j, u j| ≤ ∑ j, |u j| ^ d := by
  let i₀ : Fin d := ⟨0, hd⟩
  obtain ⟨j, hj, hmax⟩ := Finset.exists_max_image (univ : Finset (Fin d))
    (fun i => |u i|) ⟨i₀, mem_univ _⟩
  rw [Finset.abs_prod]
  calc
    (∏ i, |u i|) ≤ ∏ _i : Fin d, |u j| :=
      Finset.prod_le_prod₀ (fun i _ => abs_nonneg (u i)) hmax
    _ = |u j| ^ d := by simp
    _ ≤ ∑ i, |u i| ^ d := single_le_sum (f := fun i : Fin d => |u i| ^ d) (fun i _ => pow_nonneg (abs_nonneg (u i)) _) hj

lemma tuple_integrable (hm : ∀ i, Measurable (X i))
    (ha : ∀ i, Integrable (fun ω => |X i ω| ^ d) μ) (hd : 0 < d) (f : Fin d → Fin n) :
    Integrable (fun ω => ∏ j, X (f j) ω) μ := by
  have hsum : Integrable (fun ω => ∑ j, |X (f j) ω| ^ d) μ :=
    integrable_finsetSum _ fun j _ => ha (f j)
  refine hsum.mono' (Finset.measurable_prod _ (fun j _ => hm (f j))).aestronglyMeasurable ?_
  exact ae_of_all _ (fun ω => by simpa only [Real.norm_eq_abs] using abs_tuple_prod_le (fun j => X (f j) ω) hd)

lemma integral_tuple_le (hm : ∀ i, Measurable (X i))
    (ha : ∀ i, Integrable (fun ω => |X i ω| ^ d) μ) (hd : 0 < d) (f : Fin d → Fin n) {C : ℝ}
    (hC : ∀ i, (∫ ω, |X i ω| ^ d ∂μ) ≤ C) :
    (∫ ω, ∏ j, X (f j) ω ∂μ) ≤ d * C := by
  have hsum : Integrable (fun ω => ∑ j, |X (f j) ω| ^ d) μ :=
    integrable_finsetSum _ fun j _ => ha (f j)
  calc
    (∫ ω, ∏ j, X (f j) ω ∂μ) ≤ ∫ ω, ∑ j, |X (f j) ω| ^ d ∂μ :=
      integral_mono (tuple_integrable hm ha hd f) hsum (fun ω =>
        (le_abs_self _).trans (abs_tuple_prod_le (fun j => X (f j) ω) hd))
    _ = ∑ j, ∫ ω, |X (f j) ω| ^ d ∂μ := integral_finsetSum _ fun j _ => ha (f j)
    _ ≤ ∑ _j : Fin d, C := Finset.sum_le_sum fun j _ => hC (f j)
    _ = d * C := by simp [nsmul_eq_mul]

/-- Counting only nonsingleton tuples bounds the centered even moment of the sum. -/
lemma integral_centered_sum_le (hI : iIndepFun X μ) (hm : ∀ i, Measurable (X i))
    (hmean : ∀ i, ∫ ω, X i ω ∂μ = 0) (hp : 0 < p) {C : ℝ} (hC₀ : 0 ≤ C)
    (hint : ∀ i, Integrable (fun ω => |X i ω| ^ (2 * p)) μ)
    (hC : ∀ i, (∫ ω, |X i ω| ^ (2 * p) ∂μ) ≤ C) :
    (∫ ω, (∑ i, X i ω) ^ (2 * p) ∂μ) ≤ (n ^ p * p ^ (2 * p) : ℕ) * ((2 * p : ℕ) * C) := by
  have hd : 0 < 2 * p := by omega
  rw [integral_centered_sum_expand hI hm hmean (fun f => tuple_integrable hm hint hd f)]
  calc
    _ ≤ ∑ _f ∈ nonSingletonTuples n p, ((2 * p : ℕ) : ℝ) * C :=
      Finset.sum_le_sum fun f _ => integral_tuple_le hm hint hd f hC
    _ = ((nonSingletonTuples n p).card : ℝ) * (((2 * p : ℕ) : ℝ) * C) := by simp [nsmul_eq_mul]
    _ ≤ _ := mul_le_mul_of_nonneg_right (by exact_mod_cast card_nonSingletonTuples_le n p hp)
      (by positivity)

end TensorEngine.Programs.RankFree
