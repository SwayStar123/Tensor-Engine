/- The Gaussian witness's H-free value bound.  Conditioning on the embedding and
   score event leaves W_v independent, so its rows can be averaged with `glin`
   instead of applying its operator norm once per head. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedAttention.GaussBaseBasic
import TensorEngine.Proofs.TrainedAttention.GaussClt
import TensorEngine.Proofs.TrainedAttention.GaussZ

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory Finset
open scoped Classical

namespace TensorEngine.Rules.TrainedAttn.Gw

open Exp TensorEngine.Rules Ops Trained.Witness

variable [Cfg]

def ZGood (N : ℝ) : Set (Om N) := Trained.GaussEv Ze N ∩ ScEv N

theorem measurableSet_zGood (N : ℝ) : MeasurableSet (ZGood N) :=
  (Trained.measurableSet_gaussEv Ze (fun N i j => meas_Ze N i j) N).inter (measurableSet_scEv N)

theorem iV_inj_z (N : ℝ) (i : Fin (nn N)) : Function.Injective (iV N i) := by
  intro a b h
  simpa [iV] using h

/-- One output row, truncated only by events independent of W_v. -/
theorem Z_coord_good (N : ℝ) (hN : 0 < N) (i : Fin (nn N)) :
    Integrable ((ZGood N).indicator fun ω => ((net N ω).Z i) ^ 2) (gaussPi (Idx N)) ∧
      ∫ ω, (ZGood N).indicator (fun ω => ((net N ω).Z i) ^ 2) ω ∂(gaussPi (Idx N))
        ≤ N⁻¹ * (64 * ((V N : ℝ) + nn N) * (Real.exp 2 / (T N : ℝ))) := by
  let w : Om N → Fin (nn N) → ℝ := fun ω j =>
    ∑ s, (net N ω).P (headOf i) s * (net N ω).xh s j
  let c : Fin (nn N) → Om N → ℝ := fun j ω =>
    (ZGood N).indicator (fun ω => (Real.sqrt N)⁻¹ * w ω j) ω
  have hcm : ∀ j, Measurable (c j) := fun j => by
    apply Measurable.indicator _ (measurableSet_zGood N)
    simp only [w]
    fun_prop
  have hcbd : ∀ j ω, |c j ω| ≤ (Real.sqrt N)⁻¹ *
      Real.sqrt (64 * ((V N : ℝ) + nn N) * (Real.exp 2 / (T N : ℝ))) := by
    intro j ω
    by_cases hg : ω ∈ ZGood N
    · unfold c
      rw [Set.indicator_of_mem hg, abs_mul, abs_inv, abs_of_nonneg (Real.sqrt_nonneg _)]
      apply mul_le_mul_of_nonneg_left _ (inv_nonneg.2 (Real.sqrt_nonneg _))
      apply abs_le_of_sq_le
      exact (Finset.single_le_sum (fun k _ => sq_nonneg (w ω k)) (Finset.mem_univ j)).trans
        ((W_sq_le N ω hg.1 (headOf i)).trans
          (mul_le_mul_of_nonneg_left (P_sq_sum_le N ω (headOf i) (hg.2 (headOf i))) (by positivity)))
    · unfold c
      rw [Set.indicator_of_notMem hg]
      have : (0 : ℝ) < T N := by exact_mod_cast T_pos N
      simpa using mul_nonneg (inv_nonneg.2 (Real.sqrt_nonneg N)) (Real.sqrt_nonneg
        (64 * ((V N : ℝ) + nn N) * (Real.exp 2 / (T N : ℝ))))
  have hL2 : ∀ j, MemLp (c j) 2 (gaussPi (Idx N)) := fun j => memLp2_of_abs_le (hcm j) _ (hcbd j)
  have hdep : ∀ j (x y : Om N), (∀ s, s ∉ Set.range (iV N i) → x s = y s) → c j x = c j y := by
    intro j x y hxy
    have hE : AgE N x y := fun a b => hxy (Sum.inl (a, b)) (by simp [iV])
    have hQ : AgQ N x y := fun a b => hxy (Sum.inr (Sum.inl (a, b))) (by simp [iV])
    have hK : AgK N x y := fun a b => hxy (Sum.inr (Sum.inr (Sum.inl (a, b)))) (by simp [iV])
    have hz : x ∈ ZGood N ↔ y ∈ ZGood N := by
      unfold ZGood
      constructor <;> intro hg
      · exact ⟨fun u => by
            convert hg.1 u using 1
            apply Finset.sum_congr rfl
            intro a _
            congr 1
            apply Finset.sum_congr rfl
            intro b _
            rw [hE],
          fun hd s => by simpa [S_dep hE hQ hK] using hg.2 hd s⟩
      · exact ⟨fun u => by
            convert hg.1 u using 1
            apply Finset.sum_congr rfl
            intro a _
            congr 1
            apply Finset.sum_congr rfl
            intro b _
            rw [hE],
          fun hd s => by simpa [S_dep hE hQ hK] using hg.2 hd s⟩
    by_cases hx : x ∈ ZGood N
    · have hy := hz.mp hx
      simp only [c, Set.indicator_of_mem hx, Set.indicator_of_mem hy, w, P_dep hE hQ hK, xh_dep hE]
    · have hy : y ∉ ZGood N := fun hy => hx (hz.mpr hy)
      simp [c, Set.indicator_of_notMem hx, Set.indicator_of_notMem hy]
  obtain ⟨hI, hEq⟩ := glin (iV N i) (iV_inj_z N i) c hcm hL2 hdep
  have hrep : (ZGood N).indicator (fun ω => ((net N ω).Z i) ^ 2) =
      fun ω => (∑ j, c j ω * ω (iV N i j)) ^ 2 := by
    funext ω
    by_cases hg : ω ∈ ZGood N
    · simp only [Set.indicator_of_mem hg, c, w, Zv, iV]
      rw [Z_eq N ω i]
      rw [Finset.mul_sum]
      congr 1
      apply Finset.sum_congr rfl
      intro j _
      rw [show ω (Sum.inr (Sum.inr (Sum.inr (Sum.inl (i, j))))) = Zv N i j ω from rfl]
      ring
    · simp [Set.indicator_of_notMem hg, c]
  rw [hrep]
  refine ⟨hI, hEq ▸ ?_⟩
  have hci : ∀ j, Integrable (fun ω => c j ω ^ 2) (gaussPi (Idx N)) := fun j =>
    (memLp_two_iff_integrable_sq (hcm j).aestronglyMeasurable).1 (hL2 j)
  rw [← integral_finset_sum _ fun j _ => hci j]
  refine integral_le_const (integrable_finset_sum _ fun j _ => hci j) _ fun ω => ?_
  by_cases hg : ω ∈ ZGood N
  · simp only [c, Set.indicator_of_mem hg, w, mul_pow, inv_pow, Real.sq_sqrt hN.le, ← Finset.mul_sum]
    exact mul_le_mul_of_nonneg_left
      ((W_sq_le N ω hg.1 (headOf i)).trans
        (mul_le_mul_of_nonneg_left (P_sq_sum_le N ω (headOf i) (hg.2 (headOf i))) (by positivity)))
      (inv_nonneg.2 hN.le)
  · have : (0 : ℝ) < T N := by exact_mod_cast T_pos N
    simp [c, Set.indicator_of_notMem hg]
    positivity

end TensorEngine.Rules.TrainedAttn.Gw
