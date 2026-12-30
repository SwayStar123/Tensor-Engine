/- Gaussian init discharges the hypotheses the composition claims state about a weight row (`Proofs/Composition.lean`):
   iid N(0, v) entries are square-integrable, mean zero, of second moment v, with symmetric laws, and the
   pre-activation (Σ_l W_l x_l) k is a.s. nonzero for x ≠ 0, k ≠ 0, v ≠ 0 (it is Gaussian with positive variance). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.NormNum
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Gram

open MeasureTheory ProbabilityTheory

namespace TensorEngine

set_option linter.unusedSectionVars false

/-- A row of independent N(0, v) entries (each `HasLaw (gaussianReal 0 v)`) satisfies the row hypotheses of
    `mlp_init_forward` and `mlp_init_backward` (with s² = v): L², mean zero, second moment v, symmetric marginal
    laws, and, for v ≠ 0, k ≠ 0, x ≠ 0, an a.s. nonzero pre-activation (Σ_l W_l x_l) k. -/
theorem gaussian_row_hypotheses {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {n : ℕ} (v : NNReal) (k : ℝ) (V : Fin n → Ω → ℝ) (x : Fin n → ℝ)
    (hlaw : ∀ l, HasLaw (V l) (gaussianReal 0 v)) (hind : iIndepFun V) :
    (∀ l, MemLp (V l) 2) ∧ (∀ l, ∫ ω, V l ω = 0) ∧ (∀ l, ∫ ω, (V l ω) ^ 2 = (v : ℝ)) ∧
      (∀ l, Measure.map (fun ω => -V l ω) volume = Measure.map (V l) volume) ∧
      (v ≠ 0 → k ≠ 0 → x ≠ 0 → ∀ᵐ ω, (∑ l, V l ω * x l) * k ≠ 0) := by
  have hm : ∀ l, AEMeasurable (V l) := fun l => (hlaw l).aemeasurable
  have hL2 : ∀ l, MemLp (V l) 2 := by
    intro l
    have h := memLp_id_gaussianReal (μ := 0) (v := v) 2
    rw [← (hlaw l).map_eq] at h
    exact (memLp_map_measure_iff aestronglyMeasurable_id (hm l)).mp h
  have hmean : ∀ l, ∫ ω, V l ω = 0 := by
    intro l
    have h := integral_map (μ := volume) (hm l) (aestronglyMeasurable_id (μ := Measure.map (V l) volume))
    rw [(hlaw l).map_eq] at h
    simp only [id] at h
    rw [integral_id_gaussianReal] at h
    exact h.symm
  have hvar : ∀ l, ∫ ω, (V l ω) ^ 2 = (v : ℝ) := by
    intro l
    rw [← variance_of_integral_eq_zero (hm l) (hmean l)]
    have h := variance_map (μ := volume) (X := fun z : ℝ => z) (by fun_prop) (hm l)
    rw [(hlaw l).map_eq, variance_fun_id_gaussianReal] at h
    exact h.symm
  have hsym : ∀ l, Measure.map (fun ω => -V l ω) volume = Measure.map (V l) volume := by
    intro l
    rw [show (fun ω => -V l ω) = (fun z : ℝ => -z) ∘ V l from rfl,
      ← AEMeasurable.map_map_of_aemeasurable (by fun_prop) (hm l), (hlaw l).map_eq, gaussianReal_map_neg,
      neg_zero]
  refine ⟨hL2, hmean, hvar, hsym, fun hv hk hx => ?_⟩
  -- the pre-activation is Gaussian: a continuous linear image of the Gaussian vector of independent entries
  have hvec : HasGaussianLaw (fun ω => (V · ω)) volume :=
    iIndepFun.hasGaussianLaw (fun l => (hlaw l).hasGaussianLaw) hind
  set L : (Fin n → ℝ) →L[ℝ] ℝ := ∑ l, (x l * k) • ContinuousLinearMap.proj l with hLdef
  have hL : ∀ y : Fin n → ℝ, L y = (∑ l, y l * x l) * k := by
    intro y
    simp only [hLdef, FunLike.coe_sum, Finset.sum_apply, FunLike.coe_smul,
      Pi.smul_apply, ContinuousLinearMap.proj_apply, smul_eq_mul, Finset.sum_mul]
    exact Finset.sum_congr rfl fun l _ => by ring
  set h : Ω → ℝ := fun ω => (∑ l, V l ω * x l) * k with hhdef
  have hgauss : HasGaussianLaw h volume := by
    have := hvec.map_fun L
    simp only [hL] at this
    exact this
  -- its mean is 0 and its variance k² v |x|² > 0
  have hhL2 : MemLp h 2 := (memLp_finsetSum _ fun l _ => (hL2 l).mul_const (x l)).mul_const k
  have hhmean : ∫ ω, h ω = 0 := by
    simp only [hhdef]
    rw [integral_mul_const, integral_finsetSum _ fun l _ => ((hL2 l).integrable one_le_two).mul_const _]
    simp [integral_mul_const, hmean]
  have hh2 : ∫ ω, h ω ^ 2 = k ^ 2 * ((v : ℝ) * ∑ l, x l ^ 2) := by
    have hv' : ∀ l, ∫ ω, (V l ω) ^ 2 = (Real.sqrt v) ^ 2 := fun l => by
      rw [hvar l, Real.sq_sqrt v.coe_nonneg]
    have := Gram.second_moment_orth (Real.sqrt v) V x hL2 (Gram.orth_of_iIndepFun V hL2 hind hmean) hv'
    rw [Real.sq_sqrt v.coe_nonneg] at this
    rw [← this, ← integral_const_mul]
    congr 1; ext ω; simp only [hhdef]; ring
  have hxpos : 0 < ∑ l, x l ^ 2 := by
    obtain ⟨l, hl⟩ := Function.ne_iff.mp hx
    exact lt_of_lt_of_le (lt_of_le_of_ne (sq_nonneg _) (Ne.symm (pow_ne_zero 2 hl))) (Finset.single_le_sum (f := fun l => x l ^ 2)
      (fun l _ => sq_nonneg _) (Finset.mem_univ l))
  have hvpos : (0 : ℝ) < v := lt_of_le_of_ne v.coe_nonneg (fun h => hv (by exact_mod_cast h.symm))
  have hVarpos : 0 < Var[h; volume] := by
    rw [variance_of_integral_eq_zero hhL2.aemeasurable hhmean, hh2]
    have : 0 < k ^ 2 := by positivity
    positivity
  have hlawh := hgauss.map_eq_gaussianReal
  rw [hhmean] at hlawh
  have hne : (Var[h; volume]).toNNReal ≠ 0 := by
    simp only [ne_eq, Real.toNNReal_eq_zero, not_le]; exact hVarpos
  have := nullSingletonClass_gaussianReal (μ := 0) hne
  have hzero : volume {ω | h ω = 0} = 0 := by
    have hset : MeasurableSet ({0} : Set ℝ) := measurableSet_singleton 0
    rw [show {ω | h ω = 0} = h ⁻¹' {0} by ext; simp, ← Measure.map_apply_of_aemeasurable hhL2.aemeasurable hset,
      hlawh, measure_singleton]
  have hae : ∀ᵐ ω, h ω ≠ 0 := by
    rw [ae_iff]
    simpa only [ne_eq, not_not] using hzero
  exact hae

/-- If F pushes μ forward to a product measure, its coordinates are independent with the factor laws. -/
theorem coords_of_map_eq_pi {Ω' : Type*} [MeasurableSpace Ω'] {μ : Measure Ω'} [IsProbabilityMeasure μ]
    {ι : Type*} [Fintype ι] [DecidableEq ι] (F : Ω' → ι → ℝ) (hF : Measurable F) (ν : ι → Measure ℝ)
    [∀ i, IsProbabilityMeasure (ν i)] (h : μ.map F = Measure.pi ν) :
    iIndepFun (fun i ω => F ω i) μ ∧ ∀ i, HasLaw (fun ω => F ω i) (ν i) μ := by
  have hlaw : ∀ i, μ.map (fun ω => F ω i) = ν i := by
    intro i
    rw [show (fun ω => F ω i) = Function.eval i ∘ F from rfl, ← Measure.map_map (measurable_pi_apply i) hF, h,
      (measurePreserving_eval ν i).map_eq]
  refine ⟨?_, fun i => ⟨((measurable_pi_apply i).comp hF).aemeasurable, hlaw i⟩⟩
  have hm : ∀ i, AEMeasurable (fun ω => F ω i) μ := fun i => ((measurable_pi_apply i).comp hF).aemeasurable
  rw [iIndepFun_iff_map_fun_eq_pi_map (f := fun i ω => F ω i) hm]
  simp_rw [hlaw]
  exact h

end TensorEngine
