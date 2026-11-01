import TensorEngine.Proofs.Rates.UsedOnceDefs
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Rates.Gaussian
import TensorEngine.OpsReal

/-! Martingale orthogonality of the columns Ξ_j: for Δ_j measurable functions of the earlier columns,
E ms(Σ_j a_j Δ_j Ξ_j) = Σ_j a_j² E Δ_j² (`lintegral_ms_mix`) and E Δ_j² ms(Ξ_j) = E Δ_j² (`lintegral_sq_mul_ms`).
Both are lower integrals, so no integrability hypothesis appears. -/

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Rates

variable {n : ℕ}

theorem xiLaw_isProbabilityMeasure (n : ℕ) : ∀ k, IsProbabilityMeasure (xiLaw n k)
  | 0 => @Measure.dirac.isProbabilityMeasure (XSpace n 0) _ ()
  | k + 1 => by
      have := xiLaw_isProbabilityMeasure n k
      constructor
      show (xiLaw n k).prod (Programs.stdPi n) Set.univ = 1
      rw [← Set.univ_prod_univ, Measure.prod_prod, measure_univ, measure_univ, mul_one]

instance (n k : ℕ) : IsProbabilityMeasure (xiLaw n k) := xiLaw_isProbabilityMeasure n k

/-- Column j of Ξ (the j-th standard vector of the nested product). -/
def XSpace.col : {k : ℕ} → Fin k → XSpace n k → (Fin n → ℝ)
  | k + 1, j => if h : j.val = k then fun ξ => ξ.2 else fun ξ => XSpace.col ⟨j, by omega⟩ ξ.1

@[simp] theorem XSpace.col_last (k : ℕ) (ξ : XSpace n (k + 1)) : XSpace.col (Fin.last k) ξ = ξ.2 := by
  simp [XSpace.col]

@[simp] theorem XSpace.col_castSucc {k : ℕ} (j : Fin k) (ξ : XSpace n (k + 1)) :
    XSpace.col j.castSucc ξ = XSpace.col j ξ.1 := by
  have h' : j.val ≠ k := j.isLt.ne
  simp [XSpace.col, h']

theorem XSpace.measurable_col {k : ℕ} (j : Fin k) : Measurable (XSpace.col (n := n) j) := by
  induction k with
  | zero => exact j.elim0
  | succ k ih =>
    induction j using Fin.lastCases with
    | last =>
      have : XSpace.col (n := n) (Fin.last k) = fun ξ => ξ.2 := funext (XSpace.col_last k)
      rw [this]
      exact measurable_snd
    | cast j =>
      have : XSpace.col (n := n) j.castSucc = fun ξ => XSpace.col j ξ.1 :=
        funext (XSpace.col_castSucc j)
      rw [this]
      exact (ih j).comp measurable_fst

/-- ∫ (s + c y)² dN(0, 1) = s² + c², as a lower integral. -/
theorem lintegral_affine_sq_gauss (s c : ℝ) :
    ∫⁻ y, ENNReal.ofReal ((s + c * y) ^ 2) ∂(gaussianReal 0 1) = ENNReal.ofReal (s ^ 2 + c ^ 2) := by
  have hy : Integrable (fun y : ℝ => y) (gaussianReal 0 1) :=
    (memLp_id_gaussianReal (μ := 0) (v := 1) 1).integrable le_rfl
  have hint : Integrable (fun y : ℝ => (s + c * y) ^ 2) (gaussianReal 0 1) := by
    have : (fun y : ℝ => (s + c * y) ^ 2) = fun y => (s ^ 2 + 2 * s * c * y) + c ^ 2 * y ^ 2 := by
      funext y
      ring
    rw [this]
    exact ((integrable_const _).add (hy.const_mul _)).add (integrable_sq_std.const_mul _)
  rw [← ofReal_integral_eq_lintegral_ofReal hint (Filter.Eventually.of_forall fun y => sq_nonneg _)]
  congr 1
  have : (fun y : ℝ => (s + c * y) ^ 2) = fun y => (s ^ 2 + 2 * s * c * y) + c ^ 2 * y ^ 2 := by
    funext y
    ring
  have h1 : Integrable (fun y : ℝ => s ^ 2 + 2 * s * c * y) (gaussianReal 0 1) :=
    (integrable_const _).add (hy.const_mul _)
  rw [this, integral_add (f := fun y : ℝ => s ^ 2 + 2 * s * c * y) (g := fun y : ℝ => c ^ 2 * y ^ 2) h1
    (integrable_sq_std.const_mul _),
    integral_add (f := fun _ : ℝ => s ^ 2) (g := fun y : ℝ => 2 * s * c * y) (integrable_const _)
    (hy.const_mul _), integral_const_mul, integral_const_mul, integral_id_gaussianReal, integral_sq_gaussian]
  simp

/-- Under a standard vector z: E ms(s + c z) = ms(s) + c². -/
theorem lintegral_ms_affine (hn : 0 < n) (s : Fin n → ℝ) (c : ℝ) :
    ∫⁻ z, ENNReal.ofReal (Ops.meanSquare n fun i => s i + c * z i) ∂(Programs.stdPi n)
      = ENNReal.ofReal (Ops.meanSquare n s + c ^ 2) := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hterm : ∀ (i : Fin n) (t : ℝ),
      ENNReal.ofReal ((t + c * 0) ^ 2 / n) = ENNReal.ofReal ((t + c * 0) ^ 2) * ENNReal.ofReal (n : ℝ)⁻¹ := by
    intro i t
    rw [div_eq_mul_inv, ENNReal.ofReal_mul (sq_nonneg _)]
  have h1 : ∀ i : Fin n, ∫⁻ z, ENNReal.ofReal ((s i + c * z i) ^ 2 / n) ∂(Programs.stdPi n)
      = ENNReal.ofReal ((s i ^ 2 + c ^ 2) / n) := by
    intro i
    have hf : Measurable fun y : ℝ => ENNReal.ofReal ((s i + c * y) ^ 2 / n) := by fun_prop
    rw [Programs.stdPi, (measurePreserving_eval (fun _ : Fin n => gaussianReal 0 1) i).lintegral_comp
      (f := fun y : ℝ => ENNReal.ofReal ((s i + c * y) ^ 2 / n)) hf]
    simp only [div_eq_mul_inv, ENNReal.ofReal_mul (sq_nonneg _)]
    rw [lintegral_mul_const _ (by fun_prop), lintegral_affine_sq_gauss, ← ENNReal.ofReal_mul (by positivity)]
  have hmeas : ∀ i : Fin n, Measurable fun z : Fin n → ℝ => ENNReal.ofReal ((s i + c * z i) ^ 2 / n) := by
    intro i
    fun_prop
  simp only [Ops.meanSquare_eq, Finset.sum_div]
  rw [show (fun z : Fin n → ℝ => ENNReal.ofReal (∑ i, (s i + c * z i) ^ 2 / n))
      = fun z => ∑ i, ENNReal.ofReal ((s i + c * z i) ^ 2 / n) from
        funext fun z => ENNReal.ofReal_sum_of_nonneg fun i _ => by positivity,
    lintegral_finset_sum _ fun i _ => hmeas i]
  simp only [h1]
  rw [← ENNReal.ofReal_sum_of_nonneg fun i _ => by positivity]
  congr 1
  rw [Finset.sum_div, ← Finset.sum_add_distrib] 
  sorry

end TensorEngine.Rates
