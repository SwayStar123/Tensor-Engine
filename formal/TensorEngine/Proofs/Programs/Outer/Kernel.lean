/- Outer kernels: pseudo-Lipschitz functions on any seminormed group (an outer kernel is one on (outer row, summed
   rows)), their growth and continuity, and the integrated kernel u ↦ ∫ f(u, W) dμ (P73 §2.1): pseudo-Lipschitz of
   the same degree with constant |L| ∫ (1 + 2‖W‖)^p dμ. `Limits.PseudoLipschitz` is the case E = ℝ^k. The summed rows
   of an order-r kernel are r iid N(0, I_b) rows (`gPi`), whose polynomial moments are finite. -/
import TensorEngine.Proofs.Programs.Stein

open MeasureTheory ProbabilityTheory Filter

noncomputable section

namespace TensorEngine.Programs.Outer

variable {E : Type*} [SeminormedAddCommGroup E]

/-- f is pseudo-Lipschitz of degree p: |f x − f y| ≤ L (1 + ‖x‖ + ‖y‖)^p ‖x − y‖. -/
def PLn (f : E → ℝ) (L : ℝ) (p : ℕ) : Prop := ∀ x y, |f x - f y| ≤ L * (1 + ‖x‖ + ‖y‖) ^ p * ‖x - y‖

variable {f : E → ℝ} {L : ℝ} {p : ℕ}

lemma PLn.abs (hf : PLn f L p) : PLn f |L| p := fun x y =>
  (hf x y).trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (le_abs_self L) (by positivity))
    (norm_nonneg _))

/-- Growth: |f x| ≤ (|f 0| + |L|) (1 + ‖x‖)^(p+1). -/
lemma PLn.growth (hf : PLn f L p) (x : E) : |f x| ≤ (|f 0| + |L|) * (1 + ‖x‖) ^ (p + 1) := by
  have h := hf.abs x 0
  simp only [norm_zero, add_zero, sub_zero] at h
  have h1 : (1 : ℝ) ≤ (1 + ‖x‖) ^ (p + 1) := one_le_pow₀ (by linarith [norm_nonneg x])
  have h2 : (1 + ‖x‖) ^ p * ‖x‖ ≤ (1 + ‖x‖) ^ (p + 1) := by
    rw [pow_succ]
    exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  calc |f x| ≤ |f 0| + |f x - f 0| := by
        have := abs_add_le (f 0) (f x - f 0)
        simpa using this
    _ ≤ |f 0| * 1 + |L| * ((1 + ‖x‖) ^ p * ‖x‖) := by rw [mul_one, ← mul_assoc]; linarith
    _ ≤ |f 0| * (1 + ‖x‖) ^ (p + 1) + |L| * (1 + ‖x‖) ^ (p + 1) := by gcongr
    _ = (|f 0| + |L|) * (1 + ‖x‖) ^ (p + 1) := by ring

lemma PLn.continuous (hf : PLn f L p) : Continuous f := by
  rw [Metric.continuous_iff]
  intro x ε hε
  set K : ℝ := |L| * (2 + 2 * ‖x‖) ^ p + 1
  have hK : 0 < K := by positivity
  refine ⟨min 1 (ε / K), lt_min one_pos (div_pos hε hK), fun y hy => ?_⟩
  rw [Real.dist_eq, dist_eq_norm] at *
  have h1 : ‖y - x‖ < 1 := hy.trans_le (min_le_left _ _)
  have h2 : ‖y - x‖ < ε / K := hy.trans_le (min_le_right _ _)
  have hn : ‖y‖ ≤ ‖x‖ + 1 := by
    have := norm_le_insert' y x
    linarith [norm_sub_rev y x]
  have hb : (1 + ‖y‖ + ‖x‖) ^ p ≤ (2 + 2 * ‖x‖) ^ p := pow_le_pow_left₀ (by positivity) (by linarith) p
  calc |f y - f x| ≤ |L| * (1 + ‖y‖ + ‖x‖) ^ p * ‖y - x‖ := hf.abs y x
    _ ≤ |L| * (2 + 2 * ‖x‖) ^ p * ‖y - x‖ := by gcongr
    _ ≤ K * ‖y - x‖ := by gcongr; linarith
    _ < K * (ε / K) := by gcongr
    _ = ε := by field_simp

/-! ### The integrated kernel -/

variable {V : Type*} [SeminormedAddCommGroup V] {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
  {g : E × V → ℝ} {W : Ω → V}

/-- An integrated kernel's integrand is integrable when W has a finite moment of order p + 1. -/
lemma PLn.integrable_kernel (hg : PLn g L p) (hW : AEStronglyMeasurable W μ)
    (hm : Integrable (fun ω => (1 + ‖W ω‖) ^ (p + 1)) μ) (u : E) : Integrable (fun ω => g (u, W ω)) μ := by
  refine (hm.const_mul ((|g 0| + |L|) * (1 + ‖u‖) ^ (p + 1))).mono'
    (hg.continuous.comp_aestronglyMeasurable (aestronglyMeasurable_const.prodMk hW))
    (Eventually.of_forall fun ω => ?_)
  rw [Real.norm_eq_abs]
  refine (hg.growth _).trans ?_
  have hn : 1 + ‖(u, W ω)‖ ≤ (1 + ‖u‖) * (1 + ‖W ω‖) := by
    rw [Prod.norm_def]
    have := norm_nonneg u
    have := norm_nonneg (W ω)
    nlinarith [le_max_left ‖u‖ ‖W ω‖, max_le_iff.2 ⟨show ‖u‖ ≤ ‖u‖ + ‖W ω‖ by linarith,
      show ‖W ω‖ ≤ ‖u‖ + ‖W ω‖ by linarith⟩]
  calc (|g 0| + |L|) * (1 + ‖(u, W ω)‖) ^ (p + 1)
      ≤ (|g 0| + |L|) * ((1 + ‖u‖) * (1 + ‖W ω‖)) ^ (p + 1) := by gcongr
    _ = (|g 0| + |L|) * (1 + ‖u‖) ^ (p + 1) * (1 + ‖W ω‖) ^ (p + 1) := by rw [mul_pow]; ring

/-- **The integrated kernel is pseudo-Lipschitz** (P73 §2.1 (2)): with F(u) = ∫ g(u, W) dμ,
    |F u − F u'| ≤ |L| ∫ (1 + 2‖W‖)^p dμ · (1 + ‖u‖ + ‖u'‖)^p ‖u − u'‖. -/
lemma PLn.integral (hg : PLn g L p) (hW : AEStronglyMeasurable W μ)
    (hm : Integrable (fun ω => (1 + ‖W ω‖) ^ (p + 1)) μ) :
    PLn (fun u => ∫ ω, g (u, W ω) ∂μ) (|L| * ∫ ω, (1 + 2 * ‖W ω‖) ^ p ∂μ) p := by
  have hm2 : Integrable (fun ω => (1 + 2 * ‖W ω‖) ^ p) μ := by
    refine (hm.const_mul (2 ^ p)).mono' (by fun_prop) (Eventually.of_forall fun ω => ?_)
    have h0 := norm_nonneg (W ω)
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    calc (1 + 2 * ‖W ω‖) ^ p ≤ (2 * (1 + ‖W ω‖)) ^ p := pow_le_pow_left₀ (by positivity) (by linarith) p
      _ = 2 ^ p * (1 + ‖W ω‖) ^ p := mul_pow _ _ _
      _ ≤ 2 ^ p * (1 + ‖W ω‖) ^ (p + 1) := by
          gcongr
          · linarith
          · exact Nat.le_succ p
  intro u u'
  rw [← integral_sub (hg.integrable_kernel hW hm u) (hg.integrable_kernel hW hm u'),
    show |L| * (∫ ω, (1 + 2 * ‖W ω‖) ^ p ∂μ) * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖
      = ∫ ω, |L| * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖ * (1 + 2 * ‖W ω‖) ^ p ∂μ by rw [integral_const_mul]; ring]
  refine (abs_integral_le_integral_abs).trans (integral_mono_of_nonneg (Eventually.of_forall fun _ => abs_nonneg _)
    (hm2.const_mul _) (Eventually.of_forall fun ω => ?_))
  have h := hg.abs (u, W ω) (u', W ω)
  have hd : ‖(u, W ω) - (u', W ω)‖ = ‖u - u'‖ := by simp [Prod.norm_def]
  have hb : 1 + ‖(u, W ω)‖ + ‖(u', W ω)‖ ≤ (1 + ‖u‖ + ‖u'‖) * (1 + 2 * ‖W ω‖) := by
    simp only [Prod.norm_def]
    have := norm_nonneg u
    have := norm_nonneg u'
    have := norm_nonneg (W ω)
    have h1 : max ‖u‖ ‖W ω‖ ≤ ‖u‖ + ‖W ω‖ := max_le (by linarith) (by linarith)
    have h2 : max ‖u'‖ ‖W ω‖ ≤ ‖u'‖ + ‖W ω‖ := max_le (by linarith) (by linarith)
    nlinarith
  rw [hd] at h
  calc |g (u, W ω) - g (u', W ω)| ≤ |L| * (1 + ‖(u, W ω)‖ + ‖(u', W ω)‖) ^ p * ‖u - u'‖ := h
    _ ≤ |L| * ((1 + ‖u‖ + ‖u'‖) * (1 + 2 * ‖W ω‖)) ^ p * ‖u - u'‖ := by gcongr
    _ = |L| * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖ * (1 + 2 * ‖W ω‖) ^ p := by rw [mul_pow]; ring

/-! ### Summed Gaussian rows -/

/-- The law of r iid N(0, I_b) rows. -/
def gPi (r b : ℕ) : Measure (Fin r → Fin b → ℝ) := Measure.pi fun _ => stdPi b

instance (r b : ℕ) : IsProbabilityMeasure (gPi r b) := by
  unfold gPi
  infer_instance

lemma integrable_one_add_norm_pow_gPi (r b q : ℕ) :
    Integrable (fun ξ : Fin r → Fin b → ℝ => (1 + ‖ξ‖) ^ q) (gPi r b) := by
  refine Integrable.mono' (Integrable.fintype_prod (f := fun _ (x : Fin b → ℝ) => (1 + ‖x‖) ^ q)
    (μ := fun _ => stdPi b) fun _ => integrable_one_add_norm_pow_stdPi b q) (by fun_prop)
    (Eventually.of_forall fun ξ => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (by positivity), Finset.prod_pow]
  refine pow_le_pow_left₀ (by positivity) ?_ q
  have hP : 1 ≤ ∏ l, (1 + ‖ξ l‖) := Finset.one_le_prod₀ fun l _ => by linarith [norm_nonneg (ξ l)]
  suffices ‖ξ‖ ≤ ∏ l, (1 + ‖ξ l‖) - 1 by linarith
  refine (pi_norm_le_iff_of_nonneg (by linarith)).2 fun l => ?_
  rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ l)]
  have h1 : 1 ≤ ∏ i ∈ Finset.univ.erase l, (1 + ‖ξ i‖) :=
    Finset.one_le_prod₀ fun i _ => by linarith [norm_nonneg (ξ i)]
  nlinarith [norm_nonneg (ξ l)]

end TensorEngine.Programs.Outer
