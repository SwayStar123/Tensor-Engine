import Mathlib.Algebra.Order.Star.Real
import TensorEngine.Proofs.Programs.Measurable.Concentration
import TensorEngine.Proofs.VardimRate.BorelTails.Marginal
import TensorEngine.Proofs.VardimRate.BorelTails.TrialTilt

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable

variable {m : ℕ} {μ : Measure (EuclideanSpace ℝ (Fin m))} [IsProbabilityMeasure μ]
set_option maxHeartbeats 600000 in

/-- Apply the product inequality to square roots: the marginal density charges sum to the trace. -/
lemma product_tilt (hμ : ProdIneq μ) (p : Fin m → ℝ) (hp : ∀ i, 0 ≤ p i)
    (hu : ∀ i, p i ≤ 1/4) {M t : ℝ} (ht : 0 ≤ t) (X : Fin m → ℝ → ℝ)
    (hm : ∀ i, Measurable (X i)) (U : Fin m → ℝ) (hU : ∀ i, 0 ≤ U i)
    (hi : ∀ i, Integrable (fun x => trialFactor M (2*t) (X i x)) (gaussianReal 0 1) ∧
      (∫ x, trialFactor M (2*t) (X i x) ∂gaussianReal 0 1) ≤ 1+t^2*U i) :
    μ {y | M ≤ ∑ i, X i (Real.sqrt (1-p i)*y i)} ≤
      μ {y | ∃ i, M < |X i (Real.sqrt (1-p i)*y i)|} +
      ENNReal.ofReal (Real.exp (∑ i, p i) * (∏ i, (1+t^2*U i)) / Real.exp (t*M)) := by
  let s := fun i => Real.sqrt (1-p i)
  let F := fun i y => trialFactor M (2*t) (X i y)
  let G := fun i x => Real.sqrt (F i (s i*x))
  let C := Real.sqrt (max (Real.exp (2*t*M)) (1/2))
  have hC : 0 ≤ C := Real.sqrt_nonneg _
  have hFm (i) : Measurable (F i) := (trialFactor_measurable _ _).comp (hm i)
  have hGm (i) : Measurable (G i) := ((hFm i).comp (measurable_const.mul measurable_id)).sqrt
  have hG (i y) : 0 ≤ G i y := Real.sqrt_nonneg _
  have hGc (i x) : G i x ≤ C :=
    Real.sqrt_le_sqrt (trialFactor_bounds (by positivity : 0 ≤ 2*t) M (X i (s i*x))).2
  have hP := hμ G hGm (Real.sqrt (min (Real.exp (-(2*t*M))) (1/2))) C (by positivity)
    (fun i y => ⟨Real.sqrt_le_sqrt (trialFactor_bounds (by positivity : 0 ≤ 2*t) M
      (X i (s i*y))).1,hGc _ _⟩)
  have hI : Integrable (fun y : EuclideanSpace ℝ (Fin m) => ∏ i, G i (y i)) μ :=
    (integrable_const (∏ _ : Fin m, C)).mono'
      (Finset.measurable_prod _ fun i _ => (hGm i).comp (measurable_coord i)).aestronglyMeasurable
      (ae_of_all _ fun y => by
        rw [Real.norm_eq_abs, abs_of_nonneg (prod_nonneg fun i _ => hG _ _)]
        exact prod_le_prod₀ (fun _ _ => hG _ _) fun i _ => hGc _ _)
  have hb (i) : Real.sqrt (∫ x, G i x ^ 2 ∂gaussianReal 0 1) ≤ Real.exp (p i)*(1+t^2*U i) := by
    obtain ⟨hs,hs₁,_,hs'⟩ := leverage_scale (hp i) (hu i)
    have h := shrink_integral hs hs₁ (hFm i) (fun _ => trialFactor_nonneg _ _ _) (hi i).1
    have hu' : 1 ≤ 1+t^2*U i := le_add_of_nonneg_right (mul_nonneg (sq_nonneg _) (hU i))
    have hu₀ := zero_le_one.trans hu'
    refine (Real.sqrt_le_iff).2 ⟨mul_nonneg (Real.exp_pos _).le hu₀,?_⟩
    rw [mul_pow,← Real.exp_nat_mul]
    have he (x) : G i x ^ 2 = F i (s i*x) := Real.sq_sqrt (trialFactor_nonneg _ _ _)
    simp_rw [he]
    refine h.trans (mul_le_mul ?_ ((hi i).2.trans ?_) (integral_nonneg fun _ => trialFactor_nonneg _ _ _)
      (Real.exp_pos _).le)
    · simpa using hs'
    · exact le_self_pow₀ hu' (by decide)
  have ht' : μ {y | Real.exp (t*M) ≤ ∏ i, G i (y i)} ≤ _ :=
    Programs.Univ.meas_ge_le_ofReal_integral hI (fun _ => prod_nonneg fun i _ => hG i _) (Real.exp_pos (t*M))
  refine le_trans (measure_mono (t := {y | ∃ i, M < |X i (s i*y i)|} ∪
    {y | Real.exp (t*M) ≤ ∏ i, G i (y i)}) ?_) ((measure_union_le _ _).trans (add_le_add le_rfl
      (ht'.trans (ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right ?_ (Real.exp_pos _).le)))))
  · intro y hy
    by_cases h : ∃ i, M < |X i (s i*y i)|
    · exact Or.inl h
    right
    have he (i) : G i (y i) = Real.exp (t*X i (s i*y i)) := by
      have hx : |X i (s i*y i)| ≤ M := le_of_not_gt fun h' => h ⟨i,h'⟩
      unfold G F trialFactor
      rw [ite_eq_left hx, ← Real.exp_half]
      congr 1
      ring
    simp only [Set.mem_ofPred, he, ← Real.exp_sum, ← mul_sum]
    exact Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left hy ht)
  · rw [Real.exp_sum,← prod_mul_distrib]
    exact hP.trans (prod_le_prod₀ (fun i _ => Real.sqrt_nonneg _) (fun i _ => hb i))

end TensorEngine.VardimReal.BorelTails
