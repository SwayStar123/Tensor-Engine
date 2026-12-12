import Mathlib.Probability.Independence.InfinitePi
import TensorEngine.Proofs.Programs.Measurable.RowConcentration
import TensorEngine.Proofs.VardimRate.BorelTails.TrialSection

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

variable {Ω Γ : Type} [MeasurableSpace Ω] [MeasurableSpace Γ]
  {c β M t : ℝ} {m : ℕ}

lemma integrate_cost (μ : Measure Ω) [IsProbabilityMeasure μ]
    (V : Ω → ℝ) (hv : Integrable V μ) (M c β t : ℝ) (m : ℕ) :
    let P := Measure.pi fun _ : Fin m => μ
    let C := fun x : Fin m → Ω => trialCost M c β t (fun i => V (x i))
    Integrable C P ∧ (∫ x, C x ∂P) =
      m * (∫ z, V z ∂μ) / (M^2 * Real.exp (c*M^β)) +
        (1 + t^2 * (∫ z, V z ∂μ))^m / Real.exp (t*M) := by
  let P := Measure.pi fun _ : Fin m => μ
  have he (i : Fin m) : Integrable (fun x : Fin m → Ω => V (x i)) P :=
    (measurePreserving_eval (fun _ : Fin m => μ) i).integrable_comp_of_integrable hv
  have heq (i : Fin m) : (∫ x : Fin m → Ω, V (x i) ∂P) = ∫ z, V z ∂μ :=
    integral_comp_eval (μ := fun _ : Fin m => μ) (i := i) hv.aestronglyMeasurable
  let G := fun z => 1+t^2*V z
  have hg : Integrable G μ := (integrable_const 1).fun_add (hv.const_mul _)
  have hsum : Integrable (fun x : Fin m → Ω => ∑ i, V (x i)) P :=
    integrable_finsetSum _ fun i _ => he i
  have hprod : Integrable (fun x : Fin m → Ω => ∏ i, G (x i)) P :=
    Integrable.fintype_prod (μ := fun _ : Fin m => μ) (f := fun _ => G) fun _ => hg
  refine ⟨(hsum.div_const _).add (hprod.div_const _), ?_⟩
  have hp : (∫ x : Fin m → Ω, ∏ i, G (x i) ∂P) = (∫ z, G z ∂μ)^m := by
    simpa only [Fintype.card_fin] using integral_fintype_prod_eq_pow (ι := Fin m) (μ := μ) G
  have hg' : (∫ z, G z ∂μ) = 1+t^2*(∫ z, V z ∂μ) := by
    unfold G
    rw [integral_add (integrable_const _) (hv.const_mul _), integral_const_mul]
    simp
  change (∫ x, (∑ i, V (x i))/(M^2*Real.exp (c*M^β)) + (∏ i, G (x i))/Real.exp (t*M) ∂P) = _
  rw [integral_add (hsum.div_const _) (hprod.div_const _), integral_div, integral_div,
    integral_finsetSum _ (fun i _ => he i), hp, hg']
  simp [heq]

/-- Restricting iid rows to an active window preserves their product law. -/
lemma trial_window (μ : Measure Ω) [IsProbabilityMeasure μ] {r n : ℕ} (hr : r ≤ n) :
    MeasurePreserving (fun w : Fin n → Ω => fun i => w (Fin.castLE hr i))
      (Measure.pi fun _ : Fin n => μ) (Measure.pi fun _ : Fin r => μ) := by
  refine ⟨measurable_pi_iff.2 (fun _ => measurable_pi_apply _),?_⟩
  simpa only [Measure.infinitePi_eq_pi,Fin.castLEEmb_apply] using
    Measure.map_infinitePi_infinitePi_of_inj (P := fun _ : Fin n => μ) (Fin.castLEEmb hr).injective

/-- Zero weights off the window contribute no moment and a unit tilt factor. -/
lemma window_cost (μ : Measure Ω) [IsProbabilityMeasure μ] (V : Ω → ℝ) (hv : Integrable V μ)
    (M c β t : ℝ) {r n : ℕ} (hr : r ≤ n) :
    let P := Measure.pi fun _ : Fin n => μ
    let C := fun w : Fin n → Ω => trialCost M c β t (fun i => if i.val < r then V (w i) else 0)
    Integrable C P ∧ (∫ w, C w ∂P) =
      r * (∫ z, V z ∂μ) / (M^2 * Real.exp (c*M^β)) +
        (1 + t^2 * (∫ z, V z ∂μ))^r / Real.exp (t*M) := by
  intro P C
  let G := fun v : Fin r → Ω => trialCost M c β t (fun i => V (v i))
  have he : C = fun w => G (fun i => w (Fin.castLE hr i)) := by
    funext w
    have hp : (∏ i : Fin n, (1 + t^2*(if i.val < r then V (w i) else 0))) =
        ∏ i : Fin r, (1+t^2*V (w (Fin.castLE hr i))) := by
      rw [← prod_filter_of_ne (p := fun i : Fin n => i.val < r)
        (fun i _ h => by
          by_contra hn
          simp [hn] at h),
        Programs.Measurable.filter_val_lt hr,prod_map]
      exact prod_congr rfl fun i _ => by simp [Fin.castLEEmb_apply]
    simp only [C,G,trialCost,← sum_filter,Programs.Measurable.filter_val_lt hr,sum_map,hp]
    rfl
  obtain ⟨hi,h⟩ := integrate_cost μ V hv M c β t r
  have hw := trial_window μ hr
  rw [he]
  refine ⟨hw.integrable_comp_of_integrable hi,?_⟩
  exact (integral_map hw.measurable.aemeasurable
    (f := G) (by
      rw [hw.map_eq]
      exact hi.aestronglyMeasurable)).symm.trans
      (by
        rw [hw.map_eq]
        exact h)

/-- The two-scale cost at raw width x and absolute tolerance t. -/
def twoScale (β x t : ℝ) : ℝ := min (x * t^2) ((x * t)^β)

/-- Optimize the tilt between the variance scale and the single-row cutoff. -/
lemma trial_optimize (m : ℕ) (hm : 0 < m) (δ : ℝ) (hδ : 0 < δ)
    (hc : 0 < c) (V : ℝ) (hv : 0 ≤ V) (hlarge : 1 ≤ m*δ^2) (β : ℝ) :
    let M := (m:ℝ)*δ
    let b := min (c/2) (1/(4*(V+1)))
    ∃ t > (0:ℝ), t ≤ c*M^(β-1) ∧
      m * V / (M^2 * Real.exp (c*M^β)) + (1+t^2*V)^m / Real.exp (t*M) ≤
        (V+1) * Real.exp (-(b*twoScale β m δ)) := by
  let M := (m:ℝ)*δ
  let b := min (c/2) (1/(4*(V+1)))
  let t := min (c*M^(β-1)) (δ/(2*(V+1)))
  have hm₀ : (0:ℝ) < m := Nat.cast_pos.2 hm
  have hM : 0 < M := mul_pos hm₀ hδ
  have ht : 0 < t := lt_min (by positivity) (by positivity)
  have hb : 0 < b := lt_min (by positivity) (by positivity)
  let A := twoScale β m δ
  have h₁ : b*A ≤ c/2*M^β := mul_le_mul (min_le_left _ _) (min_le_right _ _)
    (le_min (by positivity) (by positivity)) (by positivity)
  have h₂ : b*A ≤ 1/(4*(V+1))*(m*δ^2) := mul_le_mul (min_le_right _ _) (min_le_left _ _)
    (le_min (by positivity) (by positivity)) (by positivity)
  have h₃ : b*A ≤ t*M/2 := by
    unfold t
    rw [min_mul_of_nonneg _ _ hM.le, le_div_iff₀ (by norm_num)]
    refine le_min ?_ ?_
    · rw [mul_assoc c, ← Real.rpow_add_one hM.ne', sub_add_cancel]
      linarith
    · refine (mul_le_mul_of_nonneg_right h₂ zero_le_two).trans_eq ?_
      unfold M
      field_simp
      ring
  have htv : t * V ≤ δ/2 := by
    have hh := (le_div_iff₀ (by positivity : 0 < 2*(V+1))).1
      (show t ≤ δ/(2*(V+1)) from min_le_right _ _)
    linarith
  refine ⟨t,ht,min_le_left _ _,?_⟩
  rw [add_mul, one_mul]
  refine add_le_add ?_ ?_
  · rw [← div_div, div_eq_mul_inv, ← Real.exp_neg]
    have hmv : (m:ℝ) ≤ M^2 := by
      unfold M
      linarith [mul_le_mul_of_nonneg_left hlarge hm₀.le]
    refine mul_le_mul ((div_le_iff₀ (by positivity : 0 < M^2)).2 ?_)
      (Real.exp_le_exp.2 ?_) (Real.exp_pos _).le hv
    · simpa only [mul_comm] using mul_le_mul_of_nonneg_right hmv hv
    · change -(c*M^β) ≤ -(b*A)
      linarith [mul_pos hc (Real.rpow_pos_of_pos hM β)]
  · rw [div_le_iff₀ (Real.exp_pos _)]
    refine (pow_le_pow_left₀ (by positivity)
      (show 1+t^2*V ≤ Real.exp (t^2*V) by linarith [Real.add_one_le_exp (t^2*V)]) m).trans ?_
    rw [← Real.exp_nat_mul, ← Real.exp_add]
    apply Real.exp_le_exp.2
    change (m:ℝ)*(t^2*V) ≤ -(b*A) + t*M
    unfold M at *
    linarith [mul_le_mul_of_nonneg_left htv (mul_pos hm₀ ht).le]

end TensorEngine.VardimReal.BorelTails
