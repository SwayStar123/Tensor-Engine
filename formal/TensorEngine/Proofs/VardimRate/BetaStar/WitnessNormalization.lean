-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Witnesses
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.MeasureTheory.Integral.DominatedConvergence

open MeasureTheory Filter Set
open scoped Topology

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- A positive right tail gives strictly positive thresholded moments at every fixed threshold. -/
theorem reluPow_mean_pos {μ : Measure ℝ} {p : ℕ} {T : ℝ}
    (hpos : 0 < μ {x | T < x}) (hInt : Integrable (reluPow p T) μ) :
    0 < ∫ x, reluPow p T x ∂μ := by
  have hN (x : ℝ) : 0 ≤ reluPow p T x := by unfold reluPow; positivity
  apply (integral_pos_iff_support_of_nonneg hN hInt).2
  refine hpos.trans_le (measure_mono ?_)
  intro x hx
  exact (pow_pos (lt_max_of_lt_left (sub_pos.mpr hx)) _ : 0 < reluPow p T x).ne'

/-- A thresholded power moment vanishes at infinity using its unthresholded moment as dominator. -/
theorem reluPow_mean_tendsto {μ : Measure ℝ} (p : ℕ)
    (hInt : Integrable (fun x : ℝ => |x| ^(p+1)) μ) :
    Tendsto (fun T : ℕ => ∫ x, reluPow p T x ∂μ) atTop (𝓝 0) := by
  rw [← integral_zero ℝ]
  apply tendsto_integral_filter_of_dominated_convergence (μ := μ) (l := atTop)
    (bound := fun x : ℝ => |x| ^(p+1))
  · exact Eventually.of_forall fun T => ((continuous_id.sub continuous_const).max
      continuous_const |>.pow (p+1)).aestronglyMeasurable
  · exact Eventually.of_forall fun T => ae_of_all _ fun x => by
      rw [Real.norm_eq_abs,abs_of_nonneg (by unfold reluPow; positivity)]
      refine pow_le_pow_left₀ (le_max_right _ _) (max_le ?_ (abs_nonneg _)) _
      exact (sub_le_self _ (Nat.cast_nonneg T)).trans (le_abs_self _)
  · exact hInt
  · refine ae_of_all _ fun x => ?_
    refine tendsto_const_nhds.congr' ?_
    exact ((tendsto_natCast_atTop_atTop (R := ℝ)).eventually (eventually_ge_atTop x)).mono fun T hT => by
      simp only [reluPow,max_eq_right (sub_nonpos.mpr hT),zero_pow (Nat.succ_ne_zero p)]

/-- By making the normalizing denominator small, the scaled threshold gate converts one spike into a fixed average. -/
theorem exists_reluPow_spike (μ : Measure ℝ) (p : ℕ)
    (hT : ∀ T : ℝ, 0 < μ {x | T < x})
    (hInt : Integrable (fun x : ℝ => |x| ^(p+1)) μ)
    {L B : ℝ} (hL : 0 < L) (hB : 0 < B) :
    ∃ T : ℝ, 1 ≤ T ∧ ∃ N : ℕ, ∀ n ≥ N, ∀ x : ℝ, L*(n:ℝ)^(1/((p:ℝ)+1)) ≤ x →
      B*(n:ℝ) ≤ (∫ y, reluPow p T y ∂μ)⁻¹ * reluPow p T x := by
  let a := (L/2)^(p+1)
  have ha : 0 < a := pow_pos (half_pos hL) _
  obtain ⟨T,hT'⟩ := eventually_atTop.mp ((reluPow_mean_tendsto p hInt).eventually
    (Iio_mem_nhds (div_pos ha hB)))
  let t := max 1 T
  let s := (t:ℝ)
  let I := ∫ y, reluPow p s y ∂μ
  have hs : 1 ≤ s := by
    change (1:ℝ) ≤ (t:ℝ)
    exact_mod_cast (show 1 ≤ t from le_max_left 1 T)
  have hIlt : I < a/B := hT' t (le_max_right _ _)
  have hRelu (y : ℝ) : 0 ≤ reluPow p s y := by unfold reluPow; positivity
  have hdom (y : ℝ) : ‖reluPow p s y‖ ≤ |y| ^(p+1) := by
    rw [Real.norm_eq_abs,abs_of_nonneg (hRelu y)]
    exact pow_le_pow_left₀ (le_max_right _ _) (max_le
      ((sub_le_self _ (zero_le_one.trans hs)).trans (le_abs_self _)) (abs_nonneg _)) _
  have hI' : Integrable (reluPow p s) μ :=
    hInt.mono' (((continuous_id.sub continuous_const).max
      continuous_const).pow (p+1)).aestronglyMeasurable (ae_of_all _ hdom)
  have hI : 0 < I := reluPow_mean_pos (hT s) hI'
  let η : ℝ := 1/((p:ℝ)+1)
  have hη : 0 < η := by unfold η; positivity
  have hplim : Tendsto (fun n : ℕ => (n:ℝ)^η) atTop atTop :=
    (tendsto_rpow_atTop hη).comp tendsto_natCast_atTop_atTop
  obtain ⟨N,hN⟩ := eventually_atTop.mp (hplim.eventually (eventually_ge_atTop (s/(L/2))))
  refine ⟨s,hs,N,fun n hn x hx => ?_⟩
  have hN' : s ≤ (L/2)*(n:ℝ)^η := by
    have h := (div_le_iff₀ (half_pos hL)).mp (hN n hn)
    simpa only [mul_comm] using h
  have hcut : (L/2)*(n:ℝ)^η ≤ max (x-s) 0 := le_max_of_le_left (by
    change L*(n:ℝ)^η ≤ x at hx
    linarith only [hN',hx])
  have hbang : a*(n:ℝ) ≤ reluPow p s x := by
    have hc := pow_le_pow_left₀ (by positivity : 0 ≤ (L/2)*(n:ℝ)^η) hcut (p+1)
    rw [mul_pow,← Real.rpow_mul_natCast (Nat.cast_nonneg n)] at hc
    have he : η*((p+1 : ℕ):ℝ) = 1 := by simp only [η,Nat.cast_add,Nat.cast_one]; field_simp
    simpa only [he,Real.rpow_one,a,reluPow] using hc
  have hB' : B*(n:ℝ)*I ≤ a*(n:ℝ) := by
    have he := (lt_div_iff₀ hB).mp hIlt
    nlinarith only [mul_le_mul_of_nonneg_right he.le (Nat.cast_nonneg n)]
  rw [inv_mul_eq_div]
  exact (le_div_iff₀ hI).mpr (hB'.trans hbang)

end TensorEngine.VardimReal.BetaStar
