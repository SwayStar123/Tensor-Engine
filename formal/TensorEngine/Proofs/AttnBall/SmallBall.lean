/- The Gaussian small-ball steps of area AttnBall (fourth moment, Paley-Zygmund, fixed-matrix small ball), used by
   `AttnBall/Query.lean`. -/
import TensorEngine.Generated.AttnBall
import TensorEngine.Proofs.AdamPositions.Linear

namespace TensorEngine

open MeasureTheory ProbabilityTheory AdamPositions

theorem gaussian_matrix_fourth_identity_holds : gaussian_matrix_fourth_identity := by
  intro Ω _ _ m d M g hg
  have hint : ∀ i k : Fin m, Integrable (fun ω =>
      (lin (M i) g ω) ^ 2 * (lin (M k) g ω) ^ 2) := by
    intro i k
    simpa [mul_pow] using (hg.memLp_lin_mul_lin (M k) (M i)).integrable_sq
  have hexpand : ∫ ω, (∑ i, (lin (M i) g ω) ^ 2) ^ 2 =
      ∑ i, ∑ k, ∫ ω, (lin (M i) g ω) ^ 2 * (lin (M k) g ω) ^ 2 := by
    calc
      _ = ∫ ω, ∑ i, ∑ k, (lin (M i) g ω) ^ 2 * (lin (M k) g ω) ^ 2 := by
        apply integral_congr_ae
        filter_upwards with ω
        rw [pow_two, Finset.sum_mul_sum]
      _ = _ := by
        rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun k _ => hint i k]
        apply Finset.sum_congr rfl
        intro i _
        rw [integral_finsetSum _ fun k _ => hint i k]
  rw [hexpand]
  simp_rw [show ∀ i k, (∫ ω, (lin (M i) g ω) ^ 2 * (lin (M k) g ω) ^ 2) =
      (∑ l, M i l * M i l) * (∑ l, M k l * M k l) +
        2 * (∑ l, M k l * M i l) ^ 2 by
    intro i k
    simpa [mul_pow] using hg.integral_sq_lin_mul_lin (M k) (M i)]
  have hdot : ∀ i k : Fin m,
      (∑ l, M i l * M k l) ^ 2 ≤ (∑ l, M i l ^ 2) * (∑ l, M k l ^ 2) := by
    intro i k
    simpa [sq] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (M i) (M k)
  calc
    ∑ i, ∑ k, ((∑ l, M i l * M i l) * (∑ l, M k l * M k l) +
        2 * (∑ l, M k l * M i l) ^ 2)
        ≤ ∑ i, ∑ k, 3 * ((∑ l, M i l ^ 2) * (∑ l, M k l ^ 2)) := by
          gcongr with i _ k _
          have h := hdot k i
          simp only [pow_two] at h ⊢
          nlinarith
    _ = 3 * (∑ i, ∑ j, M i j ^ 2) ^ 2 := by
      rw [sq, Finset.sum_mul_sum]
      simp_rw [Finset.mul_sum]

theorem paley_zygmund_identity_holds : paley_zygmund_identity := by
  intro Ω _ _ Y theta hY hY2 hnonneg hmean htheta htheta1
  let mu := ∫ ω, Y ω
  let nu := ∫ ω, Y ω ^ 2
  let A : Set Ω := {ω | theta * mu ≤ Y ω}
  have hA : MeasurableSet A := hY.measurable measurableSet_Ici
  have hYi : Integrable Y := hY2.integrable (by norm_num)
  have hnu0 : 0 < nu := by
    rw [integral_pos_iff_support_of_nonneg (fun _ => sq_nonneg _)
      hY2.integrable_sq]
    have hsupp : Function.support (fun ω => Y ω ^ 2) = Function.support Y := by
      ext ω
      simp [Function.mem_support]
    rw [hsupp]
    exact (integral_pos_iff_support_of_nonneg hnonneg hYi).mp hmean
  have hmu0 : 0 ≤ mu := hmean.le
  have hsplit : mu ≤ theta * mu + ∫ ω, A.indicator Y ω := by
    change (∫ ω, Y ω) ≤ _
    calc
      _ ≤ ∫ ω, theta * mu + A.indicator Y ω := by
        apply integral_mono hYi ((integrable_const _).add (hYi.indicator hA))
        intro ω
        change Y ω ≤ theta * mu + A.indicator Y ω
        by_cases hω : ω ∈ A
        · rw [Set.indicator_of_mem hω]
          exact le_add_of_nonneg_left (mul_nonneg htheta hmu0)
        · rw [Set.indicator_of_notMem hω, add_zero]
          exact le_of_lt (lt_of_not_ge (show ¬theta * mu ≤ Y ω from hω))
      _ = _ := by rw [integral_add (integrable_const _) (hYi.indicator hA)]; simp
  have htail : (1 - theta) * mu ≤ ∫ ω, A.indicator Y ω := by linarith
  have hcs := integral_mul_le_Lp_mul_Lq_of_nonneg Real.HolderConjugate.two_two
    (μ := volume) (f := A.indicator fun _ => (1 : ℝ)) (g := Y)
    (Filter.Eventually.of_forall fun ω => Set.indicator_nonneg (fun _ _ => zero_le_one) _)
    (Filter.Eventually.of_forall hnonneg)
    ((memLp_const 1).indicator hA)
    (by simpa using hY2)
  have hone : (∫ ω, (A.indicator fun _ => (1 : ℝ)) ω ^ (2 : ℝ)) = volume.real A := by
    calc
      _ = ∫ ω, A.indicator (fun _ => (1 : ℝ)) ω := by
        apply integral_congr_ae
        filter_upwards with ω
        by_cases hω : ω ∈ A <;> simp [hω]
      _ = _ := integral_indicator_one hA
  have htwo : (∫ ω, Y ω ^ (2 : ℝ)) = nu := by
    simp only [Real.rpow_two, nu]
  have hprod : (∫ ω, A.indicator Y ω) ≤ Real.sqrt (volume.real A) * Real.sqrt nu := by
    have heq : (fun ω => A.indicator Y ω) = fun ω =>
        (A.indicator fun _ => (1 : ℝ)) ω * Y ω := by
      funext ω
      by_cases hω : ω ∈ A <;> simp [hω]
    rw [heq]
    rw [hone, htwo] at hcs
    simpa [Real.sqrt_eq_rpow] using hcs
  have htail0 : 0 ≤ (1 - theta) * mu := mul_nonneg (sub_nonneg.mpr htheta1.le) hmean.le
  have hmass0 : 0 ≤ volume.real A := ENNReal.toReal_nonneg
  have hsquare : ((1 - theta) * mu) ^ 2 ≤ volume.real A * nu := by
    calc
      ((1 - theta) * mu) ^ 2 ≤ (Real.sqrt (volume.real A) * Real.sqrt nu) ^ 2 := by
        nlinarith [Real.sqrt_nonneg (volume.real A), Real.sqrt_nonneg nu]
      _ = volume.real A * nu := by rw [mul_pow, Real.sq_sqrt hmass0, Real.sq_sqrt hnu0.le]
  rw [div_le_iff₀ hnu0]
  simpa [mu, nu, A, Measure.real, mul_pow] using hsquare

theorem gaussian_matrix_small_ball_identity_holds : gaussian_matrix_small_ball_identity := by
  intro Ω _ _ m d M g theta hg hmeas hM htheta htheta1
  let L : Fin m → Ω → ℝ := fun i ω => lin (M i) g ω
  let Y : Ω → ℝ := fun ω => ∑ i, L i ω ^ 2
  let S : ℝ := ∑ i, ∑ j, M i j ^ 2
  have hLmeas : ∀ i, StronglyMeasurable (L i) := by
    intro i
    have hm := Finset.stronglyMeasurable_sum Finset.univ fun j _ =>
      (hmeas j).const_mul (M i j)
    convert hm using 1
    ext ω
    simp [L, lin]
  have hYmeas : StronglyMeasurable Y := by
    have hm := Finset.stronglyMeasurable_sum Finset.univ fun i _ => (hLmeas i).pow 2
    convert hm using 1
    ext ω
    simp [Y]
  have hL2 : ∀ i, MemLp (fun ω => L i ω ^ 2) 2 := by
    intro i
    have hm := hg.memLp_lin_mul_lin (M i) (M i)
    convert hm using 1
    ext ω
    simp [L, pow_two]
  have hY2 : MemLp Y 2 := memLp_finsetSum _ fun i _ => hL2 i
  have hY0 : ∀ ω, 0 ≤ Y ω := fun ω => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hmean_eq : (∫ ω, Y ω) = S := by
    unfold Y S
    rw [integral_finsetSum _ fun i _ => (hL2 i).integrable (by norm_num)]
    simp_rw [L, hg.integral_sq_lin]
    simp [pow_two]
  have hmean : 0 < ∫ ω, Y ω := hmean_eq.symm ▸ hM
  have hp := paley_zygmund_identity_holds Y theta hYmeas hY2 hY0 hmean htheta htheta1
  have hfourth : (∫ ω, Y ω ^ 2) ≤ 3 * S ^ 2 := by
    simpa [Y, L, S] using gaussian_matrix_fourth_identity_holds m d M g hg
  have hsecond : 0 < ∫ ω, Y ω ^ 2 := by
    rw [integral_pos_iff_support_of_nonneg (fun _ => sq_nonneg _) hY2.integrable_sq]
    have hsupp : Function.support (fun ω => Y ω ^ 2) = Function.support Y := by
      ext ω
      simp [Function.mem_support]
    rw [hsupp]
    exact (integral_pos_iff_support_of_nonneg hY0 (hY2.integrable (by norm_num))).mp hmean
  have hA : 0 ≤ (1 - theta) ^ 2 := sq_nonneg _
  rw [hmean_eq] at hp
  rw [div_le_iff₀ hsecond] at hp
  rw [div_le_iff₀ (by norm_num : (0 : ℝ) < 3)]
  simp only [Y, L, S] at hp ⊢
  nlinarith [sq_pos_of_pos hM]

end TensorEngine
