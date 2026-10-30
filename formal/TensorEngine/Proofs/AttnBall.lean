import TensorEngine.Generated.AttnBall
import TensorEngine.Proofs.AttnBall.Query
import TensorEngine.Proofs.AdamPositions.Linear
import TensorEngine.Proofs.Composition.Lemmas
import TensorEngine.Proofs.Positivity.Attention
import TensorEngine.Proofs.TrainedAttention.NormDet

namespace TensorEngine

open Ops
open MeasureTheory ProbabilityTheory AdamPositions

theorem attention_value_backward_energy_identity_holds : attention_value_backward_energy_identity := by
  intro T d q z u
  let K : ℝ := ((q : ℕ) : ℝ) + 1
  have hsum : ∑ j, causalSoftmaxRow q z j = 1 := causalSoftmaxRow_sum q z
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
    (fun j : Fin T => if j ≤ q then (1 : ℝ) else 0) (causalSoftmaxRow q z)
  have hKreal : (0 : ℝ) < K := by positivity
  have hones : ∑ j : Fin T, (if j ≤ q then (1 : ℝ) else 0) ^ 2 = K := by
    unfold K
    rw [← sum_ite_le_one q]
    refine Finset.sum_congr rfl fun j _ => ?_
    split_ifs <;> norm_num
  have hweighted : ∑ j : Fin T, (if j ≤ q then (1 : ℝ) else 0) * causalSoftmaxRow q z j = 1 := by
    refine (Finset.sum_congr rfl fun j _ => ?_).trans hsum
    split_ifs with hj
    · ring
    · rw [causalSoftmaxRow_masked q z j hj]
      ring
  rw [hones, hweighted, one_pow] at hcs
  simp_rw [attendBackV, sumFin_eq_sum, Fin.sum_univ_one]
  rw [Finset.sum_comm]
  have hfactor : (∑ c, ∑ j, (u c * causalSoftmaxRow q z j) ^ 2)
      = (∑ j, causalSoftmaxRow q z j ^ 2) * ∑ c, u c ^ 2 := by
    simp_rw [mul_pow]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [Finset.sum_mul]
    ring_nf
  rw [hfactor]
  have hp : 1 / K ≤ ∑ j, causalSoftmaxRow q z j ^ 2 := by
    rw [div_le_iff₀ hKreal]
    nlinarith
  have hu : 0 ≤ ∑ c, u c ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  simpa [K, div_eq_mul_inv, mul_comm] using mul_le_mul_of_nonneg_right hp hu

theorem attention_value_weight_gradient_identity_holds : attention_value_weight_gradient_identity := by
  intro T n d q z u a k D p δ xbar
  have hG : ∀ r i, Ops.linearWeightVjp k δ a r i = k * u r * xbar i := by
    intro r i
    simp only [linearWeightVjp, δ, xbar, attendBackV, attend, sumFin_eq_sum, Fin.sum_univ_one]
    rw [Finset.mul_sum, Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hlin : ∀ r, Ops.linear k D xbar r = Ops.attend p fun j => Ops.linear k D (a j) r := by
    intro r
    simp only [linear, dot, xbar, attend, sumFin_eq_sum]
    simp_rw [Finset.mul_sum, Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring
  refine ⟨hG, hlin, ?_, ?_⟩
  · simp_rw [hG]
    refine Finset.sum_congr rfl fun r _ => ?_
    simp only [linear, dot, sumFin_eq_sum]
    rw [Finset.sum_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  · intro r
    simp only [δ, p, attendBackV, sumFin_eq_sum, Fin.sum_univ_one]
    rw [← Finset.mul_sum, causalSoftmaxRow_sum, mul_one]

theorem attention_average_energy_identity_holds : attention_average_energy_identity := by
  intro T n q z y m c M xbar
  set p := causalSoftmaxRow q z with hp
  have hp0 : ∀ j, 0 ≤ p j := causalSoftmaxRow_nonneg q z
  have hp1 : ∑ j, p j = 1 := causalSoftmaxRow_sum q z
  have hx : ∀ i, xbar i = ∑ j, p j * y j i := fun i => by simp [xbar, attend, sumFin_eq_sum, p]
  -- the squared norm as a double sum of weighted inner products
  have hexp : ∑ i, xbar i ^ 2 = ∑ j, ∑ l, p j * p l * ∑ i, y j i * y l i := by
    simp_rw [hx, sq, Finset.sum_mul_sum, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun i _ => by ring
  constructor
  · intro hm hc hdiag hoff
    have hpt : ∀ j l, (if j = l then m * p j ^ 2 else -c * (p j * p l))
        ≤ p j * p l * ∑ i, y j i * y l i := by
      intro j l
      by_cases hj : j ≤ q
      · by_cases hl : l ≤ q
        · split_ifs with hjl
          · subst hjl
            have := hdiag j hj
            have : m * p j ^ 2 ≤ p j ^ 2 * ∑ i, y j i ^ 2 := by
              rw [mul_comm]; exact mul_le_mul_of_nonneg_left this (sq_nonneg _)
            simpa [sq] using this
          · have := hoff j l hj hl hjl
            have hpp : 0 ≤ p j * p l := mul_nonneg (hp0 j) (hp0 l)
            nlinarith
        · rw [show p l = 0 from causalSoftmaxRow_masked q z l hl]
          split_ifs with hjl
          · subst hjl; exact absurd hj hl
          · simp
      · rw [show p j = 0 from causalSoftmaxRow_masked q z j hj]
        split_ifs <;> simp
    have hsum := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) =>
      Finset.sum_le_sum fun l (_ : l ∈ Finset.univ) => hpt j l
    rw [← hexp] at hsum
    have hsplit : ∑ j, ∑ l, (if j = l then m * p j ^ 2 else -c * (p j * p l))
        = m * ∑ j, p j ^ 2 - c * (1 - ∑ j, p j ^ 2) := by
      have h1 : ∀ j, ∑ l, (if j = l then m * p j ^ 2 else -c * (p j * p l))
          = (m + c) * p j ^ 2 - c * p j * ∑ l, p l := by
        intro j
        have : ∀ l, (if j = l then m * p j ^ 2 else -c * (p j * p l))
            = (if j = l then (m + c) * p j ^ 2 else 0) - c * p j * p l := by
          intro l; split_ifs with h
          · subst h; ring
          · ring
        rw [Finset.sum_congr rfl fun l _ => this l, Finset.sum_sub_distrib, Finset.sum_ite_eq]
        simp only [Finset.mem_univ, ite_true, Finset.mul_sum]
      rw [Finset.sum_congr rfl fun j _ => h1 j]
      simp only [hp1, mul_one, Finset.sum_sub_distrib, ← Finset.mul_sum]
      ring
    rw [hsplit] at hsum
    have hK : (0 : ℝ) < ((q : ℕ) : ℝ) + 1 := by positivity
    have hspread : 1 / (((q : ℕ) : ℝ) + 1) ≤ ∑ j, p j ^ 2 := by
      have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
        (fun j : Fin T => if j ≤ q then (1 : ℝ) else 0) p
      have hones : ∑ j : Fin T, (if j ≤ q then (1 : ℝ) else 0) ^ 2 = ((q : ℕ) : ℝ) + 1 := by
        rw [← sum_ite_le_one q]
        exact Finset.sum_congr rfl fun j _ => by split_ifs <;> norm_num
      have hw : ∑ j : Fin T, (if j ≤ q then (1 : ℝ) else 0) * p j = 1 := by
        refine (Finset.sum_congr rfl fun j _ => ?_).trans hp1
        split_ifs with hj
        · ring
        · rw [show p j = 0 from causalSoftmaxRow_masked q z j hj]; ring
      rw [hones, hw, one_pow] at hcs
      rw [div_le_iff₀ hK]; nlinarith
    have hp2 : 0 ≤ ∑ j, p j ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have : (m + c) / (((q : ℕ) : ℝ) + 1) ≤ (m + c) * ∑ j, p j ^ 2 := by
      calc (m + c) / (((q : ℕ) : ℝ) + 1) = (m + c) * (1 / (((q : ℕ) : ℝ) + 1)) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left hspread (by linarith)
    nlinarith
  · intro hM
    have hj : ∀ i, xbar i ^ 2 ≤ ∑ j, p j * y j i ^ 2 := by
      intro i
      have hv := causalSoftmax_weighted_var q z (fun j => y j i)
      have h0 : 0 ≤ ∑ k, causalSoftmaxRow q z k * (y k i - ∑ j, y j i * causalSoftmaxRow q z j) ^ 2 :=
        Finset.sum_nonneg fun k _ => mul_nonneg (causalSoftmaxRow_nonneg q z k) (sq_nonneg _)
      have hxi : xbar i = ∑ j, y j i * causalSoftmaxRow q z j := by
        rw [hx]; exact Finset.sum_congr rfl fun j _ => by rw [hp]; ring
      rw [hv] at h0
      rw [hxi]
      have : ∑ k, causalSoftmaxRow q z k * y k i ^ 2 = ∑ j, p j * y j i ^ 2 := by rw [hp]
      linarith
    calc ∑ i, xbar i ^ 2 ≤ ∑ i, ∑ j, p j * y j i ^ 2 := Finset.sum_le_sum fun i _ => hj i
      _ = ∑ j, p j * ∑ i, y j i ^ 2 := by rw [Finset.sum_comm]; simp_rw [Finset.mul_sum]
      _ ≤ ∑ j, p j * M := Finset.sum_le_sum fun j _ => by
          by_cases hjq : j ≤ q
          · exact mul_le_mul_of_nonneg_left (hM j hjq) (hp0 j)
          · rw [show p j = 0 from causalSoftmaxRow_masked q z j hjq]; simp
      _ = M := by rw [← Finset.sum_mul, hp1, one_mul]

/-- `attention_average_energy`'s lower bound is attained: two orthonormal keys at equal scores (K = 2, m = 1, c = 0)
    give ||x_bar||^2 = 1/2 = m / K. -/
theorem attention_average_energy_sharp :
    ∑ i : Fin 2, (Ops.attend (Ops.causalSoftmaxRow (1 : Fin 2) fun _ => 0)
      fun j => if j = i then (1 : ℝ) else 0) ^ 2 = 1 / 2 := by
  simp only [attend, sumFin_eq_sum, causalSoftmaxRow_const, Fin.sum_univ_two]
  norm_num

theorem attention_single_key_zero_identity_holds : attention_single_key_zero_identity := by
  intro z a j
  have hp : causalSoftmaxRow (Fin.last 0) z 0 = 1 := by
    have h := causalSoftmaxRow_sum (Fin.last 0) z
    simpa using h
  have hj : j = 0 := Subsingleton.elim _ _
  subst j
  rw [causalSoftmaxBackRow, hp]
  rw [sumFin_eq_sum, Fin.sum_univ_one, hp]
  ring

theorem attention_one_dim_norm_vjp_zero_identity_holds : attention_one_dim_norm_vjp_zero_identity := by
  intro g dy x hx
  rw [rmsnormGainVjp, rmsnormVjp_apply, meanSquare_eq]
  simp only [Fin.sum_univ_one, Nat.cast_one, div_one, add_zero]
  have hs : Real.sqrt (x 0 ^ 2) = |x 0| := Real.sqrt_sq_eq_abs _
  rw [hs]
  have ha : |x 0| ≠ 0 := abs_ne_zero.mpr hx
  field_simp
  ring_nf
  rw [sq_abs]
  ring

theorem attention_nonuniform_gain_projection_counterexample_identity_holds :
    attention_nonuniform_gain_projection_counterexample_identity := by
  unfold attention_nonuniform_gain_projection_counterexample_identity
  dsimp
  constructor
  · intro i
    fin_cases i <;>
      norm_num [rmsnormGainVjp, rmsnormVjp_apply, meanSquare_eq, dot, sumFin_eq_sum,
        Fin.sum_univ_two]
  · norm_num [dot, sumFin_eq_sum, Fin.sum_univ_two]

theorem attention_scalar_gain_norm_vjp_identity_holds :
    attention_scalar_gain_norm_vjp_identity := by
  intro d gamma y q hd hq i
  have hdR : (0 : ℝ) < d := by exact_mod_cast hd
  have hsum : 0 < ∑ j, q j ^ 2 := by
    rw [Finset.sum_pos_iff_of_nonneg (fun _ _ ↦ sq_nonneg _)]
    obtain ⟨j, hj⟩ := hq
    exact ⟨j, Finset.mem_univ _, sq_pos_of_ne_zero hj⟩
  have hms : 0 < meanSquare d q := by
    rw [meanSquare_eq]
    positivity
  have hr : Real.sqrt (meanSquare d q) ≠ 0 := ne_of_gt (Real.sqrt_pos.2 hms)
  have hdot : dot d q q = (d : ℝ) * meanSquare d q := by
    rw [dot, meanSquare_eq, sumFin_eq_sum]
    field_simp
  rw [rmsnormGainVjp, rmsnormVjp_apply]
  simp only [add_zero]
  rw [hdot]
  have hrsq : Real.sqrt (meanSquare d q) ^ 2 = meanSquare d q := Real.sq_sqrt hms.le
  have hrcube : Real.sqrt (meanSquare d q) ^ 3 =
      Real.sqrt (meanSquare d q) * meanSquare d q := by
    rw [pow_succ, hrsq]
    ring
  simp only [dot, sumFin_eq_sum]
  rw [show (∑ j, y j * gamma * q j) = gamma * ∑ j, y j * q j by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    ring]
  rw [hrcube]
  field_simp <;> ring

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

theorem gaussian_norm_moments_identity_holds : gaussian_norm_moments_identity := by
  intro Ω _ _ d g hg
  constructor
  · rw [integral_finsetSum _ fun i _ => (hg.memLp i).integrable_sq]
    simp_rw [StepConstants.std_sq_integral hg]
    simp
  · exact StepConstants.sum_sq_sq hg

theorem paley_zygmund_finite_identity_holds : paley_zygmund_finite_identity := by
  intro n h y theta mu nu hy hmass hmu hnu hmu0 hnu0 htheta htheta1
  let A : Finset (Fin n) := Finset.univ.filter fun i => theta * mu ≤ y i
  have hsplit : mu ≤ theta * mu + (∑ i ∈ A, h i ^ 2 * y i) := by
    calc
      mu = ∑ i, h i ^ 2 * y i := hmu
      _ ≤ ∑ i, h i ^ 2 * (theta * mu + if i ∈ A then y i else 0) := by
        gcongr with i
        by_cases hi : i ∈ A
        · simp [hi, mul_nonneg htheta hmu0.le]
        · simp only [hi, ↓reduceIte, add_zero]
          have hi' : ¬theta * mu ≤ y i := by simpa [A] using hi
          exact le_of_lt (lt_of_not_ge hi')
      _ = theta * mu + ∑ i ∈ A, h i ^ 2 * y i := by
        simp_rw [mul_add]
        rw [Finset.sum_add_distrib, ← Finset.sum_mul, hmass]
        simp only [one_mul]
        congr 1
        rw [Finset.sum_filter]
        simp [A]
  have htail : (1 - theta) * mu ≤ (∑ i ∈ A, h i ^ 2 * y i) := by linarith
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq A h (fun i => h i * y i)
  have hsecond : (∑ i ∈ A, (h i * y i) ^ 2) ≤ nu := by
    rw [hnu]
    calc
      ∑ i ∈ A, (h i * y i) ^ 2 = ∑ i ∈ A, h i ^ 2 * y i ^ 2 := by
        apply Finset.sum_congr rfl
        intro i _
        ring
      _ ≤ ∑ i, h i ^ 2 * y i ^ 2 :=
        Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) fun _ _ _ => by positivity
  have htail0 : 0 ≤ (1 - theta) * mu := mul_nonneg (sub_nonneg.mpr htheta1.le) hmu0.le
  have hsquare : ((1 - theta) * mu) ^ 2 ≤ (∑ i ∈ A, h i ^ 2) * nu := by
    calc
      ((1 - theta) * mu) ^ 2 ≤ (∑ i ∈ A, h i ^ 2 * y i) ^ 2 := by
        have hrhs : 0 ≤ ∑ i ∈ A, h i ^ 2 * y i :=
          Finset.sum_nonneg fun i _ => mul_nonneg (sq_nonneg _) (hy i)
        nlinarith
      _ ≤ (∑ i ∈ A, h i ^ 2) * ∑ i ∈ A, (h i * y i) ^ 2 := by
        convert hcs using 1 <;> ring
      _ ≤ (∑ i ∈ A, h i ^ 2) * nu :=
        mul_le_mul_of_nonneg_left hsecond (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  rw [div_le_iff₀ hnu0]
  simpa [A, mul_pow] using hsquare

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
        by_cases hω : ω ∈ A <;> simp [hω, Real.rpow_two]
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

theorem gaussian_norm_small_ball_identity_holds : gaussian_norm_small_ball_identity := by
  intro Ω _ _ d g theta hg hmeas hd htheta htheta1
  let Y : Ω → ℝ := fun ω => ∑ i, g i ω ^ 2
  have hYmeas : StronglyMeasurable Y := by
    have hm := Finset.stronglyMeasurable_sum Finset.univ
      (fun i _ => (hmeas i).pow 2)
    convert hm using 1
    ext ω
    simp [Y]
  have hY2 : MemLp Y 2 := by
    apply memLp_finsetSum
    intro i _
    have h4 := StepConstants.memLp_four hg i
    have hm := h4.mul (p := (4 : ENNReal)) (q := (4 : ENNReal))
      (r := (2 : ENNReal)) h4
    convert hm using 1
    ext ω
    simp [pow_two]
  have hY0 : ∀ ω, 0 ≤ Y ω := fun ω => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hmom := gaussian_norm_moments_identity_holds d g hg
  have hmean : 0 < ∫ ω, Y ω := by rw [hmom.1]; exact_mod_cast hd
  have hp := paley_zygmund_identity_holds Y theta hYmeas hY2 hY0 hmean htheta htheta1
  rw [hmom.1, hmom.2] at hp
  have hdreal : (0 : ℝ) < d := by exact_mod_cast hd
  have hden : (0 : ℝ) < d * (d + 2) := mul_pos hdreal (by positivity)
  rw [div_le_iff₀ hden] at hp
  rw [div_le_iff₀ (by positivity : (0 : ℝ) < d + 2)]
  simp only [Y] at hp
  nlinarith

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
    simp [L, pow_two, mul_comm]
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

theorem conditional_gaussian_matrix_small_ball_identity_holds :
    conditional_gaussian_matrix_small_ball_identity := by
  intro Omega1 Omega2 _ _ _ _ m d M g E theta hMmeas hg hgmeas hE hpositive htheta htheta1
  let S : Set (Omega1 × Omega2) := {w | w.1 ∈ E ∧
    theta * (∑ i, ∑ j, M w.1 i j ^ 2) ≤ ∑ i, (lin (M w.1 i) g w.2) ^ 2}
  have hMij : ∀ i j, Measurable (fun w : Omega1 × Omega2 => M w.1 i j) := fun i j =>
    (hMmeas i j).measurable.comp measurable_fst
  have hgj : ∀ j, Measurable (fun w : Omega1 × Omega2 => g j w.2) := fun j =>
    (hgmeas j).measurable.comp measurable_snd
  have hS : MeasurableSet S := by
    apply (hE.preimage measurable_fst).inter
    exact measurableSet_le
      (measurable_const.mul (Finset.measurable_sum _ fun i _ =>
        Finset.measurable_sum _ fun j _ => (hMij i j).pow_const 2))
      (Finset.measurable_sum _ fun i _ =>
        (Finset.measurable_sum _ fun j _ => (hMij i j).mul (hgj j)).pow_const 2)
  rw [show ((volume : Measure Omega1).prod (volume : Measure Omega2)) S =
      ∫⁻ w, (volume : Measure Omega2) (Prod.mk w ⁻¹' S) ∂(volume : Measure Omega1) by
        exact Measure.prod_apply hS]
  let c : ENNReal := ENNReal.ofReal ((1 - theta) ^ 2 / 3)
  have hsection : ∀ w ∈ E, c ≤ (volume : Measure Omega2) (Prod.mk w ⁻¹' S) := by
    intro w hw
    have hp := gaussian_matrix_small_ball_identity_holds m d (M w) g theta hg hgmeas
      (hpositive w hw) htheta htheta1
    rw [ENNReal.ofReal_le_iff_le_toReal (by finiteness)]
    simpa [c, S, hw] using hp
  calc
    c * volume E = ∫⁻ w, E.indicator (fun _ => c) w ∂(volume : Measure Omega1) := by
      rw [lintegral_indicator hE]
      simp [mul_comm]
    _ ≤ ∫⁻ w, (volume : Measure Omega2) (Prod.mk w ⁻¹' S) ∂(volume : Measure Omega1) := by
      apply lintegral_mono
      intro w
      by_cases hw : w ∈ E
      · simpa [Set.indicator_of_mem hw] using hsection w hw
      · simp [Set.indicator_of_notMem hw]

theorem attention_score_bound_identity_holds : attention_score_bound_identity := by
  intro d q k gq gk eps f ghi hd heps hf hghi hgq hgk
  let qh := rmsnormGain eps gq q
  let kh := rmsnormGain eps gk k
  have hqms := Rules.TrainedAttn.ms_rmsnormGain_le d eps heps gq q ghi hgq
  have hkms := Rules.TrainedAttn.ms_rmsnormGain_le d eps heps gk k ghi hgk
  have hq : ∑ i, qh i ^ 2 ≤ d * ghi ^ 2 := by
    simpa [qh, meanSquare_eq, pow_two, sumFin_eq_sum] using (div_le_iff₀' (by exact_mod_cast hd : (0 : ℝ) < d)).mp hqms
  have hk : ∑ i, kh i ^ 2 ≤ d * ghi ^ 2 := by
    simpa [kh, meanSquare_eq, pow_two, sumFin_eq_sum] using (div_le_iff₀' (by exact_mod_cast hd : (0 : ℝ) < d)).mp hkms
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ qh kh
  have hsquare : (f * ∑ i, qh i * kh i) ^ 2 ≤ (f * d * ghi ^ 2) ^ 2 := by
    have hq0 : 0 ≤ ∑ i, qh i ^ 2 := Finset.sum_nonneg fun _ _ ↦ sq_nonneg _
    have hk0 : 0 ≤ ∑ i, kh i ^ 2 := Finset.sum_nonneg fun _ _ ↦ sq_nonneg _
    have hdg : 0 ≤ (d : ℝ) * ghi ^ 2 := mul_nonneg (by positivity) (sq_nonneg _)
    have hab : (∑ i, qh i ^ 2) * (∑ i, kh i ^ 2) ≤ (d * ghi ^ 2) ^ 2 :=
      mul_le_mul hq hk hk0 hdg |>.trans_eq (by ring)
    nlinarith [mul_nonneg (sq_nonneg f) (sub_nonneg.mpr hab)]
  simp only [contract, dot, sumFin_eq_sum, qh, kh]
  rw [mul_comm]
  apply abs_le_of_sq_le_sq hsquare
  positivity

theorem attention_query_conditional_trace_identity_holds :
    attention_query_conditional_trace_identity := by
  intro T d q z v B f sigma gamma rho hrho hB
  let m : ℝ := Real.exp (-2 * B) / (((q : ℕ) : ℝ) + 1)
  have hm : 0 ≤ m := by positivity
  have hmin : ∀ j : Fin T, j ≤ q → m ≤ causalSoftmaxRow q z j := by
    intro j hj
    simpa [m] using Positivity.softmax_entry_lower q z B hB j hj
  have hc : ∀ c : Fin d,
      m ^ 2 * ∑ j, (if j ≤ q then
        (v j c - (∑ i, if i ≤ q then v i c else 0) / (((q : ℕ) : ℝ) + 1)) ^ 2 else 0) ≤
        ∑ l, causalSoftmaxBackRow q z (fun j ↦ v j c) l ^ 2 := by
    intro c
    exact causalSoftmaxBackRow_sq_ge q z (fun j ↦ v j c) m hm hmin
  have hsum : m ^ 2 * (∑ c, ∑ j, if j ≤ q then
        (v j c - (∑ i, if i ≤ q then v i c else 0) / (((q : ℕ) : ℝ) + 1)) ^ 2 else 0) ≤
      ∑ c, ∑ l, causalSoftmaxBackRow q z (fun j ↦ v j c) l ^ 2 := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun c _ ↦ hc c
  have hscale : 0 ≤ (gamma / rho * f) ^ 2 * sigma ^ 2 := mul_nonneg (sq_nonneg _) (sq_nonneg _)
  calc
    (gamma / rho) ^ 2 * f ^ 2 * sigma ^ 2 *
          (Real.exp (-2 * B) / (((q : ℕ) : ℝ) + 1)) ^ 2 *
          (∑ c, ∑ j, if j ≤ q then
            (v j c - (∑ i, if i ≤ q then v i c else 0) / (((q : ℕ) : ℝ) + 1)) ^ 2 else 0)
        = ((gamma / rho * f) ^ 2 * sigma ^ 2) *
          (m ^ 2 * ∑ c, ∑ j, if j ≤ q then
            (v j c - (∑ i, if i ≤ q then v i c else 0) / (((q : ℕ) : ℝ) + 1)) ^ 2 else 0) := by
            simp only [m]
            ring
    _ ≤ ((gamma / rho * f) ^ 2 * sigma ^ 2) *
          (∑ c, ∑ l, causalSoftmaxBackRow q z (fun j ↦ v j c) l ^ 2) :=
      mul_le_mul_of_nonneg_left hsum hscale
    _ = _ := by ring


theorem attention_query_spread_identity_holds : attention_query_spread_identity := by
  intro K d v hK
  rw [AttnQuery.spread_decomp v hK]
  exact ⟨rfl, sub_le_self _ (div_nonneg (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _) (by positivity))⟩

theorem gaussian_rms_direction_moment_identity_holds :
    gaussian_rms_direction_moment_identity := by
  intro d v gamma hd hv c c'
  let μ := Measure.pi fun _ : Fin d ↦ gaussianReal 0 v
  let y : (Fin d → ℝ) → Fin d → ℝ := rmsnormGain 0 (fun _ ↦ gamma)
  have hiso := rms_gaussian_row_isotropy v 0 gamma c c'
  have hymeas : ∀ i, Measurable (fun z => y z i) := by
    intro i
    have hm := measurable_rmsnormGain d 0 gamma
    exact (measurable_pi_apply i).comp hm
  have hyint : ∀ i, Integrable (fun z => y z i ^ 2) μ := by
    intro i
    have hbound : ∀ z, |y z i ^ 2| ≤ d * gamma ^ 2 := by
      intro z
      rw [abs_of_nonneg (sq_nonneg _)]
      exact rmsnormGain_sq_le d 0 gamma (by positivity) z i
    exact Integrable.mono' (integrable_const (d * gamma ^ 2))
      ((hymeas i).pow_const 2).aestronglyMeasurable (ae_of_all _ hbound)
  have htrace : (∑ i, ∫ z, y z i ^ 2 ∂μ) = d * gamma ^ 2 := by
    rw [← integral_finsetSum _ fun i _ ↦ hyint i]
    calc
      (∫ z, ∑ i, y z i ^ 2 ∂μ) = ∫ _z, (d : ℝ) * gamma ^ 2 ∂μ := by
        apply integral_congr_ae
        have hnull : μ {z | z = 0} = 0 := by
          rw [show {z : Fin d → ℝ | z = 0} = ({0} : Set (Fin d → ℝ)) by ext z; simp]
          rw [Measure.pi_singleton]
          have hv0 : v ≠ 0 := ne_of_gt hv
          have hn : (gaussianReal 0 v) {0} = 0 :=
            @measure_singleton _ _ _ (nullSingletonClass_gaussianReal hv0) 0
          simp [hn, hd.ne']
        have hae : ∀ᵐ z ∂μ, z ≠ 0 := by
          rw [ae_iff]
          simpa only [not_ne_iff] using hnull
        filter_upwards [hae] with z hz
        have hz' : ∑ i, z i ^ 2 ≠ 0 := by
          intro hs
          have hall : ∀ i, z i = 0 := by
            intro i
            have hi : z i ^ 2 = 0 := by
              exact (Finset.sum_eq_zero_iff_of_nonneg (fun j _ ↦ sq_nonneg (z j))).mp hs i
                (Finset.mem_univ _)
            exact sq_eq_zero_iff.mp hi
          exact hz (funext hall)
        simp only [y, rmsnormGain_apply, add_zero]
        have hms : meanSquare d z = (∑ i, z i ^ 2) / d := by
          rw [meanSquare_eq]
        have hms0 : 0 < meanSquare d z := by rw [hms]; positivity
        rw [show (∑ i, (z i / Real.sqrt (meanSquare d z) * gamma) ^ 2) =
            gamma ^ 2 / meanSquare d z * ∑ i, z i ^ 2 by
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro i _
          have hs : Real.sqrt (meanSquare d z) ≠ 0 := ne_of_gt (Real.sqrt_pos.2 hms0)
          field_simp [hs]
          rw [Real.sq_sqrt hms0.le]
          ring]
        rw [hms]
        field_simp
      _ = _ := by simp
  have hiso' : (∫ z, y z c * y z c' ∂μ) =
      if c = c' then (∑ i, ∫ z, y z i ^ 2 ∂μ) / d else 0 := by
    simpa [y, μ] using hiso
  rw [hiso']
  split_ifs with hcc
  · rw [htrace]
    have hdR : (d : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hd)
    field_simp
  · rfl

theorem attention_reverse_markov_identity_holds : attention_reverse_markov_identity := by
  intro n h X M mu alpha hmass hX0 hXM hmean hmu halpha halpha1 hden
  let A : Finset (Fin n) := Finset.univ.filter fun i => alpha * mu ≤ X i
  have hbound : ∑ i, h i ^ 2 * X i ≤
      alpha * mu + (M - alpha * mu) * ∑ i ∈ A, h i ^ 2 := by
    calc
      _ ≤ ∑ i, h i ^ 2 * (alpha * mu + if i ∈ A then M - alpha * mu else 0) := by
        gcongr with i
        have hh : 0 ≤ h i ^ 2 := sq_nonneg _
        by_cases hi : i ∈ A
        · simp only [hi, if_true]
          linarith [hXM i]
        · simp only [hi, if_false, add_zero]
          have hi' : ¬ alpha * mu ≤ X i := by simpa [A] using hi
          exact le_of_lt (lt_of_not_ge hi')
      _ = _ := by
        simp_rw [mul_add]
        rw [Finset.sum_add_distrib, ← Finset.sum_mul, hmass, one_mul]
        congr 1
        rw [Finset.sum_filter]
        simp [A, Finset.mul_sum, mul_comm]
  have hprod : (1 - alpha) * mu ≤ (M - alpha * mu) * ∑ i ∈ A, h i ^ 2 := by
    linarith
  rw [div_le_iff₀ (by linarith)]
  simpa [A, mul_comm] using hprod

theorem attention_spread_radius_event_identity_holds :
    attention_spread_radius_event_identity := by
  intro Omega _ _ S rho2 M mu s alpha R hSm hrm hSi hri hS0 hSM hr0 hSE hrE
    hmu ha ha1 hden hR
  let A : Set Omega := {w | alpha * mu ≤ S w}
  let D : Set Omega := {w | R ^ 2 < rho2 w}
  have hA : MeasurableSet A := measurableSet_le measurable_const hSm.measurable
  have hD : MeasurableSet D := measurableSet_lt measurable_const hrm.measurable
  have hMc : 0 < M - alpha * mu := by linarith
  have hcomp0 : ∀ w, 0 ≤ M - S w := fun w => sub_nonneg.mpr (hSM w)
  have hcompI : Integrable (fun w => M - S w) := (integrable_const M).sub hSi
  have hmarkS := mul_meas_ge_le_integral_of_nonneg
    (ae_of_all _ hcomp0) hcompI (M - alpha * mu)
  have hAc : Aᶜ = {w | M - alpha * mu < M - S w} := by
    ext w
    constructor
    · intro hw
      have hw' : ¬ alpha * mu ≤ S w := hw
      exact sub_lt_sub_left (lt_of_not_ge hw') M
    · intro hw hAw
      exact (not_lt_of_ge (sub_le_sub_left hAw M)) hw
  have hAcsub : {w | M - alpha * mu < M - S w} ⊆
      {w | M - alpha * mu ≤ M - S w} := by
    intro w hw
    show M - alpha * mu ≤ M - S w
    exact hw.le
  have hAcbound : volume.real Aᶜ ≤ (M - mu) / (M - alpha * mu) := by
    rw [hAc]
    calc
      volume.real {w | M - alpha * mu < M - S w} ≤
          volume.real {w | M - alpha * mu ≤ M - S w} := by
            exact ENNReal.toReal_mono (measure_ne_top _ _) (measure_mono hAcsub)
      _ ≤ (∫ w, M - S w) / (M - alpha * mu) := by
        rw [le_div_iff₀ hMc, mul_comm]
        exact_mod_cast hmarkS
      _ = _ := by
        rw [integral_sub (integrable_const M) hSi, integral_const, hSE]
        simp [Measure.real]
  have hAbound : (1 - alpha) * mu / (M - alpha * mu) ≤ volume.real A := by
    have hsum : volume.real A + volume.real Aᶜ = 1 := by
      rw [Measure.real, Measure.real, ← ENNReal.toReal_add (measure_ne_top _ _) (measure_ne_top _ _),
        measure_add_measure_compl hA]
      simp
    have hc := (le_div_iff₀ hMc).mp hAcbound
    rw [div_le_iff₀ hMc]
    nlinarith
  have hR2 : 0 < R ^ 2 := sq_pos_of_pos hR
  have hmarkR := mul_meas_ge_le_integral_of_nonneg (ae_of_all _ hr0) hri (R ^ 2)
  have hDsub : D ⊆ {w | R ^ 2 ≤ rho2 w} := by
    intro w hw
    show R ^ 2 ≤ rho2 w
    exact hw.le
  have hDbound : volume.real D ≤ s ^ 2 / R ^ 2 := by
    calc
      volume.real D ≤ volume.real {w | R ^ 2 ≤ rho2 w} := by
        exact ENNReal.toReal_mono (measure_ne_top _ _) (measure_mono hDsub)
      _ ≤ (∫ w, rho2 w) / R ^ 2 := by
        rw [le_div_iff₀ hR2, mul_comm]
        exact_mod_cast hmarkR
      _ = _ := by rw [hrE]
  let G : Set Omega := {w | alpha * mu ≤ S w ∧ rho2 w ≤ R ^ 2}
  have hAD : volume.real A ≤ volume.real G + volume.real D := by
    have hsub : A ⊆ G ∪ D := by
      intro w hw
      by_cases hd : rho2 w ≤ R ^ 2
      · exact Or.inl ⟨hw, hd⟩
      · exact Or.inr (lt_of_not_ge hd)
    calc
      volume.real A ≤ volume.real (G ∪ D) := ENNReal.toReal_mono (measure_ne_top _ _) (measure_mono hsub)
      _ ≤ volume.real G + volume.real D := by
        rw [Measure.real, Measure.real, Measure.real,
          ← ENNReal.toReal_add (measure_ne_top _ _) (measure_ne_top _ _)]
        exact ENNReal.toReal_mono (by finiteness) (measure_union_le G D)
  change _ ≤ volume.real G
  linarith

theorem conditional_event_small_ball_identity_holds :
    conditional_event_small_ball_identity := by
  intro OmegaQ OmegaA _ _ _ _ out Knoise d K M g E B f sigma glo s theta R
    hMmeas hg hgmeas hE hd hK hf hsigma hglo hs hR htheta htheta1
  dsimp
  intro hroute hEprob hML
  let beta : ℝ := ((K - 1 : ℕ) : ℝ) * ((d - 1 : ℕ) : ℝ) /
    (2 * K * d - ((K - 1 : ℕ) : ℝ) * ((d - 1 : ℕ) : ℝ))
  let L : ℝ := f ^ 2 * sigma ^ 2 * (Real.exp (-2 * B) / K) ^ 2 * glo ^ 4 *
    ((K - 1 : ℕ) : ℝ) * ((d - 1 : ℕ) : ℝ) / (2 * R ^ 2)
  have hL : 0 < L := by
    simp only [L]
    have hd1 : 0 < ((d - 1 : ℕ) : ℝ) := by exact_mod_cast (show 0 < d - 1 by omega)
    have hK1 : 0 < ((K - 1 : ℕ) : ℝ) := by exact_mod_cast (show 0 < K - 1 by omega)
    have hKr : (0 : ℝ) < K := by exact_mod_cast (show 0 < K by omega)
    positivity
  let S : Set (OmegaQ × OmegaA) := {w | w.1 ∈ E ∧
    theta * (∑ i, ∑ j, M w.1 i j ^ 2) ≤ ∑ i, (lin (M w.1 i) g w.2) ^ 2}
  let F : Set (OmegaQ × OmegaA) :=
    {w | theta * L ≤ ∑ i, (lin (M w.1 i) g w.2) ^ 2}
  have hconditional := conditional_gaussian_matrix_small_ball_identity_holds
    out Knoise M g E theta hMmeas hg hgmeas hE
    (fun w hw ↦ lt_of_lt_of_le hL (hML w hw)) htheta.le htheta1
  have hsubset : S ⊆ F := by
    intro w hw
    exact le_trans (mul_le_mul_of_nonneg_left (hML w.1 hw.1) htheta.le) hw.2
  have hmass : ((volume : Measure OmegaQ).prod (volume : Measure OmegaA)) S ≤
      ((volume : Measure OmegaQ).prod (volume : Measure OmegaA)) F :=
    measure_mono hsubset
  have hdiff : 0 ≤ beta - s ^ 2 / R ^ 2 := by simpa [beta] using hroute.le
  calc
    ENNReal.ofReal ((1 - theta) ^ 2 / 3 * (beta - s ^ 2 / R ^ 2)) =
        ENNReal.ofReal ((1 - theta) ^ 2 / 3) * ENNReal.ofReal (beta - s ^ 2 / R ^ 2) := by
          rw [ENNReal.ofReal_mul (by positivity : 0 ≤ (1 - theta) ^ 2 / 3)]
    _ ≤ ENNReal.ofReal ((1 - theta) ^ 2 / 3) * volume E := by gcongr
    _ ≤ ((volume : Measure OmegaQ).prod (volume : Measure OmegaA)) S := by
      simpa [S] using hconditional
    _ ≤ ((volume : Measure OmegaQ).prod (volume : Measure OmegaA)) F := hmass
    _ = _ := by rfl

theorem attention_query_backward_energy_identity_holds : attention_query_backward_energy_identity :=
  fun K d vq vk eps f sigma gq gk g hg hgm hd hvq heps =>
    AttnQuery.query_backward_energy K d vq vk eps f sigma gq gk g hg hgm hd hvq heps

/-- For a fixed matrix M and standard Gaussian g, E[a |Mg|] >= (3/32) a |M|_F (Paley-Zygmund at θ = 1/4,
    `gaussian_matrix_small_ball`). -/
theorem lintegral_norm_lin_lower {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {d T : ℕ} {g : Fin T → Ω → ℝ} (hg : StdNoise g) (hgm : ∀ j, Measurable (g j)) (M : Fin d → Fin T → ℝ)
    (a : ℝ) (ha : 0 ≤ a) :
    ENNReal.ofReal (3 / 32 * a * Real.sqrt (∑ c, ∑ l, M c l ^ 2))
      ≤ ∫⁻ ω, ENNReal.ofReal (a * Real.sqrt (∑ c, (∑ l, M c l * g l ω) ^ 2)) := by
  set F := ∑ c, ∑ l, M c l ^ 2
  have hF0 : 0 ≤ F := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  rcases hF0.lt_or_eq with hF | hF
  swap
  · rw [← hF]
    simp
  set A : Set Ω := {ω | 1 / 4 * F ≤ ∑ c, (lin (M c) g ω) ^ 2}
  have hA : MeasurableSet A := measurableSet_le measurable_const
    (Finset.measurable_sum _ fun c _ => (Finset.measurable_sum _ fun l _ =>
      measurable_const.mul (hgm l)).pow_const 2)
  have hP : ENNReal.ofReal (3 / 16) ≤ volume A := by
    have h := gaussian_matrix_small_ball_identity_holds d T M g (1 / 4) hg
      (fun j => (hgm j).stronglyMeasurable) hF (by norm_num) (by norm_num)
    rw [ENNReal.ofReal_le_iff_le_toReal (measure_ne_top _ _)]
    norm_num at h ⊢
    simpa [A] using h
  calc ENNReal.ofReal (3 / 32 * a * Real.sqrt F)
      = ENNReal.ofReal (a * (Real.sqrt F / 2)) * ENNReal.ofReal (3 / 16) := by
        rw [← ENNReal.ofReal_mul (by positivity)]
        ring_nf
    _ ≤ ENNReal.ofReal (a * (Real.sqrt F / 2)) * volume A := by gcongr
    _ = ∫⁻ ω, A.indicator (fun _ => ENNReal.ofReal (a * (Real.sqrt F / 2))) ω := by
        rw [lintegral_indicator_const hA]
    _ ≤ _ := by
        refine lintegral_mono fun ω => ?_
        by_cases hω : ω ∈ A
        · rw [Set.indicator_of_mem hω]
          refine ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left ?_ ha)
          have hω' : 1 / 4 * F ≤ ∑ c, (∑ l, M c l * g l ω) ^ 2 := hω
          calc Real.sqrt F / 2 = Real.sqrt (1 / 4 * F) := by
                rw [Real.sqrt_mul (by norm_num), show Real.sqrt (1 / 4 : ℝ) = 1 / 2 by
                  rw [show (1 / 4 : ℝ) = (1 / 2) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]]
                ring
            _ ≤ _ := Real.sqrt_le_sqrt hω'
        · rw [Set.indicator_of_notMem hω]
          exact bot_le

open AttnQuery in
theorem attention_query_backward_abs_identity_holds : attention_query_backward_abs_identity := by
  intro Ω _ _ K d vq vk eps f sigma γq γk g hg hgm hd hvq heps
  set μQ := Measure.pi fun _ : Fin d => gaussianReal 0 vq
  set μK := keyLaw d (K + 1) vk
  set mk := (∑ c, ∫ x, Ops.rmsnormGain eps (fun _ => γk) x c ^ 2
    ∂(Measure.pi fun _ : Fin d => gaussianReal 0 vk)) / d
  set m := Real.exp (-(2 * (|f| * d * |γq| * |γk|))) / ((K : ℝ) + 1)
  set Smax := ((K + 1 : ℕ) : ℝ) * (d * γk ^ 2)
  set G := fun w : (Fin d → ℝ) × ((Fin (K + 1) → Fin d → ℝ) × Ω) =>
    ENNReal.ofReal (|γq| / Real.sqrt (meanSquare d w.1 + eps) *
      Real.sqrt (∑ c, (∑ l, lastRowMatrix eps f sigma γq γk w.1 w.2.1 c l * g l w.2.2) ^ 2))
  have hdR : (0 : ℝ) < d := by exact_mod_cast hd
  have hmk : 0 ≤ mk := div_nonneg (Finset.sum_nonneg fun c _ => integral_nonneg fun x => sq_nonneg _) hdR.le
  have hm : 0 ≤ m := by positivity
  -- pointwise: Σ|δ_c| >= |δ| >= |γq|/sqrt(ms+eps) |P⊥y|
  have hpt : ∀ w, G w ≤ ENNReal.ofReal (∑ c, |Ops.rmsnormGainVjp eps (fun _ => γq)
      (Ops.contractBackA f (fun _ : Fin 1 => Ops.causalSoftmaxBackRow (Fin.last K)
          (scores eps f γq γk w.1 w.2.1) (fun j => sigma * g j w.2.2))
        (fun j => Ops.rmsnormGain eps (fun _ => γk) (w.2.1 j)) 0) w.1 c|) := by
    intro w
    refine ENNReal.ofReal_le_ofReal ?_
    have h := tangent_energy_le eps f sigma γq γk heps w.1 w.2.1 fun j => g j w.2.2
    set δ := Ops.rmsnormGainVjp eps (fun _ => γq)
      (Ops.contractBackA f (fun _ : Fin 1 => Ops.causalSoftmaxBackRow (Fin.last K)
          (scores eps f γq γk w.1 w.2.1) (fun j => sigma * g j w.2.2))
        (fun j => Ops.rmsnormGain eps (fun _ => γk) (w.2.1 j)) 0) w.1
    have hr : 0 ≤ meanSquare d w.1 + eps := add_nonneg (meanSquare_nonneg d w.1) heps
    have hl1 : Real.sqrt (∑ c, δ c ^ 2) ≤ ∑ c, |δ c| := by
      rw [Real.sqrt_le_left (Finset.sum_nonneg fun _ _ => abs_nonneg _)]
      simpa [sq_abs] using Finset.sum_sq_le_sq_sum_of_nonneg (s := Finset.univ) (f := fun c => |δ c|)
        (fun _ _ => abs_nonneg _)
    refine le_trans ?_ hl1
    rw [show |γq| / Real.sqrt (meanSquare d w.1 + eps) = Real.sqrt (γq ^ 2 / (meanSquare d w.1 + eps)) by
      rw [Real.sqrt_div' _ hr, Real.sqrt_sq_eq_abs], ← Real.sqrt_mul
        (div_nonneg (sq_nonneg _) hr)]
    exact Real.sqrt_le_sqrt h
  have hMm : ∀ c l, Measurable fun w : (Fin d → ℝ) × ((Fin (K + 1) → Fin d → ℝ) × Ω) =>
      lastRowMatrix eps f sigma γq γk w.1 w.2.1 c l := fun c l =>
    measurable_lastRowMatrix eps f sigma γq γk
      (q := fun w : (Fin d → ℝ) × ((Fin (K + 1) → Fin d → ℝ) × Ω) => w.1) (k := fun w => w.2.1)
      (fun i => (measurable_pi_apply i).comp measurable_fst) (fun j i => by fun_prop) c l
  have hGm : Measurable G := by
    refine ENNReal.measurable_ofReal.comp (Measurable.mul ?_ (Finset.measurable_sum _ fun c _ =>
      (Finset.measurable_sum _ fun l _ => (hMm c l).mul ((hgm l).comp
        (measurable_snd.comp measurable_snd))).pow_const 2).sqrt)
    have hms : Measurable fun w : (Fin d → ℝ) × ((Fin (K + 1) → Fin d → ℝ) × Ω) => meanSquare d w.1 := by
      simp only [meanSquare_eq]
      exact (Finset.measurable_sum _ fun i _ => ((measurable_pi_apply i).comp measurable_fst).pow_const 2).div_const _
    exact measurable_const.div (hms.add_const eps).sqrt
  -- innermost (g), then the trace bound
  have hinner : ∀ q k, ENNReal.ofReal (3 / 32 * (|γq| / Real.sqrt (meanSquare d q + eps)) * (|sigma * f| * m) *
      (∑ c, ∑ j, (keyPerp eps γk q (k j) c - (∑ i, keyPerp eps γk q (k i) c) / ((K + 1 : ℕ) : ℝ)) ^ 2)
        / Real.sqrt Smax) ≤ ∫⁻ ω, G (q, (k, ω)) := by
    intro q k
    have ha : 0 ≤ |γq| / Real.sqrt (meanSquare d q + eps) := by positivity
    refine le_trans ?_ (lintegral_norm_lin_lower hg hgm (lastRowMatrix eps f sigma γq γk q k) _ ha)
    refine ENNReal.ofReal_le_ofReal ?_
    have htr := queryMatrix_sq_ge sigma f (|f| * d * |γq| * |γk|) (Fin.last K) (scores eps f γq γk q k)
      (fun j => keyPerp eps γk q (k j)) fun j _ => score_abs_le eps f γq γk heps q k j
    simp only [Fin.le_last, ite_true, Fin.val_last] at htr
    have hcast : ((K + 1 : ℕ) : ℝ) = (K : ℝ) + 1 := by push_cast; ring
    set S := ∑ c, ∑ j, (keyPerp eps γk q (k j) c - (∑ i, keyPerp eps γk q (k i) c) / ((K + 1 : ℕ) : ℝ)) ^ 2
    have hS0 : 0 ≤ S := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hSle : S ≤ Smax := spread_le eps γk heps q k (Nat.succ_pos K)
    have hfrob : |sigma * f| * m * Real.sqrt S ≤ Real.sqrt (∑ c, ∑ l, lastRowMatrix eps f sigma γq γk q k c l ^ 2) := by
      rw [show |sigma * f| * m = Real.sqrt (sigma ^ 2 * f ^ 2 * m ^ 2) by
        rw [show sigma ^ 2 * f ^ 2 * m ^ 2 = (|sigma * f| * m) ^ 2 by rw [mul_pow, sq_abs]; ring,
          Real.sqrt_sq (by positivity)], ← Real.sqrt_mul (by positivity)]
      refine Real.sqrt_le_sqrt ?_
      simpa [S, hcast, lastRowMatrix] using htr
    have hSq : S / Real.sqrt Smax ≤ Real.sqrt S := div_sqrt_le_sqrt hS0 hSle
    calc 3 / 32 * (|γq| / Real.sqrt (meanSquare d q + eps)) * (|sigma * f| * m) * S / Real.sqrt Smax
        = 3 / 32 * (|γq| / Real.sqrt (meanSquare d q + eps)) * ((|sigma * f| * m) * (S / Real.sqrt Smax)) := by ring
      _ ≤ 3 / 32 * (|γq| / Real.sqrt (meanSquare d q + eps)) * ((|sigma * f| * m) * Real.sqrt S) := by gcongr
      _ ≤ 3 / 32 * (|γq| / Real.sqrt (meanSquare d q + eps)) *
          Real.sqrt (∑ c, ∑ l, lastRowMatrix eps f sigma γq γk q k c l ^ 2) := by gcongr
  -- the keys
  have hmiddle : ∀ q, ENNReal.ofReal (3 / 32 * (|γq| / Real.sqrt (meanSquare d q + eps)) * (|sigma * f| * m) *
      (K * (d - 1) * mk) / Real.sqrt Smax) ≤ ∫⁻ k, ∫⁻ ω, G (q, (k, ω)) ∂volume ∂μK := by
    intro q
    have hc0 : 0 ≤ 3 / 32 * (|γq| / Real.sqrt (meanSquare d q + eps)) * (|sigma * f| * m) / Real.sqrt Smax := by
      positivity
    obtain ⟨hA, hB2⟩ := integrable_spread vk (K := K + 1) eps γk heps q
    have hS : Integrable (fun k : Fin (K + 1) → Fin d → ℝ =>
        ∑ c, ∑ j, (keyPerp eps γk q (k j) c - (∑ i, keyPerp eps γk q (k i) c) / ((K + 1 : ℕ) : ℝ)) ^ 2) μK := by
      simp_rw [spread_decomp _ (Nat.succ_pos K)]
      exact hA.sub (hB2.div_const _)
    calc ENNReal.ofReal (3 / 32 * (|γq| / Real.sqrt (meanSquare d q + eps)) * (|sigma * f| * m) *
          (K * (d - 1) * mk) / Real.sqrt Smax)
        ≤ ENNReal.ofReal (∫ k, 3 / 32 * (|γq| / Real.sqrt (meanSquare d q + eps)) * (|sigma * f| * m) / Real.sqrt Smax *
          ∑ c, ∑ j, (keyPerp eps γk q (k j) c - (∑ i, keyPerp eps γk q (k i) c) / ((K + 1 : ℕ) : ℝ)) ^ 2
          ∂μK) := by
          refine ENNReal.ofReal_le_ofReal ?_
          rw [integral_const_mul]
          calc 3 / 32 * (|γq| / Real.sqrt (meanSquare d q + eps)) * (|sigma * f| * m) *
                (K * (d - 1) * mk) / Real.sqrt Smax
              = 3 / 32 * (|γq| / Real.sqrt (meanSquare d q + eps)) * (|sigma * f| * m) / Real.sqrt Smax *
                (K * (d - 1) * mk) := by ring
            _ ≤ _ := mul_le_mul_of_nonneg_left (keys_spread_ge vk hd eps γk heps q) hc0
      _ ≤ ∫⁻ k, ENNReal.ofReal (3 / 32 * (|γq| / Real.sqrt (meanSquare d q + eps)) * (|sigma * f| * m) /
          Real.sqrt Smax *
          ∑ c, ∑ j, (keyPerp eps γk q (k j) c - (∑ i, keyPerp eps γk q (k i) c) / ((K + 1 : ℕ) : ℝ)) ^ 2)
          ∂μK := ofReal_integral_le_lintegral (hS.const_mul _)
      _ ≤ _ := lintegral_mono fun k => le_trans (le_of_eq (by congr 1; ring)) (hinner q k)
  calc ENNReal.ofReal (3 / 32 * |γq| * |sigma * f| * m * (K * (d - 1) * mk) / Real.sqrt Smax /
        Real.sqrt (vq + eps))
      ≤ ∫⁻ q, ENNReal.ofReal (3 / 32 * |γq| * |sigma * f| * m * (K * (d - 1) * mk) / Real.sqrt Smax /
          Real.sqrt (meanSquare d q + eps)) ∂μQ := by
        refine inv_sqrt_meanSquare_lower hd vq hvq eps _ heps ?_
        have : (0 : ℝ) ≤ d - 1 := by
          have : (1 : ℝ) ≤ d := by exact_mod_cast hd
          linarith
        positivity
    _ ≤ ∫⁻ q, ∫⁻ k, ∫⁻ ω, G (q, (k, ω)) ∂volume ∂μK ∂μQ := by
        refine lintegral_mono fun q => le_trans (le_of_eq ?_) (hmiddle q)
        congr 1
        ring
    _ = ∫⁻ w, G w ∂(μQ.prod (μK.prod volume)) := by
        rw [lintegral_prod _ hGm.aemeasurable]
        refine lintegral_congr fun q => ?_
        exact (lintegral_prod (fun y => G (q, y)) (hGm.comp measurable_prodMk_left).aemeasurable).symm
    _ ≤ _ := lintegral_mono hpt

theorem attention_query_backward_energy_upper_identity_holds : attention_query_backward_energy_upper_identity :=
  fun K d vq vk eps f sigma gq gk g hg hd hvq heps =>
    AttnQuery.query_backward_energy_upper K d vq vk eps f sigma gq gk g hg hd hvq heps

end TensorEngine
