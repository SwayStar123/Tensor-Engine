/- The susceptibility of the Adam step under iid N(0, 1) innovations (`claims/adam_sde.py`): the Gaussian shift
   along 𝟙 puts the derivative of R(r) = E upd(ξ + r𝟙) on the density, so R'(r) = E[upd(ξ + r𝟙) Σ ξ], and at r = 0
   the cross terms vanish by sign flips: R'(0) = J = Σ_k a_k E[ξ_k² ψ]. -/
import TensorEngine.Proofs.AdamSde.Basic

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.AdamSde

variable {n : ℕ}

/-! ### The Gaussian shift (Cameron–Martin along 𝟙) -/

/-- exp(r y − r²/2): the density of N(r, 1) relative to N(0, 1). -/
def tilt (r y : ℝ) : ℝ := Real.exp (r * y - r ^ 2 / 2)

lemma measurable_tilt (r : ℝ) : Measurable (tilt r) := by
  unfold tilt
  fun_prop

lemma gauss_shift_withDensity (r : ℝ) :
    gaussianReal r 1 = N1.withDensity (fun y => ENNReal.ofReal (tilt r y)) := by
  show gaussianReal r 1 = (gaussianReal 0 1).withDensity _
  rw [gaussianReal_of_var_ne_zero r one_ne_zero, gaussianReal_of_var_ne_zero 0 one_ne_zero,
    ← withDensity_mul _ (measurable_gaussianPDF 0 1) (measurable_tilt r).ennreal_ofReal]
  congr 1
  funext y
  simp only [Pi.mul_apply, gaussianPDF_def]
  rw [← ENNReal.ofReal_mul (gaussianPDFReal_nonneg _ _ _)]
  congr 1
  simp only [gaussianPDFReal, tilt, NNReal.coe_one, mul_one, sub_zero]
  rw [mul_assoc, ← Real.exp_add]
  congr 2
  ring

lemma indicator_pi_prod (s : Fin n → Set ℝ) (g : ℝ → ENNReal) (x : Fin n → ℝ) :
    (Set.univ.pi s).indicator (fun x => ∏ k, g (x k)) x = ∏ k, (s k).indicator g (x k) := by
  by_cases hx : x ∈ Set.univ.pi s
  · rw [Set.indicator_of_mem hx]
    exact Finset.prod_congr rfl fun k _ => (Set.indicator_of_mem (hx k (Set.mem_univ k)) _).symm
  · rw [Set.indicator_of_notMem hx]
    simp only [Set.mem_univ_pi, not_forall] at hx
    obtain ⟨k, hk⟩ := hx
    exact (Finset.prod_eq_zero (Finset.mem_univ k) (Set.indicator_of_notMem hk _)).symm

/-- N(r, 1)^n has density Π_k tilt r (x_k) relative to N(0, 1)^n. -/
lemma pi_shift (r : ℝ) :
    Measure.pi (fun _ : Fin n => gaussianReal r 1) =
      (γ n).withDensity (fun x => ∏ k, ENNReal.ofReal (tilt r (x k))) := by
  refine Measure.pi_eq (μ := fun _ : Fin n => gaussianReal r 1) fun s hs => ?_
  have hg : Measurable fun y => ENNReal.ofReal (tilt r y) := (measurable_tilt r).ennreal_ofReal
  rw [withDensity_apply _ (MeasurableSet.univ_pi hs), ← lintegral_indicator (MeasurableSet.univ_pi hs)]
  refine (lintegral_congr fun x => indicator_pi_prod s (fun y => ENNReal.ofReal (tilt r y)) x).trans ?_
  rw [lintegral_prod_eq_prod_lintegral_of_indepFun Finset.univ
    (fun k (x : Fin n → ℝ) => (s k).indicator (fun y => ENNReal.ofReal (tilt r y)) (x k))
    ((indep_coords (μ := N1)).comp _ fun k => hg.indicator (hs k))
    fun k => (hg.indicator (hs k)).comp (measurable_pi_apply k)]
  refine Finset.prod_congr rfl fun k _ => ?_
  rw [gauss_shift_withDensity, withDensity_apply _ (hs k), ← lintegral_indicator (hs k)]
  exact (measurePreserving_eval (fun _ : Fin n => N1) k).lintegral_comp (hg.indicator (hs k))

/-- E G(ξ + r𝟙) = E[G(ξ) exp(r Σ ξ − n r²/2)]. -/
lemma integral_shift (r : ℝ) {G : (Fin n → ℝ) → ℝ} (hG : Measurable G) :
    ∫ x, G (fun k => x k + r) ∂γ n = ∫ x, G x * Real.exp (r * ∑ k, x k - n * r ^ 2 / 2) ∂γ n := by
  have hmap : (γ n).map (fun x k => x k + r) = Measure.pi (fun _ : Fin n => gaussianReal r 1) := by
    rw [Measure.pi_map_pi (f := fun _ (y : ℝ) => y + r) (fun _ => (measurable_add_const r).aemeasurable)]
    congr 1
    funext k
    simpa using gaussianReal_map_add_const (μ := 0) (v := 1) r
  have hD : Measurable fun x : Fin n → ℝ => ∏ k, ENNReal.ofReal (tilt r (x k)) :=
    Finset.measurable_prod _ fun k _ => (measurable_tilt r).ennreal_ofReal.comp (measurable_pi_apply k)
  rw [← integral_map (by fun_prop : Measurable fun (x : Fin n → ℝ) (k : Fin n) => x k + r).aemeasurable
      (by rw [hmap]; exact hG.aestronglyMeasurable), hmap, pi_shift,
    integral_withDensity_eq_integral_toReal_smul hD (ae_of_all _ fun x => by simp [ENNReal.prod_lt_top])]
  congr 1
  funext x
  rw [smul_eq_mul, mul_comm, ENNReal.toReal_prod]
  congr 1
  have ht : ∀ k, (ENNReal.ofReal (tilt r (x k))).toReal = Real.exp (r * x k - r ^ 2 / 2) := fun k =>
    ENNReal.toReal_ofReal (Real.exp_nonneg _)
  rw [Finset.prod_congr rfl fun k _ => ht k, ← Real.exp_sum]
  congr 1
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

/-! ### Differentiating the tilted integral -/

lemma integrable_exp_abs (l : ℝ) : Integrable (fun y : ℝ => Real.exp (l * |y|)) N1 := by
  refine Integrable.mono' ((integrable_exp_mul_gaussianReal l).add (integrable_exp_mul_gaussianReal (-l)))
    (by fun_prop) (Filter.Eventually.of_forall fun y => ?_)
  rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), Pi.add_apply]
  rcases le_total 0 y with hy | hy
  · rw [abs_of_nonneg hy]
    linarith [Real.exp_pos (-l * y)]
  · rw [abs_of_nonpos hy, show l * -y = -l * y by ring]
    linarith [Real.exp_pos (l * y)]

lemma integrable_prod_exp_abs (C l : ℝ) :
    Integrable (fun x : Fin n → ℝ => C * Real.exp (l * ∑ k, |x k|)) (γ n) := by
  have h := Integrable.fintype_prod (ι := Fin n) (f := fun _ (y : ℝ) => Real.exp (l * |y|)) (μ := fun _ => N1)
    fun _ => integrable_exp_abs l
  refine (h.const_mul C).congr (Filter.Eventually.of_forall fun x => ?_)
  simp only [Finset.mul_sum, Real.exp_sum]

/-- d/dr E[F(ξ) exp(r Σ ξ − n r²/2)] = E[F(ξ) (Σ ξ − n r) exp(r Σ ξ − n r²/2)] for F of linear growth. -/
lemma hasDerivAt_tilted {F : (Fin n → ℝ) → ℝ} (hF : Measurable F) {A : ℝ}
    (hFb : ∀ x, |F x| ≤ A * ∑ k, |x k|) (r₀ : ℝ) :
    HasDerivAt (fun r => ∫ x, F x * Real.exp (r * ∑ k, x k - n * r ^ 2 / 2) ∂γ n)
      (∫ x, F x * ((∑ k, x k - n * r₀) * Real.exp (r₀ * ∑ k, x k - n * r₀ ^ 2 / 2)) ∂γ n) r₀ := by
  set R := |r₀| + 1
  have hR : 0 < R := by positivity
  -- |S| ≤ T, T ≤ exp T
  have hST : ∀ x : Fin n → ℝ, |∑ k, x k| ≤ ∑ k, |x k| := fun x => Finset.abs_sum_le_sum_abs _ _
  have hT0 : ∀ x : Fin n → ℝ, 0 ≤ ∑ k, |x k| := fun x => Finset.sum_nonneg fun k _ => abs_nonneg _
  have hE : ∀ x : Fin n → ℝ, ∀ r, |r| < R →
      Real.exp (r * ∑ k, x k - n * r ^ 2 / 2) ≤ Real.exp (R * ∑ k, |x k|) := fun x r hr => by
    refine Real.exp_le_exp.2 ?_
    have h1 : r * ∑ k, x k ≤ |r| * ∑ k, |x k| :=
      (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hST x) (abs_nonneg r))
    have h2 : |r| * ∑ k, |x k| ≤ R * ∑ k, |x k| := mul_le_mul_of_nonneg_right hr.le (hT0 x)
    nlinarith [sq_nonneg r, (Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
  set C := |A| * (1 + n * R)
  set bound : (Fin n → ℝ) → ℝ := fun x => C * Real.exp ((R + 2) * ∑ k, |x k|)
  have hbound : ∀ x : Fin n → ℝ, ∀ r ∈ Metric.ball r₀ 1,
      ‖F x * ((∑ k, x k - n * r) * Real.exp (r * ∑ k, x k - n * r ^ 2 / 2))‖ ≤ bound x := fun x r hr => by
    have hr' : |r| < R := by
      rw [Metric.mem_ball, Real.dist_eq] at hr
      have := abs_sub_abs_le_abs_sub r r₀
      simp only [R]
      linarith
    set T := ∑ k, |x k|
    have hT := hT0 x
    have hTe : T ≤ Real.exp T := by linarith [Real.add_one_le_exp T]
    have h1e : 1 ≤ Real.exp T := Real.one_le_exp hT
    have hlin : |∑ k, x k - n * r| ≤ (1 + n * R) * Real.exp T := by
      have : |∑ k, x k - n * r| ≤ T + n * R := by
        refine (abs_sub _ _).trans (add_le_add (hST x) ?_)
        rw [abs_mul, abs_of_nonneg (Nat.cast_nonneg n)]
        exact mul_le_mul_of_nonneg_left hr'.le (Nat.cast_nonneg n)
      nlinarith [mul_le_mul_of_nonneg_left h1e (by positivity : (0 : ℝ) ≤ n * R)]
    rw [Real.norm_eq_abs, abs_mul, abs_mul, abs_of_pos (Real.exp_pos _)]
    have hF' : |F x| ≤ |A| * Real.exp T := (hFb x).trans (by
      calc A * T ≤ |A| * T := mul_le_mul_of_nonneg_right (le_abs_self A) hT
        _ ≤ |A| * Real.exp T := mul_le_mul_of_nonneg_left hTe (abs_nonneg A))
    calc |F x| * (|∑ k, x k - n * r| * Real.exp (r * ∑ k, x k - n * r ^ 2 / 2))
        ≤ (|A| * Real.exp T) * (((1 + n * R) * Real.exp T) * Real.exp (R * T)) :=
          mul_le_mul hF' (mul_le_mul hlin (hE x r hr') (Real.exp_pos _).le (by positivity)) (by positivity)
            (by positivity)
      _ = bound x := by
          simp only [bound, C]
          rw [show (R + 2) * T = T + (T + R * T) by ring, Real.exp_add, Real.exp_add]
          ring
  have hmeas : ∀ r, Measurable fun x : Fin n → ℝ => F x * Real.exp (r * ∑ k, x k - n * r ^ 2 / 2) :=
    fun r => hF.mul (by fun_prop)
  have hint0 : Integrable (fun x : Fin n → ℝ => F x * Real.exp (r₀ * ∑ k, x k - n * r₀ ^ 2 / 2)) (γ n) := by
    refine Integrable.mono' (integrable_prod_exp_abs (|A|) (R + 1)) (hmeas r₀).aestronglyMeasurable
      (Filter.Eventually.of_forall fun x => ?_)
    have hT := hT0 x
    have hTe : ∑ k, |x k| ≤ Real.exp (∑ k, |x k|) := by linarith [Real.add_one_le_exp (∑ k, |x k|)]
    rw [Real.norm_eq_abs, abs_mul, abs_of_pos (Real.exp_pos _),
      show (R + 1) * ∑ k, |x k| = ∑ k, |x k| + R * ∑ k, |x k| by ring, Real.exp_add]
    have hr0 : |r₀| < R := by simp only [R]; linarith
    calc |F x| * Real.exp (r₀ * ∑ k, x k - n * r₀ ^ 2 / 2)
        ≤ (|A| * Real.exp (∑ k, |x k|)) * Real.exp (R * ∑ k, |x k|) :=
          mul_le_mul ((hFb x).trans ((mul_le_mul_of_nonneg_right (le_abs_self A) hT).trans
            (mul_le_mul_of_nonneg_left hTe (abs_nonneg A)))) (hE x r₀ hr0) (Real.exp_pos _).le (by positivity)
      _ = |A| * (Real.exp (∑ k, |x k|) * Real.exp (R * ∑ k, |x k|)) := by ring
  refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (Metric.ball_mem_nhds r₀ one_pos)
    (Filter.Eventually.of_forall fun r => (hmeas r).aestronglyMeasurable) hint0
    (hF.mul (by fun_prop)).aestronglyMeasurable (Filter.Eventually.of_forall hbound)
    (integrable_prod_exp_abs C (R + 2)) (Filter.Eventually.of_forall fun x r _ => ?_)).2
  have hlin : HasDerivAt (fun r : ℝ => r * ∑ k, x k - n * r ^ 2 / 2) (∑ k, x k - n * r) r := by
    have h1 : HasDerivAt (fun r : ℝ => r * ∑ k, x k) (∑ k, x k) r := by
      simpa using (hasDerivAt_id r).mul_const (∑ k, x k)
    have h2 : HasDerivAt (fun r : ℝ => n * r ^ 2 / 2) (n * r) r := by
      have := ((hasDerivAt_pow 2 r).const_mul (n : ℝ)).div_const 2
      convert this using 1
      push_cast
      ring
    exact h1.sub h2
  exact (hlin.exp.const_mul (F x)).congr_deriv (by ring)

/-! ### The susceptibility -/

lemma abs_upd_le_lin (a c : Fin n → ℝ) {e : ℝ} (he : 0 < e) (x : Fin n → ℝ) :
    |upd a c e x| ≤ ((∑ j, |a j|) / e) * ∑ k, |x k| := by
  refine (abs_upd_le a c he x).trans ?_
  rw [div_mul_eq_mul_div]
  refine div_le_div_of_nonneg_right ?_ he.le
  rw [Finset.sum_mul]
  exact Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left
    (Finset.single_le_sum (f := fun l => |x l|) (fun l _ => abs_nonneg _) (Finset.mem_univ k)) (abs_nonneg _)

/-- R(r) = E upd(ξ + r𝟙) has R'(r) = E[upd(ξ + r𝟙) Σ ξ] for every r. -/
lemma hasDerivAt_R (a c : Fin n → ℝ) {e : ℝ} (he : 0 < e) (r₀ : ℝ) :
    HasDerivAt (fun r => ∫ x, upd a c e (fun k => x k + r) ∂γ n)
      (∫ x, upd a c e (fun k => x k + r₀) * ∑ k, x k ∂γ n) r₀ := by
  have hm := measurable_upd a c e (n := n)
  have hR : (fun r => ∫ x, upd a c e (fun k => x k + r) ∂γ n) =
      fun r => ∫ x, upd a c e x * Real.exp (r * ∑ k, x k - n * r ^ 2 / 2) ∂γ n :=
    funext fun r => integral_shift r hm
  have hG : Measurable fun x : Fin n → ℝ => upd a c e x * (∑ k, x k - n * r₀) := hm.mul (by fun_prop)
  have hback := integral_shift r₀ hG
  have hsimp : ∀ x : Fin n → ℝ, upd a c e (fun k => x k + r₀) * (∑ k, (x k + r₀) - n * r₀) =
      upd a c e (fun k => x k + r₀) * ∑ k, x k := fun x => by
    rw [Finset.sum_add_distrib]
    simp
  simp_rw [hsimp] at hback
  rw [hR, hback]
  simp_rw [mul_assoc]
  exact hasDerivAt_tilted hm (abs_upd_le_lin a c he) r₀

/-- J = R'(0) = Σ_k a_k E[ξ_k² ψ(V)]: the cross terms of E[upd(ξ) Σ ξ] vanish by sign flips. -/
lemma integral_upd_mul_sum (a c : Fin n → ℝ) {e : ℝ} (he : 0 < e) :
    ∫ x, upd a c e x * ∑ k, x k ∂γ n =
      ∑ k, a k * ∫ x, x k ^ 2 / (Real.sqrt (∑ l, c l * x l ^ 2) + e) ∂γ n := by
  have hu : ∀ x : Fin n → ℝ, upd a c e x * ∑ k, x k =
      (∑ k, x k * (fun k y => a k * psi c e y) k (sqv x)) * (∑ l, x l * (fun _ _ => (1 : ℝ)) l (sqv x)) :=
    fun x => by
    simp only [upd, psi, sqv, mul_one, div_eq_mul_inv, one_mul, Finset.sum_mul]
    refine Finset.sum_congr rfl fun k _ => by ring
  simp_rw [hu]
  rw [integral_odd_mul gauss_symm (integrable_pow_gauss 2) _ _ (fun k => (measurable_psi c e).const_mul _)
    (fun _ => measurable_const) (M := ∑ j, |a j| * (1 / e)) (M' := 1)
    (fun k y => by
      rw [abs_mul]
      exact (mul_le_mul_of_nonneg_left (abs_psi_le c he y) (abs_nonneg _)).trans
        (Finset.single_le_sum (f := fun j => |a j| * (1 / e)) (fun j _ => by positivity) (Finset.mem_univ k)))
    (fun _ _ => by simp)]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [← integral_const_mul]
  congr 1
  funext x
  simp only [psi, sqv]
  ring

/-- The step at shifted innovations on any probability space is the canonical integral. -/
lemma integral_step_vec {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {ξ : Fin n → Ω → ℝ} (hind : iIndepFun ξ) (hlaw : ∀ k, HasLaw (ξ k) N1) (a c : Fin n → ℝ) (e r : ℝ) :
    ∫ ω, (∑ k, a k * (r + ξ k ω)) / (Real.sqrt (∑ k, c k * (r + ξ k ω) ^ 2) + e) =
      ∫ x, upd a c e (fun k => x k + r) ∂γ n := by
  rw [← integral_vec hind hlaw (F := fun x => upd a c e (fun k => x k + r))
    ((measurable_upd a c e).comp (by fun_prop : Measurable fun (x : Fin n → ℝ) (k : Fin n) => x k + r))]
  congr 1
  funext ω
  simp only [upd, add_comm]

end TensorEngine.AdamSde
