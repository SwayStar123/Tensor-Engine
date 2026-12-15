/- Differentiating a test against the `n`-th mean derivative of the Gaussian density in a parameter that moves both the
test and the mean: the derivative falls on the test and raises the Hermite order. -/
import TensorEngine.Proofs.DyckTracking.HermiteShift

open MeasureTheory Real Filter Set

noncomputable section

namespace TensorEngine.DyckTracking

lemma envC_nonneg (n : ℕ) {B l : ℝ} (hB : 0 ≤ B) (hl : 0 < l) : 0 ≤ envC n B l := by
  have := hc_nonneg n
  unfold envC
  positivity

lemma hasDerivAt_integral_mul_hn {Φ Φ' : ℝ → ℝ → ℝ} {M c t₀ C R l s S : ℝ} {e : ℕ}
    (hl : 0 < l) (hls : l ≤ s) (hsS : s ≤ S) (hC : 0 ≤ C) (hR : 0 ≤ R)
    (hΦm : ∀ t, Measurable (Φ t)) (hΦ'm : Measurable (Φ' t₀))
    (hd : ∀ t y, |t - t₀| < 1 → HasDerivAt (fun t => Φ t y) (Φ' t y) t)
    (hΦ : ∀ t y, |t - t₀| < 1 → |Φ t y| ≤ C * (1 + R + |y|)^e)
    (hΦ' : ∀ t y, |t - t₀| < 1 → |Φ' t y| ≤ C * (1 + R + |y|)^e) (n : ℕ) :
    HasDerivAt (fun t => ∫ y, Φ t y * hn n (M + c * t) s y)
      ((∫ y, Φ' t₀ y * hn n (M + c * t₀) s y) + c * ∫ y, Φ t₀ y * hn (n+1) (M + c * t₀) s y) t₀ := by
  have hs : 0 < s := hl.trans_le hls
  have hS : 0 < S := hs.trans_le hsS
  set B := |M| + |c| * (|t₀| + 1) with hB
  have hm (t : ℝ) (ht : |t - t₀| < 1) : |M + c * t| ≤ B := by
    have : |t| ≤ |t₀| + 1 := by
      have := abs_sub_abs_le_abs_sub t t₀
      linarith
    calc |M + c * t| ≤ |M| + |c| * |t| := (abs_add_le _ _).trans (by rw [abs_mul])
      _ ≤ B := by
          rw [hB]
          exact add_le_add le_rfl (mul_le_mul_of_nonneg_left this (abs_nonneg _))
  have hmd (t : ℝ) : HasDerivAt (fun t => M + c * t) c t := by
    simpa using ((hasDerivAt_id t).const_mul c).const_add M
  set F : ℝ → ℝ → ℝ := fun t y => Φ t y * hn n (M + c * t) s y with hF
  set F' : ℝ → ℝ → ℝ := fun t y => Φ' t y * hn n (M + c * t) s y +
    Φ t y * (hn (n+1) (M + c * t) s y * c) with hF'
  have hnm (k : ℕ) (a : ℝ) : Measurable fun y => hn k a s y :=
    (measurable_hn k).comp (measurable_const.prodMk (measurable_const.prodMk measurable_id))
  have hFm (t : ℝ) : Measurable (F t) := (hΦm t).mul (hnm n _)
  have hF'm : Measurable (F' t₀) :=
    (hΦ'm.mul (hnm n _)).add ((hΦm t₀).mul ((hnm (n+1) _).mul_const c))
  have hint (G : ℝ → ℝ) (hG : Measurable G) (hgr : ∀ y, |G y| ≤ C * (1 + R + |y|)^e) (k : ℕ) (a : ℝ) :
      Integrable fun y => G y * hn k a s y := integrable_mul_hn hG hgr hC hR hs k a
  have hI0 (k : ℕ) : Integrable fun y => Φ t₀ y * hn k (M + c * t₀) s y :=
    hint _ (hΦm t₀) (fun y => hΦ t₀ y (by simp)) k _
  have hB0 : 0 ≤ B := by positivity
  set E : ℝ := 1 / (4 * S^2) with hE
  have hE0 : 0 < E := by positivity
  set K : ℝ := C * (1 + R)^e * (envC n B l + |c| * envC (n+1) B l) with hK
  have hbound : ∀ t y, |t - t₀| < 1 → ‖F' t y‖ ≤ K * ((1 + |y|)^(e + n + 1) * exp (-E * y^2)) := by
    intro t y ht
    have hu : 1 ≤ 1 + |y| := by linarith [abs_nonneg y]
    have hP : (1 + R + |y|)^e ≤ (1 + R)^e * (1 + |y|)^e := by
      rw [← mul_pow]
      exact pow_le_pow_left₀ (by positivity) (by nlinarith [abs_nonneg y]) e
    have h1 := abs_hn_le hl (hm t ht) hls hsS n y
    have h2 := abs_hn_le hl (hm t ht) hls hsS (n+1) y
    have hv0 : 0 ≤ (1 + |y|)^(e + n + 1) * exp (-E * y^2) := by positivity
    have hc0 := envC_nonneg n hB0 hl
    have hc1 := envC_nonneg (n+1) hB0 hl
    have hΦb := (hΦ t y ht).trans (mul_le_mul_of_nonneg_left hP hC)
    have hΦ'b := (hΦ' t y ht).trans (mul_le_mul_of_nonneg_left hP hC)
    have hpow : (1 + |y|)^n ≤ (1 + |y|)^(n+1) := pow_le_pow_right₀ hu (Nat.le_succ n)
    rw [Real.norm_eq_abs]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_mul]
    have hX : 0 ≤ exp (-E * y^2) := (exp_pos _).le
    calc |Φ' t y| * |hn n (M + c * t) s y| + |Φ t y| * (|hn (n+1) (M + c * t) s y| * |c|)
        ≤ (C * ((1 + R)^e * (1 + |y|)^e)) * (envC n B l * ((1 + |y|)^(n+1) * exp (-E * y^2))) +
          (C * ((1 + R)^e * (1 + |y|)^e)) * ((envC (n+1) B l * ((1 + |y|)^(n+1) * exp (-E * y^2))) * |c|) := by
          gcongr
          exact h1.trans (by gcongr)
      _ = _ := by
          rw [hK, pow_succ, pow_add]
          ring

  have hn1 := hint _ hΦ'm (fun y => hΦ' t₀ y (by simp)) n (M + c * t₀)
  obtain ⟨-, hder⟩ := hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume) (F := F) (F' := F')
    (bound := fun y => K * ((1 + |y|)^(e + n + 1) * exp (-E * y^2))) (Metric.ball_mem_nhds t₀ one_pos)
    (Eventually.of_forall fun t => (hFm t).aestronglyMeasurable) (hI0 n) hF'm.aestronglyMeasurable
    (ae_of_all _ fun y t ht => hbound t y (by simpa [Metric.mem_ball, Real.dist_eq] using ht))
    ((integrable_poly_gauss _ hE0).const_mul K)
    (ae_of_all _ fun y t ht => by
      have ht' : |t - t₀| < 1 := by simpa [Metric.mem_ball, Real.dist_eq] using ht
      have hh : HasDerivAt (fun x => hn n (M + c * x) s y) (hn (n+1) (M + c * t) s y * c) t :=
        HasDerivAt.comp (h₂ := fun m => hn n m s y) t (hasDerivAt_hn_m hs n (M + c * t) y) (hmd t)
      exact (hd t y ht').mul hh)
  convert hder using 1
  simp only [hF']
  have h2 : Integrable fun y => Φ t₀ y * (hn (n+1) (M + c * t₀) s y * c) := by
    simpa only [mul_assoc] using (hI0 (n+1)).mul_const c
  rw [integral_add hn1 h2, ← integral_const_mul]
  congr 1
  refine integral_congr_ae (ae_of_all _ fun y => ?_)
  simp only
  ring

end TensorEngine.DyckTracking
