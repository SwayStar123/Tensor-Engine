import TensorEngine.Generated.Sphere
import TensorEngine.Proofs.Sphere.Transfer
import TensorEngine.Proofs.Sphere.Arc
import TensorEngine.Proofs.Sphere.Endpoints
import TensorEngine.Proofs.Sphere.Centre

namespace TensorEngine
open Sphere
open scoped RealInnerProductSpace

theorem sphere_value_representation_holds : sphere_value_representation := by
  intro E _ _ _ Y _ _ _ Ω F a ha hΩ
  refine ⟨fun h x hx => represent hΩ h hx ha, fun h x hx c hc => ?_⟩
  rw [h _ (hΩ.ray x hx c hc), dir_ray x hc, ← h x hx]

theorem sphere_value_identity_holds : sphere_value_identity := by
  intro E _ _ _ Y _ _ _ Ω F a ha hΩ h x hx b B hb test
  exact ⟨represent hΩ h hx ha, value hΩ h hx ha hb.le test⟩

theorem sphere_value_scaling_holds : sphere_value_scaling := by
  intro N α _
  simp

theorem sphere_change_identity_holds : sphere_change_identity := by
  intro E _ _ _ Y _ _ _ Ω F a ha hΩ h x hx y hy B J bx by' hj lip
  obtain ⟨norm, ms⟩ := change hΩ h hx hy ha bx by' lip
  obtain ⟨lo, hi⟩ := angles (hΩ.ne _ hx) (hΩ.ne _ hy)
  refine ⟨norm, ms, lo, fun k hk guard => ⟨hi k hk guard, norm.trans ?_⟩⟩
  gcongr
  exact hi k hk guard

theorem sphere_change_lower_holds : sphere_change_lower := by
  intro E _ _ _ Y _ _ _ Ω F a ha hΩ h x hx y hy j _ sep
  rw [represent hΩ h hx ha, represent hΩ h hy ha, ← smul_sub, norm_smul, Real.norm_of_nonneg ha.le]
  exact mul_le_mul_of_nonneg_left sep ha.le

theorem sphere_change_scalar_holds : sphere_change_scalar := by
  intro E _ _ _ u v hu hv m M s p hm hs hp
  have hs' := hm.trans hs.1
  have hp' := hm.trans hp.1
  refine ⟨chord hu hv s p, le_of_sq_le_sq ?_ (norm_nonneg _), (norm_sub_le _ _).trans ?_⟩
  · rw [chord hu hv, mul_pow, sq]
    exact le_add_of_nonneg_of_le (sq_nonneg _) (mul_le_mul_of_nonneg_right
      (mul_le_mul hp.1 hs.1 hm hp') (sq_nonneg _))
  · rw [norm_smul, norm_smul, hu, hv, Real.norm_of_nonneg hs', Real.norm_of_nonneg hp']
    linarith [hs.2, hp.2]

theorem sphere_change_guarded_holds : sphere_change_guarded := by
  intro E _ _ _ x y hx hy k hk guard m M s p L hm hs hp hL cap
  obtain ⟨_, lo, hi⟩ := sphere_change_scalar_holds _ _ (dir_norm hx) (dir_norm hy) m M s p hm hs hp
  obtain ⟨a, b⟩ := angles hx hy
  have below := (mul_le_mul_of_nonneg_left a hm).trans lo
  have above := cap.trans (mul_le_mul_of_nonneg_left (b k hk guard) hL)
  exact ⟨pow_le_pow_left₀ (by
    unfold transverse
    positivity) below _,
    le_min (pow_le_pow_left₀ (norm_nonneg _) hi _) (pow_le_pow_left₀ (norm_nonneg _) above _)⟩

theorem sphere_change_projected_holds : sphere_change_projected := by
  intro E _ _ _ H q hq x y hx hy
  let P := H.orthogonalProjectionOnto
  have eq : ‖lift H (radial q) y - lift H (radial q) x‖ =
      ‖(q (dir (P y)))⁻¹ • dir (P y) - (q (dir (P x)))⁻¹ • dir (P x)‖ := by
    change ‖radial q (P y) - radial q (P x)‖ = _
    rw [hq.unit hy, hq.unit hx]
  dsimp only
  rw [eq]
  refine ⟨chord (dir_norm hx) (dir_norm hy) _ _, fun m M L hm a b cap => ?_⟩
  obtain ⟨_, lo, hi⟩ := sphere_change_scalar_holds _ _ (dir_norm hx) (dir_norm hy) m M _ _ hm a b
  exact ⟨lo, le_min hi cap, (angles hx hy).2⟩

theorem sphere_change_sharp_holds : sphere_change_sharp := by
  intro E _ _ _ A u v hu hv L a b diff speed
  exact sharp hu hv a b diff speed

private lemma min_power {N : ℝ} (hN : 1 ≤ N) (a b : ℝ) :
    min (N ^ a) (N ^ b) = N ^ min a b := by
  have mono : Monotone (fun x : ℝ => N ^ x) := fun _ _ h => Real.rpow_le_rpow_of_exponent_le hN h
  exact mono.map_min.symm

theorem sphere_change_scaling_holds : sphere_change_scaling := by
  intro N α D hN
  simp only [one_mul, ← Real.rpow_add (zero_lt_one.trans_le hN), min_power hN]

theorem sphere_backward_transfer_holds : sphere_backward_transfer := by
  intro E _ _ _ Y _ _ _ Ω F a ha hΩ h x hx ho hd
  exact transfer hΩ ho h hx ha hd

theorem sphere_backward_spectral_holds : sphere_backward_spectral := by
  intro E _ _ _ Y _ _ _ Ω F a ha hΩ h x hx ho hd
  obtain ⟨l, t, ev, eq⟩ := spectral (restricted (profile a F) (dir x))
  refine ⟨l, t, ev, fun g => ?_⟩
  rw [((transfer hΩ ho h hx ha hd).2 g).1, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs,
    Submodule.norm_coe, eq]

theorem sphere_backward_identity_holds : sphere_backward_identity := by
  intro E _ _ _ Y _ _ _ Ω F a ha hΩ h x hx ho hd n m hn _ g b ht c C _ gain
  have co := coordinate hn ht
  let T := restricted (profile a F) (dir x)
  obtain ⟨low, high⟩ := sandwich gain g
  have e : ‖b‖ ^ 2 = ((m : ℝ) / n * (a / ‖x‖)) ^ 2 * ‖T.adjoint g‖ ^ 2 := by
    rw [co, ((transfer hΩ ho h hx ha hd).2 g).1, smul_smul, norm_smul, Real.norm_eq_abs,
      mul_pow, sq_abs, Submodule.norm_coe]
  refine ⟨co, ?_, ?_, ?_⟩
  · rw [e, mul_pow, mul_assoc]
    exact mul_le_mul_of_nonneg_left low (sq_nonneg _)
  · rw [e, mul_pow _ C, mul_assoc]
    exact mul_le_mul_of_nonneg_left high (sq_nonneg _)
  · have proj : ‖projected T g‖ ≤ ‖g‖ := Submodule.norm_starProjection_apply_le _ _
    rw [e, mul_pow _ C, mul_assoc]
    exact mul_le_mul_of_nonneg_left (high.trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (norm_nonneg _) proj _) (sq_nonneg _))) (sq_nonneg _)

theorem sphere_backward_lower_holds : sphere_backward_lower := by
  intro E _ _ _ Y _ _ _ Ω F a ha hΩ h x hx ho hd n m hn hm g b ht c C hc gain δ _ share r
  obtain ⟨eq, low, _⟩ :=
    sphere_backward_identity_holds Ω F a ha hΩ h x hx ho hd n m hn hm g b ht c C hc gain
  rw [mul_assoc]
  exact ⟨(mul_le_mul_of_nonneg_left share (sq_nonneg _)).trans low, eq⟩

theorem sphere_backward_scalar_holds : sphere_backward_scalar := by
  intro E _ _ _ q x w hs ray diff
  have dot := euler hs ray diff
  obtain ⟨d, f, b⟩ := radial_diff hs diff
  refine ⟨dot, d, f, b, fun g => ⟨tilt_lower .., ?_⟩⟩
  have eq : tilt 1 w x g = tilt 1 w x (remove w g) := by
    simp only [tilt, remove, inner_sub_right, real_inner_smul_right, dot_symm dot]
    module
  rw [eq]
  exact tilt_bound (dot_symm dot) zero_le_one le_rfl _

theorem sphere_backward_scaling_holds : sphere_backward_scaling := by
  intro N α γ ξ μ ν hN
  rw [← Real.rpow_add hN, ← Real.rpow_sub hN, ← Real.rpow_add hN, ← Real.rpow_sub hN]
  ring_nf

theorem floored_statistic_identity_holds : floored_statistic_identity := by
  intro E _ _ _ q hq d ε hd he x hx
  have hs := hq.pos _ hx
  have hp : 0 < q x ^ d := by positivity
  obtain ⟨eq, eq', _⟩ := weights hd he hs.le
  have a := (high hd he hs).symm.trans eq
  have h := decay_error hd (show 0 ≤ ε / q x ^ d by positivity)
  have l := decay_error hd (show 0 ≤ q x ^ d / ε by positivity)
  rw [a] at h
  rw [eq'] at l
  have e := interpolate hq d ε x
  rw [eq] at e
  have f : floored q d ε x = ((1 - weight d ε (q x)) ^ d⁻¹ * ε ^ (-d⁻¹)) • x := by
    rw [floored, low he hs.le, eq']
  have hi (b : ε ≤ q x ^ d) : (2 : ℝ) ^ (-d⁻¹) ≤ weight d ε (q x) ^ d⁻¹ := by
    rw [← a]
    simpa [decay, one_add_one_eq_two] using decay_mono hd (by positivity) ((div_le_one hp).mpr b)
  have lo (b : q x ^ d ≤ ε) : (2 : ℝ) ^ (-d⁻¹) ≤ (1 - weight d ε (q x)) ^ d⁻¹ := by
    rw [← eq']
    simpa [decay, one_add_one_eq_two] using decay_mono hd (by positivity) ((div_le_one he).mpr b)
  have eh := congrArg norm e
  have el := congrArg norm f
  rw [norm_smul, Real.norm_of_nonneg h.1.le] at eh
  rw [norm_smul, Real.norm_of_nonneg (mul_nonneg l.1.le (by positivity)), mul_assoc] at el
  refine ⟨e, f, ?_, ?_, ?_, ?_, h.1, h.2.1, l.1, l.2.1, h.2.2.1, l.2.2.1, h.2.2.2, l.2.2.2,
    hi, lo, fun cross => ?_, fun u v hu hv hu' => ?_⟩
  · rw [eh, mul_pow]
  · rw [f, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  · rcases le_total ε (q x ^ d) with b | b
    · rw [eh]
      exact mul_le_mul (hi b) (min_le_left _ _) (by positivity) h.1.le
    rw [el]
    exact mul_le_mul (lo b) (min_le_right _ _) (by positivity) l.1.le
  · exact le_min (eh.le.trans (mul_le_of_le_one_left (norm_nonneg _) h.2.1))
      (el.le.trans (mul_le_of_le_one_left (by positivity) l.2.1))
  · rw [← a, ← eq', cross, div_self he.ne']
    norm_num [decay]
  · rw [← eq']
    refine ⟨Real.rpow_le_rpow (by positivity) ?_ (inv_pos.mpr hd).le,
      Real.rpow_le_rpow (weights hd he hs.le).2.2.1 (weight_le he hs.le d hv) (inv_pos.mpr hd).le,
      decay_mono hd (by positivity) ((div_le_iff₀ he).mpr hv),
      decay_mono hd hu'.le ((le_div_iff₀ he).mpr hu)⟩
    rw [weight, div_le_div_iff₀ (by positivity) (by positivity)]
    linarith

theorem floored_statistic_scaling_holds : floored_statistic_scaling := by
  intro N α r ξ hN
  simp only [one_mul, ← Real.rpow_add (zero_lt_one.trans_le hN), min_power hN]

theorem floored_statistic_zero_holds : floored_statistic_zero := by
  intro E _ _ _ q hq d ε hd he hc
  exact ⟨smul_zero _, floor_zero hd he hq.zero hc⟩

theorem floored_statistic_dilation_holds : floored_statistic_dilation := by
  intro E _ _ _ q hq d ε hd he c hc x hx
  refine ⟨scaling hq hd he hc _, ?_, scaling_error hq hd he hc hx⟩
  rw [scaling hq hd (by positivity) hc, mul_div_cancel_left₀ _ (by positivity)]

theorem floored_statistic_derivative_dilation_holds : floored_statistic_derivative_dilation := by
  intro E _ _ _ q hq d ε hd he c hc x diff
  have h := diff.hasFDerivAt.comp x ((hasFDerivAt_id (𝕜 := ℝ) x).fun_const_smul c)
  have e := h.congr_of_eventuallyEq (f₁ := floored q d (ε / c ^ d))
    (Filter.Eventually.of_forall fun z => (scaling hq hd he hc z).symm)
  rw [e.fderiv]
  ext v
  simp [hc.ne']

theorem floored_statistic_differential_holds : floored_statistic_differential := by
  intro E _ _ _ q hq d ε hd he x w hx diff
  have hs := hq.pos _ hx
  have dot := euler hs (hq.ray _) diff
  obtain ⟨smooth, fwd, back⟩ := product_rule (floor_diff hd he.le hs diff)
  change ∀ v, fderiv ℝ (floored q d ε) x v = _ at fwd
  change ∀ g, (fderiv ℝ (floored q d ε) x).adjoint g = _ at back
  have ray : fderiv ℝ (floored q d ε) x x = (1 - weight d ε (q x)) • floored q d ε x := by
    rw [fwd, tilt, dot, floored]
    module
  refine ⟨dot, smooth, fwd, ray, ?_, fun g => ⟨back g, ?_, ?_⟩⟩
  · rw [back, tilt, dot_symm dot]
    module
  · rw [ContinuousLinearMap.adjoint_inner_right, ray, real_inner_smul_left]
  · rw [back, (radial_diff hs diff).2.2]
    exact diff_errors hd he hs (dot_symm dot) g

theorem floored_statistic_orthogonal_holds : floored_statistic_orthogonal := by
  intro E _ _ _ q hq d ε hd he x w hx diff hw g
  have back := ((floored_statistic_differential_holds q hq d ε hd he x w hx diff).2.2.2.2.2 g).1
  have hp := norm_pos_iff.mpr hx
  rw [back, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, hw, tilt, smul_smul, norm_cut, remove_sq]
  field_simp
  ring

theorem floored_statistic_gains_holds : floored_statistic_gains := by
  intro E _ _ _ q hq d ε hd he x w hx diff
  have hs := hq.pos _ hx
  have dot := dot_symm (euler hs (hq.ray _) diff)
  have ht := (weights hd he hs.le).2.2
  have hr := rate_pos he hs.le d
  have back (g : E) := ((floored_statistic_differential_holds q hq d ε hd he x w hx diff).2.2.2.2.2 g).1
  have norm (g : E) : ‖(fderiv ℝ (floored q d ε) x).adjoint g‖ =
      rate d ε (q x) * ‖tilt (weight d ε (q x)) w x g‖ := by
    rw [back, norm_smul, Real.norm_of_nonneg hr.le]
  obtain ⟨a, b, c⟩ := extreme_spec ht.1 ht.2.le (kappa dot)
  refine ⟨a, b, c, fun g => ?_, fun dim => ?_, fun dim g => ?_, fun K u hk hu g => ?_⟩
  · rw [norm]
    obtain ⟨lo, hi⟩ := tilt_bounds dot ht.1 ht.2.le g
    exact ⟨mul_le_mul_of_nonneg_left lo hr.le, mul_le_mul_of_nonneg_left hi hr.le⟩
  · obtain ⟨⟨g, hg, eg⟩, ⟨v, hv, ev⟩⟩ := attained dot dim ht.1 ht.2.le
    exact ⟨⟨g, hg, by rw [norm, eg]⟩, ⟨v, hv, by rw [norm, ev]⟩⟩
  · rw [back, one_dim dot dim, smul_smul]
  · rw [back]
    exact crossover_gain hd he hs.le dot g hk hu

theorem floored_statistic_endpoints_holds : floored_statistic_endpoints := by
  intro E _ _ _ q hq d ε hd he x y M G bound hg lip order
  exact endpoints hq hd he bound hg lip order

theorem floored_statistic_angular_holds : floored_statistic_angular := by
  intro E _ _ _ q hq d ε hd he x y M G bound hg lip order hx hy m L hm lx ly cap
  exact angular hq hd he hx hy order hm lx ly (bound _) hg lip cap

theorem centred_sphere_lift_holds : centred_sphere_lift := by
  intro E _ _ _ H f x hd
  exact lift_diff H hd

theorem centred_sphere_identity_holds : centred_sphere_identity := by
  intro E _ _ _ H q hq x hx w diff
  exact centred H hq hx diff

theorem centred_sphere_lower_holds : centred_sphere_lower := by
  intro E _ _ _ H q hq x hx w diff g δ _ share
  have low := ((centred H hq hx diff).2.2.2.2 g).2.2.2.2.1
  apply (mul_le_mul_of_nonneg_left share (sq_nonneg _)).trans
  rw [← mul_pow]
  exact pow_le_pow_left₀ (mul_nonneg (inv_nonneg.mpr (hq.pos _ hx).le) (norm_nonneg _)) low _

theorem centred_sphere_scaling_holds : centred_sphere_scaling := by
  intro N α γ ξ hN
  rw [← Real.rpow_add hN, ← Real.rpow_sub hN]
  ring_nf

end TensorEngine
