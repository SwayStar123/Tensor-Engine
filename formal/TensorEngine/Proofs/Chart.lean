import TensorEngine.Generated.Chart

namespace TensorEngine
open MeasureTheory Core.Chart

private lemma chartEnvelope {s : Rat} {k : Result} {f : Fn} (w : Witness f s k)
    {ε A : ℝ} (he : 0 < ε) (ha : 0 < A) :
    ∃ T c K : ℝ, 0 < T ∧ 0 < c ∧ 0 < K ∧
    ∀ t : ℝ, 0 < t → (if 0 < s then T ≤ t else t ≤ T) →
      (∀ x : ℝ, |f (t*x)| ≤ K * scale t k.degree * scale (max 1 |x|) k.growth) ∧
      ∀ b z, k.support b → ε ≤ z → z ≤ A → c * scale t k.degree ≤ |f (t * side b z)| := by
  obtain ⟨B,hB,h⟩ := w.globalBound
  have hd : (0 : ℝ) ≤ k.degree := by exact_mod_cast w.degree
  have hg : (0 : ℝ) ≤ k.growth := by exact_mod_cast w.degree.trans w.growth
  have lower (c t z : ℝ) (hc : 0 < c) (ht : 0 < t) (hz : ε ≤ z) :
      c * scale ε k.degree * scale t k.degree ≤ c * scale (t*z) k.degree := by
    unfold scale
    rw [Real.mul_rpow ht.le (he.le.trans hz), mul_comm (t ^ _), ← mul_assoc]
    gcongr
  have hs (b : Bool) (z t : ℝ) : t * side b z = side b (t*z) := by cases b <;> simp [side]
  rcases lt_or_gt_of_ne w.scale_ne with hn|hp
  · obtain ⟨r,c,K,hr,hr1,hc,hK,H⟩ := w.germ hn
    refine ⟨min 1 (r/A), c * scale ε k.degree, max K (B * scale r⁻¹ k.growth),
      lt_min one_pos (div_pos hr ha), mul_pos hc (Real.rpow_pos_of_pos he _),
      hK.trans_le (le_max_left ..), ?_⟩
    intro t ht ht'
    rw [ite_eq_right (not_lt.mpr hn.le)] at ht'
    obtain ⟨ht1,htA⟩ := le_min_iff.mp ht'
    constructor
    · intro x
      have hx := abs_nonneg x
      have hx1 := le_max_left (1:ℝ) |x|
      have hx2 := le_max_right (1:ℝ) |x|
      by_cases small : t*|x| ≤ r
      · have hb : |f (t*x)| ≤ K * scale (t*|x|) k.degree := by
          rcases le_total 0 x with hx'|hx'
          · simpa [side, abs_of_nonneg hx'] using (H false _ (mul_nonneg ht.le hx) small).1
          · simpa [side, abs_of_nonpos hx'] using (H true _ (mul_nonneg ht.le hx) small).1
        refine hb.trans ?_
        rw [show scale (t*|x|) k.degree = scale t k.degree * scale |x| k.degree from
          Real.mul_rpow ht.le hx, ← mul_assoc]
        have hl : scale |x| k.degree ≤ scale (max 1 |x|) k.growth :=
          (Real.rpow_le_rpow hx hx2 hd).trans (scale_mono hx1 w.growth)
        exact mul_le_mul (mul_le_mul_of_nonneg_right (le_max_left ..) (Real.rpow_nonneg ht.le _))
          hl (Real.rpow_nonneg hx _) (mul_nonneg (hK.le.trans (le_max_left ..)) (Real.rpow_nonneg ht.le _))
      refine (h _).trans ?_
      rw [abs_mul, abs_of_pos ht]
      have hbig : max 1 (t*|x|) ≤ r⁻¹ * (t * max 1 |x|) := by
        have hxt := mul_le_mul_of_nonneg_left hx2 ht.le
        apply max_le
        · rw [← div_eq_inv_mul, one_le_div hr]
          exact (le_of_not_ge small).trans hxt
        · exact hxt.trans (le_mul_of_one_le_left (mul_nonneg ht.le (zero_le_one.trans hx1))
            (one_le_inv₀ hr |>.mpr hr1))
      have ht' : scale t k.growth ≤ scale t k.degree :=
        Real.rpow_le_rpow_of_exponent_ge ht ht1 (by exact_mod_cast w.growth)
      refine le_trans (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow
        (zero_le_one.trans (le_max_left ..)) hbig hg) hB.le) ?_
      unfold scale at *
      rw [Real.mul_rpow (by positivity) (by positivity), Real.mul_rpow ht.le (by positivity),
        ← mul_assoc, ← mul_assoc]
      gcongr
      exact le_max_right ..
    · intro b z hb hz hA
      rw [hs]
      have hz0 := he.trans_le hz
      exact (lower c t z hc ht hz).trans ((H b _ (mul_pos ht hz0).le
        ((mul_le_mul_of_nonneg_left hA ht.le).trans ((le_div_iff₀ ha).mp htA))).2 hb (mul_pos ht hz0))
  · obtain ⟨R,c,hR,hc,H⟩ := w.lowerTail hp
    refine ⟨max 1 (R/ε), c * scale ε k.degree, B, one_pos.trans_le (le_max_left ..),
      mul_pos hc (Real.rpow_pos_of_pos he _), hB, ?_⟩
    intro t ht ht'
    rw [ite_eq_left hp] at ht'
    obtain ⟨ht1,htR⟩ := max_le_iff.mp ht'
    constructor
    · intro x
      refine (h _).trans ?_
      rw [abs_mul, abs_of_pos ht, w.tight hp, mul_assoc]
      unfold scale
      rw [← Real.mul_rpow ht.le (by positivity)]
      apply mul_le_mul_of_nonneg_left _ hB.le
      apply Real.rpow_le_rpow (zero_le_one.trans (le_max_left ..)) _ hd
      exact max_le (one_le_mul_of_one_le_of_one_le ht1 (le_max_left ..))
        (mul_le_mul_of_nonneg_left (le_max_right ..) ht.le)
    · intro b z hb hz _
      rw [hs]
      exact (lower c t z hc ht hz).trans (H b hb _ (((div_le_iff₀ he).mp htR).trans
        (mul_le_mul_of_nonneg_left hz ht.le)))

theorem chart_transfer_identity_holds : chart_transfer_identity := by
  intro code s r _ h
  obtain ⟨f,hf,_,w,hv,_⟩ := compute_sound h
  refine ⟨⟨f,hf⟩,hv,?_⟩
  intro f' hf' hfm ε A M p he ha hM hp
  obtain rfl : f = f' := Option.some_injective _ (hf.symm.trans hf')
  obtain ⟨T,c,K,hT,hc,hK,H⟩ := chartEnvelope w he ha
  refine ⟨T, p*c^2, K^2*M, hT, by positivity, by positivity, ?_⟩
  intro t ht ht' μ _ E hE hm mass hi hu
  have hmeas : AEStronglyMeasurable (fun x => f (t*x) ^ 2) μ :=
    ((hfm.comp (measurable_id.const_mul t)).pow_const 2).aestronglyMeasurable
  obtain ⟨up,lo⟩ := H t ht ht'
  let a := scale t r.witness.degree
  have hmaj (x : ℝ) : f (t*x) ^ 2 ≤ (K*a)^2 * scale (max 1 |x|) r.witness.growth ^ 2 := by
    rw [← mul_pow, ← sq_abs (f _)]
    exact pow_le_pow_left₀ (abs_nonneg _) (up x) _
  have hdom := hi.const_mul ((K*a)^2)
  have hy : Integrable (fun x => f (t*x) ^ 2) μ := hdom.mono' hmeas (Filter.Eventually.of_forall
    fun x => by simpa only [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg (f (t*x)))] using hmaj x)
  refine ⟨hy, ?_, ?_⟩
  · have hin := (integrable_const (μ := μ) ((c*a)^2)).indicator hE
    have low (x : ℝ) : E.indicator (fun _ => (c*a)^2) x ≤ f (t*x)^2 := by
      by_cases hx : x ∈ E
      · rw [Set.indicator_of_mem hx, ← sq_abs (f _)]
        obtain ⟨b,z,hb,hz,hA,rfl⟩ := mass x hx
        exact pow_le_pow_left₀ (mul_nonneg hc.le (Real.rpow_nonneg ht.le _)) (lo b z hb hz hA) _
      · rw [Set.indicator_of_notMem hx]
        exact sq_nonneg _
    apply le_trans _ (integral_mono hin hy low)
    rw [integral_indicator hE, setIntegral_const, smul_eq_mul, mul_pow, ← mul_assoc]
    exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hm (sq_nonneg _)) (sq_nonneg _)
  · apply (integral_mono hy hdom hmaj).trans
    rw [integral_const_mul, mul_pow, mul_right_comm (K^2)]
    exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hu (sq_nonneg _)) (sq_nonneg _)

theorem chart_transfer_scaling_holds : chart_transfer_scaling := by
  intro N a s d hN
  simp only [scale, one_mul, Real.rpow_add hN, Real.rpow_mul hN.le]

theorem chart_transfer_unit_holds : chart_transfer_unit := by
  intro f ν μ _ _ h hlim
  refine ⟨_, _, half_pos h, show 0 < 2 * (∫ x, f x ^ 2 ∂ν) by positivity, ?_⟩
  exact ((hlim.eventually (lt_mem_nhds (half_lt_self h))).and
    (hlim.eventually (gt_mem_nhds (show (∫ x, f x ^ 2 ∂ν) < 2 * (∫ x, f x ^ 2 ∂ν) by linarith)))).mono
    fun _ e => ⟨e.1.le, e.2.le⟩

end TensorEngine
