import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Leverage
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Likelihood
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Truncation

open MeasureTheory Filter Set
open scoped Matrix RealInnerProductSpace
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open TensorEngine.Gaussian.AdaptiveQueries

/-- Lift an almost-everywhere section moment bound to a product measure. -/
lemma eLpNorm_prod_le_of_section {U G : Type*} [MeasurableSpace U] [MeasurableSpace G]
    (μ : Measure U) (ν : Measure G) [SFinite ν] {p : ℝ} (hp : 0 < p)
    {f : U × G → ℝ} {b : U → ℝ} (hf : Measurable f) (hb : Measurable b)
    (hb₀ : ∀ u, 0 ≤ b u)
    (h : ∀ᵐ u ∂μ, eLpNorm (fun g => f (u,g)) (ENNReal.ofReal p) ν ≤ ENNReal.ofReal (b u)) :
    eLpNorm f (ENNReal.ofReal p) (μ.prod ν) ≤ eLpNorm b (ENNReal.ofReal p) μ := by
  have hp' : ENNReal.ofReal p ≠ 0 := (ENNReal.ofReal_pos.2 hp).ne'
  rw [eLpNorm_eq_lintegral_rpow_enorm_toReal hp' ENNReal.ofReal_ne_top hf.aestronglyMeasurable,
    eLpNorm_eq_lintegral_rpow_enorm_toReal hp' ENNReal.ofReal_ne_top hb.aestronglyMeasurable,
    ENNReal.toReal_ofReal hp.le]
  refine ENNReal.rpow_le_rpow ?_ (by positivity)
  rw [lintegral_prod _ (hf.enorm.pow_const p).aemeasurable]
  refine lintegral_mono_ae (h.mono fun u hu => ?_)
  have hm : Measurable (fun g => f (u,g)) := hf.comp measurable_prodMk_left
  rw [eLpNorm_eq_eLpNorm' hp' ENNReal.ofReal_ne_top hm.aestronglyMeasurable,
    ENNReal.toReal_ofReal hp.le] at hu
  rw [lintegral_rpow_enorm_eq_rpow_eLpNorm' hp, Real.enorm_of_nonneg (hb₀ u)]
  exact ENNReal.rpow_le_rpow hu hp.le

/-- Square-sum synthesis pays the square root of the number of coefficients. -/
lemma eLpNorm_sqrt_sum_sq_le {Ω I : Type*} [MeasurableSpace Ω] [Fintype I]
    (μ : Measure Ω) {p : ℝ} (hp : 2 ≤ p) {f : I → Ω → ℝ}
    (hf : ∀ i, Measurable (f i)) {C : ℝ} (hC : 0 ≤ C)
    (h : ∀ i, eLpNorm (f i) (ENNReal.ofReal p) μ ≤ ENNReal.ofReal C) :
    eLpNorm (fun x => Real.sqrt (∑ i, (f i x)^2)) (ENNReal.ofReal p) μ ≤
      ENNReal.ofReal (Real.sqrt (Fintype.card I) * C) := by
  let g := fun x => Real.sqrt (∑ i, (f i x)^2)
  have hg : Measurable g := (Finset.measurable_sum _ fun i _ => (hf i).pow_const 2).sqrt
  have hp₂ : 1 ≤ p / 2 := by linarith
  have hP : ENNReal.ofReal (p / 2) * ENNReal.ofReal 2 = ENNReal.ofReal p := by
    rw [← ENNReal.ofReal_mul (by linarith : 0 ≤ p / 2)]
    congr 1
    ring
  have hpow {F : Ω → ℝ} (hm : Measurable F) :
      eLpNorm (fun x => F x ^ 2) (ENNReal.ofReal (p / 2)) μ =
        eLpNorm F (ENNReal.ofReal p) μ ^ 2 := by
    have h' := eLpNorm_norm_rpow (μ := μ) (p := ENNReal.ofReal (p / 2)) F hm.aestronglyMeasurable
      (by norm_num : (0 : ℝ) < 2)
    rw [hP] at h'
    simpa only [show (2 : ℝ) = (2 : ℕ) from rfl, Real.rpow_natCast, ENNReal.rpow_natCast,
      Real.norm_eq_abs, sq_abs] using h'
  have hg₂ : (fun x => g x ^ 2) = fun x => ∑ i, (f i x)^2 := by
    funext x
    exact Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hpow_le : eLpNorm g (ENNReal.ofReal p) μ ^ 2 ≤
      ENNReal.ofReal (Real.sqrt (Fintype.card I) * C) ^ 2 := by
    rw [← hpow hg, hg₂]
    change eLpNorm (fun x => ∑ i, (f i x)^2) (ENNReal.ofReal (p / 2)) μ ≤ _
    rw [show (fun x => ∑ i, (f i x)^2) = ∑ i, (fun x => (f i x)^2) by
      funext x
      rw [Finset.sum_apply]]
    refine (eLpNorm_sum_le (ENNReal.one_le_ofReal.2 hp₂)).trans ?_
    calc
      _ ≤ ∑ _i : I, ENNReal.ofReal C ^ 2 := Finset.sum_le_sum fun i _ =>
        (hpow (hf i)).trans_le (pow_le_pow_left' (h i) 2)
      _ = _ := by
        rw [← ENNReal.ofReal_pow hC, ← ENNReal.ofReal_sum_of_nonneg (fun _ _ => sq_nonneg C),
          Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← ENNReal.ofReal_pow (by positivity),
          mul_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
  have h' := ENNReal.rpow_le_rpow hpow_le (by norm_num : 0 ≤ (1 / 2 : ℝ))
  rwa [← ENNReal.rpow_natCast, ← ENNReal.rpow_natCast, ← ENNReal.rpow_mul, ← ENNReal.rpow_mul,
    show ((2 : ℕ) : ℝ) * (1/2) = 1 by norm_num, ENNReal.rpow_one, ENNReal.rpow_one] at h'

/-- A common frame envelope and coordinate moment bounds give the synthesis moment. -/
lemma eLpNorm_frame_synthesis_le {Ω I H : Type*} [MeasurableSpace Ω] [Fintype I]
    [NormedAddCommGroup H] [NormedSpace ℝ H] [MeasurableSpace H] [BorelSpace H]
    [SecondCountableTopology H] (μ : Measure Ω) {p : ℝ} (hp : 1 ≤ p)
    {w : I → Ω → ℝ} {V : I → Ω → H} {f : Ω → ℝ} (hw : ∀ i, Measurable (w i))
    (hV : ∀ i, Measurable (V i)) (hf : Measurable f)
    {S C_f C_w : ℝ} (hS : 0 ≤ S) (hC_f : 0 ≤ C_f) (hC_w : 0 ≤ C_w)
    (hframe : ∀ z, ‖∑ i, w i z • V i z‖ ≤
      S * (f z * Real.sqrt (∑ i, (w i z)^2)))
    (hfb : eLpNorm f (ENNReal.ofReal (2*p)) μ ≤ ENNReal.ofReal C_f)
    (hwb : ∀ i, eLpNorm (w i) (ENNReal.ofReal (2*p)) μ ≤ ENNReal.ofReal C_w) :
    eLpNorm (fun z => ∑ i, w i z • V i z) (ENNReal.ofReal p) μ ≤
      ENNReal.ofReal (S * (C_f * (Real.sqrt (Fintype.card I) * C_w))) := by
  let q := ENNReal.ofReal p
  let g := fun z => Real.sqrt (∑ i, (w i z)^2)
  have hg : Measurable g := (Finset.measurable_sum _ fun i _ => (hw i).pow_const 2).sqrt
  have hsum : Measurable (fun z => ∑ i, w i z • V i z) :=
    Finset.measurable_sum _ fun i _ => (hw i).smul (hV i)
  have hgb := eLpNorm_sqrt_sum_sq_le μ (show 2 ≤ 2*p by linarith) hw hC_w hwb
  have h2r : ENNReal.ofReal (2 * p) = 2 * q := by
    unfold q
    rw [ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_ofNat]
  have : ENNReal.HolderTriple (2*q) (2*q) q := ⟨by
    rw [ENNReal.mul_inv (Or.inl two_ne_zero) (Or.inl ENNReal.ofNat_ne_top), ← add_mul,
      ENNReal.inv_two_add_inv_two, one_mul]⟩
  have hnorm := eLpNorm_mono_real (μ := μ) (p := q) hsum.aestronglyMeasurable hframe
  change _ ≤ eLpNorm (S • (f * g)) q μ at hnorm
  rw [eLpNorm_const_smul, Real.enorm_of_nonneg hS] at hnorm
  refine hnorm.trans ?_
  have hb : eLpNorm (f * g) q μ ≤ eLpNorm f (2*q) μ * eLpNorm g (2*q) μ :=
    eLpNorm_smul_le_mul_eLpNorm hf.aestronglyMeasurable hg.aestronglyMeasurable
  rw [← h2r] at hb
  refine (mul_le_mul' le_rfl (hb.trans (mul_le_mul' hfb hgb))).trans_eq ?_
  rw [← ENNReal.ofReal_mul hC_f, ← ENNReal.ofReal_mul hS]

lemma abs_integral_inner_le_eLpNorm {Ω H : Type*} [MeasurableSpace Ω]
    [NormedAddCommGroup H] [InnerProductSpace ℝ H] {μ : Measure Ω}
    {p q : ℝ} (hpq : p.HolderConjugate q) {f g : Ω → H}
    (hf : MemLp f (ENNReal.ofReal p) μ) (hg : MemLp g (ENNReal.ofReal q) μ) :
    |∫ x, ⟪f x, g x⟫ ∂μ| ≤
      (eLpNorm f (ENNReal.ofReal p) μ * eLpNorm g (ENNReal.ofReal q) μ).toReal := by
  haveI := hpq.ennrealOfReal
  have hm : AEStronglyMeasurable (fun x => ⟪f x, g x⟫) μ :=
    hf.aestronglyMeasurable.inner hg.aestronglyMeasurable
  have hl : eLpNorm (fun x => ⟪f x, g x⟫) 1 μ ≤
      eLpNorm f (ENNReal.ofReal p) μ * eLpNorm g (ENNReal.ofReal q) μ := by
    refine (eLpNorm_mono_real hm (fun x => by
      simpa only [Real.norm_eq_abs] using abs_real_inner_le_norm (f x) (g x))).trans ?_
    have he := eLpNorm_smul_le_mul_eLpNorm
      (p := ENNReal.ofReal p) (q := ENNReal.ofReal q) (r := 1)
      hf.aestronglyMeasurable.norm hg.aestronglyMeasurable.norm
    change eLpNorm (fun x => ‖f x‖ * ‖g x‖) 1 μ ≤ _ at he
    rwa [eLpNorm_norm _ hf.aestronglyMeasurable, eLpNorm_norm _ hg.aestronglyMeasurable] at he
  have hfin := ENNReal.mul_ne_top hf.eLpNorm_ne_top hg.eLpNorm_ne_top
  have hi : Integrable (fun x => ⟪f x, g x⟫) μ :=
    memLp_one_iff_integrable.1 (lt_of_le_of_lt hl (lt_top_iff_ne_top.2 hfin))
  have he : ENNReal.ofReal (∫ x, |⟪f x, g x⟫| ∂μ) = eLpNorm (fun x => ⟪f x, g x⟫) 1 μ := by
    rw [eLpNorm_one_eq_lintegral_enorm hm, ofReal_integral_eq_lintegral_ofReal hi.abs
      (ae_of_all _ fun _ => abs_nonneg _)]
    exact lintegral_congr fun _ => (Real.enorm_eq_ofReal_abs _).symm
  refine abs_integral_le_integral_abs.trans ?_
  have hh := ENNReal.toReal_mono hfin (he.trans_le hl)
  rwa [ENNReal.toReal_ofReal (integral_nonneg fun _ => abs_nonneg _)] at hh

open OuterAS OuterRate

variable {M V d n K : ℕ}

lemma measurable_likelihood_derivative {Ω : Type*} [MeasurableSpace Ω] (b : ℝ)
    {z l v : Ω → ℝ} (hz : Measurable z) (hl : Measurable l) (hv : Measurable v)
    (j : ℕ) (hj : j ≤ 2) :
    Measurable (fun ω => iteratedDeriv j (likelihood b (z ω) (l ω)) (v ω)) := by
  have hL : Measurable (fun ω => likelihood b (z ω) (l ω) (v ω)) :=
    (((hv.mul hz).div_const b).sub (((hv.pow_const 2).mul hl).div_const (2*b^2))).exp
  have hS : Measurable (fun ω => scoreSlope b (z ω) (l ω) (v ω)) :=
    (hz.div_const b).sub ((hv.mul hl).div_const (b^2))
  interval_cases j
  · simpa only [iteratedDeriv_zero] using hL
  · simp only [iteratedDeriv_one, (hasDerivAt_likelihood _ _ _ _).deriv]
    exact hL.mul hS
  · simp only [likelihood_second]
    exact hL.mul ((hS.pow_const 2).sub (hl.div_const (b^2)))

/-- Apply the projected likelihood bound on the section with mark and base held fixed. -/
lemma likelihood_derivative_program_lp (P : PrimitiveProgram M V d) (c : Fin d → ℝ)
    (x₀ : Inputs V n) (m : Entries M n) {b B L : ℝ}
    (hb : 0 < b) (hL : 0 < L) (e : Idx M n) {r : ℝ} (hr : 1 ≤ r) (hB : 0 ≤ B)
    (j : ℕ) (hj : j ≤ 2) (v : ℝ) (hv : |v| * (Real.sqrt L / b) ≤ B) :
    eLpNorm (fun G =>
      let s := matMulOutputs P K c (x₀, m + b • G)
      let Q := observedProjection P c x₀ s
      (goodLeverage P c L).indicator
        (fun _ => iteratedDeriv j (likelihood b (observedScore Q G e) (leverageOf Q e)) v) (x₀,s))
      (ENNReal.ofReal r) (stdG (Idx M n)) ≤
    ENNReal.ofReal (likelihoodMomentConstant B r * (Real.sqrt L / b)^j) := by
  let decode : History n K → Rows n K := fun h i k => h (finProdFinEquiv (k,i))
  have hdecode : Measurable decode := measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun k =>
    measurable_pi_apply (finProdFinEquiv (k,i))
  have hinv (h : History n K) : flattenHistory (decode h) = h := by
    funext i
    change h (finProdFinEquiv (finProdFinEquiv.symm i)) = h i
    rw [Equiv.apply_symm_apply]
  have hleft (s : Rows n K) : decode (flattenHistory s) = s := by
    funext i k
    simp [flattenHistory, decode]
  let D : Set (History n K) := (fun h => (x₀, decode h)) ⁻¹' goodLeverage (K := K) P c L
  have hD : MeasurableSet D :=
    (measurable_const.prodMk hdecode) (measurableSet_goodLeverage P c n K L)
  have hsub (h : History n K) (hh : h ∈ D) :
      leverageOf (projection (programQueries P K n c) x₀ (K*n) h) e ≤ L := by
    have hmem : ∀ j : Idx M n, leverage P c x₀ (decode h) j ≤ L := hh
    have hle := hmem e
    change leverageOf (projection (programQueries P K n c) x₀ (K*n) (flattenHistory (decode h))) e ≤ L at hle
    rwa [hinv] at hle
  have H := likelihood_derivative_lp_uniform (programQueries P K n c) x₀ m hb hL (K*n) e D hD
    hsub hr hB j hj v hv
  convert H using 2
  funext G
  let s := matMulOutputs P K c (x₀, m + b • G)
  have he : observe (programQueries P K n c) x₀ (m + b • G) (K*n) = flattenHistory s :=
    observe_program P K c (x₀, m + b • G)
  change (goodLeverage P c L).indicator _ (x₀,s) =
    D.indicator _ (observe (programQueries P K n c) x₀ (m + b • G) (K*n))
  rw [he]
  have hmem : flattenHistory s ∈ D ↔ (x₀,s) ∈ goodLeverage P c L := by
    change (x₀, decode (flattenHistory s)) ∈ goodLeverage P c L ↔ (x₀,s) ∈ goodLeverage P c L
    rw [hleft]
  by_cases hs : (x₀,s) ∈ goodLeverage P c L
  · rw [Set.indicator_of_mem hs, Set.indicator_of_mem (hmem.2 hs)]
    rfl
  · rw [Set.indicator_of_notMem hs, Set.indicator_of_notMem (fun hh => hs (hmem.1 hh))]

lemma truncated_draw_entry_bound (E : EntryLaws M) (V : ℕ) {ρ : ℝ} (hρ : 0 < ρ) :
    ∀ᶠ n : ℕ in atTop, ∀ e, ∀ᵐ x ∂drawLaw (truncated E ρ) V n, |x.2 e| ≤ (n : ℝ)^ρ := by
  filter_upwards [truncEntry_eventually_bounded E hρ] with n hn e
  let E' := truncated E ρ
  have hm : MeasurePreserving (fun x : PrimitiveDraw M V n => x.2 e)
      (drawLaw E' V n) (E'.law n e) :=
    (measurePreserving_eval (E'.law n) e).comp measurePreserving_snd
  have ha : ∀ᵐ x ∂(E'.law n e), |x| ≤ (n : ℝ)^ρ := hn e
  rw [← hm.map_eq] at ha
  exact ae_of_ae_map hm.measurable.aemeasurable ha

lemma stopAngle_cos_lower {n : ℕ} (hn : 1 ≤ n) {κ : ℝ} (hκ : κ < 1 / 2)
    {θ : ℝ} (hθ : θ ∈ Icc 0 (stopAngle κ n)) :
    (n : ℝ)^(-(1 / 2 : ℝ) + κ) ≤ Real.cos θ := by
  let b := (n : ℝ)^(-(1 / 2 : ℝ) + κ)
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hb : 0 ≤ b := Real.rpow_nonneg (Nat.cast_nonneg n) _
  have hbu : b ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos hn' (by linarith)
  have hc : Real.cos (stopAngle κ n) = b := Real.cos_arccos (by linarith) hbu
  exact hc.symm.le.trans (Real.cos_le_cos_of_nonneg_of_le_pi hθ.1 (Real.arccos_le_pi _) hθ.2)

lemma entry_weight_lp (E : EntryLaws M) {p : ℝ} (hp : 1 ≤ p) (D : ℕ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ n e,
      eLpNorm (fun u : ℝ => (1 + |u|)^D) (ENNReal.ofReal p) (E.law n e) ≤ ENNReal.ofReal C := by
  rcases Nat.eq_zero_or_pos D with rfl | hD
  · refine ⟨1, zero_le_one, fun n e => ?_⟩
    simp only [pow_zero]
    rw [eLpNorm_const' _ (ENNReal.ofReal_pos.2 (zero_lt_one.trans_le hp)).ne' ENNReal.ofReal_ne_top,
      measure_univ, ENNReal.one_rpow, mul_one, Real.enorm_of_nonneg zero_le_one]
  have hD' : 0 < (D : ℝ) := by exact_mod_cast hD
  have hpD : 1 ≤ p * D := one_le_mul_of_one_le_of_one_le hp (by exact_mod_cast hD)
  obtain ⟨C, hC, h⟩ := entry_lp E hpD
  refine ⟨(1+C)^D, by positivity, fun n e => ?_⟩
  let μ := E.law n e
  let g : ℝ → ℝ := fun u => 1 + |u|
  have hg : Measurable g := measurable_id.abs.const_add 1
  have he : (fun u : ℝ => (1 + |u|)^D) = fun u => ‖g u‖^(D : ℝ) := by
    funext u
    rw [Real.rpow_natCast, Real.norm_of_nonneg (by dsimp [g]; positivity)]
  rw [he, eLpNorm_norm_rpow _ hg.aestronglyMeasurable hD',
    ← ENNReal.ofReal_mul (zero_le_one.trans hp), ENNReal.rpow_natCast,
    ENNReal.ofReal_pow (by positivity : 0 ≤ 1+C)]
  apply pow_le_pow_left'
  have hg' : g = (fun _ => (1 : ℝ)) + (fun u => ‖(id : ℝ → ℝ) u‖) := rfl
  rw [hg']
  refine (eLpNorm_add_le (ENNReal.one_le_ofReal.2 hpD)).trans ?_
  rw [eLpNorm_norm _ aestronglyMeasurable_id,
    ENNReal.ofReal_add zero_le_one hC]
  refine add_le_add ?_ (h n e)
  rw [eLpNorm_const' _ (ENNReal.ofReal_pos.2 (zero_lt_one.trans_le hpD)).ne' ENNReal.ofReal_ne_top,
    measure_univ, ENNReal.one_rpow, mul_one, Real.enorm_of_nonneg zero_le_one]

/-- After synthesis, cancelling width powers leaves only the projected secant cost. -/
lemma synthesis_power_bound {N b γ : ℝ} (hN : 1 ≤ N) (hb : 0 < b) (hb' : b ≤ 1)
    (hγ : 0 ≤ γ) {h i : ℕ} (hi : i ≤ h) (hi₂ : i ≤ 2) :
    N^(-(h : ℝ)/2) * (N^(-(1/2 : ℝ)+γ)/b)^(2-i) * N ≤ N^(2*γ)/b^2 := by
  have hN₀ : 0 < N := zero_lt_one.trans_le hN
  have hm : N^(-(h : ℝ)/2) ≤ N^(-(i : ℝ)/2) := by
    apply Real.rpow_le_rpow_of_exponent_le hN
    have hi' : (i : ℝ) ≤ h := by exact_mod_cast hi
    linarith
  have hs : 1 ≤ N^γ/b := (le_div_iff₀ hb).2 (by simpa only [one_mul] using hb'.trans (Real.one_le_rpow hN hγ))
  have hsplit : N^(-(1/2 : ℝ)+γ)/b = N^(-(1/2 : ℝ)) * (N^γ/b) := by
    rw [Real.rpow_add hN₀, mul_div_assoc]
  have hcancel : N^(-(i : ℝ)/2) * (N^(-(1/2 : ℝ)))^(2-i) * N = 1 := by
    have hcast : ((2-i : ℕ) : ℝ) = 2 - (i : ℝ) := Nat.cast_sub hi₂
    calc
      _ = N^(-(i : ℝ)/2 + -(1/2 : ℝ)*(2-i)) * N := by
        rw [← Real.rpow_natCast (N^(-(1/2 : ℝ))) (2-i), ← Real.rpow_mul hN₀.le,
          ← Real.rpow_add hN₀, hcast]
      _ = N^(-(i : ℝ)/2 + -(1/2 : ℝ)*(2-i) + 1) := by
        rw [Real.rpow_add hN₀ (-(i : ℝ)/2 + -(1/2 : ℝ)*(2-i)) 1, Real.rpow_one]
      _ = 1 := by
        rw [show -(i : ℝ)/2 + -(1/2 : ℝ)*(2-i) + 1 = 0 by ring, Real.rpow_zero]
  calc
    _ ≤ N^(-(i : ℝ)/2) * (N^(-(1/2 : ℝ)+γ)/b)^(2-i) * N := by gcongr
    _ = (N^(-(i : ℝ)/2) * (N^(-(1/2 : ℝ)))^(2-i) * N) * (N^γ/b)^(2-i) := by
      rw [hsplit, mul_pow]
      ring
    _ ≤ (N^γ/b)^2 := by
      rw [hcancel, one_mul]
      exact pow_le_pow_right₀ hs (Nat.sub_le _ _)
    _ = _ := by
      rw [div_pow, ← Real.rpow_natCast (N^γ) 2, ← Real.rpow_mul hN₀.le]
      congr 2
      push_cast
      ring

lemma sqrt_stopLeverage {n : ℕ} {C γ : ℝ} (hC : 0 ≤ C) :
    Real.sqrt (C * (n : ℝ)^(-1+2*γ)) = Real.sqrt C * (n : ℝ)^(-(1/2 : ℝ)+γ) := by
  rw [Real.sqrt_mul hC]
  congr 1
  rw [Real.sqrt_eq_rpow, ← Real.rpow_mul (Nat.cast_nonneg n)]
  congr 1
  ring

/-- The weighted Taylor coefficient has a moment bound at the common Gaussian base. -/
def taylorWeight (a r u : ℝ) (h i : ℕ) : ℝ :=
  (Nat.choose 2 i : ℝ) * (h.descFactorial i : ℝ) *
    (u * (a*u)^2 * (1-r) - a*(a*u)) * ((r-1)*(a*u))^(h-i)

private lemma taylorWeight_abs_le {a r : ℝ} (ha : |a| ≤ 1) (hr : r ∈ Icc 0 1)
    (u : ℝ) (h i : ℕ) :
    |taylorWeight a r u h i| ≤ (2 * (Nat.choose 2 i : ℝ) * (h.descFactorial i : ℝ)) *
      (1+|u|)^(3 + (h-i)) := by
  have hx : |a*u| ≤ |u| := by
    rw [abs_mul]
    exact mul_le_of_le_one_left (abs_nonneg _) ha
  have hr₁ : |1-r| ≤ 1 := by rw [abs_of_nonneg (sub_nonneg.2 hr.2)]; linarith [hr.1]
  have hr₂ : |r-1| ≤ 1 := by rw [abs_of_nonpos (sub_nonpos.2 hr.2)]; linarith [hr.1]
  have hv : |(r-1)*(a*u)| ≤ 1 + |u| := by
    rw [abs_mul]
    exact (mul_le_of_le_one_left (abs_nonneg _) hr₂).trans (hx.trans (by linarith))
  have hf : |u * (a*u)^2 * (1-r) - a*(a*u)| ≤ 2 * (1 + |u|)^3 := by
    refine (abs_sub _ _).trans ?_
    rw [abs_mul, abs_mul, abs_mul, abs_pow]
    have h₀ : |u| * |a*u|^2 * |1-r| ≤ |u|^3 := by
      calc
        _ ≤ |u| * |u|^2 * 1 := by gcongr
        _ = _ := by ring
    have h₁ : |a| * |a*u| ≤ |u| := (mul_le_of_le_one_left (abs_nonneg _) ha).trans hx
    refine (add_le_add h₀ h₁).trans ?_
    have hp : |u|^3 ≤ (1+|u|)^3 := pow_le_pow_left₀ (abs_nonneg _) (by linarith) _
    have hp' : |u| ≤ (1+|u|)^3 := (le_add_of_nonneg_left zero_le_one).trans
      (le_self_pow₀ (le_add_of_nonneg_right (abs_nonneg _)) (by norm_num))
    linarith
  have hv' : |r-1| * (|a| * |u|) ≤ 1+|u| := by simpa only [abs_mul] using hv
  unfold taylorWeight
  simp only [abs_mul, abs_pow, Nat.abs_cast]
  calc
    _ ≤ ((Nat.choose 2 i : ℝ) * (h.descFactorial i : ℝ)) *
          (2*(1+|u|)^3) * (1+|u|)^(h-i) := by gcongr
    _ = _ := by rw [pow_add]; ring

def weightedScore (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (L θ r : ℝ)
    (h i : ℕ) (e : Idx M n) (z : MixDraw M V n) : ℝ :=
  let a := Real.sin θ
  let b := Real.cos θ
  let u := z.1.2 e
  let v := (r-1)*(a*u)
  let Y := mixDraw θ z
  let s := (Y.1, matMulOutputs P K c Y)
  let Q := observedProjection P c s.1 s.2
  (goodLeverage P c L).indicator (fun _ => taylorWeight a r u h i *
    iteratedDeriv (2-i) (likelihood b (observedScore Q z.2 e) (leverageOf Q e)) v) s

lemma measurable_weightedScore (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (L θ r : ℝ)
    (h i : ℕ) (e : Idx M n) : Measurable (weightedScore (K := K) P c L θ r h i e) := by
  let a := Real.sin θ
  let b := Real.cos θ
  let u := fun z : MixDraw M V n => z.1.2 e
  let v := fun z : MixDraw M V n => (r-1)*(a*u z)
  let Y := mixDraw (M := M) (V := V) (n := n) θ
  let s := fun z : MixDraw M V n => ((Y z).1, matMulOutputs P K c (Y z))
  let Q := fun z : MixDraw M V n => observedProjection P c (s z).1 (s z).2
  have hY : Measurable Y := measurable_fst.fst.prodMk
    ((measurable_fst.snd.const_smul a).add (measurable_snd.const_smul b))
  have hs : Measurable s := (measurable_fst.prodMk (measurable_matMulOutputs P K c n)).comp hY
  have hQ (j k : Idx M n) : Measurable fun z => Q z j k :=
    ((measurable_pi_apply k).comp ((measurable_pi_apply j).comp
      (measurable_observedProjection P K n c))).comp hs
  have hscore : Measurable (fun z : MixDraw M V n => observedScore (Q z) z.2 e) :=
    (measurable_pi_apply e).comp (measurable_mv hQ measurable_snd)
  have hlev : Measurable (fun z : MixDraw M V n => leverageOf (Q z) e) :=
    measurable_dot (measurable_mv hQ measurable_const) (measurable_mv hQ measurable_const)
  have hu : Measurable u := (measurable_pi_apply e).comp measurable_fst.snd
  have hv : Measurable v := (hu.const_mul a).const_mul (r-1)
  have hw : Measurable (fun z => taylorWeight a r (u z) h i) := by
    unfold taylorWeight
    exact ((((hu.mul ((hu.const_mul a).pow_const 2)).mul_const (1-r)).sub
      ((hu.const_mul a).const_mul a)).const_mul _).mul (hv.pow_const (h-i))
  have hf := (hw.mul (measurable_likelihood_derivative b hscore hlev hv (2-i) (Nat.sub_le _ _))).indicator
    (hs (measurableSet_goodLeverage P c n K L))
  convert hf using 1
  funext z
  by_cases hz : s z ∈ goodLeverage P c L <;> simp [weightedScore, s, u, v, Y, a, b, Q, hz]

lemma weightedScore_lp (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (E : EntryLaws M)
    {C₀ κ ρ γ p : ℝ} (hC₀ : 0 < C₀) (hκ' : κ < 1 / 2) (hρ : 0 < ρ)
    (hgap : ρ + γ < κ) (hp : 1 ≤ p) (h i : ℕ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ᶠ n in atTop, ∀ θ ∈ Icc 0 (stopAngle κ n), ∀ r ∈ Icc (0 : ℝ) 1,
      ∀ e : Idx M n,
        let L := C₀ * (n : ℝ)^(-1+2*γ)
        eLpNorm (weightedScore (K := K) P c L θ r h i e) (ENNReal.ofReal p) (mixLaw (truncated E ρ) V n) ≤
          ENNReal.ofReal (C * (Real.sqrt L / Real.cos θ)^(2-i)) := by
  let E' := truncated E ρ
  let J := 3 + (h-i)
  let D : ℝ := 2 * (Nat.choose 2 i : ℝ) * (h.descFactorial i : ℝ)
  let M₀ := likelihoodMomentConstant (Real.sqrt C₀) p
  obtain ⟨C, hC, hEntry⟩ := entry_weight_lp E' hp J
  have hD : 0 ≤ D := by dsimp [D]; positivity
  have hM : 0 ≤ M₀ := likelihoodMomentConstant_nonneg _ _
  refine ⟨D*M₀*C, by positivity, ?_⟩
  filter_upwards [eventually_ge_atTop (1 : ℕ), truncated_draw_entry_bound E V hρ] with n hn htr θ hθ r hr e
  dsimp only
  let a := Real.sin θ
  let b := Real.cos θ
  let L := C₀ * (n : ℝ)^(-1+2*γ)
  let σ := Real.sqrt L/b
  let μ := drawLaw E' V n
  let ν := stdG (Idx M n)
  have hn₀ : (0 : ℝ) < n := by exact_mod_cast zero_lt_one.trans_le hn
  have hn₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hlow : (n : ℝ)^(-(1/2 : ℝ)+κ) ≤ b := stopAngle_cos_lower hn hκ' hθ
  have hb : 0 < b := (Real.rpow_pos_of_pos hn₀ _).trans_le hlow
  have hL : 0 < L := mul_pos hC₀ (Real.rpow_pos_of_pos hn₀ _)
  have hσ : 0 ≤ σ := div_nonneg (Real.sqrt_nonneg _) hb.le
  let A := D*M₀*σ^(2-i)
  let envelope : PrimitiveDraw M V n → ℝ := fun t => A * (1+|t.2 e|)^J
  have hA : 0 ≤ A := by dsimp [A]; positivity
  have hTe : Measurable (fun t : PrimitiveDraw M V n => t.2 e) :=
    (measurable_pi_apply e).comp measurable_snd
  have hme : Measurable envelope := ((hTe.abs.const_add 1).pow_const J).const_mul A
  have hT : MeasurePreserving (fun t : PrimitiveDraw M V n => t.2 e) μ (E'.law n e) :=
    (measurePreserving_eval (E'.law n) e).comp measurePreserving_snd
  have hw := measurable_weightedScore (K := K) P c L θ r h i e
  change eLpNorm (weightedScore (K := K) P c L θ r h i e) (ENNReal.ofReal p) (μ.prod ν) ≤ _
  refine (eLpNorm_prod_le_of_section μ ν (zero_lt_one.trans_le hp) hw hme
      (fun t => mul_nonneg hA (by positivity)) ?_).trans ?_
  · filter_upwards [htr e] with t ht
    let u := t.2 e
    let v := (r-1)*(a*u)
    let m : Entries M n := a • t.2
    have hav : |v| ≤ |u| := by
      unfold v
      rw [abs_mul, abs_mul]
      have hr' : |r-1| ≤ 1 := by rw [abs_of_nonpos (sub_nonpos.2 hr.2)]; linarith [hr.1]
      exact (mul_le_of_le_one_left (by positivity) hr').trans
        (mul_le_of_le_one_left (abs_nonneg _) (Real.abs_sin_le_one θ))
    have hvσ : |v| * σ ≤ Real.sqrt C₀ := by
      calc
        _ ≤ (n : ℝ)^ρ * (Real.sqrt L / (n : ℝ)^(-(1/2 : ℝ)+κ)) :=
          mul_le_mul (hav.trans ht) (div_le_div_of_nonneg_left (Real.sqrt_nonneg _)
            (Real.rpow_pos_of_pos hn₀ _) hlow) hσ (Real.rpow_nonneg hn₀.le _)
        _ = Real.sqrt C₀ * (n : ℝ)^(ρ+γ-κ) := by
          rw [sqrt_stopLeverage hC₀.le, mul_div_assoc, ← Real.rpow_sub hn₀,
            mul_left_comm ((n : ℝ)^ρ), ← Real.rpow_add hn₀]
          congr 2
          ring
        _ ≤ _ := mul_le_of_le_one_right (Real.sqrt_nonneg _)
          (Real.rpow_le_one_of_one_le_of_nonpos hn₁ (by linarith))
    let fG : Entries M n → ℝ := fun G =>
      let s := matMulOutputs P K c (t.1, m + b • G)
      let Q := observedProjection P c t.1 s
      (goodLeverage P c L).indicator
        (fun _ => iteratedDeriv (2-i) (likelihood b (observedScore Q G e) (leverageOf Q e)) v) (t.1,s)
    have he : (fun G => weightedScore (K := K) P c L θ r h i e (t,G)) =
        taylorWeight a r u h i • fG := by
      funext G
      let s := (t.1, matMulOutputs P K c (t.1, m + b • G))
      by_cases hs : s ∈ goodLeverage P c L <;>
        simp [weightedScore, fG, s, hs, mixDraw, m, a, b, u, v, Pi.smul_apply, smul_eq_mul]
    rw [he, eLpNorm_const_smul, Real.enorm_eq_ofReal_abs]
    have hs := likelihood_derivative_program_lp (K := K) P c t.1 m hb hL e hp
      (Real.sqrt_nonneg C₀) (2-i) (Nat.sub_le _ _) v hvσ
    change eLpNorm fG (ENNReal.ofReal p) ν ≤ ENNReal.ofReal (M₀*σ^(2-i)) at hs
    refine (mul_le_mul' (ENNReal.ofReal_le_ofReal (taylorWeight_abs_le (Real.abs_sin_le_one θ) hr u h i)) hs).trans_eq ?_
    rw [← ENNReal.ofReal_mul (by positivity : 0 ≤ D*(1+|u|)^J)]
    congr 1
    change (D*(1+|u|)^J)*(M₀*σ^(2-i)) = A*(1+|u|)^J
    unfold A
    ring
  · change eLpNorm envelope (ENNReal.ofReal p) μ ≤ _
    have he : envelope = A • (fun t : PrimitiveDraw M V n => (1+|t.2 e|)^J) := rfl
    rw [he, eLpNorm_const_smul, Real.enorm_of_nonneg hA]
    have hm := eLpNorm_comp_measurePreserving (((measurable_id.abs.const_add 1).pow_const J :
      Measurable (fun u : ℝ => (1+|u|)^J)).aestronglyMeasurable) hT (p := ENNReal.ofReal p)
    change eLpNorm (fun t : PrimitiveDraw M V n => (1+|t.2 e|)^J) _ _ = _ at hm
    rw [hm]
    refine (mul_le_mul' le_rfl (hEntry n e)).trans_eq ?_
    rw [← ENNReal.ofReal_mul hA]
    congr 1
    unfold A
    ring

end TensorEngine.Programs.OuterNG.Transcript
