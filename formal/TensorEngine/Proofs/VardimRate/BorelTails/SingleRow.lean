import TensorEngine.Proofs.VardimRate.BorelTails.Model
import TensorEngine.Proofs.VardimRate.StretchedWitness
import TensorEngine.Proofs.Programs.Measurable.Subquad
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- A single square fresh Gaussian column with an arbitrary scalar test. -/
abbrev oneRow (c : C) (f : ℝ → ℝ) : Observable C := ⟨onesSpec c, 1, c, fun u => f (u 0)⟩

/-- Scalar power readout. -/
def powerTest (b x : ℝ) : ℝ := |x| ^ b

/-- Positive controlled readout. -/
def expPowerTest (h B x : ℝ) : ℝ := Real.exp (B * |x| ^ h)

/-- Standard Gaussian mass on a short interval to the right of a large threshold. -/
lemma gaussian_short_interval (t : ℝ) (ht : 1 ≤ t) :
    ENNReal.ofReal ((Real.sqrt (2 * Real.pi))⁻¹ * t⁻¹ *
      Real.exp (-((t + t⁻¹)^2 / 2))) ≤ gaussianReal 0 1 (Set.Icc t (t + t⁻¹)) := by
  let g : ℝ := (Real.sqrt (2 * Real.pi))⁻¹
  let δ : ℝ := g * Real.exp (-((t + t⁻¹)^2 / 2))
  have ht₀ : 0 < t := zero_lt_one.trans_le ht
  have hg : 0 ≤ g := by
    dsimp [g]
    positivity
  have hδ : 0 ≤ δ := mul_nonneg hg (Real.exp_pos _).le
  rw [gaussianReal_apply _ one_ne_zero]
  calc
    _ = ∫⁻ _ in Set.Icc t (t+t⁻¹), ENNReal.ofReal δ := by
      rw [setLIntegral_const, Real.volume_Icc, add_sub_cancel_left, ← ENNReal.ofReal_mul hδ]
      congr 1
      dsimp [δ, g]
      ring
    _ ≤ _ := by
      simp only [gaussianPDF_def]
      refine setLIntegral_mono' measurableSet_Icc (fun x hx => ENNReal.ofReal_le_ofReal ?_)
      have hx₀ : 0 ≤ x := ht₀.le.trans hx.1
      have hs : x^2 ≤ (t+t⁻¹)^2 := pow_le_pow_left₀ hx₀ hx.2 2
      simp only [δ, g, gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero]
      exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (by linarith)) hg

omit [Fintype C] [Nonempty C] [DecidableEq C] in
/-- Concrete one-row witnesses meet the polynomial and controlled hypotheses. -/
lemma oneRow_polynomial (c : C) {q b : ℝ} (hq : 1 ≤ q) (hb : 0 ≤ b) :
    Polynomial (oneRow c (powerTest b)) q b ∧ (onesSpec c).Forward 1 := by
  have h₀ : Measurable (powerTest b) :=
    (continuous_abs.rpow_const (fun _ => Or.inr hb)).measurable
  refine ⟨⟨⟨fun _ _ _ _ _ => rfl, fun j _ =>
    (show Measurable (fun _ : Fin j → ℝ => (1 : ℝ) * 1) from measurable_const)⟩,
    fun _ _ => ⟨1, one_pos, fun u => ?_⟩, h₀.comp (measurable_pi_apply 0), ⟨1, one_pos, fun u => ?_⟩⟩,
    fun _ _ => rfl⟩
  · change |(1 : ℝ) * 1| ≤ 1 * (1 + ‖u‖)^q
    simpa only [mul_one, abs_one, one_mul] using
      (Real.one_le_rpow (by linarith [norm_nonneg u]) (le_trans zero_le_one hq))
  · change |(|u 0| ^ b)| ≤ 1 * (1 + ‖u‖)^b
    rw [abs_of_nonneg (Real.rpow_nonneg (abs_nonneg _) _), one_mul]
    exact Real.rpow_le_rpow (abs_nonneg _)
      ((Real.norm_eq_abs (u 0) ▸ norm_le_pi_norm u 0).trans (by linarith)) hb

omit [Fintype C] [Nonempty C] [DecidableEq C] in
lemma oneRow_controlled (c : C) {h B : ℝ} (hh : 0 < h) (hh₂ : h < 2) (hB : 0 < B) :
    ControlledAt (oneRow c (expPowerTest h B)) h ∧ (onesSpec c).Forward 1 ∧
      Integrable (expPowerTest h B) (gaussianReal 0 1) := by
  have hm : Measurable (expPowerTest h B) :=
    (Real.continuous_exp.comp ((continuous_abs.rpow_const (fun _ => Or.inr hh.le)).const_mul B)).measurable
  have hi : Integrable (expPowerTest h B) (gaussianReal 0 1) := by
    change Integrable (fun x : ℝ => Real.exp (B * |x| ^ h)) (gaussianReal 0 1)
    simpa only [pow_zero, one_mul] using Programs.Measurable.integrable_subquad 0 hB.le hh hh₂
  refine ⟨⟨⟨fun _ _ _ _ _ => rfl, fun j _ =>
    (show Measurable (fun _ : Fin j → ℝ => (1 : ℝ) * 1) from measurable_const)⟩,
    fun _ _ => ⟨1, one_pos, 1, one_pos, fun u => ?_⟩,
    hm.comp (measurable_pi_apply 0), ⟨1, one_pos, B, hB, fun u => ?_⟩⟩, fun _ _ => rfl, hi⟩
  · change |(1 : ℝ) * 1| ≤ 1 * Real.exp (1 * (1 + ‖u‖)^h)
    simp only [mul_one, abs_one, one_mul]
    exact Real.one_le_exp (Real.rpow_nonneg (by positivity) _)
  · change |Real.exp (B * |u 0|^h)| ≤ 1 * Real.exp (B * (1 + ‖u‖)^h)
    rw [abs_of_pos (Real.exp_pos _), one_mul]
    exact Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left
      (Real.rpow_le_rpow (abs_nonneg _)
        ((Real.norm_eq_abs (u 0) ▸ norm_le_pi_norm u 0).trans (by linarith)) hh.le) hB.le)

omit [Fintype C] [Nonempty C] in
lemma oneRow_center (c : C) (f : ℝ → ℝ) (hf : Measurable f) :
    center (oneRow c f) (fun _ => 1) = ∫ z, f z ∂gaussianReal 0 1 := by
  let S := onesSpec c
  let ρ : C → ℝ := fun _ => 1
  have hv : (S.stage ρ 1).hatCov 1 0 0 = 1 := by
    change (S.stage ρ 1).cov 0 0 = _
    rw [S.stage_succ_cov_new ρ 0 (Or.inl ⟨rfl, le_rfl⟩)]
    simp [Spec.sameClass, Spec.hatScale, Spec.inputClass, S, onesSpec, ρ, Stage.expect,
      Stage.input, Spec.rowInput]
  have hd : (S.stage ρ 1).hatCov 1 = Matrix.diagonal fun _ => 1 := by
    ext i j
    fin_cases i
    fin_cases j
    exact hv
  have hm := measurePreserving_eval_multivariateGaussian (μ := 0) (i := (0 : Fin 1))
    (hd ▸ Matrix.PosSemidef.diagonal fun _ => zero_le_one)
  simp only [PiLp.zero_apply, hv, Real.toNNReal_one] at hm
  have hlim : center (oneRow c f) ρ = ∫ z, f z ∂gaussianReal 0 1 := by
    have he (z : EuclideanSpace ℝ (Fin 1)) : S.realRow ρ 1 c z 0 = z 0 := by
      change (if S.outputClass 0 = c then
        S.row (S.stage ρ 1).coef (padHats z) 1 (Fin.last 0) else 0) = _
      rw [ite_eq_left (show S.outputClass 0 = c from rfl), Spec.row, Fin.snoc_last,
        Fin.sum_univ_zero, add_zero, padHats, dite_eq_left Nat.zero_lt_one, Fin.zero_eta]
    change (∫ z, f (S.realRow ρ 1 c z 0) ∂multivariateGaussian 0 ((S.stage ρ 1).hatCov 1)) = _
    simp_rw [he]
    rw [← integral_map hm.measurable.aemeasurable hf.aestronglyMeasurable, hm.map_eq]
  exact hlim

omit [Fintype C] [Nonempty C] in
/-- For a nonnegative integrable test, one exceptionally large row suffices for the whole average. -/
lemma oneRow_large (c : C) (f : ℝ → ℝ) (hf : Measurable f) (_hi : Integrable f (gaussianReal 0 1))
    (hf₀ : ∀ x, 0 ≤ f x) (n : C → ℕ) (hn : 0 < n c) (ε : ℝ) (_hε : 0 < ε) :
    gaussianReal 0 1 {x | (n c : ℝ) * ((∫ z, f z ∂gaussianReal 0 1) + ε) ≤ f x} ≤
      tail (oneRow c f) n (center (oneRow c f) (fun _ => 1)) ε := by
  let S := onesSpec c
  have hlim := oneRow_center c f hf
  let i : Fin (n c) := ⟨0, hn⟩
  let g (W : WIdx S n → ℝ) (j : Fin (n c)) := f (history S c (execute S n W 1) j 0)
  have hl := (measurePreserving_eval (fun _ : Fin (n c) => gaussianReal 0 1) i).comp
    (onesSpec_row_law c n hn)
  have hB : MeasurableSet {x | (n c : ℝ) * ((∫ z, f z ∂gaussianReal 0 1) + ε) ≤ f x} :=
    measurableSet_le measurable_const hf
  unfold tail
  rw [hlim, ← hl.measure_preimage hB.nullMeasurableSet]
  apply measure_mono
  intro W hW
  change (n c : ℝ) * ((∫ z, f z ∂gaussianReal 0 1) + ε) ≤ g W i at hW
  change ε ≤ |average (oneRow c f) n W - (∫ z, f z ∂gaussianReal 0 1)|
  refine le_trans ?_ (le_abs_self _)
  rw [le_sub_iff_add_le']
  change _ ≤ (∑ j, g W j) / (n c : ℝ)
  exact (le_div_iff₀' (Nat.cast_pos.2 hn)).2
    (hW.trans (Finset.single_le_sum (f := g W) (fun _ _ => hf₀ _) (Finset.mem_univ i)))

/-- The Gaussian interval estimate applied at the polynomial single-row threshold. -/
lemma gaussian_power_threshold (b : ℝ) (hb : 2 < b) (M : ℝ) (hM : 0 < M) :
    ∃ a > (0 : ℝ), ∃ k > (0 : ℝ), ∃ N : ℕ, ∀ n : ℕ, N ≤ n →
      ENNReal.ofReal (k * Real.exp (-(a * (n : ℝ) ^ (2 / b)))) ≤
        gaussianReal 0 1 {x | (n : ℝ) * M ≤ powerTest b x} := by
  have hb₀ : 0 < b := by linarith
  obtain ⟨N, hN⟩ := exists_nat_ge M⁻¹
  refine ⟨3 * M ^ (2/b), by positivity, (Real.sqrt (2*Real.pi))⁻¹, by positivity, N, ?_⟩
  intro n hn
  have hnM : 1 ≤ (n : ℝ)*M := by
    have he := mul_le_mul_of_nonneg_right (hN.trans (Nat.cast_le.2 hn)) hM.le
    rwa [inv_mul_cancel₀ hM.ne'] at he
  let t := ((n : ℝ)*M) ^ (1/b)
  have ht : 1 ≤ t := Real.one_le_rpow hnM (by positivity)
  have ht₀ : 0 < t := zero_lt_one.trans_le ht
  have hpow : t ^ b = (n : ℝ)*M := by
    dsimp [t]
    rw [← Real.rpow_mul (zero_le_one.trans hnM), one_div, inv_mul_cancel₀ hb₀.ne', Real.rpow_one]
  have hpow₂ : t^2 = (n : ℝ)^(2/b) * M^(2/b) := by
    dsimp [t]
    rw [← Real.rpow_natCast, ← Real.rpow_mul (zero_le_one.trans hnM)]
    norm_num only [Nat.cast_ofNat]
    rw [show 1 / b * 2 = 2 / b by ring, Real.mul_rpow (Nat.cast_nonneg _) hM.le]
  have he : (Real.sqrt (2*Real.pi))⁻¹ * Real.exp (-(3*t^2)) ≤
      (Real.sqrt (2*Real.pi))⁻¹ * t⁻¹ * Real.exp (-((t+t⁻¹)^2/2)) := by
    have hi : t⁻¹ ≤ t := (inv_le_one_of_one_le₀ ht).trans ht
    have ht' : t+t⁻¹ ≤ 2*t := by linarith
    have hsq := pow_le_pow_left₀ (by positivity : 0 ≤ t+t⁻¹) ht' 2
    have hlog : Real.log t ≤ t^2 := by
      nlinarith [Real.log_le_sub_one_of_pos ht₀, mul_le_mul_of_nonneg_right ht ht₀.le]
    rw [mul_assoc]
    apply mul_le_mul_of_nonneg_left _ (by positivity)
    calc
      Real.exp (-(3 * t^2)) ≤ Real.exp (-Real.log t + -((t+t⁻¹)^2/2)) :=
        Real.exp_le_exp.2 (by linarith)
      _ = _ := by rw [Real.exp_add, Real.exp_neg, Real.exp_log ht₀]
  have hsub : Set.Icc t (t+t⁻¹) ⊆ {x | (n : ℝ)*M ≤ powerTest b x} := by
    intro x hx
    rw [← hpow]
    exact Real.rpow_le_rpow ht₀.le (hx.1.trans (le_abs_self x)) hb₀.le
  have hh := (ENNReal.ofReal_le_ofReal he).trans ((gaussian_short_interval t ht).trans (measure_mono hsub))
  have heq : 3 * M ^ (2/b) * (n : ℝ) ^ (2/b) = 3*t^2 := by rw [hpow₂]; ring
  simpa only [← heq] using hh

lemma gaussian_exp_threshold (h B M a : ℝ) (hh : 0 < h) (hB : 0 < B) (hM : 0 < M)
    (ha : 1 / (2 * B ^ (2 / h)) < a) :
    ∃ N : ℕ, ∀ n : ℕ, N ≤ n →
      ENNReal.ofReal (Real.exp (-(a * logScale (2 / h) n))) ≤
        gaussianReal 0 1 {x | (n : ℝ) * M ≤ expPowerTest h B x} := by
  let b := (B⁻¹) ^ (1 / h)
  have hb : 0 < b := by
    unfold b
    positivity
  have hb₂ : b^2 < 2*a := by
    unfold b
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by positivity : 0 ≤ B⁻¹)]
    norm_num only [Nat.cast_ofNat]
    rw [show 1 / h * 2 = 2 / h by ring, Real.inv_rpow hB.le, ← one_div]
    rw [div_mul_eq_div_div_swap] at ha
    linarith
  obtain ⟨d, hbd, hd'⟩ := exists_between (Real.lt_sqrt_of_sq_lt hb₂)
  have hd := hb.trans hbd
  have hd₂ : d^2 < 2*a := (Real.lt_sqrt hd.le).1 hd'
  have hd₁ : 1 < B * d^h := by
    have he : b ^ h = B⁻¹ := by
      unfold b
      rw [← Real.rpow_mul (by positivity : 0 ≤ B⁻¹), one_div, inv_mul_cancel₀ hh.ne', Real.rpow_one]
    rw [← inv_lt_iff_one_lt_mul₀' hB, ← he]
    exact Real.rpow_lt_rpow hb.le hbd hh
  let g := (Real.sqrt (2 * Real.pi))⁻¹
  have hg : 0 < g := by
    unfold g
    positivity
  let L (n : ℕ) := Real.log (2 + (n : ℝ))
  let X (n : ℕ) := L n ^ (1 / h)
  have hL : Tendsto L atTop atTop := Real.tendsto_log_atTop.comp
    (tendsto_atTop_mono (fun n : ℕ => show (n : ℝ) ≤ 2 + n by linarith) tendsto_natCast_atTop_atTop)
  have hX : Tendsto X atTop atTop := (tendsto_rpow_atTop (by positivity : 0 < 1 / h)).comp hL
  apply eventually_atTop.1
  filter_upwards [eventually_gt_atTop 0,
    hL.eventually_ge_atTop (Real.log M / (B*d^h-1)),
    hX.eventually_ge_atTop (1/d), hX.eventually_ge_atTop (1 - Real.log g),
    hX.eventually_ge_atTop ((2*d+1)/(a-d^2/2))] with n hn hM' h₁ h₂ h₃
  let t := d * X n
  have ht : 1 ≤ t := (div_le_iff₀' hd).1 h₁
  have ht₀ := zero_lt_one.trans_le ht
  have hL₀ : 0 < L n := Real.log_pos (by linarith [Nat.cast_nonneg (α := ℝ) n])
  have hX₀ : 0 < X n := Real.rpow_pos_of_pos hL₀ _
  have hn₀ : 0 < (n : ℝ) := by exact_mod_cast hn
  have hsub : Set.Icc t (t+t⁻¹) ⊆ {x | (n : ℝ)*M ≤ expPowerTest h B x} := by
    intro x hx
    have he : t^h = d^h * L n := by
      unfold t X
      rw [Real.mul_rpow hd.le (by positivity), ← Real.rpow_mul hL₀.le, one_div,
        inv_mul_cancel₀ hh.ne', Real.rpow_one]
    change _ ≤ Real.exp _
    rw [← Real.log_le_iff_le_exp (by positivity : 0 < (n : ℝ)*M), Real.log_mul hn₀.ne' hM.ne']
    refine le_trans ?_ (mul_le_mul_of_nonneg_left
      (Real.rpow_le_rpow ht₀.le (hx.1.trans (le_abs_self x)) hh.le) hB.le)
    rw [he]
    have hlog : Real.log n ≤ L n := Real.log_le_log hn₀ (by linarith)
    linarith [(div_le_iff₀ (sub_pos.2 hd₁)).1 hM']
  refine le_trans (ENNReal.ofReal_le_ofReal ?_)
    ((gaussian_short_interval t ht).trans (measure_mono hsub))
  have hpow : logScale (2 / h) n = (X n)^2 := by
    change L n ^ (2 / h) = (L n ^ (1 / h))^2
    rw [← Real.rpow_natCast, ← Real.rpow_mul hL₀.le]
    norm_num only [Nat.cast_ofNat]
    rw [show 1 / h * 2 = 2 / h by ring]
  have hsq := pow_le_pow_left₀ (by positivity : 0 ≤ t+t⁻¹)
    (show t+t⁻¹ ≤ t+1 by linarith [inv_le_one_of_one_le₀ ht]) 2
  have hgap := mul_le_mul_of_nonneg_right
    ((div_le_iff₀ (by linarith : 0 < a-d^2/2)).1 h₃) hX₀.le
  have hgt : 0 < g * t⁻¹ := by positivity
  have hpos : 0 < g * t⁻¹ * Real.exp (-((t+t⁻¹)^2/2)) := mul_pos hgt (Real.exp_pos _)
  change _ ≤ g * t⁻¹ * Real.exp (-((t+t⁻¹)^2/2))
  rw [hpow, ← Real.log_le_log_iff (Real.exp_pos _) hpos, Real.log_exp,
    Real.log_mul hgt.ne' (Real.exp_pos _).ne', Real.log_exp,
    Real.log_mul hg.ne' (inv_pos.2 ht₀).ne', Real.log_inv t]
  have hlog := Real.log_le_sub_one_of_pos ht₀
  unfold t at hlog hsq ⊢
  linarith only [hlog, hsq, hgap, h₂]

/-- Integrability of polynomial powers and positivity of the unit-deviation threshold. -/
lemma power_center (b : ℝ) (hb : 2 < b) :
    Integrable (powerTest b) (gaussianReal 0 1) ∧ 0 < (∫ z, powerTest b z ∂gaussianReal 0 1) + 1 := by
  have hb₀ : 0 ≤ b := by linarith
  have hm := (memLp_id_gaussianReal (μ := (0 : ℝ)) (v := 1) b.toNNReal).integrable_norm_rpow'
  exact ⟨by
    change Integrable (fun x : ℝ => |x| ^ b) (gaussianReal 0 1)
    simpa [Real.norm_eq_abs, Real.coe_toNNReal b hb₀] using hm,
    add_pos_of_nonneg_of_pos (integral_nonneg fun _ => Real.rpow_nonneg (abs_nonneg _) _) one_pos⟩

omit [Fintype C] [Nonempty C] in
/-- The one-MatMul polynomial counterexample has at least the claimed single-row cost. -/
theorem vardim_borel_power_lower (c : C) (b : ℝ) (hb : 2 < b) :
    Polynomial (oneRow c (powerTest b)) 1 b ∧
    ∃ a > (0 : ℝ), ∃ k > (0 : ℝ), ∃ N : ℕ, ∀ n : C → ℕ, N ≤ n c →
      ENNReal.ofReal (k * Real.exp (-(a * (n c : ℝ) ^ (2 / b)))) ≤
        tail (oneRow c (powerTest b)) n (center (oneRow c (powerTest b)) (fun _ => 1)) 1 := by
  obtain ⟨hi, hM⟩ := power_center b hb
  obtain ⟨a, ha, k, hk, N, hN⟩ := gaussian_power_threshold b hb _ hM
  refine ⟨(oneRow_polynomial c le_rfl (by linarith)).1, a, ha, k, hk, max N 1, fun n hn => (hN _ ((le_max_left _ _).trans hn)).trans ?_⟩
  exact oneRow_large c _ (continuous_abs.rpow_const (fun _ => Or.inr (by linarith))).measurable hi (fun x => Real.rpow_nonneg (abs_nonneg x) _)
    n ((le_max_right N 1).trans hn) 1 one_pos

/-- A positive centre threshold for the controlled one-row event. -/
lemma controlled_threshold_pos (h B : ℝ) :
    0 < (∫ z, expPowerTest h B z ∂gaussianReal 0 1) + 1 := by
  exact add_pos_of_nonneg_of_pos (integral_nonneg fun _ => (Real.exp_pos _).le) one_pos

omit [Fintype C] [Nonempty C] in
/-- Logarithmic power sharpness already at one MatMul, with exponent cost tending to zero as B grows. -/
theorem vardim_borel_controlled_lower (c : C) (h B a : ℝ) (hh : 0 < h) (hh₂ : h < 2)
    (hB : 0 < B) (ha : 1 / (2 * B ^ (2 / h)) < a) :
    ControlledAt (oneRow c (expPowerTest h B)) h ∧
    ∃ N : ℕ, ∀ n : C → ℕ, N ≤ n c →
      ENNReal.ofReal (Real.exp (-(a * logScale (2 / h) (n c)))) ≤
        tail (oneRow c (expPowerTest h B)) n (center (oneRow c (expPowerTest h B)) (fun _ => 1)) 1 := by
  obtain ⟨hp, _, hi⟩ := oneRow_controlled c hh hh₂ hB
  obtain ⟨N, hN⟩ := gaussian_exp_threshold h B _ a hh hB (controlled_threshold_pos h B) ha
  refine ⟨hp, max N 1, fun n hn => (hN _ ((le_max_left _ _).trans hn)).trans ?_⟩
  exact oneRow_large c _ (Real.continuous_exp.comp ((continuous_abs.rpow_const (fun _ => Or.inr hh.le)).const_mul B)).measurable hi (fun x => (Real.exp_pos _).le)
    n ((le_max_right N 1).trans hn) 1 one_pos

/-- Comparing the one-row lower bound with a faster scale on square profiles. -/
lemma faster_than_power_impossible (c : C) (b β : ℝ) (hb : 2 < b) (hβ : 2 / b < β)
    (hl : ∃ a > (0 : ℝ), ∃ k > (0 : ℝ), ∃ N : ℕ, ∀ n : C → ℕ, N ≤ n c →
      ENNReal.ofReal (k * Real.exp (-(a * (n c : ℝ) ^ (2 / b)))) ≤
        tail (oneRow c (powerTest b)) n (center (oneRow c (powerTest b)) (fun _ => 1)) 1) :
    ¬ Upper (oneRow c (powerTest b)) (box 1) (fun _ => center (oneRow c (powerTest b)) (fun _ => 1))
      (fun x => x ^ β) 1 := by
  intro hu
  obtain ⟨a, ha, k, hk, N, hl⟩ := hl
  obtain ⟨K, hK, c', hc', hU⟩ := hu
  let γ : ℝ := 2/b
  have hγ : 0 < γ := div_pos (by norm_num) (by linarith)
  have hgap : 0 < β-γ := sub_pos.2 hβ
  have ht₁ := (tendsto_rpow_atTop hgap).comp (tendsto_natCast_atTop_atTop (R := ℝ))
  have ht₂ := (tendsto_rpow_atTop hγ).comp (tendsto_natCast_atTop_atTop (R := ℝ))
  obtain ⟨n, hn, h₁, h₂⟩ :=
    ((eventually_ge_atTop (max N 1)).and
      ((ht₁.eventually_ge_atTop (2*a/c')).and
        (ht₂.eventually_gt_atTop ((Real.log K - Real.log k) / a)))).exists
  let p : C → ℕ := fun _ => n
  have hn₀ : 0 < n := (le_max_right N 1).trans hn
  have hnR : (0 : ℝ) < n := Nat.cast_pos.2 hn₀
  have hmin : minDim p = n := by simp [p, minDim]
  have hbox : p ∈ box 1 := by
    change Balanced p 1 (minDim p)
    rw [hmin]
    exact Balanced.const hn₀
  have he := (hl p ((le_max_left N 1).trans hn)).trans (hU p hbox)
  change ENNReal.ofReal (k * Real.exp (-(a * (n : ℝ) ^ (2/b)))) ≤
    ENNReal.ofReal (K * Real.exp (-(c' * (minDim p : ℝ) ^ β))) at he
  rw [hmin] at he
  have hh := (ENNReal.ofReal_le_ofReal_iff (by positivity)).1 he
  have hlog := Real.log_le_log (mul_pos hk (Real.exp_pos _)) hh
  rw [Real.log_mul hk.ne' (Real.exp_pos _).ne', Real.log_mul hK.ne' (Real.exp_pos _).ne',
    Real.log_exp, Real.log_exp] at hlog
  have h₁' : 2*a ≤ c' * (n : ℝ) ^ (β-γ) :=
    ((div_le_iff₀ hc').1 h₁).trans_eq (mul_comm _ _)
  have hβ' : 2*a * (n : ℝ)^γ ≤ c' * (n : ℝ)^β := by
    have hpow : (n : ℝ)^β = (n : ℝ)^(β-γ) * (n : ℝ)^γ := by
      rw [← Real.rpow_add hnR]
      ring_nf
    rw [hpow, ← mul_assoc]
    exact mul_le_mul_of_nonneg_right h₁' (Real.rpow_nonneg hnR.le _)
  have h₂' : Real.log K - Real.log k < (n : ℝ)^γ * a := (div_lt_iff₀ ha).1 h₂
  change Real.log k + -(a * (n : ℝ)^γ) ≤ Real.log K + -(c' * (n : ℝ)^β) at hlog
  linarith [mul_comm a ((n : ℝ)^γ)]

/-- No positive width exponent bounds the full polynomial class, even within one MatMul. -/
theorem vardim_borel_no_uniform_exponent (c : C) (β : ℝ) (hβ : 0 < β) :
    ∃ b : ℝ, 2 < b ∧ Polynomial (oneRow c (powerTest b)) 1 b ∧
      ¬ Upper (oneRow c (powerTest b)) (box 1) (fun _ => center (oneRow c (powerTest b)) (fun _ => 1))
        (fun x => x ^ β) 1 := by
  let b := max 3 (3 / β)
  have hb : 2 < b := (by norm_num : (2 : ℝ) < 3).trans_le (le_max_left _ _)
  have h' : 2 / b < β := (div_lt_iff₀ (by linarith)).2 (by
    have hm := mul_le_mul_of_nonneg_left (le_max_right (3 : ℝ) (3 / β)) hβ.le
    have he : β * (3 / β) = 3 := by field_simp
    linarith)
  exact ⟨b, hb, (oneRow_polynomial c le_rfl (by linarith)).1,
    faster_than_power_impossible c b β hb h' (vardim_borel_power_lower c b hb).2⟩

#print axioms vardim_borel_power_lower
#print axioms vardim_borel_controlled_lower
#print axioms vardim_borel_no_uniform_exponent

end TensorEngine.VardimReal.BorelTails
