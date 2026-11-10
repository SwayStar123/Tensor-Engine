import TensorEngine.Proofs.AttnBall.Query.Assembly
import TensorEngine.Proofs.AttnBall.Query.Perp
import TensorEngine.Proofs.AttnBall.SmallBall

/-! Lemmas for the mean absolute value (Adam's E|delta|) and for the upper bound E |delta|^2 < ∞ (d >= 3). -/

open MeasureTheory ProbabilityTheory

namespace TensorEngine.AttnQuery

open Ops

/-! ### Mean absolute value (Adam's E|delta|) -/

theorem sum_keyPerp_sq_le {d : ℕ} (eps γ : ℝ) (heps : 0 ≤ eps) (q x : Fin d → ℝ) :
    ∑ c, keyPerp eps γ q x c ^ 2 ≤ d * γ ^ 2 := by
  have h2 := sum_perp_sq_le q (Ops.rmsnormGain eps (fun _ => γ) x)
  have h3 := meanSquare_rmsnormGain_le d eps γ heps x
  rcases Nat.eq_zero_or_pos d with hd | hd
  · subst hd
    simp
  rw [meanSquare_eq, div_le_iff₀ (by exact_mod_cast hd : (0 : ℝ) < d)] at h3
  simp only [keyPerp]
  linarith

/-- The centred spread of the projected normalised keys is at most K d γ^2. -/
theorem spread_le {d K : ℕ} (eps γ : ℝ) (heps : 0 ≤ eps) (q : Fin d → ℝ) (k : Fin K → Fin d → ℝ) (hK : 0 < K) :
    ∑ c, ∑ j, (keyPerp eps γ q (k j) c - (∑ i, keyPerp eps γ q (k i) c) / K) ^ 2 ≤ K * (d * γ ^ 2) := by
  rw [spread_decomp _ hK]
  calc (∑ j, ∑ c, keyPerp eps γ q (k j) c ^ 2) - (∑ c, (∑ j, keyPerp eps γ q (k j) c) ^ 2) / K
      ≤ ∑ j, ∑ c, keyPerp eps γ q (k j) c ^ 2 :=
        sub_le_self _ (div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _))
    _ ≤ ∑ _j : Fin K, d * γ ^ 2 := Finset.sum_le_sum fun j _ => sum_keyPerp_sq_le eps γ heps q (k j)
    _ = K * (d * γ ^ 2) := by simp

/-- S / sqrt(Smax) <= sqrt S for 0 <= S <= Smax. -/
theorem div_sqrt_le_sqrt {S Smax : ℝ} (hS : 0 ≤ S) (hSM : S ≤ Smax) : S / Real.sqrt Smax ≤ Real.sqrt S := by
  rcases hS.lt_or_eq with hS | hS
  · have hM : 0 < Real.sqrt Smax := Real.sqrt_pos.2 (hS.trans_le hSM)
    rw [div_le_iff₀ hM]
    calc S = Real.sqrt S * Real.sqrt S := (Real.mul_self_sqrt hS.le).symm
      _ ≤ Real.sqrt S * Real.sqrt Smax := mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hSM) (Real.sqrt_nonneg _)
  · rw [← hS]
    simp

/-- E[C / sqrt(ms(q) + eps)] >= C / sqrt(v + eps): the tangent line of x^(-1/2) at a = v + eps. -/
theorem inv_sqrt_meanSquare_lower {d : ℕ} (hd : 0 < d) (v : NNReal) (hv : 0 < v) (eps C : ℝ) (heps : 0 ≤ eps)
    (hC : 0 ≤ C) :
    ENNReal.ofReal (C / Real.sqrt (v + eps)) ≤
      ∫⁻ q, ENNReal.ofReal (C / Real.sqrt (meanSquare d q + eps)) ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v) := by
  set b := Real.sqrt (v + eps)
  have ha : (0 : ℝ) < v + eps := by positivity
  have hb : 0 < b := Real.sqrt_pos.2 ha
  have hbb : b * b = v + eps := Real.mul_self_sqrt ha.le
  have h := lintegral_supporting_line hd v hv eps (3 * C / (2 * b)) (-(C / (2 * (b * b * b)))) heps
    (fun x => C / Real.sqrt x) fun x hx => by
      set s := Real.sqrt x
      have hs : 0 < s := Real.sqrt_pos.2 hx
      have hss : s * s = x := Real.mul_self_sqrt hx.le
      rw [← hss]
      have key : 0 ≤ C * ((s - b) ^ 2 * (s + 2 * b)) / (2 * s * (b * b * b)) := by positivity
      have expand : C * ((s - b) ^ 2 * (s + 2 * b)) / (2 * s * (b * b * b))
          = C / s - (3 * C / (2 * b) + -(C / (2 * (b * b * b))) * (s * s)) := by
        field_simp
        ring
      linarith
  refine le_trans (le_of_eq ?_) h
  rw [← hbb]
  field_simp
  ring_nf

/-- For a fixed matrix M and standard Gaussian g, E[a |Mg|] >= (3/32) a |M|_F (Paley-Zygmund at θ = 1/4,
    `gaussian_matrix_small_ball`). -/
theorem lintegral_norm_lin_lower {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {d T : ℕ} {g : Fin T → Ω → ℝ} (hg : AdamPositions.StdNoise g) (hgm : ∀ j, Measurable (g j)) (M : Fin d → Fin T → ℝ)
    (a : ℝ) (ha : 0 ≤ a) :
    ENNReal.ofReal (3 / 32 * a * Real.sqrt (∑ c, ∑ l, M c l ^ 2))
      ≤ ∫⁻ ω, ENNReal.ofReal (a * Real.sqrt (∑ c, (∑ l, M c l * g l ω) ^ 2)) := by
  set F := ∑ c, ∑ l, M c l ^ 2
  have hF0 : 0 ≤ F := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  rcases hF0.lt_or_eq with hF | hF
  swap
  · rw [← hF]
    simp
  set A : Set Ω := {ω | 1 / 4 * F ≤ ∑ c, (AdamPositions.lin (M c) g ω) ^ 2}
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

end TensorEngine.AttnQuery

open MeasureTheory ProbabilityTheory

namespace TensorEngine.AttnQuery

open Ops

/-- The RMS-norm VJP is at most |u| / sqrt(ms(x) + eps) (eps >= 0). -/
theorem rmsnormVjp_sq_le {n : ℕ} (eps : ℝ) (heps : 0 ≤ eps) (u x : Fin n → ℝ) :
    ∑ i, rmsnormVjp eps u x i ^ 2 ≤ (∑ i, u i ^ 2) / (meanSquare n x + eps) := by
  set r2 := meanSquare n x + eps with hr2
  have hr0 : 0 ≤ r2 := add_nonneg (meanSquare_nonneg n x) heps
  rcases hr0.lt_or_eq with hr | hr
  swap
  · have hz : ∀ i, rmsnormVjp eps u x i = 0 := fun i => by
      rw [rmsnormVjp_apply, ← hr2, ← hr]
      simp
    simp [hz, ← hr]
  set r := Real.sqrt r2 with hrdef
  have hrpos : 0 < r := Real.sqrt_pos.2 hr
  have hrr : r ^ 2 = r2 := Real.sq_sqrt hr.le
  set U := ∑ j, u j * x j with hU
  set X := ∑ j, x j ^ 2 with hX
  set A := 1 / r
  set B := U / (n * r ^ 3)
  have hδ : ∀ i, rmsnormVjp eps u x i = A * u i - B * x i := by
    intro i
    rw [rmsnormVjp_apply]
    simp only [A, B, ← hr2, ← hrdef, ← hU]
    ring
  have hsum : ∑ i, rmsnormVjp eps u x i ^ 2 = A ^ 2 * ∑ i, u i ^ 2 - 2 * A * B * U + B ^ 2 * X := by
    simp only [hδ, sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.mul_sum, hU, hX]
    congr 1
    · congr 1
      · exact Finset.sum_congr rfl fun c _ => by ring
      · exact Finset.sum_congr rfl fun c _ => by ring
    · exact Finset.sum_congr rfl fun c _ => by ring
  have hA : A ^ 2 = 1 / r2 := by simp only [A]; rw [div_pow, one_pow, hrr]
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn
    simp
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hXle : X ≤ n * r ^ 2 := by
    have hms : meanSquare n x ≤ r2 := by linarith
    rw [meanSquare_eq, div_le_iff₀ hnR] at hms
    rw [hrr]
    linarith
  have hBB : B ^ 2 * (n * r ^ 2) = A * B * U := by
    simp only [A, B]
    field_simp
  have hABU : 0 ≤ A * B * U := by
    rw [← hBB]
    positivity
  have h1 : B ^ 2 * X ≤ A * B * U := hBB ▸ mul_le_mul_of_nonneg_left hXle (sq_nonneg B)
  rw [hsum, div_eq_mul_one_div _ r2, ← hA]
  nlinarith

/-- The contract backward of a softmax backward row is linear in the cotangent's noise, with `queryMatrix` of the
    keys themselves. -/
theorem contractBack_lin {d T : ℕ} (sigma f : ℝ) (t : Fin T) (z : Fin T → ℝ) (kh : Fin T → Fin d → ℝ)
    (g : Fin T → ℝ) (c : Fin d) :
    Ops.contractBackA f (fun _ : Fin 1 => causalSoftmaxBackRow t z fun j => sigma * g j) kh 0 c
      = ∑ l, queryMatrix sigma f t z kh c l * g l := by
  have := causalSoftmaxBackRow_adjoint t z (fun j => sigma * g j) (fun j => kh j c)
  simp only [Ops.contractBackA, sumFin_eq_sum, queryMatrix]
  calc ∑ j, causalSoftmaxBackRow t z (fun j => sigma * g j) j * f * kh j c
      = f * ∑ j, causalSoftmaxBackRow t z (fun j => sigma * g j) j * kh j c := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring
    _ = f * ∑ j, (sigma * g j) * causalSoftmaxBackRow t z (fun j => kh j c) j := by rw [this]
    _ = _ := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring

/-- Σ_cl (`queryMatrix` of the normalised keys)^2 <= sigma^2 f^2 T d γ^2 (softmax weights at most 1). -/
theorem queryMatrix_sq_le {d K : ℕ} (sigma f eps γ : ℝ) (heps : 0 ≤ eps) (z : Fin (K + 1) → ℝ)
    (k : Fin (K + 1) → Fin d → ℝ) :
    ∑ c, ∑ l, queryMatrix sigma f (Fin.last K) z (fun j => Ops.rmsnormGain eps (fun _ => γ) (k j)) c l ^ 2
      ≤ sigma ^ 2 * f ^ 2 * ((K + 1 : ℕ) * (d * γ ^ 2)) := by
  have hle1 : ∀ l, l ≤ Fin.last K → causalSoftmaxRow (Fin.last K) z l ≤ 1 := fun l _ => by
    have h := Finset.single_le_sum (f := causalSoftmaxRow (Fin.last K) z)
      (fun j _ => causalSoftmaxRow_nonneg _ z j) (Finset.mem_univ l)
    rwa [causalSoftmaxRow_sum] at h
  have hc : ∀ c, ∑ l, queryMatrix sigma f (Fin.last K) z (fun j => Ops.rmsnormGain eps (fun _ => γ) (k j)) c l ^ 2
      ≤ sigma ^ 2 * f ^ 2 * ∑ l, Ops.rmsnormGain eps (fun _ => γ) (k l) c ^ 2 := by
    intro c
    have h := causalSoftmaxBackRow_sq_le (Fin.last K) z (fun j => Ops.rmsnormGain eps (fun _ => γ) (k j) c) 1 hle1
    simp only [Fin.le_last, ite_true, one_pow, one_mul] at h
    simp only [queryMatrix, mul_pow, ← Finset.mul_sum]
    rw [← mul_assoc]
    exact mul_le_mul_of_nonneg_left h (by positivity)
  calc _ ≤ ∑ c, sigma ^ 2 * f ^ 2 * ∑ l, Ops.rmsnormGain eps (fun _ => γ) (k l) c ^ 2 := Finset.sum_le_sum fun c _ => hc c
    _ = sigma ^ 2 * f ^ 2 * ∑ l, ∑ c, Ops.rmsnormGain eps (fun _ => γ) (k l) c ^ 2 := by
        rw [← Finset.mul_sum, Finset.sum_comm]
    _ ≤ sigma ^ 2 * f ^ 2 * ∑ _l : Fin (K + 1), (d * γ ^ 2) := by
        refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun l _ => ?_) (by positivity)
        rcases Nat.eq_zero_or_pos d with hd | hd
        · subst hd
          simp
        have h3 := meanSquare_rmsnormGain_le d eps γ heps (k l)
        rw [meanSquare_eq, div_le_iff₀ (by exact_mod_cast hd : (0 : ℝ) < d)] at h3
        linarith
    _ = _ := by simp

/-- E[1 / |q|^2] <= 1 / (v (d - 2)) for q ~ N(0, v I_d), d >= 3 (1/s = ∫ exp(-ts) dt, the Gaussian Laplace
    transform (1 + 2tv)^(-1/2) per coordinate, and ∫ (1 + 2tv)^(-d/2) dt = 1/(v (d - 2))). -/
theorem lintegral_inv_sumSq {d : ℕ} (hd : 3 ≤ d) (v : NNReal) (hv : 0 < v) :
    ∫⁻ q, ENNReal.ofReal (1 / ∑ c, q c ^ 2) ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v)
      ≤ ENNReal.ofReal (1 / (v * (d - 2))) := by
  set μ := Measure.pi fun _ : Fin d => gaussianReal 0 v
  have hvR : (0 : ℝ) < v := hv
  have hdR : (3 : ℝ) ≤ d := by exact_mod_cast hd
  -- 1 / s as a Laplace integral
  have hlap : ∀ s : ℝ, 0 < s → ENNReal.ofReal (1 / s) = ∫⁻ t in Set.Ioi 0, ENNReal.ofReal (Real.exp (-s * t)) := by
    intro s hs
    rw [← ofReal_integral_eq_lintegral_ofReal (integrableOn_exp_mul_Ioi (by linarith) 0)
      (ae_of_all _ fun t => (Real.exp_pos _).le), integral_exp_mul_Ioi (by linarith) 0]
    congr 1
    simp only [mul_zero, Real.exp_zero]
    field_simp
  -- the Gaussian Laplace transform of x^2
  have hcoord : ∀ t : ℝ, 0 ≤ t → ∫ x, Real.exp (-t * x ^ 2) ∂(gaussianReal 0 v) = Real.sqrt (1 / (1 + 2 * v * t)) := by
    intro t ht
    rw [integral_gaussianReal_eq_integral_smul (ne_of_gt hv)]
    simp only [gaussianPDFReal, sub_zero, smul_eq_mul]
    have : ∀ x : ℝ, (Real.sqrt (2 * Real.pi * v))⁻¹ * Real.exp (-x ^ 2 / (2 * v)) * Real.exp (-t * x ^ 2)
        = (Real.sqrt (2 * Real.pi * v))⁻¹ * Real.exp (-(1 / (2 * v) + t) * x ^ 2) := fun x => by
      rw [mul_assoc, ← Real.exp_add]
      congr 2
      ring
    simp_rw [this]
    rw [integral_const_mul, integral_gaussian]
    have hb : 0 < 1 / (2 * (v : ℝ)) + t := by positivity
    rw [← Real.sqrt_inv, ← Real.sqrt_mul (by positivity)]
    congr 1
    field_simp
  have hprod : ∀ t : ℝ, 0 ≤ t →
      ∫⁻ q, ENNReal.ofReal (Real.exp (-(∑ c, q c ^ 2) * t)) ∂μ = ENNReal.ofReal (Real.sqrt (1 / (1 + 2 * v * t)) ^ d) := by
    intro t ht
    have hfac : ∀ q : Fin d → ℝ, Real.exp (-(∑ c, q c ^ 2) * t) = ∏ c, Real.exp (-t * q c ^ 2) := fun q => by
      rw [← Real.exp_sum]
      congr 1
      rw [neg_mul, Finset.sum_mul, ← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun c _ => by ring
    simp_rw [hfac]
    have hint : Integrable (fun q : Fin d → ℝ => ∏ c, Real.exp (-t * q c ^ 2)) μ :=
      Integrable.fintype_prod (f := fun _ x => Real.exp (-t * x ^ 2)) fun c =>
        Integrable.of_bound (by fun_prop) 1 (ae_of_all _ fun x => by
          rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), Real.exp_le_one_iff]
          nlinarith [sq_nonneg x])
    rw [← ofReal_integral_eq_lintegral_ofReal hint (ae_of_all _ fun q =>
      Finset.prod_nonneg fun c _ => (Real.exp_pos _).le)]
    congr 1
    rw [integral_fintype_prod_eq_prod (f := fun _ x => Real.exp (-t * x ^ 2))]
    simp_rw [hcoord t ht]
    simp
  -- the t-integral, by its antiderivative
  set a : ℝ := -((d : ℝ) / 2)
  have ha : a < -1 := by simp only [a]; linarith
  set F : ℝ → ℝ := fun t => (1 + 2 * v * t) ^ (a + 1) / (2 * v * (a + 1))
  have hpow : ∀ t : ℝ, 0 ≤ t → Real.sqrt (1 / (1 + 2 * v * t)) ^ d = (1 + 2 * v * t) ^ a := by
    intro t ht
    have hpos : 0 < 1 + 2 * (v : ℝ) * t := by positivity
    rw [Real.sqrt_eq_rpow, ← Real.rpow_natCast, ← Real.rpow_mul (by positivity), one_div,
      Real.inv_rpow hpos.le, ← Real.rpow_neg hpos.le]
    congr 1
    simp only [a]
    ring
  have hderiv : ∀ t ∈ Set.Ici (0 : ℝ), HasDerivAt F ((1 + 2 * v * t) ^ a) t := by
    intro t ht
    have hpos : 0 < 1 + 2 * (v : ℝ) * t := by
      have : (0 : ℝ) ≤ t := ht
      positivity
    have h1 : HasDerivAt (fun t : ℝ => 1 + 2 * v * t) (2 * v) t := by
      simpa using ((hasDerivAt_id t).const_mul (2 * (v : ℝ))).const_add 1
    have h2 := (h1.rpow_const (p := a + 1) (Or.inl hpos.ne')).div_const (2 * v * (a + 1))
    convert h2 using 1
    have : (a + 1) ≠ 0 := by linarith
    field_simp
    rw [show a + 1 - 1 = a by ring]
  have hlim : Filter.Tendsto F Filter.atTop (nhds 0) := by
    have h1 : Filter.Tendsto (fun t : ℝ => 1 + 2 * v * t) Filter.atTop Filter.atTop :=
      Filter.tendsto_atTop_add_const_left _ 1 (Filter.Tendsto.const_mul_atTop (by positivity) Filter.tendsto_id)
    have h2 := (tendsto_rpow_neg_atTop (y := -(a + 1)) (by linarith)).comp h1
    simp only [neg_neg] at h2
    simpa [F] using h2.div_const (2 * v * (a + 1))
  have hnonneg : ∀ t ∈ Set.Ioi (0 : ℝ), 0 ≤ (1 + 2 * (v : ℝ) * t) ^ a := fun t ht => by
    have : (0 : ℝ) < t := ht
    positivity
  have hint := integrableOn_Ioi_deriv_of_nonneg' hderiv hnonneg hlim
  have hval := integral_Ioi_of_hasDerivAt_of_tendsto' hderiv hint hlim
  have hF0 : F 0 = -(1 / (v * (d - 2))) := by
    simp only [F, a, mul_zero, add_zero, Real.one_rpow]
    have : (d : ℝ) - 2 ≠ 0 := by linarith
    have : (2 : ℝ) - d ≠ 0 := by linarith
    field_simp
    rw [div_eq_iff (by linarith : -(d : ℝ) + 2 ≠ 0)]
    ring
  -- assemble
  have hae : ∀ᵐ z ∂μ, z ≠ 0 := ae_ne_zero_gaussian (by omega) v hv
  have hmeas : AEMeasurable (Function.uncurry fun (q : Fin d → ℝ) (t : ℝ) =>
      ENNReal.ofReal (Real.exp (-(∑ c, q c ^ 2) * t))) (μ.prod (volume.restrict (Set.Ioi 0))) := by
    refine (ENNReal.measurable_ofReal.comp ?_).aemeasurable
    exact Real.measurable_exp.comp ((Finset.measurable_sum _ fun c _ =>
      ((measurable_pi_apply c).comp measurable_fst).pow_const 2).neg.mul measurable_snd)
  calc ∫⁻ q, ENNReal.ofReal (1 / ∑ c, q c ^ 2) ∂μ
      = ∫⁻ q, (∫⁻ t in Set.Ioi 0, ENNReal.ofReal (Real.exp (-(∑ c, q c ^ 2) * t))) ∂μ := by
        exact lintegral_congr_ae (hae.mono fun q hq => hlap _ (sum_sq_pos hq))
    _ = ∫⁻ t in Set.Ioi 0, ∫⁻ q, ENNReal.ofReal (Real.exp (-(∑ c, q c ^ 2) * t)) ∂μ :=
        lintegral_lintegral_swap hmeas
    _ = ∫⁻ t in Set.Ioi 0, ENNReal.ofReal ((1 + 2 * v * t) ^ a) := by
        refine setLIntegral_congr_fun measurableSet_Ioi fun t ht => ?_
        have ht0 : (0 : ℝ) ≤ t := le_of_lt ht
        rw [hprod t ht0, hpow t ht0]
    _ = ENNReal.ofReal (∫ t in Set.Ioi 0, (1 + 2 * v * t) ^ a) :=
        (ofReal_integral_eq_lintegral_ofReal hint (ae_restrict_of_forall_mem measurableSet_Ioi hnonneg)).symm
    _ ≤ ENNReal.ofReal (1 / (v * (d - 2))) := le_of_eq (by rw [hval, hF0]; ring_nf)

end TensorEngine.AttnQuery
