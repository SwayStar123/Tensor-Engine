/- W_q's backward through one causal attention row at init: the executed chain
   delta^q = rmsnormGainVjp(q) ∘ contractBackA ∘ causalSoftmaxBackRow applied to the probability cotangent dP. -/
import TensorEngine.Proofs.AttnBall.Query.Assembly
import TensorEngine.Proofs.AttnBall.Query.AbsBound
import TensorEngine.Proofs.AttnBall.Query.UpperBound

open MeasureTheory ProbabilityTheory

namespace TensorEngine.AttnQuery

open Ops

/-- `attention_query_backward_energy` (lintegral form). -/
theorem query_backward_energy {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (K d : ℕ) (vq vk : NNReal) (eps f sigma γq γk : ℝ) (g : Fin (K + 1) → Ω → ℝ)
    (hg : AdamPositions.StdNoise g) (hgm : ∀ j, Measurable (g j)) (hd : 0 < d) (hvq : 0 < vq) (heps : 0 ≤ eps) :
    ENNReal.ofReal (γq ^ 2 * sigma ^ 2 * f ^ 2 * (Real.exp (-(2 * (|f| * d * |γq| * |γk|))) / ((K : ℝ) + 1)) ^ 2 *
        (K * (d - 1) * ((∑ c, ∫ x, Ops.rmsnormGain eps (fun _ => γk) x c ^ 2
          ∂(Measure.pi fun _ : Fin d => gaussianReal 0 vk)) / d)) / (vq + eps))
      ≤ ∫⁻ w, ENNReal.ofReal (∑ c, Ops.rmsnormGainVjp eps (fun _ => γq)
          (Ops.contractBackA f (fun _ : Fin 1 => Ops.causalSoftmaxBackRow (Fin.last K)
              (scores eps f γq γk w.1 w.2.1) (fun j => sigma * g j w.2.2))
            (fun j => Ops.rmsnormGain eps (fun _ => γk) (w.2.1 j)) 0) w.1 c ^ 2)
        ∂((Measure.pi fun _ : Fin d => gaussianReal 0 vq).prod ((keyLaw d (K + 1) vk).prod volume)) := by
  set mk := (∑ c, ∫ x, Ops.rmsnormGain eps (fun _ => γk) x c ^ 2
    ∂(Measure.pi fun _ : Fin d => gaussianReal 0 vk)) / d
  set B := |f| * d * |γq| * |γk|
  set m := Real.exp (-(2 * B)) / ((K : ℝ) + 1)
  set F := fun w : (Fin d → ℝ) × ((Fin (K + 1) → Fin d → ℝ) × Ω) =>
    ENNReal.ofReal (γq ^ 2 / (meanSquare d w.1 + eps) *
      ∑ c, (∑ l, lastRowMatrix eps f sigma γq γk w.1 w.2.1 c l * g l w.2.2) ^ 2)
  have hdR : (0 : ℝ) < d := by exact_mod_cast hd
  have hmk : 0 ≤ mk := div_nonneg (Finset.sum_nonneg fun c _ => integral_nonneg fun x => sq_nonneg _) hdR.le
  have hd1 : (0 : ℝ) ≤ d - 1 := by
    have : (1 : ℝ) ≤ d := by exact_mod_cast hd
    linarith
  have hFm : Measurable F :=
    ENNReal.measurable_ofReal.comp ((measurable_const.div (measurable_meanSquare_fst.add_const eps)).mul
      (Finset.measurable_sum _ fun c _ => (Finset.measurable_sum _ fun l _ =>
        (measurable_lastRowMatrix_triple eps f sigma γq γk c l).mul ((hgm l).comp
          (measurable_snd.comp measurable_snd))).pow_const 2))
  -- given (q, k): the integral over g, then the trace bound on the fixed draw of the scores
  have hinner : ∀ q k, ENNReal.ofReal (γq ^ 2 / (meanSquare d q + eps) * sigma ^ 2 * f ^ 2 * m ^ 2 *
      ∑ c, ∑ j, (keyPerp eps γk q (k j) c - (∑ i, keyPerp eps γk q (k i) c) / ((K + 1 : ℕ) : ℝ)) ^ 2)
      ≤ ∫⁻ ω, F (q, (k, ω)) := by
    intro q k
    have hc0 : 0 ≤ γq ^ 2 / (meanSquare d q + eps) :=
      div_nonneg (sq_nonneg _) (add_nonneg (meanSquare_nonneg d q) heps)
    simp only [F]
    rw [lintegral_sq_lin hg (lastRowMatrix eps f sigma γq γk q k) _ hc0]
    refine ENNReal.ofReal_le_ofReal ?_
    have htr := queryMatrix_sq_ge sigma f B (Fin.last K) (scores eps f γq γk q k)
      (fun j => keyPerp eps γk q (k j)) fun j _ => score_abs_le eps f γq γk heps q k j
    simp only [Fin.le_last, ite_true, Fin.val_last] at htr
    have hcast : ((K + 1 : ℕ) : ℝ) = (K : ℝ) + 1 := by push_cast; ring
    rw [hcast]
    calc γq ^ 2 / (meanSquare d q + eps) * sigma ^ 2 * f ^ 2 * m ^ 2 *
          ∑ c, ∑ j, (keyPerp eps γk q (k j) c - (∑ i, keyPerp eps γk q (k i) c) / ((K : ℝ) + 1)) ^ 2
        = γq ^ 2 / (meanSquare d q + eps) * (sigma ^ 2 * f ^ 2 * m ^ 2 *
          ∑ c, ∑ j, (keyPerp eps γk q (k j) c - (∑ i, keyPerp eps γk q (k i) c) / ((K : ℝ) + 1)) ^ 2) := by
          ring
      _ ≤ γq ^ 2 / (meanSquare d q + eps) * ∑ c, ∑ l, lastRowMatrix eps f sigma γq γk q k c l ^ 2 :=
          mul_le_mul_of_nonneg_left htr hc0
  calc ENNReal.ofReal (γq ^ 2 * sigma ^ 2 * f ^ 2 * m ^ 2 * (K * (d - 1) * mk) / (vq + eps))
      ≤ ∫⁻ q, ENNReal.ofReal (γq ^ 2 * sigma ^ 2 * f ^ 2 * m ^ 2 * (K * (d - 1) * mk) /
          (meanSquare d q + eps)) ∂(Measure.pi fun _ : Fin d => gaussianReal 0 vq) :=
        inv_meanSquare_lower hd vq hvq eps _ heps (by positivity)
    _ ≤ ∫⁻ q, ∫⁻ k, ∫⁻ ω, F (q, (k, ω)) ∂volume ∂(keyLaw d (K + 1) vk)
          ∂(Measure.pi fun _ : Fin d => gaussianReal 0 vq) := by
        refine lintegral_mono fun q => le_trans (le_of_eq ?_) ((lintegral_spread_lower vk hd eps γk heps q
          (γq ^ 2 / (meanSquare d q + eps) * sigma ^ 2 * f ^ 2 * m ^ 2)
          (by have := add_nonneg (meanSquare_nonneg d q) heps; positivity)).trans
          (lintegral_mono fun k => hinner q k))
        congr 1
        ring
    _ = _ := lintegral_prod_prod _ _ _ F hFm
    _ ≤ _ := lintegral_mono fun w =>
        ENNReal.ofReal_le_ofReal (tangent_energy_le eps f sigma γq γk heps w.1 w.2.1 fun j => g j w.2.2)

/-- `attention_query_backward_abs` (lintegral form). -/
theorem query_backward_abs {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (K d : ℕ) (vq vk : NNReal) (eps f sigma γq γk : ℝ) (g : Fin (K + 1) → Ω → ℝ)
    (hg : AdamPositions.StdNoise g) (hgm : ∀ j, Measurable (g j)) (hd : 0 < d) (hvq : 0 < vq) (heps : 0 ≤ eps) :
    ENNReal.ofReal (3 / 32 * |γq| * |sigma * f| *
        (Real.exp (-(2 * (|f| * d * |γq| * |γk|))) / ((K : ℝ) + 1)) *
        (K * (d - 1) * ((∑ c, ∫ x, Ops.rmsnormGain eps (fun _ => γk) x c ^ 2
          ∂(Measure.pi fun _ : Fin d => gaussianReal 0 vk)) / d)) /
        Real.sqrt (((K + 1 : ℕ) : ℝ) * (d * γk ^ 2)) / Real.sqrt (vq + eps))
      ≤ ∫⁻ w, ENNReal.ofReal (∑ c, |Ops.rmsnormGainVjp eps (fun _ => γq)
          (Ops.contractBackA f (fun _ : Fin 1 => Ops.causalSoftmaxBackRow (Fin.last K)
              (scores eps f γq γk w.1 w.2.1) (fun j => sigma * g j w.2.2))
            (fun j => Ops.rmsnormGain eps (fun _ => γk) (w.2.1 j)) 0) w.1 c|)
        ∂((Measure.pi fun _ : Fin d => gaussianReal 0 vq).prod ((keyLaw d (K + 1) vk).prod volume)) := by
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
  have hd1 : (0 : ℝ) ≤ d - 1 := by
    have : (1 : ℝ) ≤ d := by exact_mod_cast hd
    linarith
  -- the q-dependent coefficient c(q) = (3/32) |γq| |σ f| m / (sqrt(ms(q) + eps) sqrt Smax)
  set c := fun q : Fin d → ℝ =>
    3 / 32 * (|γq| / Real.sqrt (meanSquare d q + eps)) * (|sigma * f| * m) / Real.sqrt Smax
  have hc : ∀ q, 0 ≤ c q := fun q => by positivity
  -- pointwise: Σ|δ_c| >= |δ| >= |γq| / sqrt(ms + eps) |P⊥y|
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
  have hGm : Measurable G :=
    ENNReal.measurable_ofReal.comp ((measurable_const.div (measurable_meanSquare_fst.add_const eps).sqrt).mul
      (Finset.measurable_sum _ fun c _ => (Finset.measurable_sum _ fun l _ =>
        (measurable_lastRowMatrix_triple eps f sigma γq γk c l).mul ((hgm l).comp
          (measurable_snd.comp measurable_snd))).pow_const 2).sqrt)
  -- given (q, k): E_g|Mg| >= (3/32)|M|_F, then |M|_F >= |σ f| m sqrt S >= |σ f| m S / sqrt Smax
  have hinner : ∀ q k, ENNReal.ofReal (c q *
      ∑ c, ∑ j, (keyPerp eps γk q (k j) c - (∑ i, keyPerp eps γk q (k i) c) / ((K + 1 : ℕ) : ℝ)) ^ 2)
      ≤ ∫⁻ ω, G (q, (k, ω)) := by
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
    have hfrob : |sigma * f| * m * Real.sqrt S
        ≤ Real.sqrt (∑ c, ∑ l, lastRowMatrix eps f sigma γq γk q k c l ^ 2) := by
      rw [show |sigma * f| * m = Real.sqrt (sigma ^ 2 * f ^ 2 * m ^ 2) by
        rw [show sigma ^ 2 * f ^ 2 * m ^ 2 = (|sigma * f| * m) ^ 2 by rw [mul_pow, sq_abs]; ring,
          Real.sqrt_sq (by positivity)], ← Real.sqrt_mul (by positivity)]
      refine Real.sqrt_le_sqrt ?_
      simpa [S, hcast, lastRowMatrix] using htr
    have hSq : S / Real.sqrt Smax ≤ Real.sqrt S := div_sqrt_le_sqrt hS0 hSle
    calc c q * S = 3 / 32 * (|γq| / Real.sqrt (meanSquare d q + eps)) * ((|sigma * f| * m) * (S / Real.sqrt Smax)) := by
          simp only [c]
          ring
      _ ≤ 3 / 32 * (|γq| / Real.sqrt (meanSquare d q + eps)) * ((|sigma * f| * m) * Real.sqrt S) := by gcongr
      _ ≤ 3 / 32 * (|γq| / Real.sqrt (meanSquare d q + eps)) *
          Real.sqrt (∑ c, ∑ l, lastRowMatrix eps f sigma γq γk q k c l ^ 2) := by gcongr
  calc ENNReal.ofReal (3 / 32 * |γq| * |sigma * f| * m * (K * (d - 1) * mk) / Real.sqrt Smax /
        Real.sqrt (vq + eps))
      ≤ ∫⁻ q, ENNReal.ofReal (3 / 32 * |γq| * |sigma * f| * m * (K * (d - 1) * mk) / Real.sqrt Smax /
          Real.sqrt (meanSquare d q + eps)) ∂(Measure.pi fun _ : Fin d => gaussianReal 0 vq) :=
        inv_sqrt_meanSquare_lower hd vq hvq eps _ heps (by positivity)
    _ ≤ ∫⁻ q, ∫⁻ k, ∫⁻ ω, G (q, (k, ω)) ∂volume ∂(keyLaw d (K + 1) vk)
          ∂(Measure.pi fun _ : Fin d => gaussianReal 0 vq) := by
        refine lintegral_mono fun q => le_trans (le_of_eq ?_)
          ((lintegral_spread_lower vk hd eps γk heps q (c q) (hc q)).trans (lintegral_mono fun k => hinner q k))
        congr 1
        simp only [c]
        ring
    _ = _ := lintegral_prod_prod _ _ _ G hGm
    _ ≤ _ := lintegral_mono hpt

/-- `attention_query_backward_energy_upper` (lintegral form). -/
theorem query_backward_energy_upper {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (K d : ℕ) (vq vk : NNReal) (eps f sigma γq γk : ℝ) (g : Fin (K + 1) → Ω → ℝ)
    (hg : AdamPositions.StdNoise g) (hd : 3 ≤ d) (hvq : 0 < vq) (heps : 0 ≤ eps) :
    ∫⁻ w, ENNReal.ofReal (∑ c, Ops.rmsnormGainVjp eps (fun _ => γq)
          (Ops.contractBackA f (fun _ : Fin 1 => Ops.causalSoftmaxBackRow (Fin.last K)
              (scores eps f γq γk w.1 w.2.1) (fun j => sigma * g j w.2.2))
            (fun j => Ops.rmsnormGain eps (fun _ => γk) (w.2.1 j)) 0) w.1 c ^ 2)
        ∂((Measure.pi fun _ : Fin d => gaussianReal 0 vq).prod ((keyLaw d (K + 1) vk).prod volume))
      ≤ ENNReal.ofReal (γq ^ 2 * sigma ^ 2 * f ^ 2 * (((K + 1 : ℕ) : ℝ) * (d * γk ^ 2)) * d / (vq * (d - 2))) := by
  set μQ := Measure.pi fun _ : Fin d => gaussianReal 0 vq
  set μK := keyLaw d (K + 1) vk
  set C1 := sigma ^ 2 * f ^ 2 * (((K + 1 : ℕ) : ℝ) * (d * γk ^ 2))
  have hC1 : 0 ≤ C1 := by positivity
  have hd0 : 0 < d := by omega
  have hdR : (0 : ℝ) < d := by exact_mod_cast hd0
  set Q := fun (q : Fin d → ℝ) (k : Fin (K + 1) → Fin d → ℝ) =>
    queryMatrix sigma f (Fin.last K) (scores eps f γq γk q k) (fun j => Ops.rmsnormGain eps (fun _ => γk) (k j))
  set H := fun w : (Fin d → ℝ) × ((Fin (K + 1) → Fin d → ℝ) × Ω) =>
    ENNReal.ofReal (γq ^ 2 / (meanSquare d w.1 + eps) * ∑ c, (∑ l, Q w.1 w.2.1 c l * g l w.2.2) ^ 2)
  have hpt : ∀ w, ENNReal.ofReal (∑ c, Ops.rmsnormGainVjp eps (fun _ => γq)
          (Ops.contractBackA f (fun _ : Fin 1 => Ops.causalSoftmaxBackRow (Fin.last K)
              (scores eps f γq γk w.1 w.2.1) (fun j => sigma * g j w.2.2))
            (fun j => Ops.rmsnormGain eps (fun _ => γk) (w.2.1 j)) 0) w.1 c ^ 2) ≤ H w := by
    intro w
    refine ENNReal.ofReal_le_ofReal ?_
    refine (rmsnormVjp_sq_le eps heps _ w.1).trans (le_of_eq ?_)
    simp only [contractBack_lin, mul_pow, ← Finset.sum_mul, Q]
    ring
  have hinner : ∀ q k, ∫⁻ ω, H (q, (k, ω)) ≤ ENNReal.ofReal (γq ^ 2 / (meanSquare d q + eps) * C1) := by
    intro q k
    have hc0 : 0 ≤ γq ^ 2 / (meanSquare d q + eps) :=
      div_nonneg (sq_nonneg _) (add_nonneg (meanSquare_nonneg d q) heps)
    simp only [H]
    rw [lintegral_sq_lin hg (Q q k) _ hc0]
    exact ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left
      (queryMatrix_sq_le sigma f eps γk heps (scores eps f γq γk q k) k) hc0)
  have hae : ∀ᵐ z ∂μQ, z ≠ 0 := ae_ne_zero_gaussian hd0 vq hvq
  have hmeasInv : Measurable fun q : Fin d → ℝ => ENNReal.ofReal (1 / ∑ c, q c ^ 2) :=
    ENNReal.measurable_ofReal.comp (measurable_const.div (Finset.measurable_sum _ fun c _ =>
      (measurable_pi_apply c).pow_const 2))
  calc _ ≤ ∫⁻ w, H w ∂(μQ.prod (μK.prod volume)) := lintegral_mono hpt
    _ ≤ ∫⁻ q, ∫⁻ p, H (q, p) ∂(μK.prod volume) ∂μQ := lintegral_prod_le _
    _ ≤ ∫⁻ q, ∫⁻ k, ∫⁻ ω, H (q, (k, ω)) ∂volume ∂μK ∂μQ :=
        lintegral_mono fun q => lintegral_prod_le (fun p => H (q, p))
    _ ≤ ∫⁻ q, ∫⁻ _k, ENNReal.ofReal (γq ^ 2 / (meanSquare d q + eps) * C1) ∂μK ∂μQ :=
        lintegral_mono fun q => lintegral_mono fun k => hinner q k
    _ = ∫⁻ q, ENNReal.ofReal (γq ^ 2 / (meanSquare d q + eps) * C1) ∂μQ := by
        simp [μK, keyLaw]
    _ ≤ ∫⁻ q, ENNReal.ofReal (γq ^ 2 * C1 * d) * ENNReal.ofReal (1 / ∑ c, q c ^ 2) ∂μQ := by
        refine lintegral_mono_ae (hae.mono fun q hq => ?_)
        have hpos : 0 < ∑ i, q i ^ 2 := sum_sq_pos hq
        rw [← ENNReal.ofReal_mul (by positivity)]
        refine ENNReal.ofReal_le_ofReal ?_
        have hms : meanSquare d q = (∑ i, q i ^ 2) / d := meanSquare_eq d q
        have hms0 : 0 < meanSquare d q := by rw [hms]; positivity
        calc γq ^ 2 / (meanSquare d q + eps) * C1 ≤ γq ^ 2 / meanSquare d q * C1 :=
              mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_left (sq_nonneg _) hms0 (by linarith)) hC1
          _ = γq ^ 2 * C1 * d * (1 / ∑ c, q c ^ 2) := by
              rw [hms]
              field_simp
    _ = ENNReal.ofReal (γq ^ 2 * C1 * d) * ∫⁻ q, ENNReal.ofReal (1 / ∑ c, q c ^ 2) ∂μQ :=
        lintegral_const_mul _ hmeasInv
    _ ≤ ENNReal.ofReal (γq ^ 2 * C1 * d) * ENNReal.ofReal (1 / (vq * (d - 2))) := by
        gcongr
        exact lintegral_inv_sumSq hd vq hvq
    _ = _ := by
        rw [← ENNReal.ofReal_mul (by positivity)]
        congr 1
        simp only [C1]
        ring

end TensorEngine.AttnQuery
