import TensorEngine.Proofs.AttnBall.Query.InvMeanSquare
import TensorEngine.Proofs.AttnBall.Query.Keys
import TensorEngine.Proofs.AttnBall.SmallBall

/-! Mean absolute value (Adam's E|delta|): lemmas. -/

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
