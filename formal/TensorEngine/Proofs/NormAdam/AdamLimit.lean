/- Adam's update as the newest gradient entry q tends to ±∞: it tends to ±c₀(t) with c₀ independent of the earlier
   entries (`adNew_tendsto_atTop`), and the product of a gain-type factor G − ηG adS(…, a₂ y + b₂) and a
   first-layer-type factor H − η adS(…, a₁ y + b₁) of an affine parameter y is not constant (`gain_sep`). The pivot of
   the forward use of W at a step with a trained gain (`ReluPiv.lean`) is a separation of the normalised activation
   g_t act(h1_t) s along the coordinate of the previous transposed use. -/
import Mathlib.Analysis.SpecialFunctions.Sqrt
import TensorEngine.Proofs.Programs.Adam.Pivots

open Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.AdamMlp

/-- Adam's update as a function of the newest entry q: moments M + a q and V + d q², bias corrections b₁, b₂. -/
def newestForm (M V a d b1 b2 ε q : ℝ) : ℝ :=
  ((M + a * q) / b1) / (Real.sqrt ((V + d * (q * q)) / b2) + ε)

section Form

variable {M V a d b1 b2 ε : ℝ}

lemma sqrt_inv_form (hV : 0 ≤ V) (hd : 0 ≤ d) (hb2 : 0 < b2) {q : ℝ} (hq : q ≠ 0) :
    Real.sqrt ((V * (q⁻¹ * q⁻¹) + d) / b2) = Real.sqrt ((V + d * (q * q)) / b2) * |q⁻¹| := by
  rw [← Real.sqrt_mul_self_eq_abs,
    ← Real.sqrt_mul (div_nonneg (add_nonneg hV (mul_nonneg hd (mul_self_nonneg q))) hb2.le)]
  congr 1
  field_simp

/-- For q > 0 the update is a function of u = 1/q (numerator and denominator divided by q). -/
lemma newestForm_pos (hV : 0 ≤ V) (hd : 0 ≤ d) (hb2 : 0 < b2) {q : ℝ} (hq : 0 < q) :
    newestForm M V a d b1 b2 ε q
      = ((M * q⁻¹ + a) / b1) / (Real.sqrt ((V * (q⁻¹ * q⁻¹) + d) / b2) + ε * q⁻¹) := by
  rw [sqrt_inv_form hV hd hb2 hq.ne', abs_of_pos (inv_pos.2 hq)]
  unfold newestForm
  have := hq.ne'
  field_simp

/-- For q < 0 the update is another function of u = 1/q. -/
lemma newestForm_neg (hV : 0 ≤ V) (hd : 0 ≤ d) (hb2 : 0 < b2) {q : ℝ} (hq : q < 0) :
    newestForm M V a d b1 b2 ε q
      = ((M * q⁻¹ + a) / b1) / (-Real.sqrt ((V * (q⁻¹ * q⁻¹) + d) / b2) + ε * q⁻¹) := by
  rw [sqrt_inv_form hV hd hb2 hq.ne, abs_of_neg (inv_lt_zero.2 hq)]
  unfold newestForm
  have := hq.ne
  field_simp

lemma newestForm_tendsto_atTop (hV : 0 ≤ V) (hd : 0 < d) (hb2 : 0 < b2) :
    Tendsto (newestForm M V a d b1 b2 ε) atTop (𝓝 ((a / b1) / Real.sqrt (d / b2))) := by
  have hs : 0 < Real.sqrt (d / b2) := Real.sqrt_pos.2 (by positivity)
  have hcont : ContinuousAt (fun u : ℝ => ((M * u + a) / b1) /
      (Real.sqrt ((V * (u * u) + d) / b2) + ε * u)) 0 := by
    refine ContinuousAt.div (by fun_prop) (by fun_prop) ?_
    simpa using hs.ne'
  have h := hcont.tendsto
  simp only [mul_zero, zero_add, add_zero] at h
  refine (h.comp tendsto_inv_atTop_zero).congr' ?_
  filter_upwards [eventually_gt_atTop 0] with q hq
  exact (newestForm_pos hV hd.le hb2 hq).symm

lemma newestForm_tendsto_atBot (hV : 0 ≤ V) (hd : 0 < d) (hb2 : 0 < b2) :
    Tendsto (newestForm M V a d b1 b2 ε) atBot (𝓝 (-((a / b1) / Real.sqrt (d / b2)))) := by
  have hs : 0 < Real.sqrt (d / b2) := Real.sqrt_pos.2 (by positivity)
  have hcont : ContinuousAt (fun u : ℝ => ((M * u + a) / b1) /
      (-Real.sqrt ((V * (u * u) + d) / b2) + ε * u)) 0 := by
    refine ContinuousAt.div (by fun_prop) (by fun_prop) ?_
    simpa using hs.ne'
  have h := hcont.tendsto
  simp only [mul_zero, zero_add, add_zero] at h
  rw [div_neg] at h
  refine (h.comp tendsto_inv_atBot_zero).congr' ?_
  filter_upwards [eventually_lt_atBot 0] with q hq
  exact (newestForm_neg hV hd.le hb2 hq).symm

end Form

variable {c : Cfg}

/-- Adam's update of a history g_0, …, g_(t-1) followed by the newest entry q. -/
def adNew (c : Cfg) {t : ℕ} (g : Fin (t + 1) → ℝ) (q : ℝ) : ℝ :=
  adS c (fun r : Fin (t + 1) => if (r : ℕ) = t then q else g r)

/-- The limit c₀(t) of Adam's update as the newest entry tends to +∞ (to −∞: −c₀). -/
def adLim (c : Cfg) (t : ℕ) : ℝ :=
  ((1 - c.β₁) / (1 - c.β₁ ^ (t + 1))) / Real.sqrt ((1 - c.β₂) / (1 - c.β₂ ^ (t + 1)))

lemma adLim_pos (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1) (hβ₂ : 0 < c.β₂) (hβ₂' : c.β₂ < 1) (t : ℕ) : 0 < adLim c t := by
  have h1 : c.β₁ ^ (t + 1) < 1 := pow_lt_one₀ hβ0 hβ1 (by omega)
  have h2 : c.β₂ ^ (t + 1) < 1 := pow_lt_one₀ hβ₂.le hβ₂' (by omega)
  unfold adLim
  have : 0 < 1 - c.β₁ := by linarith
  have : 0 < 1 - c.β₂ := by linarith
  have : 0 < 1 - c.β₁ ^ (t + 1) := by linarith
  have : 0 < 1 - c.β₂ ^ (t + 1) := by linarith
  positivity

/-- Adam's update of a history whose newest entry is q, with M and V the contributions of the earlier entries to the
    two moments. -/
lemma adNew_form (hβ₂ : 0 < c.β₂) (hβ₂' : c.β₂ < 1) {t : ℕ} (g : Fin (t + 1) → ℝ) :
    ∃ M V : ℝ, 0 ≤ V ∧ adNew c g = newestForm M V (1 - c.β₁) (1 - c.β₂) (1 - c.β₁ ^ (t + 1))
      (1 - c.β₂ ^ (t + 1)) c.ε := by
  refine ⟨∑ r : Fin t, (1 - c.β₁) * c.β₁ ^ (t - (r : ℕ)) * g (Fin.castSucc r),
    ∑ r : Fin t, (1 - c.β₂) * c.β₂ ^ (t - (r : ℕ)) * (g (Fin.castSucc r) * g (Fin.castSucc r)),
    sum_nonneg fun r _ => mul_nonneg (mul_nonneg (by linarith) (pow_nonneg hβ₂.le _)) (mul_self_nonneg _),
    funext fun q => ?_⟩
  unfold adNew adS Training.adamUpd newestForm
  rw [piv_ema_split, piv_ema_split]
  have hlt : ∀ r : Fin t, ((r : ℕ) = t) = False := fun r => by simp [Nat.ne_of_lt r.isLt]
  simp only [Fin.val_castSucc, Fin.val_last, hlt, ite_false, ite_true]

lemma adNew_tendsto_atTop (hβ₂ : 0 < c.β₂) (hβ₂' : c.β₂ < 1) {t : ℕ} (g : Fin (t + 1) → ℝ) :
    Tendsto (adNew c g) atTop (𝓝 (adLim c t)) := by
  obtain ⟨M, V, hV, h⟩ := adNew_form hβ₂ hβ₂' g
  have h1 : c.β₂ ^ (t + 1) < 1 := pow_lt_one₀ hβ₂.le hβ₂' (by omega)
  rw [h]
  exact newestForm_tendsto_atTop hV (by linarith) (by linarith)

lemma adNew_tendsto_atBot (hβ₂ : 0 < c.β₂) (hβ₂' : c.β₂ < 1) {t : ℕ} (g : Fin (t + 1) → ℝ) :
    Tendsto (adNew c g) atBot (𝓝 (-adLim c t)) := by
  obtain ⟨M, V, hV, h⟩ := adNew_form hβ₂ hβ₂' g
  have h1 : c.β₂ ^ (t + 1) < 1 := pow_lt_one₀ hβ₂.le hβ₂' (by omega)
  rw [h]
  exact newestForm_tendsto_atBot hV (by linarith) (by linarith)

lemma adNew_continuous (hβ₂ : 0 < c.β₂) (hβ₂' : c.β₂ < 1) (hε : 0 < c.ε) {t : ℕ} (g : Fin (t + 1) → ℝ) :
    Continuous (adNew c g) := by
  obtain ⟨M, V, hV, h⟩ := adNew_form hβ₂ hβ₂' g
  rw [h]
  unfold newestForm
  exact Continuous.div (by fun_prop) (by fun_prop)
    fun q => (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) hε).ne'

/-- A function with different limits at +∞ and −∞ is not constant. -/
lemma exists_ne_of_limits {Φ : ℝ → ℝ} {P Q : ℝ} (hP : Tendsto Φ atTop (𝓝 P)) (hQ : Tendsto Φ atBot (𝓝 Q))
    (hPQ : P ≠ Q) : ∃ y1 y2, Φ y1 ≠ Φ y2 := by
  by_contra h
  push Not at h
  have hc : Φ = fun _ => Φ 0 := funext fun y => h y 0
  rw [hc] at hP hQ
  exact hPQ ((tendsto_nhds_unique hP tendsto_const_nhds).trans (tendsto_nhds_unique hQ tendsto_const_nhds).symm)

variable (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1) (hβ₂ : 0 < c.β₂) (hβ₂' : c.β₂ < 1) {t : ℕ} (gh gg : Fin (t + 1) → ℝ) {a₁ a₂ b₁ b₂ H G η ηG : ℝ}
include hβ0 hβ1 hβ₂ hβ₂'

/-- **The product (G − ηG·adS(gg; a₂ y + b₂))(H − η·adS(gh; a₁ y + b₁)) of an affine parameter y is not constant**
    when a₂ > 0 and the limits at ±∞ differ: with σ = sign a₁ ≠ 0 the difference of the limits is
    2 c₀ (ηG H + η σ G); with a₁ = 0 it is 2 c₀ ηG (H − η adS(gh; b₁)). -/
theorem gain_sep (ha₂ : 0 < a₂) (hne : (∃ σ : ℝ, (σ = 1 ∧ 0 < a₁ ∨ σ = -1 ∧ a₁ < 0) ∧ ηG * H + η * σ * G ≠ 0) ∨
      (a₁ = 0 ∧ ηG * (H - η * adNew c gh b₁) ≠ 0)) :
    ∃ y1 y2 : ℝ, (G - ηG * adNew c gg (a₂ * y1 + b₂)) * (H - η * adNew c gh (a₁ * y1 + b₁))
      ≠ (G - ηG * adNew c gg (a₂ * y2 + b₂)) * (H - η * adNew c gh (a₁ * y2 + b₁)) := by
  have hc0 := adLim_pos hβ0 hβ1 hβ₂ hβ₂' t
  have hgTop : Tendsto (fun y => G - ηG * adNew c gg (a₂ * y + b₂)) atTop (𝓝 (G - ηG * adLim c t)) :=
    tendsto_const_nhds.sub ((((adNew_tendsto_atTop hβ₂ hβ₂' gg).comp
      (tendsto_atTop_add_const_right _ _ (tendsto_id.const_mul_atTop ha₂)))).const_mul ηG)
  have hgBot : Tendsto (fun y => G - ηG * adNew c gg (a₂ * y + b₂)) atBot (𝓝 (G - ηG * -adLim c t)) :=
    tendsto_const_nhds.sub ((((adNew_tendsto_atBot hβ₂ hβ₂' gg).comp
      (tendsto_atBot_add_const_right _ _ (tendsto_id.const_mul_atBot ha₂)))).const_mul ηG)
  rcases hne with ⟨σ, hσ, hne⟩ | ⟨ha₁, hne⟩
  · have hhTop : Tendsto (fun y => H - η * adNew c gh (a₁ * y + b₁)) atTop (𝓝 (H - η * (σ * adLim c t))) := by
      rcases hσ with ⟨rfl, h⟩ | ⟨rfl, h⟩
      · simpa using tendsto_const_nhds.sub (((adNew_tendsto_atTop hβ₂ hβ₂' gh).comp
          (tendsto_atTop_add_const_right _ _ (tendsto_id.const_mul_atTop h))).const_mul η)
      · simpa using tendsto_const_nhds.sub (((adNew_tendsto_atBot hβ₂ hβ₂' gh).comp
          (tendsto_atBot_add_const_right _ _ (tendsto_id.const_mul_atTop_of_neg h))).const_mul η)
    have hhBot : Tendsto (fun y => H - η * adNew c gh (a₁ * y + b₁)) atBot (𝓝 (H - η * (-σ * adLim c t))) := by
      rcases hσ with ⟨rfl, h⟩ | ⟨rfl, h⟩
      · simpa using tendsto_const_nhds.sub (((adNew_tendsto_atBot hβ₂ hβ₂' gh).comp
          (tendsto_atBot_add_const_right _ _ (tendsto_id.const_mul_atBot h))).const_mul η)
      · simpa using tendsto_const_nhds.sub (((adNew_tendsto_atTop hβ₂ hβ₂' gh).comp
          (tendsto_atTop_add_const_right _ _ (tendsto_id.const_mul_atBot_of_neg h))).const_mul η)
    refine exists_ne_of_limits (hgTop.mul hhTop) (hgBot.mul hhBot) fun h => ?_
    have : 2 * adLim c t * (ηG * H + η * σ * G) = 0 := by linarith
    exact hne ((mul_eq_zero.1 this).resolve_left (mul_ne_zero two_ne_zero hc0.ne'))
  · subst ha₁
    simp only [zero_mul, zero_add] at hne ⊢
    refine exists_ne_of_limits (hgTop.mul_const _) (hgBot.mul_const _) fun h => ?_
    have : 2 * adLim c t * (ηG * (H - η * adNew c gh b₁)) = 0 := by linarith
    exact hne ((mul_eq_zero.1 this).resolve_left (mul_ne_zero two_ne_zero hc0.ne'))

end TensorEngine.Programs.AdamMlp
