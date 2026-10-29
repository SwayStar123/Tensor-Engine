/- Nondegeneracy witness for the `non-lazy tensors` desideratum, cumulative movement under Adam for bounded
   activations with an exponential tail (tanh, sigmoid): in the width-limit row `rsA` with batch 1 and one input
   `x ≠ 0` repeated, after `t` steps the hidden feature differs from its initial value on a set of initial rows of
   positive Gaussian measure exactly when some `θ q ≠ 0`, `q < t` (`adam_cumulative_moving_event_iff_exp`, any
   0 ≤ β₂ < 1; positivity only, no bound uniform in `t`). The witness rows are `farRow x R (κ/φ'(R))`: the readout
   `κ/φ'(R)` offsets the vanishing `φ'(R)`, so the hidden gradient stays Θ(1), and as `R → ∞` the displacement
   `Z_t − R` tends to `κ y_t` (`ldState` at `ℓ = νκ`, `μ = |κ|`). If `y_t(0, 0) ≠ 0` a small `κ > 0` works;
   otherwise `κ ↦ y_t(νκ, κ) − y_t(−νκ, κ)` has derivative `2ν y'_t ≠ 0` at 0 (`ldTan_pos`), so one of `±κ` works. -/
import TensorEngine.Proofs.Programs.Training.SlowTail

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

variable {d : ℕ}

/-- φ' has an exponential tail of rate ν: `φ'(R + a)/φ'(R) → e^(−ν a)` as `R → ∞`, for every shift `a`. -/
def ExpTail (φ' : ℝ → ℝ) (ν : ℝ) : Prop :=
  ∀ a, Tendsto (fun R => φ' (R + a) / φ' R) atTop (𝓝 (Real.exp (-ν * a)))

/-- On a log-Lipschitz exponential tail, `φ'(f)/φ'(R) → e^(−ν a)` when `f − R → a`. -/
lemma tendsto_ratio_shift {φ' f : ℝ → ℝ} {ν z₀ Λ a : ℝ}
    (h : ∀ a b, z₀ < a → z₀ < b → 0 < φ' a / φ' b ∧ φ' a / φ' b ≤ Real.exp (Λ * |a - b|)) (he : ExpTail φ' ν)
    (hf : Tendsto (fun R => f R - R) atTop (𝓝 a)) :
    Tendsto (fun R => φ' (f R) / φ' R) atTop (𝓝 (Real.exp (-ν * a))) := by
  have hfa : Tendsto f atTop atTop := (hf.add_atTop tendsto_id).congr fun R => sub_add_cancel _ _
  have hga : ∀ᶠ R in atTop, z₀ < R + a := (tendsto_atTop_add_const_right _ a tendsto_id).eventually_gt_atTop z₀
  have h1 := tendsto_ratio_of_logLip h (hfa.eventually_gt_atTop z₀) hga
    (by simpa [sub_sub] using hf.sub_const a)
  have h2 := h1.mul (he a)
  rw [one_mul] at h2
  refine h2.congr' (hga.mono fun R hR => div_mul_div_cancel₀ fun h0 => ?_)
  simpa [h0] using (h _ _ hR hR).1

/-! ### The scaled far-row limit -/

/-- The `R → ∞` limit on the rows `farRow x R (κ/φ'(R))`, as a function of `ℓ = νκ` and `μ = |κ|`: `(y, m, n)` with
    `Z_s − R → κ y_s`, hidden first moments `→ c_j κ m_s`, squared second-moment roots `→ c_j² κ² n_s`. -/
def ldState (η ε β₁ β₂ : ℝ) (θ : ℕ → ℝ) (c : Fin d → ℝ) (ℓ μ : ℝ) : ℕ → ℝ × ℝ × ℝ
  | 0 => (0, 0, 0)
  | s + 1 =>
    let S := ldState η ε β₁ β₂ θ c ℓ μ s
    let g := θ s * Real.exp (-ℓ * S.1)
    let m := β₁ * S.2.1 + (1 - β₁) * g
    let n := β₂ * S.2.2 + (1 - β₂) * g ^ 2
    (S.1 - η * (m / (1 - β₁ ^ (s + 1))) * kW c ε (μ * (Real.sqrt n / Real.sqrt (1 - β₂ ^ (s + 1)))), m, n)

/-- The limit second moment is nonnegative. -/
private lemma ldState_n_nonneg {η ε β₁ β₂ : ℝ} (θ : ℕ → ℝ) (c : Fin d → ℝ) (ℓ μ : ℝ) (hβ₂ : 0 ≤ β₂)
    (hβ₂' : β₂ ≤ 1) : ∀ s, 0 ≤ (ldState η ε β₁ β₂ θ c ℓ μ s).2.2
  | 0 => le_rfl
  | s + 1 => by
    have := ldState_n_nonneg (η := η) (ε := ε) (β₁ := β₁) θ c ℓ μ hβ₂ hβ₂' s
    have := sub_nonneg.2 hβ₂'
    simp only [ldState]
    positivity

/-- On the rows `farRow x R (κ/φ'(R))` the readout times `φ'(R)` tends to `κ` (its drift is bounded). -/
private lemma rsA_one_exp_readout {φ φ' : ℝ → ℝ} {η ε β₁ β₂ B κ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hB : ∀ z, |φ z| ≤ B ∧ |φ' z| ≤ B) (hε : 0 < ε) (hη : 0 ≤ η) (hφ' : Tendsto φ' atTop (𝓝 0))
    (hne : ∀ᶠ R in atTop, φ' R ≠ 0) (θ : ℕ → ℝ) (s : ℕ) :
    Tendsto (fun R => (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R (κ / φ' R))).v * φ' R) atTop (𝓝 κ) := by
  set K := s * (η * ((∑ q ∈ range s, |θ q|) * B / ((1 - β₁) * ε)))
  have h0 : Tendsto (fun R => ((rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R (κ / φ' R))).v - κ / φ' R) *
      φ' R) atTop (𝓝 0) := by
    refine squeeze_zero_norm (a := fun R => K * |φ' R|) (fun R => ?_) (by simpa using hφ'.abs.const_mul K)
    have h := (rsA_one_drift_bdd φ φ' (β₂ := β₂) x hB hβ₁ hβ₁' hε hη s θ (farRow x R (κ / φ' R))).1 s le_rfl
    dsimp only at h
    rw [(rsA_one_large_init φ φ' η ε β₁ β₂ hx θ _ R).2] at h
    rw [Real.norm_eq_abs, abs_mul]
    exact mul_le_mul_of_nonneg_right h (abs_nonneg _)
  have h := h0.add_const κ
  rw [zero_add] at h
  exact h.congr' (hne.mono fun R hR => by rw [sub_mul, div_mul_cancel₀ κ hR, sub_add_cancel])

/-- On the rows `farRow x R (κ/φ'(R))` of an exponential tail of rate ν, as `R → ∞`: `Z_s − R → κ y_s`, the hidden
    first moments tend to `c_j κ m_s` and the squared second-moment roots to `c_j² κ² n_s` (`ldState` at `ℓ = νκ`,
    `μ = |κ|`, `c_j = x_j/√d`). -/
theorem rsA_one_exp_limit {φ φ' : ℝ → ℝ} {η ε β₁ β₂ B ν z₀ Λ κ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hB : ∀ z, |φ z| ≤ B ∧ |φ' z| ≤ B) (hε : 0 < ε)
    (hη : 0 ≤ η) (hφ' : Tendsto φ' atTop (𝓝 0))
    (htail : ∀ a b, z₀ < a → z₀ < b → 0 < φ' a / φ' b ∧ φ' a / φ' b ≤ Real.exp (Λ * |a - b|)) (he : ExpTail φ' ν)
    (θ : ℕ → ℝ) (s : ℕ) :
    Tendsto (fun R => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R (κ / φ' R))).u x - R) atTop
      (𝓝 (κ * (ldState η ε β₁ β₂ θ (fun j => x j * (1 / Real.sqrt d)) (ν * κ) |κ| s).1)) ∧
    ∀ j, Tendsto (fun R => (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R (κ / φ' R))).m j) atTop
        (𝓝 (x j * (1 / Real.sqrt d) * κ * (ldState η ε β₁ β₂ θ (fun j => x j * (1 / Real.sqrt d)) (ν * κ) |κ| s).2.1)) ∧
      Tendsto (fun R => (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R (κ / φ' R))).N j ^ 2) atTop
        (𝓝 ((x j * (1 / Real.sqrt d)) ^ 2 * κ ^ 2 *
          (ldState η ε β₁ β₂ θ (fun j => x j * (1 / Real.sqrt d)) (ν * κ) |κ| s).2.2)) := by
  have hne : ∀ᶠ R in atTop, φ' R ≠ 0 := (eventually_gt_atTop z₀).mono fun R hR h0 => by
    simpa [h0] using (htail R R hR hR).1
  induction s with
  | zero =>
    refine ⟨tendsto_const_nhds.congr fun R => ?_, fun j => ⟨?_, ?_⟩⟩
    · rw [(rsA_one_large_init φ φ' η ε β₁ β₂ hx θ _ R).1, sub_self]
      simp [ldState]
    · simp [rsA, ldState]
    · simp [rsA, ldState]
  | succ s ih =>
    obtain ⟨hZ, hM⟩ := ih
    set L := ldState η ε β₁ β₂ θ (fun j => x j * (1 / Real.sqrt d)) (ν * κ) |κ| s with hL
    set G := θ s * Real.exp (-(ν * κ) * L.1) with hG
    have hsucc : ldState η ε β₁ β₂ θ (fun j => x j * (1 / Real.sqrt d)) (ν * κ) |κ| (s + 1) =
        (L.1 - η * ((β₁ * L.2.1 + (1 - β₁) * G) / (1 - β₁ ^ (s + 1))) * kW (fun j => x j * (1 / Real.sqrt d)) ε
          (|κ| * (Real.sqrt (β₂ * L.2.2 + (1 - β₂) * G ^ 2) / Real.sqrt (1 - β₂ ^ (s + 1)))),
         β₁ * L.2.1 + (1 - β₁) * G, β₂ * L.2.2 + (1 - β₂) * G ^ 2) := rfl
    rw [hsucc]
    -- the hidden gradient factor `θ_s v_s φ'(Z_s)` tends to `κ G`
    have hH : Tendsto (fun R => θ s * (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R (κ / φ' R))).v *
        φ' (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R (κ / φ' R))).u x)) atTop (𝓝 (κ * G)) := by
      have h := ((rsA_one_exp_readout (β₂ := β₂) (κ := κ) hx hβ₁ hβ₁' hB hε hη hφ' hne θ s).const_mul (θ s)).mul
        (tendsto_ratio_shift htail he hZ)
      rw [show θ s * κ * Real.exp (-ν * (κ * L.1)) = κ * G by
        rw [hG, show -ν * (κ * L.1) = -(ν * κ) * L.1 by ring]; ring] at h
      exact h.congr' (hne.mono fun R hR => by field_simp)
    have hm : ∀ j, Tendsto (fun R => (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (s + 1) θ (farRow x R (κ / φ' R))).m j)
        atTop (𝓝 (x j * (1 / Real.sqrt d) * κ * (β₁ * L.2.1 + (1 - β₁) * G))) := fun j => by
      have h := ((hM j).1.const_mul β₁).add ((hH.mul_const (x j * (1 / Real.sqrt d))).const_mul (1 - β₁))
      rw [show β₁ * (x j * (1 / Real.sqrt d) * κ * L.2.1) + (1 - β₁) * (κ * G * (x j * (1 / Real.sqrt d))) =
        x j * (1 / Real.sqrt d) * κ * (β₁ * L.2.1 + (1 - β₁) * G) by ring] at h
      exact h.congr fun R => ((rsA_one_step φ φ' η ε β₁ β₂ x s θ _).1 j).1.symm
    have hn : ∀ j, Tendsto (fun R => (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (s + 1) θ (farRow x R (κ / φ' R))).N j ^ 2)
        atTop (𝓝 ((x j * (1 / Real.sqrt d)) ^ 2 * κ ^ 2 * (β₂ * L.2.2 + (1 - β₂) * G ^ 2))) := fun j => by
      have h := ((hM j).2.const_mul β₂).add (((hH.mul_const (x j * (1 / Real.sqrt d))).pow 2).const_mul (1 - β₂))
      rw [show β₂ * ((x j * (1 / Real.sqrt d)) ^ 2 * κ ^ 2 * L.2.2) + (1 - β₂) * (κ * G * (x j * (1 / Real.sqrt d))) ^ 2
        = (x j * (1 / Real.sqrt d)) ^ 2 * κ ^ 2 * (β₂ * L.2.2 + (1 - β₂) * G ^ 2) by ring] at h
      refine h.congr fun R => ?_
      rw [((rsA_one_step φ φ' η ε β₁ β₂ x s θ _).1 j).2, Real.sq_sqrt (by have := sub_nonneg.2 hβ₂'.le; positivity)]
    refine ⟨?_, fun j => ⟨hm j, hn j⟩⟩
    have hnn : 0 ≤ β₂ * L.2.2 + (1 - β₂) * G ^ 2 := by
      have := ldState_n_nonneg (η := η) (ε := ε) (β₁ := β₁) θ (fun j => x j * (1 / Real.sqrt d)) (ν * κ) |κ| hβ₂
        hβ₂'.le s
      have := sub_nonneg.2 hβ₂'.le
      positivity
    have hb : 0 < Real.sqrt (1 - β₂ ^ (s + 1)) := Real.sqrt_pos.2 (sub_pos.2 (pow_lt_one₀ hβ₂ hβ₂' s.succ_ne_zero))
    have h := hZ.add ((tendsto_finsetSum univ fun j _ =>
      (((hm j).div_const (1 - β₁ ^ (s + 1))).div ((((hn j).sqrt.congr fun R => Real.sqrt_sq
        (rsA_one_second_moment_nonneg φ φ' η ε β₁ β₂ x _ θ _ j)).div_const _).add_const ε)
        (add_pos_of_nonneg_of_pos (div_nonneg (Real.sqrt_nonneg _) hb.le) hε).ne').mul_const
          (x j * (1 / Real.sqrt d))).const_mul (-η))
    have h' := h.congr (f₂ := fun R =>
        hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (s + 1) θ (farRow x R (κ / φ' R))).u x - R) fun R => by
      simp only [Pi.div_apply]
      linarith [(rsA_one_step φ φ' η ε β₁ β₂ x s θ (farRow x R (κ / φ' R))).2]
    convert h' using 2
    have hsq : ∀ j, Real.sqrt ((x j * (1 / Real.sqrt d)) ^ 2 * κ ^ 2 * (β₂ * L.2.2 + (1 - β₂) * G ^ 2)) =
        |x j * (1 / Real.sqrt d)| * (|κ| * Real.sqrt (β₂ * L.2.2 + (1 - β₂) * G ^ 2)) := fun j => by
      rw [Real.sqrt_mul (by positivity), Real.sqrt_mul (by positivity), Real.sqrt_sq_eq_abs, Real.sqrt_sq_eq_abs,
        mul_assoc]
    rw [kW, mul_sub, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, sub_eq_add_neg, ← Finset.sum_neg_distrib]
    refine congrArg _ (sum_congr rfl fun j _ => ?_)
    rw [hsq]
    ring

/-! ### Moving `κ` off zero -/

/-- The derivative at `κ = 0` of `(y_s, m_s)` of `ldState` along the line `(ℓ, μ) = (aκ, bκ)` (`n_s` enters through
    `μ √n_s`, whose derivative at 0 is `b √n_s(0, 0)`). -/
def ldTan (η ε β₁ β₂ : ℝ) (θ : ℕ → ℝ) (c : Fin d → ℝ) (a b : ℝ) : ℕ → ℝ × ℝ
  | 0 => (0, 0)
  | s + 1 =>
    let S := ldState η ε β₁ β₂ θ c 0 0 s
    let S' := ldState η ε β₁ β₂ θ c 0 0 (s + 1)
    let T := ldTan η ε β₁ β₂ θ c a b s
    let m := β₁ * T.2 + (1 - β₁) * (-a * θ s * S.1)
    (T.1 - η * (m / (1 - β₁ ^ (s + 1)) * kW c ε 0 +
      S'.2.1 / (1 - β₁ ^ (s + 1)) * (deriv (kW c ε) 0 * (b * (Real.sqrt S'.2.2 / Real.sqrt (1 - β₂ ^ (s + 1)))))),
     m)

/-- `κ ↦ b κ f(κ)` has derivative `b f(0)` at 0 when f is continuous there. -/
private lemma hasDerivAt_mul_self {f : ℝ → ℝ} (b : ℝ) (hf : ContinuousAt f 0) :
    HasDerivAt (fun κ => b * κ * f κ) (b * f 0) 0 := by
  rw [hasDerivAt_iff_tendsto_slope_zero]
  refine ((hf.tendsto.const_mul b).mono_left nhdsWithin_le_nhds).congr' ?_
  filter_upwards [self_mem_nhdsWithin] with κ (hκ : κ ≠ 0)
  simp only [zero_add, mul_zero, zero_mul, sub_zero, smul_eq_mul]
  field_simp

/-- Along `(aκ, bκ)` the state is differentiable at `κ = 0` with derivative `ldTan` (`n` continuous). -/
private lemma ldState_hasDerivAt {η ε β₁ β₂ : ℝ} (θ : ℕ → ℝ) (c : Fin d → ℝ) (hε : 0 < ε) (a b : ℝ) :
    ∀ s, HasDerivAt (fun κ => (ldState η ε β₁ β₂ θ c (a * κ) (b * κ) s).1) (ldTan η ε β₁ β₂ θ c a b s).1 0 ∧
      HasDerivAt (fun κ => (ldState η ε β₁ β₂ θ c (a * κ) (b * κ) s).2.1) (ldTan η ε β₁ β₂ θ c a b s).2 0 ∧
      ContinuousAt (fun κ => (ldState η ε β₁ β₂ θ c (a * κ) (b * κ) s).2.2) 0
  | 0 => ⟨hasDerivAt_const _ _, hasDerivAt_const _ _, continuousAt_const⟩
  | s + 1 => by
    obtain ⟨hy, hm, hn⟩ := ldState_hasDerivAt θ c hε a b s
    have hg := (((hasDerivAt_id' (0 : ℝ)).const_mul a).neg.mul hy).exp.const_mul (θ s)
    have hm' := (hm.const_mul β₁).add (hg.const_mul (1 - β₁))
    have hn' : ContinuousAt (fun κ => β₂ * (ldState η ε β₁ β₂ θ c (a * κ) (b * κ) s).2.2 +
        (1 - β₂) * (θ s * Real.exp (-(a * κ) * (ldState η ε β₁ β₂ θ c (a * κ) (b * κ) s).1)) ^ 2) 0 :=
      (hn.tendsto.const_mul β₂).add ((hg.continuousAt.tendsto.pow 2).const_mul (1 - β₂))
    have hu := hasDerivAt_mul_self b ((Real.continuous_sqrt.continuousAt.comp hn').div_const
      (Real.sqrt (1 - β₂ ^ (s + 1))))
    have hK := HasDerivAt.comp_of_eq 0
      (kW_analyticAt (c := c) (y := 0) fun j => by simpa using hε).differentiableAt.hasDerivAt hu (by simp)
    have hy' := hy.sub (((hm'.div_const (1 - β₁ ^ (s + 1))).const_mul η).mul hK)
    refine ⟨(hy'.congr_of_eventuallyEq (Eventually.of_forall fun κ => rfl)).congr_deriv ?_, hm'.congr_deriv ?_, hn'⟩
    · simp [ldTan, ldState]
      ring
    · simp only [ldTan, Pi.neg_apply, Pi.mul_apply, mul_zero, neg_zero, zero_mul, Real.exp_zero, mul_one,
        add_zero]
      ring

/-- Along `(aκ, bκ)` and `(a'κ, bκ)` the tangents differ by `a − a'` times the `ℓ`-tangent. -/
private lemma ldTan_sub {η ε β₁ β₂ : ℝ} (θ : ℕ → ℝ) (c : Fin d → ℝ) (a a' b : ℝ) : ∀ s,
    (ldTan η ε β₁ β₂ θ c a b s).1 - (ldTan η ε β₁ β₂ θ c a' b s).1 = (a - a') * (ldTan η ε β₁ β₂ θ c 1 0 s).1 ∧
      (ldTan η ε β₁ β₂ θ c a b s).2 - (ldTan η ε β₁ β₂ θ c a' b s).2 = (a - a') * (ldTan η ε β₁ β₂ θ c 1 0 s).2
  | 0 => by simp [ldTan]
  | s + 1 => by
    obtain ⟨h1, h2⟩ := ldTan_sub θ c a a' b s
    simp only [ldTan]
    exact ⟨by linear_combination h1 - η * kW c ε 0 / (1 - β₁ ^ (s + 1)) * β₁ * h2, by linear_combination β₁ * h2⟩

/-- If `y_t(0, 0) = 0` and some `θ q ≠ 0`, `q < t`, the `ℓ`-tangent of `y_t` is positive: with `k_s > 0` the steps,
    `y_(s+1) = y_s − k_s m_(s+1)`, the tangent satisfies `y'_t ≥ Σ_(s<t) (y_(s+1) − y_s)²/2 − y_t²/2`. -/
private lemma ldTan_pos {η ε β₁ β₂ : ℝ} (θ : ℕ → ℝ) {c : Fin d → ℝ} {t : ℕ} (hc : ∃ j, c j ≠ 0) (hη : 0 < η)
    (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (h0 : (ldState η ε β₁ β₂ θ c 0 0 t).1 = 0)
    (hθ : ∃ q < t, θ q ≠ 0) : 0 < (ldTan η ε β₁ β₂ θ c 1 0 t).1 := by
  set y := fun s => (ldState η ε β₁ β₂ θ c 0 0 s).1 with hyd
  set m := fun s => (ldState η ε β₁ β₂ θ c 0 0 s).2.1 with hmd
  set dy := fun s => (ldTan η ε β₁ β₂ θ c 1 0 s).1 with hdyd
  set dm := fun s => (ldTan η ε β₁ β₂ θ c 1 0 s).2 with hdmd
  set k := fun s : ℕ => η * kW c ε 0 / (1 - β₁ ^ (s + 1)) with hkd
  have hk : ∀ s, 0 < k s := fun s => by
    obtain ⟨j₀, hj₀⟩ := hc
    have hW : 0 < kW c ε 0 := Finset.sum_pos' (fun j _ => by positivity)
      ⟨j₀, mem_univ _, by simpa using div_pos (pow_pos (abs_pos.2 hj₀) 2) hε⟩
    exact div_pos (mul_pos hη hW) (sub_pos.2 (pow_lt_one₀ hβ₁ hβ₁' s.succ_ne_zero))
  have hm : ∀ s, m (s + 1) = β₁ * m s + (1 - β₁) * θ s := fun s => by simp [hmd, ldState]
  have hy : ∀ s, y (s + 1) = y s - k s * m (s + 1) := fun s => by simp [hyd, hmd, hkd, ldState]; ring
  have hdm : ∀ s, dm (s + 1) = β₁ * dm s - (1 - β₁) * θ s * y s := fun s => by simp [hdmd, hyd, ldTan]; ring
  have hdy : ∀ s, dy (s + 1) = dy s - k s * dm (s + 1) := fun s => by simp [hdyd, hdmd, hkd, ldTan]; ring
  have hI : ∀ s, dm (s + 1) ≤ -(m (s + 1) * y s) := fun s => by
    induction s with
    | zero => simp [hdmd, hmd, hyd, ldTan, ldState]
    | succ s ih =>
      rw [hdm, hm (s + 1), hy s]
      nlinarith [mul_nonneg hβ₁ (mul_nonneg (hk s).le (sq_nonneg (m (s + 1))))]
  have hJ : ∀ n, ∑ s ∈ range n, (y (s + 1) - y s) ^ 2 / 2 - y n ^ 2 / 2 ≤ dy n := fun n => by
    induction n with
    | zero => simp [hyd, hdyd, ldState, ldTan]
    | succ n ih =>
      have := mul_le_mul_of_nonneg_left (hI n) (hk n).le
      rw [sum_range_succ, hdy, hy n]
      nlinarith
  -- some step moves `y`: otherwise every `m_(s+1)`, hence every `θ_s`, `s < t`, vanishes
  obtain ⟨q, hq, hθq⟩ := hθ
  have hmq : ∃ s < t, m (s + 1) ≠ 0 := by
    by_contra h
    push Not at h
    have hm0 : ∀ s ≤ t, m s = 0 := fun s hs => by
      rcases s with _ | s
      · simp [hmd, ldState]
      · exact h s (by omega)
    apply hθq
    have := hm q
    rw [hm0 q hq.le, hm0 (q + 1) hq] at this
    exact (mul_eq_zero.1 (by linarith : (1 - β₁) * θ q = 0)).resolve_left (sub_pos.2 hβ₁').ne'
  obtain ⟨s, hs, hms⟩ := hmq
  have hpos : 0 < ∑ s ∈ range t, (y (s + 1) - y s) ^ 2 / 2 :=
    Finset.sum_pos' (fun _ _ => by positivity) ⟨s, mem_range.2 hs, by
      rw [hy s, sub_sub_cancel_left, neg_sq]
      exact div_pos (pow_pos (abs_pos.2 (mul_ne_zero (hk s).ne' hms)) 2 |>.trans_eq (sq_abs _)) two_pos⟩
  have := hJ t
  simp only [hyd] at this
  rw [h0] at this
  simp only [hyd] at hpos
  linarith

/-- Some `κ` makes the scaled far-row displacement `κ y_t(νκ, |κ|)` nonzero when some `θ q ≠ 0`, `q < t` (ν ≠ 0,
    some `c_j ≠ 0`): a small `κ > 0` if `y_t(0, 0) ≠ 0`, else one of `±κ` (`ldTan_pos`). -/
lemma exists_ldY_ne {η ε β₁ β₂ ν : ℝ} (θ : ℕ → ℝ) {c : Fin d → ℝ} {t : ℕ} (hc : ∃ j, c j ≠ 0) (hν : ν ≠ 0)
    (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hθ : ∃ q < t, θ q ≠ 0) :
    ∃ κ, κ * (ldState η ε β₁ β₂ θ c (ν * κ) |κ| t).1 ≠ 0 := by
  have hG := fun a => (ldState_hasDerivAt (η := η) (β₁ := β₁) (β₂ := β₂) θ c hε a 1 t).1
  have hpos : ∀ᶠ κ in 𝓝[>] (0 : ℝ), 0 < κ := self_mem_nhdsWithin
  obtain ⟨κ, hκ, hne⟩ : ∃ κ > 0, (ldState η ε β₁ β₂ θ c (ν * κ) (1 * κ) t).1 ≠ 0 ∨
      (ldState η ε β₁ β₂ θ c (-ν * κ) (1 * κ) t).1 ≠ 0 := by
    by_cases h0 : (ldState η ε β₁ β₂ θ c 0 0 t).1 = 0
    · -- `κ ↦ y_t(νκ, κ) − y_t(−νκ, κ)` has derivative `2ν y'_t ≠ 0` at 0
      have hD := (hG ν).sub (hG (-ν))
      rw [(ldTan_sub θ c ν (-ν) 1 t).1] at hD
      have hD0 : (ν - -ν) * (ldTan η ε β₁ β₂ θ c 1 0 t).1 ≠ 0 :=
        mul_ne_zero (by intro h; apply hν; linarith) (ldTan_pos θ hc hη hε hβ₁ hβ₁' h0 hθ).ne'
      obtain ⟨κ, hκ0, hκ⟩ := (((hD.eventually_ne (c := 0) hD0).filter_mono
        (nhdsWithin_mono (0 : ℝ) fun κ (h : κ ∈ Set.Ioi 0) => (ne_of_gt h : κ ≠ 0))).and hpos).exists
      refine ⟨κ, hκ, ?_⟩
      by_contra h
      push Not at h
      exact hκ0 (by simp only [Pi.sub_apply, h.1, h.2, sub_self])
    · obtain ⟨κ, hκ0, hκ⟩ := ((((hG ν).continuousAt.eventually_ne (by simpa using h0)).filter_mono
        nhdsWithin_le_nhds).and hpos).exists
      exact ⟨κ, hκ, Or.inl hκ0⟩
  rcases hne with h | h
  · refine ⟨κ, mul_ne_zero hκ.ne' ?_⟩
    simpa [abs_of_pos hκ] using h
  · refine ⟨-κ, mul_ne_zero (neg_ne_zero.2 hκ.ne') ?_⟩
    simpa [abs_of_pos hκ] using h

/-- **Cumulative movement, bounded activations with an exponential tail**: under `SlowTail` and `ExpTail φ' ν`
    (ν ≠ 0; tanh ν = 2, sigmoid ν = 1), after `t` Adam steps the hidden feature `φ(Z_t)` differs from `φ(Z_0)` on a
    set of initial rows of positive Gaussian measure exactly when some `θ q ≠ 0`, `q < t`. Verifies the `non-lazy
    tensors` desideratum's nondegeneracy witness for cumulative hidden-feature movement under Adam for bounded
    activations (one hidden layer, any input dimension `d`, batch 1, the same input `x ≠ 0` at every step,
    0 ≤ β₂ < 1; positive measure only, possibly exponentially small, no bound uniform in `t`). -/
theorem adam_cumulative_moving_event_iff_exp {φ φ' : ℝ → ℝ} {η ε β₁ β₂ ν : ℝ} {x : Fin d → ℝ}
    (hφ : SlowTail φ φ') (he : ExpTail φ' ν) (hν : ν ≠ 0) (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x) ≠
      φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x)} ↔ ∃ q < t, θ q ≠ 0 := by
  refine ⟨exists_theta_ne_of_cumulative_event hβ₁ θ, fun hθ => ?_⟩
  obtain ⟨B, hB⟩ := hφ.bdd
  obtain ⟨z₀, Λ, hcont, hinj, hlog⟩ := hφ.tail
  obtain ⟨j₀, hj₀⟩ := Function.ne_iff.1 hx
  obtain ⟨κ, hκ⟩ := exists_ldY_ne (β₂ := β₂) θ (c := fun j => x j * (1 / Real.sqrt d)) ⟨j₀, coord_ne_zero hj₀⟩
    hν hη hε hβ₁ hβ₁' hθ
  have hlim := fun s => (rsA_one_exp_limit (κ := κ) hx hβ₁ hβ₁' hβ₂ hβ₂' hB hε hη.le hφ.deriv hlog he θ s).1
  refine measure_pos_of_far hφ.cont hcont hinj hε θ (fun R => farRow x R (κ / φ' R))
    (fun s => ((hlim s).add_atTop tendsto_id).congr fun R => sub_add_cancel _ _)
    (((hlim t).eventually_ne hκ).mono fun R h he => h ?_)
  rw [he, (rsA_one_large_init φ φ' η ε β₁ β₂ hx θ _ R).1, sub_self]

/-! ### tanh and sigmoid -/

/-- `cosh R / cosh (R + a) → e^(−a)`. -/
private lemma tendsto_cosh_ratio (a : ℝ) :
    Tendsto (fun R => Real.cosh R / Real.cosh (R + a)) atTop (𝓝 (Real.exp (-a))) := by
  have hu : Tendsto (fun R => Real.exp (-(2 * R))) atTop (𝓝 0) :=
    Real.tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.const_mul_atTop two_pos)
  have h := (hu.const_add 1).div ((hu.mul_const (Real.exp (-a))).const_add (Real.exp a)) (by simp [Real.exp_ne_zero])
  rw [zero_mul, add_zero, add_zero, one_div, ← Real.exp_neg] at h
  refine h.congr fun R => ?_
  simp only [Pi.div_apply, Real.cosh_eq, Real.exp_neg, two_mul, Real.exp_add]
  field_simp

/-- The squared hyperbolic secant has an exponential tail of rate 2. -/
private lemma tendsto_sech_sq_ratio (a : ℝ) :
    Tendsto (fun R => (1 / Real.cosh (R + a) ^ 2) / (1 / Real.cosh R ^ 2)) atTop (𝓝 (Real.exp (-2 * a))) := by
  have h := (tendsto_cosh_ratio a).pow 2
  rw [← Real.exp_nat_mul, show ((2 : ℕ) : ℝ) * -a = -2 * a by push_cast; ring] at h
  refine h.congr fun R => ?_
  have := Real.cosh_pos R
  have := Real.cosh_pos (R + a)
  field_simp

/-- tanh's shipped derivative has an exponential tail of rate 2. -/
theorem expTail_tanh : ExpTail (Ops.tanhVjp 1) 2 := fun a => by
  simpa only [tanhVjp_one_eq] using tendsto_sech_sq_ratio a

/-- sigmoid's shipped derivative has an exponential tail of rate 1. -/
theorem expTail_sigmoid : ExpTail (Ops.sigmoidVjp 1) 1 := fun a => by
  have h := (tendsto_sech_sq_ratio (a / 2)).comp (tendsto_id.atTop_div_const two_pos)
  rw [show -2 * (a / 2) = -1 * a by ring] at h
  refine h.congr fun R => ?_
  simp only [Function.comp, id, sigmoidVjp_one_eq, add_div]
  field_simp

/-- tanh: after `t` Adam steps the hidden feature differs from its initial value on a positive-measure set exactly
    when some `θ q ≠ 0`, `q < t` (one hidden layer, any `d`, batch 1, the same input `x ≠ 0` at every step,
    0 ≤ β₂ < 1; possibly exponentially small, no bound uniform in `t`). -/
theorem tanh_adam_cumulative_moving_event_iff {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hη : 0 < η)
    (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | Ops.tanhAct (hu (rsA Ops.tanhAct (Ops.tanhVjp 1) η ε β₁ β₂ 1 (fun _ => x) t θ r).u x) ≠
      Ops.tanhAct (hu (rsA Ops.tanhAct (Ops.tanhVjp 1) η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x)} ↔ ∃ q < t, θ q ≠ 0 :=
  adam_cumulative_moving_event_iff_exp slowTail_tanh expTail_tanh two_ne_zero hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t

/-- sigmoid: after `t` Adam steps the hidden feature differs from its initial value on a positive-measure set
    exactly when some `θ q ≠ 0`, `q < t` (one hidden layer, any `d`, batch 1, the same input `x ≠ 0` at every step,
    0 ≤ β₂ < 1; possibly exponentially small, no bound uniform in `t`). -/
theorem sigmoid_adam_cumulative_moving_event_iff {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hη : 0 < η)
    (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | Ops.sigmoid (hu (rsA Ops.sigmoid (Ops.sigmoidVjp 1) η ε β₁ β₂ 1 (fun _ => x) t θ r).u x) ≠
      Ops.sigmoid (hu (rsA Ops.sigmoid (Ops.sigmoidVjp 1) η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x)} ↔
      ∃ q < t, θ q ≠ 0 :=
  adam_cumulative_moving_event_iff_exp slowTail_sigmoid expTail_sigmoid one_ne_zero hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t

end TensorEngine.Programs.Training
