/- Hidden-feature movement under Adam for activations with a flat edge (relu6, hardsigmoid with their shipped VJPs),
   in the width-limit row `rsA` (batch 1, one input `x ≠ 0` repeated at every step, any `d`). Cumulative: after `t`
   steps `φ(Z_t)` differs from `φ(Z_0)` on a set of initial rows of positive Gaussian measure exactly when some
   `θ q ≠ 0`, `q < t`, for all η, ε > 0, 0 ≤ β₁ < 1, 0 ≤ β₂ < 1 (`adam_cumulative_moving_event_iff_flat`): a row just
   below the edge is carried past it by the first nonzero θ and stays there. Per step this fails: saturation is
   absorbing, and an explicit relu6 run (η = 1000, ε = 1, β₁ = 0) has `θ 2 ≠ 0` yet an empty third-step moving event
   (`relu6_adam_moving_event_counterexample`). Per-step movement holds when a learning-rate window keeps the row on
   one linear piece (`adam_moving_event_of_window`). -/
import TensorEngine.Proofs.Programs.Training.AdamMove

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

variable {d : ℕ}

/-- An activation with a flat edge at `e`: constant (`φ' = 0`, `φ = φ(e)`) beyond `e`, and on `(e − w, e)` a
    continuous nonzero `φ'` with `φ ≠ φ(e)`. -/
structure FlatEdge (φ φ' : ℝ → ℝ) (e w : ℝ) : Prop where
  cont : Continuous φ
  width : 0 < w
  flat : ∀ z, e < z → φ' z = 0 ∧ φ z = φ e
  contOn : ContinuousOn φ' (Set.Ioo (e - w) e)
  slope : ∀ z ∈ Set.Ioo (e - w) e, φ' z ≠ 0 ∧ φ z ≠ φ e

/-- If the realised hidden gradients `θ_q v_q φ'(Z_q)` vanish for `q ≤ s` except at `p ≤ s`, the `(s+1)`-th step is
    `−η ((1−β₁) β₁^(s−p) g_p/(1−β₁^(s+1))) Σ_j c_j²/D_j`. -/
private lemma rsA_one_step_single (φ φ' : ℝ → ℝ) (η ε β₁ β₂ : ℝ) (x : Fin d → ℝ) (θ : ℕ → ℝ)
    (r : Fin (d + 1) → ℝ) {p s : ℕ} (hps : p ≤ s)
    (h : ∀ q ≤ s, q ≠ p → θ q * (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) q θ r).v *
      φ' (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) q θ r).u x) = 0) :
    hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (s + 1) θ r).u x - hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r).u x =
      -η * ((1 - β₁) * β₁ ^ (s - p) * (θ p * (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) p θ r).v *
        φ' (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) p θ r).u x)) / (1 - β₁ ^ (s + 1))) *
      ∑ j, (x j * (1 / Real.sqrt d)) ^ 2 /
        ((rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (s + 1) θ r).N j / Real.sqrt (1 - β₂ ^ (s + 1)) + ε) := by
  rw [rsA_one_step_mul, sum_eq_single p (fun q hq hqp => by
    rw [h q (Nat.lt_succ_iff.1 (mem_range.1 hq)) hqp, mul_zero])
    (fun hp => absurd (mem_range.2 (Nat.lt_succ_of_le hps)) hp), Nat.add_sub_cancel]

/-- **Cumulative movement, flat edge**: after `t` Adam steps the hidden feature `φ(Z_t)` differs from its initial
    value on a set of initial rows of positive Gaussian measure exactly when some `θ q ≠ 0`, `q < t`. Verifies the
    `non-lazy tensors` desideratum's nondegeneracy witness under Adam for clamped activations (`FlatEdge`: relu6,
    hardsigmoid), for all η, ε > 0, 0 ≤ β₁ < 1, 0 ≤ β₂ < 1 (one hidden layer, any input dimension `d`, batch 1, the
    same input `x ≠ 0` at every step; positive measure only, no bound uniform in `t`). Witness rows start just below
    the edge with the readout sign that makes the first nonzero θ push them past it; beyond the edge φ' = 0, so only
    that step's momentum acts, pushing further out. -/
theorem adam_cumulative_moving_event_iff_flat {φ φ' : ℝ → ℝ} {e w η ε β₁ β₂ : ℝ} {x : Fin d → ℝ}
    (hφ : FlatEdge φ φ' e w) (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
    (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x) ≠
      φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x)} ↔ ∃ q < t, θ q ≠ 0 := by
  classical
  refine ⟨exists_theta_ne_of_cumulative_event hβ₁ θ, fun hθ => ?_⟩
  obtain ⟨j₀, hj₀⟩ := Function.ne_iff.1 hx
  -- p: the first nonzero loss derivative
  have hex : ∃ q, θ q ≠ 0 := let ⟨q, _, hq⟩ := hθ; ⟨q, hq⟩
  set p := Nat.find hex
  have hp : θ p ≠ 0 := Nat.find_spec hex
  have hpre : ∀ q < p, θ q = 0 := fun q hq => not_not.1 (Nat.find_min hex hq)
  have hpt : p < t := let ⟨_, hq, hne⟩ := hθ; lt_of_le_of_lt (Nat.find_min' hex hne) hq
  -- the step-p gradient will be −K, with a K that makes coordinate j₀'s denominator 2ε
  set c₀ := |x j₀ * (1 / Real.sqrt d)|
  have hc₀ : 0 < c₀ := abs_pos.2 (coord_ne_zero hj₀)
  have hb₁ : 0 < 1 - β₁ ^ (p + 1) := sub_pos.2 (pow_lt_one₀ hβ₁ hβ₁' p.succ_ne_zero)
  have hb₂ : 0 < Real.sqrt (1 - β₂ ^ (p + 1)) :=
    Real.sqrt_pos.2 (sub_pos.2 (pow_lt_one₀ hβ₂ hβ₂' p.succ_ne_zero))
  set a := Real.sqrt (1 - β₂) / Real.sqrt (1 - β₂ ^ (p + 1))
  have ha : 0 < a := div_pos (Real.sqrt_pos.2 (sub_pos.2 hβ₂')) hb₂
  set K := ε / (c₀ * a)
  have hK : 0 < K := div_pos hε (mul_pos hc₀ ha)
  have haK : a * K * c₀ = ε := by
    simp only [K]
    field_simp
  -- Γ: a lower bound on the step-(p+1) displacement; the row starts δ < Γ below the edge
  set Γ := η * (1 - β₁) * K / (1 - β₁ ^ (p + 1)) * (c₀ ^ 2 / (2 * ε))
  have hcoef : 0 < η * (1 - β₁) * K / (1 - β₁ ^ (p + 1)) := div_pos (mul_pos (mul_pos hη (sub_pos.2 hβ₁')) hK) hb₁
  have hΓ : 0 < Γ := mul_pos hcoef (div_pos (pow_pos hc₀ 2) (mul_pos two_pos hε))
  set δ := min w Γ / 2
  have hδ : 0 < δ := half_pos (lt_min hφ.width hΓ)
  have hδw : δ < w := (half_lt_self (lt_min hφ.width hΓ)).trans_le (min_le_left _ _)
  have hδΓ : δ < Γ := (half_lt_self (lt_min hφ.width hΓ)).trans_le (min_le_right _ _)
  have hz₀ : e - δ ∈ Set.Ioo (e - w) e := ⟨by linarith, by linarith⟩
  set v₀ := -K / (θ p * φ' (e - δ))
  set r₀ := farRow x (e - δ) v₀
  have hZ0 : hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) 0 θ r₀).u x = e - δ :=
    (rsA_one_large_init φ φ' η ε β₁ β₂ hx θ v₀ (e - δ)).1
  have hv0 : (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) 0 θ r₀).v = v₀ := (rsA_one_large_init φ φ' η ε β₁ β₂ hx θ v₀ (e - δ)).2
  have hpref := rsA_one_prefix (φ := φ) (φ' := φ') (η := η) (ε := ε) (β₂ := β₂) x hβ₁ hpre r₀
  have hg : θ p * (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) p θ r₀).v *
      φ' (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) p θ r₀).u x) = -K := by
    rw [(hpref p le_rfl).2, (hpref p le_rfl).1, hv0, hZ0, show θ p * v₀ * φ' (e - δ) =
      -K * ((θ p * φ' (e - δ)) / (θ p * φ' (e - δ))) by ring, div_self (mul_ne_zero hp (hφ.slope _ hz₀).1), mul_one]
  have hD : ∀ s j, 0 < (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (s + 1) θ r₀).N j / Real.sqrt (1 - β₂ ^ (s + 1)) + ε :=
    fun s j => add_pos_of_nonneg_of_pos (div_nonneg (rsA_one_second_moment_nonneg φ φ' η ε β₁ β₂ x (s + 1) θ r₀ j)
      (Real.sqrt_nonneg _)) hε
  -- step p + 1 carries the row past the edge
  have hN : (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (p + 1) θ r₀).N j₀ / Real.sqrt (1 - β₂ ^ (p + 1)) = ε := by
    rw [rsA_one_second_moment_sqrt φ φ' η ε β₁ β₂ x hβ₂ hβ₂' (p + 1) θ r₀ j₀,
      sum_eq_single p (fun q hq hqp => by rw [hpre q (by have := mem_range.1 hq; omega)]; ring)
        (fun h => absurd (mem_range.2 p.lt_succ_self) h), hg, Nat.add_sub_cancel, Nat.sub_self, pow_zero, mul_one,
      Real.sqrt_mul (sub_nonneg.2 hβ₂'.le), Real.sqrt_sq_eq_abs, abs_mul, abs_neg, abs_of_pos hK, ← haK]
    simp only [a, c₀]
    ring
  have hgap : e < hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (p + 1) θ r₀).u x := by
    have hstep := rsA_one_step_single φ φ' η ε β₁ β₂ x θ r₀ (p := p) (s := p) le_rfl fun q hq hqp => by
      rw [hpre q (by omega), zero_mul, zero_mul]
    rw [Nat.sub_self, pow_zero, mul_one, hg] at hstep
    have hsum : c₀ ^ 2 / (2 * ε) ≤ ∑ j, (x j * (1 / Real.sqrt d)) ^ 2 /
        ((rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (p + 1) θ r₀).N j / Real.sqrt (1 - β₂ ^ (p + 1)) + ε) := by
      have h := single_le_sum (f := fun j => (x j * (1 / Real.sqrt d)) ^ 2 /
        ((rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (p + 1) θ r₀).N j / Real.sqrt (1 - β₂ ^ (p + 1)) + ε))
        (fun j _ => div_nonneg (sq_nonneg _) (hD p j).le) (mem_univ j₀)
      simp only [hN, ← sq_abs (x j₀ * (1 / Real.sqrt d))] at h
      rwa [two_mul]
    have hmove : Γ ≤ hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (p + 1) θ r₀).u x -
        hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) p θ r₀).u x := by
      rw [hstep]
      calc Γ ≤ η * (1 - β₁) * K / (1 - β₁ ^ (p + 1)) * ∑ j, (x j * (1 / Real.sqrt d)) ^ 2 /
            ((rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (p + 1) θ r₀).N j / Real.sqrt (1 - β₂ ^ (p + 1)) + ε) :=
          mul_le_mul_of_nonneg_left hsum hcoef.le
        _ = _ := by ring
    rw [(hpref p le_rfl).1, hZ0] at hmove
    linarith
  -- beyond the edge φ' = 0: only the step-p momentum acts, and it pushes outwards
  have hfroz : ∀ k, ∀ i ≤ k, hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (p + 1) θ r₀).u x ≤
      hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (p + 1 + i) θ r₀).u x := by
    intro k
    induction k with
    | zero =>
      intro i hi
      obtain rfl : i = 0 := by omega
      exact le_rfl
    | succ k ih =>
      intro i hi
      rcases Nat.lt_or_ge i (k + 1) with hlt | hge
      · exact ih i (by omega)
      obtain rfl : i = k + 1 := by omega
      have hstep := rsA_one_step_single φ φ' η ε β₁ β₂ x θ r₀ (p := p) (s := p + 1 + k) (by omega) fun q hq hqp => by
        rcases Nat.lt_or_ge q p with hqp' | hqp'
        · rw [hpre q hqp', zero_mul, zero_mul]
        · have h := ih (q - (p + 1)) (by omega)
          rw [show p + 1 + (q - (p + 1)) = q by omega] at h
          rw [(hφ.flat _ (hgap.trans_le h)).1, mul_zero]
      rw [hg] at hstep
      have hnn : 0 ≤ hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (p + 1 + k + 1) θ r₀).u x -
          hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (p + 1 + k) θ r₀).u x := by
        rw [hstep, show ∀ y : ℝ, -η * ((1 - β₁) * β₁ ^ (p + 1 + k - p) * -K / (1 - β₁ ^ (p + 1 + k + 1))) * y =
          η * (1 - β₁) * β₁ ^ (p + 1 + k - p) * K / (1 - β₁ ^ (p + 1 + k + 1)) * y from fun y => by ring]
        exact mul_nonneg (div_nonneg (mul_nonneg (mul_nonneg (mul_nonneg hη.le (sub_pos.2 hβ₁').le)
          (pow_nonneg hβ₁ _)) hK.le) (sub_pos.2 (pow_lt_one₀ hβ₁ hβ₁' (by omega))).le)
          (sum_nonneg fun j _ => div_nonneg (sq_nonneg _) (hD _ j).le)
      rw [← add_assoc]
      linarith [ih k le_rfl]
  have hpast : ∀ s, p < s → e < hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r₀).u x := fun s hs => by
    have h := hfroz (s - (p + 1)) _ le_rfl
    rw [show p + 1 + (s - (p + 1)) = s by omega] at h
    exact hgap.trans_le h
  refine measure_pos_of_row hφ.cont hε θ (O := Set.Ioi e ×ˢ Set.Ioo (e - w) e) (isOpen_Ioi.prod isOpen_Ioo)
    (fun q hq h => (hφ.slope _ hq.2).2 ((hφ.flat _ hq.1).2.symm.trans h).symm) r₀
    (Set.mk_mem_prod (hpast t hpt) (hZ0 ▸ hz₀)) fun s hs => ?_
  rcases Nat.lt_or_ge p s with hps | hps
  · exact continuousAt_const.congr ((eventually_gt_nhds (hpast s hps)).mono fun z hz => (hφ.flat z hz).1.symm)
  · rw [(hpref s hps).1, hZ0]
    exact hφ.contOn.continuousAt (Ioo_mem_nhds hz₀.1 hz₀.2)

/-- relu6 with its shipped VJP (zero at the kinks) has a flat edge at 6 of width 6. -/
theorem flatEdge_relu6 : FlatEdge Ops.relu6 (Ops.relu6Vjp 1) 6 6 where
  cont := by
    rw [show (Ops.relu6 : ℝ → ℝ) = fun z => min (max z 0) 6 from funext Ops.relu6_real]
    fun_prop
  width := by norm_num
  flat z hz := by
    rw [Ops.relu6Vjp_real, Ops.relu6_real, Ops.relu6_real, max_eq_left (by linarith : (0 : ℝ) ≤ z),
      min_eq_right hz.le]
    exact ⟨ite_eq_right fun h => lt_asymm h.2 hz, by norm_num⟩
  contOn := (continuousOn_const (c := (1 : ℝ))).congr fun z hz => by
    rw [Ops.relu6Vjp_real, ite_eq_left (by simpa using hz)]
  slope z hz := by
    have hz' : 0 < z ∧ z < 6 := by simpa using hz
    rw [Ops.relu6Vjp_real, ite_eq_left hz', Ops.relu6_real, Ops.relu6_real, max_eq_left hz'.1.le,
      min_eq_left hz'.2.le]
    refine ⟨one_ne_zero, fun h => ?_⟩
    norm_num at h
    linarith

/-- hardsigmoid with its shipped VJP (zero at the kinks, slope ATen's float32 1/6) has a flat edge at 3 of
    width 6. -/
theorem flatEdge_hardSigmoid : FlatEdge Ops.hardSigmoid (Ops.hardSigmoidVjp 1) 3 6 where
  cont := by
    rw [show (Ops.hardSigmoid : ℝ → ℝ) = fun z => min (max (z / 6 + 1 / 2) 0) 1 from funext Ops.hardSigmoid_real]
    fun_prop
  width := by norm_num
  flat z hz := by
    rw [Ops.hardSigmoidVjp_real, Ops.hardSigmoid_real, Ops.hardSigmoid_real,
      max_eq_left (by linarith : (0 : ℝ) ≤ z / 6 + 1 / 2), min_eq_right (by linarith : (1 : ℝ) ≤ z / 6 + 1 / 2)]
    exact ⟨ite_eq_right fun h => lt_asymm h.2 hz, by norm_num⟩
  contOn := (continuousOn_const (c := (11184811 / 67108864 : ℝ))).congr fun z hz => by
    have hz' : -3 < z ∧ z < 3 := by norm_num at hz; exact hz
    rw [Ops.hardSigmoidVjp_real, ite_eq_left hz', one_mul]
  slope z hz := by
    have hz' : -3 < z ∧ z < 3 := by norm_num at hz; exact hz
    rw [Ops.hardSigmoidVjp_real, ite_eq_left hz', Ops.hardSigmoid_real, Ops.hardSigmoid_real,
      max_eq_left (by linarith : (0 : ℝ) ≤ z / 6 + 1 / 2), min_eq_left (by linarith : z / 6 + 1 / 2 ≤ 1)]
    refine ⟨by norm_num, fun h => ?_⟩
    norm_num at h
    linarith

/-- relu6: after `t` Adam steps the hidden feature differs from its initial value on a positive-measure set exactly
    when some `θ q ≠ 0`, `q < t` (all η, ε > 0, 0 ≤ β₁ < 1, 0 ≤ β₂ < 1; one hidden layer, any `d`, batch 1, the same
    input `x ≠ 0` at every step; possibly exponentially small, no bound uniform in `t`). -/
theorem relu6_adam_cumulative_moving_event_iff {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hη : 0 < η)
    (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | Ops.relu6 (hu (rsA Ops.relu6 (Ops.relu6Vjp 1) η ε β₁ β₂ 1 (fun _ => x) t θ r).u x) ≠
      Ops.relu6 (hu (rsA Ops.relu6 (Ops.relu6Vjp 1) η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x)} ↔ ∃ q < t, θ q ≠ 0 :=
  adam_cumulative_moving_event_iff_flat flatEdge_relu6 hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t

/-- hardsigmoid: after `t` Adam steps the hidden feature differs from its initial value on a positive-measure set
    exactly when some `θ q ≠ 0`, `q < t` (all η, ε > 0, 0 ≤ β₁ < 1, 0 ≤ β₂ < 1; one hidden layer, any `d`, batch 1,
    the same input `x ≠ 0` at every step; possibly exponentially small, no bound uniform in `t`). -/
theorem hardSigmoid_adam_cumulative_moving_event_iff {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hη : 0 < η)
    (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | Ops.hardSigmoid (hu (rsA Ops.hardSigmoid (Ops.hardSigmoidVjp 1) η ε β₁ β₂ 1 (fun _ => x) t
        θ r).u x) ≠
      Ops.hardSigmoid (hu (rsA Ops.hardSigmoid (Ops.hardSigmoidVjp 1) η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x)} ↔
      ∃ q < t, θ q ≠ 0 :=
  adam_cumulative_moving_event_iff_flat flatEdge_hardSigmoid hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t

/-! ### Per step -/

/-- **Per-step movement under a learning-rate window**: if φ is continuous, φ' = k ≠ 0 and φ is injective on
    `(a, b)`, and the total Adam drift `η ‖c‖₁ Σ_{q ≤ t} adamC_(q+1)` (`c_j = x_j/√d`, `rsA_one_drift`) is below half
    the width of `(a, b)`, then the `(t+1)`-th Adam step changes the hidden feature on a set of initial rows of positive
    Gaussian measure whenever `tailP β₁ θ t ≠ 0`. Rows started at the midpoint never leave `(a, b)`, where the first
    moment is `k (1 − β₁)(tailP · v₀ + E)` with `|E|` bounded independently of the initial readout `v₀` (one hidden
    layer, any `d`, batch 1, the same input `x ≠ 0` at every step, 0 ≤ β₂ < 1 with β₁ = 0 if β₂ = 0). Without the
    window this fails for relu6 (`relu6_adam_moving_event_counterexample`). -/
theorem adam_moving_event_of_window {φ φ' : ℝ → ℝ} {a b k η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hφ : Continuous φ)
    (hk : k ≠ 0) (hφ' : ∀ z ∈ Set.Ioo a b, φ' z = k) (hinj : Set.InjOn φ (Set.Ioo a b)) (hx : x ≠ 0)
    (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1)
    (hβ₁₂ : β₂ = 0 → β₁ = 0) (θ : ℕ → ℝ) (t : ℕ)
    (hwin : η * (∑ j, |x j * (1 / Real.sqrt d)|) * ∑ q ∈ range (t + 1), adamC β₁ β₂ (q + 1) < (b - a) / 2)
    (hθ : tailP β₁ θ t ≠ 0) :
    0 < stdPi (d + 1) {r | φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).u x) ≠
      φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)} := by
  obtain ⟨j₀, hj₀⟩ := Function.ne_iff.1 hx
  have hC : ∀ q, 0 ≤ adamC β₁ β₂ q := fun q =>
    div_nonneg (mul_nonneg (momK_nonneg hβ₁ hβ₁'.le q) (Real.sqrt_nonneg _)) (sub_nonneg.2 (pow_le_one₀ hβ₁ hβ₁'.le))
  have hmono : ∀ s ≤ t + 1, ∑ q ∈ range s, adamC β₁ β₂ (q + 1) ≤ ∑ q ∈ range (t + 1), adamC β₁ β₂ (q + 1) :=
    fun s hs => sum_le_sum_of_subset_of_nonneg (range_mono hs) fun q _ _ => hC _
  -- the readout drift bound and the initial readout that makes the first moment nonzero
  set B := η * ∑ q ∈ range (t + 1), adamC β₁ β₂ (q + 1)
  set C := ∑ s ∈ range (t + 1), β₁ ^ (t - s) * |θ s| * B
  set v₀ := (C + 1) / tailP β₁ θ t
  set r₀ := farRow x ((a + b) / 2) v₀
  have hZ0 : hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) 0 θ r₀).u x = (a + b) / 2 :=
    (rsA_one_large_init φ φ' η ε β₁ β₂ hx θ v₀ _).1
  have hv0 : (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) 0 θ r₀).v = v₀ := (rsA_one_large_init φ φ' η ε β₁ β₂ hx θ v₀ _).2
  have hdrift := fun s => rsA_one_drift φ φ' x hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ hε.le hη.le s θ r₀
  -- the row stays in (a, b) up to step t + 1
  have hin : ∀ s ≤ t + 1, hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r₀).u x ∈ Set.Ioo a b := fun s hs => by
    have h := (hdrift s).1
    dsimp only at h
    rw [hZ0] at h
    have := mul_le_mul_of_nonneg_left (hmono s hs) (mul_nonneg hη.le (by positivity) :
      0 ≤ η * ∑ j, |x j * (1 / Real.sqrt d)|)
    have hlt := abs_lt.1 ((h.trans this).trans_lt hwin)
    exact ⟨by linarith [hlt.1], by linarith [hlt.2]⟩
  have hm : (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r₀).m j₀ ≠ 0 := by
    rw [rsA_one_first_moment_mul]
    refine mul_ne_zero ?_ (coord_ne_zero hj₀)
    have hsplit : ∑ s ∈ range (t + 1), (1 - β₁) * β₁ ^ (t + 1 - 1 - s) *
        (θ s * (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r₀).v * φ' (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r₀).u x)) =
        k * (1 - β₁) * (tailP β₁ θ t * v₀ +
          ∑ s ∈ range (t + 1), β₁ ^ (t - s) * θ s * ((rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r₀).v - v₀)) := by
      rw [tailP, Finset.sum_mul, ← sum_add_distrib, Finset.mul_sum]
      refine sum_congr rfl fun s hs => ?_
      rw [hφ' _ (hin s (by have := mem_range.1 hs; omega)), Nat.add_sub_cancel]
      ring
    have hE : |∑ s ∈ range (t + 1), β₁ ^ (t - s) * θ s * ((rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r₀).v - v₀)| ≤ C :=
      (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun s hs => by
        rw [abs_mul, abs_mul, abs_of_nonneg (pow_nonneg hβ₁ _)]
        have h := (hdrift s).2
        dsimp only at h
        rw [hv0] at h
        exact mul_le_mul_of_nonneg_left (h.trans (mul_le_mul_of_nonneg_left
          (hmono s (by have := mem_range.1 hs; omega)) hη.le)) (mul_nonneg (pow_nonneg hβ₁ _) (abs_nonneg _)))
    have htv : tailP β₁ θ t * v₀ = C + 1 := by
      simp only [v₀]
      field_simp
    rw [hsplit, htv]
    refine mul_ne_zero (mul_ne_zero hk (sub_pos.2 hβ₁').ne') fun h0 => ?_
    linarith [(abs_le.1 hE).1]
  refine measure_pos_of_row hφ hε θ (O := {q : ℝ × ℝ | q.1 ∈ Set.Ioo a b ∧ q.2 ∈ Set.Ioo a b ∧ q.1 ≠ q.2})
    ((isOpen_Ioo.preimage continuous_fst).inter ((isOpen_Ioo.preimage continuous_snd).inter
      (isOpen_ne_fun continuous_fst continuous_snd))) (fun q ⟨h1, h2, hne⟩ h => hne (hinj h1 h2 h)) r₀
    ⟨hin _ le_rfl, hin t (by omega), rsA_one_step_ne hη hε hβ₁ hβ₁' θ t r₀ hj₀ hm⟩ fun s hs => ?_
  have h := hin s (by omega)
  exact continuousAt_const.congr (Filter.eventually_of_mem (Ioo_mem_nhds h.1 h.2) fun z hz => (hφ' z hz).symm)

/-- Momentum-free Adam under the window of `adam_moving_event_of_window`: the `(t+1)`-th step changes the hidden
    feature on a positive-measure set exactly when `θ t ≠ 0` (any 0 ≤ β₂ < 1; one hidden layer, any `d`, batch 1, the
    same input `x ≠ 0` at every step). -/
theorem adam_moving_event_iff_of_window {φ φ' : ℝ → ℝ} {a b k η ε β₂ : ℝ} {x : Fin d → ℝ} (hφ : Continuous φ)
    (hk : k ≠ 0) (hφ' : ∀ z ∈ Set.Ioo a b, φ' z = k) (hinj : Set.InjOn φ (Set.Ioo a b)) (hx : x ≠ 0)
    (hη : 0 < η) (hε : 0 < ε) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ)
    (hwin : η * (∑ j, |x j * (1 / Real.sqrt d)|) * ∑ q ∈ range (t + 1), adamC 0 β₂ (q + 1) < (b - a) / 2) :
    0 < stdPi (d + 1) {r | φ (hu (rsA φ φ' η ε 0 β₂ 1 (fun _ => x) (t + 1) θ r).u x) ≠
      φ (hu (rsA φ φ' η ε 0 β₂ 1 (fun _ => x) t θ r).u x)} ↔ θ t ≠ 0 :=
  ⟨fun h => (theta_ne_of_moving_event le_rfl θ h).resolve_right fun h' => lt_irrefl _ h'.1, fun h =>
    adam_moving_event_of_window hφ hk hφ' hinj hx hη hε le_rfl zero_lt_one hβ₂ hβ₂' (fun _ => rfl) θ t hwin
      (tailP_zero_beta θ t ▸ h)⟩

/-- relu6, momentum-free Adam, under the window `η ‖c‖₁ Σ_{q ≤ t} adamC_(q+1) < 3` (rows stay in `(0, 6)`): the
    `(t+1)`-th step moves the hidden feature on a positive-measure set exactly when `θ t ≠ 0`. -/
theorem relu6_adam_moving_event_iff_of_window {η ε β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε)
    (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ)
    (hwin : η * (∑ j, |x j * (1 / Real.sqrt d)|) * ∑ q ∈ range (t + 1), adamC 0 β₂ (q + 1) < 3) :
    0 < stdPi (d + 1) {r | Ops.relu6 (hu (rsA Ops.relu6 (Ops.relu6Vjp 1) η ε 0 β₂ 1 (fun _ => x) (t + 1) θ r).u x) ≠
      Ops.relu6 (hu (rsA Ops.relu6 (Ops.relu6Vjp 1) η ε 0 β₂ 1 (fun _ => x) t θ r).u x)} ↔ θ t ≠ 0 :=
  adam_moving_event_iff_of_window (a := 0) (b := 6) flatEdge_relu6.cont one_ne_zero
    (fun z hz => by rw [Ops.relu6Vjp_real, ite_eq_left (show 0 < z ∧ z < 6 from hz)])
    (fun z hz z' hz' h => by
      rwa [Ops.relu6_real, Ops.relu6_real, max_eq_left hz.1.le, min_eq_left hz.2.le, max_eq_left hz'.1.le,
        min_eq_left hz'.2.le] at h)
    hx hη hε hβ₂ hβ₂' θ t (by linarith)

/-- hardsigmoid, momentum-free Adam, under the window `η ‖c‖₁ Σ_{q ≤ t} adamC_(q+1) < 3` (rows stay in `(−3, 3)`):
    the `(t+1)`-th step moves the hidden feature on a positive-measure set exactly when `θ t ≠ 0`. -/
theorem hardSigmoid_adam_moving_event_iff_of_window {η ε β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hη : 0 < η)
    (hε : 0 < ε) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ)
    (hwin : η * (∑ j, |x j * (1 / Real.sqrt d)|) * ∑ q ∈ range (t + 1), adamC 0 β₂ (q + 1) < 3) :
    0 < stdPi (d + 1) {r | Ops.hardSigmoid (hu (rsA Ops.hardSigmoid (Ops.hardSigmoidVjp 1) η ε 0 β₂ 1 (fun _ => x)
        (t + 1) θ r).u x) ≠
      Ops.hardSigmoid (hu (rsA Ops.hardSigmoid (Ops.hardSigmoidVjp 1) η ε 0 β₂ 1 (fun _ => x) t θ r).u x)} ↔
      θ t ≠ 0 :=
  adam_moving_event_iff_of_window (a := -3) (b := 3) flatEdge_hardSigmoid.cont
    (by norm_num : (11184811 / 67108864 : ℝ) ≠ 0)
    (fun z hz => by rw [Ops.hardSigmoidVjp_real, ite_eq_left (show -3 < z ∧ z < 3 from hz), one_mul])
    (fun z hz z' hz' h => by
      simp only [Ops.hardSigmoid_real] at h
      rw [max_eq_left (by linarith [hz.1]), min_eq_left (by linarith [hz.2]), max_eq_left (by linarith [hz'.1]),
        min_eq_left (by linarith [hz'.2])] at h
      linarith)
    hx hη hε hβ₂ hβ₂' θ t (by linarith)

/-- Momentum-free Adam with `d = 1`, `x = 1`: one hidden step, its second moment, one readout step and its second
    moment. -/
private lemma rsA_unit_step (φ φ' : ℝ → ℝ) (η ε β₂ : ℝ) (θ : ℕ → ℝ) (r : Fin (1 + 1) → ℝ) (s : ℕ) :
    hu (rsA φ φ' η ε 0 β₂ 1 (fun _ => fun _ => 1) (s + 1) θ r).u (fun _ => 1) =
        hu (rsA φ φ' η ε 0 β₂ 1 (fun _ => fun _ => 1) s θ r).u (fun _ => 1) -
          η * (θ s * (rsA φ φ' η ε 0 β₂ 1 (fun _ => fun _ => 1) s θ r).v *
            φ' (hu (rsA φ φ' η ε 0 β₂ 1 (fun _ => fun _ => 1) s θ r).u (fun _ => 1))) /
          ((rsA φ φ' η ε 0 β₂ 1 (fun _ => fun _ => 1) (s + 1) θ r).N 0 / Real.sqrt (1 - β₂ ^ (s + 1)) + ε) ∧
      (rsA φ φ' η ε 0 β₂ 1 (fun _ => fun _ => 1) (s + 1) θ r).N 0 =
        Real.sqrt (β₂ * (rsA φ φ' η ε 0 β₂ 1 (fun _ => fun _ => 1) s θ r).N 0 ^ 2 +
          (1 - β₂) * (θ s * (rsA φ φ' η ε 0 β₂ 1 (fun _ => fun _ => 1) s θ r).v *
            φ' (hu (rsA φ φ' η ε 0 β₂ 1 (fun _ => fun _ => 1) s θ r).u (fun _ => 1))) ^ 2) ∧
      (rsA φ φ' η ε 0 β₂ 1 (fun _ => fun _ => 1) (s + 1) θ r).v =
        (rsA φ φ' η ε 0 β₂ 1 (fun _ => fun _ => 1) s θ r).v -
          η * (θ s * φ (hu (rsA φ φ' η ε 0 β₂ 1 (fun _ => fun _ => 1) s θ r).u (fun _ => 1))) /
          ((rsA φ φ' η ε 0 β₂ 1 (fun _ => fun _ => 1) (s + 1) θ r).Nv / Real.sqrt (1 - β₂ ^ (s + 1)) + ε) ∧
      (rsA φ φ' η ε 0 β₂ 1 (fun _ => fun _ => 1) (s + 1) θ r).Nv =
        Real.sqrt (β₂ * (rsA φ φ' η ε 0 β₂ 1 (fun _ => fun _ => 1) s θ r).Nv ^ 2 +
          (1 - β₂) * (θ s * φ (hu (rsA φ φ' η ε 0 β₂ 1 (fun _ => fun _ => 1) s θ r).u (fun _ => 1))) ^ 2) := by
  obtain ⟨hmN, hZ⟩ := rsA_one_step φ φ' η ε 0 β₂ (fun _ : Fin 1 => (1 : ℝ)) s θ r
  obtain ⟨hmv, hNv, hv⟩ := rsA_one_readout_step φ φ' η ε 0 β₂ (fun _ : Fin 1 => (1 : ℝ)) s θ r
  rw [Fin.sum_univ_one, (hmN 0).1] at hZ
  rw [hmv] at hv
  have hN := (hmN 0).2
  simp only [Nat.cast_one, Real.sqrt_one, div_one, mul_one, zero_mul, zero_add, sub_zero, one_mul, ne_eq,
    Nat.add_eq_zero_iff, one_ne_zero, and_false, not_false_eq_true, zero_pow] at hZ hv hN
  exact ⟨by linear_combination hZ, hN, by linear_combination hv, hNv⟩

/-- A root `n ≥ 0` of `n² (1 + β) = β A² + h²` (β, A ≥ 0) lies between `A` and `|h|`. -/
private lemma abs_sub_le_of_ema {n A h β : ℝ} (hn : 0 ≤ n) (hA : 0 ≤ A) (hβ : 0 ≤ β)
    (hsq : n ^ 2 * (1 + β) = β * A ^ 2 + h ^ 2) : |n - A| ≤ |(|h| - A)| := by
  rw [← sq_abs h] at hsq
  have hh := abs_nonneg h
  rcases le_total A |h| with hle | hle
  · have h1 : A ^ 2 ≤ n ^ 2 := by nlinarith [pow_le_pow_left₀ hA hle 2]
    have h2 : n ^ 2 ≤ |h| ^ 2 := by nlinarith [pow_le_pow_left₀ hA hle 2]
    have h1' := (pow_le_pow_iff_left₀ hA hn two_ne_zero).1 h1
    have h2' := (pow_le_pow_iff_left₀ hn hh two_ne_zero).1 h2
    rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith)]
    linarith
  · have h1 : n ^ 2 ≤ A ^ 2 := by nlinarith [pow_le_pow_left₀ hh hle 2]
    have h2 : |h| ^ 2 ≤ n ^ 2 := by nlinarith [pow_le_pow_left₀ hh hle 2]
    have h1' := (pow_le_pow_iff_left₀ hn hA two_ne_zero).1 h1
    have h2' := (pow_le_pow_iff_left₀ hh hn two_ne_zero).1 h2
    rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]
    linarith

/-- **Per-step movement fails for relu6**: momentum-free Adam (β₁ = 0, any 0 ≤ β₂ < 1) with η = 1000, ε = 1, `d = 1`,
    `x = 1` and any loss derivatives with `θ 0 = 3/1000`, `θ 1 = −3/1000`: whatever `θ 2`, no initial row changes its
    hidden feature at the third step. Saturation is absorbing (φ' = 0 off `(0, 6)`), so a third-step move needs
    `Z_0, Z_1, Z_2 ∈ (0, 6)`; but then the second step sends `Z_2 < 0`. So the per-step analogue of
    `adam_moving_event_iff_beta_zero` (which holds for ReLU, SiLU, GELU, tanh, sigmoid) does not hold for flat-edged
    activations: the `non-lazy tensors` witness for them is cumulative only (`adam_cumulative_moving_event_iff_flat`),
    or per step under a learning-rate window (`adam_moving_event_of_window`). -/
theorem relu6_adam_moving_event_counterexample {β₂ : ℝ} (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) {θ : ℕ → ℝ}
    (h0 : θ 0 = 3 / 1000) (h1 : θ 1 = -(3 / 1000)) :
    {r : Fin (1 + 1) → ℝ | Ops.relu6 (hu (rsA Ops.relu6 (Ops.relu6Vjp 1) 1000 1 0 β₂ 1 (fun _ => fun _ => 1) 3 θ r).u
        (fun _ => 1)) ≠
      Ops.relu6 (hu (rsA Ops.relu6 (Ops.relu6Vjp 1) 1000 1 0 β₂ 1 (fun _ => fun _ => 1) 2 θ r).u (fun _ => 1))} =
      ∅ := by
  refine Set.eq_empty_of_forall_notMem fun r hr => ?_
  obtain ⟨hZ1, hN1, hv1, hNv1⟩ := rsA_unit_step Ops.relu6 (Ops.relu6Vjp 1) 1000 1 β₂ θ r 0
  obtain ⟨hZ2, hN2, -, -⟩ := rsA_unit_step Ops.relu6 (Ops.relu6Vjp 1) 1000 1 β₂ θ r 1
  obtain ⟨hZ3, -, -, -⟩ := rsA_unit_step Ops.relu6 (Ops.relu6Vjp 1) 1000 1 β₂ θ r 2
  have hN0 : (rsA Ops.relu6 (Ops.relu6Vjp 1) 1000 1 0 β₂ 1 (fun _ => fun _ => 1) 0 θ r).N 0 = 0 := rfl
  have hNv0 : (rsA Ops.relu6 (Ops.relu6Vjp 1) 1000 1 0 β₂ 1 (fun _ => fun _ => 1) 0 θ r).Nv = 0 := rfl
  simp only [Nat.reduceAdd, pow_one, h0, h1, hN0, hNv0] at hZ1 hN1 hv1 hNv1 hZ2 hN2 hZ3
  set Z0 := hu (rsA Ops.relu6 (Ops.relu6Vjp 1) 1000 1 0 β₂ 1 (fun _ => fun _ => 1) 0 θ r).u (fun _ => 1)
  set Z1 := hu (rsA Ops.relu6 (Ops.relu6Vjp 1) 1000 1 0 β₂ 1 (fun _ => fun _ => 1) 1 θ r).u (fun _ => 1)
  set Z2 := hu (rsA Ops.relu6 (Ops.relu6Vjp 1) 1000 1 0 β₂ 1 (fun _ => fun _ => 1) 2 θ r).u (fun _ => 1)
  set Z3 := hu (rsA Ops.relu6 (Ops.relu6Vjp 1) 1000 1 0 β₂ 1 (fun _ => fun _ => 1) 3 θ r).u (fun _ => 1)
  set v0 := (rsA Ops.relu6 (Ops.relu6Vjp 1) 1000 1 0 β₂ 1 (fun _ => fun _ => 1) 0 θ r).v
  set v1 := (rsA Ops.relu6 (Ops.relu6Vjp 1) 1000 1 0 β₂ 1 (fun _ => fun _ => 1) 1 θ r).v
  set N1 := (rsA Ops.relu6 (Ops.relu6Vjp 1) 1000 1 0 β₂ 1 (fun _ => fun _ => 1) 1 θ r).N 0
  set N2 := (rsA Ops.relu6 (Ops.relu6Vjp 1) 1000 1 0 β₂ 1 (fun _ => fun _ => 1) 2 θ r).N 0
  set Nv1 := (rsA Ops.relu6 (Ops.relu6Vjp 1) 1000 1 0 β₂ 1 (fun _ => fun _ => 1) 1 θ r).Nv
  replace hr : Ops.relu6 Z3 ≠ Ops.relu6 Z2 := hr
  -- saturation is absorbing: a third-step move needs Z₀, Z₁, Z₂ ∈ (0, 6)
  have hin2 : 0 < Z2 ∧ Z2 < 6 := by
    by_contra h
    rw [Ops.relu6Vjp_real, ite_eq_right h] at hZ3
    exact hr (by simp [hZ3])
  have hin1 : 0 < Z1 ∧ Z1 < 6 := by
    by_contra h
    rw [Ops.relu6Vjp_real, ite_eq_right h] at hZ2
    exact h (by simpa [hZ2] using hin2)
  have hin0 : 0 < Z0 ∧ Z0 < 6 := by
    by_contra h
    rw [Ops.relu6Vjp_real, ite_eq_right h] at hZ1
    exact h (by simpa [hZ1] using hin1)
  rw [Ops.relu6Vjp_real, ite_eq_left hin0] at hZ1 hN1
  rw [Ops.relu6Vjp_real, ite_eq_left hin1] at hZ2 hN2
  rw [Ops.relu6_real, max_eq_left hin0.1.le, min_eq_left hin0.2.le] at hv1 hNv1
  simp only [mul_one] at hZ1 hN1 hZ2 hN2
  -- the normalised second moments
  have hb : 1 - β₂ ≠ 0 := (sub_pos.2 hβ₂').ne'
  have hs : 0 < Real.sqrt (1 - β₂) := Real.sqrt_pos.2 (sub_pos.2 hβ₂')
  have hs2 : 0 < 1 - β₂ ^ 2 := sub_pos.2 (pow_lt_one₀ hβ₂ hβ₂' two_ne_zero)
  have hs2' := hs2.ne'
  have hfirst : ∀ y : ℝ, Real.sqrt (β₂ * 0 ^ 2 + (1 - β₂) * y ^ 2) / Real.sqrt (1 - β₂) = |y| := fun y => by
    rw [show β₂ * 0 ^ 2 + (1 - β₂) * y ^ 2 = (1 - β₂) * y ^ 2 by ring, Real.sqrt_mul (sub_pos.2 hβ₂').le,
      Real.sqrt_sq_eq_abs, mul_div_cancel_left₀ _ hs.ne']
  set A := |3 / 1000 * v0| with hAdef
  have hA0 : 0 ≤ A := abs_nonneg _
  have hA1 : 0 < A + 1 := by linarith
  have hA : N1 / Real.sqrt (1 - β₂) = A := by rw [hN1, hfirst]
  have hNv : Nv1 / Real.sqrt (1 - β₂) = 3 / 1000 * Z0 := by
    rw [hNv1, hfirst, abs_of_pos (by linarith [hin0.1])]
  rw [hA] at hZ1
  rw [hNv] at hv1
  set n := N2 / Real.sqrt (1 - β₂ ^ 2) with hndef
  have hn : 0 ≤ n := div_nonneg (hN2 ▸ Real.sqrt_nonneg _ : 0 ≤ N2) (Real.sqrt_nonneg _)
  have hn1 : n + 1 ≠ 0 := by linarith
  have hA1' := hA1.ne'
  have hN1sq : N1 ^ 2 = (1 - β₂) * A ^ 2 := by
    rw [← hA, div_pow, Real.sq_sqrt (sub_pos.2 hβ₂').le]
    field_simp
  have hnsq : n ^ 2 * (1 + β₂) = β₂ * A ^ 2 + (-(3 / 1000) * v1) ^ 2 := by
    have h := Real.sq_sqrt (add_nonneg (mul_nonneg hβ₂ (sq_nonneg N1)) (mul_nonneg (sub_pos.2 hβ₂').le
      (sq_nonneg (-(3 / 1000) * v1))))
    rw [← hN2, hN1sq] at h
    rw [hndef, div_pow, Real.sq_sqrt hs2.le, h]
    field_simp
    ring
  -- the second step overshoots below 0
  set q := 1000 * (3 / 1000 * Z0) / (3 / 1000 * Z0 + 1) with hqdef
  have hP : 3 / 1000 * Z0 + 1 ≠ 0 := by linarith [hin0.1]
  clear_value q
  have hqP : q * (3 / 1000 * Z0 + 1) = 3 * Z0 := by
    rw [hqdef, div_mul_cancel₀ _ hP]
    ring
  have hq : 0 < q := by
    rw [hqdef]
    exact div_pos (by linarith [hin0.1]) (by linarith [hin0.1])
  have hqZ : 29 * Z0 ≤ 10 * q := by
    have h : 10 * q - 29 * Z0 = q * (1 / 3 - 29 / 1000 * Z0) := by linear_combination (29 / 3) * hqP
    linarith [mul_nonneg hq.le (by linarith [hin0.2] : (0 : ℝ) ≤ 1 / 3 - 29 / 1000 * Z0)]
  have hq18 : q < 18 := by
    have h : q = 3 * Z0 - 3 / 1000 * (q * Z0) := by linear_combination hqP
    linarith [mul_pos hq hin0.1, hin0.2]
  have hv1q : v1 = v0 - q := hv1
  have hnA : |n - A| ≤ 3 / 1000 * q := by
    refine (abs_sub_le_of_ema hn hA0 hβ₂ hnsq).trans ?_
    have h := abs_abs_sub_abs_le_abs_sub (-(3 / 1000) * v1) (-(3 / 1000 * v0))
    rw [abs_neg, show -(3 / 1000) * v1 - -(3 / 1000 * v0) = 3 / 1000 * q by rw [hv1q]; ring,
      abs_of_pos (by linarith : (0 : ℝ) < 3 / 1000 * q)] at h
    exact h
  set w := 1000 * (3 / 1000 * v0) / (A + 1) with hwdef
  have hv0 : |v0| < 3 := by
    have hw : |Z0 - Z1| < 6 := abs_lt.2 ⟨by linarith [hin0.1, hin1.2], by linarith [hin0.2, hin1.1]⟩
    rw [hZ1, sub_sub_cancel] at hw
    have h3 : |3 * v0| = |w| * (A + 1) := by
      rw [hwdef, abs_div, abs_of_pos hA1, div_mul_cancel₀ _ hA1']
      congr 1
      ring
    rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 3)] at h3
    have hAv : A = 3 / 1000 * |v0| := by rw [hAdef, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 3 / 1000)]
    linarith [mul_lt_mul_of_pos_right hw hA1]
  have hAle : A ≤ 9 / 1000 := by
    rw [hAdef, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 3 / 1000)]
    linarith
  have hnle : n ≤ 1 / 10 := by linarith [(abs_le.1 hnA).2]
  have hid : Z2 * ((A + 1) * (n + 1)) = Z0 * (A + 1) * (n + 1) + 3 * v0 * (A - n) - 3 * q * (A + 1) := by
    rw [hZ2, hZ1, hwdef, hv1q]
    field_simp
    ring
  have hterm : 3 * v0 * (A - n) ≤ 9 * (3 / 1000 * q) := by
    have h1 : v0 * (A - n) ≤ |v0| * |n - A| := by
      rw [abs_sub_comm, ← abs_mul]
      exact le_abs_self _
    have h2 : |v0| * |n - A| ≤ 3 * (3 / 1000 * q) := mul_le_mul hv0.le hnA (abs_nonneg _) (by norm_num)
    linarith
  have hpos : 0 < Z2 * ((A + 1) * (n + 1)) := mul_pos hin2.1 (mul_pos hA1 (by linarith))
  have f1 : Z0 * (A + 1) * (n + 1) ≤ Z0 * (A + 1) * (11 / 10) :=
    mul_le_mul_of_nonneg_left (by linarith) (mul_nonneg hin0.1.le hA1.le)
  have f2 := mul_le_mul_of_nonneg_right hqZ hA1.le
  have f3 := mul_nonneg hq.le hA0
  linarith

/-- The per-step iff fails for relu6: with η = 1000, ε = 1, β₁ = 0 (any 0 ≤ β₂ < 1), `d = 1`, `x = 1`, it is not true
    that for every θ and t the `(t+1)`-th step moves the hidden feature on a positive-measure set iff `θ t ≠ 0`
    (`relu6_adam_moving_event_counterexample` with θ = (3/1000, −3/1000, 1, 1, ...), t = 2). -/
theorem relu6_adam_moving_event_iff_fails {β₂ : ℝ} (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) :
    ¬∀ (θ : ℕ → ℝ) (t : ℕ), 0 < stdPi (1 + 1) {r | Ops.relu6 (hu (rsA Ops.relu6 (Ops.relu6Vjp 1) 1000 1 0 β₂ 1
        (fun _ => fun _ => 1) (t + 1) θ r).u (fun _ => 1)) ≠
      Ops.relu6 (hu (rsA Ops.relu6 (Ops.relu6Vjp 1) 1000 1 0 β₂ 1 (fun _ => fun _ => 1) t θ r).u (fun _ => 1))} ↔
        θ t ≠ 0 := by
  intro h
  have hθ := (h (fun s => if s = 0 then 3 / 1000 else if s = 1 then -(3 / 1000) else 1) 2).2 (by simp)
  simp only [Nat.reduceAdd] at hθ
  rw [relu6_adam_moving_event_counterexample hβ₂ hβ₂' (by simp) (by simp), measure_empty] at hθ
  exact lt_irrefl _ hθ

end TensorEngine.Programs.Training
