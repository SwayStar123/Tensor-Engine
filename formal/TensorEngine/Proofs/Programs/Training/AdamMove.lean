/- Nondegeneracy witness for the `non-lazy tensors` desideratum on a hidden layer under Adam (its features keep
   moving at every step), in the width-limit row `rsA` of the executed μP Adam run `trajA` with batch 1 and one input
   `x ∈ ℝ^d, x ≠ 0` (any `d`) repeated at every step, for any loss-derivative sequence θ and in particular
   `thetaStarA` (there `θ 0 = ℓ'_0(0)`, `thetaStarA_zero`). The `(t+1)`-th Adam step changes the hidden feature on a
   set of initial rows of positive Gaussian measure exactly when `θ t ≠ 0` or (`β₁ > 0` and an earlier `θ q ≠ 0`)
   (`adam_moving_event_iff`); after `t` steps it differs from its initial value on such a set exactly when some
   `θ q ≠ 0`, `q < t` (`adam_cumulative_moving_event_iff`, via the `R → ∞` limit `zLim` of `AdamCumul`). With batch 1
   every hidden-gradient coordinate is `H_s c_j` (`c_j = x_j/√d`, `H_s` common), so the first moments are `M c_j` and
   the pre-activation step is `−η (M/(1−β₁^(t+1))) Σ_j c_j²/D_j`, `D_j > 0`. Per step: 0 ≤ β₂ < 1 with β₁ = 0 if
   β₂ = 0 (at β₂ = 0 < β₁ the step m̂/(|g| + ε) has no R-uniform bound for a linear tail (readout gradient ∝ R),
   `AdamDrift`; bounded activations need no such condition, `SlowTail`); cumulative: 0 < β₂ < 1.
   Positive measure only, possibly exponentially small: no bound uniform in `t` (a flat-loss example with no uniform
   floor, E_t/E_1 → 0, is external and unverified). -/
import TensorEngine.Proofs.Programs.Training.ActTail
import TensorEngine.Proofs.Programs.Training.AdamCont
import TensorEngine.Proofs.Programs.Training.AdamCumul

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

variable {d : ℕ}

/-- The hidden first moments are a common scalar times `c_j = x_j/√d`. -/
lemma rsA_one_first_moment_mul (φ φ' : ℝ → ℝ) (η ε β₁ β₂ : ℝ) (x : Fin d → ℝ) (t : ℕ) (θ : ℕ → ℝ)
    (r : Fin (d + 1) → ℝ) (j : Fin d) :
    (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).m j =
      (∑ s ∈ range t, (1 - β₁) * β₁ ^ (t - 1 - s) * (θ s * (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r).v *
        φ' (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r).u x))) * (x j * (1 / Real.sqrt d)) := by
  rw [rsA_one_first_moment, sum_mul]
  exact sum_congr rfl fun s _ => by ring

/-- If neither `θ t ≠ 0` nor (`β₁ > 0` and an earlier `θ q ≠ 0`), the `(t+1)`-th hidden first moments vanish. -/
private lemma rsA_one_first_moment_zero {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} (x : Fin d → ℝ) (hβ₁ : 0 ≤ β₁)
    (θ : ℕ → ℝ) (t : ℕ) (ht : ¬(θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0))) (r : Fin (d + 1) → ℝ) (j : Fin d) :
    (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).m j = 0 := by
  push Not at ht
  rw [rsA_one_first_moment_mul]
  refine mul_eq_zero_of_left (sum_eq_zero fun s hs => ?_) _
  have hs' := mem_range.1 hs
  rcases hβ₁.eq_or_lt with h0 | hpos
  · rcases Nat.lt_or_ge s t with hlt | hge
    · rw [← h0, Nat.add_sub_cancel, zero_pow (by omega)]
      simp
    · obtain rfl : s = t := by omega
      simp [ht.1]
  · rcases Nat.lt_or_ge s t with hlt | hge
    · simp [ht.2 hpos s hlt]
    · obtain rfl : s = t := by omega
      simp [ht.1]

/-- The `(t+1)`-th pre-activation step is `−η (M/(1−β₁^(t+1))) Σ_j c_j²/D_j`, `M` the common first-moment scalar
    and `D_j` the executed denominators. -/
lemma rsA_one_step_mul (φ φ' : ℝ → ℝ) (η ε β₁ β₂ : ℝ) (x : Fin d → ℝ) (t : ℕ) (θ : ℕ → ℝ) (r : Fin (d + 1) → ℝ) :
    hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).u x - hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x =
      -η * ((∑ s ∈ range (t + 1), (1 - β₁) * β₁ ^ (t + 1 - 1 - s) * (θ s * (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r).v *
        φ' (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r).u x))) / (1 - β₁ ^ (t + 1))) *
      ∑ j, (x j * (1 / Real.sqrt d)) ^ 2 /
        ((rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).N j / Real.sqrt (1 - β₂ ^ (t + 1)) + ε) := by
  rw [(rsA_one_step φ φ' η ε β₁ β₂ x t θ r).2, Finset.mul_sum, Finset.mul_sum]
  exact sum_congr rfl fun j _ => by rw [rsA_one_first_moment_mul]; ring

/-- A nonzero `(t+1)`-th first moment on a coordinate with `x_j ≠ 0` moves the pre-activation. -/
lemma rsA_one_step_ne {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hη : 0 < η) (hε : 0 < ε)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (θ : ℕ → ℝ) (t : ℕ) (r : Fin (d + 1) → ℝ) {j₀ : Fin d} (hj₀ : x j₀ ≠ 0)
    (hm : (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).m j₀ ≠ 0) :
    hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).u x ≠ hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x := by
  set S' := rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r
  have hM := left_ne_zero_of_mul (rsA_one_first_moment_mul φ φ' η ε β₁ β₂ x (t + 1) θ r j₀ ▸ hm)
  have hD : ∀ j, 0 < S'.N j / Real.sqrt (1 - β₂ ^ (t + 1)) + ε := fun j =>
    add_pos_of_nonneg_of_pos (div_nonneg (rsA_one_second_moment_nonneg φ φ' η ε β₁ β₂ x (t + 1) θ r j)
      (Real.sqrt_nonneg _)) hε
  have hc : 0 < 1 - β₁ ^ (t + 1) := sub_pos.2 (pow_lt_one₀ hβ₁ hβ₁' t.succ_ne_zero)
  have hsum : 0 < ∑ j, (x j * (1 / Real.sqrt d)) ^ 2 / (S'.N j / Real.sqrt (1 - β₂ ^ (t + 1)) + ε) :=
    Finset.sum_pos' (fun j _ => div_nonneg (sq_nonneg _) (hD j).le) ⟨j₀, mem_univ _,
      div_pos ((sq_nonneg _).lt_of_ne (pow_ne_zero 2 (coord_ne_zero hj₀)).symm) (hD j₀)⟩
  intro h
  have hstep := rsA_one_step_mul φ φ' η ε β₁ β₂ x t θ r
  rw [sub_eq_zero.2 h] at hstep
  exact mul_ne_zero (mul_ne_zero (neg_ne_zero.2 hη.ne') (div_ne_zero hM hc.ne')) hsum.ne' hstep.symm

/-- Before the first nonzero loss derivative the row does not move: if `θ q = 0` for `q < p`, then `Z_s = Z_0` and
    `v_s = v_0` for `s ≤ p`. -/
lemma rsA_one_prefix {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} (x : Fin d → ℝ) (hβ₁ : 0 ≤ β₁) {θ : ℕ → ℝ} {p : ℕ}
    (h : ∀ q < p, θ q = 0) (r : Fin (d + 1) → ℝ) :
    ∀ s ≤ p, hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r).u x = hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x ∧
      (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r).v = (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) 0 θ r).v := by
  intro s
  induction s with
  | zero => exact fun _ => ⟨rfl, rfl⟩
  | succ s ih =>
    intro hs
    obtain ⟨hZ, hv⟩ := ih (by omega)
    have hZs := (rsA_one_step φ φ' η ε β₁ β₂ x s θ r).2
    simp only [rsA_one_first_moment_zero (φ := φ) (φ' := φ') (η := η) (ε := ε) (β₂ := β₂) x hβ₁ θ s
      (by push Not; exact ⟨h s (by omega), fun _ q hq => h q (by omega)⟩) r,
      zero_div, mul_zero, zero_mul, sum_const_zero] at hZs
    have hmv : (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (s + 1) θ r).mv = 0 := by
      rw [rsA_one_readout_first_moment]
      exact sum_eq_zero fun q hq => by rw [h q (by have := mem_range.1 hq; omega)]; ring
    have hvs := (rsA_one_readout_step φ φ' η ε β₁ β₂ x s θ r).2.2
    rw [hmv, zero_div, zero_div, mul_zero] at hvs
    exact ⟨(sub_eq_zero.1 hZs).trans hZ, (sub_eq_zero.1 hvs).trans hv⟩

/-- Per-step (⇒): if neither `θ t ≠ 0` nor (`β₁ > 0` and an earlier `θ q ≠ 0`), every first moment of the `(t+1)`-th
    step vanishes, so the step leaves `φ(Z)` unchanged on every row. -/
theorem theta_ne_of_moving_event {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hβ₁ : 0 ≤ β₁) (θ : ℕ → ℝ)
    {t : ℕ}
    (hpos : 0 < stdPi (d + 1) {r | φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).u x) ≠
      φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)}) : θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0) := by
  by_contra hno
  have hempty : {r | φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).u x) ≠
      φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)} = ∅ := by
    refine Set.eq_empty_of_forall_notMem fun r hr => hr ?_
    have h := (rsA_one_step φ φ' η ε β₁ β₂ x t θ r).2
    simp only [rsA_one_first_moment_zero (φ := φ) (φ' := φ') (η := η) (ε := ε) (β₂ := β₂) x hβ₁ θ t hno r,
      zero_div, mul_zero, zero_mul, sum_const_zero] at h
    exact congrArg φ (sub_eq_zero.1 h)
  rw [hempty, measure_empty] at hpos
  exact lt_irrefl _ hpos

/-- If at an initial row `r₀` the pair `(Z_a, Z_b)` of pre-activations lies in an open set `O ⊆ ℝ²` on which φ
    separates the two coordinates, and φ' is continuous at every `Z_s`, `s < max a b`, of the trajectory from `r₀`, then
    `φ(Z_a) ≠ φ(Z_b)` on a set of initial rows of positive Gaussian measure (φ continuous, ε > 0). -/
theorem measure_pos_of_row {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hφ : Continuous φ) (hε : 0 < ε)
    (θ : ℕ → ℝ) {a b : ℕ} {O : Set (ℝ × ℝ)} (hO : IsOpen O) (hsep : ∀ p ∈ O, φ p.1 ≠ φ p.2)
    (r₀ : Fin (d + 1) → ℝ)
    (hr₀ : (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) a θ r₀).u x, hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) b θ r₀).u x) ∈ O)
    (hcont : ∀ s < max a b, ContinuousAt φ' (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r₀).u x)) :
    0 < stdPi (d + 1) {r | φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) a θ r).u x) ≠
      φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) b θ r).u x)} := by
  set Z := fun s (r : Fin (d + 1) → ℝ) => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r).u x
  have hZc : ∀ s ≤ max a b, ContinuousAt (Z s) r₀ := fun s hs =>
    (hu_continuous x).continuousAt.comp (continuousAt_pi.2 (rsA_continuousAt (φ' := φ') (η := η) (β₁ := β₁)
      (β₂ := β₂) 1 (fun _ => x) θ r₀ s hφ hε fun s' hs' _ _ => hcont s' (by omega)).1)
  have hnhds : {r | (Z a r, Z b r) ∈ O} ∈ 𝓝 r₀ :=
    ((hZc a (le_max_left a b)).prodMk (hZc b (le_max_right a b))).preimage_mem_nhds (hO.mem_nhds hr₀)
  have := isOpenPosMeasure_stdPi (d + 1)
  exact (isOpen_interior.measure_pos _ ⟨r₀, mem_interior_iff_mem_nhds.2 hnhds⟩).trans_le
    (measure_mono (interior_subset.trans fun r hr => hsep _ hr))

/-- If along a family of initial rows `ρ R` every pre-activation `Z_s` tends to `+∞` and `Z_a ≠ Z_b` for all large
    `R`, then `φ(Z_a) ≠ φ(Z_b)` on a set of initial rows of positive Gaussian measure (`measure_pos_of_row` at a row
    where every `Z_s`, `s ≤ max a b`, lies in a tail `(z₀, ∞)` on which φ' is continuous and φ injective). -/
theorem measure_pos_of_far {φ φ' : ℝ → ℝ} {η ε β₁ β₂ z₀ : ℝ} {x : Fin d → ℝ} (hφ : Continuous φ)
    (hcont : ContinuousOn φ' (Set.Ioi z₀)) (hinj : Set.InjOn φ (Set.Ioi z₀)) (hε : 0 < ε) (θ : ℕ → ℝ)
    (ρ : ℝ → Fin (d + 1) → ℝ)
    (hZ : ∀ s, Tendsto (fun R => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (ρ R)).u x) atTop atTop)
    {a b : ℕ}
    (h : ∀ᶠ R in atTop, hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) a θ (ρ R)).u x ≠
      hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) b θ (ρ R)).u x) :
    0 < stdPi (d + 1) {r | φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) a θ r).u x) ≠
      φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) b θ r).u x)} := by
  -- a large `R` keeps every `Z_s` (s ≤ max a b) in the tail
  obtain ⟨R, hne, hZpos⟩ := (h.and ((eventually_all_finset (range (max a b + 1))).2 fun s _ =>
    (hZ s).eventually_gt_atTop z₀)).exists
  have hO : IsOpen {p : ℝ × ℝ | z₀ < p.1 ∧ z₀ < p.2 ∧ p.1 ≠ p.2} :=
    (isOpen_lt continuous_const continuous_fst).inter
      ((isOpen_lt continuous_const continuous_snd).inter (isOpen_ne_fun continuous_fst continuous_snd))
  exact measure_pos_of_row hφ hε θ hO (fun p ⟨h1, h2, hne⟩ h => hne (hinj h1 h2 h)) (ρ R)
    ⟨hZpos a (mem_range.2 (by omega)), hZpos b (mem_range.2 (by omega)), hne⟩
    fun s hs => hcont.continuousAt (Ioi_mem_nhds (hZpos s (mem_range.2 (by omega))))

/-- The per-step moving-event iff from far rows: if every far-row pre-activation tends to `+∞` and, whenever `θ t ≠ 0`
    or (`β₁ > 0` and an earlier `θ q ≠ 0`), some far-row family `farRow x R v₀` has a nonzero `(t+1)`-th hidden first
    moment on a coordinate with `x_j ≠ 0` for all large `R`, the `(t+1)`-th step moves `φ(Z)` on a positive-measure
    set exactly under that condition (φ continuous, φ' continuous and φ injective on a tail `(z₀, ∞)`). -/
theorem adam_moving_event_iff_of_far {φ φ' : ℝ → ℝ} {η ε β₁ β₂ z₀ : ℝ} {x : Fin d → ℝ} (hφ : Continuous φ)
    (hcont : ContinuousOn φ' (Set.Ioi z₀)) (hinj : Set.InjOn φ (Set.Ioi z₀)) (hx : x ≠ 0)
    (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (θ : ℕ → ℝ) (t : ℕ)
    (hZ : ∀ v₀ s, Tendsto (fun R => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R v₀)).u x) atTop atTop)
    (hfar : ∀ j, x j ≠ 0 → (θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0)) →
      ∃ v₀, ∀ᶠ R in atTop, (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ (farRow x R v₀)).m j ≠ 0) :
    0 < stdPi (d + 1) {r | φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).u x) ≠
      φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)} ↔ (θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0)) := by
  obtain ⟨j₀, hj₀⟩ := Function.ne_iff.1 hx
  refine ⟨theta_ne_of_moving_event hβ₁ θ, fun hRHS => ?_⟩
  -- a far row with a nonzero first moment moves
  obtain ⟨v₀, hv₀⟩ := hfar j₀ hj₀ hRHS
  exact measure_pos_of_far hφ hcont hinj hε θ (fun R => farRow x R v₀) (hZ v₀)
    (hv₀.mono fun R hm => rsA_one_step_ne hη hε hβ₁ hβ₁' θ t _ hj₀ hm)

/-- The `(t+1)`-th Adam step changes the hidden feature `φ(Z)` on a set of initial rows of positive Gaussian measure
    exactly when `θ t ≠ 0` or (`β₁ > 0` and some earlier `θ q ≠ 0`) (one hidden layer, any input dimension `d`,
    batch 1, the same input `x ≠ 0` at every step, 0 ≤ β₂ < 1 with β₁ = 0 if β₂ = 0; positive measure only, possibly
    exponentially small, no bound uniform in `t`). -/
theorem adam_moving_event_iff {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hφ : TailAct φ φ') (hx : x ≠ 0)
    (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1)
    (hβ₁₂ : β₂ = 0 → β₁ = 0) (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).u x) ≠
      φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)} ↔ (θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0)) := by
  obtain ⟨z₀, hcont, hmono⟩ := hφ.tail
  refine adam_moving_event_iff_of_far hφ.cont hcont hmono.injOn hx hη hε hβ₁ hβ₁' θ t
    (rsA_one_large_preactivation hx hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ hε.le hη.le θ) fun j hj hRHS => ?_
  obtain ⟨v₀, hv₀⟩ := exists_mLim_ne η θ t (coord_ne_zero hj) hη hβ₁ hβ₁' hβ₂ hβ₂' le_rfl one_ne_zero hRHS
  exact ⟨v₀, (rsA_one_large_limit hx hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ hε.le hη.le θ v₀ hφ.ratio hφ.deriv (t + 1) j).eventually_ne
    hv₀⟩

/-- Momentum-free Adam (`β₁ = 0`): the `(t+1)`-th step changes the hidden feature `φ(Z)` on a set of initial rows of
    positive Gaussian measure exactly when `θ t ≠ 0` (the `β₁ = 0` case of `adam_moving_event_iff`: without momentum
    only the current loss derivative moves the feature; any 0 ≤ β₂ < 1, β₂ = 0 being the normalised step
    g/(|g| + ε); one hidden layer, any `d`, batch 1, the same input `x ≠ 0` at every step; possibly exponentially
    small, no bound uniform in `t`). -/
theorem adam_moving_event_iff_beta_zero {φ φ' : ℝ → ℝ} {η ε β₂ : ℝ} {x : Fin d → ℝ} (hφ : TailAct φ φ')
    (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | φ (hu (rsA φ φ' η ε 0 β₂ 1 (fun _ => x) (t + 1) θ r).u x) ≠
      φ (hu (rsA φ φ' η ε 0 β₂ 1 (fun _ => x) t θ r).u x)} ↔ θ t ≠ 0 :=
  (adam_moving_event_iff hφ hx hη hε le_rfl zero_lt_one hβ₂ hβ₂' (fun _ => rfl) θ t).trans
    (or_iff_left fun h => lt_irrefl _ h.1)

/-- Cumulative (⇒): without a nonzero `θ q`, `q < t`, every hidden first moment vanishes, so the pre-activation and
    `φ(Z)` never move. -/
theorem exists_theta_ne_of_cumulative_event {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hβ₁ : 0 ≤ β₁)
    (θ : ℕ → ℝ) {t : ℕ}
    (hpos : 0 < stdPi (d + 1) {r | φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x) ≠
      φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x)}) : ∃ q < t, θ q ≠ 0 := by
  by_contra hno
  push Not at hno
  have hempty : {r | φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x) ≠
      φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x)} = ∅ :=
    Set.eq_empty_of_forall_notMem fun r hr =>
      hr (congrArg φ (rsA_one_prefix (φ := φ) (φ' := φ') (η := η) (ε := ε) (β₂ := β₂) x hβ₁ hno r t le_rfl).1)
  rw [hempty, measure_empty] at hpos
  exact lt_irrefl _ hpos

/-- **Cumulative movement**: after `t` Adam steps the hidden feature `φ(Z_t)` differs from its initial value
    `φ(Z_0)` on a set of initial rows of positive Gaussian measure exactly when some `θ q ≠ 0`, `q < t`. Verifies the
    `non-lazy tensors` desideratum's nondegeneracy witness for cumulative hidden-feature movement under Adam (one hidden
    layer, any input dimension `d`, batch 1, the same input `x ≠ 0` at every step; positive measure only, possibly
    exponentially small, no bound uniform in `t`). -/
theorem adam_cumulative_moving_event_iff {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hφ : TailAct φ φ')
    (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1)
    (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x) ≠
      φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x)} ↔ ∃ q < t, θ q ≠ 0 := by
  obtain ⟨j₀, hj₀⟩ := Function.ne_iff.1 hx
  refine ⟨exists_theta_ne_of_cumulative_event hβ₁ θ, fun hθ => ?_⟩
  -- a far row with a nonzero limit displacement moves
  obtain ⟨v₀, hv₀⟩ := exists_zLim_ne θ (c := fun j => x j * (1 / Real.sqrt d)) ⟨j₀, coord_ne_zero hj₀⟩ hη hε
    hβ₁ hβ₁' hβ₂ hβ₂' hθ
  have hβ₁₂ : β₂ = 0 → β₁ = 0 := fun h => absurd h hβ₂.ne'
  obtain ⟨z₀, hcont, hmono⟩ := hφ.tail
  exact measure_pos_of_far hφ.cont hcont hmono.injOn hε θ (fun R => farRow x R v₀)
    (rsA_one_large_preactivation hx hβ₁ hβ₁' hβ₂.le hβ₂' hβ₁₂ hε.le hη.le θ v₀)
    (((rsA_one_large_displacement hx hβ₁ hβ₁' hβ₂.le hβ₂' hβ₁₂ hε hη.le θ v₀ hφ.ratio hφ.deriv t).eventually_ne
      hv₀).mono fun R h => by
        rw [(rsA_one_large_init φ φ' η ε β₁ β₂ hx θ v₀ R).1]
        exact sub_ne_zero.1 h)

/-- ReLU: the `(t+1)`-th Adam step moves the hidden feature on a positive-measure set exactly when `θ t ≠ 0` or
    (`β₁ > 0` and an earlier `θ q ≠ 0`) (one hidden layer, any `d`, batch 1, the same input `x ≠ 0` at every step,
    β₁ = 0 if β₂ = 0; possibly exponentially small, no bound uniform in `t`). -/
theorem relu_adam_moving_event_iff {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hβ₁₂ : β₂ = 0 → β₁ = 0)
    (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | Ops.relu (hu (rsA Ops.relu (Ops.reluVjp 1) η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).u x) ≠
      Ops.relu (hu (rsA Ops.relu (Ops.reluVjp 1) η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)} ↔
      (θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0)) :=
  adam_moving_event_iff tailAct_relu hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ θ t

/-- SiLU: the `(t+1)`-th Adam step moves the hidden feature on a positive-measure set exactly when `θ t ≠ 0` or
    (`β₁ > 0` and an earlier `θ q ≠ 0`) (one hidden layer, any `d`, batch 1, the same input `x ≠ 0` at every step,
    β₁ = 0 if β₂ = 0; possibly exponentially small, no bound uniform in `t`). -/
theorem silu_adam_moving_event_iff {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hβ₁₂ : β₂ = 0 → β₁ = 0)
    (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | Ops.silu (hu (rsA Ops.silu (Ops.siluVjp 1) η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).u x) ≠
      Ops.silu (hu (rsA Ops.silu (Ops.siluVjp 1) η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)} ↔
      (θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0)) :=
  adam_moving_event_iff tailAct_silu hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ θ t

/-- Exact GELU: the `(t+1)`-th Adam step moves the hidden feature on a positive-measure set exactly when `θ t ≠ 0` or
    (`β₁ > 0` and an earlier `θ q ≠ 0`) (one hidden layer, any `d`, batch 1, the same input `x ≠ 0` at every step,
    β₁ = 0 if β₂ = 0; possibly exponentially small, no bound uniform in `t`). -/
theorem gelu_adam_moving_event_iff {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hβ₁₂ : β₂ = 0 → β₁ = 0)
    (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | Ops.gelu (hu (rsA Ops.gelu Gelu.geluD η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).u x) ≠
      Ops.gelu (hu (rsA Ops.gelu Gelu.geluD η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)} ↔
      (θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0)) :=
  adam_moving_event_iff tailAct_gelu hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ θ t

/-- ReLU: after `t` Adam steps the hidden feature differs from its initial value on a positive-measure set exactly
    when some `θ q ≠ 0`, `q < t` (one hidden layer, any `d`, batch 1, the same input `x ≠ 0` at every step; possibly
    exponentially small, no bound uniform in `t`). -/
theorem relu_adam_cumulative_moving_event_iff {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hη : 0 < η)
    (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | Ops.relu (hu (rsA Ops.relu (Ops.reluVjp 1) η ε β₁ β₂ 1 (fun _ => x) t θ r).u x) ≠
      Ops.relu (hu (rsA Ops.relu (Ops.reluVjp 1) η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x)} ↔ ∃ q < t, θ q ≠ 0 :=
  adam_cumulative_moving_event_iff tailAct_relu hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t

/-- SiLU: after `t` Adam steps the hidden feature differs from its initial value on a positive-measure set exactly
    when some `θ q ≠ 0`, `q < t` (one hidden layer, any `d`, batch 1, the same input `x ≠ 0` at every step; possibly
    exponentially small, no bound uniform in `t`). -/
theorem silu_adam_cumulative_moving_event_iff {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hη : 0 < η)
    (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | Ops.silu (hu (rsA Ops.silu (Ops.siluVjp 1) η ε β₁ β₂ 1 (fun _ => x) t θ r).u x) ≠
      Ops.silu (hu (rsA Ops.silu (Ops.siluVjp 1) η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x)} ↔ ∃ q < t, θ q ≠ 0 :=
  adam_cumulative_moving_event_iff tailAct_silu hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t

/-- Exact GELU: after `t` Adam steps the hidden feature differs from its initial value on a positive-measure set exactly
    when some `θ q ≠ 0`, `q < t` (one hidden layer, any `d`, batch 1, the same input `x ≠ 0` at every step; possibly
    exponentially small, no bound uniform in `t`). -/
theorem gelu_adam_cumulative_moving_event_iff {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hη : 0 < η)
    (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | Ops.gelu (hu (rsA Ops.gelu Gelu.geluD η ε β₁ β₂ 1 (fun _ => x) t θ r).u x) ≠
      Ops.gelu (hu (rsA Ops.gelu Gelu.geluD η ε β₁ β₂ 1 (fun _ => x) 0 θ r).u x)} ↔ ∃ q < t, θ q ≠ 0 :=
  adam_cumulative_moving_event_iff tailAct_gelu hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t

end TensorEngine.Programs.Training
