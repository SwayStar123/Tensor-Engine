/- Nondegeneracy witness for the `non-lazy tensors` desideratum on a hidden layer under Adam (its features keep
   moving at every step), in the width-limit row `rsA` of the executed μP Adam run `trajA` with batch 1 and one input
   `x ∈ ℝ^d, x ≠ 0` (any `d`) repeated at every step, for any loss-derivative sequence θ and in particular
   `thetaStarA` (there `θ 0 = ℓ'_0(0)`, `thetaStarA_zero`). The `(t+1)`-th Adam step changes the hidden feature on a
   set of initial rows of positive Gaussian measure exactly when `θ t ≠ 0` or (`β₁ > 0` and an earlier `θ q ≠ 0`)
   (`adam_moving_event_iff`). With batch 1 every hidden-gradient coordinate is `H_s c_j` (`c_j = x_j/√d`, `H_s` common),
   so the first moments are `M c_j` and the pre-activation step is `−η (M/(1−β₁^(t+1))) Σ_j c_j²/D_j`, `D_j > 0`.
   Positive measure only, possibly exponentially small: no bound uniform in `t` (a flat-loss example with no uniform
   floor, E_t/E_1 → 0, is external and unverified). -/
import TensorEngine.Proofs.Programs.Training.ActTail
import TensorEngine.Proofs.Programs.Training.AdamCont
import TensorEngine.Proofs.Programs.Training.AdamLargeInit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

variable {d : ℕ}

/-- The hidden first moments are a common scalar times `c_j = x_j/√d`. -/
private lemma rsA_one_first_moment_mul (φ φ' : ℝ → ℝ) (η ε β₁ β₂ : ℝ) (x : Fin d → ℝ) (t : ℕ) (θ : ℕ → ℝ)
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

/-- A nonzero `(t+1)`-th first moment on a coordinate with `x_j ≠ 0` moves the pre-activation. -/
private lemma rsA_one_step_ne {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hη : 0 < η) (hε : 0 < ε)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (θ : ℕ → ℝ) (t : ℕ) (r : Fin (d + 1) → ℝ) {j₀ : Fin d} (hj₀ : x j₀ ≠ 0)
    (hm : (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).m j₀ ≠ 0) :
    hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).u x ≠ hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x := by
  set S' := rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r
  set c := fun j => x j * (1 / Real.sqrt d)
  set M := ∑ s ∈ range (t + 1), (1 - β₁) * β₁ ^ (t + 1 - 1 - s) *
    (θ s * (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r).v * φ' (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r).u x))
  set D := fun j => S'.N j / Real.sqrt (1 - β₂ ^ (t + 1)) + ε
  have hmM : ∀ j, S'.m j = M * c j := rsA_one_first_moment_mul φ φ' η ε β₁ β₂ x (t + 1) θ r
  have hM : M ≠ 0 := left_ne_zero_of_mul (hmM j₀ ▸ hm)
  have hD : ∀ j, 0 < D j := fun j =>
    add_pos_of_nonneg_of_pos (div_nonneg (rsA_one_second_moment_nonneg φ φ' η ε β₁ β₂ x (t + 1) θ r j)
      (Real.sqrt_nonneg _)) hε
  have hc : 0 < 1 - β₁ ^ (t + 1) := sub_pos.2 (pow_lt_one₀ hβ₁ hβ₁' t.succ_ne_zero)
  have hsum : 0 < ∑ j, c j ^ 2 / D j :=
    Finset.sum_pos' (fun j _ => div_nonneg (sq_nonneg _) (hD j).le) ⟨j₀, mem_univ _,
      div_pos ((sq_nonneg _).lt_of_ne (pow_ne_zero 2 (coord_ne_zero hj₀)).symm) (hD j₀)⟩
  have hstep := (rsA_one_step φ φ' η ε β₁ β₂ x t θ r).2
  have e : -η * ∑ j, ((S'.m j / (1 - β₁ ^ (t + 1))) / D j) * c j =
      -η * (M / (1 - β₁ ^ (t + 1))) * ∑ j, c j ^ 2 / D j := by
    rw [Finset.mul_sum, Finset.mul_sum]
    exact sum_congr rfl fun j _ => by rw [hmM]; ring
  intro h
  rw [sub_eq_zero.2 h] at hstep
  exact mul_ne_zero (mul_ne_zero (neg_ne_zero.2 hη.ne') (div_ne_zero hM hc.ne')) hsum.ne' (e ▸ hstep).symm

/-- The `(t+1)`-th Adam step changes the hidden feature `φ(Z)` on a set of initial rows of positive Gaussian measure
    exactly when `θ t ≠ 0` or (`β₁ > 0` and some earlier `θ q ≠ 0`) (one hidden layer, any input dimension `d`,
    batch 1, the same input `x ≠ 0` at every step; positive measure only, possibly exponentially small, no bound
    uniform in `t`). -/
theorem adam_moving_event_iff {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hφ : TailAct φ φ') (hx : x ≠ 0)
    (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).u x) ≠
      φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)} ↔ (θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0)) := by
  set Z := fun s (r : Fin (d + 1) → ℝ) => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ r).u x
  obtain ⟨j₀, hj₀⟩ := Function.ne_iff.1 hx
  set m := fun r : Fin (d + 1) → ℝ => (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).m j₀
  constructor
  · -- no moving step: every first moment vanishes, so the pre-activation does not change
    intro hpos
    by_contra hno
    have hempty : {r | φ (Z (t + 1) r) ≠ φ (Z t r)} = ∅ := by
      refine Set.eq_empty_of_forall_notMem fun r hr => hr ?_
      have h := (rsA_one_step φ φ' η ε β₁ β₂ x t θ r).2
      simp only [rsA_one_first_moment_zero (φ := φ) (φ' := φ') (η := η) (ε := ε) (β₂ := β₂) x hβ₁ θ t hno r,
        zero_div, mul_zero, zero_mul, sum_const_zero] at h
      exact congrArg φ (sub_eq_zero.1 h)
    rw [hempty, measure_empty] at hpos
    exact lt_irrefl _ hpos
  · intro hRHS
    obtain ⟨v₀, hv₀⟩ := exists_mLim_ne η θ t (coord_ne_zero hj₀) hη hβ₁ hβ₁' hβ₂.le hβ₂' hRHS
    -- a large initial pre-activation keeps every `Z_s` (s ≤ t+1) positive and `m_{t+1}` nonzero
    have hev : ∀ᶠ R in atTop, m (farRow x R v₀) ≠ 0 ∧ ∀ s ∈ range (t + 2), 0 < Z s (farRow x R v₀) :=
      ((rsA_one_large_limit hx hβ₁ hβ₁' hβ₂ hβ₂' hε.le hη.le θ v₀ hφ.ratio hφ.deriv (t + 1) j₀).eventually_ne
        hv₀).and ((eventually_all_finset _).2 fun s _ =>
          (rsA_one_large_preactivation hx hβ₁ hβ₁' hβ₂ hβ₂' hε.le hη.le θ v₀ s).eventually_gt_atTop 0)
    obtain ⟨R, hm, hZpos⟩ := hev.exists
    set r₀ := farRow x R v₀
    -- continuity of the state at `r₀` up to step `t + 1`
    have hrs : ∀ s ≤ t + 1, _ := fun s hs => rsA_continuousAt (φ' := φ') (η := η) (β₁ := β₁) (β₂ := β₂) 1
      (fun _ => x) θ r₀ s hφ.cont hε fun s' hs' b hb =>
        hφ.derivCont.continuousAt (Ioi_mem_nhds (hZpos s' (mem_range.2 (by omega))))
    have hZc : ∀ s ≤ t + 1, ContinuousAt (Z s) r₀ := fun s hs =>
      (hu_continuous x).continuousAt.comp (continuousAt_pi.2 (hrs s hs).1)
    have hnhds : {r | m r ≠ 0 ∧ 0 < Z t r ∧ 0 < Z (t + 1) r} ∈ 𝓝 r₀ :=
      inter_mem (((hrs (t + 1) le_rfl).2.1 j₀).preimage_mem_nhds (isOpen_ne.mem_nhds hm))
        (inter_mem ((hZc t (by omega)).preimage_mem_nhds (Ioi_mem_nhds (hZpos t (mem_range.2 (by omega)))))
          ((hZc (t + 1) le_rfl).preimage_mem_nhds (Ioi_mem_nhds (hZpos (t + 1) (mem_range.2 (by omega))))))
    -- on that neighbourhood the step is nonzero and φ is injective on (0, ∞)
    have hsub : {r | m r ≠ 0 ∧ 0 < Z t r ∧ 0 < Z (t + 1) r} ⊆ {r | φ (Z (t + 1) r) ≠ φ (Z t r)} :=
      fun r ⟨hmr, hZt, hZt1⟩ h =>
        rsA_one_step_ne hη hε hβ₁ hβ₁' θ t r hj₀ hmr (hφ.mono.injOn hZt1 hZt h)
    have := isOpenPosMeasure_stdPi (d + 1)
    exact (isOpen_interior.measure_pos _ ⟨r₀, mem_interior_iff_mem_nhds.2 hnhds⟩).trans_le
      (measure_mono (interior_subset.trans hsub))

/-- ReLU: the `(t+1)`-th Adam step moves the hidden feature on a positive-measure set exactly when `θ t ≠ 0` or
    (`β₁ > 0` and an earlier `θ q ≠ 0`) (one hidden layer, any `d`, batch 1, the same input `x ≠ 0` at every step;
    possibly exponentially small, no bound uniform in `t`). -/
theorem relu_adam_moving_event_iff {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | Ops.relu (hu (rsA Ops.relu (Ops.reluVjp 1) η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).u x) ≠
      Ops.relu (hu (rsA Ops.relu (Ops.reluVjp 1) η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)} ↔
      (θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0)) :=
  adam_moving_event_iff tailAct_relu hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t

/-- SiLU: the `(t+1)`-th Adam step moves the hidden feature on a positive-measure set exactly when `θ t ≠ 0` or
    (`β₁ > 0` and an earlier `θ q ≠ 0`) (one hidden layer, any `d`, batch 1, the same input `x ≠ 0` at every step;
    possibly exponentially small, no bound uniform in `t`). -/
theorem silu_adam_moving_event_iff {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | Ops.silu (hu (rsA Ops.silu (Ops.siluVjp 1) η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).u x) ≠
      Ops.silu (hu (rsA Ops.silu (Ops.siluVjp 1) η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)} ↔
      (θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0)) :=
  adam_moving_event_iff tailAct_silu hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t

/-- Exact GELU: the `(t+1)`-th Adam step moves the hidden feature on a positive-measure set exactly when `θ t ≠ 0` or
    (`β₁ > 0` and an earlier `θ q ≠ 0`) (one hidden layer, any `d`, batch 1, the same input `x ≠ 0` at every step;
    possibly exponentially small, no bound uniform in `t`). -/
theorem gelu_adam_moving_event_iff {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    0 < stdPi (d + 1) {r | Ops.gelu (hu (rsA Ops.gelu Gelu.geluD η ε β₁ β₂ 1 (fun _ => x) (t + 1) θ r).u x) ≠
      Ops.gelu (hu (rsA Ops.gelu Gelu.geluD η ε β₁ β₂ 1 (fun _ => x) t θ r).u x)} ↔
      (θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0)) :=
  adam_moving_event_iff tailAct_gelu hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t

end TensorEngine.Programs.Training
