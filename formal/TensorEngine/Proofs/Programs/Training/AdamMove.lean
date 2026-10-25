/- Nondegeneracy witness for the engine's Adam hidden-layer assumption that hidden features keep moving at every
   step (feature learning), in the `B = d = 1` width-limit row `rsA` of the executed μP Adam run `trajA`, for any
   loss-derivative sequence θ and in particular `thetaStarA` (there `θ 0` is the loss derivative at output 0, so
   `θ 0 ≠ 0` is the checkable condition). Scope: one hidden layer, input dimension 1, batch 1, the same input `x` at
   every step; the `(t+1)`-th Adam step changes the hidden feature on a set of initial rows of positive Gaussian
   measure exactly when `θ t ≠ 0` or (`β₁ > 0` and an earlier `θ q ≠ 0`) (`adam_moving_event_iff`). Positive
   measure only, possibly exponentially small: no bound uniform in `t` (a flat-loss example with no uniform floor,
   E_t/E_1 → 0, is external and unverified). -/
import TensorEngine.Proofs.Programs.Training.ActTail
import TensorEngine.Proofs.Programs.Training.AdamCont
import TensorEngine.Proofs.Programs.Training.AdamLargeInit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

/-- If neither `θ t ≠ 0` nor (`β₁ > 0` and an earlier `θ q ≠ 0`), the `(t+1)`-th hidden first moment vanishes. -/
private lemma rsA_scalar_first_moment_zero {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} (x : ℝ) (hβ₁ : 0 ≤ β₁) (θ : ℕ → ℝ)
    (t : ℕ) (ht : ¬(θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0))) (r : Fin 2 → ℝ) :
    (rsA φ φ' η ε β₁ β₂ 1 (fun _ _ => x) (t + 1) θ r).m 0 = 0 := by
  push Not at ht
  have h := rsA_scalar_first_moment φ φ' η ε β₁ β₂ x (t + 1) θ r
  dsimp only at h
  rw [h]
  refine sum_eq_zero fun s hs => ?_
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

/-- The `(t+1)`-th Adam step changes the hidden feature `φ(Z)` on a set of initial rows of positive Gaussian measure
    exactly when `θ t ≠ 0` or (`β₁ > 0` and some earlier `θ q ≠ 0`) (one hidden layer, input dimension 1, batch 1,
    the same input `x` at every step; positive measure only, possibly exponentially small, no bound uniform in `t`). -/
theorem adam_moving_event_iff {φ φ' : ℝ → ℝ} {η ε β₁ β₂ x : ℝ} (hφ : TailAct φ φ') (hx : x ≠ 0) (hη : 0 < η)
    (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    0 < stdPi 2 {r | φ (hu (rsA φ φ' η ε β₁ β₂ 1 ξ (t + 1) θ r).u (ξ 0)) ≠
      φ (hu (rsA φ φ' η ε β₁ β₂ 1 ξ t θ r).u (ξ 0))} ↔ (θ t ≠ 0 ∨ (0 < β₁ ∧ ∃ q < t, θ q ≠ 0)) := by
  intro ξ
  set Z := fun s (r : Fin 2 → ℝ) => hu (rsA φ φ' η ε β₁ β₂ 1 ξ s θ r).u (ξ 0)
  set m := fun r : Fin 2 → ℝ => (rsA φ φ' η ε β₁ β₂ 1 ξ (t + 1) θ r).m 0
  have hc : 0 < 1 - β₁ ^ (t + 1) := sub_pos.2 (pow_lt_one₀ hβ₁ hβ₁' t.succ_ne_zero)
  constructor
  · -- no moving step: the first moment vanishes, so the pre-activation does not change
    intro hpos
    by_contra hno
    have hempty : {r | φ (Z (t + 1) r) ≠ φ (Z t r)} = ∅ := by
      refine Set.eq_empty_of_forall_notMem fun r hr => hr ?_
      have h := (rsA_scalar_step φ φ' η ε β₁ β₂ x t θ r).2.2
      rw [rsA_scalar_first_moment_zero (φ := φ) (φ' := φ') (η := η) (ε := ε) (β₂ := β₂) x hβ₁ θ t hno r] at h
      simp only [zero_div, mul_zero, zero_mul] at h
      exact congrArg φ (sub_eq_zero.1 h)
    rw [hempty, measure_empty] at hpos
    exact lt_irrefl _ hpos
  · intro hRHS
    obtain ⟨v₀, hv₀⟩ := exists_mLim_ne η θ t hx hη hβ₁ hβ₁' hβ₂.le hβ₂' hRHS
    -- a large initial pre-activation keeps every `Z_s` (s ≤ t+1) positive and `m_{t+1}` nonzero
    have hev : ∀ᶠ R in atTop, m ![R / x, v₀] ≠ 0 ∧ ∀ s ∈ range (t + 2), 0 < Z s ![R / x, v₀] :=
      ((rsA_scalar_large_limit hx hβ₁ hβ₁' hβ₂ hβ₂' hε.le hη.le θ v₀ hφ.ratio hφ.deriv (t + 1)).eventually_ne
        hv₀).and ((eventually_all_finset _).2 fun s _ =>
          (rsA_scalar_large_preactivation hx hβ₁ hβ₁' hβ₂ hβ₂' hε.le hη.le θ v₀ s).eventually_gt_atTop 0)
    obtain ⟨R, hm, hZpos⟩ := hev.exists
    set r₀ : Fin 2 → ℝ := ![R / x, v₀]
    -- continuity of the state at `r₀` up to step `t + 1`
    have hrs : ∀ s ≤ t + 1, _ := fun s hs => rsA_continuousAt (φ' := φ') (η := η) (β₁ := β₁) (β₂ := β₂) 1 ξ θ r₀ s
      hφ.cont hε fun s' hs' b hb => by
        obtain rfl : b = 0 := by omega
        exact hφ.derivCont.continuousAt (Ioi_mem_nhds (hZpos s' (mem_range.2 (by omega))))
    have hZc : ∀ s ≤ t + 1, ContinuousAt (Z s) r₀ := fun s hs =>
      (hu_continuous (ξ 0)).continuousAt.comp (continuousAt_pi.2 (hrs s hs).1)
    have hnhds : {r | m r ≠ 0 ∧ 0 < Z t r ∧ 0 < Z (t + 1) r} ∈ 𝓝 r₀ :=
      inter_mem (((hrs (t + 1) le_rfl).2.1 0).preimage_mem_nhds (isOpen_ne.mem_nhds hm))
        (inter_mem ((hZc t (by omega)).preimage_mem_nhds (Ioi_mem_nhds (hZpos t (mem_range.2 (by omega)))))
          ((hZc (t + 1) le_rfl).preimage_mem_nhds (Ioi_mem_nhds (hZpos (t + 1) (mem_range.2 (by omega))))))
    -- on that neighbourhood the step is nonzero and φ is injective on (0, ∞)
    have hsub : {r | m r ≠ 0 ∧ 0 < Z t r ∧ 0 < Z (t + 1) r} ⊆ {r | φ (Z (t + 1) r) ≠ φ (Z t r)} := by
      rintro r ⟨hmr, hZt, hZt1⟩
      have hstep := (rsA_scalar_step φ φ' η ε β₁ β₂ x t θ r).2.2
      have hD : 0 < (rsA φ φ' η ε β₁ β₂ 1 ξ (t + 1) θ r).N 0 / Real.sqrt (1 - β₂ ^ (t + 1)) + ε :=
        add_pos_of_nonneg_of_pos (div_nonneg (rsA_scalar_second_moment_nonneg φ φ' η ε β₁ β₂ x (t + 1) θ r)
          (Real.sqrt_nonneg _)) hε
      have hne : Z (t + 1) r ≠ Z t r := fun h =>
        mul_ne_zero (mul_ne_zero (neg_ne_zero.2 hη.ne') (div_ne_zero (div_ne_zero hmr hc.ne') hD.ne')) hx
          (hstep.symm.trans (sub_eq_zero.2 h))
      exact fun h => hne (hφ.mono.injOn hZt1 hZt h)
    have := isOpenPosMeasure_stdPi 2
    exact (isOpen_interior.measure_pos _ ⟨r₀, mem_interior_iff_mem_nhds.2 hnhds⟩).trans_le
      (measure_mono (interior_subset.trans hsub))

/-- With `θ 0 ≠ 0` and `β₁ > 0` or `θ t ≠ 0`, the `(t+1)`-th Adam step changes the hidden feature `φ(Z)` on a set of
    initial rows of positive Gaussian measure (one hidden layer, input dimension 1, batch 1, the same input `x` at
    every step; positive measure only, possibly exponentially small, no bound uniform in `t`). -/
theorem adam_moving_event {φ φ' : ℝ → ℝ} {η ε β₁ β₂ x : ℝ} (hφ : TailAct φ φ') (hx : x ≠ 0) (hη : 0 < η)
    (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ)
    (h₀ : θ 0 ≠ 0) (ht : 0 < β₁ ∨ θ t ≠ 0) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    0 < stdPi 2 {r | φ (hu (rsA φ φ' η ε β₁ β₂ 1 ξ (t + 1) θ r).u (ξ 0)) ≠
      φ (hu (rsA φ φ' η ε β₁ β₂ 1 ξ t θ r).u (ξ 0))} := by
  intro ξ
  refine (adam_moving_event_iff hφ hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t).2 ?_
  by_cases hθ : θ t = 0
  · refine Or.inr ⟨ht.resolve_right (not_not.2 hθ), 0, ?_, h₀⟩
    rcases Nat.eq_zero_or_pos t with rfl | hpos
    · exact absurd hθ h₀
    · exact hpos
  · exact Or.inl hθ

/-- ReLU: the `(t+1)`-th Adam step moves the hidden feature on a positive-measure set (one hidden layer, input
    dimension 1, batch 1, the same input `x` at every step; possibly exponentially small, no bound uniform in `t`). -/
theorem relu_adam_moving_event {η ε β₁ β₂ x : ℝ} (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) (h₀ : θ 0 ≠ 0)
    (ht : 0 < β₁ ∨ θ t ≠ 0) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    0 < stdPi 2 {r | Ops.relu (hu (rsA Ops.relu (Ops.reluVjp 1) η ε β₁ β₂ 1 ξ (t + 1) θ r).u (ξ 0)) ≠
      Ops.relu (hu (rsA Ops.relu (Ops.reluVjp 1) η ε β₁ β₂ 1 ξ t θ r).u (ξ 0))} :=
  adam_moving_event tailAct_relu hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t h₀ ht

/-- SiLU: the `(t+1)`-th Adam step moves the hidden feature on a positive-measure set (one hidden layer, input
    dimension 1, batch 1, the same input `x` at every step; possibly exponentially small, no bound uniform in `t`). -/
theorem silu_adam_moving_event {η ε β₁ β₂ x : ℝ} (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) (h₀ : θ 0 ≠ 0)
    (ht : 0 < β₁ ∨ θ t ≠ 0) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    0 < stdPi 2 {r | Ops.silu (hu (rsA Ops.silu (Ops.siluVjp 1) η ε β₁ β₂ 1 ξ (t + 1) θ r).u (ξ 0)) ≠
      Ops.silu (hu (rsA Ops.silu (Ops.siluVjp 1) η ε β₁ β₂ 1 ξ t θ r).u (ξ 0))} :=
  adam_moving_event tailAct_silu hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t h₀ ht

/-- Exact GELU: the `(t+1)`-th Adam step moves the hidden feature on a positive-measure set (one hidden layer, input
    dimension 1, batch 1, the same input `x` at every step; possibly exponentially small, no bound uniform in `t`). -/
theorem gelu_adam_moving_event {η ε β₁ β₂ x : ℝ} (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) (h₀ : θ 0 ≠ 0)
    (ht : 0 < β₁ ∨ θ t ≠ 0) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    0 < stdPi 2 {r | Ops.gelu (hu (rsA Ops.gelu Gelu.geluD η ε β₁ β₂ 1 ξ (t + 1) θ r).u (ξ 0)) ≠
      Ops.gelu (hu (rsA Ops.gelu Gelu.geluD η ε β₁ β₂ 1 ξ t θ r).u (ξ 0))} :=
  adam_moving_event tailAct_gelu hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t h₀ ht

end TensorEngine.Programs.Training
