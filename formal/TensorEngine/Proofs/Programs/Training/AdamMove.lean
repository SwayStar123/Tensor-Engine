/- Adam hidden features move at every step (`B = d = 1`): verifies the engine's Adam hidden-layer lr assumption that
   hidden features keep moving at every step (feature learning), in the width limit `rsA` of the executed μP Adam run
   `trajA`, for any loss-derivative sequence θ (so in particular `thetaStarA`). Nondegeneracy only: the event's
   probability is not bounded below uniformly in t (an external flat-loss example has E_t/E_1 → 0). -/
import TensorEngine.Proofs.Programs.General.X.MlpStep
import TensorEngine.Proofs.Programs.Training.ActTail
import TensorEngine.Proofs.Programs.Training.AdamCont
import TensorEngine.Proofs.Programs.Training.AdamLargeInit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

/-- The `(t+1)`-th scalar pre-activation step is `−η · (m̂ / (N̂ + ε)) · x` with a positive denominator. -/
private lemma rsA_scalar_increment (φ φ' : ℝ → ℝ) {η ε β₁ β₂ : ℝ} (x : ℝ) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
    (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) (t : ℕ) (θ : ℕ → ℝ) (r : Fin 2 → ℝ) :
    ∃ D, 0 < D ∧
      hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ _ => x) (t + 1) θ r).u (fun _ => x) -
          hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ _ => x) t θ r).u (fun _ => x) =
        -η * ((rsA φ φ' η ε β₁ β₂ 1 (fun _ _ => x) (t + 1) θ r).m 0 / (1 - β₁ ^ (t + 1)) / D) * x := by
  obtain ⟨h1, hpos⟩ := rsA_scalar_preactivation φ φ' η ε β₁ β₂ x hβ₁ hβ₁' hβ₂ hβ₂' hε (t + 1) θ r
  obtain ⟨h0, -⟩ := rsA_scalar_preactivation φ φ' η ε β₁ β₂ x hβ₁ hβ₁' hβ₂ hβ₂' hε t θ r
  simp only at h1 h0
  rw [sum_range_succ] at h1
  refine ⟨_, (hpos t).2.2, ?_⟩
  rw [rsA_scalar_first_moment φ φ' η ε β₁ β₂ x (t + 1) θ r]
  simp only [Nat.add_sub_cancel]
  linarith

/-- With `β₁ > 0` or `θ t ≠ 0` (and `θ 0 ≠ 0`), the `(t+1)`-th Adam step changes the hidden feature `φ(Z)` on a
    set of initial rows of positive Gaussian measure. -/
theorem adam_moving_event {φ φ' : ℝ → ℝ} {η ε β₁ β₂ x : ℝ} (hφ : TailAct φ φ') (hx : x ≠ 0) (hη : 0 < η)
    (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ)
    (h₀ : θ 0 ≠ 0) (ht : 0 < β₁ ∨ θ t ≠ 0) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    0 < stdPi 2 {r | φ (hu (rsA φ φ' η ε β₁ β₂ 1 ξ (t + 1) θ r).u (ξ 0)) ≠
      φ (hu (rsA φ φ' η ε β₁ β₂ 1 ξ t θ r).u (ξ 0))} := by
  intro ξ
  set Z := fun s (r : Fin 2 → ℝ) => hu (rsA φ φ' η ε β₁ β₂ 1 ξ s θ r).u (ξ 0)
  set m := fun r : Fin 2 → ℝ => (rsA φ φ' η ε β₁ β₂ 1 ξ (t + 1) θ r).m 0
  obtain ⟨v₀, hv₀⟩ := exists_mLim_ne η θ t hx hη h₀ hβ₁ hβ₁' hβ₂' ht
  -- a large initial pre-activation keeps every `Z_s` (s ≤ t+1) positive and `m_{t+1}` nonzero
  have hev : ∀ᶠ R in atTop, m ![R / x, v₀] ≠ 0 ∧ ∀ s ∈ range (t + 2), 0 < Z s ![R / x, v₀] :=
    ((rsA_scalar_large_limit hx hβ₁ hβ₁' hβ₂ hβ₂' hε.le hη.le θ v₀ hφ.ratio hφ.deriv (t + 1)).eventually_ne
      hv₀).and ((eventually_all_finset _).2 fun s _ =>
        (rsA_scalar_large_preactivation hx hβ₁ hβ₁' hβ₂ hβ₂' hε.le hη.le θ v₀ s).eventually_gt_atTop 0)
  obtain ⟨R, hm, hZpos⟩ := hev.exists
  set r₀ : Fin 2 → ℝ := ![R / x, v₀]
  -- continuity of the state at `r₀`
  obtain ⟨-, hm', -⟩ := rsA_continuousAt (φ' := φ') (η := η) (β₁ := β₁) (β₂ := β₂) 1 ξ θ r₀ (t + 1)
    hφ.cont hε fun s hs b hb => by
      obtain rfl : b = 0 := by omega
      exact hφ.derivCont.continuousAt (Ioi_mem_nhds (hZpos s (mem_range.2 (by omega))))
  have hZc : ∀ s ≤ t + 1, ContinuousAt (Z s) r₀ := fun s hs => by
    obtain ⟨hus, -⟩ := rsA_continuousAt (φ' := φ') (η := η) (β₁ := β₁) (β₂ := β₂) (ε := ε) 1 ξ θ r₀ s
      hφ.cont hε fun s' hs' b hb => by
        obtain rfl : b = 0 := by omega
        exact hφ.derivCont.continuousAt (Ioi_mem_nhds (hZpos s' (mem_range.2 (by omega))))
    have hc : Continuous fun u : Fin 1 → ℝ => hu u (ξ 0) := by
      unfold hu
      fun_prop
    exact hc.continuousAt.comp (continuousAt_pi.2 hus)
  have hnhds : {r | m r ≠ 0 ∧ 0 < Z t r ∧ 0 < Z (t + 1) r} ∈ 𝓝 r₀ :=
    inter_mem ((hm' 0).preimage_mem_nhds (isOpen_ne.mem_nhds hm))
      (inter_mem ((hZc t (by omega)).preimage_mem_nhds (Ioi_mem_nhds (hZpos t (mem_range.2 (by omega)))))
        ((hZc (t + 1) le_rfl).preimage_mem_nhds (Ioi_mem_nhds (hZpos (t + 1) (mem_range.2 (by omega))))))
  -- on that neighbourhood the step is nonzero and φ is injective on (0, ∞)
  have hsub : {r | m r ≠ 0 ∧ 0 < Z t r ∧ 0 < Z (t + 1) r} ⊆
      {r | φ (Z (t + 1) r) ≠ φ (Z t r)} := by
    rintro r ⟨hmr, hZt, hZt1⟩
    obtain ⟨D, hD, hstep⟩ := rsA_scalar_increment φ φ' x hβ₁ hβ₁' hβ₂ hβ₂' hε t θ r
    have hc : 0 < 1 - β₁ ^ (t + 1) := sub_pos.2 (pow_lt_one₀ hβ₁ hβ₁' t.succ_ne_zero)
    have hne : Z (t + 1) r ≠ Z t r := fun h => by
      have h0 : -η * (m r / (1 - β₁ ^ (t + 1)) / D) * x = 0 := by
        rw [← hstep]
        exact sub_eq_zero.2 h
      simp [hη.ne', hmr, hc.ne', hD.ne', hx] at h0
    exact fun h => hne (hφ.mono.injOn hZt1 hZt h)
  have := GenX.isOpenPosMeasure_stdPi 2
  exact (isOpen_interior.measure_pos _ ⟨r₀, mem_interior_iff_mem_nhds.2 hnhds⟩).trans_le
    (measure_mono (interior_subset.trans hsub))

/-- With `β₁ = 0` and `θ t = 0` the `(t+1)`-th Adam step leaves the pre-activation unchanged at every initial row. -/
theorem adam_zero_beta_still (φ φ' : ℝ → ℝ) (η ε β₂ x : ℝ) (θ : ℕ → ℝ) (t : ℕ) (ht : θ t = 0)
    (r : Fin 2 → ℝ) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    hu (rsA φ φ' η ε 0 β₂ 1 ξ (t + 1) θ r).u (ξ 0) = hu (rsA φ φ' η ε 0 β₂ 1 ξ t θ r).u (ξ 0) := by
  simp [rsA, ht]

/-- ReLU: the `(t+1)`-th Adam step moves the hidden feature on a positive-measure set. -/
theorem relu_adam_moving_event {η ε β₁ β₂ x : ℝ} (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) (h₀ : θ 0 ≠ 0)
    (ht : 0 < β₁ ∨ θ t ≠ 0) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    0 < stdPi 2 {r | Ops.relu (hu (rsA Ops.relu (Ops.reluVjp 1) η ε β₁ β₂ 1 ξ (t + 1) θ r).u (ξ 0)) ≠
      Ops.relu (hu (rsA Ops.relu (Ops.reluVjp 1) η ε β₁ β₂ 1 ξ t θ r).u (ξ 0))} :=
  adam_moving_event tailAct_relu hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t h₀ ht

/-- SiLU: the `(t+1)`-th Adam step moves the hidden feature on a positive-measure set. -/
theorem silu_adam_moving_event {η ε β₁ β₂ x : ℝ} (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) (h₀ : θ 0 ≠ 0)
    (ht : 0 < β₁ ∨ θ t ≠ 0) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    0 < stdPi 2 {r | Ops.silu (hu (rsA Ops.silu (Ops.siluVjp 1) η ε β₁ β₂ 1 ξ (t + 1) θ r).u (ξ 0)) ≠
      Ops.silu (hu (rsA Ops.silu (Ops.siluVjp 1) η ε β₁ β₂ 1 ξ t θ r).u (ξ 0))} :=
  adam_moving_event tailAct_silu hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t h₀ ht

/-- Exact GELU: the `(t+1)`-th Adam step moves the hidden feature on a positive-measure set. -/
theorem gelu_adam_moving_event {η ε β₁ β₂ x : ℝ} (hx : x ≠ 0) (hη : 0 < η) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (θ : ℕ → ℝ) (t : ℕ) (h₀ : θ 0 ≠ 0)
    (ht : 0 < β₁ ∨ θ t ≠ 0) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    0 < stdPi 2 {r | Ops.gelu (hu (rsA Ops.gelu Gelu.geluD η ε β₁ β₂ 1 ξ (t + 1) θ r).u (ξ 0)) ≠
      Ops.gelu (hu (rsA Ops.gelu Gelu.geluD η ε β₁ β₂ 1 ξ t θ r).u (ξ 0))} :=
  adam_moving_event tailAct_gelu hx hη hε hβ₁ hβ₁' hβ₂ hβ₂' θ t h₀ ht

end TensorEngine.Programs.Training
