import Mathlib.Analysis.Real.Sqrt
import Mathlib.Topology.Algebra.Order.Field
import TensorEngine.Proofs.Programs.Training.Defs

/-! Continuity of the Adam row recursion `rsA` in its initial row (verifies that the finite-step Adam state used for
    the feature-learning argument is a continuous function of the initial row, so the engine's Adam hidden-layer
    assumption can be checked on open sets of rows). `rsA` is the width limit of the executed μP Adam run `trajA`. -/

open Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.Training

variable {d : ℕ}

/-- The pre-activation `hu u x` is continuous in `u`. -/
private lemma hu_continuous (x : Fin d → ℝ) : Continuous fun u : Fin d → ℝ => hu u x := by
  unfold hu
  fun_prop

private lemma continuousAt_sum {X : Type*} [TopologicalSpace X] {x : X} (s : Finset ℕ) {f : ℕ → X → ℝ}
    (h : ∀ i ∈ s, ContinuousAt (f i) x) : ContinuousAt (fun a => ∑ i ∈ s, f i a) x :=
  tendsto_finsetSum s h

/-- The second-moment fields of the row state are nonnegative (a `√` after step 0, zero at step 0). -/
private lemma rsA_N_nonneg (φ φ' : ℝ → ℝ) (η ε β₁ β₂ : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (t : ℕ) (θ : ℕ → ℝ)
    (r : Fin (d + 1) → ℝ) :
    (∀ j, 0 ≤ (rsA φ φ' η ε β₁ β₂ B ξs t θ r).N j) ∧ 0 ≤ (rsA φ φ' η ε β₁ β₂ B ξs t θ r).Nv := by
  cases t with
  | zero => simp [rsA]
  | succ t => exact ⟨fun j => Real.sqrt_nonneg _, Real.sqrt_nonneg _⟩

/-- Every field of the row state is continuous at `r*` as a function of the initial row. -/
private def RowCont (S : (Fin (d + 1) → ℝ) → AdamRow d) (r₀ : Fin (d + 1) → ℝ) : Prop :=
  (∀ j, ContinuousAt (fun r => (S r).u j) r₀) ∧ (∀ j, ContinuousAt (fun r => (S r).m j) r₀) ∧
  (∀ j, ContinuousAt (fun r => (S r).N j) r₀) ∧ ContinuousAt (fun r => (S r).v) r₀ ∧
  ContinuousAt (fun r => (S r).mv) r₀ ∧ ContinuousAt (fun r => (S r).Nv) r₀

/-- The Adam row recursion is continuous in the initial row at `r₀`, provided `φ` is continuous, `ε > 0` and `φ'` is
    continuous at the pre-activations of the trajectory started at `r₀`. -/
theorem rsA_continuousAt {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} (B : ℕ) (ξs : ℕ → Fin d → ℝ) (θ : ℕ → ℝ)
    (r₀ : Fin (d + 1) → ℝ) (t : ℕ) (hφ : Continuous φ) (hε : 0 < ε)
    (hφ' : ∀ s < t, ∀ b < B,
      ContinuousAt φ' (hu (rsA φ φ' η ε β₁ β₂ B ξs s θ r₀).u (ξs b))) :
    (∀ j, ContinuousAt (fun r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).u j) r₀) ∧
    (∀ j, ContinuousAt (fun r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).m j) r₀) ∧
    (∀ j, ContinuousAt (fun r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).N j) r₀) ∧
    ContinuousAt (fun r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).v) r₀ ∧
    ContinuousAt (fun r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).mv) r₀ ∧
    ContinuousAt (fun r => (rsA φ φ' η ε β₁ β₂ B ξs t θ r).Nv) r₀ := by
  change RowCont (fun r => rsA φ φ' η ε β₁ β₂ B ξs t θ r) r₀
  induction t with
  | zero =>
    refine ⟨fun j => ?_, fun j => ?_, fun j => ?_, ?_, ?_, ?_⟩
    · exact (continuous_apply (Fin.castSucc j)).continuousAt
    · exact continuousAt_const
    · exact continuousAt_const
    · exact (continuous_apply (Fin.last d)).continuousAt
    · exact continuousAt_const
    · exact continuousAt_const
  | succ t ih =>
    have ih := ih fun s hs => hφ' s (Nat.lt_succ_of_lt hs)
    obtain ⟨hu', hm, hN, hv, hmv, hNv⟩ := ih
    have hhu : ∀ b, ContinuousAt (fun r => hu (rsA φ φ' η ε β₁ β₂ B ξs t θ r).u (ξs b)) r₀ := fun b =>
      (hu_continuous (ξs b)).continuousAt.comp (continuousAt_pi.2 hu')
    have hz : ∀ b < B, ContinuousAt (fun r => φ' (hu (rsA φ φ' η ε β₁ β₂ B ξs t θ r).u (ξs b))) r₀ := by
      intro b hb
      have hc := hhu b
      exact ContinuousAt.comp (g := φ') (hφ' t (Nat.lt_succ_self t) b hb) hc
    have hz' : ∀ b < B, ContinuousAt (fun r => φ (hu (rsA φ φ' η ε β₁ β₂ B ξs t θ r).u (ξs b))) r₀ := by
      intro b hb
      exact hφ.continuousAt.comp (hhu b)
    have hS : ∀ j, ContinuousAt (fun r => ∑ b ∈ Finset.range B,
        θ (t * B + b) * ((rsA φ φ' η ε β₁ β₂ B ξs t θ r).v *
          φ' (hu (rsA φ φ' η ε β₁ β₂ B ξs t θ r).u (ξs b))) * (ξs b j * (1 / Real.sqrt d))) r₀ := by
      intro j
      refine continuousAt_sum _ fun b hb => ?_
      exact ((continuousAt_const.mul (hv.mul (hz b (Finset.mem_range.1 hb)))).mul continuousAt_const)
    have hgu := fun j => (hS j).div_const (B : ℝ)
    have hSv : ContinuousAt (fun r => ∑ b ∈ Finset.range B,
        θ (t * B + b) * φ (hu (rsA φ φ' η ε β₁ β₂ B ξs t θ r).u (ξs b))) r₀ :=
      continuousAt_sum _ fun b hb => continuousAt_const.mul (hz' b (Finset.mem_range.1 hb))
    have hgv := hSv.div_const (B : ℝ)
    have hm' : ∀ j, ContinuousAt (fun r => β₁ * (rsA φ φ' η ε β₁ β₂ B ξs t θ r).m j + (1 - β₁) * ((∑ b ∈ Finset.range B,
        θ (t * B + b) * ((rsA φ φ' η ε β₁ β₂ B ξs t θ r).v *
          φ' (hu (rsA φ φ' η ε β₁ β₂ B ξs t θ r).u (ξs b))) * (ξs b j * (1 / Real.sqrt d))) / B)) r₀ :=
      fun j => (continuousAt_const.mul (hm j)).add (continuousAt_const.mul (hgu j))
    have hN' : ∀ j, ContinuousAt (fun r => Real.sqrt (β₂ * (rsA φ φ' η ε β₁ β₂ B ξs t θ r).N j ^ 2 +
        (1 - β₂) * ((∑ b ∈ Finset.range B,
        θ (t * B + b) * ((rsA φ φ' η ε β₁ β₂ B ξs t θ r).v *
          φ' (hu (rsA φ φ' η ε β₁ β₂ B ξs t θ r).u (ξs b))) * (ξs b j * (1 / Real.sqrt d))) / B) ^ 2)) r₀ :=
      fun j => ((continuousAt_const.mul ((hN j).pow 2)).add (continuousAt_const.mul ((hgu j).pow 2))).sqrt
    have hmv' : ContinuousAt (fun r => β₁ * (rsA φ φ' η ε β₁ β₂ B ξs t θ r).mv + (1 - β₁) * ((∑ b ∈ Finset.range B,
        θ (t * B + b) * φ (hu (rsA φ φ' η ε β₁ β₂ B ξs t θ r).u (ξs b))) / B)) r₀ :=
      (continuousAt_const.mul hmv).add (continuousAt_const.mul hgv)
    have hNv' : ContinuousAt (fun r => Real.sqrt (β₂ * (rsA φ φ' η ε β₁ β₂ B ξs t θ r).Nv ^ 2 +
        (1 - β₂) * ((∑ b ∈ Finset.range B,
        θ (t * B + b) * φ (hu (rsA φ φ' η ε β₁ β₂ B ξs t θ r).u (ξs b))) / B) ^ 2)) r₀ := ((continuousAt_const.mul (hNv.pow 2)).add
      (continuousAt_const.mul (hgv.pow 2))).sqrt
    have hden : ∀ x : ℝ, 0 ≤ x → x / Real.sqrt (1 - β₂ ^ (t + 1)) + ε ≠ 0 := fun x hx =>
      (add_pos_of_nonneg_of_pos (div_nonneg hx (Real.sqrt_nonneg _)) hε).ne'
    simp only [RowCont, rsA]
    refine ⟨fun j => ?_, hm', hN', ?_, hmv', hNv'⟩
    ·
      refine (hu' j).sub (continuousAt_const.mul (ContinuousAt.div ((hm' j).div_const _) ?_ ?_))
      · exact (hN' j).div_const _ |>.add continuousAt_const
      · exact hden _ (Real.sqrt_nonneg _)
    · refine hv.sub (continuousAt_const.mul (ContinuousAt.div (hmv'.div_const _) ?_ ?_))
      · exact (hNv'.div_const _).add continuousAt_const
      · exact hden _ (Real.sqrt_nonneg _)

end TensorEngine.Programs.Training
