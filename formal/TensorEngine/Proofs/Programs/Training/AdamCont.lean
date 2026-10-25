/- Continuity of the Adam row recursion `rsA` in its initial row, used by `adam_moving_event` to turn a point where
   the state moves into an open set of such rows. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.Programs.Training.Defs

open Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.Training

variable {d : ℕ}

/-- The pre-activation `hu u x` is continuous in `u`. -/
theorem hu_continuous (x : Fin d → ℝ) : Continuous fun u : Fin d → ℝ => hu u x := by
  unfold hu
  fun_prop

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
  induction t with
  | zero =>
    exact ⟨fun j => (continuous_apply (Fin.castSucc j)).continuousAt, fun _ => continuousAt_const,
      fun _ => continuousAt_const, (continuous_apply (Fin.last d)).continuousAt, continuousAt_const,
      continuousAt_const⟩
  | succ t ih =>
    obtain ⟨hu', hm, hN, hv, hmv, hNv⟩ := ih fun s hs => hφ' s (Nat.lt_succ_of_lt hs)
    set S := fun r => rsA φ φ' η ε β₁ β₂ B ξs t θ r with hS
    set gu : (Fin (d + 1) → ℝ) → Fin d → ℝ := fun r j => (∑ b ∈ range B,
      θ (t * B + b) * ((S r).v * φ' (hu (S r).u (ξs b))) * (ξs b j * (1 / Real.sqrt d))) / B with hgu
    set gv : (Fin (d + 1) → ℝ) → ℝ := fun r => (∑ b ∈ range B, θ (t * B + b) * φ (hu (S r).u (ξs b))) / B
      with hgv
    have hhu : ∀ b, ContinuousAt (fun r => hu (S r).u (ξs b)) r₀ := fun b =>
      (hu_continuous (ξs b)).continuousAt.comp (continuousAt_pi.2 hu')
    have hgu' : ∀ j, ContinuousAt (fun r => gu r j) r₀ := fun j =>
      (tendsto_finsetSum _ fun b hb => (continuousAt_const.mul (hv.mul
        (ContinuousAt.comp (g := φ') (hφ' t (Nat.lt_succ_self t) b (mem_range.1 hb)) (hhu b)))).mul
          continuousAt_const).div_const _
    have hgv' : ContinuousAt gv r₀ :=
      (tendsto_finsetSum _ fun b _ => continuousAt_const.mul (hφ.continuousAt.comp (hhu b))).div_const _
    have hm' : ∀ j, ContinuousAt (fun r => β₁ * (S r).m j + (1 - β₁) * gu r j) r₀ := fun j =>
      (continuousAt_const.mul (hm j)).add (continuousAt_const.mul (hgu' j))
    have hN' : ∀ j, ContinuousAt (fun r => Real.sqrt (β₂ * (S r).N j ^ 2 + (1 - β₂) * gu r j ^ 2)) r₀ :=
      fun j => ((continuousAt_const.mul ((hN j).pow 2)).add (continuousAt_const.mul ((hgu' j).pow 2))).sqrt
    have hmv' : ContinuousAt (fun r => β₁ * (S r).mv + (1 - β₁) * gv r) r₀ :=
      (continuousAt_const.mul hmv).add (continuousAt_const.mul hgv')
    have hNv' : ContinuousAt (fun r => Real.sqrt (β₂ * (S r).Nv ^ 2 + (1 - β₂) * gv r ^ 2)) r₀ :=
      ((continuousAt_const.mul (hNv.pow 2)).add (continuousAt_const.mul (hgv'.pow 2))).sqrt
    have hden : ∀ x : ℝ, 0 ≤ x → x / Real.sqrt (1 - β₂ ^ (t + 1)) + ε ≠ 0 := fun x hx =>
      (add_pos_of_nonneg_of_pos (div_nonneg hx (Real.sqrt_nonneg _)) hε).ne'
    refine ⟨fun j => (hu' j).sub (continuousAt_const.mul (ContinuousAt.div ((hm' j).div_const _)
      ((hN' j).div_const _ |>.add continuousAt_const) (hden _ (Real.sqrt_nonneg _)))), hm', hN',
      hv.sub (continuousAt_const.mul (ContinuousAt.div (hmv'.div_const _)
        ((hNv'.div_const _).add continuousAt_const) (hden _ (Real.sqrt_nonneg _)))), hmv', hNv'⟩

end TensorEngine.Programs.Training
