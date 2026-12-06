import TensorEngine.Proofs.Coefficients.ActSups
import TensorEngine.Proofs.LearningRateTransfer.Regular

namespace TensorEngine.LearningRateTransfer

open Coefficients Ops Programs.GenX

/-- The executed backward maps are derivatives and satisfy the corresponding transfer hypotheses. -/
theorem lr_transfer_activations :
    (UniformRegular (fun x : ℝ => Ops.tanhAct x) (fun x : ℝ => Ops.tanhVjp 1 x) ∧
      ∀ x : ℝ, HasDerivAt (fun x : ℝ => Ops.tanhAct x) ((fun x : ℝ => Ops.tanhVjp 1 x) x) x) ∧
    (UniformRegular (fun x : ℝ => Ops.sigmoid x) (fun x : ℝ => Ops.sigmoidVjp 1 x) ∧
      ∀ x : ℝ, HasDerivAt (fun x : ℝ => Ops.sigmoid x) ((fun x : ℝ => Ops.sigmoidVjp 1 x) x) x) ∧
    (UniformRegular (fun x : ℝ => Ops.Scalar.sin x) (fun x : ℝ => Ops.sinVjp 1 x) ∧
      ∀ x : ℝ, HasDerivAt (fun x : ℝ => Ops.Scalar.sin x) ((fun x : ℝ => Ops.sinVjp 1 x) x) x) ∧
    (LimitRegular (fun x : ℝ => Ops.silu x) (fun x : ℝ => Ops.siluVjp 1 x) ∧
      ∀ x : ℝ, HasDerivAt (fun x : ℝ => Ops.silu x) ((fun x : ℝ => Ops.siluVjp 1 x) x) x) ∧
    (LimitRegular (fun x : ℝ => Ops.gelu x) (fun x : ℝ => Ops.geluVjp 1 x) ∧
      ∀ x : ℝ, HasDerivAt (fun x : ℝ => Ops.gelu x) ((fun x : ℝ => Ops.geluVjp 1 x) x) x) ∧
    (LimitRegular (fun x : ℝ => x) (fun _ : ℝ => (1 : ℝ)) ∧
      ∀ x : ℝ, HasDerivAt (fun x : ℝ => x) ((fun _ : ℝ => (1 : ℝ)) x) x) ∧
    ∀ y : ℝ, Programs.GenX.Lip (fun f : ℝ => f - y) := by
  obtain ⟨ht, htd, htl⟩ := tanh_sups
  obtain ⟨hs, hsd, hsl⟩ := sigmoid_sups
  obtain ⟨hw, hwd, hwl⟩ := silu_sups
  obtain ⟨hg, hgd, hgl⟩ := gelu_sups
  refine ⟨⟨⟨⟨lip_tanh, ⟨4 / 5, by norm_num, htl⟩, ⟨1, htd⟩⟩,
      ⟨1, fun x => (Real.abs_tanh_lt_one x).le⟩⟩, ht⟩,
    ⟨⟨⟨⟨1 / 4, by norm_num, lip_of_deriv hs hsd⟩, ⟨1 / 10, by norm_num, hsl⟩, ⟨1 / 4, hsd⟩⟩,
      ⟨1, ?_⟩⟩, hs⟩, ?_,
    ⟨⟨⟨3 / 2, by norm_num, silu_lipschitz⟩, ⟨1 / 2, by norm_num, hwl⟩, ⟨5 / 4, hwd⟩⟩, hw⟩,
    ⟨⟨⟨5 / 4, by norm_num, Gelu.gelu_lipschitz⟩, ⟨4 / 5, by norm_num, hgl⟩, ⟨5 / 4, hgd⟩⟩, hg⟩,
    ⟨⟨⟨1, zero_le_one, by simp⟩, ⟨0, le_rfl, by simp⟩, ⟨1, by simp⟩⟩, hasDerivAt_id'⟩, lip_sub⟩
  · intro x
    rw [sigmoid_real, abs_of_nonneg (Real.sigmoid_pos x).le]
    exact (Real.sigmoid_lt_one x).le
  · simp only [sin_real, sinVjp_real, one_mul]
    exact ⟨⟨⟨⟨1, zero_le_one, fun x z => by simpa using Real.abs_sin_sub_sin_le x z⟩,
      ⟨1, zero_le_one, fun x z => by simpa using Real.abs_cos_sub_cos_le x z⟩,
      ⟨1, Real.abs_cos_le_one⟩⟩, ⟨1, Real.abs_sin_le_one⟩⟩, Real.hasDerivAt_sin⟩

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.lr_transfer_activations
