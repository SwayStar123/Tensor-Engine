/- The nonlinear forward energy of the same CDC MLP, computed from its Gaussian kernel and
   proved by the identified VarDim master theorem. No separate block-program convergence is used. -/
import TensorEngine.Proofs.Core.MomentActs
import TensorEngine.Proofs.Blocks.CDCBackprop
import TensorEngine.Proofs.ElementwiseBasic

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks.CDC.Backprop

open Programs Programs.GenX

variable (d : ℕ) (hd : 0 < d)

lemma hidden_dot_zero (a : Fin d) (ξ : Fin (3 * (d * d)) → ℝ) :
    blockDot (spec d hd) (0 : Fin 3) a ξ = 0 := by
  have ha : a.val < (spec d hd).blocks.outD 0 := by simp [Blocks.Spec.outD]
  rw [blockDot_eq_directions (spec d hd) (regular d hd) (blockMomentFree d hd) _ a ha]
  simp

lemma hidden_is_hat (a : Fin d) (ξ : Fin (3 * (d * d)) → ℝ) :
    blockZ (spec d hd).blocks 3 ξ 0 a = blockHat (spec d hd) (0 : Fin 3) a ξ := by
  rw [blockZ_eq_hat_add_dot (spec d hd) (regular d hd), hidden_dot_zero, add_zero]

lemma hidden_inputCov : inputCov (spec d hd) 0 0 (by omega : 0 ≤ 3) (by omega : 0 ≤ 3) = 1 := by
  unfold inputCov
  have he : (fun r : Fin 3 → ℝ => inputTest (spec d hd) 0 (by omega) r *
      inputTest (spec d hd) 0 (by omega) r) = fun _ => 1 := by
    funext r
    simp [inputTest]
  rw [he, classLimit_of_channel (regular d hd) (blockMomentFree d hd) 3 _
    ⟨0, (spec d hd).size_pos _⟩ _ (PLx.const 1)]
  simp [blockLimit, channelTest]

lemma hidden_hat_energy (a : Fin d) :
    (∫ ξ, blockHat (spec d hd) (0 : Fin 3) a ξ ^ 2 ∂stdPi (3 * (d * d))) = 1 := by
  have ha : a.val < (spec d hd).blocks.outD 0 := by simp [Blocks.Spec.outD]
  have h := blockHat_kernel_forward (spec d hd) (regular d hd) (blockMomentFree d hd)
    (0 : Fin 3) (0 : Fin 3) a ha ha rfl (by simp) (by simp)
  calc
    _ = inputCov (spec d hd) 0 0 (by omega : 0 ≤ 3) (by omega : 0 ≤ 3) := by
      simpa [spec, pow_two] using h
    _ = 1 := hidden_inputCov d hd

lemma hidden_hat_gaussian (a : Fin d) :
    HasGaussianLaw (blockHat (spec d hd) (0 : Fin 3) a) (stdPi (3 * (d * d))) :=
  (hasGaussianLaw_blockHat (spec d hd) 3).eval
    (X := fun (q : Fin 3 × Fin d) ξ => blockHat (spec d hd) q.1 q.2 ξ) (0, a)

/-- Each hidden preactivation has the standard Gaussian law in the actual CDC limit. -/
theorem hidden_gaussian_law (a : Fin d) :
    (stdPi (3 * (d * d))).map (fun ξ => blockZ (spec d hd).blocks 3 ξ 0 a) = gaussianReal 0 1 := by
  simp_rw [hidden_is_hat]
  have hg := hidden_hat_gaussian d hd a
  have hv : Var[blockHat (spec d hd) (0 : Fin 3) a; stdPi (3 * (d * d))] = 1 := by
    rw [variance_of_integral_eq_zero hg.memLp_two.aemeasurable (integral_blockHat _ _ _)]
    exact hidden_hat_energy d hd a
  rw [hg.map_eq_gaussianReal, integral_blockHat, hv]
  norm_num

lemma hidden_relu_energy (a : Fin d) :
    (∫ ξ, Ops.relu (blockZ (spec d hd).blocks 3 ξ 0 a) ^ 2 ∂stdPi (3 * (d * d))) = 1 / 2 := by
  have hg := hidden_hat_gaussian d hd a
  have hm : AEMeasurable (fun ξ => blockZ (spec d hd).blocks 3 ξ 0 a) (stdPi (3 * (d * d))) := by
    simpa only [hidden_is_hat] using hg.memLp_two.aemeasurable
  have hi := integral_map (μ := stdPi (3 * (d * d)))
    (φ := fun ξ => blockZ (spec d hd).blocks 3 ξ 0 a) (f := fun z : ℝ => Ops.relu z ^ 2)
    hm (measurable_relu.pow_const 2).aestronglyMeasurable
  rw [hidden_gaussian_law] at hi
  exact hi.symm.trans (by simpa using Core.Moment.relu_second 1)

lemma relu_zero_pl : PLx (fun r : Fin 3 → ℝ => Ops.relu (r 0)) := by
  refine ⟨1, 0, ?_⟩
  intro u v
  simp only [pow_zero, mul_one, one_mul, Ops.relu_real]
  exact (abs_max_sub_max_le_abs (u 0) (v 0) 0).trans (by
    simpa only [Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (u - v) (0 : Fin 3))

lemma forward_inputCov : inputCov (spec d hd) 1 1 (by omega : 1 ≤ 3) (by omega : 1 ≤ 3) = 1 / 2 := by
  unfold inputCov
  have he : (fun r : Fin 3 → ℝ => inputTest (spec d hd) 1 (by omega) r *
      inputTest (spec d hd) 1 (by omega) r) = fun r => Ops.relu (r 0) ^ 2 := by
    funext r
    simp [inputTest, CDC.Spec.outputClass, CDC.Spec.inputClass, pow_two]
  have hp : PLx (fun r : Fin 3 → ℝ => Ops.relu (r 0) ^ 2) := by
    simpa only [pow_two] using relu_zero_pl.mul relu_zero_pl
  rw [he]
  change classLimit (spec d hd) 3 true (fun r => Ops.relu (r 0) ^ 2) = _
  rw [classLimit_of_channel (regular d hd) (blockMomentFree d hd) 3 true ⟨0, hd⟩ _ hp]
  change (∫ ξ, Ops.relu (blockZ (spec d hd).blocks 3 ξ 0 ⟨0, hd⟩) ^ 2 ∂stdPi _) = _
  exact hidden_relu_energy d hd _

lemma forward_dot_zero (ξ : Fin (3 * (d * d)) → ℝ) :
    blockDot (spec d hd) (1 : Fin 3) ⟨0, hd⟩ ξ = 0 := by
  have ha : (0 : ℕ) < (spec d hd).blocks.outD 1 := by simp [Blocks.Spec.outD]
  rw [blockDot_eq_directions (spec d hd) (regular d hd) (blockMomentFree d hd) _ _ ha]
  apply sum_eq_zero
  intro t _
  have ht : t.val = 0 := by have := t.isLt; change t.val < 1 at this; omega
  have hc : ¬cls (spec d hd).mat (spec d hd).tr t =
      oppClass (spec d hd).mat (spec d hd).tr (1 : Fin 3) := by
    intro h
    have hm := ((Programs.cls_eq_opp_iff (spec d hd).mat (spec d hd).tr).mp h).1
    norm_num [ht] at hm
  rw [ite_eq_right hc]

lemma forward_is_hat (ξ : Fin (3 * (d * d)) → ℝ) :
    blockZ (spec d hd).blocks 3 ξ 1 ⟨0, hd⟩ = blockHat (spec d hd) (1 : Fin 3) ⟨0, hd⟩ ξ := by
  rw [blockZ_eq_hat_add_dot (spec d hd) (regular d hd), forward_dot_zero, add_zero]

/-- Direct Gaussian-kernel calculation of the nonlinear MLP output energy. -/
theorem forward_energy :
    (∫ ξ, blockZ (spec d hd).blocks 3 ξ 1 ⟨0, hd⟩ ^ 2 ∂stdPi (3 * (d * d))) = 1 / 2 := by
  simp_rw [forward_is_hat, pow_two]
  have ha : (0 : ℕ) < (spec d hd).blocks.outD 1 := by simp [Blocks.Spec.outD]
  have h := blockHat_kernel_forward (spec d hd) (regular d hd) (blockMomentFree d hd)
    (1 : Fin 3) (1 : Fin 3) ⟨0, hd⟩ ha ha rfl (by simp) (by simp)
  calc
    _ = inputCov (spec d hd) 1 1 (by omega : 1 ≤ 3) (by omega : 1 ≤ 3) := h
    _ = 1 / 2 := forward_inputCov d hd

lemma forward_square_pl : PLx (fun r : Fin 3 → ℝ => r 1 ^ 2) := by
  simpa only [pow_two] using (PLx.coord (1 : Fin 3)).mul (PLx.coord (1 : Fin 3))

lemma classLimit_forward : classLimit (spec d hd) 3 false (fun r => r 1 ^ 2) = 1 / 2 := by
  rw [classLimit_of_channel (regular d hd) (blockMomentFree d hd) 3 false ⟨0, by simp⟩ _ forward_square_pl]
  change (∫ ξ, blockZ (spec d hd).blocks 3 ξ 1 ⟨0, hd⟩ ^ 2 ∂stdPi _) = _
  exact forward_energy d hd

theorem master_forward :
    CvP (fun m => (denseLaw (spec d hd).blocks m).map (classRows (spec d hd) m 3 false))
      (fun m x => (∑ q : Fin (m * (spec d hd).size false), x q 1 ^ 2) /
        (m * (spec d hd).size false : ℕ)) (1 / 2 : ℝ) := by
  have h := netsor_master_vardim_commensurate (spec d hd) (jointPL d hd).1 (jointPL d hd).2
    (momentFree d hd) 3 false (fun r => r 1 ^ 2) forward_square_pl
  have hlim := (classLimit_eq_canonical (spec d hd) (regular d hd) (blockMomentFree d hd)
    3 false (fun r => r 1 ^ 2) forward_square_pl).symm.trans (classLimit_forward d hd)
  exact h.congr_lim hlim

lemma executed_forward_full (m : ℕ) (W : DIdx (spec d hd).blocks m → ℝ) (j : Fin m) :
    bvars (spec d hd).blocks m W 3 j 1 ⟨0, hd⟩ =
      forward d hd m W (finProdFinEquiv (j, (0 : Fin 1))) := by
  change bvars (spec d hd).blocks m W 2 j 1 ⟨0, hd⟩ = _
  exact executed_forward d hd m W j

/-- The executed nonlinear forward output has energy one half by the VarDim master theorem. -/
theorem master_forward_executed : CvP (fun m => denseLaw (spec d hd).blocks m)
    (fun m W => Ops.meanSquare (m * 1) (forward d hd m W)) (1 / 2 : ℝ) := by
  have h := CvP.transport (fun m => measurable_classRows (regular d hd) m 3 false)
    (fun _ => rfl) (master_forward d hd)
  apply CvP.congr _ h
  intro m W
  rw [Ops.meanSquare_eq]
  congr 1
  apply sum_congr rfl
  intro q _
  obtain ⟨⟨j, a⟩, rfl⟩ := finProdFinEquiv.surjective q
  have ha : a = (⟨0, by simp⟩ : Fin ((spec d hd).size false)) := by
    apply Fin.ext
    change a.val = 0
    have hlt : a.val < 1 := a.isLt
    omega
  subst a
  simp only [classRows, flatHistory, CDC.Spec.history, Equiv.symm_apply_apply]
  change bvars (spec d hd).blocks m W 3 j 1 ⟨0, hd⟩ ^ 2 = _
  rw [executed_forward_full]
  rfl

#print axioms hidden_gaussian_law
#print axioms forward_energy
#print axioms master_forward_executed

end TensorEngine.Blocks.CDC.Backprop
