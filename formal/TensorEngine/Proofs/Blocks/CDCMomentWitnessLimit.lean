/- A genuine empirical-moment feedback program with an explicitly computed NETSOR+ limit. -/
import TensorEngine.Proofs.Blocks.CDCMasterFrozen
import TensorEngine.Proofs.Blocks.CDCMomentWitness

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks.CDC.MomentWitness

open Programs Programs.GenX

abbrev frozenSpec : CDC.Spec Bool 2 := frozen spec 3

lemma frozen_regular : BlockPL frozenSpec.blocks := frozen_blockPL spec jointPL_phi jointPL_psi 3
lemma frozen_free : BlockMomentFree frozenSpec.blocks := momentFree_blocks (frozen_momentFree spec 3)

lemma frozen_no_opp (t k : ℕ) :
    cls frozenSpec.mat frozenSpec.tr t ≠ oppClass frozenSpec.mat frozenSpec.tr k := by
  intro h
  have ht := ((Programs.cls_eq_opp_iff frozenSpec.mat frozenSpec.tr).mp h).2
  simp [frozenSpec, frozen, spec] at ht

lemma frozen_dot_zero (k : Fin 3) (a : Fin 2) (ξ : Fin (3 * (2 * 2)) → ℝ) :
    blockDot frozenSpec k a ξ = 0 := by
  unfold blockDot
  apply sum_eq_zero
  intro b _
  rw [squareDot_reindex]
  apply sum_eq_zero
  intro t _
  exact ite_eq_right (frozen_no_opp t k)

lemma frozen_row_hat (k : Fin 3) (a : Fin 2) (ξ : Fin (3 * (2 * 2)) → ℝ) :
    blockZ frozenSpec.blocks 3 ξ k a = blockHat frozenSpec k a ξ := by
  rw [blockZ_eq_hat_add_dot frozenSpec frozen_regular, frozen_dot_zero, add_zero]

lemma frozen_class_const (c : Bool) (r : ℝ) :
    classLimit frozenSpec 3 c (fun _ => r) = r := by
  rw [classLimit_of_channel frozen_regular frozen_free 3 c
    ⟨0, frozenSpec.size_pos c⟩ _ (PLx.const r)]
  simp [blockLimit, channelTest]

lemma frozen_class_const_mul (c : Bool) (f : (Fin 3 → ℝ) → ℝ) (hf : PLx f) (r : ℝ) :
    classLimit frozenSpec 3 c (fun x => r * f x) = r * classLimit frozenSpec 3 c f := by
  rw [classLimit_of_channel frozen_regular frozen_free 3 c
    ⟨0, frozenSpec.size_pos c⟩ _ (hf.const_mul r),
    classLimit_of_channel frozen_regular frozen_free 3 c
      ⟨0, frozenSpec.size_pos c⟩ _ hf]
  exact integral_const_mul r _

lemma frozen_energy_cov (k : Fin 3) :
    classLimit frozenSpec 3 (frozenSpec.outputClass k) (fun r => r k ^ 2) =
      inputCov frozenSpec k k k.isLt.le k.isLt.le := by
  have hpl : PLx (fun r : Fin 3 → ℝ => r k ^ 2) := by
    simpa only [pow_two] using (PLx.coord k).mul (PLx.coord k)
  have hz : (0 : ℕ) < frozenSpec.blocks.outD k := cdc_outD_pos frozenSpec k
  rw [classLimit_of_channel frozen_regular frozen_free 3 (frozenSpec.outputClass k)
    ⟨0, frozenSpec.size_pos _⟩ _ hpl]
  have hcast : Fin.castLE (frozenSpec.size_le (frozenSpec.outputClass k))
      (⟨0, frozenSpec.size_pos _⟩ : Fin (frozenSpec.size (frozenSpec.outputClass k))) = (0 : Fin 2) :=
    Fin.ext rfl
  simp only [blockLimit, channelTest, hcast, Spec.history, ite_true]
  simp_rw [frozen_row_hat, pow_two]
  exact blockHat_kernel_forward frozenSpec frozen_regular frozen_free k k 0 hz hz rfl rfl rfl

lemma frozen_first_energy : classLimit frozenSpec 3 true (fun r => r 0 ^ 2) = 1 := by
  have hh := frozen_energy_cov (0 : Fin 3)
  change classLimit frozenSpec 3 true (fun r => r 0 ^ 2) = _ at hh
  rw [hh]
  unfold inputCov
  change classLimit frozenSpec 3 false (fun _ => (1 * 1) * (1 * 1)) = 1
  norm_num only [one_mul]
  exact frozen_class_const false 1

lemma frozen_second_energy : classLimit frozenSpec 3 true (fun r => r 1 ^ 2) = 1 := by
  have hh := frozen_energy_cov (1 : Fin 3)
  change classLimit frozenSpec 3 true (fun r => r 1 ^ 2) = _ at hh
  rw [hh]
  unfold inputCov
  change classLimit frozenSpec 3 false (fun _ => (1 * 1) * (1 * 1)) = 1
  norm_num only [one_mul]
  exact frozen_class_const false 1

/-- The feedback is frozen at the derived hidden mean-square, which equals one. -/
theorem limit_feedback : limitMoment spec 3 1 = 1 := by
  have h := limitMoment_eq_classLimit spec regular (K := 3) (k := 1) (by decide)
  have hf : (fun r : Fin 3 → ℝ => spec.ψ 1 (fun t => limitMoment spec 3 t)
      (fun t => r (Fin.castLE (by decide : 1 ≤ 3) t))) = fun r => r 0 ^ 2 := by
    funext r
    simp [spec, rd]
  rw [hf] at h
  change limitMoment spec 3 1 = classLimit spec 3 true (fun r => r 0 ^ 2) at h
  rw [h, ← classLimit_frozen spec 3 true]
  exact frozen_first_energy

lemma frozen_final_input (r : Fin 3 → ℝ) :
    inputTest frozenSpec 2 (by decide : 2 ≤ 3) r = 2 * r 1 := by
  change 1 * ((1 + limitMoment spec 3 1) * r 1) = 2 * r 1
  rw [limit_feedback]
  ring

/-- The actual feedback multiplies the limiting final input by two, so its output energy is four. -/
theorem limit_energy : classLimit spec 3 false (fun r => r 2 ^ 2) = 4 := by
  rw [← classLimit_frozen spec 3 false]
  have hh := frozen_energy_cov (2 : Fin 3)
  change classLimit frozenSpec 3 false (fun r => r 2 ^ 2) = _ at hh
  rw [hh]
  unfold inputCov
  change classLimit frozenSpec 3 true (fun r =>
    inputTest frozenSpec 2 (by decide : 2 ≤ 3) r * inputTest frozenSpec 2 (by decide : 2 ≤ 3) r) = 4
  simp_rw [frozen_final_input]
  have he : (fun r : Fin 3 → ℝ => (2 * r 1) * (2 * r 1)) = fun r => 4 * (r 1 ^ 2) := by
    funext r
    ring
  have hp : PLx (fun r : Fin 3 → ℝ => r 1 ^ 2) := by
    simpa only [pow_two] using (PLx.coord (1 : Fin 3)).mul (PLx.coord 1)
  rw [he, frozen_class_const_mul true _ hp, frozen_second_energy]
  norm_num

/-- The limiting output is centered; together with energy four it is nonconstant. -/
theorem limit_mean : classLimit spec 3 false (fun r => r 2) = 0 := by
  rw [← classLimit_frozen spec 3 false,
    classLimit_of_channel frozen_regular frozen_free 3 false ⟨0, by decide⟩ _ (PLx.coord 2)]
  change (∫ ξ, blockZ frozenSpec.blocks 3 ξ (2 : Fin 3) (0 : Fin 2)
    ∂stdPi (3 * (2 * 2))) = 0
  simp_rw [frozen_row_hat]
  exact integral_blockHat frozenSpec 2 0

/-- The nonzero energy limit follows from NETSOR+ for the original, non-moment-free program,
    with its original rank stability discharged from three independent matrices. -/
theorem plus_master_energy :
    CvP (fun m => (denseLaw spec.blocks m).map (classRows spec m 3 false))
      (fun m x => (∑ q : Fin (m * spec.size false), x q 2 ^ 2) / (m * spec.size false : ℕ)) 4 := by
  have hf : PLx (fun r : Fin 3 → ℝ => r 2 ^ 2) := by
    simpa only [pow_two] using (PLx.coord (2 : Fin 3)).mul (PLx.coord 2)
  have h := netsor_plus_master_vardim_commensurate spec jointPL_phi jointPL_psi 3
    rankStable false (fun r => r 2 ^ 2) hf
  rw [← classLimit_eq_frozen_canonical spec jointPL_phi jointPL_psi 3 false _ hf, limit_energy] at h
  exact h

#print axioms limit_feedback
#print axioms limit_energy
#print axioms limit_mean
#print axioms plus_master_energy

end TensorEngine.Blocks.CDC.MomentWitness
