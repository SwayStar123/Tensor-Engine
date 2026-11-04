/- The actual correction and Gaussian hat as common scalar functions of a CDC history. -/
import TensorEngine.Proofs.Blocks.CDCScalarDirection
import TensorEngine.Proofs.Blocks.CDCZdotCov

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

/-- The actual correction, using the proved common coefficient at canonical output channel zero. -/
def dotTest {K : ℕ} (k : Fin K) (r : Fin K → ℝ) : ℝ :=
  ∑ t : Fin k, if cls S.mat S.tr t = oppClass S.mat S.tr k then
    directionCoeff S k ⟨0, S.hD⟩ t * scalarDirection S K t r else 0

lemma dotTest_pl (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) : PLx (dotTest S k) := by
  unfold dotTest
  apply PLx.sum
  intro t _
  split_ifs
  · exact (scalarDirection_pl S hPL hMF K t).const_mul _
  · exact PLx.const 0

/-- Every active output channel uses the same scalar correction function. -/
theorem blockDot_eq_dotTest (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) (a : Fin D) (ha : a.val < S.blocks.outD k)
    (ξ : Fin (K * (D * D)) → ℝ) :
    blockDot S k a ξ = dotTest S k (S.history (S.outputClass k) (blockZ S.blocks K ξ) a) := by
  rw [blockDot_eq_directions S hPL hMF k a ha]
  unfold dotTest
  refine Finset.sum_congr rfl fun t _ => ?_
  split_ifs with hop
  · have hz : (0 : ℕ) < S.blocks.outD k := by
      rw [outD_eq_size_outputClass]
      exact S.size_pos _
    have hzt : (0 : ℕ) < S.blocks.outD t := by
      rw [outD_eq_size_outputClass]
      exact S.size_pos _
    have hat : a.val < S.blocks.inD t := by
      rw [(dims_of_opp S hop).2]
      exact ha
    rw [directionCoeff_output_eq S hPL hMF k t a ⟨0, S.hD⟩ ha hz hop,
      embeddedDirection_eq_scalar S hPL hMF t.isLt k.isLt
        ((Programs.cls_eq_opp_iff S.mat S.tr).mp hop).1.symm
        ⟨0, S.hD⟩ a hzt hat ξ, inputClass_of_opp S hop]
  · rfl

/-- Recover the assembled Gaussian hat from its scalar class history. -/
def hatTest {K : ℕ} (k : Fin K) (r : Fin K → ℝ) : ℝ := r k - dotTest S k r

lemma hatTest_pl (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) : PLx (hatTest S k) := by
  change PLx (fun r => r k - dotTest S k r)
  simpa only [neg_one_mul, sub_eq_add_neg] using
    (PLx.coord k).add ((dotTest_pl S hPL hMF k).const_mul (-1))

theorem blockHat_eq_hatTest (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) (a : Fin D) (ha : a.val < S.blocks.outD k)
    (ξ : Fin (K * (D * D)) → ℝ) :
    blockHat S k a ξ = hatTest S k (S.history (S.outputClass k) (blockZ S.blocks K ξ) a) := by
  have hz := blockZ_eq_hat_add_dot S hPL k a ξ
  rw [blockDot_eq_dotTest S hPL hMF k a ha ξ] at hz
  unfold hatTest
  simp only [Spec.history, ite_true]
  linarith

/-- The hat/input covariance is exactly a scalar CDC expectation. -/
theorem integral_blockHat_actualInput (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (t k : Fin K) (b : Fin D)
    (hb : b.val < S.blocks.inD k) (hclass : S.outputClass t = S.inputClass k) :
    (∫ ξ, blockHat S t b ξ * actualInput S k b ξ ∂stdPi (K * (D * D))) =
      classLimit S K (S.inputClass k)
        (fun r => hatTest S t r * inputTest S k k.isLt.le r) := by
  have hbsize : b.val < S.size (S.inputClass k) := by
    rwa [inD_eq_size_inputClass] at hb
  have hbt : b.val < S.blocks.outD t := by
    rw [outD_eq_size_outputClass, hclass]
    exact hbsize
  have hp := (hatTest_pl S hPL hMF t).mul (inputTest_pl S hPL hMF k k.isLt.le)
  rw [classLimit_of_channel hPL hMF K (S.inputClass k) ⟨b.val, hbsize⟩ _ hp]
  have hbcast : Fin.castLE (S.size_le (S.inputClass k))
      (⟨b.val, hbsize⟩ : Fin (S.size (S.inputClass k))) = b := Fin.ext rfl
  simp only [blockLimit, channelTest, hbcast]
  apply integral_congr_ae
  filter_upwards [] with ξ
  rw [blockHat_eq_hatTest S hPL hMF t b hbt ξ, hclass]
  rfl

/-- Hat/input covariance is independent of the chosen active CDC channel, derived from the
    common actual scalar correction and the proved channel marginal law. -/
theorem integral_blockHat_actualInput_channel_eq (hPL : BlockPL S.blocks)
    (hMF : BlockMomentFree S.blocks) {K : ℕ} (t k : Fin K) (b b' : Fin D)
    (hb : b.val < S.blocks.inD k) (hb' : b'.val < S.blocks.inD k)
    (hclass : S.outputClass t = S.inputClass k) :
    (∫ ξ, blockHat S t b ξ * actualInput S k b ξ ∂stdPi (K * (D * D))) =
      ∫ ξ, blockHat S t b' ξ * actualInput S k b' ξ ∂stdPi (K * (D * D)) := by
  rw [integral_blockHat_actualInput S hPL hMF t k b hb hclass,
    integral_blockHat_actualInput S hPL hMF t k b' hb' hclass]

#print axioms blockDot_eq_dotTest
#print axioms blockHat_eq_hatTest
#print axioms integral_blockHat_actualInput
#print axioms integral_blockHat_actualInput_channel_eq

end TensorEngine.Blocks.CDC
