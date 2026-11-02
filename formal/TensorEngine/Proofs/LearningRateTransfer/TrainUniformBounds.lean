/- Simultaneous probabilistic moment and tail bounds for actual executed training states. -/
import TensorEngine.Proofs.LearningRateTransfer.EquicontinuityAlgebra
import TensorEngine.Proofs.LearningRateTransfer.EquicontinuityEnvelope
import TensorEngine.Proofs.LearningRateTransfer.InitUI
import TensorEngine.Proofs.LearningRateTransfer.TrainBounds

open MeasureTheory Filter Topology Set Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer.TrainBounds

open Programs Programs.GenX Programs.Stab LearningRateTransferOneStep

theorem uniformMsBound_of_initialGood {T : ℕ} {I : Set ℝ}
    {F : ∀ n, (Idx (tK T + 1) n → ℝ) → ℝ → Fin n → ℝ} {B : ℝ} (hB : 0 ≤ B)
    (hF : ∀ n, 0 < n → ∀ Ws, initialGood Ws → ∀ η ∈ I, ms (F n Ws η) ≤ B) :
    UniformMsBound I F := by
  refine ⟨B, hB, tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (initialGood_bad_limit T) (Eventually.of_forall fun _ => zero_le) ?_⟩
  filter_upwards [eventually_ge_atTop 1] with n hn
  apply measure_mono
  rintro Ws ⟨η, hη, hbad⟩ hgood
  exact (not_lt_of_ge (hF n (by omega) Ws hgood η hη)) hbad

section Train

variable {act dact dl : ℝ → ℝ} {κ b : ℝ}
    (hκ : 0 ≤ κ) (hab : ∀ x, |act x| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ)
    (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|) (hl0 : |dl 0| ≤ κ)
    (T t : ℕ) {I : Set ℝ} (hI : ∀ η ∈ I, |η| ≤ b)

include hκ hab hdb hl hl0 hI in
theorem tState_readout_uniformMsBound :
    UniformMsBound I (fun n (Ws : Idx (tK T + 1) n → ℝ) η =>
      (tState act dact dl η T Ws t).2.2) := by
  apply uniformMsBound_of_initialGood (vBound_nonneg κ b t)
  intro n hn Ws hg η hη
  exact (tState_bounds hκ hab hdb hl hl0 hn Ws hg.1 hg.2 (hI η hη) t).2.1

include hκ hab hdb hl hl0 hI in
theorem tState_delta2_uniformMsBound :
    UniformMsBound I (fun n (Ws : Idx (tK T + 1) n → ℝ) η =>
      netDelta2 act dact dl (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1
        (tState act dact dl η T Ws t).2.2 ![1, 0]) := by
  apply uniformMsBound_of_initialGood (B := dBound κ b t ^ 2 * κ ^ 2 * vBound κ b t)
    (mul_nonneg (mul_nonneg (sq_nonneg _) (sq_nonneg _)) (vBound_nonneg κ b t))
  intro n hn Ws hg η hη
  exact tState_delta2_ms hκ hab hdb hl hl0 hn Ws hg.1 hg.2 (hI η hη) t

include hκ hab hdb hl hl0 hI in
theorem tState_output_uniformMsBound :
    UniformMsBound I (fun n (Ws : Idx (tK T + 1) n → ℝ) η _ =>
      netOut act (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1
        (tState act dact dl η T Ws t).2.2 ![1, 0]) := by
  apply uniformMsBound_of_initialGood (sq_nonneg (κ * Real.sqrt (vBound κ b t)))
  intro n hn Ws hg η hη
  exact ms_le_const hn (fun _ => tState_output_bound hκ hab hdb hl hl0 hn Ws hg.1 hg.2 (hI η hη) t)

include hκ hab hdb hl hl0 hI in
theorem tState_derivative_uniformMsBound :
    UniformMsBound I (fun n (Ws : Idx (tK T + 1) n → ℝ) η _ =>
      dl (netOut act (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1
        (tState act dact dl η T Ws t).2.2 ![1, 0])) := by
  apply uniformMsBound_of_initialGood (sq_nonneg (dBound κ b t))
  intro n hn Ws hg η hη
  exact ms_le_const hn (fun _ => tState_derivative_bound hκ hab hdb hl hl0 hn Ws hg.1 hg.2 (hI η hη) t)

include hκ hab hdb hl hl0 hI in
theorem tState_readout_uniformEmpUI (hb : 0 ≤ b) :
    UniformEmpUI I (fun n (Ws : Idx (tK T + 1) n → ℝ) η =>
      (tState act dact dl η T Ws t).2.2) := by
  apply UniformEmpUI.of_abs_le_on_event (V := fun n Ws => initialV Ws)
    (E := fun n => {Ws : Idx (tK T + 1) n → ℝ | ¬ initialGood Ws})
    (cBound_nonneg hκ hb t) (gaussianColumn_empUI ⟨2, by unfold tK bsz; omega⟩)
    (initialGood_bad_limit T)
  intro n Ws hg η hη i
  have hn : 0 < n := Nat.zero_lt_of_lt i.isLt
  have hgood : initialGood Ws := by simpa only [Set.mem_ofPred_eq, not_not] using hg
  exact (tState_bounds hκ hab hdb hl hl0 hn Ws hgood.1 hgood.2 (hI η hη) t).2.2 i

end Train

end TensorEngine.LearningRateTransfer.TrainBounds

#print axioms TensorEngine.LearningRateTransfer.TrainBounds.tState_readout_uniformMsBound
#print axioms TensorEngine.LearningRateTransfer.TrainBounds.tState_delta2_uniformMsBound
#print axioms TensorEngine.LearningRateTransfer.TrainBounds.tState_output_uniformMsBound
#print axioms TensorEngine.LearningRateTransfer.TrainBounds.tState_derivative_uniformMsBound
#print axioms TensorEngine.LearningRateTransfer.TrainBounds.tState_readout_uniformEmpUI
