/- Rectangular-class Ż: the transposed witness. `rtSpec` (W forward on the constant 1, then transposed on that output)
   is `rzSpec` with the orientations swapped, and the instance of `TwoUse.const_witness` (`RectZdot/Witness.lean`) with
   κ = inD / dI w = dO / dI ≠ 1 (for dO ≠ dI), the factor of `rect_zdot_gain` that the transposed-first witnesses
   (κ = 1) do not exercise: the Ż term of every channel and the class coefficient are dO / dI, the class pivot is 1,
   the gain holds with equality, and the transposed output summed over its dI channels has limit dO (gradient
   independence predicts 0). -/
import TensorEngine.Proofs.Blocks.RectZdot.Witness

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX

/-- `rzP` with the orientations swapped: W ((m dO) × (m dI)) forward on the constant 1 (vector 0, dO channels), then
    transposed on vector 0 (vector 1 = Wᵀ W 1 / (m dI), dI channels). -/
def rtP : CSpec := { rzP with tr := fun k => decide (k = 1) }

/-- The witness as a block program (block size bound dO + dI). -/
abbrev rtSpec (dO dI : ℕ) (hO : 0 < dO) : Spec (dO + dI) :=
  toBlock rtP (rzD dO dI) (by omega) (rzD_le dO dI)

section Rt

variable (dO dI : ℕ) (hO : 0 < dO)

lemma rt_blockPL : BlockPL (rtSpec dO dI hO) := toBlock_blockPL rtP _ _ _ rzP_lip

/-- The witness is the two-use program on the constant channel profile 1. -/
lemma rt_twoUse : TwoUse (rtSpec dO dI hO) (fun _ => 1) where
  mat k := rfl
  tr1 := rfl
  σ0 := rfl
  σ1 := rfl
  Φ0 m u b := by simp [rtP, rzP]
  Φ1 m u b := by simp [rtP, rzP, CSpec.outC, CSpec.inC]
  nonneg b := zero_le_one

/-- **The transposed witness** (`rtSpec`: W used forward on 1, then transposed on its output; any block sizes
    dO, dI ≥ 1). The class pivot is 1, the Ż term of every output channel and the class coefficient are dO / dI, the
    residual is wholly built, `rect_zdot_gain` holds with equality at inD / dI w = dO / dI ≠ 1 (for dO ≠ dI), and the
    transposed output summed over its dI channels has limit dO (gradient independence predicts 0). -/
theorem rect_zdot_witness_tr (hI : 0 < dI) :
    BlockPL (rtSpec dO dI hO) ∧ BlockMomentFree (rtSpec dO dI hO) ∧ LabInj (rtSpec dO dI hO) ∧
    cChol (rtSpec dO dI hO) 2 1 0 0 = 1 ∧ (rtSpec dO dI hO).outD 1 = dI ∧ (rtSpec dO dI hO).inD 1 = dO ∧
    cZdotC (rtSpec dO dI hO) 2 1 0 = (dO : ℝ) / dI ∧
    (∀ (a : Fin ((rtSpec dO dI hO).outD 1)) (ξ : Fin (2 * ((dO + dI) * (dO + dI))) → ℝ),
      bZdot (rtSpec dO dI hO) 2 1 ((rtSpec dO dI hO).chO 1 a) ξ = (dO : ℝ) / dI) ∧
    ∑ b : Fin ((rtSpec dO dI hO).inD 1), bBuilt (rtSpec dO dI hO) 2 1 ((rtSpec dO dI hO).chI 1 b) = dO ∧
    ∑ b : Fin ((rtSpec dO dI hO).inD 1),
      ∫ ξ, bRes (rtSpec dO dI hO) 2 1 ((rtSpec dO dI hO).chI 1 b) ξ ^ 2 ∂(stdPi (2 * ((dO + dI) * (dO + dI)))) = dO ∧
    (∑ a : Fin ((rtSpec dO dI hO).outD 1), ∫ ξ, bZdot (rtSpec dO dI hO) 2 1 ((rtSpec dO dI hO).chO 1 a) ξ ^ 2
        ∂(stdPi (2 * ((dO + dI) * (dO + dI))))) / dI
      = (dO : ℝ) / dI * ((dO : ℝ) / dI)
        * ((∑ b : Fin ((rtSpec dO dI hO).inD 1), bBuilt (rtSpec dO dI hO) 2 1 ((rtSpec dO dI hO).chI 1 b)) / dO) ∧
    blockLimit (rtSpec dO dI hO) 2
      (fun r => ∑ a : Fin ((rtSpec dO dI hO).outD 1), r 1 ((rtSpec dO dI hO).chO 1 a)) = dO := by
  have hu := rt_twoUse dO dI hO
  have hd : 0 < (rtSpec dO dI hO).dI ((rtSpec dO dI hO).mat 0) := hI
  obtain ⟨c1, c2, c3, c4, c5, c6, c7⟩ := hu.const_witness (rt_blockPL dO dI hO) labInj_mk' hd hI hO
  have h1 : (dI : ℝ) ≠ 0 := by positivity
  refine ⟨rt_blockPL dO dI hO, toBlock_momentFree _ _ _ _, labInj_mk', c1, rfl, rfl, c2, c3, c4.trans ?_,
    c5.trans ?_, c6, c7.trans ?_⟩
  · show (dO : ℝ) * (dI / dI) = dO
    rw [div_self h1, mul_one]
  · show (dO : ℝ) * (dI / dI) = dO
    rw [div_self h1, mul_one]
  · show (dI : ℝ) * (dO / dI) = dO
    field_simp

end Rt

end TensorEngine.Blocks
