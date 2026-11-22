import Mathlib.MeasureTheory.Constructions.UnitInterval
import TensorEngine.Proofs.Programs.Outer.Witness
import TensorEngine.Proofs.Programs.OuterRate.Primitive

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.OuterRate

open OuterAS

/-- Read a Gaussian vector, then feed its shifted empirical mean to a MatMul. -/
def shiftedAvgProgram : PrimitiveProgram 1 1 1 where
  step k := if k = 0 then .input 0 else .matMul 0 false 1
  order := fun _ => 1
  kernel := fun c _ _ w => c 0 + Outer.rd (w 0) 0
  regular k := by
    refine ⟨2, 0, fun x y => ?_⟩
    have hc := (norm_le_pi_norm (x.1 - y.1) 0).trans (norm_fst_le (x - y))
    have hw := (Outer.abs_rd_le (x.2.2 0 - y.2.2 0) 0).trans
      ((norm_le_pi_norm (x.2.2 - y.2.2) 0).trans ((norm_snd_le (x.2 - y.2)).trans (norm_snd_le (x - y))))
    change |x.1 0 - y.1 0| ≤ ‖x - y‖ at hc
    calc
      _ = |(x.1 0 - y.1 0) + (Outer.rd (x.2.2 0) 0 - Outer.rd (y.2.2 0) 0)| := by congr 1 <;> ring
      _ ≤ |x.1 0 - y.1 0| + |Outer.rd (x.2.2 0) 0 - Outer.rd (y.2.2 0) 0| := abs_add_le _ _
      _ ≤ _ := by
        rw [Outer.rd_sub]
        simp only [pow_zero, mul_one]
        linarith only [hc, hw]

abbrev ShiftSpace := unitInterval × (∀ n, PrimitiveDraw 1 1 n)

abbrev shiftLaw : Measure ShiftSpace :=
  (volume : Measure unitInterval).prod (Measure.infinitePi fun n => primitiveLaw 1 1 n)

def shiftInput (n : ℕ) (ω : ShiftSpace) : VectorInput 1 1 1 n :=
  (ω.2 n, fun _ => (1 + (ω.1 : ℝ)) * (n : ℝ) ^ (-(1 / 2 : ℝ)))

abbrev shiftTest (u : Fin (2 + 2) → ℝ) := u (Fin.natAdd 2 (1 : Fin 2))

/-- The order-one register averages the Gaussian entries with a shared uniform shift of size n⁻¹ᐟ². -/
theorem nexort_shifted_avg_rate_witness :
    shiftedAvgProgram.order 1 = 1 ∧
    ASRootRate shiftLaw (fun n ω => ‖(shiftInput n ω).2‖) ∧
    ASRootRate shiftLaw (fun n ω => shiftedAvgProgram.avg shiftTest (shiftInput n ω).2 (shiftInput n ω).1 -
      shiftedAvgProgram.encoded.ketAvg shiftTest 0) := by
  have hm (n : ℕ) : Measurable (shiftInput n) := by
    unfold shiftInput
    fun_prop
  have hg (n : ℕ) : (shiftLaw.map (shiftInput n)).map Prod.fst = primitiveLaw 1 1 n := by
    rw [Measure.map_map measurable_fst (hm n)]
    exact ((measurePreserving_eval_infinitePi (fun m => primitiveLaw 1 1 m) n).comp
      measurePreserving_snd).map_eq
  have hi : ASRootRate shiftLaw (fun n ω => ‖(shiftInput n ω).2‖) := by
    refine Eventually.of_forall fun ω ε hε => ?_
    have h := ((tendsto_rpow_neg_atTop hε).comp tendsto_natCast_atTop_atTop).const_mul (1 + (ω.1 : ℝ))
    rw [mul_zero] at h
    apply h.congr'
    filter_upwards [eventually_gt_atTop 0] with n hn
    have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    have hθ := mul_nonneg (show 0 ≤ 1 + (ω.1 : ℝ) by linarith [ω.1.property.1])
      (Real.rpow_nonneg hn'.le (-(1 / 2 : ℝ)))
    simp only [shiftInput, pi_norm_const, Real.norm_eq_abs, abs_of_nonneg hθ]
    rw [mul_left_comm ((n : ℝ) ^ ((1 / 2 : ℝ) - ε)), ← Real.rpow_add hn',
      show (1 / 2 : ℝ) - ε + -(1 / 2 : ℝ) = -ε by ring]
  let f := fun q : (Fin 1 → ℝ) × (Fin (2 + 2) → ℝ) => shiftTest q.2
  have hf : Limits.PLn f 1 0 := fun x y => by
    simpa [f, shiftTest, Real.norm_eq_abs] using
      (norm_le_pi_norm (x.2 - y.2) (Fin.natAdd 2 (1 : Fin 2))).trans (norm_snd_le (x - y))
  exact ⟨rfl, hi, nexort_scalar_rate_as shiftedAvgProgram shiftLaw shiftInput hm hg hi 2 hf⟩

end TensorEngine.Programs.OuterRate
