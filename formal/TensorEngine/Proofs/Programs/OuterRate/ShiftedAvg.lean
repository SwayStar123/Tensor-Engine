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

private lemma shiftInput_rate : ASRootRate shiftLaw (fun n ω => ‖(shiftInput n ω).2‖) := by
  refine Eventually.of_forall fun ω ε hε => ?_
  let a : ℝ := 1 + (ω.1 : ℝ)
  -- At fixed sample the amplitude is constant, and the negative power tends to zero along ℕ.
  have hpow : Tendsto (fun n : ℕ => (n : ℝ) ^ (-ε)) atTop (𝓝 0) :=
    (tendsto_rpow_neg_atTop hε).comp tendsto_natCast_atTop_atTop
  have h : Tendsto (fun n : ℕ => a * (n : ℝ) ^ (-ε)) atTop (𝓝 0) := by
    simpa only [mul_zero] using hpow.const_mul a
  apply h.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  -- The scalar vector is constant and its entry is nonnegative.
  have ha : 0 ≤ a := add_nonneg zero_le_one ω.1.property.1
  have hθ : 0 ≤ a * (n : ℝ) ^ (-(1 / 2 : ℝ)) := mul_nonneg ha (Real.rpow_nonneg hn'.le _)
  have hnorm : ‖(shiftInput n ω).2‖ = a * (n : ℝ) ^ (-(1 / 2 : ℝ)) := by
    change ‖fun _ : Fin 1 => a * (n : ℝ) ^ (-(1 / 2 : ℝ))‖ = _
    rw [pi_norm_const, Real.norm_eq_abs, abs_of_nonneg hθ]
  -- At positive widths the two half powers cancel in the scaled norm.
  calc
    a * (n : ℝ) ^ (-ε) =
        a * ((n : ℝ) ^ ((1 / 2 : ℝ) - ε) * (n : ℝ) ^ (-(1 / 2 : ℝ))) := by
      rw [← Real.rpow_add hn' ((1 / 2 : ℝ) - ε) (-(1 / 2 : ℝ)),
        show (1 / 2 : ℝ) - ε + -(1 / 2 : ℝ) = -ε by ring]
    _ = (n : ℝ) ^ ((1 / 2 : ℝ) - ε) * ‖(shiftInput n ω).2‖ := by
      rw [hnorm]
      exact mul_left_comm _ _ _

set_option maxHeartbeats 1000000 in
/-- The order-one register averages the Gaussian entries with a shared uniform shift of size n⁻¹ᐟ². -/
theorem nexort_shifted_avg_rate_witness :
    shiftedAvgProgram.order 1 = 1 ∧
    ASRootRate shiftLaw (fun n ω => ‖(shiftInput n ω).2‖) ∧
    ASRootRate shiftLaw (fun n ω => shiftedAvgProgram.avg shiftTest (shiftInput n ω).2 (shiftInput n ω).1 -
      shiftedAvgProgram.encoded.ketAvg shiftTest 0) := by
  have hm (n : ℕ) : Measurable (shiftInput n) := by
    unfold shiftInput
    fun_prop
  -- The Gaussian draw is evaluation at width n on the second product factor.
  have hg (n : ℕ) : (shiftLaw.map (shiftInput n)).map Prod.fst = primitiveLaw 1 1 n := by
    rw [Measure.map_map measurable_fst (hm n)]
    exact ((measurePreserving_eval_infinitePi (fun m => primitiveLaw 1 1 m) n).comp
      measurePreserving_snd).map_eq
  -- Reading one coordinate of the row has Lipschitz constant one on the product.
  let f := fun q : (Fin 1 → ℝ) × (Fin (2 + 2) → ℝ) => shiftTest q.2
  have hf : Limits.PLn f 1 0 := fun x y => by
    rw [pow_zero, mul_one, one_mul]
    exact (norm_le_pi_norm (x.2 - y.2) (Fin.natAdd 2 (1 : Fin 2))).trans (norm_snd_le (x - y))
  -- Specialize the scalar rate theorem to the two-line prefix and this coordinate test.
  have hAvg := nexort_scalar_rate_as shiftedAvgProgram shiftLaw shiftInput hm hg shiftInput_rate 2
    (f := f) hf
  exact ⟨rfl, shiftInput_rate, hAvg⟩

end TensorEngine.Programs.OuterRate
