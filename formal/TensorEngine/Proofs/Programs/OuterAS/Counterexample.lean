import Mathlib.Analysis.PSeries
import Mathlib.MeasureTheory.Constructions.UnitInterval
import TensorEngine.Proofs.Programs.OuterAS.Program
import TensorEngine.Proofs.Programs.Rate.CvI
import TensorEngine.Proofs.ProgramsAS.Coupling

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterAS

/-- P73's order-zero register broadcasts its initial scalar. -/
def copyProgram : ScalarProgram 1 1 where
  mat := fun _ => 0
  tr := fun _ => false
  scale := fun _ => 1
  order := fun _ => 0
  kernel := fun c _ _ _ => c 0
  regular := fun _ => ⟨1, 0, fun x y => by
    simpa only [pow_zero, mul_one, one_mul, Pi.sub_apply, Real.norm_eq_abs] using
      (norm_le_pi_norm (x.1 - y.1) (0 : Fin 1)).trans (norm_fst_le (x - y))⟩

/-- The projection selects the register half of the one-line row for Avg. -/
abbrev copyTest (u : Fin (1 + 1) → ℝ) : ℝ := u (Fin.natAdd 1 (0 : Fin 1))

theorem copy_values (c : Fin 1 → ℝ) :
    (∀ n, 1 ≤ n → ∀ W, copyProgram.avg (K := 1) copyTest c n W = c 0) ∧
    copyProgram.ketAvg (K := 1) copyTest c = c 0 := by
  constructor
  · intro n hn W
    change copyProgram.avg (K := 1) (fun u => u (Fin.natAdd 1 (0 : Fin 1))) c n W = c 0
    rw [avg_register]
    have hreg (i : Fin n) : Outer.reg copyProgram.order (copyProgram.kernel c)
        (Outer.exG copyProgram.mat copyProgram.tr copyProgram.scale copyProgram.order (copyProgram.kernel c) n 1 W)
        0 i = c 0 := by
      rw [Outer.reg_of_le _ _ _ (Nat.zero_le 1)]
      simp [copyProgram, Fintype.card_fun]
    have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast (show n ≠ 0 by omega)
    calc _ = (n : ℝ) * c 0 / n := by
           simp only [Fin.val_zero, hreg, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
         _ = c 0 := mul_div_cancel_left₀ _ hn'
  · have hket (ξ : Fin 1 → ℝ) : copyTest (Outer.ket copyProgram.mat copyProgram.tr copyProgram.scale
        copyProgram.order (copyProgram.kernel c) 1 1 ξ) = c 0 := by
      simp only [copyTest, Outer.ket, Outer.rowF, Fin.append_right]
      exact (Outer.frz_eq _ _ _ _ _).trans (by rfl)
    simp [ScalarProgram.ketAvg, hket]

abbrev CopySpace := unitInterval × (∀ n : ℕ, Idx 1 n → ℝ)

/-- One shared uniform coordinate, independent of the Gaussian arrays. -/
def copyLaw : Measure CopySpace :=
  (volume : Measure unitInterval).prod (Measure.infinitePi fun n => matsLaw 1 n)

def copyParam (n : ℕ) (ω : CopySpace) : Fin 1 → ℝ :=
  fun _ => if 0 < (ω.1 : ℝ) ∧ (ω.1 : ℝ) ≤ 1 / ((n : ℝ) + 1) then 1 else 0

abbrev copyAvg (n : ℕ) (ω : CopySpace) : ℝ :=
  copyProgram.avg (K := 1) copyTest (copyParam n ω) n (ω.2 n)

theorem copyParam_tendsto (ω : CopySpace) : Tendsto (fun n => copyParam n ω) atTop (𝓝 0) := by
  apply tendsto_const_nhds.congr'
  by_cases h : 0 < (ω.1 : ℝ)
  · filter_upwards [tendsto_one_div_add_atTop_nhds_zero_nat.eventually (gt_mem_nhds h)] with n hn
    funext i
    simp [copyParam, not_le_of_gt hn]
  · exact Eventually.of_forall fun n => funext fun i => by simp [copyParam, h]

theorem copy_deviation (n : ℕ) (hn : 1 ≤ n) :
    copyLaw {ω | (1 / 2 : ℝ) ≤ |copyAvg n ω - copyProgram.ketAvg (K := 1) copyTest 0|} =
      ENNReal.ofReal (1 / ((n : ℝ) + 1)) := by
  let t : unitInterval := ⟨1 / ((n : ℝ) + 1), by
    constructor
    · positivity
    · exact (div_le_one (by positivity)).2 (by linarith [Nat.cast_nonneg (α := ℝ) n])⟩
  have hset : {ω | (1 / 2 : ℝ) ≤ |copyAvg n ω - copyProgram.ketAvg (K := 1) copyTest 0|} =
      (Prod.fst : CopySpace → unitInterval) ⁻¹' Set.Ioc 0 t := by
    ext ω
    change ((1 / 2 : ℝ) ≤ |copyProgram.avg (K := 1) copyTest (copyParam n ω) n (ω.2 n) -
      copyProgram.ketAvg (K := 1) copyTest 0|) ↔ (0 < (ω.1 : ℝ) ∧ (ω.1 : ℝ) ≤ 1 / ((n : ℝ) + 1))
    rw [(copy_values (copyParam n ω)).1 n hn, (copy_values 0).2]
    by_cases h : 0 < (ω.1 : ℝ) ∧ (ω.1 : ℝ) ≤ 1 / ((n : ℝ) + 1)
    · norm_num [copyParam, h]
    · norm_num [copyParam, h]
  have hfst : MeasurePreserving (Prod.fst : CopySpace → unitInterval) copyLaw volume := measurePreserving_fst
  rw [hset, hfst.measure_preimage measurableSet_Ioc.nullMeasurableSet, unitInterval.volume_Ioc]
  simp [t]

/-- P73 Prop 2.1, [TP4b:1219-1239], refutes complete convergence under a.s. initial scalars. -/
theorem nexort_as_init_not_complete :
    Limits.PseudoLipschitz copyTest 1 0 ∧
    (∀ n, MeasurePreserving (fun ω : CopySpace => ω.2 n) copyLaw (matsLaw 1 n)) ∧
    (∀ᵐ ω ∂copyLaw, Tendsto (fun n => copyParam n ω) atTop (𝓝 0)) ∧
    ¬ Rate.CvI Rate.SummableRate (fun _ => copyLaw) copyAvg (copyProgram.ketAvg (K := 1) copyTest 0) := by
  refine ⟨Outer.pl_coord (Fin.natAdd 1 (0 : Fin 1)),
    fun n => (measurePreserving_eval_infinitePi (fun k => matsLaw 1 k) n).comp
    measurePreserving_snd, Eventually.of_forall copyParam_tendsto, ?_⟩
  intro h
  have hs := ENNReal.summable_toReal (h (1 / 2) (by norm_num))
  have hh : Summable (fun n : ℕ => 1 / ((n : ℝ) + 1)) := by
    apply hs.congr_atTop
    filter_upwards [eventually_ge_atTop 1] with n hn
    rw [copy_deviation n hn, ENNReal.toReal_ofReal (by positivity)]
  apply Real.not_summable_one_div_natCast
  apply (summable_nat_add_iff (f := fun n : ℕ => 1 / (n : ℝ)) 1).1
  simpa only [Nat.cast_add, Nat.cast_one] using hh

#print axioms nexort_as_init_not_complete

end TensorEngine.Programs.OuterAS
