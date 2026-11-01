/- Sensitivity of the actual full-matrix first update to a radial perturbation of
   the Gaussian input weights. This is an ingredient for the fixed-constant,
   probability-tending-to-one obstruction, not a fixed-confidence obstruction. -/
import TensorEngine.Proofs.LongTraining.GaussianLongTraining

open Finset
noncomputable section
set_option maxHeartbeats 2000000
namespace TensorEngine.LongTraining.GaussianLinear
open Programs.Stab

def scaleU {n : ℕ} (a : ℝ) (s : State n) : State n where
  u := fun i => a * s.u i
  A := s.A
  v := s.v

def radialTangent {n : ℕ} (s : State n) : ℝ :=
  ms (mv s.A s.u) + ms s.u * ms s.v

lemma ms_smul {n : ℕ} (a : ℝ) (u : Fin n → ℝ) :
    ms (fun i => a * u i) = a ^ 2 * ms u := by
  simp only [ms, mul_pow, ← mul_sum, mul_div_assoc]

lemma out_scaleU {n : ℕ} (a : ℝ) (s : State n) : out (scaleU a s) = a * out s := by
  simp only [out, scaleU, mv_smul, avgDot_smul_right]

lemma tangent_scaleU {n : ℕ} (a : ℝ) (s : State n) :
    tangent (scaleU a s) = tangent s + (a ^ 2 - 1) * radialTangent s := by
  simp only [tangent, scaleU, mv_smul, ms_smul, radialTangent]
  ring

lemma quadratic_scaleU {n : ℕ} (a : ℝ) (s : State n) :
    quadratic (scaleU a s) = a * quadratic s + (a ^ 3 - a) * out s * ms s.u := by
  simp only [quadratic, scaleU, out, mv_smul, avgDot_smul_left, avgDot_smul_right, ms_smul]
  ring

/-- The exact quotient of the first output change under input-weight scaling. -/
def radialResponse {n : ℕ} (y η a : ℝ) (s : State n) : ℝ :=
  let f := out s
  let r := f - y
  let z := a * f - y
  f * (1 - η * tangent s) - η * z * (a + 1) * radialTangent s +
    η ^ 2 * ((z ^ 2 + (z + r) * f) * quadratic s + z ^ 2 * a * (a + 1) * f * ms s.u) -
    η ^ 3 * ((a + 1) * z ^ 3 + (z ^ 2 + z * r + r ^ 2) * f) * f ^ 2

theorem out_step_scaleU {n : ℕ} (y η a : ℝ) (s : State n) :
    out (step y η (scaleU a s)) - out (step y η s) = (a - 1) * radialResponse y η a s := by
  simp only [step, out_shift, out_scaleU, tangent_scaleU, quadratic_scaleU, radialResponse]
  ring

lemma radialTangent_bounds {n : ℕ} {s : State n} (h : Region s) :
    1 / 16 ≤ radialTangent s ∧ radialTangent s ≤ 664 ∧ ms s.u ≤ 4 := by
  have hu := rms_sq s.u
  have hv := rms_sq s.v
  have hmsu : 1 / 4 ≤ ms s.u ∧ ms s.u ≤ 4 := by constructor <;> nlinarith [h.1, h.2.1]
  have hmsv : 1 / 4 ≤ ms s.v := by nlinarith [h.2.2.1]
  refine ⟨?_, ?_, hmsu.2⟩
  · unfold radialTangent
    nlinarith [ms_nonneg (mv s.A s.u)]
  · have hk := (region_bounds h).2.1
    unfold radialTangent tangent at *
    linarith [ms_nonneg (mv (tr s.A) s.v)]

/-- A nonzero first-step response in the full-matrix invariant region. The output
    itself may be arbitrarily close to zero; the response comes from its tangent. -/
theorem radialResponse_lower {n : ℕ} {s : State n} {η a : ℝ}
    (hη : 0 < η) (hη' : η ≤ 1 / 1000) (ha : 1 / 2 ≤ a) (ha' : a ≤ 2)
    (h : Region s) (hf : |out s| ≤ η / 100000000) :
    η / 1000000 ≤ radialResponse gaussianTrainingTarget η a s := by
  rcases region_bounds h with ⟨hK, hK', hQ, _⟩
  rcases radialTangent_bounds h with ⟨hB, _, hm⟩
  set f := out s
  set r := f - gaussianTrainingTarget
  set z := a * f - gaussianTrainingTarget
  have hf0 : |f| ≤ 1 / 100000000 := by dsimp [f]; linarith
  have hf1 : |f| ≤ 1 := hf0.trans (by norm_num)
  have ha0 : 0 ≤ a := by linarith
  have ha1 : a + 1 ≤ 3 := by linarith
  have hm0 := ms_nonneg s.u
  have hz : |z| ≤ 1 / 10000 := by
    have := abs_sub_le (a * f) 0 gaussianTrainingTarget
    rw [sub_zero, abs_mul, abs_of_nonneg ha0] at this
    norm_num [gaussianTrainingTarget] at this
    dsimp [z, gaussianTrainingTarget]
    nlinarith [abs_nonneg f]
  have hr : |r| ≤ 1 / 10000 := by
    have := abs_sub_le f 0 gaussianTrainingTarget
    norm_num [gaussianTrainingTarget] at this
    dsimp [r, gaussianTrainingTarget]
    linarith
  have hz2 : z ^ 2 ≤ 1 / 100000000 := by
    have hh := pow_le_pow_left₀ (abs_nonneg z) hz 2
    norm_num [sq_abs] at hh
    exact hh
  have hr2 : r ^ 2 ≤ 1 / 100000000 := by
    have hh := pow_le_pow_left₀ (abs_nonneg r) hr 2
    norm_num [sq_abs] at hh
    exact hh
  have hf2 : f ^ 2 ≤ 1 := by
    have hh := pow_le_pow_left₀ (abs_nonneg f) hf1 2
    simpa only [sq_abs, one_pow] using hh
  have hzr : |z * r| ≤ 1 / 100000000 := by
    rw [abs_mul]
    nlinarith [abs_nonneg z, abs_nonneg r]
  have hz3 : |z ^ 3| ≤ 1 / 100000000 := by
    rw [pow_succ, abs_mul, abs_of_nonneg (sq_nonneg z)]
    nlinarith [sq_nonneg z, abs_nonneg z]
  have hcoef : |z ^ 2 + (z + r) * f| ≤ 1 / 50000000 := by
    calc
      _ ≤ |z ^ 2| + |z + r| * |f| := by simpa only [abs_mul] using abs_add_le (z ^ 2) ((z + r) * f)
      _ ≤ z ^ 2 + (|z| + |r|) * |f| := by rw [abs_of_nonneg (sq_nonneg z)]; gcongr; exact abs_add_le _ _
      _ ≤ 1 / 50000000 := by
        have hp := mul_le_mul (show |z| + |r| ≤ 1 / 5000 by linarith) hf0
          (abs_nonneg f) (by norm_num : (0 : ℝ) ≤ 1 / 5000)
        linarith
  have hfirst : |(z ^ 2 + (z + r) * f) * quadratic s| ≤ 3204 / 50000000 := by
    rw [abs_mul]
    have hh := mul_le_mul hcoef hQ (abs_nonneg _) (by norm_num : (0 : ℝ) ≤ 1 / 50000000)
    norm_num at hh ⊢
    exact hh
  have hsecond : |z ^ 2 * a * (a + 1) * f * ms s.u| ≤ 1 / 100000 := by
    rw [abs_mul, abs_mul, abs_mul, abs_mul, abs_of_nonneg (sq_nonneg z),
      abs_of_nonneg ha0, abs_of_nonneg (by linarith : 0 ≤ a + 1), abs_of_nonneg (ms_nonneg _)]
    calc
      _ ≤ (1 / 100000000 : ℝ) * 2 * 3 * 1 * 4 := by gcongr
      _ ≤ _ := by norm_num
  have hquad : |(z ^ 2 + (z + r) * f) * quadratic s + z ^ 2 * a * (a + 1) * f * ms s.u| ≤ 1 / 10000 :=
    (abs_add_le _ _).trans (by linarith)
  have hsum : |z ^ 2 + z * r + r ^ 2| ≤ 3 / 100000000 := by
    calc
      _ ≤ |z ^ 2 + z * r| + |r ^ 2| := abs_add_le _ _
      _ ≤ (|z ^ 2| + |z * r|) + |r ^ 2| := by gcongr; exact abs_add_le _ _
      _ ≤ _ := by rw [abs_of_nonneg (sq_nonneg z), abs_of_nonneg (sq_nonneg r)]; linarith
  have hcub : |((a + 1) * z ^ 3 + (z ^ 2 + z * r + r ^ 2) * f) * f ^ 2| ≤ 1 / 10000 := by
    rw [abs_mul, abs_of_nonneg (sq_nonneg f)]
    have hinner : |(a + 1) * z ^ 3 + (z ^ 2 + z * r + r ^ 2) * f| ≤ 6 / 100000000 := by
      calc
        _ ≤ |(a + 1) * z ^ 3| + |(z ^ 2 + z * r + r ^ 2) * f| := abs_add_le _ _
        _ ≤ 3 * (1 / 100000000) + (3 / 100000000) * 1 := by
          simp only [abs_mul, abs_of_nonneg (by linarith : 0 ≤ a + 1)]
          gcongr
        _ = _ := by norm_num
    have hp := mul_le_mul hinner hf2 (sq_nonneg f) (by norm_num : (0 : ℝ) ≤ 6 / 100000000)
    linarith
  have hkfactor : |1 - η * tangent s| ≤ 1 := by
    rw [abs_le]
    constructor <;> nlinarith
  have hlinear : |f * (1 - η * tangent s)| ≤ η / 100000000 := by
    rw [abs_mul]
    exact (mul_le_of_le_one_right (abs_nonneg f) hkfactor).trans hf
  have hzneg : 1 / 40000 ≤ -z := by
    have hfp := le_abs_self f
    have hmul := mul_le_mul ha' hf0 (abs_nonneg f) (by norm_num : (0 : ℝ) ≤ 2)
    have hmul' := mul_le_mul_of_nonneg_left hfp ha0
    dsimp [z, gaussianTrainingTarget]
    linarith
  have hmain : η / 640000 ≤ -η * z * (a + 1) * radialTangent s := by
    calc
      η / 640000 = η * ((1 / 40000) * 1 * (1 / 16)) := by ring
      _ ≤ η * ((-z) * (a + 1) * radialTangent s) := by gcongr <;> linarith
      _ = _ := by ring
  have hquad' := mul_le_mul_of_nonneg_left hquad (sq_nonneg η)
  have hcub' := mul_le_mul_of_nonneg_left hcub (pow_nonneg hη.le 3)
  have heta2 : η ^ 2 ≤ η / 1000 := by nlinarith
  have heta3 : η ^ 3 ≤ η / 1000000 := by
    have hh := mul_le_mul_of_nonneg_left heta2 hη.le
    nlinarith
  unfold radialResponse
  change η / 1000000 ≤ f * (1 - η * tangent s) - η * z * (a + 1) * radialTangent s +
    η ^ 2 * ((z ^ 2 + (z + r) * f) * quadratic s + z ^ 2 * a * (a + 1) * f * ms s.u) -
    η ^ 3 * ((a + 1) * z ^ 3 + (z ^ 2 + z * r + r ^ 2) * f) * f ^ 2
  have hlinlow := neg_abs_le (f * (1 - η * tangent s))
  have hquadlow := neg_abs_le ((z ^ 2 + (z + r) * f) * quadratic s + z ^ 2 * a * (a + 1) * f * ms s.u)
  have hcubup := le_abs_self (((a + 1) * z ^ 3 + (z ^ 2 + z * r + r ^ 2) * f) * f ^ 2)
  have hqmul := mul_le_mul_of_nonneg_left hquadlow (sq_nonneg η)
  have hcmul := mul_le_mul_of_nonneg_left hcubup (pow_nonneg hη.le 3)
  nlinarith only [hmain, hlinear, hlinlow, hquad', hcub', heta2, heta3, hqmul, hcmul]

#print axioms radialResponse_lower

end TensorEngine.LongTraining.GaussianLinear
