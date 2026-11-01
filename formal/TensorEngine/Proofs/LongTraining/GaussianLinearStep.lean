import TensorEngine.Proofs.LongTraining.GaussianLinearNorms

/-! Exact simultaneous SGD and a residual contraction for a full matrix linear MLP. -/

noncomputable section

namespace TensorEngine.LongTraining.GaussianLinear

open TensorEngine.Programs.Stab

structure State (n : ℕ) where
  u : Fin n → ℝ
  A : Fin n → Fin n → ℝ
  v : Fin n → ℝ

def out {n : ℕ} (s : State n) : ℝ := avgDot s.v (mv s.A s.u)

def shift {n : ℕ} (c : ℝ) (s : State n) : State n where
  u := fun i => s.u i + c * mv (tr s.A) s.v i
  A := fun i j => s.A i j + c * outer s.v s.u i j
  v := fun i => s.v i + c * mv s.A s.u i

def step {n : ℕ} (y η : ℝ) (s : State n) : State n := shift (-η * (out s - y)) s

def tangent {n : ℕ} (s : State n) : ℝ :=
  ms (mv (tr s.A) s.v) + ms (mv s.A s.u) + ms s.u * ms s.v

def quadratic {n : ℕ} (s : State n) : ℝ :=
  avgDot (mv s.A s.u) (mv s.A (mv (tr s.A) s.v)) + out s * (ms s.u + ms s.v)

lemma out_shift {n : ℕ} (c : ℝ) (s : State n) :
    out (shift c s) = out s + c * tangent s + c ^ 2 * quadratic s + c ^ 3 * out s ^ 2 := by
  have h1 : avgDot s.v (mv s.A (mv (tr s.A) s.v)) = ms (mv (tr s.A) s.v) := by
    rw [avgDot_mv, avgDot_self]
  have h2 : avgDot s.u (mv (tr s.A) s.v) = out s := by
    rw [avgDot_comm, ← avgDot_mv]
    rfl
  have h3 : avgDot (mv s.A s.u) s.v = out s := avgDot_comm _ _
  simp only [out, shift, mv_mat_add, mv_mat_smul, mv_add, mv_smul, mv_outer,
    avgDot_add_left, avgDot_add_right, avgDot_smul_left, avgDot_smul_right,
    avgDot_self]
  rw [h1, h2, h3]
  unfold tangent quadratic out
  ring

lemma residual_step {n : ℕ} (y η : ℝ) (s : State n) :
    out (step y η s) - y = (out s - y) *
      (1 - η * tangent s + η ^ 2 * (out s - y) * quadratic s - η ^ 3 * (out s - y) ^ 2 * out s ^ 2) := by
  rw [step, out_shift]
  ring

def Region {n : ℕ} (s : State n) : Prop :=
  1 / 2 ≤ rms s.u ∧ rms s.u ≤ 2 ∧ 1 / 2 ≤ rms s.v ∧ rms s.v ≤ 2 ∧ OpNormLe s.A 9

lemma region_bounds {n : ℕ} {s : State n} (h : Region s) :
    1 / 16 ≤ tangent s ∧ tangent s ≤ 664 ∧ |quadratic s| ≤ 3204 ∧ |out s| ≤ 36 := by
  rcases h with ⟨hu, hu', hv, hv', hA⟩
  have hAu := rms_mv_le (by norm_num : (0 : ℝ) ≤ 9) hA s.u
  have hAv := rms_mv_le (by norm_num : (0 : ℝ) ≤ 9) (opNormLe_transpose hA) s.v
  change rms (mv (tr s.A) s.v) ≤ 9 * rms s.v at hAv
  have hAAv := rms_mv_le (by norm_num : (0 : ℝ) ≤ 9) hA (mv (tr s.A) s.v)
  have hmsu : 1 / 4 ≤ ms s.u ∧ ms s.u ≤ 4 := by
    have := rms_sq s.u
    constructor <;> nlinarith
  have hmsv : 1 / 4 ≤ ms s.v ∧ ms s.v ≤ 4 := by
    have := rms_sq s.v
    constructor <;> nlinarith
  have hmsa : ms (mv s.A s.u) ≤ 324 := by
    have := rms_nonneg (mv s.A s.u)
    have := rms_sq (mv s.A s.u)
    nlinarith
  have hmsb : ms (mv (tr s.A) s.v) ≤ 324 := by
    have := rms_nonneg (mv (tr s.A) s.v)
    have := rms_sq (mv (tr s.A) s.v)
    nlinarith
  have hf : |out s| ≤ 36 := by
    have hd := avgDot_bound s.v (mv s.A s.u)
    have hr := rms_nonneg (mv s.A s.u)
    unfold out
    nlinarith
  have hq1 : |avgDot (mv s.A s.u) (mv s.A (mv (tr s.A) s.v))| ≤ 2916 := by
    have hd := avgDot_bound (mv s.A s.u) (mv s.A (mv (tr s.A) s.v))
    have ha := rms_nonneg (mv s.A s.u)
    have hb := rms_nonneg (mv s.A (mv (tr s.A) s.v))
    nlinarith
  have hq2 : |out s * (ms s.u + ms s.v)| ≤ 288 := by
    rw [abs_mul, abs_of_nonneg (add_nonneg (ms_nonneg _) (ms_nonneg _))]
    nlinarith [abs_nonneg (out s)]
  refine ⟨?_, ?_, ?_, hf⟩
  · unfold tangent
    nlinarith [ms_nonneg (mv (tr s.A) s.v), ms_nonneg (mv s.A s.u)]
  · unfold tangent
    nlinarith
  · exact (abs_add_le _ _).trans (by linarith :
      |avgDot (mv s.A s.u) (mv s.A (mv (tr s.A) s.v))| + |out s * (ms s.u + ms s.v)| ≤ 3204)

/-- The residual contracts with constants independent of width and time inside the invariant region. -/
theorem residual_contraction {n : ℕ} {s : State n} {y η : ℝ}
    (hη : 0 < η) (hη' : η ≤ 1 / 1000) (h : Region s) (hr : |out s - y| ≤ 1 / 10000) :
    |out (step y η s) - y| ≤ (1 - η / 32) * |out s - y| := by
  rcases region_bounds h with ⟨hK, hK', hQ, hf⟩
  have ha : 0 ≤ 1 - η * tangent s := by nlinarith
  have hb : |η ^ 2 * (out s - y) * quadratic s - η ^ 3 * (out s - y) ^ 2 * out s ^ 2| ≤ η / 32 := by
    have hq : |(out s - y) * quadratic s| ≤ 1 := by
      rw [abs_mul]
      nlinarith [abs_nonneg (out s - y), abs_nonneg (quadratic s)]
    have hf2 : |(out s - y) ^ 2 * out s ^ 2| ≤ 1 := by
      rw [abs_of_nonneg (mul_nonneg (sq_nonneg _) (sq_nonneg _))]
      have hr2 : (out s - y) ^ 2 ≤ (1 / 10000 : ℝ) ^ 2 := by
        simpa only [sq_abs] using (sq_le_sq₀ (abs_nonneg (out s - y)) (by norm_num : (0 : ℝ) ≤ 1 / 10000)).mpr hr
      have hf2 : out s ^ 2 ≤ (36 : ℝ) ^ 2 := by
        simpa only [sq_abs] using (sq_le_sq₀ (abs_nonneg (out s)) (by norm_num : (0 : ℝ) ≤ 36)).mpr hf
      nlinarith [sq_nonneg (out s - y), sq_nonneg (out s)]
    calc
      _ ≤ |η ^ 2 * ((out s - y) * quadratic s)| + |η ^ 3 * ((out s - y) ^ 2 * out s ^ 2)| := by
        simpa only [sub_zero, zero_sub, abs_neg, mul_assoc] using
          abs_sub_le (η ^ 2 * ((out s - y) * quadratic s)) 0 (η ^ 3 * ((out s - y) ^ 2 * out s ^ 2))
      _ ≤ η ^ 2 + η ^ 3 := by
        rw [abs_mul (η ^ 2) ((out s - y) * quadratic s),
          abs_mul (η ^ 3) ((out s - y) ^ 2 * out s ^ 2),
          abs_of_nonneg (sq_nonneg η), abs_of_nonneg (pow_nonneg hη.le 3)]
        exact add_le_add (by nlinarith [mul_le_mul_of_nonneg_left hq (sq_nonneg η)])
          (by nlinarith [mul_le_mul_of_nonneg_left hf2 (pow_nonneg hη.le 3)])
      _ ≤ η / 32 := by
        have hη2 : η ^ 2 ≤ η / 1000 := by nlinarith
        have hη3 : η ^ 3 ≤ η ^ 2 / 1000 := by
          nlinarith [mul_nonneg (by linarith : 0 ≤ 1 / 1000 - η) (sq_nonneg η)]
        linarith
  rw [residual_step, abs_mul]
  have hc : |1 - η * tangent s + η ^ 2 * (out s - y) * quadratic s - η ^ 3 * (out s - y) ^ 2 * out s ^ 2|
      ≤ 1 - η / 32 := by
    calc
      _ = |(1 - η * tangent s) + (η ^ 2 * (out s - y) * quadratic s - η ^ 3 * (out s - y) ^ 2 * out s ^ 2)| := by ring_nf
      _ ≤ |1 - η * tangent s| + |η ^ 2 * (out s - y) * quadratic s - η ^ 3 * (out s - y) ^ 2 * out s ^ 2| := abs_add_le _ _
      _ ≤ 1 - η / 32 := by rw [abs_of_nonneg ha]; nlinarith
  nlinarith [mul_le_mul_of_nonneg_left hc (abs_nonneg (out s - y))]

end TensorEngine.LongTraining.GaussianLinear
