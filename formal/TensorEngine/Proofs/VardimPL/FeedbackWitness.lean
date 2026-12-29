/- A witness for the uniform moments of feedback programs (`uniform_moments_feedback`) with genuine moment feedback, of
   RMSNorm type: h⁰ = A·1, h¹ = A h⁰, μ₁ = (1/n) Σ_i (h⁰_i)², h² = A (h⁰ / √(max μ₁ 0 + 1)). Its third input reads the
   moment μ₁, it is jointly pseudo-Lipschitz (degree 1, L = 2), and so it has width-uniform moments of every order. -/
import TensorEngine.Proofs.VardimPL.Moments
import TensorEngine.Proofs.VardimReal.Plus

open MeasureTheory

noncomputable section

namespace TensorEngine.VardimReal

/-- The inputs: `1`, `h⁰`, then `h⁰ / √(max μ₁ 0 + 1)` (instruction `k` reads `μ_b` for `b < k` only, so the
    first to read `μ₁` is instruction 2). -/
def rmsGate : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ
  | 0, _, _ => 1
  | 1, _, u => u 0
  | _ + 2, μ, u => u 0 * (1 / Real.sqrt (max (μ 1) 0 + 1))

/-- The moment maps: `u₀²` for `μ₁`, zero otherwise. -/
def rmsMoment : (b : ℕ) → (Fin b → ℝ) → (Fin b → ℝ) → ℝ
  | 1, _, u => u 0 ^ 2
  | _, _, _ => 0

/-- One class and one square matrix, used three times forward. -/
def rmsSpec : Spec Unit where
  M := 1
  source := fun _ => ()
  target := fun _ => ()
  mat := fun _ => 0
  tr := fun _ => false
  σ := fun _ => 1
  φ := rmsGate
  ψ := rmsMoment
  momentClass := fun _ => ()

/-- A coordinate of the joint argument is at most its sup norm. -/
private theorem abs_coord_le {m : ℕ} (v : Fin m → ℝ) (i : Fin m) : |v i| ≤ ‖v‖ := by
  simpa only [Real.norm_eq_abs] using norm_le_pi_norm v i

/-- The RMSNorm-type program is jointly pseudo-Lipschitz of degree 1 with constant 2. -/
theorem rmsSpec_feedback : FeedbackPLProgram rmsSpec 3 2 1 where
  L_nonneg := by norm_num
  input_pl k hk := by
    interval_cases k
    · intro v v'
      simp only [rmsSpec, rmsGate, sub_self, abs_zero]
      positivity
    · intro v v'
      have hd : |v (Fin.natAdd 1 0) - v' (Fin.natAdd 1 0)| ≤ ‖v - v'‖ := abs_coord_le (v - v') _
      show |1 * v (Fin.natAdd 1 0) - 1 * v' (Fin.natAdd 1 0)| ≤ 2 * (1 + ‖v‖ + ‖v'‖) ^ 1 * ‖v - v'‖
      rw [one_mul, one_mul, pow_one]
      nlinarith [norm_nonneg v, norm_nonneg v', norm_nonneg (v - v')]
    · intro v v'
      have hg := invSqrt_abs_le one_pos (v (Fin.castAdd 2 1))
      have hgg := invSqrt_lipschitz one_pos (v (Fin.castAdd 2 1)) (v' (Fin.castAdd 2 1))
      simp only [Real.sqrt_one, mul_one, div_one] at hg hgg
      set a := v (Fin.natAdd 2 0)
      set a' := v' (Fin.natAdd 2 0)
      set g := 1 / Real.sqrt (max (v (Fin.castAdd 2 1)) 0 + 1)
      set g' := 1 / Real.sqrt (max (v' (Fin.castAdd 2 1)) 0 + 1)
      have hd1 : |a - a'| ≤ ‖v - v'‖ := abs_coord_le (v - v') _
      have hd2 : |v (Fin.castAdd 2 1) - v' (Fin.castAdd 2 1)| ≤ ‖v - v'‖ := abs_coord_le (v - v') _
      have ha' : |a'| ≤ ‖v'‖ := abs_coord_le v' _
      have hn := norm_nonneg (v - v')
      have hv := norm_nonneg v
      have e : 1 * (a * g) - 1 * (a' * g') = (a - a') * g + a' * (g - g') := by ring
      show |1 * (a * g) - 1 * (a' * g')| ≤ 2 * (1 + ‖v‖ + ‖v'‖) ^ 1 * ‖v - v'‖
      rw [e, pow_one]
      calc |(a - a') * g + a' * (g - g')| ≤ |a - a'| * |g| + |a'| * |g - g'| := by
            rw [← abs_mul, ← abs_mul]
            exact abs_add_le _ _
        _ ≤ ‖v - v'‖ * 1 + ‖v'‖ * (1 / 2 * ‖v - v'‖) := by
            gcongr
            exact hgg.trans (by gcongr)
        _ ≤ 2 * (1 + ‖v‖ + ‖v'‖) * ‖v - v'‖ := by nlinarith [norm_nonneg v']
  moment_pl b hb := by
    interval_cases b
    · intro v v'
      simp only [rmsSpec, rmsMoment, sub_self, abs_zero]
      positivity
    · intro v v'
      set a := v (Fin.natAdd 1 0)
      set a' := v' (Fin.natAdd 1 0)
      have hd : |a - a'| ≤ ‖v - v'‖ := abs_coord_le (v - v') _
      have ha : |a| ≤ ‖v‖ := abs_coord_le v _
      have ha' : |a'| ≤ ‖v'‖ := abs_coord_le v' _
      show |a ^ 2 - a' ^ 2| ≤ 2 * (1 + ‖v‖ + ‖v'‖) ^ 1 * ‖v - v'‖
      rw [show a ^ 2 - a' ^ 2 = (a + a') * (a - a') by ring, abs_mul, pow_one]
      have hs : |a + a'| ≤ ‖v‖ + ‖v'‖ := (abs_add_le a a').trans (add_le_add ha ha')
      have := norm_nonneg (v - v')
      nlinarith [abs_nonneg (a + a'), abs_nonneg (a - a'), mul_le_mul hs hd (abs_nonneg _) (by positivity)]
    · intro v v'
      simp only [rmsSpec, rmsMoment, sub_self, abs_zero]
      positivity

/-- The third input reads the moment μ₁ at its realised limit μ₁ = 1: the program is not moment-free there. -/
theorem rmsSpec_reads_moment : rmsSpec.φ 2 (fun _ => 1) (fun _ => 1) ≠ rmsSpec.φ 2 (fun _ => 0) (fun _ => 1) := by
  have h2 : Real.sqrt 2 ≠ 1 := by
    rw [Ne, Real.sqrt_eq_one]
    norm_num
  simp only [rmsSpec, rmsGate, one_mul, max_self, zero_add, Real.sqrt_one, ne_eq]
  rw [show max (1 : ℝ) 0 + 1 = 2 by norm_num]
  simp [h2]

/-- Uniform moments for the RMSNorm-type witness: its vectors' and its scalars' moments. -/
theorem rmsSpec_uniform_moments (R : ℝ) :
    (∃ M : ℕ → ℕ → ℝ, ∀ (N : Unit → ℕ) (ν : ℝ), Balanced N R ν → ∀ k < 3, ∀ q : ℕ,
      Integrable (fun W => empMoment rmsSpec N W k q) (law rmsSpec N) ∧
        ∫ W, empMoment rmsSpec N W k q ∂law rmsSpec N ≤ M k q) ∧
    ∃ M : ℕ → ℕ → ℝ, ∀ (N : Unit → ℕ) (ν : ℝ), Balanced N R ν → ∀ b < 3, ∀ q : ℕ,
      Integrable (fun W => |outMoment rmsSpec N W b| ^ q) (law rmsSpec N) ∧
        ∫ W, |outMoment rmsSpec N W b| ^ q ∂law rmsSpec N ≤ M b q :=
  ⟨uniform_moments_feedback rmsSpec rmsSpec_feedback, uniform_scalar_moments_feedback rmsSpec rmsSpec_feedback⟩

end TensorEngine.VardimReal

#print axioms TensorEngine.VardimReal.rmsSpec_feedback
#print axioms TensorEngine.VardimReal.rmsSpec_reads_moment
#print axioms TensorEngine.VardimReal.rmsSpec_uniform_moments
