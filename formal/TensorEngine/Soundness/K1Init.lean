/- The one-hidden-layer network's (k = 1) backprop row function `bRow` with its moment and nondegeneracy facts, for the
   one-step proof (`K1Step`). -/
import TensorEngine.Soundness.Blocks
import TensorEngine.Soundness.Resp

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (stdPi stdG)

/-! ### The network at k = 1 -/

/-- A nonzero multiple of a coordinate misses every null set almost surely. -/
lemma null_coord {m : ℕ} (i : Fin m) {c : ℝ} (hc : c ≠ 0) {N : Set ℝ} (hN : volume N = 0) :
    stdPi m {r | c * r i ∈ N} = 0 := by
  have := stdG_lin_null (c := Pi.single i c) (N := N) (fun h => hc (by simpa using congrFun h i)) hN
  rw [Programs.stdG_fin] at this
  simpa [Pi.single_apply, mul_comm] using this

section Network

variable {d : ℕ} (S : Setup 1 d)

/-- The row's backprop entry up to the readout's scale: v φ'(h). -/
def bRow (r : Fin (d + 1) → ℝ) : ℝ := r (Fin.last d) * deriv S.φ (hRowK S r)

/-- The readout entry of a row is nonzero almost surely. -/
lemma vRow_null : stdPi (d + 1) {r | r (Fin.last d) = 0} = 0 := by
  simpa using null_coord (Fin.last d) one_ne_zero (N := {0}) (by simp)

/-- The row backprop entry is continuous. -/
lemma bRow_cont (hS : Hyp S) : Continuous (bRow S : (Fin (d + 1) → ℝ) → ℝ) :=
  (continuous_apply _).mul ((hS.smooth.continuous_deriv le_rfl).comp (hRowK_cont S))

/-- Every power of the row backprop entry is in L². -/
lemma memLp_b (hS : Hyp S) (q : ℕ) : MemLp (fun r => bRow S r ^ q) 2 (stdPi (d + 1)) := by
  obtain ⟨L, hL, -, hφ'⟩ := phi_bounds S hS
  refine memLp_pow_row (bRow_cont S hS) (C := L) (fun r => ?_) q
  rw [bRow, abs_mul]
  calc |r (Fin.last d)| * |deriv S.φ (hRowK S r)| ≤ ‖r‖ * L :=
        mul_le_mul (by simpa using norm_le_pi_norm r (Fin.last d)) (hφ' _) (abs_nonneg _) (norm_nonneg _)
    _ ≤ _ := by linarith

/-- The second moment of the row backprop entry is positive. -/
lemma b_pos (hS : Hyp S) : 0 < ∫ r, bRow S r ^ 2 ∂(stdPi (d + 1)) := by
  refine integral_sq_pos (memLp_b S hS 2) (ae_iff.2 <| measure_mono_null
    (t := {r | r (Fin.last d) = 0} ∪ {r | hRowK S r ∈ {y | deriv S.φ y = 0}}) (fun r hr => ?_)
    (measure_union_null vRow_null (hRowK_null S hS hS.derivNull)))
  have h : bRow S r = 0 := not_not.1 hr
  exact (mul_eq_zero.1 h).imp id id

private lemma hInit_sum (p : Coord 1 → ℝ) (hp : p (0, .sigma) = 0) {n : ℕ} (z : Par 1 d n → ℝ) (i : Fin n) :
    S.hInit p z 0 i = S.c (0, .sigma) * ∑ a, z (.inl (i, a)) * S.x a := by
  rw [S.hInit_zero, hp, Real.rpow_zero, mul_one]

lemma bp_one (p : Coord 1 → ℝ) {n : ℕ} (z : Par 1 d n → ℝ) (i : Fin n) :
    S.bp (S.init p z) 0 i =
      S.c (Fin.last 1, .sigma) * (n : ℝ) ^ p (Fin.last 1, .sigma) * z (.inr (.inr i)) *
        deriv S.φ (S.hInit p z 0 i) := rfl

/-- The init first pre-activation is the row function `hRowK` of the draw's row. -/
lemma hInit_row (p : Coord 1 → ℝ) (hp : p (0, .sigma) = 0) {n : ℕ} (z : Par 1 d n → ℝ) (i : Fin n) :
    S.hInit p z 0 i = hRowK S (rowsOf z i) := by
  rw [hInit_sum S p hp, hRowK]
  simp [rowsOf]

end Network

end TensorEngine.Soundness
