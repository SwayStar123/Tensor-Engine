/- Witness for random initial scalars: one scalar used multiplicatively, x̃^k = θ (1 + g^0), m_k = θ (g^0)², read at
   θ_n = 1 + (Σ_e cos W_e) / (n² log(n + 2)), a functional of all the matrix entries that converges to 1 surely but
   only at rate 1/log n, and is not constant in W at any width n ≥ 1. -/
import TensorEngine.Proofs.Programs.Kernel
import TensorEngine.Proofs.Programs.Master
import TensorEngine.Proofs.ProgramsAS.ScalarDefs

open Filter Topology Finset

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs (Idx matsLaw CvP eg)
open Limits (PseudoLipschitz)

/-- The first row entry (0 if there is none) is 1-Lipschitz. -/
lemma pl_eg_zero {N k : ℕ} (f : Fin k → Fin N) : PseudoLipschitz (fun v : Fin N → ℝ => eg (fun c => v (f c)) 0) 1 0 :=
  fun v v' => by
    simp only [eg, pow_zero, one_mul]
    split_ifs with h
    · have := norm_le_pi_norm (v - v') (f ⟨0, h⟩)
      rwa [Pi.sub_apply, Real.norm_eq_abs] at this
    · simp

/-- The witness scalars. -/
def thetaW (n : ℕ) (W : Idx 1 n → ℝ) : Fin 1 → ℝ := fun _ => 1 + (∑ e, Real.cos (W e)) / ((n : ℝ) ^ 2 * Real.log (n + 2))

lemma jointPLS_wPhi : JointPLS fun k (c : Fin 1 → ℝ) (_ : Fin k → ℝ) (u : Fin k → ℝ) => c 0 * (1 + eg u 0) := fun k => by
  have h1 := Programs.pseudoLipschitz_coord (Fin.castAdd k (Fin.castAdd k (0 : Fin 1)))
  have h2 : PseudoLipschitz (fun v : Fin (1 + k + k) → ℝ => 1 + eg (fun c => v (Fin.natAdd (1 + k) c)) 0) 1 0 :=
    fun v v' => by simpa using pl_eg_zero (fun c : Fin k => Fin.natAdd (1 + k) c) v v'
  exact ⟨_, _, Programs.PseudoLipschitz.mul' h1 h2⟩

lemma jointPLS_wPsi : JointPLS fun k (c : Fin 1 → ℝ) (_ : Fin k → ℝ) (u : Fin k → ℝ) => c 0 * eg u 0 ^ 2 := fun k => by
  have h1 := Programs.pseudoLipschitz_coord (Fin.castAdd k (Fin.castAdd k (0 : Fin 1)))
  have h2 := (pl_eg_zero (fun c : Fin k => Fin.natAdd (1 + k) c)).sq
  exact ⟨_, _, Programs.PseudoLipschitz.mul' h1 h2⟩

/-- |θ_n − 1| ≤ 1 / log(n + 2) for n ≥ 1. -/
lemma abs_thetaW_sub_le {n : ℕ} (hn : 1 ≤ n) (W : Idx 1 n → ℝ) : |thetaW n W 0 - 1| ≤ 1 / Real.log (n + 2) := by
  have hl : 0 < Real.log (n + 2) := Real.log_pos (by linarith [Nat.cast_nonneg (α := ℝ) n])
  have hn2 : (0 : ℝ) < (n : ℝ) ^ 2 := by positivity
  have hs : |∑ e, Real.cos (W e)| ≤ (n : ℝ) ^ 2 := by
    refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun e _ => Real.abs_cos_le_one (W e)).trans_eq ?_)
    simp [Programs.Idx, Fintype.card_prod, sq]
  rw [thetaW, add_sub_cancel_left, abs_div, abs_of_pos (mul_pos hn2 hl), div_le_div_iff₀ (mul_pos hn2 hl) hl]
  nlinarith

/-- θ_n → 1 in probability (surely, at rate 1 / log n). -/
lemma cvp_thetaW : ∀ i, CvP (fun n => matsLaw 1 n) (fun n W => thetaW n W i) 1 := fun i ε hε => by
  have hlog : Tendsto (fun n : ℕ => Real.log (n + 2)) atTop atTop :=
    Real.tendsto_log_atTop.comp (tendsto_atTop_add_const_right _ 2 tendsto_natCast_atTop_atTop)
  refine tendsto_const_nhds.congr' ?_
  filter_upwards [eventually_ge_atTop 1, hlog.eventually_gt_atTop (1 / ε)] with n hn hln
  have hl : 0 < Real.log (n + 2) := Real.log_pos (by linarith [Nat.cast_nonneg (α := ℝ) n])
  have h2 : 1 / Real.log (n + 2) < ε := by
    rw [div_lt_iff₀ hl]
    rw [div_lt_iff₀ hε] at hln
    linarith
  have hempty : {W : Idx 1 n → ℝ | ε ≤ |thetaW n W i - 1|} = ∅ := Set.eq_empty_of_forall_notMem fun W hW => by
    have hW' : ε ≤ |thetaW n W 0 - 1| := by simpa [Subsingleton.elim i 0] using hW
    linarith [abs_thetaW_sub_le hn W]
  rw [hempty, MeasureTheory.measure_empty]

/-- θ_n is not constant in the matrices at any width n ≥ 1. -/
lemma thetaW_ne {n : ℕ} (hn : 1 ≤ n) : thetaW n 0 0 ≠ thetaW n (fun _ => Real.pi) 0 := by
  have hl : 0 < Real.log (n + 2) := Real.log_pos (by linarith [Nat.cast_nonneg (α := ℝ) n])
  have hn2 : (0 : ℝ) < (n : ℝ) ^ 2 := by positivity
  have hc : (Fintype.card (Idx 1 n) : ℝ) = (n : ℝ) ^ 2 := by simp [Programs.Idx, Fintype.card_prod, sq]
  simp only [thetaW, Pi.zero_apply, Real.cos_zero, Real.cos_pi, sum_const, card_univ, nsmul_eq_mul, mul_one,
    mul_neg, hc]
  intro h
  have : (n : ℝ) ^ 2 / ((n : ℝ) ^ 2 * Real.log (n + 2)) = -(n : ℝ) ^ 2 / ((n : ℝ) ^ 2 * Real.log (n + 2)) := by
    linarith
  rw [div_left_inj' (mul_pos hn2 hl).ne'] at this
  linarith

end TensorEngine.ProgramsAS
