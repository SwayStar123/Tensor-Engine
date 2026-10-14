/- The unit-L2 norm in the program's gauge. `Ops.l2normGain eps g x` = x / sqrt(Σx² + eps) · g has entries of order n^(-1/2);
   with eps = n ε̄ it is exactly the RMSNorm divided by √n (`l2normGain_eq_rms`), and its backward map is the RMSNorm's divided
   by √n (`l2normVjp_eq_rms`). A network that applies W to the L2 output WITHOUT the 1/√n multiplier (the L2 norm supplies the
   √n: h2 = W l2norm(a)) therefore has exactly the forward h2 of the RMS network (`netH2L_eq`), and its executed backward
   through `Ops.l2normGainVjp` (the gradient at the L2 output is `Ops.linearT 1 W δh2` = √n δx1) is exactly dA
   (`netDAL_eq`): all limit statements of the RMS network hold for it. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.NormLimit.NetGrad

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

/-- `Ops.l2normGain (n ε̄) g x = Ops.rmsnormGain ε̄ g x / √n`: the unit-L2 norm with eps = n ε̄ is the RMSNorm times n^(-1/2). -/
theorem l2normGain_eq_rms {n : ℕ} (hn : 0 < n) (eps : ℝ) (g x : Fin n → ℝ) (i : Fin n) :
    Ops.l2normGain (n * eps) g x i = Ops.rmsnormGain eps g x i / Real.sqrt n := by
  have hnr : (0 : ℝ) < n := Nat.cast_pos.2 hn
  rw [Ops.l2normGain_apply, Ops.rmsnormGain_apply, Ops.meanSquare_eq]
  have hsum : ∑ j, x j ^ 2 + n * eps = n * ((∑ j, x j ^ 2) / n + eps) := by field_simp
  rw [hsum, Real.sqrt_mul hnr.le]
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 hnr
  field_simp

/-- `Ops.l2normVjp (n ε̄) u x = Ops.rmsnormVjp ε̄ u x / √n`. -/
theorem l2normVjp_eq_rms {n : ℕ} (hn : 0 < n) (eps : ℝ) (u x : Fin n → ℝ) (i : Fin n) :
    Ops.l2normVjp (n * eps) u x i = Ops.rmsnormVjp eps u x i / Real.sqrt n := by
  have hnr : (0 : ℝ) < n := Nat.cast_pos.2 hn
  rw [Ops.l2normVjp_apply, Ops.rmsnormVjp_apply, Ops.meanSquare_eq]
  have hsum : ∑ j, x j ^ 2 + n * eps = n * ((∑ j, x j ^ 2) / n + eps) := by field_simp
  rw [hsum, Real.sqrt_mul hnr.le]
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 hnr
  have hs2 : Real.sqrt n ^ 2 = n := Real.sq_sqrt hnr.le
  by_cases hr : Real.sqrt ((∑ j, x j ^ 2) / n + eps) = 0
  · simp [hr]
  · set r := Real.sqrt ((∑ j, x j ^ 2) / n + eps) with hrdef
    set r0 := Real.sqrt n with hr0
    have hn : (n : ℝ) = r0 ^ 2 := hs2.symm
    rw [hn]
    field_simp

section L2Net

variable (act dact dl : ℝ → ℝ) (ε γ : ℝ) {n : ℕ}

/-- The L2-normalised network's second layer: h2 = W l2norm(a) (no 1/√n multiplier; the L2 norm carries it), with the unit-L2
    norm's eps = n ε̄ in the gauge where ε̄ is the RMS norm's eps. -/
def netH2L (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) : Fin n → ℝ :=
  Ops.linear 1 W (Ops.l2normGain (n * ε) (fun _ => γ) (netAN act U x))

/-- The L2-normalised network's gradient at the norm's input: the executed `Ops.l2normGainVjp` of the gradient
    `Ops.linearT 1 W δh2` at the L2 output. -/
def netDAL (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) : Fin n → ℝ :=
  Ops.l2normGainVjp (n * ε) (fun _ => γ) (Ops.linearT 1 W (netDelta2N act dact dl ε γ W U v x)) (netAN act U x)

theorem netH2L_eq (hn : 0 < n) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) (i : Fin n) :
    netH2L act ε γ W U x i = netH2N act ε γ W U x i := by
  simp only [netH2L, netH2N, netX1, Ops.linear_apply, mul_one]
  simp_rw [l2normGain_eq_rms hn ε (fun _ => γ) (netAN act U x)]
  rw [Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem netDAL_eq (hn : 0 < n) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ)
    (i : Fin n) : netDAL act dact dl ε γ W U v x i = netDAN act dact dl ε γ W U v x i := by
  have hnr : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 hnr
  have hδ : ∀ j, Ops.linearT 1 W (netDelta2N act dact dl ε γ W U v x) j
      = Real.sqrt n * netDx1N act dact dl ε γ W U v x j := by
    intro j
    rw [Ops.linearT_apply, netDx1N_apply]
    field_simp
  unfold netDAL netDAN
  simp only [Ops.l2normGainVjp, Ops.rmsnormGainVjp]
  rw [l2normVjp_eq_rms hn ε, Ops.rmsnormVjp_apply, Ops.rmsnormVjp_apply]
  simp_rw [hδ]
  have hsum : ∑ j, Real.sqrt n * netDx1N act dact dl ε γ W U v x j * γ * netAN act U x j
      = Real.sqrt n * ∑ j, netDx1N act dact dl ε γ W U v x j * γ * netAN act U x j := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [hsum]
  have hs2 : Real.sqrt n ^ 2 = n := Real.sq_sqrt hnr.le
  by_cases hr : Real.sqrt (Ops.meanSquare n (netAN act U x) + ε) = 0
  · simp [hr]
  · field_simp

end L2Net

end TensorEngine.Programs.NormNet
