/- Coordinates of the executed normalised network with a trained gain, and its RMS-normalisation backward row. -/
import TensorEngine.Proofs.NormAdam.Construction

open Finset
noncomputable section

namespace TensorEngine.Programs.NormAdam

variable {c : Cfg} {n : ℕ} (S : Net n)

lemma x1N_apply (i : Fin n) :
    x1N c S i = actN c S i / Real.sqrt (Ops.meanSquare n (actN c S) + c.εNorm) * S.g i := by
  simp only [x1N, Ops.rmsnormGain_apply]

lemma h2N_apply (i : Fin n) : h2N c S i = (∑ j, S.W i j * x1N c S j) * (1 / Real.sqrt n) := by
  simp [h2N]

lemma outN_apply : outN c S = (∑ i, S.v i * c.act (h2N c S i)) * (1 / (n : ℝ)) := by
  simp [outN]

lemma dx1N_apply (j : Fin n) : dx1N c S j = (∑ l, delta2N c S l * S.W l j) * (1 / Real.sqrt n) := by
  simp [dx1N]

lemma dAN_apply (i : Fin n) :
    dAN c S i = dx1N c S i * S.g i / Real.sqrt (Ops.meanSquare n (actN c S) + c.εNorm)
      - actN c S i * (∑ j, dx1N c S j * S.g j * actN c S j)
        / (n * Real.sqrt (Ops.meanSquare n (actN c S) + c.εNorm) ^ 3) := by
  simp only [dAN, Ops.rmsnormGainVjp, Ops.rmsnormVjp_apply]

end TensorEngine.Programs.NormAdam

namespace TensorEngine.Programs.NormAdamExec

open GenX

variable {c : Cfg} {n : ℕ} {T t : ℕ} {Ws : Idx (K T + 1) n → ℝ}

local notation "Aa" => aA c T Ws
local notation "Zz" => aZ c T Ws

/-- Once the forward activation, RMS moment, gain, incoming row and radial event have been identified and the
    program's scale is the executed one at μ_t, the executed RMS backward is exactly the program row `dA`. -/
lemma dAN_eq_dA (S : NormAdam.Net n) (hA : ∀ i, NormAdam.actN c.toCfg S i = aa c (Aa i) (Zz i) t)
    (hμ : ∀ i, Ops.meanSquare n (NormAdam.actN c.toCfg S) = Zz i (5 * t)) (hg : ∀ i, S.g i = gm c (Aa i) (Zz i) t)
    (hDx : ∀ i, NormAdam.dx1N c.toCfg S i = dx c (Aa i) (Zz i) t)
    (hτ : ∀ i, (∑ j, gm c (Aa j) (Zz j) t * dx c (Aa j) (Zz j) t * aa c (Aa j) (Zz j) t) / n =
      Zz i (5 * t + 4)) (i : Fin n) (hs : c.scale (Zz i (5 * t)) = 1 / Real.sqrt (Zz i (5 * t) + c.εNorm)) :
    NormAdam.dAN c.toCfg S i = dA c (Aa i) (Zz i) t := by
  rw [NormAdam.dAN_apply, hμ i]
  simp_rw [hA, hDx, hg]
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  have hsum : (∑ j, dx c (Aa j) (Zz j) t * gm c (Aa j) (Zz j) t * aa c (Aa j) (Zz j) t) =
      n * Zz i (5 * t + 4) := by
    rw [mul_comm, ← (div_eq_iff hn).mp (hτ i)]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [hsum]
  unfold dA sc
  rw [hs]
  field_simp [hn]

end TensorEngine.Programs.NormAdamExec
