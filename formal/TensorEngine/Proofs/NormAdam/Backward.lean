/- The RMS-normalisation backward row of the executed normalised network with a trained gain. -/
import TensorEngine.Proofs.NormAdam.Network
import TensorEngine.Proofs.NormLimit.NetGrad

open Finset
noncomputable section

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
  rw [NormAdam.dAN, NormNet.netDAN_apply, hμ i]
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
