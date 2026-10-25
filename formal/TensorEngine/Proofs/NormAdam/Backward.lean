/- The finite-width RMS-normalisation backward row used by the executed Adam program. -/
import TensorEngine.Proofs.NormAdam.Construction
import TensorEngine.Proofs.NormLimit.NetGrad

open Finset
noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX

variable {c : Cfg} {n : ℕ} {T t : ℕ} {Ws : Idx (K T + 1) n → ℝ}

local notation "Aa" => aA c T Ws
local notation "Zz" => aZ c T Ws

/-- Once the forward activation, RMS moment, incoming row, and radial event have been
identified, the executed RMS backward is exactly the program row `dA`. -/
lemma netDAN_eq_dA (S : NormAdam.Net n)
    (hA : ∀ i, NormNet.netAN c.act S.U NormAdam.x0 i = aa c (Aa i) (Zz i) t)
    (hμ : ∀ i, Ops.meanSquare n (NormNet.netAN c.act S.U NormAdam.x0) = Zz i (5 * t))
    (hDx : ∀ i, NormNet.netDx1N c.act c.dact c.dl c.εNorm c.γ S.W S.U S.v NormAdam.x0 i =
      dx c (Aa i) (Zz i) t)
    (hτ : ∀ i, (∑ j, dx c (Aa j) (Zz j) t * c.γ * aa c (Aa j) (Zz j) t) / n =
      Zz i (5 * t + 4)) (i : Fin n) :
    NormNet.netDAN c.act c.dact c.dl c.εNorm c.γ S.W S.U S.v NormAdam.x0 i =
      dA c (Aa i) (Zz i) t := by
  rw [NormNet.netDAN_apply, hμ i]
  simp_rw [hA, hDx]
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  have hsum : (∑ j, dx c (Aa j) (Zz j) t * c.γ * aa c (Aa j) (Zz j) t) =
      n * Zz i (5 * t + 4) := by
    have := (div_eq_iff hn).mp (hτ i)
    linear_combination this
  rw [hsum]
  have hz : 0 ≤ Zz i (5 * t) := by rw [← hμ i]; exact Ops.meanSquare_nonneg n _
  unfold dA sc
  rw [NormNet.sN_of_nonneg _ hz]
  field_simp [hn]


/-- The input-layer gradient coordinate selected by `x0 = (1, 0)` is the
program backward row times the activation derivative and the width factor. -/
lemma netGradUN_zero_eq (S : NormAdam.Net n)
    (hH : ∀ i, GenX.netH1 S.U NormAdam.x0 i = h1 c (Aa i) (Zz i) t)
    (hA : ∀ i, NormNet.netAN c.act S.U NormAdam.x0 i = aa c (Aa i) (Zz i) t)
    (hμ : ∀ i, Ops.meanSquare n (NormNet.netAN c.act S.U NormAdam.x0) = Zz i (5 * t))
    (hDx : ∀ i, NormNet.netDx1N c.act c.dact c.dl c.εNorm c.γ S.W S.U S.v NormAdam.x0 i =
      dx c (Aa i) (Zz i) t)
    (hτ : ∀ i, (∑ j, dx c (Aa j) (Zz j) t * c.γ * aa c (Aa j) (Zz j) t) / n =
      Zz i (5 * t + 4)) (i : Fin n) :
    NormNet.netGradUN c.act c.dact c.dl c.εNorm c.γ S.W S.U S.v NormAdam.x0 i 0 =
      dA c (Aa i) (Zz i) t * c.dact (h1 c (Aa i) (Zz i) t) / n := by
  unfold NormNet.netGradUN NormAdam.x0
  rw [netDAN_eq_dA S hA hμ hDx hτ i]
  rw [hH i]
  simp
  ring


end TensorEngine.Programs.NormAdamExec
