/- NON-VACUITY WITNESS for `ResidualBase.ofLastMatrix` with the propagated changes ending in the same matrix (and so for
   `residual_claims_last_matrix`) on the growing depth ray of `WitResidual` (L = ⌈N⌉ + 1 blocks, width 1, multiplier
   depth^-1).

   The law: two fair coins per block, W_l = coin (l, false) and dw_l = coin (l, true). Block l's branch is
   B_l = W_l · 1 and its propagated change is ΔB_l = W_l dw_l, NONZERO (the start's and the shared / local changes are
   0). W_l is mean zero and its coin is disjoint from those of the start (constant), of every earlier branch and
   change, and of dw_l: every independence hypothesis holds exactly. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleBundles.LastMatrix
import TensorEngine.Proofs.RuleBundles.WitResidual

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp

/-- The coins: (l, false) the last matrix of block l, (l, true) the change of its input. -/
abbrev rlI (N : ℝ) := Fin (rsL N) × Bool
abbrev rlΩ (N : ℝ) : Type := rlI N → Bool

noncomputable instance (N : ℝ) : MeasureSpace (rlΩ N) := ⟨coins (rlI N)⟩
instance (N : ℝ) : IsProbabilityMeasure (volume : Measure (rlΩ N)) :=
  inferInstanceAs (IsProbabilityMeasure (coins (rlI N)))

/-- The witness's stack: start 1, branches W_l, propagated changes W_l dw_l, multiplier N^-1. -/
noncomputable def rlData : ResData rlΩ rsn rsL where
  X := fun _ _ _ => 1
  B := fun N l ω _ => coin (l, false) ω
  DX := fun _ _ _ _ => 0
  DB := fun c N l ω _ => if c = 2 then coin (l, false) ω * coin (l, true) ω else 0
  kf := fun N => N ^ (-1 : ℝ)

/-- W_l's coin is disjoint from any coins other than (l, false). -/
theorem rl_indep {N : ℝ} {β : Type} [MeasurableSpace β] (l : Fin (rsL N)) (S : Finset (rlI N))
    (hS : (l, false) ∉ S) (G : rlΩ N → β) (hG : ∀ ω ω', (∀ c ∈ S, ω c = ω' c) → G ω = G ω') :
    IndepFun (fun ω (_ : Fin (rsn N)) (_ : Fin 1) => coin (l, false) ω) G (coins (rlI N)) :=
  indep_of_dep {(l, false)} S (Finset.disjoint_singleton_left.2 hS) _ G
    (fun ω ω' h => by simp [coin, h (l, false) (Finset.mem_singleton_self _)]) hG

/-- **The witness**: the last-matrix base bundle with the deep readings. -/
noncomputable def rlWitness : ResidualReal rsA rsr (Deep.depth (-1)) (Deep.depth 1) Deep.ods rlΩ rsn rsL :=
  have hDB : ∀ N (l : Fin (rsL N)) ω (i : Fin (rsn N)),
      rlData.DB 2 N l ω i = ∑ c : Fin 1, coin (l, false) ω * coin (l, true) ω := fun N l ω i => by
    simp [rlData]
  (ResidualBase.ofLastMatrix (m := fun _ => 1) rlData sizeTheta_rsL rsBase.hk2 (fun N i => MemLp.of_discrete)
    (fun N l i => MemLp.of_discrete) (fun c N i => MemLp.of_discrete) (fun c N l i => MemLp.of_discrete)
    (fun N l ω i c => coin (l, false) ω) (fun N l ω c => 1) (fun N l ω i => by simp [rlData])
    (fun N l i c => MemLp.of_discrete) (fun N l c => MemLp.of_discrete) (fun N l i c => integral_coin _)
    (fun N l => indepFun_const_right _ ((fun _ => 1 : Fin (rsn N) → ℝ), (fun _ => 1 : Fin 1 → ℝ)))
    (fun N l l' h => rl_indep l {(l', false)} (by simpa using h.ne') _ fun ω ω' hω => by
      simp [rlData, coin, hω (l', false) (Finset.mem_singleton_self _)])).toDeep
    fun N => cross_zero_of_last_matrices (rlData.DB 2 N) (fun l ω i c => coin (l, false) ω)
      (fun l ω c => coin (l, true) ω) (hDB N) (fun l i => MemLp.of_discrete) (fun l c => MemLp.of_discrete)
      (fun l i c => MemLp.of_discrete) (fun l i c => integral_coin _)
      (fun l l' h => rl_indep l {(l', false), (l', true), (l, true)} (by simp [h.ne']) _ fun ω ω' hω => by
        simp [rlData, coin, hω (l', false) (by simp), hω (l', true) (by simp), hω (l, true) (by simp)])

/-- The derived bundle holds for the witness. -/
theorem rlWitness_claims :
    ResidualClaims rsA rsr rlData.qx rlData.qb rlData.qz (Deep.depth (-1)) (Deep.depth 1) Deep.ods :=
  rlWitness.claims

end TensorEngine.Rules.Bundles
