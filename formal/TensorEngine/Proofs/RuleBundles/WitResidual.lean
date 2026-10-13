/- NON-VACUITY WITNESS for `ResidualBase` / `ResidualReal` (and so for `residual_claims_real` and the residual
   hypotheses of `deep_adam_bounds_derived(_orth)`) on a GROWING ray (round 4).

   The ray: one axis "depth" with rate 1; the number of blocks is L(N) = ⌈N⌉ + 1, so L grows like N (`SizeTheta`); the
   stream has width 1 and starts at the constant 1; block l's branch is the Rademacher sign of its own coin (mean 0,
   second moment 1; distinct blocks uncorrelated and uncorrelated with the constant start: the orthogonality
   hypotheses); the branch multiplier is depth^-1 (kf = N^-1: kf has scale depth^-1 as the engine derives, kf² ≤ N^(2·val k)). Zero
   training history: the channel changes DX, DB are 0, so the depth-sum hypotheses (coherent for shared / local,
   orthogonal for prop, the deep transformer's `Deep.ods`) hold with zero quantities.

   What this shows: every hypothesis of `ResidualBase` and of the deep readings (`ResidualBase.toDeep`) is satisfiable
   on a growing depth ray, with the engine's exponents (multiplier depth^-1, depth sums [depth] / [depth/2]). It does
   not show that the propagated changes of a TRAINED stack are orthogonal. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleBundles.Restate
import TensorEngine.Proofs.RuleCheck.Witness

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp Claims

/-- The ray: the axis "depth" with rate 1. -/
abbrev rsA : Finset String := {"depth"}
def rsr : String → ℝ := fun _ => 1

theorem val_depth (q : ℚ) : val rsA rsr (Deep.depth q) = (q : ℝ) := by
  simp [val, rsA, rsr, Deep.depth, Exp.get]

/-- The number of blocks ⌈N⌉ + 1 and the stream width 1. -/
noncomputable def rsL : ℝ → ℕ := fun N => ⌈N⌉₊ + 1
def rsn : ℝ → ℕ := fun _ => 1

theorem sizeTheta_rsL : SizeTheta rsA rsr rsL (Deep.depth 1) := by
  refine ⟨1, 3, one_pos, by norm_num, fun N hN => ?_⟩
  rw [val_depth]
  simp only [rsL]
  have h1 := Nat.le_ceil N
  have h2 := Nat.ceil_lt_add_one (by linarith : (0 : ℝ) ≤ N)
  push_cast
  simp
  constructor <;> linarith

/-- The coins: one per block. -/
abbrev rsI (N : ℝ) := Fin (rsL N)
abbrev rsΩ (N : ℝ) : Type := rsI N → Bool

noncomputable instance (N : ℝ) : MeasureSpace (rsΩ N) := ⟨coins (rsI N)⟩
instance (N : ℝ) : IsProbabilityMeasure (volume : Measure (rsΩ N)) :=
  inferInstanceAs (IsProbabilityMeasure (coins (rsI N)))

/-- The witness's stack: start 1, branches the coins' signs, multiplier N^-1, no change. -/
noncomputable def rsData : ResData rsΩ rsn rsL where
  X := fun _ _ _ => 1
  B := fun N l ω _ => coin l ω
  DX := fun _ _ _ _ => 0
  DB := fun _ _ _ _ _ => 0
  kf := fun N => N ^ (-1 : ℝ)

theorem cross_const_coin (N : ℝ) (l : Fin (rsL N)) :
    ∫ ω, cross (fun _ : Fin (rsn N) => (1 : ℝ)) (fun _ : Fin (rsn N) => coin l ω) ∂(coins (rsI N)) = 0 := by
  have : ∀ ω : rsI N → Bool, cross (fun _ : Fin (rsn N) => (1 : ℝ)) (fun _ : Fin (rsn N) => coin l ω) = coin l ω := by
    intro ω
    have hc : ((Finset.univ : Finset (Fin (rsn N))).card : ℝ) = 1 := by rw [Finset.card_univ, Fintype.card_fin]; simp [rsn]
    have hc' : ((rsn N : ℕ) : ℝ) = 1 := by simp [rsn]
    simp only [cross, Finset.sum_const, nsmul_eq_mul, hc, hc', one_mul, div_one]
  simp_rw [this]
  exact integral_coin l

theorem cross_coin_coin (N : ℝ) (l l' : Fin (rsL N)) (h : l ≠ l') :
    ∫ ω, cross (fun _ : Fin (rsn N) => coin l ω) (fun _ : Fin (rsn N) => coin l' ω) ∂(coins (rsI N)) = 0 := by
  have : ∀ ω : rsI N → Bool, cross (fun _ : Fin (rsn N) => coin l ω) (fun _ : Fin (rsn N) => coin l' ω)
      = coin l ω * coin l' ω := by
    intro ω
    have hc : ((Finset.univ : Finset (Fin (rsn N))).card : ℝ) = 1 := by rw [Finset.card_univ, Fintype.card_fin]; simp [rsn]
    have hc' : ((rsn N : ℕ) : ℝ) = 1 := by simp [rsn]
    simp only [cross, Finset.sum_const, nsmul_eq_mul, hc, hc', one_mul, div_one]
  simp_rw [this]
  exact integral_coin_mul h

theorem cross_zero (m : ℕ) : cross (fun _ : Fin m => (0 : ℝ)) (fun _ : Fin m => (0 : ℝ)) = 0 := by
  simp [cross]

/-- **The witness of the base bundle** for the deep transformer's residual (k = depth^-1, d = depth). -/
noncomputable def rsBase : ResidualBase rsA rsr (Deep.depth (-1)) (Deep.depth 1) rsΩ rsn rsL where
  D := rsData
  hL := sizeTheta_rsL
  hk2 := ⟨1, fun N hN => by
    show (N ^ (-1 : ℝ)) ^ 2 ≤ 1 * N ^ (2 * val rsA rsr (Deep.depth (-1)))
    rw [val_depth, rpow_sq_eq (by linarith : (0 : ℝ) < N)]
    push_cast
    norm_num⟩
  hX2 := fun N i => MemLp.of_discrete
  hB2 := fun N l i => MemLp.of_discrete
  hDX2 := fun c N i => MemLp.of_discrete
  hDB2 := fun c N l i => MemLp.of_discrete
  horthX := fun N l => cross_const_coin N l
  horthB := fun N l l' h => cross_coin_coin N l l' h

/-- The orthogonality of the propagated changes (zero history: all changes vanish). -/
theorem rsBase_horthProp : ∀ N (l l' : Fin (rsL N)), l ≠ l' →
    ∫ ω, cross (fun i => rsBase.D.DB 2 N l ω i) (fun i => rsBase.D.DB 2 N l' ω i) = 0 := by
  intro N l l' _
  have : ∀ ω : rsΩ N, cross (fun i => rsBase.D.DB 2 N l ω i) (fun i => rsBase.D.DB 2 N l' ω i) = 0 := fun ω =>
    cross_zero _
  simp_rw [this]
  simp

/-- **The witness of `ResidualReal`** with the engine's deep readings (shared / local coherent L², prop orthogonal L). -/
noncomputable def rsWitness : ResidualReal rsA rsr (Deep.depth (-1)) (Deep.depth 1) Deep.ods rsΩ rsn rsL :=
  rsBase.toDeep rsBase_horthProp

/-- The derived bundle holds for the witness: `ResidualClaims` is satisfiable with growing depth. -/
theorem rsWitness_claims :
    ResidualClaims rsA rsr rsData.qx rsData.qb rsData.qz (Deep.depth (-1)) (Deep.depth 1) Deep.ods :=
  rsWitness.claims

end TensorEngine.Rules.Bundles
