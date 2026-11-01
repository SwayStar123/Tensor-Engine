/- The deep transformer's residual sums with the engine's depth readings (round 4): `ResidualReal` for the dump's
   `Deep.ods` (shared, local and prop_grown: coherent L², prop: orthogonal L) from a base bundle with NO depth-sum
   hypothesis for the coherent channels, and the single orthogonality hypothesis of the change through the init maps. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleBundles.Real

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp

variable {A : Finset String} {r : String → ℝ}

theorem val_depth_half : val A r (Deep.depth (1 / 2)) = 1 / 2 * val A r (Deep.depth 1) := by
  have : Deep.depth (1 / 2) = Exp.smul (1 / 2) (Deep.depth 1) := by decide +kernel
  rw [this, val_smul]
  push_cast
  ring

/-- `hDsum_orth` for ONE channel (only that channel's changes need to be orthogonal). -/
theorem hDsum_orth_ch {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    {n Lb : ℝ → ℕ} (D : ResData Ω n Lb) (hLpos : ∀ N : ℝ, 1 ≤ N → 0 < Lb N)
    (hDB2 : ∀ c N l i, MemLp (fun ω => D.DB c N l ω i) 2) (c : Fin 4)
    (horth : ∀ N l l', l ≠ l' → ∫ ω, cross (fun i => D.DB c N l ω i) (fun i => D.DB c N l' ω i) = 0) (N : ℝ)
    (hN : 1 ≤ N) :
    ∫ ω, Ops.meanSquare (n N) (fun i => ∑ l, D.DB c N l ω i) = (Lb N : ℝ) * EQL Ω n Lb (D.DB c) N := by
  have hLN : (0 : ℝ) < Lb N := by exact_mod_cast hLpos N hN
  rw [ms_sum_orth (fun l i ω => D.DB c N l ω i) (fun l i => hDB2 c N l i) (horth N)]
  unfold EQL; field_simp

/-- The depth sums per channel for the deep transformer: shared, local and prop_grown coherent (L²), prop
    orthogonal (L). -/
def deepDsum (Lb : ℝ → ℕ) : Fin 4 → ℝ → ℝ
  | 2 => fun N => (Lb N : ℝ)
  | _ => fun N => (Lb N : ℝ) ^ 2

/-- Everything of a `ResidualReal` but the depth sums. -/
structure ResidualBase (A : Finset String) (r : String → ℝ) (k d : Exp) (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)]
    [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] (n Lb : ℝ → ℕ) where
  D : ResData Ω n Lb
  hL : SizeTheta A r Lb d
  hk2 : Upper A r (fun N => D.kf N ^ 2) k
  hX2 : ∀ N i, MemLp (fun ω => D.X N ω i) 2
  hB2 : ∀ N l i, MemLp (fun ω => D.B N l ω i) 2
  hDX2 : ∀ c N i, MemLp (fun ω => D.DX c N ω i) 2
  hDB2 : ∀ c N l i, MemLp (fun ω => D.DB c N l ω i) 2
  horthX : ∀ N l, ∫ ω, cross (fun i => D.X N ω i) (fun i => D.B N l ω i) = 0
  horthB : ∀ N l l', l ≠ l' → ∫ ω, cross (fun i => D.B N l ω i) (fun i => D.B N l' ω i) = 0

/-- **The deep residual (L of order depth, any multiplier scale k) with the engine's readings**: shared / local /
    prop_grown coherent (no hypothesis), prop orthogonal (`horthProp`: E cross(ΔB_l, ΔB_l') = 0 for the change through
    the init maps, l ≠ l'). -/
def ResidualBase.toDeep {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    {k : Exp} {n Lb : ℝ → ℕ} (R : ResidualBase A r k (Deep.depth 1) Ω n Lb)
    (horthProp : ∀ N l l', l ≠ l' → ∫ ω, cross (fun i => R.D.DB 2 N l ω i) (fun i => R.D.DB 2 N l' ω i) = 0) :
    ResidualReal A r k (Deep.depth 1) Deep.ods Ω n Lb where
  D := R.D
  hL := R.hL
  hk2 := R.hk2
  hX2 := R.hX2
  hB2 := R.hB2
  hDX2 := R.hDX2
  hDB2 := R.hDB2
  horthX := R.horthX
  horthB := R.horthB
  Dsum := deepDsum Lb
  hDnn := fun c N _ => by
    match c with
    | 0 => exact sq_nonneg _
    | 1 => exact sq_nonneg _
    | 2 => exact Nat.cast_nonneg _
    | 3 => exact sq_nonneg _
  hDups := fun c => by
    match c with
    | 0 => exact upperSum_coherent R.hL.upper'
    | 1 => exact upperSum_coherent R.hL.upper'
    | 2 => exact upperSum_orth R.hL.upper' val_depth_half
    | 3 => exact upperSum_coherent R.hL.upper'
  hDsum := fun c N hN => by
    match c with
    | 0 => exact hDsum_coherent R.D (fun N hN => Nat.cast_pos.1 (R.hL.pos N hN)) R.hDB2 0 N hN
    | 1 => exact hDsum_coherent R.D (fun N hN => Nat.cast_pos.1 (R.hL.pos N hN)) R.hDB2 1 N hN
    | 2 => exact (hDsum_orth_ch R.D (fun N hN => Nat.cast_pos.1 (R.hL.pos N hN)) R.hDB2 2 horthProp N hN).le
    | 3 => exact hDsum_coherent R.D (fun N hN => Nat.cast_pos.1 (R.hL.pos N hN)) R.hDB2 3 N hN

end TensorEngine.Rules.Bundles
