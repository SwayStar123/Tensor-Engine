/- The real attention row and the real residual stack as bundles of hypotheses (round 4): everything the derivations
   `attendClaims_of_real` / `residualClaims_of_real` assume, in one structure each, with the derived claim bundle as a
   field-free theorem. Used by the restated rule-level theorems (Restate.lean). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleBundles.AttendClaims
import TensorEngine.Proofs.RuleBundles.ResidualClaims

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- A real attention row with random weights and every hypothesis of `attendClaims_of_real`:
    the weights a random probability row independent of the values (`hind`), the values in L² with key-independent
    second moments `s2` and P-weighted cross mass Σ_{k≠k'} E[P_k P_k'] E[V_kj V_k'j] at most `rho` (the
    value-independence assumption, `hcommon`: the common part ρ⁺ is at most Km N^-eff of the second moment), the products of the random mean squares of the change terms
    (`p1`, `p2`, `p3`: independence or concentration). -/
structure AttendReal (A : Finset String) (r : String → ℝ) (keys eff ag : Exp) (Ω : ℝ → Type)
    [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] (T d : ℝ → ℕ) where
  D : AttendData Ω T d
  hag : ag = keys
  hT : SizeTheta A r T keys
  hdpos : ∀ N : ℝ, 1 ≤ N → 0 < d N
  hP0 : ∀ N ω k, 0 ≤ D.P N ω k
  hP1 : ∀ N ω, ∑ k, D.P N ω k = 1
  hPm : ∀ N k, AEStronglyMeasurable (fun ω => D.P N ω k) volume
  hV2 : ∀ N k j, MemLp (fun ω => D.V N ω k j) 2
  hind : ∀ N j, IndepFun (fun ω k => D.P N ω k) (fun ω k => D.V N ω k j)
  s2 : ∀ N, Fin (d N) → ℝ
  rho : ∀ N, Fin (d N) → ℝ
  hdiag : ∀ N k j, ∫ ω, (D.V N ω k j) ^ 2 = s2 N j
  hoff : ∀ N j, ∑ k, ∑ k', (if k = k' then 0 else
    (∫ ω, D.P N ω k * D.P N ω k') * ∫ ω, D.V N ω k j * D.V N ω k' j) ≤ rho N j
  Km : ℝ
  hcommon : ∀ N : ℝ, 1 ≤ N → (∑ j, max (rho N j) 0) / d N * N ^ val A r eff ≤ Km * EQK Ω T d D.V N
  K1 : ℝ
  K2 : ℝ
  K3 : ℝ
  p1 : ∀ c N, ProdBound (fun ω => Ops.meanSquare (T N) (D.DP c N ω)) (fun ω => avgMs (D.V N ω)) K1
  p2 : ∀ c N, ProdBound (fun ω => Ops.meanSquare (T N) (D.P N ω)) (fun ω => avgMs (D.DV c N ω)) K2
  p3 : ∀ c N, ProdBound (fun ω => Ops.meanSquare (T N) (D.DP c N ω)) (fun ω => avgMs (D.DV c N ω)) K3

/-- The derived bundle. -/
theorem AttendReal.claims {keys eff ag : Exp} {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]
    [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {T d : ℝ → ℕ} (R : AttendReal A r keys eff ag Ω T d) :
    AttendClaims A r R.D.qP R.D.qV R.D.qZ keys eff ag :=
  attendClaims_of_real R.hag R.D R.hT R.hdpos R.hP0 R.hP1 R.hPm R.hV2 R.hind R.s2 R.rho R.hdiag
    R.hoff R.Km R.hcommon R.K1 R.K2 R.K3 R.p1 R.p2 R.p3

/-- A real residual stack over L = c_L N^d blocks and every hypothesis of `residualClaims_of_real`: the branches
    orthogonal to the start and to each other (forward, claims.RESIDUAL_FORWARD), and each channel's depth sum
    bounded by `Dsum` times the blocks' average (`hDsum`), `Dsum` of the scale the engine's `sum_gains` gives
    (`hDups`). -/
structure ResidualReal (A : Finset String) (r : String → ℝ) (k d : Exp) (ods : Fin 3 → List Exp) (Ω : ℝ → Type)
    [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] (n Lb : ℝ → ℕ) where
  D : ResData Ω n Lb
  hL : SizeTheta A r Lb d
  hk2 : Upper A r (fun N => D.kf N ^ 2) k
  hX2 : ∀ N i, MemLp (fun ω => D.X N ω i) 2
  hB2 : ∀ N l i, MemLp (fun ω => D.B N l ω i) 2
  hDX2 : ∀ c N i, MemLp (fun ω => D.DX c N ω i) 2
  hDB2 : ∀ c N l i, MemLp (fun ω => D.DB c N l ω i) 2
  horthX : ∀ N l, ∫ ω, cross (fun i => D.X N ω i) (fun i => D.B N l ω i) = 0
  horthB : ∀ N l l', l ≠ l' → ∫ ω, cross (fun i => D.B N l ω i) (fun i => D.B N l' ω i) = 0
  Dsum : Fin 3 → ℝ → ℝ
  hDnn : ∀ c, Nonneg (Dsum c)
  hDups : ∀ c, UpperSum A r (Dsum c) (ods c)
  hDsum : ∀ c (N : ℝ), 1 ≤ N →
    ∫ ω, Ops.meanSquare (n N) (fun i => ∑ l, D.DB c N l ω i) ≤ Dsum c N * EQL Ω n Lb (D.DB c) N

theorem ResidualReal.claims {k d : Exp} {ods : Fin 3 → List Exp} {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]
    [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {n Lb : ℝ → ℕ} (R : ResidualReal A r k d ods Ω n Lb) :
    ResidualClaims A r R.D.qx R.D.qb R.D.qz k d ods :=
  residualClaims_of_real R.D R.hL R.hk2 R.hX2 R.hB2 R.hDX2 R.hDB2 R.horthX R.horthB R.Dsum R.hDnn
    R.hDups R.hDsum

/-! ### the engine's depth-sum scales -/

/-- The coherent reading's scale: L² ≤ c² N^(2 val d) is of the scale of the sum [d] (L a count of order N^d). -/
theorem upperSum_coherent {d : Exp} {Lb : ℝ → ℕ} (hL : SizeUpper A r Lb d) :
    UpperSum A r (fun N => (Lb N : ℝ) ^ 2) [d] := by
  obtain ⟨c2, hc2, h⟩ := hL
  refine ⟨c2 ^ 2, fun N hN => ?_⟩
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
  calc (Lb N : ℝ) ^ 2 ≤ (c2 * N ^ val A r d) ^ 2 := pow_le_pow_left₀ (Nat.cast_nonneg _) (h N hN) 2
    _ = c2 ^ 2 * N ^ (2 * val A r d) := by rw [mul_pow, rpow_sq_eq (by linarith : (0 : ℝ) < N)]

/-- The orthogonal reading's scale: L ≤ c N^(val d) is of the scale of the sum [d'] when val d' = val d / 2. -/
theorem upperSum_orth {d d' : Exp} {Lb : ℝ → ℕ} (hL : SizeUpper A r Lb d)
    (hd' : val A r d' = 1 / 2 * val A r d) : UpperSum A r (fun N => (Lb N : ℝ)) [d'] := by
  obtain ⟨c2, hc2, h⟩ := hL
  refine ⟨c2, fun N hN => ?_⟩
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
  rw [hd', show 2 * (1 / 2 * val A r d) = val A r d by ring]
  exact h N hN

end TensorEngine.Rules.Bundles
