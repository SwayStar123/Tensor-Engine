/- NON-VACUITY WITNESS for `AttendReal` (and so for `attend_claims_real` and the attention hypotheses of
   `attn_plain_adam_bounds_derived` / `deep_adam_bounds_derived`) on a GROWING ray (round 4).

   The ray: one axis "seq" with rate 1; the number of keys is T(N) = ⌈N⌉ + 1, so T grows like N (`SizeTheta`), the value
   dimension is d = 1. The law: one fair coin per (key, feature); the value V_kj is the Rademacher sign of the coin
   (k, j) (mean 0, second moment 1, distinct entries uncorrelated); the weights are the uniform row 1/T (a degenerate
   random row, deterministic hence independent of everything and spread: ms(P) = 1/T²). Zero training history: the
   changes dP, dV are 0 in every channel, so every product bound holds with K = 0.

   What this shows: every hypothesis of `AttendReal` (the size law `SizeTheta` for T, the probability row, L² values
   with a key-independent second moment 1, the P-weighted cross mass 0 ≤ ρ = 0, the value-independence bound with
   ρ⁺ = 0, the product bounds) is satisfiable on a growing ray. It does NOT show that a trained network meets the
   independence hypotheses; the weights are deterministic, so only the structural consistency of the hypotheses is
   witnessed (the Monte Carlo test checks random weights). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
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

/-- The ray: the axis "seq" with rate 1. -/
abbrev atA : Finset String := {"seq"}
def atr : String → ℝ := fun _ => 1

theorem val_seq (q : ℚ) : val atA atr (Attn.seq q) = (q : ℝ) := by
  simp [val, atA, atr, Attn.seq, Exp.get]

/-- The number of keys ⌈N⌉ + 1 and the value dimension 1. -/
noncomputable def atT : ℝ → ℕ := fun N => ⌈N⌉₊ + 1
def atd : ℝ → ℕ := fun _ => 1

theorem sizeTheta_atT {A : Finset String} {r : String → ℝ} (hv : val A r (Attn.seq 1) = 1) :
    SizeTheta A r atT (Attn.seq 1) := by
  refine ⟨1, 3, one_pos, by norm_num, fun N hN => ?_⟩
  rw [hv]
  simp only [atT]
  have h1 := Nat.le_ceil N
  have h2 := Nat.ceil_lt_add_one (by linarith : (0 : ℝ) ≤ N)
  push_cast
  simp
  constructor <;> linarith

theorem atT_pos (N : ℝ) : 0 < atT N := Nat.succ_pos _

/-- The coins: one per (key, feature). -/
abbrev atI (N : ℝ) := Fin (atT N) × Fin (atd N)
abbrev atΩ (N : ℝ) : Type := atI N → Bool

noncomputable instance (N : ℝ) : MeasureSpace (atΩ N) := ⟨coins (atI N)⟩
instance (N : ℝ) : IsProbabilityMeasure (volume : Measure (atΩ N)) :=
  inferInstanceAs (IsProbabilityMeasure (coins (atI N)))

theorem volume_atΩ (N : ℝ) : (volume : Measure (atΩ N)) = coins (atI N) := rfl

/-- The witness's attention row: uniform weights, Rademacher values, no change. -/
noncomputable def atData : AttendData atΩ atT atd where
  P := fun N _ _ => 1 / (atT N : ℝ)
  V := fun N ω k j => coin (k, j) ω
  DP := fun _ _ _ _ => 0
  DV := fun _ _ _ _ _ => 0

theorem ms_zero_vec (m : ℕ) : Ops.meanSquare m (fun _ : Fin m => (0 : ℝ)) = 0 := by
  simp [Ops.meanSquare_eq]

theorem avgMs_zero {T d : ℕ} : avgMs (fun (_ : Fin T) (_ : Fin d) => (0 : ℝ)) = 0 := by
  simp [avgMs, ms_zero_vec]

theorem prodBound_zero_left {α : Type*} [MeasureSpace α] [IsProbabilityMeasure (volume : Measure α)]
    (X Y : α → ℝ) (hX : ∀ ω, X ω = 0) : ProdBound X Y 0 := by
  refine ⟨?_, ?_⟩
  · simp [hX]
  · simp [hX]

theorem prodBound_zero_right {α : Type*} [MeasureSpace α] [IsProbabilityMeasure (volume : Measure α)]
    (X Y : α → ℝ) (hY : ∀ ω, Y ω = 0) : ProdBound X Y 0 := by
  refine ⟨?_, ?_⟩
  · simp [hY]
  · simp [hY]

/-- **The witness**: an `AttendReal` on the growing ray (any axes and rates along which the seq exponent has value 1),
    with the engine's exponents keys = eff = ag = seq 1. -/
noncomputable def atWitnessG (A : Finset String) (r : String → ℝ) (hv : val A r (Attn.seq 1) = 1) :
    AttendReal A r (Attn.seq 1) (Attn.seq 1) (Attn.seq 1) atΩ atT atd where
  D := atData
  hag := rfl
  hT := sizeTheta_atT hv
  hdpos := fun N _ => Nat.one_pos
  hP0 := fun N ω k => by
    show 0 ≤ 1 / (atT N : ℝ)
    positivity
  hP1 := fun N ω => by
    show ∑ _k : Fin (atT N), 1 / (atT N : ℝ) = 1
    have : (atT N : ℝ) ≠ 0 := by exact_mod_cast (atT_pos N).ne'
    simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    field_simp
  hPm := fun N k => aestronglyMeasurable_const
  hV2 := fun N k j => MemLp.of_discrete
  hind := fun N j => indepFun_const_left (fun _ : Fin (atT N) => 1 / (atT N : ℝ)) _
  s2 := fun _ _ => 1
  rho := fun _ _ => 0
  hdiag := fun N k j => by
    show ∫ ω, (coin (k, j) ω) ^ 2 ∂(coins (atI N)) = 1
    exact integral_coin_sq _
  hoff := fun N j => by
    refine le_of_eq (Finset.sum_eq_zero fun k _ => Finset.sum_eq_zero fun k' _ => ?_)
    by_cases h : k = k'
    · simp [h]
    · rw [if_neg h]
      have hne : ((k, j) : atI N) ≠ (k', j) := fun h' => h (Prod.mk.inj h').1
      have : ∫ ω, coin (k, j) ω * coin (k', j) ω ∂(coins (atI N)) = 0 := integral_coin_mul hne
      show _ * (∫ ω, coin (k, j) ω * coin (k', j) ω ∂(coins (atI N))) = 0
      rw [this, mul_zero]
  Km := 1
  hcommon := fun N hN => by
    have h0 := EQK_nonneg atΩ atT atd atData.V N hN
    simp only [le_refl, max_eq_left, Finset.sum_const_zero, zero_div, zero_mul]
    linarith
  K1 := 0
  K2 := 0
  K3 := 0
  p1 := fun c N => prodBound_zero_left _ _ fun ω => by
    show Ops.meanSquare (atT N) (fun _ => (0 : ℝ)) = 0
    exact ms_zero_vec _
  p2 := fun c N => prodBound_zero_right _ _ fun ω => by
    show avgMs (fun (_ : Fin (atT N)) (_ : Fin (atd N)) => (0 : ℝ)) = 0
    exact avgMs_zero
  p3 := fun c N => prodBound_zero_left _ _ fun ω => by
    show Ops.meanSquare (atT N) (fun _ => (0 : ℝ)) = 0
    exact ms_zero_vec _

/-- The witness on the single axis "seq". -/
noncomputable def atWitness : AttendReal atA atr (Attn.seq 1) (Attn.seq 1) (Attn.seq 1) atΩ atT atd :=
  atWitnessG atA atr (by simpa using val_seq 1)

/-- The derived bundle holds for the witness: `AttendClaims` is satisfiable with growing T. -/
theorem atWitness_claims :
    AttendClaims atA atr atData.qP atData.qV atData.qZ (Attn.seq 1) (Attn.seq 1) (Attn.seq 1) :=
  atWitness.claims

end TensorEngine.Rules.Bundles
