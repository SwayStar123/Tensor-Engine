/- The real objects of the NON-VACUITY WITNESS of `deep_adam_bounds_derived(_orth)` (round 4): on ONE probability space
   (one fair coin per attention (key, feature) and per block of each residual sublayer) the attention row, the attention
   sublayers' residual stack and the MLP sublayers' residual stack of a deep transformer, on the ray with axes "width"
   and "depth" (both rate 1): L = ⌈N⌉ + 1 blocks per sublayer (depth ~ N), one key (the engine's deep transformer has a
   fixed sequence: keys exponent 0), stream width 1, value dimension 1.

   * attention: weight 1 on the single key, value the Rademacher sign of its coin (zero training history);
   * residual 1: start 1, block l's branch the sign of its coin, multiplier N^-1 (depth^-1);
   * residual 2: start = residual 1's output, branches the signs of fresh coins, multiplier N^-1.

   Zero training history (every change is 0): the witness shows that the hypotheses are satisfiable on a growing depth
   ray with the engine's exponents, not that a trained network satisfies the independence / orthogonality ones. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleBundles.WitStatic
import TensorEngine.Proofs.RuleBundles.WitAttend

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp Claims

/-- The ray: axes "width" and "depth", rate 1. -/
abbrev dnA : Finset String := {"width", "depth"}
def dnr : String → ℝ := fun _ => 1

theorem dnr_nonneg : ∀ a, 0 ≤ dnr a := fun _ => zero_le_one

theorem val_dw (q : ℚ) : val dnA dnr (Deep.width q) = (q : ℝ) := by
  simp [val, dnA, dnr, Deep.width, Exp.get, Finset.sum_pair]

theorem val_dd (q : ℚ) : val dnA dnr (Deep.depth q) = (q : ℝ) := by
  simp [val, dnA, dnr, Deep.depth, Exp.get, Finset.sum_pair]

/-- Blocks per sublayer ⌈N⌉ + 1, one key, value dimension 1, stream width 1. -/
noncomputable def dnL : ℝ → ℕ := fun N => ⌈N⌉₊ + 1
def dnT : ℝ → ℕ := fun _ => 1
def dnd : ℝ → ℕ := fun _ => 1
def dnn : ℝ → ℕ := fun _ => 1

theorem sizeTheta_dnL : SizeTheta dnA dnr dnL (Deep.depth 1) := by
  refine ⟨1, 3, one_pos, by norm_num, fun N hN => ?_⟩
  rw [val_dd]
  simp only [dnL]
  have h1 := Nat.le_ceil N
  have h2 := Nat.ceil_lt_add_one (by linarith : (0 : ℝ) ≤ N)
  push_cast
  simp
  constructor <;> linarith

theorem dnL_pos (N : ℝ) : 0 < dnL N := Nat.succ_pos _

/-- The coins: the attention's (key, feature) pairs, then the first and second residual sublayers' blocks. -/
abbrev dnI (N : ℝ) := (Fin (dnT N) × Fin (dnd N)) ⊕ (Fin (dnL N) ⊕ Fin (dnL N))
abbrev dnΩ (N : ℝ) : Type := dnI N → Bool

noncomputable instance (N : ℝ) : MeasureSpace (dnΩ N) := ⟨coins (dnI N)⟩
instance (N : ℝ) : IsProbabilityMeasure (volume : Measure (dnΩ N)) :=
  inferInstanceAs (IsProbabilityMeasure (coins (dnI N)))

/-! ### the attention row -/

noncomputable def dnAtt : AttendData dnΩ dnT dnd where
  P := fun N _ _ => 1 / (dnT N : ℝ)
  V := fun N ω k j => coin (Sum.inl (k, j)) ω
  DP := fun _ _ _ _ => 0
  DV := fun _ _ _ _ _ => 0

/-- The attention witness on this space (keys exponent 0: one key, `SizeTheta` of a constant). -/
noncomputable def dnAttReal : AttendReal dnA dnr one one one dnΩ dnT dnd where
  D := dnAtt
  hag := rfl
  hT := sizeTheta_const 1 one_pos
  hdpos := fun N _ => Nat.one_pos
  hP0 := fun N ω k => by
    show 0 ≤ 1 / (dnT N : ℝ)
    positivity
  hP1 := fun N ω => by
    show ∑ _k : Fin (dnT N), 1 / (dnT N : ℝ) = 1
    have : (dnT N : ℝ) ≠ 0 := by simp [dnT]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  hPm := fun N k => aestronglyMeasurable_const
  hV2 := fun N k j => MemLp.of_discrete
  hind := fun N j => indepFun_const_left (fun _ : Fin (dnT N) => 1 / (dnT N : ℝ)) _
  s2 := fun _ _ => 1
  rho := fun _ _ => 0
  hdiag := fun N k j => by
    show ∫ ω, (coin (Sum.inl (k, j)) ω) ^ 2 ∂(coins (dnI N)) = 1
    exact integral_coin_sq _
  hoff := fun N j => by
    refine le_of_eq (Finset.sum_eq_zero fun k _ => Finset.sum_eq_zero fun k' _ => ?_)
    by_cases h : k = k'
    · simp [h]
    · rw [if_neg h]
      have hne : (Sum.inl (k, j) : dnI N) ≠ Sum.inl (k', j) := fun h' => h (Prod.mk.inj (Sum.inl.inj h')).1
      have : ∫ ω, coin (Sum.inl (k, j) : dnI N) ω * coin (Sum.inl (k', j) : dnI N) ω ∂(coins (dnI N)) = 0 :=
        integral_coin_mul hne
      show _ * (∫ ω, coin (Sum.inl (k, j) : dnI N) ω * coin (Sum.inl (k', j) : dnI N) ω ∂(coins (dnI N))) = 0
      rw [this, mul_zero]
  Km := 1
  hcommon := fun N hN => by
    have h0 := EQK_nonneg dnΩ dnT dnd dnAtt.V N hN
    simp only [le_refl, max_eq_left, Finset.sum_const_zero, zero_div, zero_mul]
    linarith
  K1 := 0
  K2 := 0
  K3 := 0
  p1 := fun c N => prodBound_zero_left _ _ fun ω => by
    show Ops.meanSquare (dnT N) (fun _ => (0 : ℝ)) = 0
    exact ms_zero_vec _
  p2 := fun c N => prodBound_zero_right _ _ fun ω => by
    show avgMs (fun (_ : Fin (dnT N)) (_ : Fin (dnd N)) => (0 : ℝ)) = 0
    exact avgMs_zero
  p3 := fun c N => prodBound_zero_left _ _ fun ω => by
    show Ops.meanSquare (dnT N) (fun _ => (0 : ℝ)) = 0
    exact ms_zero_vec _

/-! ### the two residual stacks -/

noncomputable def dnR1 : ResData dnΩ dnn dnL where
  X := fun _ _ _ => 1
  B := fun N l ω _ => coin (Sum.inr (Sum.inl l)) ω
  DX := fun _ _ _ _ => 0
  DB := fun _ _ _ _ _ => 0
  kf := fun N => N ^ (-1 : ℝ)

theorem dnR1_chg_zero (c : Fin 3) (N : ℝ) (ω : dnΩ N) (i : Fin (dnn N)) : dnR1.chg c N ω i = 0 := by
  rw [ResData.chg_eq]; simp [dnR1]

noncomputable def dnR2 : ResData dnΩ dnn dnL where
  X := dnR1.out
  B := fun N l ω _ => coin (Sum.inr (Sum.inr l)) ω
  DX := streamChg dnR1.chg
  DB := fun _ _ _ _ _ => 0
  kf := fun N => N ^ (-1 : ℝ)

theorem dnR2_DX_zero (c : Fin 3) (N : ℝ) (ω : dnΩ N) (i : Fin (dnn N)) : dnR2.DX c N ω i = 0 := by
  match c with
  | 0 => rfl
  | 1 => rfl
  | 2 => simp [dnR2, streamChg, dnR1_chg_zero]

theorem ms_const_vec (m : ℕ) (hm : m ≠ 0) (c : ℝ) : Ops.meanSquare m (fun _ : Fin m => c) = c ^ 2 := by
  have : (m : ℝ) ≠ 0 := by exact_mod_cast hm
  simp only [Ops.meanSquare_eq, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

theorem dnn_ne (N : ℝ) : dnn N ≠ 0 := by simp [dnn]

theorem cross_const_vec (m : ℕ) (hm : m ≠ 0) (a b : ℝ) :
    cross (fun _ : Fin m => a) (fun _ : Fin m => b) = a * b := by
  have : (m : ℝ) ≠ 0 := by exact_mod_cast hm
  simp only [cross, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

/-- The first residual's output: 1 + (Σ_l coin_l) N^-1 (entrywise `Ops.residualStack`). -/
theorem dnR1_out (N : ℝ) (ω : dnΩ N) (i : Fin (dnn N)) :
    dnR1.out N ω i = 1 + (∑ l : Fin (dnL N), coin (Sum.inr (Sum.inl l) : dnI N) ω) * N ^ (-1 : ℝ) := by
  simp [ResData.out, dnR1, Ops.residualStack_eq, Finset.sum_mul]

/-- The base bundle of the first residual. -/
noncomputable def dnBase1 : ResidualBase dnA dnr (Deep.depth (-1)) (Deep.depth 1) dnΩ dnn dnL where
  D := dnR1
  hL := sizeTheta_dnL
  hk2 := ⟨1, fun N hN => by
    show (N ^ (-1 : ℝ)) ^ 2 ≤ 1 * N ^ (2 * val dnA dnr (Deep.depth (-1)))
    rw [val_dd, rpow_sq_eq (by linarith : (0 : ℝ) < N)]
    push_cast
    norm_num⟩
  hX2 := fun N i => MemLp.of_discrete
  hB2 := fun N l i => MemLp.of_discrete
  hDX2 := fun c N i => MemLp.of_discrete
  hDB2 := fun c N l i => MemLp.of_discrete
  horthX := fun N l => by
    have : ∀ ω : dnΩ N, cross (fun i => dnR1.X N ω i) (fun i => dnR1.B N l ω i)
        = coin (Sum.inr (Sum.inl l) : dnI N) ω := fun ω => by
      simp only [dnR1]
      rw [cross_const_vec _ (dnn_ne N)]; ring
    simp_rw [this]
    exact integral_coin _
  horthB := fun N l l' h => by
    have : ∀ ω : dnΩ N, cross (fun i => dnR1.B N l ω i) (fun i => dnR1.B N l' ω i)
        = coin (Sum.inr (Sum.inl l) : dnI N) ω * coin (Sum.inr (Sum.inl l') : dnI N) ω := fun ω => by
      simp only [dnR1]
      rw [cross_const_vec _ (dnn_ne N)]
    simp_rw [this]
    exact integral_coin_mul (fun h' => h (Sum.inl.inj (Sum.inr.inj h')))

theorem dnBase1_horth : ∀ N (l l' : Fin (dnL N)), l ≠ l' →
    ∫ ω, cross (fun i => dnBase1.D.DB 2 N l ω i) (fun i => dnBase1.D.DB 2 N l' ω i) = 0 := by
  intro N l l' _
  have : ∀ ω : dnΩ N, cross (fun i => dnBase1.D.DB 2 N l ω i) (fun i => dnBase1.D.DB 2 N l' ω i) = 0 := fun ω => by
    simp [cross, dnBase1, dnR1]
  simp_rw [this]
  simp

/-- The base bundle of the second residual (its start is the first one's output). -/
noncomputable def dnBase2 : ResidualBase dnA dnr (Deep.depth (-1)) (Deep.depth 1) dnΩ dnn dnL where
  D := dnR2
  hL := sizeTheta_dnL
  hk2 := dnBase1.hk2
  hX2 := fun N i => MemLp.of_discrete
  hB2 := fun N l i => MemLp.of_discrete
  hDX2 := fun c N i => MemLp.of_discrete
  hDB2 := fun c N l i => MemLp.of_discrete
  horthX := fun N l => by
    have : ∀ ω : dnΩ N, cross (fun i => dnR2.X N ω i) (fun i => dnR2.B N l ω i)
        = coin (Sum.inr (Sum.inr l) : dnI N) ω
          + (∑ m : Fin (dnL N), coin (Sum.inr (Sum.inl m) : dnI N) ω * coin (Sum.inr (Sum.inr l) : dnI N) ω)
            * N ^ (-1 : ℝ) := fun ω => by
      have e : (fun i => dnR2.X N ω i) = fun _ : Fin (dnn N) =>
          1 + (∑ l : Fin (dnL N), coin (Sum.inr (Sum.inl l) : dnI N) ω) * N ^ (-1 : ℝ) := by
        funext i; exact dnR1_out N ω i
      rw [e]
      simp only [dnR2]
      rw [cross_const_vec _ (dnn_ne N), add_mul, one_mul]
      congr 1
      simp only [Finset.sum_mul]
      exact Finset.sum_congr rfl fun i _ => by ring
    simp_rw [this]
    have h1 : Integrable (fun ω : dnΩ N => coin (Sum.inr (Sum.inr l) : dnI N) ω) := Integrable.of_finite
    have h2 : Integrable (fun ω : dnΩ N =>
        (∑ m : Fin (dnL N), coin (Sum.inr (Sum.inl m) : dnI N) ω * coin (Sum.inr (Sum.inr l) : dnI N) ω)
          * N ^ (-1 : ℝ)) := Integrable.of_finite
    rw [integral_add h1 h2, integral_mul_const]
    have h3 : Integrable (fun ω : dnΩ N =>
        ∑ m : Fin (dnL N), coin (Sum.inr (Sum.inl m) : dnI N) ω * coin (Sum.inr (Sum.inr l) : dnI N) ω) :=
      Integrable.of_finite
    have h4 : ∀ m : Fin (dnL N), Integrable (fun ω : dnΩ N =>
        coin (Sum.inr (Sum.inl m) : dnI N) ω * coin (Sum.inr (Sum.inr l) : dnI N) ω) := fun m => Integrable.of_finite
    rw [integral_finset_sum _ fun m _ => h4 m]
    have h5 : ∀ m : Fin (dnL N), ∫ ω : dnΩ N, coin (Sum.inr (Sum.inl m) : dnI N) ω *
        coin (Sum.inr (Sum.inr l) : dnI N) ω = 0 := fun m =>
      integral_coin_mul (fun h => Sum.inl_ne_inr (Sum.inr.inj h))
    rw [Finset.sum_eq_zero (fun m _ => h5 m), zero_mul, add_zero]
    exact integral_coin _
  horthB := fun N l l' h => by
    have : ∀ ω : dnΩ N, cross (fun i => dnR2.B N l ω i) (fun i => dnR2.B N l' ω i)
        = coin (Sum.inr (Sum.inr l) : dnI N) ω * coin (Sum.inr (Sum.inr l') : dnI N) ω := fun ω => by
      simp only [dnR2]
      rw [cross_const_vec _ (dnn_ne N)]
    simp_rw [this]
    exact integral_coin_mul (fun h' => h (Sum.inr.inj (Sum.inr.inj h')))

theorem dnBase2_horth : ∀ N (l l' : Fin (dnL N)), l ≠ l' →
    ∫ ω, cross (fun i => dnBase2.D.DB 2 N l ω i) (fun i => dnBase2.D.DB 2 N l' ω i) = 0 := by
  intro N l l' _
  have : ∀ ω : dnΩ N, cross (fun i => dnBase2.D.DB 2 N l ω i) (fun i => dnBase2.D.DB 2 N l' ω i) = 0 := fun ω => by
    simp [cross, dnBase2, dnR2]
  simp_rw [this]
  simp

end TensorEngine.Rules.Bundles
