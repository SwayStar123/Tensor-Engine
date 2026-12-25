/- A certified bound of a program slot over an interval: |g| ≤ num/den on [a, b]·2^−P, by bisection; a cell passes
   when the value's enclosure at its midpoint plus the slope's enclosure (`Core/Program.lean` jets) times the half
   width is within the bound. Verifies the declared Lipschitz constants of `act_lipschitz_declared`
   (`Proofs/ActLower/SlopeActs.lean`): g is the activation's derivative. -/
import Mathlib.Analysis.Calculus.MeanValue
import TensorEngine.Proofs.Core.Program

namespace TensorEngine.ActLower

open TensorEngine.Core.Interval

/-- One cell: |g(m)| + sup |g′| (b − m) ≤ num/den, m the midpoint rounded down. -/
def cellOk (p : List Instr) (k num den : Nat) (a b : Int) : Bool :=
  let m := (a + b) / 2
  match (ivalOps [] ⟨m, m⟩).outs p [k], (jetIOps [] ⟨a, b⟩).outs p [k] with
  | some [V], some [A] =>
    Ival.leB ((V.mag * Ival.pow2 P + A.d1.mag * (b - m)) * den) (num * (Ival.pow2 P * Ival.pow2 P))
  | _, _ => false

/-- Bisect until every cell passes, at most `n` levels deep. -/
def slopeOk (p : List Instr) (k num den : Nat) : Nat → Int → Int → Bool
  | 0, a, b => cellOk p k num den a b
  | n + 1, a, b =>
    cellOk p k num den a b || (slopeOk p k num den n a ((a + b) / 2) && slopeOk p k num den n ((a + b) / 2) b)

/-- The parameter-free programs' parameters. -/
def noParams : ℕ → ℝ := fun _ => 0

lemma inBox_nil : InBox [] noParams := fun i => by
  cases i <;> exact Ival.mem_zero

lemma pow2_cast : ((Ival.pow2 P : ℤ) : ℝ) = 2 ^ P := by
  simp [Ival.pow2]

theorem cellOk_sound {p : List Instr} {k num den : ℕ} {a b : ℤ} (hden : 0 < den)
    (h : cellOk p k num den a b = true) {x : ℝ} (hx : (a : ℝ) / 2 ^ P ≤ x ∧ x ≤ (b : ℝ) / 2 ^ P) :
    |denote p k noParams x| ≤ (num : ℝ) / den := by
  have hp : (0 : ℝ) < 2 ^ P := by positivity
  dsimp only [cellOk] at h
  split at h
  swap
  · exact absurd h (by simp)
  rename_i V A hV hA
  obtain ⟨F, hF, hFm⟩ := ival_mem inBox_nil hV
  obtain ⟨H, hH, hHm⟩ := jet_mem inBox_nil hA
  simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hF hH
  subst hF hH
  set m : ℤ := (a + b) / 2 with hm
  have hab : a ≤ b := by
    have : (a : ℝ) / 2 ^ P ≤ (b : ℝ) / 2 ^ P := hx.1.trans hx.2
    exact_mod_cast (div_le_div_iff_of_pos_right hp).1 this
  have hma : a ≤ m := by omega
  have hmb : m ≤ b := by omega
  have hmid : m - a ≤ b - m := by omega
  have hmX : Ival.Mem ⟨a, b⟩ ((m : ℝ) / 2 ^ P) :=
    ⟨(div_le_div_iff_of_pos_right hp).2 (by exact_mod_cast hma),
      (div_le_div_iff_of_pos_right hp).2 (by exact_mod_cast hmb)⟩
  have hVm := Ival.abs_le_mag (hFm k (by simp) ((m : ℝ) / 2 ^ P) ⟨le_refl _, le_refl _⟩)
  have hJ := hHm k (by simp)
  have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le (f := denote p k noParams)
    (f' := deriv1 p k noParams) (s := Set.Icc ((a : ℝ) / 2 ^ P) ((b : ℝ) / 2 ^ P))
    (C := ((H k).d1.mag : ℝ) / 2 ^ P) (x := (m : ℝ) / 2 ^ P) (y := x)
    (fun y hy => (hJ y hy).2.2.2.1.hasDerivWithinAt)
    (fun y hy => by simpa [Real.norm_eq_abs] using Ival.abs_le_mag (hJ y hy).2.1)
    (convex_Icc _ _) hmX hx
  rw [Real.norm_eq_abs, Real.norm_eq_abs] at hmv
  have hw : |x - (m : ℝ) / 2 ^ P| ≤ ((b - m : ℤ) : ℝ) / 2 ^ P := by
    have h1 : ((m - a : ℤ) : ℝ) / 2 ^ P ≤ ((b - m : ℤ) : ℝ) / 2 ^ P :=
      (div_le_div_iff_of_pos_right hp).2 (by exact_mod_cast hmid)
    push_cast at h1 ⊢
    rw [abs_le]
    constructor <;> linarith [hx.1, hx.2, sub_div (m : ℝ) a (2 ^ P), sub_div (b : ℝ) m (2 ^ P)]
  have hC : (0 : ℝ) ≤ ((H k).d1.mag : ℝ) / 2 ^ P := (abs_nonneg _).trans (Ival.abs_le_mag (hJ x hx).2.1)
  have hle := (Ival.leB_iff _ _).1 h
  have hR : ((((F k).mag * Ival.pow2 P + (H k).d1.mag * (b - m)) * den : ℤ) : ℝ)
      ≤ ((num * (Ival.pow2 P * Ival.pow2 P) : ℤ) : ℝ) := by exact_mod_cast hle
  push_cast [pow2_cast] at hR
  have hd : (0 : ℝ) < den := by exact_mod_cast hden
  have hsum : |denote p k noParams x| ≤ ((F k).mag : ℝ) / 2 ^ P + ((H k).d1.mag : ℝ) / 2 ^ P *
      (((b - m : ℤ) : ℝ) / 2 ^ P) := by
    have habs : |denote p k noParams x| ≤ |denote p k noParams ((m : ℝ) / 2 ^ P)| +
        |denote p k noParams x - denote p k noParams ((m : ℝ) / 2 ^ P)| := by
      have := abs_add_le (denote p k noParams ((m : ℝ) / 2 ^ P))
        (denote p k noParams x - denote p k noParams ((m : ℝ) / 2 ^ P))
      simpa using this
    have := mul_le_mul_of_nonneg_left hw hC
    linarith
  refine hsum.trans ?_
  rw [le_div_iff₀ hd, div_mul_div_comm, div_add_div _ _ hp.ne' (mul_pos hp hp).ne', div_mul_eq_mul_div,
    div_le_iff₀ (mul_pos hp (mul_pos hp hp))]
  push_cast
  nlinarith [hR, hp]

/-- A passing bisection bounds slot k on the whole interval. -/
theorem slopeOk_sound {p : List Instr} {k num den : ℕ} (hden : 0 < den) :
    ∀ (n : ℕ) {a b : ℤ}, slopeOk p k num den n a b = true →
      ∀ {x : ℝ}, (a : ℝ) / 2 ^ P ≤ x ∧ x ≤ (b : ℝ) / 2 ^ P → |denote p k noParams x| ≤ (num : ℝ) / den
  | 0, _, _, h, _, hx => cellOk_sound hden h hx
  | n + 1, a, b, h, x, hx => by
    simp only [slopeOk, Bool.or_eq_true, Bool.and_eq_true] at h
    rcases h with h | ⟨hl, hr⟩
    · exact cellOk_sound hden h hx
    · rcases le_total x ((((a + b) / 2 : ℤ) : ℝ) / 2 ^ P) with hm | hm
      · exact slopeOk_sound hden n hl ⟨hx.1, hm⟩
      · exact slopeOk_sound hden n hr ⟨hm, hx.2⟩

end TensorEngine.ActLower
