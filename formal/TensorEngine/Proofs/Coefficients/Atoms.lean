/- Real semantics of the coefficient expressions (`Expr.eval`) and the enclosure of each irrational constant and atom
kind: π (`pi_mem`, Mathlib's decimal bounds) and sqrt (`atomOk_sound`). The checker itself is in
Proofs/Coefficients/Check.lean; its soundness (`coefficient_certificate_identity_holds`) in Proofs/Coefficients.lean. -/
import Mathlib
import TensorEngine.Proofs.Coefficients.Check
import TensorEngine.Proofs.ActLower.Brackets

namespace TensorEngine.Coefficients

/-- `x ∈ [lo, hi]` over the reals. -/
def Interval.Mem (a : Interval) (x : ℝ) : Prop := (a.lo : ℝ) ≤ x ∧ x ≤ (a.hi : ℝ)

/-- The function an atom kind stands for. -/
noncomputable def Atom.eval : Atom → ℝ → ℝ
  | .sqrt => Real.sqrt
  | .gauss m => m.eval

/-- The real value of an expression at the constants θ (`inv` is Mathlib's: 0⁻¹ = 0; the checker never accepts an
`inv` of an interval containing 0). An atom's carried enclosure plays no role in its value. -/
noncomputable def Expr.eval (θ : ℕ → ℝ) : Expr → ℝ
  | .lit q => q
  | .theta i => θ i
  | .add a b => a.eval θ + b.eval θ
  | .mul a b => a.eval θ * b.eval θ
  | .neg a => -(a.eval θ)
  | .inv a => (a.eval θ)⁻¹
  | .pi => Real.pi
  | .atom k a _ => k.eval (a.eval θ)

/-- θ lies in the box: each constant with an interval in its interval. -/
def InBox (box : List Interval) (θ : ℕ → ℝ) : Prop := ∀ (i : ℕ) (h : i < box.length), box[i].Mem (θ i)

/-- `k` constants as a function of the index (0 past the end). -/
def extend {k : ℕ} (θ : Fin k → ℝ) : ℕ → ℝ := fun i => if h : i < k then θ ⟨i, h⟩ else 0

/-- The expression only uses constants `< k`, and at θ every inverse's argument is nonzero and every sqrt's argument
positive (where the expression is a composition of analytic maps). -/
def Expr.Regular (k : ℕ) (θ : ℕ → ℝ) : Expr → Prop
  | .lit _ => True
  | .theta i => i < k
  | .add a b => a.Regular k θ ∧ b.Regular k θ
  | .mul a b => a.Regular k θ ∧ b.Regular k θ
  | .neg a => a.Regular k θ
  | .inv a => a.Regular k θ ∧ a.eval θ ≠ 0
  | .pi => True
  | .atom .sqrt a _ => a.Regular k θ ∧ 0 < a.eval θ
  | .atom (.gauss _) _ _ => False      -- parametric Gaussian integrals: analyticity not covered

/-- π ∈ [3.141592, 3.141593] (`Real.pi_gt_d6`, `Real.pi_lt_d6`). -/
theorem pi_mem : piInterval.Mem Real.pi := by
  have h1 := Real.pi_gt_d6
  have h2 := Real.pi_lt_d6
  constructor
  · simp only [piInterval]
    push_cast
    norm_num at h1 ⊢
    linarith
  · simp only [piInterval]
    push_cast
    norm_num at h2 ⊢
    linarith

/-- An atom enclosure that passes `atomOk` holds at every point of the argument's interval. -/
theorem atomOk_sound (k : Atom) (arg out : Interval) (h : atomOk k arg out = true) (x : ℝ) (hx : arg.Mem x) :
    out.Mem (k.eval x) := by
  cases k with
  | sqrt =>
    simp only [atomOk, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨hlo, hhi0⟩, hhi⟩ := h
    obtain ⟨hx1, hx2⟩ := hx
    simp only [Atom.eval]
    constructor
    · rcases hlo with hlo | hlo
      · have : ((out.lo : ℚ) : ℝ) ≤ 0 := by exact_mod_cast hlo
        exact this.trans (Real.sqrt_nonneg x)
      · rcases le_or_gt out.lo 0 with h0 | h0
        · have : ((out.lo : ℚ) : ℝ) ≤ 0 := by exact_mod_cast h0
          exact this.trans (Real.sqrt_nonneg x)
        · have h0' : (0 : ℝ) < (out.lo : ℝ) := by exact_mod_cast h0
          have hsq : ((out.lo : ℝ)) ^ 2 ≤ x := by
            have : ((out.lo * out.lo : ℚ) : ℝ) ≤ (arg.lo : ℝ) := by exact_mod_cast hlo
            push_cast at this
            nlinarith
          exact Real.le_sqrt_of_sq_le hsq
    · have hh : (0 : ℝ) ≤ (out.hi : ℝ) := by exact_mod_cast hhi0
      have hx' : x ≤ (out.hi : ℝ) ^ 2 := by
        have : ((arg.hi : ℚ) : ℝ) ≤ ((out.hi * out.hi : ℚ) : ℝ) := by exact_mod_cast hhi
        push_cast at this
        nlinarith
      calc Real.sqrt x ≤ Real.sqrt ((out.hi : ℝ) ^ 2) := Real.sqrt_le_sqrt hx'
        _ = (out.hi : ℝ) := Real.sqrt_sq hh
  | gauss m =>
    simp only [atomOk] at h
    exact ActLower.bracketOk_sound m arg.lo arg.hi out.lo out.hi h x hx.1 hx.2

end TensorEngine.Coefficients
