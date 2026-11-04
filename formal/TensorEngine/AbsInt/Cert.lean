/- The abstract value of a tensor: the exponent the engine's rule computes, with explicit constants, a width
   threshold and the stated assumptions it rests on (a certificate), and what it means for a quantity (`Holds`). -/
import TensorEngine.Proofs.RuleCheck.Scale

namespace TensorEngine.AbsInt

open Rules Exp

/-- A result's type: two-sided, one-sided, resting on stated assumptions, or not derived (naming what is missing). -/
inductive Outcome
  | exact
  | bounded
  | conditional (stated : List String)
  | unknown (missing : String)

/-- A tensor's certificate: exponent, upper constant `hi`, lower constant `lo` (`some`: two-sided), width threshold
    `N0`, and the names of the stated assumptions (`assumptions.py`) it rests on. -/
structure Cert where
  exp : Exp
  hi : ℝ
  lo : Option ℝ
  N0 : ℝ
  stated : List String := []

/-- The certificate of exponent `e` with constants `(hi, lo, N0)`. -/
def Cert.of (e : Exp) (k : ℝ × Option ℝ × ℝ) (stated : List String) : Cert := ⟨e, k.1, k.2.1, k.2.2, stated⟩

/-- A certificate's outcome (`none`: no transfer applied). -/
def Cert.outcome : Option Cert → Outcome
  | none => .unknown "no transfer"
  | some c => if c.stated.isEmpty then (if c.lo.isSome then .exact else .bounded) else .conditional c.stated

variable (A : Finset String) (r : String → ℝ)

/-- `q` lies within the certificate beyond its threshold: `q N ≤ hi N^(2 val exp)`, and `≥ lo N^(2 val exp)` with
    `lo > 0` when declared. -/
def Holds (q : ℝ → ℝ) (c : Cert) : Prop :=
  (∀ l, c.lo = some l → 0 < l) ∧ ∀ N : ℝ, 1 ≤ N → c.N0 ≤ N →
    q N ≤ c.hi * N ^ (2 * val A r c.exp) ∧ ∀ l, c.lo = some l → l * N ^ (2 * val A r c.exp) ≤ q N

variable {A r}

/-- A certificate gives the rule model's `Upper` scale once `q` is bounded below the threshold. -/
theorem Holds.upper {q : ℝ → ℝ} {c : Cert} (h : Holds A r q c) {B : ℝ}
    (hB : ∀ N : ℝ, 1 ≤ N → N < c.N0 → q N ≤ B) : Upper A r q c.exp := by
  set x := 2 * val A r c.exp
  set m := min 1 (max c.N0 1 ^ x)
  have hm : 0 < m := lt_min one_pos (Real.rpow_pos_of_pos (lt_of_lt_of_le one_pos (le_max_right _ _)) _)
  refine ⟨max c.hi (max B 0 / m), fun N hN => ?_⟩
  have hp : 0 ≤ N ^ x := Real.rpow_nonneg (by linarith) _
  by_cases hN0 : c.N0 ≤ N
  · exact (h.2 N hN hN0).1.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) hp)
  replace hN0 := not_le.mp hN0
  have hmN : m ≤ N ^ x := by
    rcases le_or_gt 0 x with hx | hx
    · exact (min_le_left _ _).trans (Real.one_le_rpow hN hx)
    · exact (min_le_right _ _).trans
        (Real.rpow_le_rpow_of_nonpos (by linarith) (hN0.le.trans (le_max_left _ _)) hx.le)
  calc q N ≤ max B 0 := (hB N hN hN0).trans (le_max_left _ _)
    _ = max B 0 / m * m := by field_simp
    _ ≤ max B 0 / m * N ^ x := mul_le_mul_of_nonneg_left hmN (div_nonneg (le_max_right _ _) hm.le)
    _ ≤ max c.hi (max B 0 / m) * N ^ x := mul_le_mul_of_nonneg_right (le_max_right _ _) hp

/-- A certificate with weaker constants (larger `hi` and `N0`, smaller positive `lo` or none) still holds. -/
theorem Holds.mono {q : ℝ → ℝ} {c c' : Cert} (h : Holds A r q c) (he : c'.exp = c.exp) (hhi : c.hi ≤ c'.hi)
    (hN0 : c.N0 ≤ c'.N0) (hlo : ∀ l, c'.lo = some l → 0 < l ∧ ∃ l', c.lo = some l' ∧ l ≤ l') :
    Holds A r q c' := by
  refine ⟨fun l hl => (hlo l hl).1, fun N hN hN' => ?_⟩
  obtain ⟨hu, hl⟩ := h.2 N hN (hN0.trans hN')
  have hp : 0 ≤ N ^ (2 * val A r c.exp) := Real.rpow_nonneg (by linarith) _
  rw [he]
  refine ⟨hu.trans (mul_le_mul_of_nonneg_right hhi hp), fun l hl' => ?_⟩
  obtain ⟨-, l', hl'', hll⟩ := hlo l hl'
  exact (mul_le_mul_of_nonneg_right hll hp).trans (hl l' hl'')

/-- An `exact` certificate is two-sided beyond its threshold, with a positive lower constant. -/
theorem Holds.exact {q : ℝ → ℝ} {c : Cert} (h : Holds A r q c) (ho : Cert.outcome (some c) = .exact) :
    ∃ l, 0 < l ∧ ∀ N : ℝ, 1 ≤ N → c.N0 ≤ N →
      l * N ^ (2 * val A r c.exp) ≤ q N ∧ q N ≤ c.hi * N ^ (2 * val A r c.exp) := by
  simp only [Cert.outcome] at ho
  split_ifs at ho with hs hl
  obtain ⟨l, hl'⟩ := Option.isSome_iff_exists.mp hl
  exact ⟨l, h.1 l hl', fun N hN hN0 => ⟨(h.2 N hN hN0).2 l hl', (h.2 N hN hN0).1⟩⟩

end TensorEngine.AbsInt
