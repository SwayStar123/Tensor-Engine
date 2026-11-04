/- The abstract value of a tensor: the exponent the engine's rule computes, with explicit constants, a width
   threshold and the stated assumptions it rests on (a certificate), and what it means for a quantity (`Holds`). -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import TensorEngine.Proofs.RuleCheck.Exp

namespace TensorEngine.AbsInt

open Rules Exp

/-- A result's type: derived (two-sided or one-sided; resting on the stated assumptions, unconditional when none),
    or not derived, naming what is missing. -/
inductive Outcome
  | known (twoSided : Bool) (stated : List String)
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

/-- A tensor's outcome (`error m`: UNKNOWN, `m` the reason). -/
def Cert.outcome : Except String Cert → Outcome
  | .error m => .unknown m
  | .ok c => .known c.lo.isSome c.stated

variable (A : Finset String) (r : String → ℝ)

/-- `q` lies within the certificate beyond its threshold: `q N ≤ hi N^(2 val exp)`, and `≥ lo N^(2 val exp)` with
    `lo > 0` when declared. -/
def Holds (q : ℝ → ℝ) (c : Cert) : Prop :=
  (∀ l, c.lo = some l → 0 < l) ∧ ∀ N : ℝ, 1 ≤ N → c.N0 ≤ N →
    q N ≤ c.hi * N ^ (2 * val A r c.exp) ∧ ∀ l, c.lo = some l → l * N ^ (2 * val A r c.exp) ≤ q N

variable {A r}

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

/-- A two-sided certificate (outcome `known true _`) is two-sided beyond `N0`, with a positive lower constant. -/
theorem Holds.exact {q : ℝ → ℝ} {c : Cert} (h : Holds A r q c) (ho : c.lo.isSome) :
    ∃ l, 0 < l ∧ ∀ N : ℝ, 1 ≤ N → c.N0 ≤ N →
      l * N ^ (2 * val A r c.exp) ≤ q N ∧ q N ≤ c.hi * N ^ (2 * val A r c.exp) := by
  obtain ⟨l, hl'⟩ := Option.isSome_iff_exists.mp ho
  exact ⟨l, h.1 l hl', fun N hN hN0 => ⟨(h.2 N hN hN0).2 l hl', (h.2 N hN hN0).1⟩⟩

end TensorEngine.AbsInt
