/- The abstract value of a tensor: the exponent the engine's rule computes, with explicit constants, a width
   threshold and the stated assumptions it rests on (a certificate), and what it means for a quantity (`Holds`,
   a `Within` bound at the scale `N^(2 val exp)`). -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import TensorEngine.Proofs.RuleCheck.Exp

namespace TensorEngine.AbsInt

open Rules Exp

/-- A row layout: `R N` rows of `K N` entries each, entry `k` of row `ρ` at index `pos N ρ k`. -/
structure RowLayout where
  R : ℝ → ℕ
  K : ℝ → ℕ
  pos : ℝ → ℕ → ℕ → ℕ

/-- A tensor's law facts beyond its threshold (`LawHolds`), each optional (all `none`: UNKNOWN): an upper entry
    fourth moment `E (1/d) Σ_j x_j⁴ ≤ M N^(4 val exp)` (`m4`; it bounds `E ms(x)²` and entrywise products),
    centred Gaussian scale-mixture entries whose mixing law has `E_ρ v² ≤ T N^(2 val exp) E_ρ v` (`gmix`: a fresh
    Gaussian linear map's output, conditionally on its input `N(0, s² ‖x‖²)`), and row-stochastic entries (`rows`:
    in the layout's rows, nonnegative and each row summing to 1, for every draw: a softmax's output). -/
structure Law where
  m4 : Option ℝ := none
  gmix : Option ℝ := none
  rows : Option RowLayout := none

/-- A tensor's certificate: exponent, upper constant `hi`, lower constant `lo` (`some`: two-sided), width threshold
    `N0`, the names of the stated assumptions (`assumptions.py`) it rests on, its law fact, and its sources (`deps`:
    the draws it is a function of, `none`: not tracked; `DepsHold`). -/
structure Cert where
  exp : Exp
  hi : ℝ
  lo : Option ℝ
  N0 : ℝ
  stated : List String
  law : Law
  deps : Option (List String)

/-- The effective entry fourth moment: `m4`, else `3 T hi` from a Gaussian-mixture law (`avg E x_i⁴ =
    3 avg E_ρ v²`, `T` clipped at 0; `m4e_sound`). -/
def Cert.m4e (c : Cert) : Option ℝ := c.law.m4.or (c.law.gmix.map fun T => 3 * max T 0 * c.hi)

/-- The certificate of exponent `e` with constants `(hi, lo, N0)`, law fact and sources. -/
def Cert.of (e : Exp) (k : ℝ × Option ℝ × ℝ) (stated : List String) (law : Law) (deps : Option (List String)) :
    Cert := ⟨e, k.1, k.2.1, k.2.2, stated, law, deps⟩

variable (A : Finset String) (r : String → ℝ)

/-- `q` lies within `[lo, hi]` times the scale `s` beyond `N0` (`lo > 0` when declared). -/
def Within (hi : ℝ) (lo : Option ℝ) (N0 : ℝ) (s q : ℝ → ℝ) : Prop :=
  (∀ l, lo = some l → 0 < l) ∧ ∀ N : ℝ, 1 ≤ N → N0 ≤ N → q N ≤ hi * s N ∧ ∀ l, lo = some l → l * s N ≤ q N

/-- `q` lies within the certificate: within its constants times `N^(2 val exp)`. -/
def Holds (q : ℝ → ℝ) (c : Cert) : Prop := Within c.hi c.lo c.N0 (fun N => N ^ (2 * val A r c.exp)) q

variable {A r}

/-- A bound carried through `q = F q0`, `s = G s0` with `F` within `[b, a] G` beyond the new threshold. -/
theorem Within.mul {hi0 N00 hi N0 a b : ℝ} {lo0 lo : Option ℝ} {s0 q0 s q : ℝ → ℝ}
    (h : Within hi0 lo0 N00 s0 q0) (F G : ℝ → ℝ) (hN0 : N00 ≤ N0) (hhi : hi = a * hi0)
    (hlo : ∀ l, lo = some l → ∃ l0, lo0 = some l0 ∧ l = b * l0) (hb : lo.isSome → 0 < b)
    (hq : ∀ N : ℝ, 1 ≤ N → N0 ≤ N → q N = F N * q0 N ∧ s N = G N * s0 N ∧ 0 ≤ q0 N ∧ 0 ≤ s0 N ∧ 0 ≤ F N ∧
      F N ≤ a * G N ∧ (lo.isSome → b * G N ≤ F N)) : Within hi lo N0 s q := by
  refine ⟨fun l hl => ?_, fun N hN hN' => ?_⟩
  · obtain ⟨l0, hl0, rfl⟩ := hlo l hl
    exact mul_pos (hb (by simp [hl])) (h.1 l0 hl0)
  obtain ⟨hu, hl⟩ := h.2 N hN (hN0.trans hN')
  obtain ⟨hqN, hsN, hq0, hs0, hF0, hFa, hFb⟩ := hq N hN hN'
  rw [hqN, hsN, hhi]
  refine ⟨?_, fun l hl' => ?_⟩
  · calc F N * q0 N ≤ F N * (hi0 * s0 N) := mul_le_mul_of_nonneg_left hu hF0
      _ ≤ a * G N * (hi0 * s0 N) := mul_le_mul_of_nonneg_right hFa (hq0.trans hu)
      _ = _ := by ring
  · obtain ⟨l0, hl0, rfl⟩ := hlo l hl'
    calc b * l0 * (G N * s0 N) = (b * G N) * (l0 * s0 N) := by ring
      _ ≤ F N * q0 N := mul_le_mul (hFb (by simp [hl'])) (hl l0 hl0) (mul_nonneg (h.1 l0 hl0).le hs0) hF0

/-- A lower constant scaled by `b`, as `Within.mul` reads it. -/
theorem lo_map {b : ℝ} {lo0 : Option ℝ} : ∀ l, lo0.map (b * ·) = some l → ∃ l0, lo0 = some l0 ∧ l = b * l0 :=
  fun _ hl => (Option.map_eq_some_iff.mp hl).imp fun _ h => ⟨h.1, h.2.symm⟩

/-- A certificate held by a nonnegative quantity has a nonnegative upper constant. -/
theorem Holds.hi_nonneg {q : ℝ → ℝ} {c : Cert} (h : Holds A r q c) (h0 : ∀ N, 0 ≤ q N) : 0 ≤ c.hi := by
  have hN : 1 ≤ max c.N0 1 := le_max_right _ _
  exact nonneg_of_mul_nonneg_left ((h0 _).trans (h.2 _ hN (le_max_left _ _)).1)
    (Real.rpow_pos_of_pos (by linarith) _)

/-- A two-sided certificate's lower constant is at most its upper one. -/
theorem Holds.lo_le_hi {q : ℝ → ℝ} {c : Cert} (h : Holds A r q c) {l : ℝ} (hl : c.lo = some l) : l ≤ c.hi := by
  have hN : (1 : ℝ) ≤ max 1 c.N0 := le_max_left _ _
  obtain ⟨hu, hlo⟩ := h.2 _ hN (le_max_right _ _)
  exact le_of_mul_le_mul_right ((hlo l hl).trans hu) (Real.rpow_pos_of_pos (by linarith) _)

end TensorEngine.AbsInt
