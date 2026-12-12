import TensorEngine.Proofs.VardimRate.BetaStar.Model
import TensorEngine.Proofs.VardimRate.Resampling
import TensorEngine.Proofs.VardimRate.Stretched
import TensorEngine.Proofs.VardimRate.BorelTails.TailBounds

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open VardimRate

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- Polynomial row growth with real nonnegative degree, including bounded functions at degree zero. -/
def Growth {k : ℕ} (b : ℝ) (f : (Fin k → ℝ) → ℝ) : Prop :=
  ∃ A > (0 : ℝ), ∀ u, |f u| ≤ A * (1 + ‖u‖) ^ b

/-- TP1 control at a fixed power h, allowing different envelope constants per map. -/
def Control {k : ℕ} (h : ℝ) (f : (Fin k → ℝ) → ℝ) : Prop :=
  ∃ A > (0 : ℝ), ∃ B > (0 : ℝ), ∀ u, |f u| ≤ A * Real.exp (B * (1 + ‖u‖)^h)

/-- The common Borel syntax; the constant-seed Spec has one MatMul per stage and no independent LinComb slots. -/
structure Observable (C : Type) where
  spec : Spec C
  D : ℕ
  cls : C
  test : (Fin D → ℝ) → ℝ

/-- Borel moment-free syntax with polynomial labels bounding gates and the readout. -/
def Polynomial (P : Observable C) (q b : ℝ) : Prop :=
  Forward.MeasProgram P.spec P.D ∧
    (∀ k < P.D, Growth q (fun u : Fin k → ℝ => P.spec.σ k * P.spec.φ k 0 u)) ∧
    Measurable P.test ∧ Growth b P.test

/-- Borel moment-free syntax with a fixed TP1 control power. -/
def ControlledAt (P : Observable C) (h : ℝ) : Prop :=
  Forward.MeasProgram P.spec P.D ∧
    (∀ k < P.D, Control h (fun u : Fin k → ℝ => P.spec.σ k * P.spec.φ k 0 u)) ∧
    Measurable P.test ∧ Control h P.test

/-- Real-label extension of beta-star, with a separate bounded-test branch (no division by zero). -/
def exponent (D : ℕ) (q b : ℝ) : ℝ :=
  min 1 (min (1 / q ^ (D / 2)) (if b = 0 then 1 else 2 / (b * q ^ ((D - 1) / 2))))

/-- No opposite drift in forward mode; no nonconstant Gram seed at depth one. -/
def forwardExponent (D : ℕ) (q b : ℝ) : ℝ :=
  min (if D ≤ 1 then 1 else min 1 (1 / q)) (if b = 0 then 1 else 2 / b)

/-- At positive integer labels the real formula is exactly the existing beta-star exponent. -/
theorem exponent_eq_betaStar (D p b : ℕ) :
    exponent D ((p : ℝ) + 1) ((b : ℝ) + 1) = BetaStar.exponent D p b := by
  simp [exponent, BetaStar.exponent, show (b : ℝ) + 1 ≠ 0 by positivity]

/-- The real-label forward formula agrees with the existing integer-label exponent. -/
theorem forwardExponent_eq (D p b : ℕ) :
    forwardExponent D ((p : ℝ) + 1) ((b : ℝ) + 1) = VardimReal.forwardExponent D p b := by
  have hb : (b : ℝ) + 1 ≠ 0 := by positivity
  by_cases h : D ≤ 1
  · simp [forwardExponent, VardimReal.forwardExponent, h, hb]
  · simp [forwardExponent, VardimReal.forwardExponent, h, hb, min_assoc]

/-- The logarithmic stretched scale uses log(2+x) to include the small-width profiles. -/
def logScale (γ x : ℝ) : ℝ := Real.log (2 + x) ^ γ

/-- Native-window execution with original-source normalization, including for transpose uses. -/
abbrev average (P : Observable C) (n : C → ℕ) := executedAverage P.spec n P.cls P.test

/-- The TP1/TP3 population centre at positive ratios. -/
abbrev center (P : Observable C) (r : C → ℝ) := P.spec.realLimit r P.cls P.test

/-- Marginal deviation probability, with centre specified explicitly. -/
def tail (P : Observable C) (n : C → ℕ) (z ε : ℝ) : ℝ≥0∞ :=
  law P.spec n {W | ε ≤ |average P n W - z|}

/-- Two-sided fixed-tolerance tails, with a deterministic centre per profile. -/
abbrev Upper (P : Observable C) (dom : Set (C → ℕ)) (z : (C → ℕ) → ℝ)
    (H : ℝ → ℝ) (ε : ℝ) : Prop :=
  ScaleUpper dom (fun n => minDim n) H (fun n => tail P n (z n) ε)

/-- Positive profiles in a balanced box, parameterized by the actual minimum width. -/
def box (R : ℝ) : Set (C → ℕ) := {n | Balanced n R (minDim n)}

end TensorEngine.VardimReal.BorelTails

namespace TensorEngine.VardimReal.BetaStar

/-- BetaStar's power-scale box bound is the common scale envelope after its cutoff. -/
theorem upper_iff_scaleUpper {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]
    (P : Program C) (R β ε : ℝ) :
    Upper P R β ε ↔ ∃ N : ℕ,
      VardimRate.ScaleUpper {n | Balanced n R (minDim n) ∧ N ≤ minDim n}
        (fun n => minDim n) (fun x => x ^ β) (P.tail ε) := by
  constructor
  · rintro ⟨K, hK, a, ha, N, h⟩
    exact ⟨N, K, hK, a, ha, fun n hn => h n hn.1 hn.2⟩
  · rintro ⟨N, K, hK, a, ha, h⟩
    exact ⟨K, hK, a, ha, N, fun n hb hn => h n ⟨hb, hn⟩⟩

end TensorEngine.VardimReal.BetaStar
