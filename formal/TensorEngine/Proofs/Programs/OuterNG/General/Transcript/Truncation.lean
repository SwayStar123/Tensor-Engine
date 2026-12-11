import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.History
import TensorEngine.Proofs.Programs.OuterNG.General.Reduce

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

def clip (cap x : ℝ) : ℝ := if |x| ≤ cap then x else 0

def clipMean (ν : Measure ℝ) (cap : ℝ) : ℝ := ∫ x, clip cap x ∂ν

def clipDeviation (ν : Measure ℝ) (cap : ℝ) : ℝ :=
  Real.sqrt (∫ x, (clip cap x - clipMean ν cap)^2 ∂ν)

def standardClip (ν : Measure ℝ) (cap x : ℝ) : ℝ :=
  if 1 / 2 ≤ clipDeviation ν cap then (clip cap x - clipMean ν cap) / clipDeviation ν cap else x

def truncEntry (E : EntryLaws M) (ρ : ℝ) (e : Idx M n) : ℝ → ℝ :=
  standardClip (E.law n e) ((n : ℝ)^ρ / 4)

lemma std_truncEntry (E : EntryLaws M) (ρ : ℝ) (e : Idx M n) :
    Univ.Std ((E.law n e).map (truncEntry E ρ e)) := by
  sorry

lemma moments_truncEntry (E : EntryLaws M) (ρ : ℝ) :
    ∃ m : ℕ → ℝ, ∀ n e, Univ.InClass m ((E.law n e).map (truncEntry E ρ e)) := by
  sorry

def truncated (E : EntryLaws M) (ρ : ℝ) : EntryLaws M where
  law n e := (E.law n e).map (truncEntry E ρ e)
  std _ e := std_truncEntry E ρ e
  moments := moments_truncEntry E ρ

lemma truncEntry_eventually_bounded (E : EntryLaws M) {ρ : ℝ} (hρ : 0 < ρ) :
    ∀ᶠ n : ℕ in atTop, ∀ e, ∀ᵐ x ∂(truncated E ρ).law n e, |x| ≤ (n : ℝ)^ρ := by
  sorry

lemma truncEntry_error (E : EntryLaws M) {ρ : ℝ} (hρ : 0 < ρ) {r : ℝ} (hr : 1 ≤ r) (A : ℝ) :
    ∃ C : ℝ, ∀ᶠ n : ℕ in atTop, ∀ e, eLpNorm (fun x => x - truncEntry E ρ e x) (ENNReal.ofReal r) (E.law n e)
      ≤ ENNReal.ofReal (C * (n : ℝ)^(-A)) := by
  sorry

def truncateDraw (E : EntryLaws M) (ρ : ℝ) (x : PrimitiveDraw M V n) : PrimitiveDraw M V n :=
  (x.1, fun e => truncEntry E ρ e (x.2 e))

lemma truncateDraw_law (E : EntryLaws M) (ρ : ℝ) (V n : ℕ) :
    MeasurePreserving (truncateDraw E ρ) (drawLaw E V n) (drawLaw (truncated E ρ) V n) := by
  sorry

lemma truncation_cost (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ)
    (E : EntryLaws M) {ρ : ℝ} (hρ : 0 < ρ) {p : ℝ} (hp : 1 ≤ p) (A : ℝ) :
    ∃ C : ℝ, ∀ᶠ n : ℕ in atTop,
      eLpNorm (fun x => traceDistance (matMulOutputs P K c x) (matMulOutputs P K c (truncateDraw E ρ x)))
          (ENNReal.ofReal p) (drawLaw E V n)
        ≤ ENNReal.ofReal (C * (n : ℝ)^(-A)) := by
  sorry

end TensorEngine.Programs.OuterNG.Transcript
