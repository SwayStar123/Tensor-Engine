import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Truncation
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

def mixEntry (ν : Measure ℝ) (θ : ℝ) : Measure ℝ :=
  (ν.prod (gaussianReal 0 1)).map fun z => Real.sin θ * z.1 + Real.cos θ * z.2

lemma std_mixEntry {ν : Measure ℝ} (hν : Univ.Std ν) (θ : ℝ) : Univ.Std (mixEntry ν θ) := by
  sorry

lemma moments_mixEntry (E : EntryLaws M) :
    ∃ m : ℕ → ℝ, ∀ n e θ, Univ.InClass m (mixEntry (E.law n e) θ) := by
  sorry

/-- The angle may be chosen independently at each width. -/
def interpolated (E : EntryLaws M) (θ : ℕ → ℝ) : EntryLaws M where
  law n e := mixEntry (E.law n e) (θ n)
  std n e := std_mixEntry (E.std n e) (θ n)
  moments := by
    obtain ⟨m, hm⟩ := moments_mixEntry E
    exact ⟨m, fun n e => hm n e (θ n)⟩

abbrev MixDraw (M V n : ℕ) := PrimitiveDraw M V n × Entries M n

def mixLaw (E : EntryLaws M) (V n : ℕ) : Measure (MixDraw M V n) :=
  (drawLaw E V n).prod (matsLaw M n)

instance (E : EntryLaws M) (V n : ℕ) : IsProbabilityMeasure (mixLaw E V n) := by
  unfold mixLaw
  infer_instance

def mixDraw (θ : ℝ) (z : MixDraw M V n) : PrimitiveDraw M V n :=
  (z.1.1, Real.sin θ • z.1.2 + Real.cos θ • z.2)

lemma mixDraw_law (E : EntryLaws M) (θ : ℕ → ℝ) (V n : ℕ) :
    MeasurePreserving (mixDraw (θ n)) (mixLaw E V n) (drawLaw (interpolated E θ) V n) := by
  sorry

/-- Uniformity follows by selecting a violating angle at each bad width. -/
lemma eventually_uniform_of_diagonal {α : Type*} [Nonempty α] (P : ℝ → ℕ → α → Prop)
    (hP : ∀ f : ℕ → α, ∃ C : ℝ, ∀ᶠ n : ℕ in atTop, P C n (f n))
    (hmono : ∀ ⦃C D n t⦄, C ≤ D → P C n t → P D n t) :
    ∃ C : ℝ, ∀ᶠ n : ℕ in atTop, ∀ t, P C n t := by
  sorry

def frameSize (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (x : PrimitiveDraw M V n) : ℝ :=
  Lambda P K c x + ‖x.1‖

lemma uniform_frameSize (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ)
    (E : EntryLaws M) (D : ℕ) {p ε : ℝ} (hp : 1 ≤ p) (hε : 0 < ε) :
    ∃ C : ℝ, ∀ᶠ n : ℕ in atTop, ∀ θ : ℝ,
      eLpNorm (fun z => (frameSize P K c (mixDraw θ z))^D) (ENNReal.ofReal p) (mixLaw E V n)
        ≤ ENNReal.ofReal (C * (n : ℝ)^ε) := by
  sorry

def stopAngle (κ : ℝ) (n : ℕ) : ℝ := Real.arccos ((n : ℝ)^(-(1 / 2 : ℝ) + κ))

lemma stopped_endpoint_cost (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (c : Fin d → ℝ) (E : EntryLaws M) {κ ε p : ℝ} (hκ : 0 < κ) (hκ' : κ < 1 / 2)
    (hε : 0 < ε) (hp : 1 ≤ p) :
    ∃ C : ℝ, ∀ᶠ n : ℕ in atTop,
      eLpNorm (fun z => traceDistance (matMulOutputs P K c (mixDraw (stopAngle κ n) z))
        (matMulOutputs P K c z.1)) (ENNReal.ofReal p) (mixLaw E V n)
          ≤ ENNReal.ofReal (C * (n : ℝ)^(-(1 / 2 : ℝ) + κ + ε)) := by
  sorry

end TensorEngine.Programs.OuterNG.Transcript
