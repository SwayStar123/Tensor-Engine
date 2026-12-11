import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Frame
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Leverage
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Likelihood
import Mathlib.Analysis.Calculus.Taylor

open MeasureTheory Set
open scoped Matrix ENNReal RealInnerProductSpace

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

def coordinateMean (m : Entries M n) (e : Idx M n) (y : ℝ) : Entries M n :=
  Function.update m e y

/-- The varying mean is y; the other means, mark and noise scale b are fixed. -/
def meanTest (F : Inputs V n × Entries M n → ℝ) (x₀ : Inputs V n) (m : Entries M n)
    (b : ℝ) (e : Idx M n) (y : ℝ) : ℝ :=
  ∫ G, F (x₀, coordinateMean m e y + b • G) ∂stdG (Idx M n)

lemma meanTest_score {F : Inputs V n × Entries M n → ℝ} (hF : Measurable F) (x₀ : Inputs V n)
    (hpoly : ∃ C : ℝ, ∃ D : ℕ, ∀ Y, |F (x₀, Y)| ≤ C * (1 + ‖Y‖)^D)
    (m : Entries M n) {b : ℝ} (hb : 0 < b) (e : Idx M n) :
    ContDiff ℝ 2 (meanTest F x₀ m b e) ∧
      b * deriv (meanTest F x₀ m b e) (m e) =
        ∫ G, G e * F (x₀, m + b • G) ∂stdG (Idx M n) := by
  sorry

/-- The uncentred remainder retains the cubic term and the noise prefactor. -/
lemma taylor_pairing {H : ℝ → ℝ} (hH : ContDiff ℝ 2 H) (a b u : ℝ) :
    let x := a * u
    b * (u * H x - a * deriv H x) =
      b * (u * H 0 + a * (u^2 - 1) * deriv H 0) +
        b * ∫ r in (0 : ℝ)..1, (u * x^2 * (1 - r) - a * x) * iteratedDeriv 2 H (r * x) := by
  sorry

def boundedTest (φ : Inputs V n × Rows n K → EuclideanSpace ℝ (Fin n × Fin K)) : Prop :=
  Measurable φ ∧ ∃ C : ℝ, ∀ x, ‖φ x‖ ≤ C

def goodTest (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (L : ℝ)
    (φ : Inputs V n × Rows n K → EuclideanSpace ℝ (Fin n × Fin K))
    (e : Idx M n) (Y : PrimitiveDraw M V n) : ℝ :=
  let s := (Y.1, matMulOutputs P K c Y)
  (goodLeverage P c L).indicator (fun _ => ⟪φ s, transcriptTangent P K c Y e⟫) s

/-- Local Gaussian majorants for all three differentiated integrands use the original G. -/
lemma fibre_derivative_dominator (b R C : ℝ) (D h : ℕ) (hb : 0 < b) (hC : 0 ≤ C) :
    ∃ C' : ℝ, 0 ≤ C' ∧ ∀ (G : Entries M n) z l v j,
      |z| ≤ Real.sqrt (dotProduct G G) → 0 ≤ l → l ≤ 1 → |v| ≤ R → j ≤ 2 →
      C * (1 + ‖G‖)^D * |iteratedDeriv j (fun v => v^h * likelihood b z l v) v|
        ≤ C' * (1 + ‖G‖)^(D + 2) * Real.exp (C' * ∑ e, |G e|) := by
  sorry

/-- Differentiate at the varying mean y=x+v, with the base x=m e and the common Gaussian draw held fixed. -/
lemma meanTest_fibre_second (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (L : ℝ)
    (φ : Inputs V n × Rows n K → EuclideanSpace ℝ (Fin n × Fin K)) (hφ : boundedTest φ)
    (x₀ : Inputs V n) (m : Entries M n) {b : ℝ} (hb : 0 < b) (e : Idx M n) (v : ℝ)
    (A : PrimitiveDraw M V n → Fin (K + 1) → Idx M n → EuclideanSpace ℝ (Fin n × Fin K))
    (hA : ∀ h e, Measurable fun x => A x h e)
    (hframe : ∃ C : ℝ, ∃ D : ℕ, ∀ x, (∀ v e, transcriptTangent P K c (shiftedDraw P K c x e v) e =
      ∑ h, v^h.val • A x h e) ∧ ∀ h, FrameBound (A x h) n h (C * (frameSize P K c x)^D)) :
    iteratedDeriv 2 (meanTest (goodTest P c L φ e) x₀ m b e) (m e + v) =
      ∫ G, let Y : PrimitiveDraw M V n := (x₀, m + b • G)
           let s := (x₀, matMulOutputs P K c Y)
           let Pₛ := observedProjection P c s.1 s.2
           (goodLeverage P c L).indicator (fun _ => ⟪φ s,
             ∑ h, (iteratedDeriv 2 (fun w =>
               w^h.val * likelihood b (observedScore Pₛ G e) (leverageOf Pₛ e) w) v) • A Y h e⟫) s
        ∂stdG (Idx M n) := by
  sorry

end TensorEngine.Programs.OuterNG.Transcript
