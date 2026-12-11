import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Adaptive
import TensorEngine.Proofs.AdamSde.Shift

open MeasureTheory ProbabilityTheory
open scoped Matrix ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

variable {A X : Type*} [Fintype A] [DecidableEq A] [MeasurableSpace X]

def observedScore (P : Matrix A A ℝ) (G : A → ℝ) (e : A) : ℝ := P.mulVec G e

def leverageOf (P : Matrix A A ℝ) (e : A) : ℝ :=
  let r := P.mulVec (Pi.single e 1)
  dotProduct r r

def likelihood (b z l v : ℝ) : ℝ := Real.exp (v * z / b - v ^ 2 * l / (2 * b ^ 2))

lemma observed_score_mgf (q : Queries A X) (x : X) (m : A → ℝ) {b : ℝ} (hb : 0 < b)
    (k : ℕ) (e : A) (t : ℝ) :
    (∫ G, let P := projection q x k (observe q x (m + b • G) k)
          Real.exp (t * observedScore P G e - t^2 * leverageOf P e / 2)
      ∂stdG A) = 1 := by
  sorry

/-- Translation of the coordinate mean at fixed mark and base mean; the test uses (x₀,Y) only. -/
lemma integral_fibre_shift (q : Queries A X) (x : X) (m : A → ℝ) {b : ℝ} (hb : 0 < b)
    (k : ℕ) (e : A) (v : ℝ) {F : X × (A → ℝ) → ℝ} (hF : Measurable F)
    (hpoly : ∃ C : ℝ, ∃ d : ℕ, ∀ Y, |F (x, Y)| ≤ C * (1 + ‖Y‖)^d) :
    (∫ G, F (x, m + v • Pi.single e 1 + b • G) ∂stdG A) =
      ∫ G, let Y := m + b • G
           let h := observe q x Y k
           let P := projection q x k h
           likelihood b (observedScore P G e) (leverageOf P e) v *
             F (x, Y + v • (residual q x k h).mulVec (Pi.single e 1))
        ∂stdG A := by
  sorry

/-- At fixed mark and base mean, the restricted scores have all moments on bounded displacements. -/
lemma likelihood_derivative_lp (q : Queries A X) (x : X) (m : A → ℝ) {b B L : ℝ}
    (hb : 0 < b) (hL : 0 < L) (k : ℕ) (e : A) (D : Set (Fin k → ℝ)) (hD : MeasurableSet D)
    (hl : ∀ s ∈ D, leverageOf (projection q x k s) e ≤ L)
    {r : ℝ} (hr : 1 ≤ r) (hB : 0 ≤ B) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ j : ℕ, j ≤ 2 → ∀ v : ℝ, |v| * (Real.sqrt L / b) ≤ B →
      eLpNorm (fun G =>
        let s := observe q x (m + b • G) k
        let P := projection q x k s
        D.indicator (fun _ => iteratedDeriv j (likelihood b (observedScore P G e) (leverageOf P e)) v) s)
        (ENNReal.ofReal r) (stdG A) ≤ ENNReal.ofReal (C * (Real.sqrt L / b)^j) := by
  sorry

end TensorEngine.Programs.OuterNG.Transcript
