import TensorEngine.Proofs.Programs.OuterAS.Program

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterAS

variable {M d : ℕ} (P : ScalarProgram M d)

/-- Deterministic width-dependent kernels can be passed to the existing clipping induction. -/
abbrev inputAtWidth {r : ℕ → ℕ} (ψ : ℕ → Outer.Kern r) (σ : ℕ → ℝ) : GenX.InMap :=
  fun {n} k G => Outer.xO r (ψ n) σ k G

variable {s : ℕ → Fin d → ℝ} {B : ℝ}
local notation "X" => inputAtWidth (fun n => P.kernel (s n)) P.scale
local notation "Xc" => fun t : ℝ => inputAtWidth (fun n => Outer.clipK t (P.kernel (s n))) P.scale

theorem momDom_rows_atWidth (hs : ∀ n, ‖s n‖ ≤ B) {a : ℕ} (b : ℕ) (hb : b ≤ a) (q : ℕ) :
    Outer.MomDom fun n (G : Fin n → Fin a → ℝ) =>
      Outer.momA q (Outer.row P.order (P.kernel (s n)) G b hb) := by
  sorry

theorem boundedLip_clipped_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K : ℕ) :
    ∃ (Λ : ℝ) (p : ℕ), ∀ t : ℝ, 1 ≤ t →
      ClipMom.BLip (Xc t) K (Λ * t ^ p) (Λ * t ^ p) := by
  sorry

theorem clipping_defect_stage (hs : ∀ n, ‖s n‖ ≤ B) (a e : ℕ) :
    ∃ (C : ℝ) (m : ℕ), 0 ≤ C ∧ ∀ t : ℝ, 1 ≤ t → ∀ n, 1 ≤ n → ∀ G : Fin n → Fin a → ℝ,
      (Stab.ms (X a G - Xc t a G)) ^ 2 ≤ C / t ^ e * Outer.momA m G := by
  sorry

theorem clipping_defect_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K e : ℕ) :
    ∃ (C : ℝ) (m : ℕ), 0 ≤ C ∧ ∀ t : ℝ, 1 ≤ t → ∀ n a, a < K → ∀ G : Fin n → Fin a → ℝ,
      (Stab.ms (X a G - Xc t a G)) ^ 2 ≤ C / t ^ e * (1 + ∑ b, (∑ i, |G i b| ^ m) / n) := by
  sorry

theorem clippable_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K : ℕ) :
    ∃ (Λ : ℝ) (p : ℕ), ClipMom.Clippable X Xc K Λ p := by
  obtain ⟨Λ, p, h⟩ := boundedLip_clipped_atWidth P hs K
  exact ⟨Λ, p, h, fun n a => Outer.meas_xO P.scale (kernPL_at P (s n)).meas n a,
    clipping_defect_atWidth P hs K⟩

/-- This diagonal uses a deterministic parameter at each width, so P71 applies directly. -/
theorem tight_rowMoment_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K q : ℕ) :
    Tight (fun n => matsLaw M n) (fun n W => Outer.momA q (P.rows K (s n) n W)) := by
  sorry

/-- The probability bound at one deterministic parameter is uniform in that parameter. -/
theorem rowMoment_tight_uniform (K q : ℕ) (hB : 0 ≤ B) (η : ℝ≥0∞) (hη : 0 < η) :
    ∃ t : ℝ, ∀ᶠ n in atTop, ∀ c : Fin d → ℝ, ‖c‖ ≤ B →
      matsLaw M n {W | t < Outer.momA q (P.rows K c n W)} ≤ η := by
  sorry

end TensorEngine.Programs.OuterAS
