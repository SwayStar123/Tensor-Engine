/- Local pseudo-Lipschitz operations and row lookups. -/
import TensorEngine.Proofs.Programs.General.Defs
import TensorEngine.Proofs.Programs.Transpose.MasterT

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

variable {Θ : Type*} [SeminormedAddCommGroup Θ] {m : ℕ} {θ₀ : Θ}

lemma LocPL.sub {F G : Θ → (Fin m → ℝ) → ℝ} (hF : LocPL F θ₀) (hG : LocPL G θ₀) :
    LocPL (fun θ e => F θ e - G θ e) θ₀ :=
  LocPL.congr (fun θ e => by ring) (hF.add ((LocPL.const (-1)).mul hG))

lemma LocPL.ite_const (p : Prop) [Decidable p] {F : Θ → (Fin m → ℝ) → ℝ} (hF : LocPL F θ₀) :
    LocPL (fun θ e => if p then F θ e else 0) θ₀ := by
  by_cases h : p
  · simp only [h, if_true]
    exact hF
  · simp only [h, if_false]
    exact LocPL.const 0

/-- A pseudo-Lipschitz function of the row at fixed parameter θ₀ (hence continuous). -/
lemma LocPL.pl_at {F : Θ → (Fin m → ℝ) → ℝ} (hF : LocPL F θ₀) : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (F θ₀) L p := by
  obtain ⟨L, p, h⟩ := hF
  refine ⟨L, p, fun e e' => ?_⟩
  have := h θ₀ θ₀ e e' (by simp) (by simp)
  simpa using this

lemma LocPL.continuous_at₀ {F : Θ → (Fin m → ℝ) → ℝ} (hF : LocPL F θ₀) : Continuous (F θ₀) := by
  obtain ⟨L, p, h⟩ := hF.pl_at
  exact h.continuous

lemma locPL_eg (s : ℕ) : LocPL (Θ := Θ) (fun _ (e : Fin m → ℝ) => eg e s) θ₀ := by
  by_cases hs : s < m
  · refine LocPL.congr (fun θ e => ?_) (LocPL.of_pl (Θ := Θ) (θ₀ := θ₀) (pseudoLipschitz_coord ⟨s, hs⟩))
    simp only [eg, dif_pos hs]
  · refine LocPL.congr (fun θ e => ?_) (LocPL.const (Θ := Θ) (K := m) (θ₀ := θ₀) 0)
    simp only [eg, dif_neg hs]

lemma locPL_sg {k : ℕ} {S : Θ → (Fin m → ℝ) → Fin k → Fin 2 → ℝ} (hS : ∀ s q, LocPL (fun θ e => S θ e s q) θ₀)
    (q : Fin 2) (t : ℕ) : LocPL (fun θ e => sg (S θ e) q t) θ₀ := by
  by_cases ht : t < k
  · refine LocPL.congr (fun θ e => ?_) (hS ⟨t, ht⟩ q)
    simp only [sg, dif_pos ht]
  · refine LocPL.congr (fun θ e => ?_) (LocPL.const (Θ := Θ) (K := m) (θ₀ := θ₀) 0)
    simp only [sg, dif_neg ht]

end TensorEngine.Programs
