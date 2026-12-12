-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.RegressionCutoff
import Mathlib.Analysis.Matrix.Normed
import Mathlib.Topology.Algebra.Group.Matrix

open Finset MeasureTheory
open scoped Topology Matrix Matrix.Norms.Elementwise

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

/-- Retained Gram invertibility and inverse bounds only require entrywise closeness;
    the incoming pivot is allowed to be zero. -/
lemma retainedGram_inverse_tolerance (h : Standing P K) (hk : k < K) (w : Fin (2*M)) :
    let S := retained P.mat P.tr 1 P.freeze (P.pop k).law w
    let Γ₀ := popGram 1 P.freeze (P.pop k).law
    ∃ δ > 0, ∃ B : ℝ, 0 ≤ B ∧ ∀ Γ : ℕ → ℕ → ℝ,
      (∀ a ∈ S, ∀ b ∈ S, |Γ a b-Γ₀ a b| < δ) →
        IsUnit (gramMat Γ S).det ∧ ‖(gramMat Γ S)⁻¹‖ ≤ B := by
  classical
  intro S Γ₀
  let A₀ := gramMat Γ₀ S
  have hD : A₀.det ≠ 0 :=
    (isUnit_det_gramMat_retained (memLp_population_inp h k hk) subset_rfl).ne_zero
  have hDc : Continuous (fun A : Matrix S S ℝ => A.det) := continuous_id.matrix_det
  obtain ⟨δ₁,hδ₁,h₁⟩ := Metric.continuousAt_iff.1
    (hDc.continuousAt (x := A₀)) |A₀.det| (abs_pos.2 hD)
  have hc := continuousAt_matrix_inv A₀ (NormedRing.inverse_continuousAt (Units.mk0 _ hD))
  obtain ⟨δ₂,hδ₂,h₂⟩ := Metric.continuousAt_iff.1 hc 1 one_pos
  refine ⟨min δ₁ δ₂,lt_min hδ₁ hδ₂,‖A₀⁻¹‖+1,by positivity,fun Γ hΓ => ?_⟩
  let A := gramMat Γ S
  have ht : dist A A₀ < min δ₁ δ₂ := by
    rw [dist_eq_norm]
    exact (Matrix.norm_lt_iff (lt_min hδ₁ hδ₂)).2 fun i j => by
      simpa [A,A₀,gramMat,Real.norm_eq_abs] using hΓ i.val i.property j.val j.property
  have hD' : A.det ≠ 0 := by
    intro hz
    have h := h₁ (ht.trans_le (min_le_left _ _))
    rw [Real.dist_eq,hz,zero_sub,abs_neg] at h
    exact (lt_irrefl _) h
  refine ⟨isUnit_iff_ne_zero.2 hD',?_⟩
  have hInv := h₂ (ht.trans_le (min_le_right _ _))
  have hTri := norm_add_le (A⁻¹-A₀⁻¹) A₀⁻¹
  rw [sub_add_cancel] at hTri
  rw [dist_eq_norm] at hInv
  linarith

/-- A single Borel seed cutoff makes both retained Grams invertible and bounds their inverses. -/
lemma zero_gram_cutoff (h : Standing P K) (hk : k < K) (hseed : SeedRates P q k) :
    ∃ B : ℝ, 0 ≤ B ∧ ∃ S : ∀ n, Set (Fin n → Row k),
      (∀ n, MeasurableSet (S n) ∧ S n ⊆ P.resampled ⁻¹' q.event P) ∧
      resRate (k := k) (fun n => Set.diff (P.resampled ⁻¹' q.event P) (S n)) ∧
      ∀ n E, E ∈ S n →
        let x := GenX.xin P.X (P.resampled E)
        IsUnit (gramOn x (P.same k)).det ∧ IsUnit (gramOn x (P.opposite k)).det ∧
          ‖(gramOn x (P.opposite k))⁻¹‖ ≤ B := by
  obtain ⟨δ₁,hδ₁,B₁,hB₁,h₁⟩ := retainedGram_inverse_tolerance h hk (cls P.mat P.tr k)
  obtain ⟨δ₂,hδ₂,B₂,hB₂,h₂⟩ := retainedGram_inverse_tolerance h hk (oppClass P.mat P.tr k)
  obtain ⟨S,hS,hSr,hReg⟩ := feedback_regression_cutoff h hk hseed _ (lt_min hδ₁ hδ₂)
  refine ⟨B₂,hB₂,S,hS,hSr,fun n E hE => ?_⟩
  obtain ⟨_,hΓ⟩ := hReg n E hE
  let Γ (a b : ℕ) := ip (GenX.xin P.X (P.resampled E) a) (GenX.xin P.X (P.resampled E) b)
  obtain ⟨hC,_⟩ := h₁ Γ (fun a ha b hb =>
    (hΓ a b (Or.inl ⟨mem_insert_of_mem ha,mem_insert_of_mem hb⟩)).trans_le (min_le_left _ _))
  obtain ⟨hD,hB⟩ := h₂ Γ (fun a ha b hb =>
    (hΓ a b (Or.inr ⟨ha,hb⟩)).trans_le (min_le_right _ _))
  exact ⟨hC,hD,hB⟩

end TensorEngine.BorelFeedback
