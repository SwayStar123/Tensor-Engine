-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Cutoff
import TensorEngine.Proofs.BorelFeedback.Step
import TensorEngine.Proofs.BorelFeedback.Terminal
import TensorEngine.Proofs.Programs.Measurable.IdentifyRow

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

universe u

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded limLaw zRow)

variable {M L K : ℕ} {P : Program M L} {c : Coefficients L}

/-- Freezing a parameter-free polynomial test gives (H1) with the zero envelope. -/
lemma h1_parameterFree {k : ℕ} {F : Row k → ℝ} (hF : Measurable F) (hg : PolyBounded F)
    (ν : Measure (Row k)) (t : Row L) : H1 ν t (fun x => F x.1) := by
  sorry

/-- The pushforward identity transports the fixed-coefficient (H1) envelope. -/
lemma fixed_h1_comp {k : ℕ} (h : Standing P K) (hk : k ≤ K) {F : Row k × Row L → ℝ}
    (hF : H1 (P.pop k).law (P.pop k).θ F) :
    H1 (P.reducedLaw k) (P.pop k).θ (P.comp (fun j _ => P.coef j) F) := by
  sorry

/-- Constant-c* input exactness pulls back through the frozen pushforward. -/
lemma constant_exact_pullback (h : ConstantHyp P K) :
    ∀ k < K, P.pivot k = 0 → P.exact ∅ (fun j _ => P.coef j) k := by
  sorry

/-- Full-row exactness with constant coefficients pulls back under the frozen reconstruction. -/
lemma constant_hyp_to_hyp (h : ConstantHyp P K) : HybridHyp P K ∅ (fun j _ => P.coef j) := by
  refine ⟨h.standing, fun _ _ _ _ _ => rfl, fun _ _ _ => measurable_const,
    fun k hk => False.elim (by simp at hk), fun k hk => False.elim (by simp at hk),
    fun k hk hz _ => constant_exact_pullback h k hk hz, ?_⟩
  refine ⟨fun k hk => (deadOsc_empty_iff P _ _).2 (fixed_h1_comp h.standing hk.le (h.integrands.1 k hk)), ?_⟩
  intro j
  have hj := h.integrands.2 j
  generalize heq : P.scalar j = instr at hj ⊢
  cases instr with
  | map Φ => exact True.intro
  | moment ψ => exact (deadOsc_empty_iff P _ _).2 (fixed_h1_comp h.standing (h.standing.time j) hj)

/-- The matrix of the reconstructed zero coordinates at a supplied parameter. -/
def exactZeroMap (P : Program M L) (c : Coefficients L) (k : ℕ) (t : Row L) :
    Row (Fintype.card ↑(P.pos k)) →L[ℝ] Row (Fintype.card ↑(P.deadAt Set.univ k)) :=
  LinearMap.toContinuousLinearMap (Matrix.toLin' (Matrix.of fun i j =>
    let m := ((Fintype.equivFin ↑(P.deadAt Set.univ k)).symm i).val
    let a := ((Fintype.equivFin ↑(P.pos k)).symm j).val
    if a.val ∈ P.same m.val then c m.val t a.val else 0))

lemma exact_zero_map_measurable (h : HybridHyp P K ∅ c) (k : ℕ) (hk : k ≤ K) :
    Measurable (exactZeroMap P c k) := by
  sorry

lemma exact_zero_map_merge (k : ℕ) :
    ∀ t u, P.embed ∅ c k t u 0 = P.merge k u (exactZeroMap P c k t u) := by
  sorry

lemma exact_zero_map_center (h : HybridHyp P K ∅ c) (k : ℕ) (hk : k ≤ K)
    (hc : ∀ j < k, P.pivot j = 0 → ∀ a ∈ P.same j,
      c j (P.pop j).θ a = P.coef j a ∧ ContinuousAt (fun t => c j t a) (P.pop j).θ) :
    ContinuousAt (exactZeroMap P c k) (P.pop k).θ ∧
      exactZeroMap P c k (P.pop k).θ = P.surrogate Set.univ k := by
  sorry

/-- Borel exact zero-coordinate reconstruction assembled from the finite coefficient map. -/
lemma borel_exact_zero_map (h : HybridHyp P K ∅ c) (k : ℕ) (hk : k ≤ K)
    (hc : ∀ j < k, P.pivot j = 0 → ∀ a ∈ P.same j,
      c j (P.pop j).θ a = P.coef j a ∧ ContinuousAt (fun t => c j t a) (P.pop j).θ) :
    ∃ A : Row L → (Row (Fintype.card ↑(P.pos k)) →L[ℝ] Row (Fintype.card ↑(P.deadAt Set.univ k))),
      Measurable A ∧
      (∀ t u, P.embed ∅ c k t u 0 = P.merge k u (A t u)) ∧
      ContinuousAt A (P.pop k).θ ∧ A (P.pop k).θ = P.surrogate Set.univ k :=
  ⟨exactZeroMap P c k, exact_zero_map_measurable h k hk, exact_zero_map_merge k,
    exact_zero_map_center h k hk hc⟩

/-- Apply the corrected cutoff to the Borel, continuous-at-center exact zero-coordinate map. -/
lemma exact_osc_comp (h : HybridHyp P K ∅ c) {k : ℕ} (hk : k ≤ K) {F : Row k × Row L → ℝ}
    (hF : P.osc F) : H1 (P.reducedLaw k) (P.pop k).θ (P.comp c F) := by
  obtain ⟨A, hmA, heA, hcA, hvA⟩ := borel_exact_zero_map h k hk
    (fun j hj => continuous_exact_coeff h j (lt_of_lt_of_le hj hk))
  obtain ⟨r, C, p, N, D, hd⟩ := hF
  have hh := (borel_feedback_cutoff (population_reduction h.standing k hk).2.1 hd).2 A hmA hcA hvA
  have he : P.comp c F = fun x => F (P.merge k x.1 (A x.2 x.1), x.2) := by
    funext x
    exact congrArg (fun u => F (u, x.2)) (heA x.2 x.1)
  rw [he]
  exact hh

end TensorEngine.BorelFeedback
