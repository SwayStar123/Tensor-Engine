-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Counterexamples
import TensorEngine.Proofs.BorelFeedback.Step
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

/-- Full-row exactness with constant coefficients pulls back under the frozen reconstruction. -/
lemma constant_hyp_to_hyp (h : ConstantHyp P K) : HybridHyp P K ∅ (fun j _ => P.coef j) := by
  sorry

/-- Thm 1.1B: full-vector scalar rates encode the finitely many scalar rates. -/
theorem borel_feedback_master (h : HybridHyp P K ∅ c) {F : Row K × Row L → ℝ} (hFm : Measurable F)
    (hF : H1 (P.reducedLaw K) (P.pop K).θ (P.comp c F)) :
    TestRate P (fun _ => Set.univ) F ∧ ScalarRate (k := K) P (fun _ => Set.univ) ∧ ASLimit.{u} P F := by
  have hs := rates_of_feedback_stage (.hybrid ∅ c) h (feedback_prefix_induction (.hybrid ∅ c) h K le_rfl)
  have ht := hs.2 F hFm ((deadOsc_empty_iff P c F).2 hF)
  exact ⟨ht, hs.1, as_of_test_and_scalar_rate h.standing hFm ht hs.1⟩

/-- Cor. 1.1A: arbitrary parameter-free Borel polynomial tests are included. -/
theorem borel_feedback_constant (h : ConstantHyp P K) :
    (∀ F : Row K × Row L → ℝ, H1 (P.pop K).law (P.pop K).θ F →
      TestRate P (fun _ => Set.univ) F ∧ ScalarRate (k := K) P (fun _ => Set.univ) ∧ ASLimit.{u} P F) ∧
    ∀ g : Row K → ℝ, Measurable g → PolyBounded g →
      TestRate P (fun _ => Set.univ) (fun x => g x.1) ∧
      ScalarRate (k := K) P (fun _ => Set.univ) ∧ ASLimit.{u} P (fun x => g x.1) := by
  have main := fun F (hF : H1 (P.pop K).law (P.pop K).θ F) =>
    borel_feedback_master (constant_hyp_to_hyp h) hF.1.1 (fixed_h1_comp h.standing le_rfl hF)
  exact ⟨main, fun g hg hp => main _ (h1_parameterFree hg hp _ _)⟩

/-- The frozen-part linear map for an exact coefficient family is Borel by its finite Borel coefficients. -/
lemma borel_exact_zero_map (h : HybridHyp P K ∅ c) (k : ℕ) (hk : k ≤ K)
    (hc : ∀ j < k, P.pivot j = 0 → ∀ a ∈ P.same j,
      c j (P.pop j).θ a = P.coef j a ∧ ContinuousAt (fun t => c j t a) (P.pop j).θ) :
    ∃ A : Row L → (Row (Fintype.card ↑(P.pos k)) →L[ℝ] Row (Fintype.card ↑(P.deadAt Set.univ k))),
      Measurable A ∧
      (∀ t u, P.embed ∅ c k t u 0 = P.merge k u (A t u)) ∧
      ContinuousAt A (P.pop k).θ ∧ A (P.pop k).θ = P.surrogate Set.univ k := by
  sorry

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

/-- Prop. 1.1B-rel: coefficient Borel measurability supplies the corrected Lemma 1.3(2) premise. -/
theorem borel_feedback_relation :
    (ConstantHyp P K → HybridHyp P K ∅ (fun j _ => P.coef j)) ∧
    (∀ c, HybridHyp P K ∅ c → ∀ k ≤ K, ∀ F : Row k × Row L → ℝ, P.osc F →
      H1 (P.reducedLaw k) (P.pop k).θ (P.comp c F)) ∧
    (∃ (Q : Program 1 1) (c : Coefficients 1), HybridHyp Q 2 ∅ c ∧ ¬ ConstantHyp Q 2) ∧
    (∃ Q : Program 1 4, Standing Q 3 ∧ Q.integrands 3 (fun _ F => Q.osc F) ∧
      ¬ ∃ c : Coefficients 4, HybridHyp Q 3 ∅ c) :=
  ⟨constant_hyp_to_hyp, fun _ h _ hk _ => exact_osc_comp h hk, oscillation_relation_witnesses⟩

/-- Tail, probability, and almost-sure upgrades from a rate restricted to a prefix event. -/
def RankUpgrades (P : Program M L) {k : ℕ} (F : Row k × Row L → ℝ) : Prop :=
  (P.badRate k (fun _ => P.rankEventᶜ) → TestRate P (fun _ => Set.univ) F ∧ ASLimit.{u} P F) ∧
  (Tendsto (fun n => matsLaw M n (P.run n k ⁻¹' P.rankEventᶜ)) atTop (𝓝 0) →
    ∀ ε > 0, Tendsto (fun n => matsLaw M n (P.run n k ⁻¹' {G | ε ≤ |P.stat F G - P.center F|}))
      atTop (𝓝 0)) ∧
  ∀ {Ω : Type u} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ), Coupled μ W →
    (∀ᵐ w ∂μ, ∀ᶠ n in atTop, P.run n k (W n w) ∈ P.rankEvent) →
    ∀ᵐ w ∂μ, Tendsto (fun n => P.stat F (P.run n k (W n w))) atTop (𝓝 (P.center F))

lemma prefix_rank_upgrades (h : Standing P K) {F : Row K × Row L → ℝ} (hmF : Measurable F)
    (hr : TestRate P (fun _ => P.rankEvent) F) (hs : ScalarRate (k := K) P (fun _ => P.rankEvent)) :
    RankUpgrades.{u} P F := by
  sorry

/-- Thm 1.3: all estimates are restricted to the cumulative prefix rank event, which can be null. -/
theorem borel_feedback_prefix_rank (h : Standing P K) (hi : P.integrands K (fun _ F => P.osc F))
    {F : Row K × Row L → ℝ} (hmF : Measurable F) (hF : P.osc F) :
    TestRate P (fun _ => P.rankEvent) F ∧ ScalarRate (k := K) P (fun _ => P.rankEvent) ∧
      RankUpgrades.{u} P F := by
  have hs := rates_of_feedback_stage .restricted ⟨h, hi⟩
    (feedback_prefix_induction .restricted ⟨h, hi⟩ K le_rfl)
  exact ⟨hs.2 F hmF hF, hs.1, prefix_rank_upgrades h hmF (hs.2 F hmF hF) hs.1⟩

/-- Repaired Thm 1.2: exact relations must hold for every dead-coordinate vector. -/
theorem borel_feedback_hybrid {dead : Set ℕ} (h : HybridHyp P K dead c)
    {F : Row K × Row L → ℝ} (hFm : Measurable F) (hF : P.deadOsc dead c F) :
    TestRate P (fun _ => Set.univ) F ∧ ScalarRate (k := K) P (fun _ => Set.univ) ∧ ASLimit.{u} P F := by
  have hs := rates_of_feedback_stage (.hybrid dead c) h
    (feedback_prefix_induction (.hybrid dead c) h K le_rfl)
  exact ⟨hs.2 F hFm hF, hs.1, as_of_test_and_scalar_rate h.standing hFm (hs.2 F hFm hF) hs.1⟩

/-- The two kinds of scalar instruction in the frozen law's recursion. -/
def FrozenScalarRecursion (P : Program M L) (K : ℕ) : Prop :=
  ∀ j, let t := (P.pop K).θ
    t j = match P.scalar j with
      | .map Φ => Φ (prior j t)
      | .moment ψ => ∫ u, ψ (u, prior j t) ∂(limLaw P.mat P.tr 1 P.freeze 1 (P.time j))

lemma scalar_recursion_frozen (h : Standing P K) : FrozenScalarRecursion P K := by
  sorry

lemma frozen_tp3_law (h : Standing P K) :
    limLaw P.mat P.tr 1 P.freeze 1 K =
      (stdPi K).map (zRow P.mat P.tr 1 P.freeze 1 K) := by
  sorry

/-- Prop. 1.5: square law identification with the existing TP3 expected-partial (normal-equations) Z.
    The scalar continuity and Borel hypotheses on unfrozen code are unused in this identification. -/
theorem borel_feedback_identification (h : Standing P K) :
    (∀ k ≤ K, (P.pop k).law = limLaw P.mat P.tr 1 P.freeze 1 k) ∧
    (P.pop K).law = (stdPi K).map (zRow P.mat P.tr 1 P.freeze 1 K) ∧
    FrozenScalarRecursion P K :=
  ⟨pop_eq_frozen h, (pop_eq_frozen h K le_rfl).trans (frozen_tp3_law h), scalar_recursion_frozen h⟩

end TensorEngine.BorelFeedback
