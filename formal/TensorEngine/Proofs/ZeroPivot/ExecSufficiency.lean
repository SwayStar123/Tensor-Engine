import TensorEngine.Proofs.BorelFeedback.ExactReduction
import TensorEngine.Proofs.ZeroPivot.ExecEmbed
import TensorEngine.Proofs.ZeroPivot.ExecTransfer

open Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded)
open TensorEngine.Rate (FastRate rateClosed_fastRate)

variable {M L K : ℕ} {P : Program M L}

/-- The population mean of an (H1) test is its mean after the frozen reconstruction of the reduced law. -/
lemma center_eq_comp (h : Standing P K) {F : Row K × Row L → ℝ} (hF : Measurable F) :
    P.center F = ∫ x, P.comp (fun j _ => P.coef j) F (x, (P.pop K).θ) ∂P.reducedLaw K := by
  unfold Program.center
  rw [← reduced_frozen_pushforward h K le_rfl,
    integral_map (f := fun u => F (u, (P.pop K).θ)) (measurable_frozen_embed P K).aemeasurable
      (hF.comp (measurable_id.prodMk measurable_const)).aestronglyMeasurable]
  rfl

/-- Fast exactness of the executed inputs, positive-pivot concentration and scalar rate give every (H1) test. -/
theorem testRate_of_exec_exact (h : Standing P K) (hex : P.badRate K fun _ => {G | ¬ P.execExact G})
    (hP : P.PRate K) (hS : ScalarRate (k := K) P fun _ => Set.univ)
    {F : Row K × Row L → ℝ} (hF : H1 (P.pop K).law (P.pop K).θ F) :
    TestRate P (fun _ => Set.univ) F := by
  have hF' := fixed_h1_comp h le_rfl hF
  have hy : ∀ g : Row (Fintype.card ↑(P.pos K)) → ℝ, Measurable g → PolyBounded g → ∀ η > 0,
      FastRate fun n => matsLaw M n {W | η ≤ |avg (fun i => g (pick (P.pos K) (P.run n K W i))) -
        ∫ u, g u ∂P.reducedLaw K|} := by
    intro g hg hp η hη
    have := hP g hg hp η hη
    unfold Program.badRate at this
    have hc : P.center (fun x : Row K × Row L => g (pick (P.pos K) x.1)) = ∫ u, g u ∂P.reducedLaw K := by
      unfold Program.center Program.reducedLaw
      rw [integral_map (measurable_pick _).aemeasurable hg.aestronglyMeasurable]
    refine FastRate.mono (fun n _ => measure_mono ?_) this
    intro W hW
    exact ⟨trivial, by simpa [hc, Program.stat] using hW⟩
  have ht : ∀ δ > 0, FastRate fun n => matsLaw M n
      {W | δ ≤ ‖P.evalScalars (P.run n K W) - (P.pop K).θ‖} := by
    intro δ hδ
    have := hS δ hδ
    unfold Program.badRate at this
    refine FastRate.mono (fun n _ => measure_mono ?_) this
    intro W hW
    exact ⟨trivial, hW⟩
  intro ε hε
  have key := h1_rate_transfer (fun n => matsLaw M n) (fun n W i => pick (P.pos K) (P.run n K W i))
    (fun n W => P.evalScalars (P.run n K W)) hy ht hF' hε
  refine FastRate.mono (fun n _ => ?_) (rateClosed_fastRate.add hex key)
  refine (measure_mono ?_).trans (measure_union_le _ _)
  intro W hW
  by_cases hx : P.execExact (P.run n K W)
  · right
    have hrow (i : Fin n) : F (P.run n K W i, P.evalScalars (P.run n K W)) =
        P.comp (fun j _ => P.coef j) F (pick (P.pos K) (P.run n K W i), P.evalScalars (P.run n K W)) := by
      change _ = F (P.frozenEmbed K (pick (P.pos K) (P.run n K W i)), _)
      rw [run_row_eq_frozenEmbed h W hx i]
    have hW' : ε ≤ |P.stat F (P.run n K W) - P.center F| := hW.2
    rw [center_eq_comp h hF.1.1] at hW'
    change ε ≤ _
    simpa only [Program.stat, hrow] using hW'
  · exact Or.inl hx

end TensorEngine.BorelFeedback
