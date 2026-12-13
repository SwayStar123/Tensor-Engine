import TensorEngine.Proofs.BorelFeedback.VarDim.ExactPrefix
import TensorEngine.Proofs.BorelFeedback.VarDim.ExactRelation
import TensorEngine.Proofs.BorelFeedback.VarDim.RankBox

open MeasureTheory Filter Finset
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K d r : ℕ}
    {P : Program C M L} {b : Coefficients L} {p : Scales} {v : Convention}
    {F : Filter (PosProfile C)}

/-- Parameter-dependent kernel lifts, tested after exact reconstruction at one reference.
    Neither full-row H1 nor a common null set for different population laws is needed. -/
theorem exact_lifted_gram_rate (h : Valid P p (.hybrid ∅ b) K) (hl : ActiveLimits P v p F K)
    (c : C) (Y : Row K × Row L → Row d) (a : Fin r → Row L → Row d)
    (hY : Measurable Y)
    (ht : ∀ i, P.osc p ∅ b (P.classTest c (fun x => Y x i)))
    (ha : ∀ i, Measurable (a i) ∧ ContinuousAt (a i) (P.pop p K).θ)
    (hi : LinearIndependent ℝ (fun i => a i (P.pop p K).θ))
    (hs : Submodule.span ℝ (Set.range fun i => a i (P.pop p K).θ) = matrixKer (popGramOf P c p Y))
    (he : ∀ i, LocalIdentity P p b c {x | ∑ j, a i x.2 j * Y x j = 0}) :
    Rate F fun n => matsLaw M (Width n) {W |
      (gram P v c Y n W).rank ≠ (popGramOf P c p Y).rank ∨
      matrixKer (gram P v c Y n W) ≠ Submodule.span ℝ (Set.range (fun j => a j (P.parameters v n K W)))} := by
  have hd : Module.finrank ℝ (matrixKer (popGramOf P c p Y)) = r := by
    rw [← hs,finrank_span_eq_card hi,Fintype.card_fin]
  have alg := programOsc_algebra (dead := ∅) (b := b) (valid_reduced_moments h le_rfl)
  have hc (g : Row K × Row L → ℝ) :
      CentersContinuous P (Set.univ : Set Unit) (fun _ => p) c g :=
    ⟨continuousOn_const,continuousOn_const⟩
  have hθ : P.Tails F v K c (fun _ => 0) (fun _ => p) (allDraws M) :=
    active_master h hl c (alg.1 0)
  rw [gram_rank_of_kernel_eq (popGramOf P c p Y) _ rfl,hd]
  simp only [or_comm (a := (gram P v c Y _ _).rank ≠ d-r)]
  refine lifted_kernel_of_rates P v c (G := (Set.univ : Set Unit)) (fun _ => p)
    (fun _ => ()) isCompact_univ (Eventually.of_forall fun _ => Set.mem_univ _)
    Y a hY (fun _ _ i => (ha i).2) (fun _ _ => ⟨hd,hi⟩) ?_ ⟨hc _,hθ⟩ ?_
  · intro i j
    exact ⟨hc _,active_master h hl c (alg.2 _ _ (ht i) (ht j)).2⟩
  · intro i
    have hm : Measurable (fun x => ∑ j, a i x.2 j * Y x j) :=
      Finset.measurable_sum _ fun j _ =>
        ((measurable_pi_apply j).comp ((ha i).1.comp measurable_snd)).mul
          ((measurable_pi_apply j).comp hY)
    exact exact_relation_rate h hl le_rfl c (measurableSet_eq_fun hm measurable_const) (he i)

/-- Fixed-centre prefix ranks, local identities and lifted kernels with varying coefficients. -/
theorem vardim_exact_rank :
    ∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
    (P : Program C M L) (p : Scales) (v : Convention) (F : Filter (PosProfile C)) (b : Coefficients L),
    Valid P p (.hybrid ∅ b) K → ActiveLimits P v p F K →
    (∀ k ≤ K, Rate F fun n => matsLaw M (Width n) (P.rankEvent p v n k)ᶜ) ∧
    (∀ k ≤ K, ∀ w : Fin (2*M), Rate F fun n => matsLaw M (Width n) {W |
      Module.finrank ℝ (windowSpan P v k w n W) ≠ (liveInputs P p k w).card}) ∧
    (∀ k ≤ K, ∀ c : C, ∀ A : Set (Row k × Row L), MeasurableSet A → LocalIdentity P p b c A →
      Rate F fun n => matsLaw M (Width n) {W |
        ∃ i : Fin (Width n), i.val < n.1 c ∧ Program.observe P v c n W i ∉ A}) ∧
    ∀ (c : C) (d r : ℕ) (Y : Row K × Row L → Row d) (a : Fin r → Row L → Row d),
      Measurable Y → (∀ i, P.osc p ∅ b (P.classTest c (fun x => Y x i))) →
      (∀ i, Measurable (a i) ∧ ContinuousAt (a i) (P.pop p K).θ) →
      LinearIndependent ℝ (fun i => a i (P.pop p K).θ) →
      Submodule.span ℝ (Set.range fun i => a i (P.pop p K).θ) = matrixKer (popGramOf P c p Y) →
      (∀ i, LocalIdentity P p b c {x | ∑ j, a i x.2 j * Y x j = 0}) →
      Rate F fun n => matsLaw M (Width n) {W |
        (gram P v c Y n W).rank ≠ (popGramOf P c p Y).rank ∨
        matrixKer (gram P v c Y n W) ≠ Submodule.span ℝ (Set.range (fun j => a j (P.parameters v n K W)))} := by
  intro C _ _ _ M L K P p v F b h hl
  exact ⟨fun _ hk => exact_rank_event_rate h hl hk,
    fun _ hk => exact_prefix_rank_rate h hl hk,
    fun _ hk c _ => exact_relation_rate h hl hk c,
    fun c _ _ Y a => exact_lifted_gram_rate h hl c Y a⟩

end TensorEngine.BorelFeedback.VarDim
