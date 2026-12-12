import TensorEngine.Proofs.BorelFeedback.PopulationRank
import TensorEngine.Proofs.BorelFeedback.VarDim.ExactGram
import TensorEngine.Proofs.BorelFeedback.VarDim.ExactPrefix
import TensorEngine.Proofs.BorelFeedback.VarDim.SquareTests

open MeasureTheory Filter Finset
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward

variable {M L K k d r : ℕ} {P : BorelFeedback.Program M L} {b : Coefficients L}

private lemma square_bad {B : ∀ n, Set (Fin n → Row k)}
    (h : Rate (C := Unit) ⊤ (fun n => matsLaw M (Width n) (P.run (Width n) k ⁻¹' B (Width n)))) :
    P.badRate k B :=
  (square_rate (fun n => matsLaw M n (P.run n k ⁻¹' B n))).1 h

private lemma square_bad_congr {B : ∀ n, Set (Fin n → Row k)}
    {A : ∀ n : PosProfile Unit, Set (Draw M n)}
    (h : Rate ⊤ (fun n => matsLaw M (Width n) (A n)))
    (he : ∀ n W, P.run (Width n) k W ∈ B (Width n) ↔ W ∈ A n) : P.badRate k B := by
  apply square_bad
  have he' (n) : P.run (Width n) k ⁻¹' B (Width n) = A n := Set.ext (he n)
  simp_rw [he']
  exact h

/-- Transfer finitely many summable rank events under an arbitrary coupling. -/
lemma rank_events_eventually {Ω : Type*} [MeasurableSpace Ω]
    (hr : ∀ k ≤ K, ∀ w, P.badRate k fun _ =>
      {G | Module.finrank ℝ (finiteInputSpan P w G) ≠ popInputRank P k w})
    (he : ∀ k ≤ K, P.badRate k (fun _ => P.rankEventᶜ))
    (μ : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ) (hc : Coupled μ W) :
    ∀ᵐ x ∂μ, ∀ᶠ n in atTop, ∀ k ≤ K, (P.run n k (W n x) ∈ P.rankEvent) ∧
      ∀ w, Module.finrank ℝ (finiteInputSpan P w (P.run n k (W n x))) = popInputRank P k w := by
  have hM {B : ∀ n, Set (Idx M n → ℝ)} (hB : TensorEngine.Rate.FastRate fun n => matsLaw M n (B n)) :
      ∀ᵐ x ∂μ, ∀ᶠ n in atTop, W n x ∉ B n :=
    ProgramsAS.ae_eventually_of_summable (TensorEngine.Rate.invSq_summable (fun _ => prob_le_one) hB.invSqRate)
      μ W hc.1 hc.2
  have hs : ∀ᵐ x ∂μ, ∀ k : Fin (K+1), ∀ᶠ n in atTop, P.run n k (W n x) ∈ P.rankEvent := by
    refine ae_all_iff.2 fun k => ?_
    exact (hM (he k (Nat.le_of_lt_succ k.isLt))).mono fun x hx =>
      hx.mono fun _ h => by simpa using h
  have ht : ∀ᵐ x ∂μ, ∀ k : Fin (K+1), ∀ w : Fin (2*M), ∀ᶠ n in atTop,
      Module.finrank ℝ (finiteInputSpan P w (P.run n k (W n x))) = popInputRank P k w := by
    refine ae_all_iff.2 fun k => ae_all_iff.2 fun w => ?_
    exact (hM (hr k (Nat.le_of_lt_succ k.isLt) w)).mono fun x hx =>
      hx.mono fun _ h => by simpa using h
  filter_upwards [hs, ht] with x hxs hxt
  have hxs' := Filter.eventually_all.2 hxs
  have hxt' := Filter.eventually_all.2 (fun k => Filter.eventually_all.2 (hxt k))
  filter_upwards [hxs', hxt'] with n h1 h2 k hk
  exact ⟨h1 ⟨k, Nat.lt_succ_of_le hk⟩, h2 ⟨k, Nat.lt_succ_of_le hk⟩⟩

lemma square_prefix_stable (h : BorelFeedback.HybridHyp P K ∅ b) : PrefixRankStable P K := by
  have hv := (square_valid P h.standing (.hybrid ∅ b)).2 h
  have hl := square_active_limits (K := K) P
  have he (k : ℕ) (hk : k ≤ K) : P.badRate k (fun _ => P.rankEventᶜ) := by
    refine square_bad_congr (exact_rank_event_rate hv hl hk) ?_
    exact fun n W => not_congr (square_rankEvent_same P n W).symm
  have hr (k : ℕ) (hk : k ≤ K) (w : Fin (2*M)) :
      P.badRate k fun _ => {G | Module.finrank ℝ (finiteInputSpan P w G) ≠ popInputRank P k w} := by
    refine square_bad_congr (exact_prefix_rank_rate hv hl hk w) ?_
    intro n W
    have hw : windowSpan (squareInstance P) .source k w n W =
        finiteInputSpan P w (P.run (Width n) k W) := by
      unfold windowSpan
      rw [square_run_same,square_xin]
      rfl
    have hrank := congrArg (fun V : Submodule ℝ (Row (Width n)) => Module.finrank ℝ V) hw
    simp only [Set.mem_ofPred_eq,hrank,popInputRank_eq_retained_card h.standing hk,
      BorelFeedback.Program.retainedClass,liveInputs,square_mat,square_tr,square_pivot]
  exact ⟨hr,he,rank_events_eventually hr he⟩

lemma square_relation_rate (h : BorelFeedback.HybridHyp P K ∅ b)
    {y : Row K × Row L → ℝ} {Y : Row K × Row L → Row d} {a : Row L → Row d}
    (hu : UniformRelation P b y Y a) : RelationRate P y Y a := by
  obtain ⟨hy,hY,ha,hr⟩ := hu
  let A := {x : Row K × Row L | y x = ∑ j, a x.2 j * Y x j}
  have hm : MeasurableSet A := measurableSet_eq_fun hy (Finset.measurable_sum _ fun j _ =>
    ((measurable_pi_apply j).comp (ha.comp measurable_snd)).mul ((measurable_pi_apply j).comp hY))
  have hv := (square_valid P h.standing (.hybrid ∅ b)).2 h
  have hA : LocalIdentity (squareInstance P) unitScales b () A :=
    square_uniform P (A := A) (b := b) hr
  apply square_bad_congr (exact_relation_rate hv (square_active_limits P) le_rfl () hm hA)
  intro n W
  simp only [Set.mem_ofPred_eq,A,Program.observe,Program.parameters,square_active_width,square_run_same,
    square_scalars,square_mask,Fin.isLt,true_and,ne_eq]

private lemma square_gram (P : BorelFeedback.Program M L) (Y : Row K × Row L → Row d)
    (n : PosProfile Unit) (W : Draw M n) :
    gram (squareInstance P) .source () Y n W = empiricalGram P Y (P.run (Width n) K W) := by
  simp only [gram,empiricalGram,avg,Program.observe,Program.parameters,square_active_width,
    square_run_same,square_scalars,square_mask]

private lemma square_class_law (P : BorelFeedback.Program M L) (K : ℕ) :
    (squareInstance P).classLaw unitScales K () = (P.pop K).law := by
  rw [Program.classLaw,square_population,
    show (squareInstance P).mask (k := K) () = id from funext (square_mask P),Measure.map_id]

lemma square_lifted (h : BorelFeedback.HybridHyp P K ∅ b) {Y : Row K × Row L → Row d}
    (hY : Measurable Y) (ht : ∀ i, (StagePolicy.hybrid ∅ b).Test P (fun x => Y x i))
    {a : Fin r → Row L → Row d} (ha : KernelLifts P b Y a) : LiftedGramRate P Y a := by
  obtain ⟨hc,hi,hs,δ,hδ,N,hN,hN₀,he⟩ := ha
  have hv := (square_valid P h.standing (.hybrid ∅ b)).2 h
  have hg : popGramOf (squareInstance P) () unitScales Y = populationGram P Y := by
    simp only [popGramOf,square_class_law,square_population,populationGram,BorelFeedback.Program.center]
  have ho (i : Fin d) : (squareInstance P).osc unitScales ∅ b
      ((squareInstance P).classTest () (fun x => Y x i)) := by
    rw [square_classTest]
    exact (square_deadOsc P ∅ b _).2 ⟨(measurable_pi_apply i).comp hY,ht i⟩
  have hl (i : Fin r) : LocalIdentity (squareInstance P) unitScales b ()
      {x : Row K × Row L | ∑ j, a i x.2 j * Y x j = 0} :=
    square_uniform P (b := b) (A := {x | ∑ j, a i x.2 j * Y x j = 0})
      ⟨δ,hδ,N,hN,hN₀,fun u hu t ht => he u hu t ht i⟩
  have H := exact_lifted_gram_rate hv (square_active_limits P) () Y a hY ho
    (by rw [square_population]; exact hc) (by rw [square_population]; exact hi)
    (by rw [square_population,hg]; exact hs) hl
  apply square_bad_congr H
  intro n W
  simp only [Set.mem_ofPred_eq,hg,square_gram,Program.parameters,square_run_same,square_scalars]

lemma square_borel_gram (h : BorelFeedback.ConstantHyp P K) (Y : Row K → Row d)
    (hm : Measurable Y) :
    P.badRate K fun _ => {G |
      matrixKer (empiricalGram P (fun x => Y x.1) G) ≠ borelKernel P Y ∨
      (empiricalGram P (fun x => Y x.1) G).rank ≠ d - Module.finrank ℝ (borelKernel P Y)} := by
  have hc (ρ : Unit → ℝ) (hr : ρ ∈ ratioBox 1) : ConstantHyp (squareInstance P)
      ((squareInstance P).balanced ρ) K := by
    rw [show ρ = 1 from funext fun i => le_antisymm (hr.1 i).2 (hr.1 i).1,square_balanced]
    exact (square_constant P h.standing).2 h
  have hw : widthBox (C := Unit) 1 = Set.univ := by
    ext n
    simp only [widthBox,Set.mem_ofPred_eq,Set.mem_univ,iff_true,one_mul]
    intro i
    exact_mod_cast le_outerWidth n.1 i |>.trans_eq (square_minDim n).symm
  obtain ⟨N,hN,hRate⟩ :=
    (vardim_feedback_rank_box (squareInstance P) () le_rfl hc).2.2.2.1 d Y hm
  rw [square_balanced,square_class_law] at hN
  have hker : borelKernel P Y = N := by
    change Submodule.span ℝ (AEKer (P.pop K).law Y) = _
    rw [← hN,Submodule.span_eq]
  rw [hw,Filter.principal_univ] at hRate
  apply square_bad_congr hRate
  intro n W
  have hdim := congrArg (fun V : Submodule ℝ (Row d) => Module.finrank ℝ V) hker
  simp only [Set.mem_ofPred_eq,square_gram,hker,hdim,Function.comp_def]

end TensorEngine.BorelFeedback.VarDim
