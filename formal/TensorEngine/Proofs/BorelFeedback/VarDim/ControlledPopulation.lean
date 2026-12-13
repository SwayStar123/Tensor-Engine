import TensorEngine.Proofs.BorelFeedback.VarDim.ControlledEnvelope
import TensorEngine.Proofs.BorelFeedback.VarDim.ForwardGaussian
import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenReconstruction
import TensorEngine.Proofs.BorelFeedback.VarDim.Generalizations

open MeasureTheory ProbabilityTheory Finset
open scoped Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
    {P : Program C M L} {b : Coefficients L}

def CtrlTest (P : Program C M L) (b : Coefficients L) {k : ℕ} (f : Row k × Row L → ℝ) : Prop :=
  Measurable f ∧ HCtrl (P.reducedLaw unitScales k) (P.pop unitScales k).θ
    (fun x => f (P.embed unitScales ∅ b k x.2 x.1 0,x.2))

structure CtrlData (P : Program C M L) (b : Coefficients L) (K : ℕ) : Prop where
  core : ExactCore P unitScales K ∅ b
  tests : P.integrands (fun _ => CtrlTest P b) K
  one : OneOrientation P K

namespace CtrlData

variable (h : CtrlData P b K)
include h

lemma borel : P.jointBorel K := by
  refine ⟨⟨fun j hj => (h.tests.1 j hj).1,?_⟩,?_⟩
  · intro j
    have hh := h.tests.2 j
    cases he : P.scalar j <;> rw [he] at hh
    · exact hh.1
    · trivial
  · intro j
    have hh := h.core.scalar.2 j
    cases he : P.scalar j <;> rw [he] at hh
    · trivial
    · exact hh.1

lemma noOpp (hk : k < K) {j : ℕ} (hj : j < k) : cls P.mat P.tr j ≠ oppClass P.mat P.tr k := by
  intro he
  obtain ⟨hm,ht⟩ := (cls_eq_opp_iff P.mat P.tr).1 he
  exact ht (h.one j (hj.trans hk) k hk hm)

lemma opp_empty (hk : k < K) : P.keep unitScales k (oppClass P.mat P.tr k) = ∅ := by
  apply eq_empty_of_forall_notMem
  intro j hj
  obtain ⟨hlt,he,_⟩ := mem_retained_iff.1 hj
  exact h.noOpp hk hlt he

lemma moments (hk : k ≤ K) : CtrlMoments (P.pop unitScales k).law := by
  letI := (forward_pop_gaussian_centered P unitScales K
    (fun _ hk _ hj => h.noOpp hk hj) k hk).1
  exact gaussian_ctrl_moments _

lemma reduced (hk : k ≤ K) : CtrlMoments (P.reducedLaw unitScales k) :=
  (h.moments hk).map (measurable_pick _) (norm_pick_le_reduced _)

/-- The controlled frozen gates have the L² data needed by the common Gram update. -/
private lemma population_data (hk : k ≤ K) :
    (∀ i < k, MemLp (P.freeze unitScales i) 2 (P.pop unitScales i).law) ∧
    (∀ j < k, P.pivot unitScales j = 0 → j ∉ (∅ : Set ℕ) →
      ∀ a ∈ P.keep unitScales j (cls P.mat P.tr j), b j (P.pop unitScales j).θ a = P.coef unitScales j a) := by
  induction k with
  | zero => exact ⟨fun _ hi => (Nat.not_lt_zero _ hi).elim,fun _ hj => (Nat.not_lt_zero _ hj).elim⟩
  | succ k ih =>
    have hk' : k < K := hk
    obtain ⟨hL,hC⟩ := ih hk'.le
    have hB := h.borel
    have hBk : P.jointBorel k := ⟨⟨fun a ha => hB.1.1 a (ha.trans hk'),hB.1.2⟩,hB.2⟩
    have hPush := scaled_reduced_frozen_pushforward_of_memLp (p := unitScales)
      hBk (fun i hi => window_inp_memLp_of_freeze hB (hi.trans hk').le
        (fun a ha => hL a (ha.trans_lt hi))) le_rfl
    have hG := h.tests.1 k hk'
    have hm : Measurable (P.freeze unitScales k) := hG.1.comp (measurable_id.prodMk measurable_const)
    have hK : MemLp (P.freeze unitScales k) 2 (P.pop unitScales k).law := by
      rw [← hPush]
      apply (memLp_two_iff_integrable_sq hm.aestronglyMeasurable).2
      apply (integrable_map_measure (hm.pow_const 2).aestronglyMeasurable measurable_frozenEmbed.aemeasurable).2
      have hf := (controlled_window_envelope hG.2).frozen
      have he (u) := hybrid_window_embed_at_center h.core.causal hk'.le hC u
      simp only [empty_dead_eq] at he
      simp_rw [he] at hf
      exact h.reduced hk'.le _ ((hm.comp measurable_frozenEmbed).pow_const 2)
        (by simpa only [sq,Function.comp_def,Program.freeze] using hf.mul hf)
    have hAll (i : ℕ) (hi : i < k+1) : MemLp (P.freeze unitScales i) 2 (P.pop unitScales i).law := by
      rcases Nat.lt_succ_iff_lt_or_eq.1 hi with hi | rfl
      · exact hL i hi
      · exact hK
    refine ⟨hAll,?_⟩
    intro j hj hz hd
    rcases Nat.lt_succ_iff_lt_or_eq.1 hj with hj | rfl
    · exact hC j hj hz hd
    · exact hybrid_window_center_coefficient hB h.core hk' hz hd
        (fun i hi => window_inp_memLp_of_freeze hB (hi.trans hk'.le)
          (fun a ha => hAll a (Nat.lt_succ_of_le (ha.trans hi)))) hC

lemma facts : WindowFacts P unitScales (.hybrid ∅ b) K :=
  ⟨h.borel,fun _ hi => window_inp_memLp_of_freeze h.borel hi.le
    (fun a ha => (h.population_data le_rfl).1 a (ha.trans_lt hi)),
    fun _ hj => (h.moments hj).poly,h.core⟩

lemma center (hk : k ≤ K) (u : Row (Fintype.card ↑(P.pos unitScales k))) :
    P.embed unitScales ∅ b k (P.pop unitScales k).θ u 0 = P.frozenEmbed unitScales k u := by
  have he := hybrid_window_embed_at_center h.core.causal hk (h.population_data hk).2 u
  simpa only [empty_dead_eq] using he

end CtrlData

/-- After frozen reconstruction the parameter-free test has zero oscillation. -/
lemma ctrl_parameter_free (P : Program C M 0) {g : Row k → ℝ} (hm : Measurable g) (hg : Controlled g) :
    CtrlTest P (fun j _ => P.coef unitScales j) (fun x => g x.1) := by
  let G := P.frozenEmbed unitScales k
  obtain ⟨A,hA,hG⟩ := scaled_frozen_embed_bound (P := P) (p := unitScales) (k := k)
  have hc : Controlled (fun u => g (G u)) :=
    hg.comp_growth (zero_le_one.trans hA) fun u => (hG u).trans
      (mul_le_mul_of_nonneg_left (le_add_of_nonneg_left zero_le_one) (zero_le_one.trans hA))
  obtain ⟨H,_,hH,hB⟩ := controlled_majorant hc
  refine ⟨hm.comp measurable_fst, (hm.comp (show Measurable G from measurable_frozenEmbed)).comp measurable_fst,
    1,one_pos,H,hH,fun u _ _ => hB u,fun _ _ => 0,?_,?_,∅,MeasurableSet.empty,measure_empty,?_⟩
  · exact fun _ _ _ => ⟨measurable_const,integrable_zero _ _ _,fun u => ⟨le_rfl,(abs_nonneg _).trans (hB u)⟩⟩
  · simp
  · intro r hr hr' u hu t ht
    rw [Subsingleton.elim t (P.pop unitScales k).θ, sub_self, abs_zero]

/-- At one orientation the Gaussian prefix law supplies the second moments for exactness. -/
lemma moment_free_controlled (P : Program C M 0) (ho : OneOrientation P K)
    (hm : ∀ k < K, Measurable (fun u => P.gate k u 0))
    (hg : ∀ k < K, Controlled (fun u => P.gate k u 0)) :
    CtrlData P (fun j _ => P.coef unitScales j) K := by
  have hB := moment_free_borel hm
  have hG := forward_pop_gaussian_centered P unitScales K (fun a ha j hj he => by
    obtain ⟨hmat,htr⟩ := (cls_eq_opp_iff P.mat P.tr).1 he
    exact htr (ho j (hj.trans ha) a ha hmat))
  have hl (a : ℕ) (ha : a < K) : MemLp (P.freeze unitScales a) 2 (P.pop unitScales a).law := by
    letI := (hG a ha.le).1
    simp only [Program.freeze, Subsingleton.elim (P.pop unitScales a).θ 0]
    apply (memLp_two_iff_integrable_sq (hm a ha).aestronglyMeasurable).2
    exact gaussian_ctrl_moments _ _ ((hm a ha).pow_const 2) (by simpa only [sq] using (hg a ha).mul (hg a ha))
  have hL (k : ℕ) (hk : k < K) :=
    window_inp_memLp_of_freeze hB hk.le (fun a ha => hl a (ha.trans_lt hk))
  have hs : ClassScales P unitScales := ⟨1,fun _ => one_ne_zero,rfl⟩
  refine ⟨constant_core (hs.prefix K) ⟨fun j => Fin.elim0 j,fun j => Fin.elim0 j⟩ hB hL
    (moment_free_relations hs hL),⟨?_,fun j => Fin.elim0 j⟩,ho⟩
  intro k hk
  rw [moment_free_gate]
  exact ctrl_parameter_free P (hm k hk) (hg k hk)

end TensorEngine.BorelFeedback.VarDim
