import TensorEngine.Proofs.BorelFeedback.ReducedRowGeometry
import TensorEngine.Proofs.BorelFeedback.VarDim.PrefixTransport

open Set Filter Finset MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {p : Scales}

lemma empty_dead_eq (P : Program C M L) (p : Scales) (k : ℕ)
    (u : Row (Fintype.card ↑(P.deadAt p ∅ k))) : u = 0 := by
  funext i
  have hi := ((Fintype.equivFin ↑(P.deadAt p ∅ k)).symm i).property
  simp [Program.deadAt, zeroSlots] at hi

/-- With all zero pivots kept as free coordinates, the partition reassembles any row. -/
lemma embed_all_picks (b : Coefficients L) (t : Row L) (u : Row k) :
    P.embed p Set.univ b k t (pick (P.pos p k) u) (pick (P.deadAt p Set.univ k) u) = u := by
  have he (S : Finset (Fin k)) (j : Fin k) (hj : j ∈ S) : picked S (pick S u) j = u j := by
    simp [picked, pick, j.isLt, hj]
  funext j
  by_cases hj : j ∈ P.pos p k
  · simp only [Program.embed, rebuildRow, if_pos hj, he _ _ hj]
  · have hq : 0 ≤ P.pivot p j := integral_nonneg (fun _ => sq_nonneg _)
    have hz : P.pivot p j = 0 :=
      le_antisymm (le_of_not_gt fun hp => hj (by simp [Program.pos, positiveSlots,hp])) hq
    have hd : j ∈ P.deadAt p Set.univ k := by simp [Program.deadAt, zeroSlots,hz]
    simp only [Program.embed, rebuildRow, if_neg hj, if_pos hd, he _ _ hd]

/-- On the restricted branch the joint polynomial bound yields global growth of every frozen gate. -/
lemma restricted_frozen_growth (h : RestrictedHyp P p K) (hk : k < K) :
    PolyBounded (P.freeze p k) := by
  obtain ⟨r,A,d,N,D,H⟩ := (h.2.1 k hk).2
  let θ := (P.pop p k).θ
  have hg (u : Row k) :=
    H.growth (pick (P.pos p k) u) (pick (P.deadAt p Set.univ k) u) θ
      (show ‖θ - (P.pop p k).θ‖ ≤ r from by
        change ‖θ-θ‖ ≤ r
        simpa only [sub_self,norm_zero] using H.envelope.positive.le)
  have hh (u : Row k) : |P.freeze p k u| ≤ A *
      (1+‖pick (P.pos p k) u‖+‖pick (P.deadAt p Set.univ k) u‖)^d := by
    simpa only [embed_all_picks, Program.freeze] using hg u
  have hA : 0 ≤ A := by
    have h := (abs_nonneg _).trans (H.growth 0 0 (P.pop p k).θ (by simpa using H.envelope.positive.le))
    simpa using h
  have hpick (S : Finset (Fin k)) (u : Row k) : ‖pick S u‖ ≤ ‖u‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun j => norm_le_pi_norm u _
  refine ⟨A*2^d,d,fun u => (hh u).trans ?_⟩
  calc
    _ ≤ A * (2*(1+‖u‖))^d :=
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by
        linarith [hpick (P.pos p k) u, hpick (P.deadAt p Set.univ k) u]) _) hA
    _ = _ := by rw [mul_pow, mul_assoc]

/-- The frozen gates before `K` and zero after: Borel and polynomially bounded at every index. -/
def clippedFrozen (P : Program C M L) (p : Scales) (K : ℕ) (a : ℕ) (u : Row a) : ℝ :=
  if a < K then P.freeze p a u else 0

lemma clippedFrozen_before {a : ℕ} (ha : a < K) :
    clippedFrozen P p K a = P.freeze p a := by
  funext u
  exact if_pos ha

private lemma clippedFrozen_after {a : ℕ} (ha : ¬ a < K) :
    clippedFrozen P p K a = 0 := by
  funext u
  exact if_neg ha

lemma measurable_clippedFrozen (hB : P.jointBorel K) (j : ℕ) :
    Measurable (clippedFrozen P p K j) := by
  by_cases hj : j < K
  · rw [clippedFrozen_before hj]
    exact (hB.1.1 j hj).comp ((measurable_id (α := Row j)).prodMk
      (measurable_const (a := (P.pop p j).θ)))
  · rw [clippedFrozen_after hj]
    exact measurable_const

lemma polynomial_clippedFrozen (hg : ∀ j < K, PolyBounded (P.freeze p j)) (j : ℕ) :
    PolyBounded (clippedFrozen P p K j) := by
  by_cases hj : j < K
  · rw [clippedFrozen_before hj]
    exact hg j hj
  · rw [clippedFrozen_after hj]
    exact PolyBounded.const 0

lemma inp_clippedFrozen_eq {a j : ℕ} (ha : a < K) :
    inp p.σ (clippedFrozen P p K) j a = inp p.σ (P.freeze p) j a := by
  funext u
  unfold inp
  split_ifs
  · rw [clippedFrozen_before ha]
  · rfl

/-- The reference population has every polynomial moment from its clipped finite prefix. -/
lemma polynomial_population (hB : P.jointBorel K) (hg : ∀ j < K, PolyBounded (P.freeze p j))
    (hk : k ≤ K) : PolyMoments (P.pop p k).law := by
  rw [pop_law_of_frozen P p (clippedFrozen P p K) (fun j hj => clippedFrozen_before (hj.trans_le hk))]
  exact polyMoments_limLaw (measurable_clippedFrozen (p := p) hB) (polynomial_clippedFrozen hg) k

lemma population_inp_memLp (hB : P.jointBorel K) (hg : ∀ j < K, PolyBounded (P.freeze p j))
    (hk : k < K) (a : ℕ) : MemLp (inp p.σ (P.freeze p) k a) 2 (P.pop p k).law := by
  by_cases ha : a ≤ k
  · rw [← inp_clippedFrozen_eq (ha.trans_lt hk)]
    have hm := Programs.Measurable.measurable_inp (σ := p.σ) (measurable_clippedFrozen (p := p) hB) k a
    have hp := polyBounded_inp (k := k) (σ := p.σ) (polynomial_clippedFrozen hg) a
    exact (memLp_two_iff_integrable_sq hm.aestronglyMeasurable).2
      ((polynomial_population hB hg hk.le).integrable (hm.pow_const 2).aestronglyMeasurable
        (by simpa only [sq] using hp.mul hp))
  · have he : inp p.σ (P.freeze p) k a = 0 := by
      funext u
      exact dif_neg ha
    rw [he]
    exact MemLp.zero

/-- Old frozen Gram entries are preserved by population prefix projection. -/
lemma scaled_population_gram_stage (hB : P.jointBorel K) {j k a b : ℕ} (hj : j ≤ k) (hk : k ≤ K)
    (hjK : j < K) (ha : a ≤ j) (hb : b ≤ j) :
    popGram p.σ (P.freeze p) (P.pop p j).law a b =
      popGram p.σ (P.freeze p) (P.pop p k).law a b := by
  have he (l : ℕ) :
      popGram p.σ (P.freeze p) (P.pop p l).law a b =
        popGram p.σ (clippedFrozen P p K) (P.pop p l).law a b := by
    simp only [popGram, inp_clippedFrozen_eq (ha.trans_lt hjK), inp_clippedFrozen_eq (hb.trans_lt hjK)]
  rw [he j, he k, pop_law_of_frozen P p (clippedFrozen P p K)
    (fun a ha => clippedFrozen_before ((ha.trans_le hj).trans_le hk)),
    pop_law_of_frozen P p (clippedFrozen P p K) (fun a ha => clippedFrozen_before (ha.trans_le hk))]
  exact popGram_stage (measurable_clippedFrozen (p := p) hB) hj ha hb

/-- The retained basis of each orientation is the same-class positive-pivot list. -/
lemma mem_keep_iff_positive_of_memLp (hB : P.jointBorel K) (hL : ∀ j < K, ∀ a,
    MemLp (inp p.σ (P.freeze p) j a) 2 (P.pop p j).law)
    (hk : k < K) {j : ℕ} {w : Fin (2*M)} :
    j ∈ P.keep p k w ↔ j < k ∧ cls P.mat P.tr j = w ∧ 0 < P.pivot p j := by
  unfold Program.keep
  rw [mem_retained_iff]
  have he (hj : j < k) : P.pivot p j = cholRec (cls P.mat P.tr)
      (popGram p.σ (P.freeze p) (P.pop p k).law) j j ^ 2 := by
    unfold Program.pivot
    rw [qStar_eq_cholRec_sq (hL j (hj.trans hk))]
    rw [cholRec_congr (cls P.mat P.tr) j
      (fun a b ha hb => scaled_population_gram_stage hB hj.le hk.le (hj.trans hk) ha hb) j]
  refine ⟨fun ⟨hj,hw,hp⟩ => ⟨hj,hw,?_⟩, fun ⟨hj,hw,hp⟩ => ⟨hj,hw,?_⟩⟩
  · rw [he hj]
    exact sq_pos_of_ne_zero hp
  · intro hz
    rw [he hj, hz] at hp
    norm_num at hp

/-- The retained basis of each orientation is the same-class positive-pivot list. -/
lemma mem_keep_iff_positive (hB : P.jointBorel K) (hg : ∀ j < K, PolyBounded (P.freeze p j))
    (hk : k < K) {j : ℕ} {w : Fin (2*M)} :
    j ∈ P.keep p k w ↔ j < k ∧ cls P.mat P.tr j = w ∧ 0 < P.pivot p j :=
  mem_keep_iff_positive_of_memLp hB (fun _ hj a => population_inp_memLp hB hg hj a) hk

/-- The frozen population recursion uses the actual finite prefix even when its unused tail is non-Borel. -/
lemma measurable_population_step (hB : P.jointBorel K) (hk : k < K) :
    Measurable (stepRow P.mat P.tr p.σ (P.freeze p) p.γ (P.pop p k).law) := by
  rw [scaled_stepRow_congr_prefix _ P.mat P.tr p.σ p.γ
    (g := clippedFrozen P p K) (fun a ha => (clippedFrozen_before (ha.trans_lt hk)).symm)]
  exact measurable_stepRow (measurable_clippedFrozen hB) _

lemma population_step_law :
    (P.pop p (k+1)).law =
      (((P.pop p k).law.prod (ProbabilityTheory.gaussianReal 0 1)).map
        (stepRow P.mat P.tr p.σ (P.freeze p) p.γ (P.pop p k).law)) := by
  change (((P.pop p k).law.prod (ProbabilityTheory.gaussianReal 0 1)).map
    (stepRow P.mat P.tr p.σ (P.pop p (k+1)).frozen p.γ (P.pop p k).law)) = _
  rw [scaled_stepRow_congr_prefix _ P.mat P.tr p.σ p.γ
    (fun a ha => frozen_at_prefix P p (Nat.lt_succ_of_le ha))]

lemma population_resStar_integrable_of_memLp (hL : ∀ a, MemLp (inp p.σ (P.freeze p) k a) 2 (P.pop p k).law) :
    Integrable (fun u => resStar P.mat P.tr p.σ (P.freeze p) (P.pop p k).law u ^ 2) (P.pop p k).law := by
  have hS : MemLp (fun u => ∑ a ∈ P.keep p k (cls P.mat P.tr k),
      P.coef p k a * inp p.σ (P.freeze p) k a u) 2 (P.pop p k).law :=
    memLp_finsetSum _ fun a _ => (hL a).const_mul _
  have hM : MemLp (resStar P.mat P.tr p.σ (P.freeze p) (P.pop p k).law) 2 (P.pop p k).law := (hL k).sub hS
  exact (memLp_two_iff_integrable_sq hM.aestronglyMeasurable).1 hM

lemma population_resStar_integrable (hB : P.jointBorel K) (hg : ∀ j < K, PolyBounded (P.freeze p j))
    (hk : k < K) :
    Integrable (fun u => resStar P.mat P.tr p.σ (P.freeze p) (P.pop p k).law u ^ 2) (P.pop p k).law :=
  population_resStar_integrable_of_memLp (population_inp_memLp hB hg hk)

/-- Marginalize to any earlier population prefix. -/
lemma population_window_restrRow (hB : P.jointBorel K) {j k : ℕ} (hjk : j ≤ k) (hk : k ≤ K) :
    ((P.pop p k).law).map (GenX.restrRow hjk) = (P.pop p j).law := by
  induction k with
  | zero =>
    have he : j = 0 := by omega
    subst j
    exact Measure.map_id
  | succ k ih =>
    by_cases hj : j ≤ k
    · have hm := GenX.measurable_restrRow hj
      have hi : Measurable (Fin.init : Row (k+1) → Row k) :=
        measurable_pi_iff.2 fun i => measurable_pi_apply i.castSucc
      change (Measure.map (GenX.restrRow hj ∘ Fin.init) (P.pop p (k+1)).law) = _
      rw [← Measure.map_map hm hi, population_map_init hB (Nat.lt_of_succ_le hk)]
      exact ih hj (Nat.le_of_succ_le hk)
    · have he : j = k+1 := by omega
      subst j
      exact Measure.map_id

private lemma population_scaled_zero_append (hB : P.jointBorel K)
    (hL : ∀ j < K, ∀ a, MemLp (inp p.σ (P.freeze p) j a) 2 (P.pop p j).law) {j : ℕ}
        (hj : j < K) (hz : P.pivot p j = 0) :
    ∀ᵐ u ∂(P.pop p (j+1)).law,
      eg u j = ∑ a ∈ P.keep p j (cls P.mat P.tr j), P.coef p j a * eg u a := by
  let μ := (P.pop p j).law
  let F := stepRow P.mat P.tr p.σ (P.freeze p) p.γ μ
  let E := {u : Row (j+1) | eg u j = ∑ a ∈ P.keep p j (cls P.mat P.tr j), P.coef p j a * eg u a}
  have hE : MeasurableSet E :=
    measurableSet_eq_fun (measurable_eg _ _) (Finset.measurable_sum _ fun a _ => (measurable_eg _ _).const_mul _)
  change ∀ᵐ u ∂(P.pop p (j+1)).law, u ∈ E
  rw [population_step_law (P := P) (p := p)]
  apply (ae_map_iff (p := fun u => u ∈ E) (measurable_population_step hB hj).aemeasurable hE).2
  refine ae_of_all _ fun z => ?_
  have hI := population_resStar_integrable_of_memLp (hL j hj)
  have hm := meanStar_of_qStar_eq_zero (θ := p.γ) hI hz z.1
  have he (a : ℕ) (ha : a ∈ P.keep p j (cls P.mat P.tr j)) : eg (F z) a = eg z.1 a := by
    have h := (mem_retained_iff.1 ha).1
    simp only [eg, dite_eq_left h, dite_eq_left (h.trans (Nat.lt_succ_self j)), F, stepRow]
    exact Fin.snoc_castSucc _ _ ⟨a,h⟩
  change eg (F z) j = ∑ a ∈ P.keep p j (cls P.mat P.tr j), P.coef p j a * eg (F z) a
  rw [Finset.sum_congr rfl (fun a ha => congrArg (fun x => P.coef p j a * x) (he a ha))]
  have hq : qStar P.mat P.tr p.σ (P.freeze p) μ = 0 := hz
  have hLast : eg (F z) j = meanStar P.mat P.tr p.σ (P.freeze p) p.γ μ z.1 := by
    have hfin : (⟨j,Nat.lt_succ_self j⟩ : Fin (j+1)) = Fin.last j := rfl
    simp only [F,eg,Nat.lt_succ_self,dite_eq_left,hfin,stepRow,Fin.snoc_last,hq,Real.sqrt_zero,zero_mul,add_zero]
  exact hLast.trans hm

private lemma population_scaled_zero_coordinate (hB : P.jointBorel K)
    (hL : ∀ j < K, ∀ a, MemLp (inp p.σ (P.freeze p) j a) 2 (P.pop p j).law) {j k : ℕ} (hjk : j < k) (hk : k ≤ K)
    (hz : P.pivot p j = 0) :
    ∀ᵐ u ∂(P.pop p k).law, eg u j = ∑ a ∈ P.keep p j (cls P.mat P.tr j), P.coef p j a * eg u a := by
  have ha := Nat.succ_le_of_lt hjk
  have hs := population_scaled_zero_append hB hL (hjk.trans_le hk) hz
  rw [← population_window_restrRow hB ha hk] at hs
  have hM : MeasurableSet {u : Row (j+1) | eg u j =
      ∑ a ∈ P.keep p j (cls P.mat P.tr j), P.coef p j a * eg u a} :=
    measurableSet_eq_fun (measurable_eg _ _)
      (Finset.measurable_sum _ fun a _ => (Programs.Measurable.measurable_eg (j+1) a).const_mul _)
  have ht := (ae_map_iff (GenX.measurable_restrRow ha).aemeasurable hM).1 hs
  filter_upwards [ht] with u hu
  have he (a : ℕ) (haj : a < j+1) : eg (GenX.restrRow ha u) a = eg u a := by
    simp only [eg, dite_eq_left haj, dite_eq_left (haj.trans_le ha)]
    rfl
  rw [he j (Nat.lt_succ_self _)] at hu
  exact hu.trans (Finset.sum_congr rfl fun a ham => by
    rw [he a ((mem_retained_iff.1 ham).1.trans (Nat.lt_succ_self j))])

/-- The fixed-coefficient reconstruction using precisely the reference innovations. -/
def Program.frozenEmbed (P : Program C M L) (p : Scales) (k : ℕ)
    (u : Row (Fintype.card ↑(P.pos p k))) : Row k :=
  P.embed p ∅ (fun a _ => P.coef p a) k 0 u 0

lemma measurable_frozenEmbed : Measurable (P.frozenEmbed p k) := by
  have hm (j : ℕ) : Measurable (fun u => picked (P.pos p k) u j) := by
    unfold picked
    split_ifs
    · exact measurable_pi_apply _
    · exact measurable_const
    · exact measurable_const
  refine measurable_pi_iff.2 fun i => ?_
  unfold Program.frozenEmbed Program.embed rebuildRow
  split_ifs
  · exact hm i
  · exact measurable_const
  · exact Finset.measurable_sum _ fun a _ => (hm a).const_mul _

/-- A scaled population row is recovered from its retained coordinates, almost everywhere. -/
lemma scaled_population_frozen_ae_of_memLp (hB : P.jointBorel K) (hL : ∀ j < K, ∀ a,
    MemLp (inp p.σ (P.freeze p) j a) 2 (P.pop p j).law)
    (hk : k ≤ K) : P.frozenEmbed p k ∘ pick (P.pos p k) =ᵐ[(P.pop p k).law] id := by
  have hA : ∀ᵐ u ∂(P.pop p k).law, ∀ i : Fin k, P.pivot p i = 0 →
      eg u i = ∑ a ∈ P.keep p i (cls P.mat P.tr i), P.coef p i a * eg u a := by
    apply ae_all_iff.2
    intro i
    by_cases hz : P.pivot p i = 0
    · simpa only [hz,true_implies] using population_scaled_zero_coordinate hB hL i.isLt hk hz
    · exact ae_of_all _ fun _ hu => (hz hu).elim
  filter_upwards [hA] with u hu
  have he (i : Fin k) (hi : i ∈ P.pos p k) :
      picked (P.pos p k) (pick (P.pos p k) u) i = u i := by simp [picked,pick,i.isLt,hi]
  funext i
  by_cases hi : i ∈ P.pos p k
  · simpa only [Function.comp_apply,Program.frozenEmbed,Program.embed, rebuildRow,hi,if_true,id_eq] using he i hi
  · have hz : P.pivot p i = 0 := le_antisymm
      (le_of_not_gt fun hp => hi (mem_filter.2 ⟨mem_univ _,hp⟩)) (integral_nonneg fun _ => sq_nonneg _)
    have hE : P.deadAt p (∅ : Set ℕ) k = ∅ := by simp [Program.deadAt, zeroSlots]
    simp only [Function.comp_apply,Program.frozenEmbed,Program.embed, rebuildRow,
      hi,hE,Finset.notMem_empty,if_false,id_eq]
    rw [← show eg u i.val = u i by simp [eg,i.isLt], hu i hz]
    apply Finset.sum_congr rfl
    intro a ha
    have ak : a < k := (mem_retained_iff.1 ha).1.trans i.isLt
    have hpos : 0 < P.pivot p a := ((mem_keep_iff_positive_of_memLp hB hL (i.isLt.trans_le hk)).1 ha).2.2
    rw [show picked (P.pos p k) (pick (P.pos p k) u) a = u ⟨a,ak⟩ from he ⟨a,ak⟩ (mem_filter.2 ⟨mem_univ _,hpos⟩),
      show eg u a = u ⟨a,ak⟩ by simp [eg,ak]]

lemma scaled_reduced_frozen_pushforward_of_memLp (hB : P.jointBorel K) (hL : ∀ j < K,
    ∀ a, MemLp (inp p.σ (P.freeze p) j a) 2 (P.pop p j).law)
    (hk : k ≤ K) : (P.reducedLaw p k).map (P.frozenEmbed p k) = (P.pop p k).law := by
  have hm : Measurable (pick (P.pos p k)) := measurable_pi_iff.2 fun _ => measurable_pi_apply _
  rw [Program.reducedLaw, Measure.map_map measurable_frozenEmbed hm,
    Measure.map_congr (scaled_population_frozen_ae_of_memLp hB hL hk), Measure.map_id]

lemma scaled_population_frozen_ae (hB : P.jointBorel K) (hg : ∀ a < K, PolyBounded (P.freeze p a))
    (hk : k ≤ K) : P.frozenEmbed p k ∘ pick (P.pos p k) =ᵐ[(P.pop p k).law] id :=
  scaled_population_frozen_ae_of_memLp hB (fun _ hj => population_inp_memLp hB hg hj) hk

lemma scaled_reduced_frozen_pushforward (hB : P.jointBorel K) (hg : ∀ a < K, PolyBounded (P.freeze p a))
    (hk : k ≤ K) : (P.reducedLaw p k).map (P.frozenEmbed p k) = (P.pop p k).law :=
  scaled_reduced_frozen_pushforward_of_memLp hB (fun _ hj => population_inp_memLp hB hg hj) hk

lemma scaled_frozen_embed_bound :
    ∃ A : ℝ, 1 ≤ A ∧ ∀ u, ‖P.frozenEmbed p k u‖ ≤ A * ‖u‖ := by
  let A := 1 + ∑ i : Fin k, ∑ a ∈ P.keep p i (cls P.mat P.tr i), |P.coef p i a|
  have hA : 1 ≤ A := le_add_of_nonneg_right (Finset.sum_nonneg fun _ _ =>
    Finset.sum_nonneg fun _ _ => abs_nonneg _)
  refine ⟨A,hA,fun u => (pi_norm_le_iff_of_nonneg (mul_nonneg (zero_le_one.trans hA)
    (norm_nonneg u))).2 fun i => ?_⟩
  unfold Program.frozenEmbed Program.embed rebuildRow
  split_ifs
  · exact (norm_picked_le_reduced _ _ _).trans (le_mul_of_one_le_left (norm_nonneg _) hA)
  · exact (norm_picked_le_reduced (P.deadAt p ∅ k) 0 i).trans (by
      simpa using mul_nonneg (zero_le_one.trans hA) (norm_nonneg u))
  · rw [Real.norm_eq_abs]
    calc
      _ ≤ ∑ a ∈ P.keep p i (cls P.mat P.tr i), |P.coef p i a * picked (P.pos p k) u a| :=
        Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ a ∈ P.keep p i (cls P.mat P.tr i), |P.coef p i a| * ‖u‖ := by
        apply Finset.sum_le_sum
        intro a _
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left
          (by simpa only [Real.norm_eq_abs] using norm_picked_le_reduced (P.pos p k) u a) (abs_nonneg _)
      _ = (∑ a ∈ P.keep p i (cls P.mat P.tr i), |P.coef p i a|) * ‖u‖ := by rw [Finset.sum_mul]
      _ ≤ A * ‖u‖ := by
        apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
        have hh : (∑ a ∈ P.keep p i (cls P.mat P.tr i), |P.coef p i a|) ≤
            ∑ j : Fin k, ∑ a ∈ P.keep p j (cls P.mat P.tr j), |P.coef p j a| :=
          Finset.single_le_sum (f := fun j : Fin k => ∑ a ∈ P.keep p j (cls P.mat P.tr j), |P.coef p j a|)
            (fun j _ => Finset.sum_nonneg fun a _ => abs_nonneg _) (Finset.mem_univ i)
        exact hh.trans (le_add_of_nonneg_left zero_le_one)

end TensorEngine.BorelFeedback.VarDim
