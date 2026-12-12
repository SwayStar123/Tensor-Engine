import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenMoments
import TensorEngine.Proofs.BorelFeedback.ExactReduction
import TensorEngine.Proofs.BorelFeedback.VarDim.PrefixTransport

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {p : Scales}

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
  unfold Program.frozenEmbed Program.embed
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
  · simpa only [Function.comp_apply,Program.frozenEmbed,Program.embed,hi,if_true,id_eq] using he i hi
  · have hz : P.pivot p i = 0 := le_antisymm
      (le_of_not_gt fun hp => hi (mem_filter.2 ⟨mem_univ _,hp⟩)) (integral_nonneg fun _ => sq_nonneg _)
    have hE : P.deadAt p (∅ : Set ℕ) k = ∅ := by simp [Program.deadAt]
    simp only [Function.comp_apply,Program.frozenEmbed,Program.embed,hi,hE,Finset.notMem_empty,if_false,id_eq]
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

private lemma norm_picked_bound (S : Finset (Fin k)) (u : Row (Fintype.card ↑S)) (a : ℕ) :
    ‖picked S u a‖ ≤ ‖u‖ := by
  unfold picked
  split_ifs
  · exact norm_le_pi_norm u _
  · simpa using norm_nonneg u
  · simpa using norm_nonneg u

lemma scaled_frozen_embed_bound :
    ∃ A : ℝ, 1 ≤ A ∧ ∀ u, ‖P.frozenEmbed p k u‖ ≤ A * ‖u‖ := by
  let A := 1 + ∑ i : Fin k, ∑ a ∈ P.keep p i (cls P.mat P.tr i), |P.coef p i a|
  have hA : 1 ≤ A := le_add_of_nonneg_right (Finset.sum_nonneg fun _ _ =>
    Finset.sum_nonneg fun _ _ => abs_nonneg _)
  refine ⟨A,hA,fun u => (pi_norm_le_iff_of_nonneg (mul_nonneg (zero_le_one.trans hA)
    (norm_nonneg u))).2 fun i => ?_⟩
  unfold Program.frozenEmbed Program.embed
  split_ifs
  · exact (norm_picked_bound _ _ _).trans (le_mul_of_one_le_left (norm_nonneg _) hA)
  · exact (norm_picked_bound (P.deadAt p ∅ k) 0 i).trans (by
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
          (by simpa only [Real.norm_eq_abs] using norm_picked_bound (P.pos p k) u a) (abs_nonneg _)
      _ = (∑ a ∈ P.keep p i (cls P.mat P.tr i), |P.coef p i a|) * ‖u‖ := by rw [Finset.sum_mul]
      _ ≤ A * ‖u‖ := by
        apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
        have hh : (∑ a ∈ P.keep p i (cls P.mat P.tr i), |P.coef p i a|) ≤
            ∑ j : Fin k, ∑ a ∈ P.keep p j (cls P.mat P.tr j), |P.coef p j a| :=
          Finset.single_le_sum (f := fun j : Fin k => ∑ a ∈ P.keep p j (cls P.mat P.tr j), |P.coef p j a|)
            (fun j _ => Finset.sum_nonneg fun a _ => abs_nonneg _) (Finset.mem_univ i)
        exact hh.trans (le_add_of_nonneg_left zero_le_one)

lemma constant_jointBorel (h : ConstantHyp P p K) : P.jointBorel K := by
  obtain ⟨_,hs,hi,_⟩ := h
  refine ⟨⟨fun i hik => (hi.1 i hik).1.1,?_⟩,?_⟩
  · intro j
    have hI := hi.2 j
    generalize P.scalar j = s at hI ⊢
    cases s with
    | map Φ => trivial
    | moment ψ => exact hI.1.1
  · intro j
    have hM := hs.2 j
    generalize P.scalar j = s at hM ⊢
    cases s with
    | map Φ => exact hM.1
    | moment ψ => trivial

lemma constant_frozen_growth (h : ConstantHyp P p K) (hk : k < K) :
    PolyBounded (P.freeze p k) := by
  obtain ⟨_,r,hr,A,d,hA⟩ := (h.2.2.1.1 k hk).1
  exact ⟨A,d,fun u => hA u _ (by simpa using hr.le)⟩

/-- The constant branch's common full-row null set pulls back to the retained reference law. -/
lemma constant_exact_at_frozen {c : C} {f : Row K × Row L → ℝ} (h : ConstantHyp P p K)
    (hf : H1 (P.pop p K).law (P.pop p K).θ (P.classTest c f)) :
    let b : Coefficients L := fun j _ => P.coef p j
    ExactCore P p K ∅ b ∧ P.integrands (fun _ => P.compHyp p b) K ∧ P.compHyp p b (P.classTest c f) := by
  intro b
  have hB := constant_jointBorel h
  have hg (j : ℕ) (hj : j < K) := constant_frozen_growth h hj
  have hcomp (j : ℕ) (hj : j ≤ K) (f : Row j × Row L → ℝ)
      (hF : H1 (P.pop p j).law (P.pop p j).θ f) : P.compHyp p b f := by
    obtain ⟨A,hA,hbound⟩ := scaled_frozen_embed_bound (P := P) (p := p) (k := j)
    have hφ : (fun x : Row (Fintype.card ↑(P.pos p j)) × Row L =>
        f (P.embed p ∅ b j x.2 x.1 0, x.2)) = fun x => f (P.frozenEmbed p j x.1,x.2) := by
      funext x
      rfl
    exact ⟨hF.1.1,hφ.symm ▸ h1_measurable_pullback measurable_frozenEmbed hA hbound
      (scaled_reduced_frozen_pushforward hB hg hj) hF⟩
  obtain ⟨hσ,hs,hi,hx⟩ := h
  refine ⟨⟨hs,fun _ _ _ _ _ => rfl,fun _ _ _ => measurable_const,fun _ h => h.elim,
    fun _ h => h.elim,?_⟩,⟨fun j hj => hcomp j hj.le _ (hi.1 j hj),?_⟩,hcomp K le_rfl _ hf⟩
  · intro j hj hz _
    obtain ⟨r,hr,N,hmN,hN,hExact⟩ := hx j hj hz
    let G := P.frozenEmbed p j
    have hm : Measurable G := measurable_frozenEmbed
    refine ⟨r,hr,G ⁻¹' N,hmN.preimage hm,?_,hσ.mono hj,?_⟩
    · rw [← Measure.map_apply hm hmN, scaled_reduced_frozen_pushforward hB hg hj.le, hN]
    · intro u hu v t ht
      have hempty : P.deadAt p (∅ : Set ℕ) j = ∅ := by simp [Program.deadAt]
      have hc : Fintype.card ↑(P.deadAt p (∅ : Set ℕ) j) = 0 := by simp [hempty]
      letI : Subsingleton (Row (Fintype.card ↑(P.deadAt p (∅ : Set ℕ) j))) := by
        rw [hc]
        infer_instance
      rw [show v = 0 from Subsingleton.elim _ _]
      exact hExact (G u) hu t ht
  · intro j
    have hh := hi.2 j
    generalize P.scalar j = s at hh ⊢
    cases s with
    | map Φ => trivial
    | moment ψ => exact hcomp _ (hs.1 j) _ hh

lemma constant_to_exact {c : C} {f : Row K × Row L → ℝ} (h : ConstantHyp P p K)
    (hf : H1 (P.pop p K).law (P.pop p K).θ (P.classTest c f)) :
    ExactHyp P p K c f := ⟨fun j _ => P.coef p j,constant_exact_at_frozen h hf⟩

end TensorEngine.BorelFeedback.VarDim
