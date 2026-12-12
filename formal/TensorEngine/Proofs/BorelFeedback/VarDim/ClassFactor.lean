import TensorEngine.Proofs.BorelFeedback.VarDim.PrefixTransport
import Mathlib.Probability.Independence.Basic

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {p : Scales} {q : StagePolicy L}

/-- Split the positive coordinates into the active output-class blocks. -/
def splitPositive (P : Program C M L) (p : Scales) (k : ℕ)
    (u : Row k) (c : C) := pick (classPos P p k c) u

omit [DecidableEq C] [Nonempty C] in
/-- Independent innovations can be paired with independent blocks, then transformed blockwise. -/
private lemma map_independent_blocks {α β δ : Type*}
    [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace δ]
    {μ : Measure α} [IsProbabilityMeasure μ] (ν : Measure ℝ) [IsProbabilityMeasure ν]
    (f : C → α → β) (hf : ∀ c, Measurable (f c))
    (h : μ.map (fun x c => f c x) = Measure.pi (fun c => μ.map (f c)))
    (g : C → (β × ℝ) → δ) (hg : ∀ c, Measurable (g c)) :
    ∃ η : C → Measure δ,
      (∀ c, IsProbabilityMeasure (η c)) ∧
      (μ.prod (Measure.pi (fun _ : C => ν))).map
        (fun (x : α × (C → ℝ)) c => g c (f c x.1, x.2 c)) = Measure.pi η := by
  let μc := fun c => μ.map (f c)
  letI (c : C) : IsProbabilityMeasure (μc c) := inferInstanceAs (IsProbabilityMeasure (μ.map (f c)))
  let νπ : Measure (C → ℝ) := Measure.pi (fun _ => ν)
  let pack := (MeasurableEquiv.arrowProdEquivProdArrow β ℝ C).symm
  let z := Prod.map (fun x c => f c x) (id : (C → ℝ) → (C → ℝ))
  let out (x : C → β × ℝ) (c : C) := g c (x c)
  have hz : Measurable z := (measurable_pi_iff.2 hf).prodMap measurable_id
  have ho : Measurable out := measurable_pi_iff.2 fun c => (hg c).comp (measurable_pi_apply c)
  have hMP := (measurePreserving_arrowProdEquivProdArrow β ℝ C μc (fun _ => ν)).symm
  refine ⟨fun c => ((μc c).prod ν).map (g c), fun c =>
    (Measure.isProbabilityMeasure_map_iff (hg c).aemeasurable).2 inferInstance,?_⟩
  change (μ.prod νπ).map ((out ∘ pack) ∘ z) = _
  rw [← Measure.map_map (ho.comp pack.measurable) hz, ← Measure.map_map ho pack.measurable]
  change (((μ.prod νπ).map (Prod.map (fun x c => f c x) id)).map pack).map out = _
  rw [← Measure.map_prod_map _ _ (measurable_pi_iff.2 hf) measurable_id, h, Measure.map_id]
  change (((Measure.pi μc).prod (Measure.pi fun _ : C => ν)).map pack).map out = _
  rw [show ((Measure.pi μc).prod (Measure.pi fun _ : C => ν)).map pack = _ from hMP.map_eq]
  exact Measure.pi_map_pi (fun c => (hg c).aemeasurable)

private lemma mask_restrict (c : C) (x : Row k) {a : ℕ} (ha : a ≤ k) :
    P.mask c (GenX.restrRow ha x) = GenX.restrRow ha (P.mask c x) := by
  rfl

private lemma gate_mask_input (a : ℕ) (u : Row a) (t : Row L) :
    P.gate a (P.mask (P.inputClass a) u) t = P.gate a u t := by
  unfold Program.gate
  congr 1
  funext i
  by_cases hi : P.outputClass i = P.inputClass a <;> simp [Program.mask, hi]

/-- Each population update changes only one class, using its old row and a fresh coordinate. -/
private lemma masked_step_uses_one_block (f : (a : ℕ) → Row a → ℝ)
    (hf : ∀ a < k, f a = P.freeze p a) (μ : Measure (Row k))
    (x : Row k) (z : C → ℝ) (c : C) :
    P.mask c (stepRow P.mat P.tr p.σ f p.γ μ (x, z (P.outputClass k))) =
      P.mask c (stepRow P.mat P.tr p.σ f p.γ μ (P.mask c x, z c)) := by
  funext i
  refine Fin.lastCases ?_ (fun j => ?_) i
  · by_cases hc : P.outputClass k = c
    · subst c
      change (if P.outputClass k = P.outputClass k then
        stepRow P.mat P.tr p.σ f p.γ μ (x, z (P.outputClass k)) (Fin.last k) else 0) =
        (if P.outputClass k = P.outputClass k then
          stepRow P.mat P.tr p.σ f p.γ μ (P.mask (P.outputClass k) x, z (P.outputClass k)) (Fin.last k)
        else 0)
      simp only [ite_true, stepRow, Fin.snoc_last]
      suffices h : meanStar P.mat P.tr p.σ f p.γ μ x =
          meanStar P.mat P.tr p.σ f p.γ μ (P.mask (P.outputClass k) x) by rw [h]
      unfold meanStar
      congr 1
      · apply Finset.sum_congr rfl
        intro a ha
        obtain ⟨ha, hcls, _⟩ := mem_retained_iff.1 ha
        obtain ⟨hm,ht⟩ := (cls_eq_iff P.mat P.tr).1 hcls
        have hout : P.outputClass a = P.outputClass k := by simp [Program.outputClass, hm, ht]
        simp [eg, ha, Program.mask, hout]
      · apply Finset.sum_congr rfl
        intro a ha
        obtain ⟨ha, hcls, _⟩ := mem_retained_iff.1 ha
        obtain ⟨hm,ht⟩ := (cls_eq_opp_iff P.mat P.tr).1 hcls
        have hin : P.inputClass a = P.outputClass k := by
          cases h₁ : P.tr a <;> cases h₂ : P.tr k <;>
            simp_all [Program.inputClass, Program.outputClass]
        change dStar P.mat P.tr p.σ f p.γ μ a * inp p.σ f k a x =
          dStar P.mat P.tr p.σ f p.γ μ a * inp p.σ f k a (P.mask (P.outputClass k) x)
        simp only [inp, dif_pos ha.le, hf a ha, Program.freeze]
        change dStar P.mat P.tr p.σ f p.γ μ a * (p.σ a *
          P.gate a (GenX.restrRow ha.le x) (P.pop p a).θ) = _
        have he : GenX.restrRow ha.le (P.mask (P.outputClass k) x) =
            P.mask (P.inputClass a) (GenX.restrRow ha.le x) := by
          rw [← hin]
          exact (mask_restrict _ _ _).symm
        change _ = dStar P.mat P.tr p.σ f p.γ μ a *
          (p.σ a * P.gate a (GenX.restrRow ha.le (P.mask (P.outputClass k) x)) (P.pop p a).θ)
        rw [he,gate_mask_input]
    · simp [Program.mask, hc]
  · by_cases hc : P.outputClass j = c <;> simp [Program.mask, stepRow, hc]

lemma measurable_mask (c : C) {j : ℕ} : Measurable (P.mask c (k := j)) := by
  exact measurable_pi_iff.2 fun i => by
    by_cases hi : P.outputClass i = c <;> simp [Program.mask, hi, measurable_pi_apply]

/-- The full masked population rows are independent, before retaining any subset of coordinates. -/
lemma class_pop_mask_factor (h : P.jointBorel K) (hk : k ≤ K) :
    (P.pop p k).law.map (fun u c => P.mask c u) =
      Measure.pi (fun c => (P.pop p k).law.map (P.mask c)) := by
  let g (j : ℕ) (u : Row j) : ℝ := if j < K then P.freeze p j u else 0
  have hg (j : ℕ) : Measurable (g j) := by
    by_cases hj : j < K
    · have he := (h.1.1 j hj).comp ((measurable_id (α := Row j)).prodMk
          (measurable_const (a := (P.pop p j).θ)))
      change Measurable (fun u : Row j => P.gate j u (P.pop p j).θ) at he
      simpa only [g,if_pos hj,Program.freeze] using he
    · simp [g, hj]
  have hfreeze (j : ℕ) (hj : j < K) : g j = P.freeze p j := by simp [g,hj]
  rw [pop_law_of_frozen P p g (fun j hj => hfreeze j (hj.trans_le hk))]
  revert hk
  induction k with
  | zero =>
    intro _
    let μ := limLaw P.mat P.tr p.σ g p.γ 0
    letI : IsProbabilityMeasure μ := isProbabilityMeasure_limLaw hg 0
    apply (iIndepFun_iff_map_fun_eq_pi_map (fun c => (measurable_mask (P := P) c).aemeasurable)).1
    exact iIndepFun_iff_measure_inter_preimage_eq_mul.2 (by
      intro I sets hsets
      have hE (c : C) : P.mask c ⁻¹' sets c = if (0 : Row 0) ∈ sets c then Set.univ else ∅ := by
        ext u
        rw [Subsingleton.elim u 0]
        change P.mask c (0 : Row 0) ∈ sets c ↔ 0 ∈ _
        rw [Subsingleton.elim (P.mask c (0 : Row 0)) 0]
        split_ifs <;> simp_all
      by_cases hI : ∀ c ∈ I, (0 : Row 0) ∈ sets c
      · have he : (⋂ c ∈ I, P.mask c ⁻¹' sets c) = Set.univ := by
          ext u
          constructor
          · intro _
            exact Set.mem_univ _
          · intro _
            exact Set.mem_iInter₂.2 fun c hc => by rw [hE,if_pos (hI c hc)]; exact Set.mem_univ _
        rw [he, measure_univ]
        exact (Finset.prod_eq_one fun c hc => by rw [hE, if_pos (hI c hc), measure_univ]).symm
      · push Not at hI
        obtain ⟨c,hc,hn⟩ := hI
        have he : (⋂ a ∈ I, P.mask a ⁻¹' sets a) = ∅ := by
          apply Set.eq_empty_of_subset_empty
          intro u hu
          have huc := Set.mem_iInter₂.1 hu c hc
          rwa [hE, if_neg hn] at huc
        rw [he, measure_empty, Finset.prod_eq_zero hc (by rw [hE, if_neg hn, measure_empty])])
  | succ k ih =>
    intro hk
    let μ := limLaw P.mat P.tr p.σ g p.γ k
    letI : IsProbabilityMeasure μ := isProbabilityMeasure_limLaw hg k
    let ν := gaussianReal 0 1
    let νπ : Measure (C → ℝ) := Measure.pi (fun _ => ν)
    let r := P.outputClass k
    let step := stepRow P.mat P.tr p.σ g p.γ μ
    let F (x : Row k × (C → ℝ)) := (x.1, x.2 r)
    let G (u : Row (k+1)) (c : C) := P.mask c u
    have hmF : Measurable F := measurable_fst.prodMk ((measurable_pi_apply r).comp measurable_snd)
    have hmG : Measurable G := measurable_pi_iff.2 fun c => measurable_mask c
    have hstep : Measurable step := measurable_stepRow hg μ
    have hF : (μ.prod νπ).map F = μ.prod ν := by
      change (μ.prod νπ).map (Prod.map id (fun v => v r)) = _
      rw [← Measure.map_prod_map _ _ measurable_id (measurable_pi_apply r), Measure.map_id,
        (measurePreserving_eval (fun _ : C => ν) r).map_eq]
    have hμ (c : C) : Measurable (P.mask c (k := k)) := measurable_mask c
    have hm (c : C) : Measurable (P.mask c ∘ step) := (measurable_mask c).comp hstep
    obtain ⟨η,hηP,hη⟩ := map_independent_blocks ν (fun c => P.mask c) hμ (ih (Nat.le_of_succ_le hk))
      (fun c => P.mask c ∘ step) hm
    have hmap : ((μ.prod ν).map step).map G = Measure.pi η := by
      rw [← hF, Measure.map_map hstep hmF, Measure.map_map hmG (hstep.comp hmF)]
      convert hη using 2
      funext x c
      exact masked_step_uses_one_block (P := P) (p := p) g
        (fun a ha => hfreeze a (ha.trans (Nat.lt_of_succ_le hk))) μ x.1 x.2 c
    letI (c : C) : IsProbabilityMeasure (η c) := hηP c
    change ((μ.prod ν).map step).map G = _
    rw [hmap]
    congr 1
    funext c
    rw [← measurePreserving_eval η c |>.map_eq, ← hmap, Measure.map_map (measurable_pi_apply c) hmG]
    rfl

/-- Coordinate selection factorizes whenever each output only reads its own masked class. -/
lemma class_selection_factor_population {Y : C → Type*}
    [∀ c, MeasurableSpace (Y c)] (h : P.jointBorel K) (hk : k ≤ K) (g : ∀ c, Row k → Y c)
    (hg : ∀ c, Measurable (g c)) (hMask : ∀ c u, g c (P.mask c u) = g c u) :
    (P.pop p k).law.map (fun u c => g c u) =
      Measure.pi (fun c => (P.pop p k).law.map (g c)) := by
  letI : IsProbabilityMeasure (P.pop p k).law := population_probability h hk
  let H (u : Row k) (c : C) := P.mask c u
  let F (v : C → Row k) (c : C) := g c (v c)
  have hH : Measurable H := measurable_pi_iff.2 fun _ => measurable_mask _
  have hF : Measurable F := measurable_pi_iff.2 fun c => (hg c).comp (measurable_pi_apply c)
  have he : (fun u c => g c u) = F ∘ H := by
    funext u c
    exact (hMask c u).symm
  rw [he,← Measure.map_map hF hH,class_pop_mask_factor h hk]
  rw [show F = (fun v c => g c (v c)) from rfl,Measure.pi_map_pi (fun c => (hg c).aemeasurable)]
  congr 1
  funext c
  rw [Measure.map_map (hg c) (measurable_mask c)]
  congr 1
  exact funext (hMask c)

/-- The retained coordinates inherit factorization by coordinate projection. -/
lemma class_factor_population (h : P.jointBorel K) (hk : k ≤ K) :
    (P.pop p k).law.map (splitPositive P p k) =
      Measure.pi (fun c => classPosLaw P p k c) := by
  apply class_selection_factor_population h hk
    (fun c => pick (classPos P p k c))
    (fun _ => measurable_pi_iff.2 fun _ => measurable_pi_apply _)
  intro c u
  funext i
  let j := (Fintype.equivFin ↑(classPos P p k c)).symm i
  have hj : P.outputClass j.val = c := (Finset.mem_filter.1 j.property).2
  simp [pick,j,Program.mask,hj]

lemma outputClass_eq_of_same {a b : ℕ} (h : cls P.mat P.tr a = cls P.mat P.tr b) :
    P.outputClass a = P.outputClass b := by
  obtain ⟨hm,ht⟩ := (cls_eq_iff P.mat P.tr).1 h
  simp [Program.outputClass, hm, ht]

/-- Changing only other classes' positive and dead coordinates does not change the reconstructed class. -/
lemma embed_same_class (dead : Set ℕ) (b : Coefficients L) (t : Row L) (c : C)
    (u u' : Row (Fintype.card ↑(P.pos p k))) (v v' : Row (Fintype.card ↑(P.deadAt p dead k)))
    (hu : ∀ a : ↑(P.pos p k), P.outputClass a.val = c →
      u (Fintype.equivFin ↑(P.pos p k) a) = u' (Fintype.equivFin ↑(P.pos p k) a))
    (hv : ∀ a : ↑(P.deadAt p dead k), P.outputClass a.val = c →
      v (Fintype.equivFin ↑(P.deadAt p dead k) a) = v' (Fintype.equivFin ↑(P.deadAt p dead k) a)) :
    P.mask c (P.embed p dead b k t u v) = P.mask c (P.embed p dead b k t u' v') := by
  have hread (J : Finset (Fin k)) (x y : Row (Fintype.card ↑J))
      (he : ∀ a : ↑J, P.outputClass a.val = c → x (Fintype.equivFin ↑J a) = y (Fintype.equivFin ↑J a))
      (j : ℕ) (hj : P.outputClass j = c) : picked J x j = picked J y j := by
    unfold picked
    split_ifs with hjk hJ
    · exact he ⟨⟨j,hjk⟩,hJ⟩ hj
    · rfl
    · rfl
  funext i
  by_cases hi : P.outputClass i = c
  · simp only [Program.mask, hi, ite_true]
    unfold Program.embed
    split_ifs
    · exact hread _ _ _ hu _ hi
    · exact hread _ _ _ hv _ hi
    · exact Finset.sum_congr rfl fun a ha => by
        rw [hread _ _ _ hu _ ((outputClass_eq_of_same (P := P) (mem_retained_iff.1 ha).2.1).trans hi)]
  · simp only [Program.mask, hi, ite_false]

/-- Embedding affects one class using only its own positive and dead coordinates. -/
lemma class_block_reconstruction (dead : Set ℕ) (b : Coefficients L) (t : Row L)
    (x y : Row k) (c : C) (h : P.mask c x = P.mask c y) :
    P.mask c (P.embed p dead b k t (pick (P.pos p k) x) (pick (P.deadAt p dead k) x)) =
    P.mask c (P.embed p dead b k t (pick (P.pos p k) y) (pick (P.deadAt p dead k) y)) := by
  have he (S : Finset (Fin k)) (a : ↑S) (ha : P.outputClass a.val = c) :
      pick S x (Fintype.equivFin ↑S a) = pick S y (Fintype.equivFin ↑S a) := by
    simpa only [pick, Equiv.symm_apply_apply, Program.mask, ha, ite_true] using congrFun h a.val
  exact embed_same_class dead b t c _ _ _ _ (he _) (he _)

/-- A full-row exception localizes uniformly whenever the assertion reads only one block. -/
lemma product_uniform_localization {α β ι : Type*} [MeasurableSpace α] [MeasurableSpace β]
    {μ : Measure α} {ν : Measure β} [IsProbabilityMeasure ν] [SigmaFinite μ]
    {N : Set (α × β)} (hN : MeasurableSet N) (hz : (μ.prod ν) N = 0)
    {R : α → ι → Prop} (hR : ∀ x y, (x,y) ∉ N → ∀ j, R x j) :
    ∃ N' : Set α, MeasurableSet N' ∧ μ N' = 0 ∧ ∀ x ∉ N', ∀ j, R x j := by
  let E := {u : α | ν (Prod.mk u ⁻¹' N) ≠ 0}
  have hE : MeasurableSet E := ((measurable_measure_prodMk_left hN) (MeasurableSet.singleton _)).compl
  have hmE : μ E = 0 := by
    rw [Measure.prod_apply hN] at hz
    exact ae_iff.1 ((lintegral_eq_zero_iff (measurable_measure_prodMk_left hN)).1 hz)
  refine ⟨E,hE,hmE,fun u hu => ?_⟩
  have hv : ν (Prod.mk u ⁻¹' N) = 0 := not_not.1 hu
  have hae : ∀ᵐ v ∂ν, (u,v) ∉ N := ae_iff.2 (by
    have hz : ν {v | (u,v) ∈ N} = 0 := hv
    simpa only [not_not] using hz)
  obtain ⟨v,hv⟩ := hae.exists
  exact hR u v hv

/-- Fubini localization of a common null set and Borel envelopes to a class marginal. -/
lemma class_localize_envelope {ι : Type*} [Fintype ι]
    {ν : Measure (Row (Fintype.card ι))} {d : ℕ} {μ : Measure (Row d)}
    [IsProbabilityMeasure ν] [IsProbabilityMeasure μ] (r₀ : ℝ)
    (D : ℝ → Row d × Row (Fintype.card ι) → ℝ)
    (N : Set (Row d × Row (Fintype.card ι))) (hN : MeasurableSet N) (hz : (μ.prod ν) N = 0)
    (hm : ∀ r, Measurable (D r)) (hg : ∀ r, 0 < r → r ≤ r₀ → Integrable (D r) (μ.prod ν)) :
    ∃ N' : Set (Row d), MeasurableSet N' ∧ μ N' = 0 ∧
      (∀ u ∉ N', ∀ᵐ v ∂ν, (u,v) ∉ N) ∧
      ∃ D' : ℝ → Row d → ℝ, (∀ r, Measurable (D' r)) ∧
        (∀ r u, D' r u = ∫ v, D r (u,v) ∂ν) ∧
        ∀ r, 0 < r → r ≤ r₀ → (∫ u, D' r u ∂μ) = ∫ uv, D r uv ∂(μ.prod ν) := by
  let E := {u : Row d | ν (Prod.mk u ⁻¹' N) ≠ 0}
  have hE : MeasurableSet E :=
    ((measurable_measure_prodMk_left hN) (MeasurableSet.singleton (0 : ℝ≥0∞))).compl
  have hμE : μ E = 0 := by
    rw [Measure.prod_apply hN] at hz
    exact ae_iff.1 ((lintegral_eq_zero_iff (measurable_measure_prodMk_left hN)).1 hz)
  refine ⟨E, hE, hμE, ?_, fun r u => ∫ v, D r (u,v) ∂ν, ?_, fun _ _ => rfl, ?_⟩
  · intro u hu
    have hv : ν (Prod.mk u ⁻¹' N) = 0 := not_not.1 hu
    have hz : ν {v | (u,v) ∈ N} = 0 := hv
    exact ae_iff.2 (by simpa only [not_not] using hz)
  · intro r
    exact ((hm r).stronglyMeasurable.integral_prod_right').measurable
  · intro r hr hrr
    exact (integral_prod (D r) (hg r hr hrr)).symm

/-- P449 6.0: class factorization, class-diagonal reconstruction, and localization by sections. -/
theorem vardim_class_factor (h : Valid P p q K) (hk : k ≤ K) :
    ((P.pop p k).law.map (splitPositive P p k) = Measure.pi (fun c => classPosLaw P p k c)) ∧
    (∀ dead b t (x y : Row k) c, P.mask c x = P.mask c y →
      P.mask c (P.embed p dead b k t (pick (P.pos p k) x) (pick (P.deadAt p dead k) x)) =
      P.mask c (P.embed p dead b k t (pick (P.pos p k) y) (pick (P.deadAt p dead k) y))) :=
  ⟨class_factor_population (valid_jointBorel h) hk, class_block_reconstruction⟩

end TensorEngine.BorelFeedback.VarDim
