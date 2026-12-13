import Mathlib.MeasureTheory.Integral.Prod
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassCoordinateProduct
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowClassBudget

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

section Sections

variable {d a : ℕ} {β : Type*} [NormedAddCommGroup β] [MeasurableSpace β] [BorelSpace β]
  {μfull : Measure (Row d)} {μ : Measure (Row a)} {ν : Measure β}
  [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]

/-- An envelope descends along a product decomposition by averaging the untested variables.
    Norm control is enough to retain a global polynomial bound, not just an a.e. bound. -/
lemma section_envelope (e : Row a × β → Row d)
    (he : MeasurePreserving e (μ.prod ν) μfull)
    (hE : ∀ u v, ‖e (u,v)‖ ≤ max ‖u‖ ‖v‖)
    (hμ : PolyMoments μ)
    (hν : ∀ p : ℕ, Integrable (fun v : β => (1+‖v‖)^p) ν)
    {r₀ : ℝ} {D : ℝ → Row d → ℝ} (hD : Envelope μfull r₀ D) :
    Envelope μ r₀ (fun r u => ∫ v, D r (e (u,v)) ∂ν) ∧
      ∀ r, 0 < r → r ≤ r₀ → ∀ u, Integrable (fun v => D r (e (u,v))) ν := by
  obtain ⟨C,p,hC⟩ := hD.bound
  have hC₀ : 0 ≤ C := by
    obtain ⟨_,h⟩ := hC r₀ hD.positive le_rfl
    exact (h 0).1.trans (by simpa using (h 0).2)
  let I := ∫ v : β, (1 + ‖v‖) ^ p ∂ν
  have hI : 0 ≤ I := integral_nonneg fun _ => by positivity
  let D' (r : ℝ) (u : Row a) := ∫ v, D r (e (u,v)) ∂ν
  have hmeas r (hr : 0 < r) (hrr : r ≤ r₀) : Measurable (D' r) :=
    (((hC r hr hrr).1.comp he.measurable).stronglyMeasurable.integral_prod_right').measurable
  have hpt r (hr : 0 < r) (hrr : r ≤ r₀) (u : Row a) (v : β) :
      D r (e (u,v)) ≤ (C*(1+‖u‖)^p)*(1+‖v‖)^p := by
    refine ((hC r hr hrr).2 _).2.trans ?_
    have hmax : max ‖u‖ ‖v‖ ≤ ‖u‖+‖v‖ := max_le
      (le_add_of_nonneg_right (norm_nonneg _)) (le_add_of_nonneg_left (norm_nonneg _))
    have hbase : 1 + ‖e (u,v)‖ ≤ (1+‖u‖)*(1+‖v‖) := by
      have h := (hE u v).trans hmax
      nlinarith [mul_nonneg (norm_nonneg u) (norm_nonneg v)]
    rw [mul_assoc,← mul_pow]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hbase _) hC₀
  have hv0 r (hr : 0 < r) (hrr : r ≤ r₀) (u : Row a) (v : β) :
      0 ≤ D r (e (u,v)) := ((hC r hr hrr).2 _).1
  have hInt r (hr : 0 < r) (hrr : r ≤ r₀) (u : Row a) :
      Integrable (fun v : β => D r (e (u,v))) ν := by
    refine ((hν p).const_mul (C*(1+‖u‖)^p)).mono' ?_ (ae_of_all _ fun v => ?_)
    · exact ((hC r hr hrr).1.comp
        (he.measurable.comp (measurable_const.prodMk measurable_id))).aestronglyMeasurable
    · simpa only [Real.norm_of_nonneg (hv0 r hr hrr u v)] using hpt r hr hrr u v
  have hbound r (hr : 0 < r) (hrr : r ≤ r₀) (u : Row a) :
      0 ≤ D' r u ∧ D' r u ≤ (C*I)*(1+‖u‖)^p := by
    have hv0' := hv0 r hr hrr u
    have hpt' := hpt r hr hrr u
    refine ⟨integral_nonneg hv0',(integral_mono (hInt r hr hrr u) ((hν p).const_mul _) hpt').trans_eq ?_⟩
    rw [integral_const_mul]
    dsimp only [I]
    ring
  have hInt' r (hr : 0 < r) (hrr : r ≤ r₀) : Integrable (D' r) μ := by
    refine ((hμ p).const_mul (C*I)).mono' (hmeas r hr hrr).aestronglyMeasurable
      (ae_of_all _ fun u => ?_)
    rw [Real.norm_of_nonneg (hbound r hr hrr u).1]
    exact (hbound r hr hrr u).2
  refine ⟨⟨hD.positive,⟨C*I,p,fun r hr hrr => ⟨hmeas r hr hrr,hbound r hr hrr⟩⟩,hInt',?_⟩,hInt⟩
  apply hD.vanishes.congr'
  have hpos : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, 0 < r := self_mem_nhdsWithin
  have hle : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, r ≤ r₀ :=
    nhdsWithin_le_nhds (Iic_mem_nhds hD.positive)
  filter_upwards [hpos,hle] with r hr hrr
  let F : Row a × β → ℝ := D r ∘ e
  have hF : Integrable F (μ.prod ν) :=
    he.integrable_comp_of_integrable (hD.integrable r hr hrr)
  have hi := integral_map (μ := μ.prod ν) he.measurable.aemeasurable ((hC r hr hrr).1.aestronglyMeasurable)
  rw [he.map_eq] at hi
  exact hi.trans (integral_prod F hF)

/-- Product null sets have negligible tested-class sections even when the envelopes
    are required to work simultaneously for all nearby parameters. -/
lemma section_null (e : Row a × β → Row d)
    (he : MeasurePreserving e (μ.prod ν) μfull) {N : Set (Row d)}
    (hN : MeasurableSet N) (hN₀ : μfull N = 0) :
    ∃ N' : Set (Row a), MeasurableSet N' ∧ μ N' = 0 ∧
      ∀ u ∉ N', ∀ᵐ v ∂ν, e (u,v) ∉ N := by
  let S := e ⁻¹' N
  have hS : MeasurableSet S := he.measurable hN
  have hS₀ : (μ.prod ν) S = 0 := by
    rw [← he.map_eq, Measure.map_apply he.measurable hN] at hN₀
    exact hN₀
  let N' := {u : Row a | ν (Prod.mk u ⁻¹' S) ≠ 0}
  have hN' : MeasurableSet N' :=
    ((measurable_measure_prodMk_left hS) (MeasurableSet.singleton (0 : ℝ≥0∞))).compl
  have hN'₀ : μ N' = 0 := by
    rw [Measure.prod_apply hS] at hS₀
    exact ae_iff.1 ((lintegral_eq_zero_iff (measurable_measure_prodMk_left hS)).1 hS₀)
  refine ⟨N',hN',hN'₀,fun u hu => ?_⟩
  have hz : ν (Prod.mk u ⁻¹' S) = 0 := not_not.1 hu
  change ν {v | e (u,v) ∈ N} = 0 at hz
  exact ae_iff.2 (by simpa only [not_not] using hz)

/-- The retained-coordinate isomorphism is a special case of product marginalization. -/
lemma class_section_envelope (e : Row d ≃ᵐ Row a × β)
    (he : MeasurePreserving e μfull (μ.prod ν))
    (hE : ∀ u v, ‖e.symm (u,v)‖ ≤ max ‖u‖ ‖v‖)
    (hμ : PolyMoments μ)
    (hν : ∀ p : ℕ, Integrable (fun v : β => (1+‖v‖)^p) ν)
    {r₀ : ℝ} {D : ℝ → Row d → ℝ} (hD : Envelope μfull r₀ D) :
    Envelope μ r₀ (fun r u => ∫ v, D r (e.symm (u,v)) ∂ν) ∧
      ∀ r, 0 < r → r ≤ r₀ → ∀ u, Integrable (fun v => D r (e.symm (u,v))) ν :=
  section_envelope e.symm (MeasurePreserving.symm e he) hE hμ hν hD

lemma class_section_null (e : Row d ≃ᵐ Row a × β)
    (he : MeasurePreserving e μfull (μ.prod ν)) {N : Set (Row d)}
    (hN : MeasurableSet N) (hN₀ : μfull N = 0) :
    ∃ N' : Set (Row a), MeasurableSet N' ∧ μ N' = 0 ∧
      ∀ u ∉ N', ∀ᵐ v ∂ν, e.symm (u,v) ∉ N :=
  section_null e.symm (MeasurePreserving.symm e he) hN hN₀

end Sections

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {p : Scales} {q : StagePolicy L} {dead : Set ℕ} {b : Coefficients L}

/-- The class surrogate is the projection of the full surrogate on every retained row. -/
lemma classSurrogate_pack (c : C) (u : Row (Fintype.card ↑(P.pos p k))) :
    classSurrogate P p dead k c (classPack P (P.pos p k) u c) =
      classPack P (P.deadAt p dead k) (P.surrogate p dead k u) c := by
  let w : Row k := fun a => picked (P.pos p k) u a
  have hw : pick (P.pos p k) w = u := by
    funext i
    let J := P.pos p k
    obtain ⟨a,rfl⟩ := (Fintype.equivFin ↑J).surjective i
    simp [pick,w,picked]
  rw [← hw,classPack_pick]
  exact classSurrogate_picks c w

/-- Reconstruction of the tested class uses exactly the corresponding two free blocks. -/
lemma classEmbed_pack (c : C) (u : Row (Fintype.card ↑(P.pos p k)))
    (z : Row (Fintype.card ↑(P.deadAt p dead k))) (t : Row L) :
    classEmbed P p dead b k c (classPack P (P.pos p k) u c)
      (classPack P (P.deadAt p dead k) z c) t =
        P.mask c (P.embed p dead b k t u z) := by
  unfold classEmbed
  apply embed_same_class
  · intro a ha
    let a' : ↑(classPos P p k c) := ⟨a.val,Finset.mem_filter.2 ⟨a.property,ha⟩⟩
    exact (selectedPrefix_at_mem (P.pos p k) (classPos P p k c) a a' rfl
      (classPack P (P.pos p k) u c)).trans (classPack_at (P.pos p k) u c a')
  · intro a ha
    let a' : ↑(classDead P p dead k c) := ⟨a.val,Finset.mem_filter.2 ⟨a.property,ha⟩⟩
    exact (selectedPrefix_at_mem (P.deadAt p dead k) (classDead P p dead k c) a a' rfl
      (classPack P (P.deadAt p dead k) z c)).trans (classPack_at (P.deadAt p dead k) z c a')

set_option maxHeartbeats 1200000 in
/-- H2(b) for a masked test descends to the active retained marginal. In the
    oscillation comparison we perturb only the singular coordinates of that
    class; the other classes are left exactly at their frozen surrogate. -/
lemma class_window_oscillation (h : Valid P p q K) (hk : k ≤ K)
    (hM : PolyMoments (P.reducedLaw p k)) (c : C) {f : Row k × Row L → ℝ}
    (hf : P.osc p dead b (P.classTest c f)) :
    H2b (classPosLaw P p k c) (classSurrogate P p dead k c) (P.pop p k).θ
      (fun x => f (classEmbed P p dead b k c x.1.1 x.1.2 x.2,x.2)) := by
  let J := P.pos p k
  let Z := P.deadAt p dead k
  let e := classSlice P J c
  let μ := classPosLaw P p k c
  let ν := Measure.pi (fun j : {a // a ≠ c} => classPosLaw P p k j.val)
  let A := P.surrogate p dead k
  let A' := classSurrogate P p dead k c
  let θ := (P.pop p k).θ
  letI : IsProbabilityMeasure (P.pop p k).law := population_probability (valid_jointBorel h) hk
  letI (a : C) : IsProbabilityMeasure (classPosLaw P p k a) :=
    (Measure.isProbabilityMeasure_map_iff (measurable_pick _).aemeasurable).2 inferInstance
  letI : IsProbabilityMeasure μ := inferInstanceAs (IsProbabilityMeasure (classPosLaw P p k c))
  letI : IsProbabilityMeasure ν := inferInstanceAs (IsProbabilityMeasure (Measure.pi
    (fun j : {a // a ≠ c} => classPosLaw P p k j.val)))
  have hE : MeasurePreserving e (P.reducedLaw p k) (μ.prod ν) := classSlice_preserving (valid_jointBorel h) hk c
  have hμ : PolyMoments μ := by
    intro d
    have hP := (measurePreserving_fst (μ := μ) (ν := ν)).comp hE
    apply (hP.integrable_comp (by fun_prop)).1
    refine (hM d).mono' (by fun_prop) (ae_of_all _ fun w => ?_)
    change ‖(1+‖(e w).1‖)^d‖ ≤ (1+‖w‖)^d
    rw [Real.norm_of_nonneg (by positivity)]
    have hd := selectedPrefix_norm_le (classPos P p k c) J w
    have he' : ‖(e w).1‖ ≤ ‖w‖ := (classSlice_fst (P := P) J c w).symm ▸ hd
    exact pow_le_pow_left₀ (by positivity) (by linarith) _
  have hν (d : ℕ) : Integrable (fun v => (1+‖v‖)^d) ν := by
    have hP := (measurePreserving_snd (μ := μ) (ν := ν)).comp hE
    apply (hP.integrable_comp (by fun_prop)).1
    refine (hM d).mono' (by fun_prop) (ae_of_all _ fun w => ?_)
    change ‖(1+‖(e w).2‖)^d‖ ≤ (1+‖w‖)^d
    rw [Real.norm_of_nonneg (by positivity)]
    exact pow_le_pow_left₀ (by positivity) (by linarith [classSlice_snd_norm (P := P) J c w]) _
  obtain ⟨r₀,B,d,N,D,hO⟩ := hf.2
  obtain ⟨hD,hDI⟩ := class_section_envelope (μ := μ) (ν := ν) e hE
    (fun u v => classSlice_symm_norm (P := P) J c (u,v)) hμ hν hO.envelope
  obtain ⟨N',hNm,hN₀,hNs⟩ := class_section_null (μ := μ) (ν := ν) e hE hO.nullMeas hO.null
  let F (u : Row (Fintype.card ↑J)) (z : Row (Fintype.card ↑Z)) (t : Row L) :=
    f (P.mask c (P.embed p dead b k t u z),t)
  let F' (u : Row (Fintype.card ↑(classPos P p k c)))
      (z : Row (Fintype.card ↑(classDead P p dead k c))) (t : Row L) :=
    f (classEmbed P p dead b k c u z t,t)
  have hF u z t : F u z t = F' (classPack P J u c) (classPack P Z z c) t :=
    congrArg (fun w => f (w,t)) (classEmbed_pack c u z t).symm
  have hF' u z t : F' u z t = F (extendClass P J c u) (extendClass P Z c z) t := by
    exact ((hF (extendClass P J c u) (extendClass P Z c z) t).trans (congrArg₂ (fun x y => F' x y t)
      (extendClass_pack (P := P) J c u) (extendClass_pack (P := P) Z c z))).symm
  refine ⟨r₀,B,d,N',fun r u => ∫ v, D r (e.symm (u,v)) ∂ν, ⟨?_,hD,hNm,hN₀,?_,?_⟩⟩
  · have h₁ : Measurable (extendClass P J c) :=
      (classSlice P J c).symm.measurable.comp (measurable_id.prodMk measurable_const)
    have h₂ : Measurable (extendClass P Z c) :=
      (classSlice P Z c).symm.measurable.comp (measurable_id.prodMk measurable_const)
    let lift (x : (Row (Fintype.card ↑(classPos P p k c)) ×
        Row (Fintype.card ↑(classDead P p dead k c))) × Row L) :=
      ((extendClass P J c x.1.1, extendClass P Z c x.1.2), x.2)
    have hm : Measurable lift :=
      ((h₁.comp (measurable_fst.comp measurable_fst)).prodMk
        (h₂.comp (measurable_snd.comp measurable_fst))).prodMk measurable_snd
    change Measurable (fun x : (Row (Fintype.card ↑(classPos P p k c)) ×
        Row (Fintype.card ↑(classDead P p dead k c))) × Row L => F' x.1.1 x.1.2 x.2)
    simp_rw [hF']
    exact hO.measurable.comp hm
  · intro u z t ht
    change |F' u z t| ≤ _
    rw [hF']
    have hB : 0 ≤ B :=
      (abs_nonneg _).trans (by simpa using hO.growth 0 0 θ (by simpa [θ] using hO.envelope.positive.le))
    have hu := extendClass_norm_le (P := P) J c u
    have hz := extendClass_norm_le (P := P) Z c z
    have hn : 1+‖extendClass P J c u‖+‖extendClass P Z c z‖ ≤ 1+‖u‖+‖z‖ :=
      add_le_add (add_le_add le_rfl hu) hz
    exact (hO.growth _ _ _ ht).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) hn _) hB)
  · intro r hr hrr u hu z t hz ht
    change |F' u z t - F' u (A' u) θ| ≤ ∫ v, D r (e.symm (u,v)) ∂ν
    have hi : (∫ _ : _, |F' u z t - F' u (A' u) θ| ∂ν) = |F' u z t - F' u (A' u) θ| := by
      simp [integral_const]
    rw [← hi]
    refine integral_mono_ae (integrable_const _) (hDI r hr hrr u) ?_
    filter_upwards [hNs u hu] with v hv
    let w := e.symm (u,v)
    let z₀ := A w + extendClass P Z c (z - A' u)
    have hw : classPack P J w c = u := by
      rw [← classSlice_fst]
      exact congrArg Prod.fst (e.apply_symm_apply (u,v))
    have hAz : classPack P Z (A w) c = A' u := by
      exact (classSurrogate_pack (P := P) (p := p) (dead := dead) c w).symm.trans
        (congrArg A' hw)
    have hz₀ : classPack P Z z₀ c = z := by
      change selectedPrefix (classDead P p dead k c) Z
        (A w + extendClass P Z c (z - A' u)) = z
      rw [map_add]
      change classPack P Z (A w) c + classPack P Z (extendClass P Z c (z - A' u)) c = z
      rw [hAz,extendClass_pack (P := P) Z c (z - A' u)]
      abel
    have he₀ : ‖z₀ - A w‖ ≤ r := by
      dsimp only [z₀]
      rw [add_sub_cancel_left]
      exact (extendClass_norm_le (P := P) Z c _).trans hz
    have hosc := hO.osc r hr hrr w hv z₀ t he₀ ht
    change |F w z₀ t - F w (A w) θ| ≤ D r w at hosc
    rw [hF, hF, hw, hz₀, hAz] at hosc
    exact hosc

end TensorEngine.BorelFeedback.VarDim
