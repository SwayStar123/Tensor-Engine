import TensorEngine.Proofs.BorelFeedback.VarDim.ClassFactor
import TensorEngine.Proofs.BorelFeedback.VarDim.RetainedProjection

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {p : Scales} {q : StagePolicy L}

/-- Pack a row indexed by a selected set of coordinates into its output-class product. -/
def classPack (P : Program C M L) (J : Finset (Fin k))
    (u : Row (Fintype.card ↑J)) (c : C) :
    Row (Fintype.card ↑(J.filter fun (a : Fin k) => P.outputClass a.val = c)) :=
  selectedPrefix (J.filter fun (a : Fin k) => P.outputClass a.val = c) J u

private def classAt (P : Program C M L) (J : Finset (Fin k))
    (u : ∀ c : C, Row (Fintype.card ↑(J.filter fun (a : Fin k) => P.outputClass a.val = c)))
    (a : ↑J) : ℝ :=
  let c := P.outputClass a.val
  u c (Fintype.equivFin ↑(J.filter fun (a : Fin k) => P.outputClass a.val = c)
    ⟨a.val,Finset.mem_filter.2 ⟨a.property,rfl⟩⟩)

/-- Merge class blocks without inserting any new coordinates. -/
def classUnpack (P : Program C M L) (J : Finset (Fin k))
    (u : ∀ c : C, Row (Fintype.card ↑(J.filter fun (a : Fin k) => P.outputClass a.val = c))) :
    Row (Fintype.card ↑J) := fun i =>
  classAt P J u ((Fintype.equivFin ↑J).symm i)

lemma classUnpack_at (J : Finset (Fin k))
    (u : ∀ c : C, Row (Fintype.card ↑(J.filter fun (a : Fin k) => P.outputClass a.val = c))) (a : ↑J) :
    classUnpack P J u (Fintype.equivFin ↑J a) =
      u (P.outputClass a.val) (Fintype.equivFin _
        (⟨a.val,Finset.mem_filter.2 ⟨a.property,rfl⟩⟩ :
          ↑(J.filter fun (x : Fin k) => P.outputClass x.val = P.outputClass a.val))) := by
  change classAt P J u ((Fintype.equivFin ↑J).symm (Fintype.equivFin ↑J a)) = _
  rw [Equiv.symm_apply_apply]
  rfl

lemma classPack_at (J : Finset (Fin k)) (u : Row (Fintype.card ↑J)) (c : C)
    (a : ↑(J.filter fun (x : Fin k) => P.outputClass x.val = c)) :
    classPack P J u c (Fintype.equivFin _ a) =
      u (Fintype.equivFin ↑J ⟨a.val,(Finset.mem_filter.1 a.property).1⟩) :=
  selectedPrefix_at_mem (J.filter fun (a : Fin k) => P.outputClass a.val = c) J a
    ⟨a.val,(Finset.mem_filter.1 a.property).1⟩ rfl u

/-- The class partition is a measurable coordinate permutation (also for zero-dimensional blocks). -/
def classProduct (P : Program C M L) (J : Finset (Fin k)) :
    Row (Fintype.card ↑J) ≃ᵐ (∀ c : C, Row (Fintype.card ↑(J.filter fun (a : Fin k) => P.outputClass a.val = c))) where
  toFun := classPack P J
  invFun := classUnpack P J
  left_inv := by
    intro u
    funext i
    obtain ⟨a,rfl⟩ := (Fintype.equivFin ↑J).surjective i
    rw [classUnpack_at,classPack_at]
  right_inv := by
    intro u
    funext c i
    let B := J.filter fun (a : Fin k) => P.outputClass a.val = c
    obtain ⟨a,rfl⟩ := (Fintype.equivFin ↑B).surjective i
    obtain ⟨ha,hc⟩ := Finset.mem_filter.1 a.property
    rw [classPack_at,classUnpack_at]
    have h (a₀ : Fin k) (ha₀ : a₀ ∈ J) (c₀ : C) (hc₀ : P.outputClass a₀ = c₀) :
        u (P.outputClass a₀) (Fintype.equivFin _
          (⟨a₀,Finset.mem_filter.2 ⟨ha₀,rfl⟩⟩ : ↑(J.filter fun (x : Fin k) => P.outputClass x.val = P.outputClass a₀))) =
        u c₀ (Fintype.equivFin _
          (⟨a₀,Finset.mem_filter.2 ⟨ha₀,hc₀⟩⟩ : ↑(J.filter fun (x : Fin k) => P.outputClass x.val = c₀))) := by
      subst c₀
      rfl
    exact h a.val ha c hc
  measurable_toFun := measurable_pi_iff.2 fun c => (selectedPrefix _ _).continuous.measurable
  measurable_invFun := by
    change Measurable (classUnpack P J)
    apply measurable_pi_iff.2
    intro i
    let a := (Fintype.equivFin ↑J).symm i
    let c := P.outputClass a.val
    let j := Fintype.equivFin ↑(J.filter fun (a : Fin k) => P.outputClass a.val = c)
      ⟨a.val,Finset.mem_filter.2 ⟨a.property,rfl⟩⟩
    exact (measurable_pi_apply j).comp (measurable_pi_apply c)

lemma classPack_pick (J : Finset (Fin k)) (u : Row k) (c : C) :
    classPack P J (pick J u) c = pick (J.filter fun (a : Fin k) => P.outputClass a.val = c) u := by
  funext i
  let B := J.filter fun (a : Fin k) => P.outputClass a.val = c
  obtain ⟨a,rfl⟩ := (Fintype.equivFin ↑B).surjective i
  rw [classPack_at]
  change u ((Fintype.equivFin ↑J).symm ((Fintype.equivFin ↑J) ⟨a.val,(mem_filter.1 a.property).1⟩)).val =
    u ((Fintype.equivFin ↑B).symm ((Fintype.equivFin ↑B) a)).val
  rw [Equiv.symm_apply_apply,Equiv.symm_apply_apply]

/-- The retained row becomes the product of its actual class marginals. -/
lemma classProduct_map (h : P.jointBorel K) (hk : k ≤ K) :
    (P.reducedLaw p k).map (classProduct P (P.pos p k)) = Measure.pi (classPosLaw P p k) := by
  unfold Program.reducedLaw
  rw [Measure.map_map (classProduct P (P.pos p k)).measurable (measurable_pick _)]
  have he : (classProduct P (P.pos p k)) ∘ pick (P.pos p k) = splitPositive P p k := by
    funext u c
    exact classPack_pick _ u c
  rw [he]
  exact class_factor_population h hk

/-- Identify a single class separately from the other retained blocks. -/
def separateClass {Y : C → Type*} [∀ c, MeasurableSpace (Y c)] (c : C) :
    (∀ j, Y j) ≃ᵐ Y c × (∀ j : {a // a ≠ c}, Y j.val) :=
  let e := Equiv.optionSubtypeNe c
  (MeasurableEquiv.piCongrLeft Y e).symm.trans
    ((MeasurableEquiv.piOptionEquivProd (fun j => Y (e j))).trans MeasurableEquiv.prodComm)

lemma separateClass_fst {Y : C → Type*} [∀ c, MeasurableSpace (Y c)] (c : C) (u : ∀ j, Y j) :
    (separateClass c u).1 = u c := by
  rfl

lemma separateClass_snd {Y : C → Type*} [∀ c, MeasurableSpace (Y c)] (c : C) (u : ∀ j, Y j)
    (j : {a // a ≠ c}) : (separateClass c u).2 j = u j.val := by
  rfl

/-- Product measure separates along precisely the same coordinate permutation. -/
lemma separateClass_preserving {Y : C → Type*} [∀ c, MeasurableSpace (Y c)]
    (μ : ∀ c, Measure (Y c)) [∀ c, IsProbabilityMeasure (μ c)] (c : C) :
    MeasurePreserving (separateClass (Y := Y) c) (Measure.pi μ)
      ((μ c).prod (Measure.pi fun j : {a // a ≠ c} => μ j.val)) := by
  let e := Equiv.optionSubtypeNe c
  let μ' (j : Option {a // a ≠ c}) := μ (e j)
  letI (j : Option {a // a ≠ c}) : SigmaFinite (μ' j) := inferInstanceAs (SigmaFinite (μ (e j)))
  let φ := MeasurableEquiv.piOptionEquivProd (fun j => Y (e j))
  have hφ : MeasurePreserving φ.symm ((Measure.pi fun j => μ' (some j)).prod (μ' none))
      (Measure.pi μ') := ⟨φ.symm.measurable,Measure.pi_map_piOptionEquivProd μ'⟩
  exact (Measure.measurePreserving_swap (μ := Measure.pi fun j => μ' (some j)) (ν := μ' none)).comp
    ((MeasurePreserving.symm φ.symm hφ).comp
      (MeasurePreserving.symm (MeasurableEquiv.piCongrLeft Y e)
        (measurePreserving_piCongrLeft μ e)))

/-- Every class takes a subvector in the sup norm. -/
lemma classPack_norm_le (J : Finset (Fin k)) (u : Row (Fintype.card ↑J)) :
    ‖classPack P J u‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun c => selectedPrefix_norm_le _ _ _

/-- Merging blocks is contractive in the product of the class sup norms. -/
lemma classUnpack_norm_le (J : Finset (Fin k))
    (u : ∀ c : C, Row (Fintype.card ↑(J.filter fun (a : Fin k) => P.outputClass a.val = c))) :
    ‖classUnpack P J u‖ ≤ ‖u‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => ?_
  dsimp only [classUnpack,classAt]
  exact (norm_le_pi_norm _ _).trans (norm_le_pi_norm _ _)

/-- The tested class together with its complementary retained coordinates. -/
def classSlice (P : Program C M L) (J : Finset (Fin k)) (c : C) :
    Row (Fintype.card ↑J) ≃ᵐ Row (Fintype.card ↑(J.filter fun (a : Fin k) => P.outputClass a.val = c)) ×
      (∀ j : {a // a ≠ c}, Row (Fintype.card ↑(J.filter fun (a : Fin k) => P.outputClass a.val = j.val))) :=
  (classProduct P J).trans (separateClass c)

set_option maxHeartbeats 700000 in
lemma classSlice_fst (J : Finset (Fin k)) (c : C) (u : Row (Fintype.card ↑J)) :
    (classSlice P J c u).1 = classPack P J u c :=
  separateClass_fst (Y := fun c => Row (Fintype.card ↑(J.filter fun (a : Fin k) => P.outputClass a.val = c)))
    c (classPack P J u)

set_option maxHeartbeats 700000 in
lemma classSlice_snd (J : Finset (Fin k)) (c : C) (u : Row (Fintype.card ↑J))
    (j : {a // a ≠ c}) : (classSlice P J c u).2 j = classPack P J u j.val :=
  separateClass_snd (Y := fun c => Row (Fintype.card ↑(J.filter fun (a : Fin k) => P.outputClass a.val = c)))
    c (classPack P J u) j

lemma classSlice_snd_norm (J : Finset (Fin k)) (c : C) (u : Row (Fintype.card ↑J)) :
    ‖(classSlice P J c u).2‖ ≤ ‖u‖ := by
  apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2
  intro j
  rw [classSlice_snd]
  exact selectedPrefix_norm_le _ _ _

set_option maxHeartbeats 700000 in
lemma classSlice_symm_norm (J : Finset (Fin k)) (c : C)
    (uv : Row (Fintype.card ↑(J.filter fun (a : Fin k) => P.outputClass a.val = c)) ×
      (∀ j : {a // a ≠ c}, Row (Fintype.card ↑(J.filter fun (a : Fin k) => P.outputClass a.val = j.val)))) :
    ‖(classSlice P J c).symm uv‖ ≤ max ‖uv.1‖ ‖uv.2‖ := by
  let w := (classSlice P J c).symm uv
  have hw : classSlice P J c w = uv := (classSlice P J c).apply_symm_apply uv
  have h : ‖classPack P J w‖ ≤ max ‖uv.1‖ ‖uv.2‖ := by
    apply (pi_norm_le_iff_of_nonneg ((norm_nonneg _).trans (le_max_left _ _))).2
    intro a
    by_cases ha : a = c
    · subst a
      rw [← classSlice_fst,hw]
      exact le_max_left _ _
    · have he := classSlice_snd (P := P) J c w ⟨a,ha⟩
      rw [hw] at he
      rw [← he]
      exact (norm_le_pi_norm _ _).trans (le_max_right _ _)
  have hw' := (classProduct P J).symm_apply_apply w
  change classUnpack P J (classPack P J w) = w at hw'
  have he := classUnpack_norm_le (P := P) J (classPack P J w)
  rw [hw'] at he
  exact he.trans h

lemma classSlice_preserving (h : P.jointBorel K) (hk : k ≤ K) (c : C) :
    MeasurePreserving (classSlice P (P.pos p k) c) (P.reducedLaw p k)
      ((classPosLaw P p k c).prod
        (Measure.pi fun j : {a // a ≠ c} => classPosLaw P p k j.val)) := by
  letI : IsProbabilityMeasure (P.pop p k).law := population_probability h hk
  letI (a : C) : IsProbabilityMeasure (classPosLaw P p k a) :=
    (Measure.isProbabilityMeasure_map_iff (measurable_pick _).aemeasurable).2 inferInstance
  exact (separateClass_preserving (classPosLaw P p k) c).comp
    ⟨(classProduct P (P.pos p k)).measurable,classProduct_map h hk⟩

/-- Extend a class error to the full free block using zero errors in all other classes. -/
def extendClass (P : Program C M L) (J : Finset (Fin k)) (c : C)
    (v : Row (Fintype.card ↑(J.filter fun (a : Fin k) => P.outputClass a.val = c))) :
    Row (Fintype.card ↑J) := (classSlice P J c).symm (v,0)

lemma extendClass_pack (J : Finset (Fin k)) (c : C) (v : Row (Fintype.card ↑(J.filter fun (a : Fin k) => P.outputClass a.val = c))) :
    classPack P J (extendClass P J c v) c = v := by
  rw [← classSlice_fst,extendClass,MeasurableEquiv.apply_symm_apply]

lemma extendClass_norm_le (J : Finset (Fin k)) (c : C)
    (v : Row (Fintype.card ↑(J.filter fun (a : Fin k) => P.outputClass a.val = c))) :
    ‖extendClass P J c v‖ ≤ ‖v‖ := by
  apply (classSlice_symm_norm (P := P) J c (v,0)).trans
  simp [max_eq_left (norm_nonneg v)]

end TensorEngine.BorelFeedback.VarDim
