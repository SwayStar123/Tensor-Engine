import TensorEngine.Proofs.BorelFeedback.VarDim.ControlledRegression
import TensorEngine.Proofs.BorelFeedback.VarDim.ControlledTransfer

open MeasureTheory ProbabilityTheory Filter Finset
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.CtrlData

open Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
    {P : Program C M L} {b : Coefficients L} {v : Convention} {D : WindowFamily C L}
    {F : Filter (PosProfile C)}

private abbrev rows (P : Program C M L) (v : Convention) (D : WindowFamily C L)
    (n : D.Index) (E : Fin (Width (D.profile n)) → Row k) (i : Fin (Width (D.profile n))) :=
  ctrlCoord P k (familyResampled (P := P) (v := v) D n E i)

private def stat (P : Program C M L) (v : Convention) (D : WindowFamily C L)
    (f : CtrlRow P k → ℝ) (n : D.Index) (E : Fin (Width (D.profile n)) → Row k) :=
  winAvg ((D.profile n).1 (P.outputClass k)) (fun i => f (rows P v D n E i))

private lemma controlled_average_cutoff (h : CtrlData P b K) (hD : WindowRateAlgebra D) (hk : k < K)
    (hr : FamilyReducedRates (D := D) P v unitScales ctrlGrowth (ctrlPolicy b) k)
    (T : FamilyPositiveWindow D P v unitScales (ctrlPolicy b) k)
    {f : CtrlRow P k → ℝ} (hm : Measurable f) (hf : Controlled f) :
    ∃ B : ℝ, 0 < B ∧ ∃ A : ∀ n : D.Index, Set (Fin (Width (D.profile n)) → Row k),
      (∀ n, MeasurableSet (A n) ∧ A n ⊆ T.event n) ∧ familyResRate D (fun n => T.event n \ A n) ∧
      ∀ n E, E ∈ A n → stat P v D f n E ≤ B := by
  let m := ∫ u, f u ∂classPosLaw P unitScales k (P.outputClass k)
  have hs (n : D.Index) : Measurable (stat P v D f n) :=
    measurable_winAvg _ (F := fun E i => f (rows P v D n E i)) (fun i =>
      hm.comp ((measurable_pick _).comp ((measurable_pi_apply i).comp
        (measurable_family_resampled D h.borel hk.le n))))
  let A (n : D.Index) := T.event n ∩ {E | |stat P v D f n E-m| < 1}
  refine ⟨|m|+1,by positivity,A,fun n => ⟨(T.measurable n).inter
    (measurableSet_lt ((hs n).sub_const m).abs measurable_const),Set.inter_subset_left⟩,
    family_resRate_mono hD ?_ (hr _ f hm hf 1 one_pos),?_⟩
  · intro n E he
    refine ⟨T.subset n he.1,?_⟩
    change 1 ≤ |stat P v D f n E-m|
    exact le_of_not_gt fun h' => he.2 ⟨he.1,h'⟩
  intro n E hE
  have hh : |stat P v D f n E-m| < 1 := hE.2
  linarith [(abs_lt.1 hh).2,le_abs_self m]

lemma conditional_moments (h : CtrlData P b K) (hD : WindowRateAlgebra D)
    (hLift : ProfileRatesLift F D) (hl : ActiveLimits P v unitScales F K) (hk : k < K)
    (hp : 0 < P.pivot unitScales k)
    (hr : FamilyReducedRates (D := D) P v unitScales ctrlGrowth (ctrlPolicy b) k)
    (hb : FamilySeedRates P v unitScales D (ctrlPolicy b) k)
    (T : FamilyPositiveWindow D P v unitScales (ctrlPolicy b) k)
    {g : CtrlNext P k → ℝ} (hm : Measurable g) (hg : Controlled g) (s : ℕ) :
    WindowMoments T g s := by
  have hgm : Measurable (ctrlJoin P hp g) := hm.comp (measurable_classPositiveJoin hp rfl)
  have hgc : Controlled (ctrlJoin P hp g) := hg.comp _ (norm_classPositiveJoin_le hp rfl)
  obtain ⟨_,δ,hδ,H,_,hH,hc,_,_,_,ha⟩ := ctrl_kernel_bounds hgm hgc
    (Nat.cast_nonneg _) (h.vec_bound hk) (referenceRegCoef P unitScales k)
    (Real.sqrt_pos.2 hp) (4*s+4)
  obtain ⟨A,hA,hAr,hR⟩ := family_regression_cutoff hD hLift h.facts hl hk hb T δ hδ
  obtain ⟨B,_,U,hU,hUr,hM⟩ := h.controlled_average_cutoff hD hk hr T hH hc
  refine ⟨B,fun n => A n ∩ U n,fun n => ⟨(hA n).1.inter (hU n).1,
    Set.inter_subset_left.trans (hA n).2⟩,family_resRate_mono hD ?_ (family_resRate_union hD hAr hUr),?_⟩
  · intro n E he
    by_cases ha : E ∈ A n
    · exact Or.inr ⟨he.1,fun hu => he.2 ⟨ha,hu⟩⟩
    · exact Or.inl ⟨he.1,ha⟩
  intro n E he
  have hp' := ha _ _ (hR n E he.1).1 (hR n E he.1).2
  simp_rw [h.affine_eq hk hp]
  exact ⟨fun i => (hp' _).1,(winAvg_mono _ (h := fun i => H (rows P v D n E i))
    (fun i _ => (hp' _).2.1)).trans (hM n E he.2)⟩

lemma conditional_bias (h : CtrlData P b K) (hD : WindowRateAlgebra D)
    (hLift : ProfileRatesLift F D) (hl : ActiveLimits P v unitScales F K) (hk : k < K)
    (hp : 0 < P.pivot unitScales k)
    (hr : FamilyReducedRates (D := D) P v unitScales ctrlGrowth (ctrlPolicy b) k)
    (hb : FamilySeedRates P v unitScales D (ctrlPolicy b) k)
    (T : FamilyPositiveWindow D P v unitScales (ctrlPolicy b) k)
    {g : CtrlNext P k → ℝ} (hm : Measurable g) (hg : Controlled g) :
    WindowBias T g := by
  intro ε hε
  have hgm : Measurable (ctrlJoin P hp g) := hm.comp (measurable_classPositiveJoin hp rfl)
  have hgc : Controlled (ctrlJoin P hp g) := hg.comp _ (norm_classPositiveJoin_le hp rfl)
  obtain ⟨hf,δ,hδ,_,W,_,_,hW,hc,hn,ha⟩ := ctrl_kernel_bounds hgm hgc
    (Nat.cast_nonneg _) (h.vec_bound hk) (referenceRegCoef P unitScales k)
    (Real.sqrt_pos.2 hp) 1
  obtain ⟨B,hB,U,_,hUr,hM⟩ := h.controlled_average_cutoff hD hk hr T hW hc
  obtain ⟨η,hη,hsmall⟩ := exists_pos_mul_lt (half_pos hε) (2*B)
  obtain ⟨A,_,hAr,hR⟩ := family_regression_cutoff hD hLift h.facts hl hk hb T
    (min δ η) (lt_min hδ hη)
  have hF := hr _ (frozen P hp g) (h.frozen_meas hk hp hm) hf (ε/2) (half_pos hε)
  rw [h.frozen_integral hk hp hm hg] at hF
  apply family_resRate_mono hD _ (family_resRate_union hD (family_resRate_union hD hAr hUr) hF)
  intro n E hE
  by_cases he : E ∈ A n
  case neg => exact Or.inl (Or.inl ⟨hE.1,he⟩)
  by_cases hu : E ∈ U n
  case neg => exact Or.inl (Or.inr ⟨hE.1,hu⟩)
  right
  refine ⟨T.subset n hE.1,?_⟩
  obtain ⟨hd,hs⟩ := hR n E he
  have ht := ha _ _ (hd.trans_le (min_le_left _ _)) (hs.trans_le (min_le_left _ _))
  let m := ∫ u, g u ∂classPosLaw P unitScales (k+1) (P.outputClass k)
  let Y := windowConditionalMean (D := D) (P := P) (p := unitScales) (v := v) (P.outputClass k) g n E
  let Z := stat P v D (frozen P hp g) n E
  have hdiff : |Y-Z| ≤ stat P v D W n E * (η+η) := by
    unfold Y Z windowConditionalMean stat
    rw [← winAvg_sub,← winAvg_mul_const]
    apply (abs_winAvg_le _ _).trans (winAvg_mono _ ?_)
    intro i _
    rw [h.affine_eq hk hp]
    exact (ht (rows P v D n E i)).2.2.trans (mul_le_mul_of_nonneg_left
      (add_le_add (hd.le.trans (min_le_right _ _)) (hs.le.trans (min_le_right _ _))) (hn _))
  have hs' := hdiff.trans (mul_le_mul_of_nonneg_right (hM n E hu) (by positivity))
  change ε/2 ≤ |Z-m|
  have hbad : ε ≤ |Y-m| := hE.2
  linarith [abs_sub_le Y Z m]

end TensorEngine.BorelFeedback.VarDim.CtrlData
