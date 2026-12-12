import TensorEngine.Proofs.BorelFeedback.VarDim.ControlledTransfer
import TensorEngine.Proofs.BorelFeedback.VarDim.ControlledKernel
import TensorEngine.Proofs.BorelFeedback.VarDim.PositiveOutput

open MeasureTheory ProbabilityTheory Finset
open scoped RealInnerProductSpace Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
    {P : Program C M L} {b : Coefficients L} {v : Convention} {D : WindowFamily C L}

abbrev CtrlRow (P : Program C M L) (k : ℕ) := Row (Fintype.card ↑(featureWindow P unitScales k))

abbrev ctrlRegIdx (P : Program C M L) (k : ℕ) :=
  RegIdx P.mat P.tr unitScales.σ (P.freeze unitScales) (P.pop unitScales k).law

def ctrlVec (P : Program C M L) (k : ℕ) (u : CtrlRow P k) :=
  regVec P.mat P.tr unitScales.σ (P.freeze unitScales) (P.pop unitScales k).law
    (selectedCoordinateCLM (featureWindow P unitScales k) (fun i : Fin k => i.val) u)

abbrev ctrlCoord (P : Program C M L) (k : ℕ) (u : Row k) :=
  pick (featureWindow P unitScales k) u

abbrev ctrlScale (P : Program C M L) (v : Convention) (D : WindowFamily C L)
    (n : D.Index) (E : Fin (Width (D.profile n)) → Row k) :=
  gsNrm (cls P.mat P.tr) (familyInput (P := P) (v := v) D n E) k

abbrev CtrlNext (P : Program C M L) (k : ℕ) :=
  Row (Fintype.card ↑(classPos P unitScales (k+1) (P.outputClass k)))

abbrev ctrlJoin (P : Program C M L) {k : ℕ} (hp : 0 < P.pivot unitScales k)
    (g : CtrlNext P k → ℝ) :=
  g ∘ classPositiveJoin (P := P) (p := unitScales) hp (rfl : P.outputClass k = _)

namespace CtrlData

variable (h : CtrlData P b K)
include h

private lemma no_opp_index (hk : k < K) (j : ↥(oppBasis P unitScales k)) : False := by
  obtain ⟨hl,he,_⟩ := mem_retained_iff.1 j.property
  exact h.noOpp hk hl he

lemma vec_bound (hk : k < K) (u : CtrlRow P k) :
    ‖ctrlVec P k u‖ ≤ (Fintype.card (ctrlRegIdx P k) : ℝ) * ‖u‖ := by
  have hi (i : ctrlRegIdx P k) : |ctrlVec P k u i| ≤ ‖u‖ := by
    cases i with
    | inr j => exact (h.no_opp_index hk j).elim
    | inl j =>
      let A := selectedCoordinateCLM (featureWindow P unitScales k) (fun i : Fin k => i.val)
      exact (abs_eg_le (A u) j).trans (by
        simpa only [one_mul] using A.le_of_opNorm_le (selectedCoordinateCLM_norm _ _) u)
  exact (norm_le_sum_abs _).trans ((sum_le_sum fun i _ => hi i).trans_eq (by simp))

lemma vec_measurable (hk : k < K) : Measurable (ctrlVec P k) := by
  apply (WithLp.measurable_toLp 2 _).comp
  refine measurable_pi_iff.2 fun i => ?_
  cases i with
  | inr j => exact (h.no_opp_index hk j).elim
  | inl j =>
    exact (measurable_eg k j).comp
      (selectedCoordinateCLM (featureWindow P unitScales k) (fun i : Fin k => i.val)).continuous.measurable

lemma vec_pick (hk : k < K) (u : Row k) :
    ctrlVec P k (ctrlCoord P k u) =
      regVec P.mat P.tr unitScales.σ (P.freeze unitScales) (P.pop unitScales k).law u := by
  ext i
  cases i with
  | inr j => exact (h.no_opp_index hk j).elim
  | inl j =>
    have hj := (mem_keep_iff_positive_of_memLp h.borel h.facts.lp hk).1 j.property
    let l : Fin k := ⟨j,hj.1⟩
    have hl : l ∈ featureWindow P unitScales k :=
      mem_filter.2 ⟨mem_filter.2 ⟨mem_univ _,hj.2.2⟩,outputClass_eq_of_same (P := P) hj.2.1⟩
    simp only [ctrlVec,regVec,WithLp.ofLp_toLp,Sum.elim_inl,eg,dite_eq_left hj.1]
    exact picked_pick_of_mem _ _ l hl

lemma ctrl_mean_eq (hk : k < K) (n : D.Index) (E : Fin (Width (D.profile n)) → Row k)
    (i : Fin (Width (D.profile n))) :
    ⟪familyRegCoef (P := P) (v := v) (p := unitScales) (D := D) n E,
      ctrlVec P k (ctrlCoord P k (familyResampled (P := P) (v := v) D n E i))⟫ =
    condMean P.mat P.tr (P.paddedWith v (D.profile n) (D.seed n))
      (sameBasis P unitScales k) (oppBasis P unitScales k) E i := by
  rw [h.vec_pick hk]
  unfold familyRegCoef coefF
  rw [inner_regCoef_regVec]
  have he : retained P.mat P.tr unitScales.σ (P.freeze unitScales) (P.pop unitScales k).law
      (oppClass P.mat P.tr k) = ∅ := h.opp_empty hk
  unfold condMean
  simp only [he,oppBasis,h.opp_empty hk,sum_empty,add_zero,Finset.sum_apply,Pi.smul_apply,smul_eq_mul]
  rfl

lemma affine_eq (hk : k < K) (hp : 0 < P.pivot unitScales k) (g : CtrlNext P k → ℝ)
    (n : D.Index) (E : Fin (Width (D.profile n)) → Row k) (i : Fin (Width (D.profile n))) :
    windowConditionalTest (D := D) (P := P) (p := unitScales) (v := v) (P.outputClass k) g n E i =
      ctrlAffine (ctrlJoin P hp g) (ctrlVec P k)
        (familyRegCoef (P := P) (v := v) (p := unitScales) (D := D) n E)
        (ctrlScale P v D n E) (ctrlCoord P k (familyResampled (P := P) (v := v) D n E i)) := by
  funext z
  have hs : condScale P.mat P.tr (P.paddedWith v (D.profile n) (D.seed n))
      (oppBasis P unitScales k) E i = ctrlScale P v D n E := by
    rw [condScale,show oppBasis P unitScales k = ∅ from h.opp_empty hk]
    simp [projU,Matrix.mul_apply,ctrlScale,familyInput,familyResampled]
  unfold windowConditionalTest condF ctrlAffine
  rw [Function.comp_apply,pick_classPositive_snoc hp rfl,h.ctrl_mean_eq hk,hs]
  rfl

abbrev frozen (P : Program C M L) {k : ℕ} (hp : 0 < P.pivot unitScales k) (g : CtrlNext P k → ℝ) :=
  ctrlMean (ctrlJoin P hp g) (ctrlVec P k) (referenceRegCoef P unitScales k) √(P.pivot unitScales k)

lemma frozen_meas (hk : k < K) (hp : 0 < P.pivot unitScales k) {g : CtrlNext P k → ℝ} (hm : Measurable g) :
    Measurable (frozen P hp g) := by
  have hg := hm.comp (measurable_classPositiveJoin hp (rfl : P.outputClass k = _))
  exact measurable_smoothK (f := fun u y => ctrlJoin P hp g (Fin.snoc u y))
    (hg.comp (measurable_snoc _)) (h.vec_measurable hk) _ _

lemma frozen_integral (hk : k < K) (hp : 0 < P.pivot unitScales k) {g : CtrlNext P k → ℝ}
    (hm : Measurable g) (hg : Controlled g) :
    (∫ u, frozen P hp g u ∂classPosLaw P unitScales k (P.outputClass k)) =
      ∫ u, g u ∂classPosLaw P unitScales (k+1) (P.outputClass k) := by
  have hi := h.moments hk (g ∘ pick (classPos P unitScales (k+1) (P.outputClass k)))
    (hm.comp (measurable_pick _)) (hg.comp _ (norm_pick_le_reduced _))
  rw [← referenceWindowTest_limit h.borel hk hp hm hi]
  unfold classPosLaw Program.realLimit
  rw [integral_map (measurable_pick _).aemeasurable (h.frozen_meas hk hp hm).aestronglyMeasurable]
  apply integral_congr_ae
  refine ae_of_all _ fun u => ?_
  dsimp only
  rw [referenceWindowTest_mask]
  change frozen P hp g (ctrlCoord P k u) = _
  unfold frozen ctrlMean ctrlAffine referenceRegCoef referenceWindowTest smooth
  simp_rw [h.vec_pick hk u,inner_regCoef_regVec,featureMean,windowSeedGate_population]
  rfl

end CtrlData
end TensorEngine.BorelFeedback.VarDim
