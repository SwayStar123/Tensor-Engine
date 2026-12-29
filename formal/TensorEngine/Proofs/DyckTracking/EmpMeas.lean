/- Measurability of the uniform fluctuation event over all future parameters.
   Work with clipped inputs so the arbitrary program tail is never inspected. -/
import TensorEngine.Proofs.DyckTracking.EmpLocal
import TensorEngine.Proofs.DyckTracking.CubeSup

open MeasureTheory ProbabilityTheory Finset Filter Real Matrix
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking.Empirical

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward GenX AllRoots

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k p q : ℕ}
  {R : WithTop ℝ} {U : Usage C M 0} {x : Sample U K R k} {A : ℝ} {F : Row (k+1) → Jet p}

local notation "outC" => U.skeleton.outputClass k
local notation "γ" => gaussianReal 0 1

lemma forecast_continuous (x : Sample U K R k) (hF : PFam A q F) :
    ContinuousOn (fun y => forecast x fun u => F u (base p) y) {y | inside y} := by
  refine continuousOn_const.mul (continuousOn_finsetSum _ fun j _ => ?_)
  have hf := branchFam x hF j
  refine continuousOn_of_dominated (bound := branchDom x A q j) (fun y _ => ?_)
    (fun y hy => Eventually.of_forall fun v => ?_) ?_ (Eventually.of_forall fun v => ?_)
  · exact (hf.section_meas _ _).aestronglyMeasurable
  · exact (Real.norm_eq_abs _).trans_le (hf.bound v (base p) y hy)
  · exact memLp_one_iff_integrable.mp (by simpa using dom_lp x A q j 1)
  · exact hF.continuousOn_row _

section Seeds

variable (h : FreeReusable U K) (hk : k < K) (i : Region U K R)
include h hk

private lemma center_meas (j : Fin (width i outC)) :
    Measurable fun e : StageSeed i k => center (⟨i,e⟩ : Sample U K R k) (focus ⟨i,e⟩ j) := by
  let X : GenX.InMap := U.skeleton.paddedWith .input i.val (fun _ => none)
  have hc : GenX.Meas (clipInput X K) := measurable_clip_padded_with h.borel i.val _
  have hm := measurable_condMean (mat := U.skeleton.mat) (tr := U.skeleton.tr)
    (k := k) (prev U i.val k) (basisAt U i.val k) hc (Fin.castLE (le_outerWidth i.val.val outC) j)
  unfold condMean at hm
  simp only [clip_resampling _ _ _ _ _ _ hk.le, clip_xin _ hk] at hm
  simp only [focus, (center_reads _).mask, ← center_eq]
  exact hm

private lemma sd_meas (j : Fin (width i outC)) :
    Measurable fun e : StageSeed i k => sd (⟨i,e⟩ : Sample U K R k) j := by
  let X : GenX.InMap := U.skeleton.paddedWith .input i.val (fun _ => none)
  have hc : GenX.Meas (clipInput X K) := measurable_clip_padded_with h.borel i.val _
  have hm := measurable_condScale (mat := U.skeleton.mat) (tr := U.skeleton.tr)
    (k := k) (basisAt U i.val k) hc (Fin.castLE (le_outerWidth i.val.val outC) j)
  unfold condScale at hm
  simp only [clip_resampling _ _ _ _ _ _ hk.le, clip_xin _ hk] at hm
  exact hm

lemma forecast_meas {f : Row (k+1) → ℝ} (hf : Measurable f) :
    Measurable fun e : StageSeed i k => forecast (⟨i,e⟩ : Sample U K R k) f := by
  have hj (j : Fin (width i outC)) : Measurable fun e : StageSeed i k =>
      ∫ y, f (argument (⟨i,e⟩ : Sample U K R k) j y) ∂γ := by
    refine (StronglyMeasurable.integral_prod_right' (f := fun ey : StageSeed i k × ℝ =>
      f (argument (⟨i,ey.1⟩ : Sample U K R k) j ey.2)) ?_).measurable
    have he : Measurable (Prod.fst : StageSeed i k × ℝ → StageSeed i k) := measurable_fst
    have hr : Measurable fun e : StageSeed i k => focus (⟨i,e⟩ : Sample U K R k) j :=
      (measurable_mask (P := U.skeleton) outC).comp ((measurable_pi_apply (Fin.castLE (le_outerWidth _ _) j)).comp
        (measurable_window_resampled (v := .input) h.borel hk.le i.val))
    exact (hf.comp ((measurable_snoc _).comp ((hr.comp he).prodMk
      (((center_meas h hk i j).comp he).add (((sd_meas h hk i j).comp he).mul measurable_snd))))).stronglyMeasurable
  exact (Finset.measurable_sum univ fun j _ => hj j).const_mul ((width i outC : ℝ)⁻¹)

def event (i : Region U K R) (F : Row (k+1) → Jet p) (η : ℝ) : Set (StageSeed i (k+1)) :=
  {e | η * floorScale i outC ≤ ⨆ y : {y : Param p // inside y},
    |emp (⟨i,e⟩ : Sample U K R (k+1)) outC (fun u => F u (base p) y) -
      forecast (⟨i,initCol e⟩ : Sample U K R k) (fun u => F u (base p) y)|}

theorem event_meas (hF : PFam A q F) (η : ℝ) : MeasurableSet (event i F η) := by
  have hf (y : Param p) : Measurable (fun u => F u (base p) y) :=
    (hF.meas _).comp (measurable_id.prodMk measurable_const)
  have hm (y) : Measurable fun e : StageSeed i (k+1) =>
      emp (⟨i,e⟩ : Sample U K R (k+1)) outC (fun u => F u (base p) y) :=
    measurable_winAvg (width i outC) fun j => (hf y).comp ((measurable_pi_apply j).comp
      (measurable_window_resampled (v := .input) (k := k+1) h.borel hk i.val))
  exact measurableSet_cubeSup_le (fun y => ((hm y).sub
    ((forecast_meas h hk i (hf y)).comp (measurable_initCol _ _))).abs)
    (fun e => continuous_abs.comp_continuousOn ((emp_continuousOn hF ⟨i,e⟩ outC).sub
      (forecast_continuous ⟨i,initCol e⟩ hF))) _

end Seeds
end TensorEngine.DyckTracking.Empirical
