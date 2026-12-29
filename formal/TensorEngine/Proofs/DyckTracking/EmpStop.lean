/- Stop on predictable prefix diagnostics, not on the fitted future parameter.
   The good-prefix predicate itself need not have a measurability proof. -/
import TensorEngine.Proofs.DyckTracking.EmpGap
import TensorEngine.Proofs.DyckTracking.EmpMeas
import TensorEngine.Proofs.DyckTracking.Telescope

open MeasureTheory ProbabilityTheory Finset Filter Real Matrix
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking.Empirical

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward GenX

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k p q s : ℕ}
  {R : WithTop ℝ} {U : Usage C M 0} {x : Sample U K R k} {A η Mo : ℝ} {F : Row (k+1) → Jet p}

local notation "outC" => U.skeleton.outputClass k
local notation "γ" => gaussianReal 0 1

/-- Predictable tests of the basis, leverage, and envelope moments. No
condition on the realized fluctuation or on the fitted future tests. -/
structure Guard (x : Sample U K R k) (s q : ℕ) (A Mo η : ℝ) : Prop extends Basis x where
  lev : ∀ j, restrictP x j j ≤ 1/2
  moment : ∑ j, ∫ y, branchDom x A q j y ^ (4*s+4) ∂γ ≤ width x.i outC * Mo
  gap : (width x.i outC : ℝ)⁻¹ *
    ∑ j, lipRaw (A * sizeAt x j ^ q) 0 0 1 (1/2) q * restrictP x j j ≤ η * floorScale x.i outC

def cost (p s : ℕ) (η Mo : ℝ) (m : ℕ) :=
  ENNReal.ofReal ((boundedCost p (2*s) / η^(4*s) + tailCost p * Mo / η^2) / (m : ℝ)^s)

omit [DecidableEq C] [Nonempty C] in
lemma stopped (i : Region U K R) {D : Set (StageSeed i (k+1))} (hD : MeasurableSet D)
    (G : Set (StageSeed i k)) {b : ℝ≥0∞}
    (hG : ∀ e ∈ G, stdPi (Width i.val) {z | snocCol (e,z) ∈ D} ≤ b) :
    seedLaw i (k+1) (D ∩ initCol ⁻¹' G) ≤ b := by
  let T := {e : StageSeed i k | stdPi (Width i.val) {z | snocCol (e,z) ∈ D} ≤ b}
  have ht : MeasurableSet T :=
    measurableSet_le (measurable_measure_prodMk_left (ν := stdPi (Width i.val))
      ((measurable_snocCol _ _) hD)) measurable_const
  have hm := hD.inter ((measurable_initCol _ _) ht)
  refine (measure_mono (Set.inter_subset_inter_right D (Set.preimage_mono
    (show G ⊆ T from fun e he => hG e he)))).trans ?_
  refine (seedLaw_cond i hm Set.univ (b := b) ?_).trans (by simp)
  intro e _
  by_cases he : e ∈ T
  · exact (measure_mono (fun _ hz => hz.1)).trans he
  · have hz : {z | snocCol (e,z) ∈ D ∩ initCol ⁻¹' T} = ∅ := by
      ext z
      simp [initCol_snocCol, he]
    rw [hz, measure_empty]
    exact bot_le

lemma event_push (x : Sample U K R k) (F : Row (k+1) → Jet p) (η : ℝ) (z : Row (Width x.i.val)) :
    snocCol (x.e,z) ∈ event x.i F η ↔ η * floorScale x.i outC ≤ discrepancy x F z := by
  simp only [event, Set.mem_ofPred, initCol_snocCol]
  rfl

theorem stopped_step (h : FreeReusable U K) (hk : k < K) (i : Region U K R) (hη : 0 < η)
    (hF : PFam A q F) (hr : ∀ y, inside y → Reads U outC fun u => F u (base p) y) (s : ℕ) (Mo : ℝ) :
    seedLaw i (k+1) (event i F η ∩ initCol ⁻¹' {e | Guard (⟨i,e⟩ : Sample U K R k) s q A Mo η}) ≤
      cost p s η Mo (least i) := by
  refine stopped i (event_meas h hk i hF η) _ fun e he => ?_
  let x : Sample U K R k := ⟨i,e⟩
  have hg : Guard x s q A Mo η := he
  exact (measure_mono fun z hz => (event_push x F η z).mp hz).trans
    (hg.toBasis.local_floor hg.lev hF hr s hη hg.moment)

lemma Guard.local_error {y : Sample U K R (k+1)} (hg : Guard y.prev s q A Mo η)
    (hF : PFam A q F) (hr : ∀ z, inside z → Reads U outC fun u => F u (base p) z)
    (hy : y.e ∉ event y.i F η) (z : Param p) (hz : inside z) :
    |emp y outC (fun u => F u (base p) z) -
      emp y.prev outC (kernel (center y.prev) (sigma y.prev) (fun u => F u (base p) z))| ≤
      2 * (η * floorScale y.i outC) := by
  let x := y.prev
  let G := fun j v => F (argument x j v)
  have he (w : {w : Param p // inside w}) :
      |emp y outC (fun u => F u (base p) w) - forecast x (fun u => F u (base p) w)| =
      |fieldAvg (restrictP x) G (trim (le_outerWidth _ _) (lastCol y.e)) (base p) w| := by
    have H := hg.toBasis.fiber hg.lev (hr w w.2) (lastCol y.e)
    rw [push_prev] at H
    exact congrArg abs H
  have hbd : BddAbove (Set.range fun w : {w : Param p // inside w} =>
      |emp y outC (fun u => F u (base p) w) - forecast x (fun u => F u (base p) w)|) := by
    rw [funext he]
    exact fieldAvg_bdd (branchFam x hF) (fun j => (dom_lp x A q j 2).integrable (by norm_num)) _
  have h1 := (le_ciSup hbd ⟨z,hz⟩).trans (not_le.mp hy).le
  have h2 := hg.toBasis.bias hg.lev hF.nonneg (hF.at (base p) hz).1 (hF.at (base p) hz).2 (hr z hz)
  rw [two_mul]
  exact (abs_sub_le _ _ _).trans (add_le_add h1 (h2.trans hg.gap))

end TensorEngine.DyckTracking.Empirical
