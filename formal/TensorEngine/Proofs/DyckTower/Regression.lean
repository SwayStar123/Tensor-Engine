import TensorEngine.Proofs.DyckTower.Population

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable
open Real VardimReal VardimReal.Forward VardimRate
open GenX (restrRow measurable_restrRow)

namespace Witness

variable {C : Type} {M k r : ℕ} {U : Usage C M} (W : Witness U k r)
variable [Fintype C] [DecidableEq C] [Nonempty C] (n : PosProfile C) {i j : ℕ}

lemma probability (hj : j ≤ W.stop) : IsProbabilityMeasure (W.lawAt n j) :=
  population_probability W.borel hj

lemma stageAngle (hi : i < j) {s : ℕ} (hs : s ≤ j) (hj : j ≤ W.stop) :
    W.angle n i s = ∫ u, eg u i * W.X n j s u ∂W.lawAt n j := by
  rw [← W.prior n hj (fun u => eg u i * W.X n j s u)
    ((measurable_eg ..).mul (measurable_inp (W.φmeas n) _ _))]
  unfold angle
  refine integral_congr_ae (ae_of_all _ fun u => ?_)
  dsimp only
  rw [W.old n hs, W.old n (hs.trans hj)]
  simp only [eg, dite_eq_left hi, dite_eq_left (hi.trans_le hj)]
  rfl

abbrev opp (j : ℕ) := W.program.keep (W.scales n) j (oppClass W.program.mat W.program.tr j)

lemma opp_mem (hj : j < W.stop) : i ∈ W.opp n j ↔ i < j ∧
    cls U.skeleton.mat U.skeleton.tr i = oppClass U.skeleton.mat U.skeleton.tr j ∧ 0 < W.Q n i :=
  mem_keep_iff_positive W.borel (fun a _ => W.growth n a) hj

lemma noShift (hj : j < W.stop)
    (h : ∀ i < j, U.skeleton.mat i = U.skeleton.mat j → i ∉ W.route) (u : Row j) :
    W.mean n j u = 0 := by
  have he : W.opp n j = ∅ := by
    refine eq_empty_iff_forall_notMem.mpr fun i hi => ?_
    obtain ⟨hl,hm,hq⟩ := (W.opp_mem n hj).mp hi
    have hz := W.inactive n (h i hl ((cls_eq_opp_iff ..).mp hm).1) (l := W.stop)
    rw [W.energy n (hl.trans hj)] at hq
    simp [hz] at hq
  have hn := W.empty n hj
  unfold opp Program.keep at he
  unfold Program.keep at hn
  rw [mean, meanStar, he, hn, sum_empty, sum_empty, add_zero]

lemma openMean (ho : U.Opp i j) (hj : j < W.stop) (u : Row i) : W.mean n i u = 0 := by
  exact W.noShift n (ho.1.trans hj) (fun t ht hm => (W.noPrevious ho hj t ht hm).elim) u

lemma freshMean (hj : j ∈ W.path) (u : Row j) : W.mean n j u = 0 := by
  exact W.noShift n (W.before (List.mem_append_right _ hj)) (W.cleanStep hj) u

private lemma partner (ho : U.Opp i j) (hj : j < W.stop) (hq : 0 < W.Q n i) :
    W.opp n j = {i} := by
  ext a
  rw [W.opp_mem n hj, mem_singleton]
  refine ⟨fun h => ?_, by
    rintro rfl
    exact ⟨ho.1,ho.2,hq⟩⟩
  have he := h.2.1.trans ho.2.symm
  exact le_antisymm (le_of_not_gt fun h' => W.simple a (h.1.trans hj) i h' he.symm)
    (le_of_not_gt fun h' => W.simple i (ho.1.trans hj) a h' he)

/-- With one retained partner, the opposite regression is the ratio times the normalized angle. -/
lemma closeMean (ho : U.Opp i j) (hj : j < W.stop) (hq : 0 < W.Q n i) {g : ℝ}
    (hg : W.angle n i j = g * W.Q n i) (u : Row j) :
    W.mean n j u = (W.scales n).γ j * g * W.X n j i u := by
  have he := W.partner n ho hj hq
  have hd := isUnit_det_gramMat_retained
    (fun a => population_inp_memLp (p := W.scales n) W.borel (fun l _ => W.growth n l) hj a)
    (show W.opp n j ⊆ retained W.program.mat W.program.tr (W.scales n).σ (W.φ n)
      (W.lawAt n j) (oppClass W.program.mat W.program.tr j) from subset_rfl)
  let d := W.program.stein (W.scales n) j
  have hh : (∑ a ∈ W.opp n j, popGram (W.scales n).σ (W.φ n) (W.lawAt n j) i a * d a) =
      (W.scales n).γ j * ∫ v, eg v i * resStar W.program.mat W.program.tr (W.scales n).σ
        (W.φ n) (W.lawAt n j) v ∂W.lawAt n j :=
    sum_mul_solveMat hd (fun l => (W.scales n).γ j * ∫ v, eg v l * resStar W.program.mat W.program.tr
      (W.scales n).σ (W.φ n) (W.lawAt n j) v ∂W.lawAt n j) (show i ∈ W.opp n j by simp [he])
  rw [he,sum_singleton, ← W.stageEnergy n (ho.1.trans hj) ho.1.le hj.le, W.residual n hj,
    ← W.stageAngle n ho.1 le_rfl hj.le, hg] at hh
  have hc : d i = (W.scales n).γ j * g := mul_left_cancel₀ hq.ne' (hh.trans (by ring))
  have hn := W.empty n hj
  unfold opp Program.keep at he
  unfold Program.keep at hn
  rw [mean, meanStar, hn, sum_empty, zero_add, he, sum_singleton]
  exact congrArg (· * W.X n j i u) hc

end Witness

end TensorEngine.BorelFeedback.VarDim.Tower
