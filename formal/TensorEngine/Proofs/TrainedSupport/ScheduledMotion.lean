/- Non-degeneracy check: the intermediate norm gain genuinely moves on
   the executed networks, not merely on one artificial draw. -/
import TensorEngine.Proofs.TrainedSupport.Scheduled

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net.GatedW

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  {net : Net Tag Mat Vec} {σ : Schedule Mat Vec} {T : ℕ} (B : net.GatedW σ T) (hp : net.Poly) (hw : net.WF)
  (ht : 1 ≤ T) (hη : net.vlr (B.panel 0).mid.gain ≠ 0) (hr : (σ.vec (B.panel 0).mid.gain).rate 0 ≠ 0)
include hp hw ht

private lemma first_grad : ∃ ξ, 0 < net.vgradW σ T (B.panel 0).mid.gain 0 ξ := by
  obtain ⟨x, hx⟩ := B.first_point hp hw
  obtain ⟨ξ, hξ⟩ := probeW σ hp hw (fun _ => (B.panel 0).midDir)
    (fun k b => if b then (B.panel 0).branchBack.select k else 0) (fun _ _ => x)
  refine ⟨ξ, ?_⟩
  rw [B.mg 0 ht]
  dsimp only
  refine sum_pos (fun j _ => ?_) ⟨(B.panel 0).i, mem_univ _⟩
  have he : ((B.panel 0).mid.S j).valW σ T 0 ξ = (B.panel 0).midDir := by
    rw [Stream.valW, vec_initialW, initR, ((B.panel 0).mid.S j).free, Mix.initialW _ hξ]
    simp [hξ.seed, Mix.leadW]
  simp only [he, Mix.initialW _ hξ, ite_true, (B.panel 0).branchBack.leadW]
  exact mul_pos ((B.panel 0).ms _ (Nat.zero_le T) j) (mul_pos ((B.panel 0).branchBack.pos j) (hx j))

include hη hr

/-- At step one the gain moves even relative to pure decay, on a set
    of positive mass. No requirement that the retained gain is nonzero. -/
theorem movement :
    let base := net.retainV σ 1 (B.panel 0).mid.gain * (B.panel 0).mid.base
    ∃ c > 0, RowStats (M := net.nMat T) (fun _ W i =>
      (net.trainedW σ T W 1 (.vpar (B.panel 0).mid.gain) i - base) ^ 2) c := by
  intro base
  let e : RE Tag Vec := .sum ![.vpar (B.panel 0).mid.gain, .cst (-base)]
  have he : e.Poly := by
    intro i
    fin_cases i <;> trivial
  obtain ⟨_, hs, hp'⟩ := mul_backward_limitW σ hp hw ht he (gate := .cst 1) trivial
  refine ⟨_, hp'.mpr ?_, ?_⟩
  · obtain ⟨ξ, hξ⟩ := B.first_grad hp hw ht
    let c := net.acfg (net.veps (B.panel 0).mid.gain)
    have hc : StepReg c := ⟨hp.β₁lo, hp.β₁hi, hp.β₂pos.le, hp.β₂lt, hp.veps _⟩
    let g := fun t => net.vgradW σ T (B.panel 0).mid.gain t ξ
    have hg : AdamMlp.adS c (fun i : Fin 1 => g i) = g 0 / (|g 0| + c.ε) := by
      rw [← adS₁_eq _ hc]
      exact congrArg (AdamMlp.adS c) (funext fun i : Fin 1 => congrArg g (show i.val = 0 by omega))
    refine ⟨ξ, ?_, one_ne_zero⟩
    change (∑ i : Fin 2, net.limitW σ T 1 (![RE.vpar (B.panel 0).mid.gain, .cst (-base)] i) ξ) ≠ 0
    rw [Fin.sum_univ_two]
    apply sub_ne_zero.mpr
    change net.vecW σ (net.limitTape σ T ξ) (B.panel 0).mid.gain 1 ≠ base
    rw [vecW_eq, initR, (B.panel 0).mid.init, Clock.offset, Clock.offset, mul_zero, zero_add]
    change base - net.vlr (B.panel 0).mid.gain *
      ((σ.vec (B.panel 0).mid.gain).rate 0 * AdamMlp.adS c (fun i : Fin 1 => g i)) ≠ base
    rw [hg]
    intro eq
    apply mul_ne_zero hη (mul_ne_zero hr
      (div_pos hξ (add_pos_of_nonneg_of_pos (abs_nonneg _) hc.ε_pos)).ne')
    exact add_left_cancel ((sub_eq_iff_eq_add.mp eq).symm.trans (add_zero base).symm)
  · simpa only [Net.trainedW, reW, ev, e, RE.eval, Fin.sum_univ_two, Matrix.cons_val_zero,
      Matrix.cons_val_one, Ops.mulElem, mul_one, sub_eq_add_neg] using hs

#print axioms movement

end TensorEngine.Programs.AdamNet.Net.GatedW
