/- Non-degeneracy check: the intermediate norm gain genuinely moves on
   the executed networks, not merely on one artificial draw. -/
import TensorEngine.Proofs.TrainedSupport.Block

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net.Gated

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  {net : Net Tag Mat Vec} {T : ℕ} (B : net.Gated T) (hp : net.Poly) (hw : net.WF)
  (ht : 1 ≤ T) (hη : net.vlr B.mid.gain ≠ 0)
include hp hw ht

private lemma first_grad : ∃ ξ, 0 < net.gradR T B.mid.gain 0 ξ := by
  obtain ⟨x, hx⟩ := B.first_point hp hw
  obtain ⟨ξ, hξ⟩ := probe hp hw (fun _ => 1)
    (fun k b => if b then B.branchBack.select k else 0) (fun _ _ => x)
  refine ⟨ξ, ?_⟩
  rw [B.mg 0 ht]
  dsimp only
  refine sum_pos (fun j _ => ?_) ⟨B.i, mem_univ _⟩
  have he : (B.mid.S j).val T 0 ξ = 1 := by
    rw [Stream.val, vec_initial, initR, (B.mid.S j).free, Mix.initial _ hξ]
    simp [hξ.seed, Mix.lead]
  simp only [he, mul_one, Mix.initial _ hξ, ite_true, B.branchBack.lead]
  exact mul_pos (B.ms _ (Nat.zero_le T) j) (mul_pos (B.branchBack.pos j) (hx j))

include hη

private lemma gain_ne : ∃ ξ, net.productRow T 1 (.vpar B.mid.gain) ξ ≠ B.mid.base := by
  obtain ⟨ξ, hξ⟩ := B.first_grad hp hw ht
  let c := net.acfg (net.veps B.mid.gain)
  have hc : StepReg c := ⟨hp.β₁lo, hp.β₁hi, hp.β₂pos.le, hp.β₂lt, hp.veps _⟩
  have h (g : ℕ → ℝ) : accUpd c 1 g = adS₁ c (g 0) := by
    rw [accUpd, Fin.sum_univ_one]
    exact congrArg (AdamMlp.adS c) (funext fun i : Fin 1 => congrArg g (show i.val = 0 by omega))
  refine ⟨ξ, ?_⟩
  change net.vparR (net.raw T ξ) (net.regR T ξ) B.mid.gain 1 ≠ _
  rw [vparR_eq, initR, B.mid.init, h, adS₁_eq _ hc]
  change B.mid.base - net.vlr B.mid.gain * (net.gradR T B.mid.gain 0 ξ /
    (|net.gradR T B.mid.gain 0 ξ| + c.ε)) ≠ B.mid.base
  have hne := mul_ne_zero hη (div_pos hξ
    (add_pos_of_nonneg_of_pos (abs_nonneg (net.gradR T B.mid.gain 0 ξ)) hc.ε_pos)).ne'
  intro he
  exact hne (by linarith)

/-- Positive limiting mean-square change after one update for every
    nonzero base rate of this gain. -/
theorem movement :
    ∃ c > 0, RowStats (M := net.nMat T) (fun _ W i =>
      (net.trained T 1 (.vpar B.mid.gain) W i - B.mid.base) ^ 2) c := by
  let e : RE Tag Vec := .sum ![.vpar B.mid.gain, .cst (-B.mid.base)]
  have he : e.Poly := by
    intro i
    fin_cases i <;> trivial
  obtain ⟨_, hs, hp'⟩ := mul_backward_limit hp hw ht he (gate := .cst 1) trivial
  refine ⟨_, hp'.mpr ?_, ?_⟩
  · obtain ⟨ξ, hξ⟩ := B.gain_ne hp hw ht hη
    refine ⟨ξ, ?_, one_ne_zero⟩
    change (∑ i : Fin 2, net.productRow T 1
      (![RE.vpar B.mid.gain, .cst (-B.mid.base)] i) ξ) ≠ 0
    rw [Fin.sum_univ_two]
    exact sub_ne_zero.mpr hξ
  · simpa only [Net.trained, reW, ev, e, RE.eval, Fin.sum_univ_two, Matrix.cons_val_zero,
      Matrix.cons_val_one, Ops.mulElem, mul_one, sub_eq_add_neg] using hs

end TensorEngine.Programs.AdamNet.Net.Gated
