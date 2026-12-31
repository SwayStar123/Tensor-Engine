/- The program of `TrainAll.lean` IS one executed SGD step with every parameter trained (exact, every width), and the
   limit of the executed network after the step.

   The executed network (`Blocks.aStep`): width n = m dh, H = m heads of head_dim dh, S positions with distinct tokens:
   stream x_p = `Ops.linear` (1/√n) E_p b and readout r = `Ops.linear` (1/√n) R b (E_p, R dense n x n, b the basis input
   √dh e_0 per block), q_p = `Ops.linear` (1/√n) W_Q x_p (likewise k, v), per-head attention o_p (`headOut`),
   y_p = `Ops.linear` (1/√n) W_O o_p, f_p = `Ops.linear` (1/n) [r] y_p, loss Σ_p (f_p − y*_p)²/2; the executed backward
   maps (∂L/∂y_p = (f_p − y*_p) r/n, ∂L/∂r = Σ_p (f_p − y*_p) y_p/n, ∂L/∂o_p = `Ops.linearT` (1/√n) W_O ∂L/∂y_p, the per-head
   backward ops, ∂L/∂x_p = Σ_Z `Ops.linearT` (1/√n) Z ∂L/∂z_p), weight gradients (∂L/∂x_p) bᵀ/√n, (∂L/∂r) bᵀ/√n,
   Σ_p (∂L/∂z_p) x_pᵀ/√n, Σ_p (∂L/∂y_p) o_pᵀ/√n, SGD with learning rate η n on every parameter. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Blocks.TrainAllExec.Exec

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs

/-! ### The limit of the executed network after one step with every parameter trained -/

section Limit

variable (S dh : ℕ) (τ η : ℝ) (ys : Fin S → ℝ) (hdh : 0 < dh)

/-- The output statistic of position p of a per-head state: (1/dh) Σ_c u_c o_p,c. -/
def aOutStat (p : Fin S) (st : AState S dh) : ℝ :=
  (1 / (dh : ℝ)) * ∑ c : Fin dh, st.u c * headOut S dh τ st.q st.k st.vv p c

lemma plx_aOutStat (p : Fin S) : PLx (fun v : JA S dh => aOutStat S dh τ p (aSt1 S dh τ η ys v)) := by
  obtain ⟨_, hq, hk, hv, hu⟩ := plx_aSt1 S dh τ η ys
  exact PLx.const_mul _ (PLx.sum _ fun c _ => (hu c).mul (plx_headOut τ (fun v => (aSt1 S dh τ η ys v).q)
    (fun v => (aSt1 S dh τ η ys v).k) (fun v => (aSt1 S dh τ η ys v).vv) hq hk hv p c))

/-- **One SGD step with every parameter trained, executed network, limit** (fixed head_dim, H = m heads): the head
    average of every pseudo-Lipschitz statistic of the executed per-head state after the step (stream, queries, keys,
    values at the stream, W_O,1ᵀ r¹/√n), the executed outputs before the step and the executed outputs after the step
    converge in probability to the master theorem's limits. No rank, pivot or nondegeneracy hypothesis. -/
theorem train_all_exec_limit :
    (∀ (g : (Fin (S * dh + S * dh + S * dh + S * dh + dh) → ℝ) → ℝ), PLx g →
      CvP (denseLaw (allSpec S dh τ hdh))
        (fun m W => (∑ j, g (aVec S dh (aState S dh m (aW1 S dh τ η ys hdh W) j))) / m)
        (blockLimit (allSpec S dh τ hdh) (aK S)
          (fun r => g (aVec S dh (aSt1 S dh τ η ys (joint (aMomLim S dh τ η ys hdh 2) r)))))) ∧
    (∀ p : Fin S, CvP (denseLaw (allSpec S dh τ hdh)) (fun m W => aF S dh m τ (aW0 S dh τ hdh W) p)
      (aMomLim S dh τ η ys hdh 2 ⟨p, by simp only [aN]; omega⟩)) ∧
    (∀ p : Fin S, CvP (denseLaw (allSpec S dh τ hdh)) (fun m W => aF S dh m τ (aW1 S dh τ η ys hdh W) p)
      (blockLimit (allSpec S dh τ hdh) (aK S)
        (fun r => aOutStat S dh τ p (aSt1 S dh τ η ys (joint (aMomLim S dh τ η ys hdh 2) r))))) := by
  obtain ⟨hmom, hstat⟩ := train_all_program_limit S dh τ η ys hdh
  have hstate : ∀ m, 0 < m → ∀ (W : DIdx (allSpec S dh τ hdh) m → ℝ) (j : Fin m),
      aSt1 S dh τ η ys (joint (aMomSeq S dh τ η ys hdh 2 m W) (bvars (allSpec S dh τ hdh) m W (aK S) j))
        = aState S dh m (aW1 S dh τ η ys hdh W) j := by
    intro m hm W j
    rw [(all_exec_moments hm).2]
    exact all_exec_state hm _ (fun p => aExMom_f S dh τ η ys hdh W 2 p) (aExMom_R S dh τ η ys hdh W 2)
      (fun p' p => aExMom_G1 S dh τ η ys hdh W p' p) j
  refine ⟨fun g hg => ?_, fun p => ?_, fun p => ?_⟩
  · refine CvP.congr_ev ((Filter.eventually_gt_atTop 0).mono fun m hm W => Eq.symm ?_) (hstat g hg)
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hstate m hm W j]
  · refine CvP.congr_ev ((Filter.eventually_gt_atTop 0).mono fun m hm W => Eq.symm ?_) (hmom 2 ⟨p, by simp only [aN]; omega⟩)
    rw [(all_exec_moments hm).2, aExMom_f]
  · have hH := plx_aOutStat S dh τ η ys p
    refine CvP.congr_ev ((Filter.eventually_gt_atTop 0).mono fun m hm W => Eq.symm ?_)
      (block_master_stat (allSpec_blockPL S dh τ hdh) (allSpec_momentFree S dh τ hdh) (aK S) (aN S) hH _ _ (hmom 2))
    simp only [hstate m hm W]
    rw [aF_eq S dh τ hm hdh]
    simp [aOutStat, aState, aOut, mg]

end Limit

end TensorEngine.Blocks
