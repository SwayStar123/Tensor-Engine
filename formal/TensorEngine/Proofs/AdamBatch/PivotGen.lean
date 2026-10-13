/- A later-use pivot lemma with input independence in place of index order (generalization of
   `GenX.pivot_ne_of_dep`).

   `GenX.pivot_ne_of_dep` needs the Gaussian row coordinate j, on which the limit input of u depends, to come after
   every earlier use of u's class (so that the earlier Gram-Schmidt directions do not depend on it). Here it suffices
   that the limit INPUTS of the earlier uses of the class do not depend on ξ_j (`hind`): then their directions, which are
   built from the inputs by the Gram-Schmidt recursion (`GenX.sg_dir_rec`), do not either (`sg_update_of_ind`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MPivot

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- If the limit inputs of the earlier uses of u's class do not depend on ξ_j, neither do their directions. -/
lemma sg_update_of_ind {K u j : ℕ} (hju : j < u)
    (hind : ∀ s < u, cls mat tr s = cls mat tr u → ∀ (ξ : Fin u → ℝ) (x : ℝ),
      GenX.inpM σ φ (GenX.thetaStarG mat tr σ φ ψ K u) u s
          (GenX.zG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u) (Function.update ξ ⟨j, hju⟩ x))
        = GenX.inpM σ φ (GenX.thetaStarG mat tr σ φ ψ K u) u s (GenX.zG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u) ξ)) :
    ∀ s < u, cls mat tr s = cls mat tr u → ∀ (ξ : Fin u → ℝ) (x : ℝ),
      sg (GenX.stG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u) (Function.update ξ ⟨j, hju⟩ x)) 1 s
        = sg (GenX.stG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u) ξ) 1 s := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  intro hs hc ξ x
  rw [GenX.sg_dir_rec mat tr σ φ hs, GenX.sg_dir_rec mat tr σ φ hs, hind s hs hc ξ x]
  congr 3
  funext t
  split_ifs with htc
  · rw [ih t t.isLt (t.isLt.trans hs) (htc.trans hc) ξ x]
  · rfl

variable {ψ}

/-- **Later-use pivot lemma, input-independence form.** If the earlier pivots of u's class are nonzero, the limit
    input of u depends on a Gaussian row coordinate j, and the limit inputs of the earlier uses of the class do not,
    the pivot of u is nonzero. -/
theorem pivot_ne_of_dep' (hφ : JointPL φ) {K u j : ℕ} (hu : u < K) (hju : j < u)
    (hprev : ∀ s < u, cls mat tr s = cls mat tr u →
      cholRec (cls mat tr) (GenX.gramG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u)) s s ≠ 0)
    (hind : ∀ s < u, cls mat tr s = cls mat tr u → ∀ (ξ : Fin u → ℝ) (x : ℝ),
      GenX.inpM σ φ (GenX.thetaStarG mat tr σ φ ψ K u) u s
          (GenX.zG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u) (Function.update ξ ⟨j, hju⟩ x))
        = GenX.inpM σ φ (GenX.thetaStarG mat tr σ φ ψ K u) u s (GenX.zG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u) ξ))
    (hdep : ∃ (ξ : Fin u → ℝ) (x : ℝ),
      GenX.inpM σ φ (GenX.thetaStarG mat tr σ φ ψ K u) u u
          (GenX.zG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u) (Function.update ξ ⟨j, hju⟩ x))
        ≠ GenX.inpM σ φ (GenX.thetaStarG mat tr σ φ ψ K u) u u (GenX.zG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u) ξ)) :
    cholRec (cls mat tr) (GenX.gramG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u)) u u ≠ 0 := by
  obtain ⟨ξ, x, hx⟩ := hdep
  have hdirs := sg_update_of_ind mat tr σ ψ (K := K) hju hind
  -- the residual changes with ξ_j: the earlier directions do not depend on it
  have hres : GenX.resStar mat tr σ φ ψ K u (Function.update ξ ⟨j, hju⟩ x) ≠ GenX.resStar mat tr σ φ ψ K u ξ := by
    unfold GenX.resStar
    have hsum : (∑ s : Fin u, if cls mat tr s = cls mat tr u then
          cholRec (cls mat tr) (GenX.gramG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u)) u s
            * sg (GenX.stG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u) (Function.update ξ ⟨j, hju⟩ x)) 1 s else 0)
        = ∑ s : Fin u, if cls mat tr s = cls mat tr u then
          cholRec (cls mat tr) (GenX.gramG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u)) u s
            * sg (GenX.stG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u) ξ) 1 s else 0 := by
      refine Finset.sum_congr rfl fun s _ => ?_
      split_ifs with hc
      · rw [hdirs s s.isLt hc ξ x]
      · rfl
    rw [hsum]
    intro h
    exact hx (by linarith)
  obtain ⟨L, p, hpl⟩ := GenX.locPL_resStar mat tr σ ψ hφ K u
  have hnz : ∃ y, GenX.resStar mat tr σ φ ψ K u y ≠ 0 := by
    by_cases h0 : GenX.resStar mat tr σ φ ψ K u ξ = 0
    · exact ⟨_, fun h => hres (h.trans h0.symm)⟩
    · exact ⟨ξ, h0⟩
  obtain ⟨y, hy⟩ := hnz
  have := isOpenPosMeasure_stdPi u
  have hpos := integral_pos_of_integrable_nonneg_nonzero (μ := stdPi u) (x := y)
    (hpl.continuous.mul hpl.continuous) (integrable_sq_of_pl hpl) (fun ξ => mul_self_nonneg _) (mul_ne_zero hy hy)
  -- the earlier pivots nonzero, so the pivot is the L² norm of the residual
  by_contra h0
  have hsq := GenX.pivot_sq_eq mat tr σ ψ hφ hu hprev
  rw [h0] at hsq
  simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow] at hsq
  exact absurd hsq hpos.ne'

end TensorEngine.Programs.AdamBatch
