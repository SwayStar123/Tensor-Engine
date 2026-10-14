/- The first SGD step and the executed network: the executed gradient at the attention probabilities and at the attention
   logits after 0 steps tends to 0, the executed scores after ONE step tend to 0 and the attention after one step is still
   uniform over the causal window (from `hdMomStar_dp_zero` and `hdMomStar_sc_one_zero`, `Dp0.lean`). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionHeads.Dp0

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Heads

open Programs.AttnNet (nMat)

variable {H S d T : ℕ} {x : Fin S → Fin d → ℝ} {η : ℝ} {dl : Fin S → ℝ → ℝ}

/-- The executed gradient at the attention probabilities after 0 steps tends to 0. -/
theorem heads_exec_dP0_zero (hl : ∀ p, GenX.Lip (dl p)) (hd : Fin H) (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n)
      (fun n Ws => bPm dl hd (exSt x η dl Ws 0) x p q) 0 := by
  have h := heads_exec_dP_limit hl hd (t0 T) p q (x := x) (η := η)
  rwa [hdMomStar_dp_zero hl hd (t0 T) rfl p q] at h

/-- The executed gradient at the attention logits (the softmax backward of dP) after 0 steps tends to 0: W_Q, W_K
    receive no Θ(1) first update. -/
theorem heads_exec_dS0_zero (hl : ∀ p, GenX.Lip (dl p)) (hd : Fin H) (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n)
      (fun n Ws => bSc dl hd (exSt x η dl Ws 0) x p q) 0 := by
  have hP := fun j => heads_exec_weights_limit hl hd (t0 T) p j (x := x) (η := η)
  have hD := fun j => heads_exec_dP0_zero hl hd p j (x := x) (η := η) (T := T)
  have e : ∀ (n : ℕ) (Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ),
      bSc dl hd (exSt x η dl Ws 0) x p q
        = nP hd (exSt x η dl Ws 0) x p q * (bPm dl hd (exSt x η dl Ws 0) x p q
          - ∑ j, bPm dl hd (exSt x η dl Ws 0) x p j * nP hd (exSt x η dl Ws 0) x p j) := by
    intro n Ws
    rw [bSc_apply, Ops.causalSoftmaxBackRow_apply]
    rfl
  have h := CvP.mul (hP q) (CvP.sub (hD q) (CvP.finset_sum Finset.univ fun j _ => CvP.mul (hD j) (hP j)))
  refine CvP.congr_lim (by simp) (CvP.congr (fun n Ws => (e n Ws).symm) h)

/-- The executed scores after ONE SGD step tend to 0. -/
theorem heads_exec_scores1_zero (hl : ∀ p, GenX.Lip (dl p)) (hd : Fin H) (t : Fin (T + 1)) (ht : t.val = 1)
    (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n)
      (fun n Ws => nSc hd (exSt x η dl Ws t.val) x p q) 0 := by
  have h := heads_exec_score_limit hl hd t p q (x := x) (η := η)
  rwa [hdMomStar_sc_one_zero hl hd t ht p q] at h

/-- After ONE SGD step the attention of every head is still uniform over the causal window. -/
theorem heads_exec_weights1_uniform (hl : ∀ p, GenX.Lip (dl p)) (hd : Fin H) (t : Fin (T + 1)) (ht : t.val = 1)
    (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n)
      (fun n Ws => nP hd (exSt x η dl Ws t.val) x p q) (if q ≤ p then 1 / (((p : ℕ) : ℝ) + 1) else 0) := by
  have h := heads_exec_weights_limit hl hd t p q (x := x) (η := η)
  have hz : (fun j => hdMomStar H T x η dl ((numbering H S d T).idx (Tag.sc hd t p j))) = fun _ => (0 : ℝ) :=
    funext fun j => hdMomStar_sc_one_zero hl hd t ht p j
  rw [hz, causalSoftmaxRow_const] at h
  exact h

end TensorEngine.Programs.Heads
