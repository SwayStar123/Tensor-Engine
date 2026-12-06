/- The limits: the multi-head program with a trained embedding converges (`heads_limit`), the executed network's outputs,
   per-head scores, attention weights, backward signals at the attention probabilities and the Gram moments of the trained
   embedding outputs along T SGD steps converge to the limit moments, and at initialisation the limit scores of every head
   are 0 so the limit attention is uniform over the causal window (`heads_init_uniform`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AttentionHeads.Exec4
import TensorEngine.Proofs.AttentionHeads.Init
import TensorEngine.Proofs.AttentionHeads.Pl
import TensorEngine.Proofs.AttentionLimit.Limit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Heads

open GenX
open TensorEngine.Limits (PseudoLipschitz)
open Programs.AttnNet (nMat nIns pMat pTr pPhi pPsi pG linprog_limit softmaxRow_continuous cvp_zero_of_odd
  flipE flipE_apply flipE_measurePreserving flipW)

variable {S d : ℕ} (x : Fin S → Fin d → ℝ) (upd : Training) (dl : Fin S → ℝ → ℝ)

/-- The limit of a degree-1 average of the program's G-vars (the Gaussian expectation under the limit row map). -/
def hdLimAvgWith (H T : ℕ) (x : Fin S → Fin d → ℝ) (upd : Training) (dl : Fin S → ℝ → ℝ) (f : (Fin (nIns (numbering H S d T)) → ℝ) → ℝ) : ℝ :=
  ∫ ξ, f (GenX.zG (pMat (numbering H S d T) (attnSpecWith x upd dl)) (pTr (numbering H S d T) (attnSpecWith x upd dl))
      (fun _ => 1) (pPhi (numbering H S d T) (attnSpecWith x upd dl)) (nIns (numbering H S d T))
      (GenX.thetaStarG (pMat (numbering H S d T) (attnSpecWith x upd dl)) (pTr (numbering H S d T) (attnSpecWith x upd dl))
        (fun _ => 1) (pPhi (numbering H S d T) (attnSpecWith x upd dl)) (pPsi (numbering H S d T) (attnSpecWith x upd dl))
        (nIns (numbering H S d T)) (nIns (numbering H S d T))) ξ) ∂(stdPi (nIns (numbering H S d T)))

/-- The limit moment hosted at instruction b. -/
def hdMomStarWith (H T : ℕ) (x : Fin S → Fin d → ℝ) (upd : Training) (dl : Fin S → ℝ → ℝ) (b : ℕ) : ℝ :=
  GenX.momStar (pMat (numbering H S d T) (attnSpecWith x upd dl)) (pTr (numbering H S d T) (attnSpecWith x upd dl))
    (fun _ => 1) (pPhi (numbering H S d T) (attnSpecWith x upd dl)) (pPsi (numbering H S d T) (attnSpecWith x upd dl))
    (nIns (numbering H S d T)) b

variable {H T : ℕ} {x upd dl}

/-- **The multi-head program with a trained embedding converges.** -/
theorem heads_limitWith (hl : ∀ p, Lip (dl p)) :
    (∀ (f : (Fin (nIns (numbering H S d T)) → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n {Ws | ε ≤ |(∑ i, f (pG (numbering H S d T)
          (attnSpecWith x upd dl) Ws i)) / n - hdLimAvgWith H T x upd dl f|}) atTop (𝓝 0)) ∧
    (∀ b ≤ nIns (numbering H S d T), ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n {Ws | ε ≤ |GenX.momF (pPsi (numbering H S d T)
          (attnSpecWith x upd dl)) (pG (numbering H S d T) (attnSpecWith x upd dl) Ws) b - hdMomStarWith H T x upd dl b|})
        atTop (𝓝 0)) :=
  linprog_limit (N := numbering H S d T) (attnSpecWith x upd dl) (attn_regularWith hl x)

lemma heads_mom_cvpWith (hl : ∀ p, Lip (dl p)) {b : ℕ} (hb : b ≤ nIns (numbering H S d T)) :
    CvP (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n)
      (fun n Ws => GenX.momF (pPsi (numbering H S d T) (attnSpecWith x upd dl))
        (pG (numbering H S d T) (attnSpecWith x upd dl) Ws) b)
      (hdMomStarWith H T x upd dl b) :=
  fun ε hε => (heads_limitWith hl).2 b hb ε hε

lemma idx_le (a : Tag H S d T) : (numbering H S d T).idx a ≤ nIns (numbering H S d T) :=
  (numbering H S d T).lt_card a |>.le

/-! ### The executed network converges -/

theorem heads_exec_out_limitWith (hl : ∀ p, Lip (dl p)) (t : Fin (T + 1)) (p : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n)
      (fun n Ws => nF (exStWith x upd dl Ws t.val) x p)
      (hdMomStarWith H T x upd dl ((numbering H S d T).idx (Tag.fm t p))) := by
  refine (heads_mom_cvpWith hl (idx_le _)).congr fun n Ws => ?_
  exact (exec_outWith t p).symm

theorem heads_exec_score_limitWith (hl : ∀ p, Lip (dl p)) (hd : Fin H) (t : Fin (T + 1)) (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n)
      (fun n Ws => nSc hd (exStWith x upd dl Ws t.val) x p q)
      (hdMomStarWith H T x upd dl ((numbering H S d T).idx (Tag.sc hd t p q))) := by
  refine (heads_mom_cvpWith hl (idx_le _)).congr fun n Ws => ?_
  exact (exec_scoreWith hd t p q).symm

theorem heads_exec_dP_limitWith (hl : ∀ p, Lip (dl p)) (hd : Fin H) (t : Fin (T + 1)) (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n)
      (fun n Ws => bPm dl hd (exStWith x upd dl Ws t.val) x p q)
      (hdMomStarWith H T x upd dl ((numbering H S d T).idx (Tag.dp hd t p q))) := by
  refine (heads_mom_cvpWith hl (idx_le _)).congr fun n Ws => ?_
  exact (exec_dPWith hd t p q).symm

theorem heads_exec_weights_limitWith (hl : ∀ p, Lip (dl p)) (hd : Fin H) (t : Fin (T + 1)) (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n)
      (fun n Ws => nP hd (exStWith x upd dl Ws t.val) x p q)
      (Ops.causalSoftmaxRow p (fun j => hdMomStarWith H T x upd dl ((numbering H S d T).idx (Tag.sc hd t p j))) q) := by
  have h := GenX.cvp_comp_vec (M := nMat (numbering H S d T) (4 * H)) (a := S)
    (m := fun n Ws j => GenX.momF (pPsi (numbering H S d T) (attnSpecWith x upd dl))
      (pG (numbering H S d T) (attnSpecWith x upd dl) Ws) ((numbering H S d T).idx (Tag.sc hd t p j)))
    (m0 := fun j => hdMomStarWith H T x upd dl ((numbering H S d T).idx (Tag.sc hd t p j)))
    (fun j => heads_mom_cvpWith hl (idx_le _)) (c := fun s => Ops.causalSoftmaxRow p s q)
    (softmaxRow_continuous p q).continuousAt
  refine h.congr fun n Ws => ?_
  exact (exec_attnWith hd t p q).symm

/-- The Gram moment of the TRAINED embedding outputs at steps r < t converges. -/
theorem heads_exec_gram_limitWith (hl : ∀ p, Lip (dl p)) (t r : Fin (T + 1)) (hr : r.val < t.val) (p' p : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n)
      (fun n Ws => (∑ i, nH (exStWith x upd dl Ws r.val) x p' i * nH (exStWith x upd dl Ws t.val) x p i) / n)
      (hdMomStarWith H T x upd dl ((numbering H S d T).idx (Tag.gh t r p' p))) := by
  refine (heads_mom_cvpWith hl (idx_le _)).congr fun n Ws => ?_
  exact (exec_ghWith t r hr p' p).symm

abbrev hdLimAvg (H T : ℕ) (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) :=
  hdLimAvgWith H T x (Training.uniform (.sgd η)) dl

abbrev hdMomStar (H T : ℕ) (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) :=
  hdMomStarWith H T x (Training.uniform (.sgd η)) dl

variable {η : ℝ}

/-- **The multi-head program with a trained embedding converges.** -/
theorem heads_limit (hl : ∀ p, Lip (dl p)) :
    (∀ (f : (Fin (nIns (numbering H S d T)) → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n {Ws | ε ≤ |(∑ i, f (pG (numbering H S d T)
          (attnSpec x η dl) Ws i)) / n - hdLimAvg H T x η dl f|}) atTop (𝓝 0)) ∧
    (∀ b ≤ nIns (numbering H S d T), ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n {Ws | ε ≤ |GenX.momF (pPsi (numbering H S d T)
          (attnSpec x η dl)) (pG (numbering H S d T) (attnSpec x η dl) Ws) b - hdMomStar H T x η dl b|})
        atTop (𝓝 0)) :=
  heads_limitWith hl

lemma heads_mom_cvp (hl : ∀ p, Lip (dl p)) {b : ℕ} (hb : b ≤ nIns (numbering H S d T)) :
    CvP (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n)
      (fun n Ws => GenX.momF (pPsi (numbering H S d T) (attnSpec x η dl))
        (pG (numbering H S d T) (attnSpec x η dl) Ws) b)
      (hdMomStar H T x η dl b) :=
  fun ε hε => (heads_limit hl).2 b hb ε hε


/-! ### The executed network converges -/

theorem heads_exec_out_limit (hl : ∀ p, Lip (dl p)) (t : Fin (T + 1)) (p : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n)
      (fun n Ws => nF (exSt x η dl Ws t.val) x p)
      (hdMomStar H T x η dl ((numbering H S d T).idx (Tag.fm t p))) :=
  heads_exec_out_limitWith hl t p

theorem heads_exec_score_limit (hl : ∀ p, Lip (dl p)) (hd : Fin H) (t : Fin (T + 1)) (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n)
      (fun n Ws => nSc hd (exSt x η dl Ws t.val) x p q)
      (hdMomStar H T x η dl ((numbering H S d T).idx (Tag.sc hd t p q))) :=
  heads_exec_score_limitWith hl hd t p q

theorem heads_exec_dP_limit (hl : ∀ p, Lip (dl p)) (hd : Fin H) (t : Fin (T + 1)) (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n)
      (fun n Ws => bPm dl hd (exSt x η dl Ws t.val) x p q)
      (hdMomStar H T x η dl ((numbering H S d T).idx (Tag.dp hd t p q))) :=
  heads_exec_dP_limitWith hl hd t p q

theorem heads_exec_weights_limit (hl : ∀ p, Lip (dl p)) (hd : Fin H) (t : Fin (T + 1)) (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n)
      (fun n Ws => nP hd (exSt x η dl Ws t.val) x p q)
      (Ops.causalSoftmaxRow p (fun j => hdMomStar H T x η dl ((numbering H S d T).idx (Tag.sc hd t p j))) q) :=
  heads_exec_weights_limitWith hl hd t p q

/-- The Gram moment of the TRAINED embedding outputs at steps r < t converges. -/
theorem heads_exec_gram_limit (hl : ∀ p, Lip (dl p)) (t r : Fin (T + 1)) (hr : r.val < t.val) (p' p : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n)
      (fun n Ws => (∑ i, nH (exSt x η dl Ws r.val) x p' i * nH (exSt x η dl Ws t.val) x p i) / n)
      (hdMomStar H T x η dl ((numbering H S d T).idx (Tag.gh t r p' p))) :=
  heads_exec_gram_limitWith hl t r hr p' p

/-! ### Initialisation -/

/-- The limit score of block 0 of head hd is 0 (W_Q^hd and W_K^hd independent: the score moment is odd under
    W_Q^hd ↦ −W_Q^hd). -/
theorem hdMomStar_sc_zero (hl : ∀ p, Lip (dl p)) (hd : Fin H) (p q : Fin S) :
    hdMomStar H T x η dl ((numbering H S d T).idx (Tag.sc hd (t0 T) p q)) = 0 := by
  refine cvp_zero_of_odd (heads_mom_cvp hl (idx_le _))
    (fun n => flipE (nMat (numbering H S d T) (4 * H)) n (wQh H S d T hd))
    (fun n => flipE_measurePreserving _ _ _) fun n Ws => ?_
  simp only [flipE_apply]
  have h1 : GenX.momF (pPsi (numbering H S d T) (attnSpec x η dl))
      (pG (numbering H S d T) (attnSpec x η dl) Ws) ((numbering H S d T).idx (Tag.sc hd (t0 T) p q))
      = mtA x η dl Ws (Tag.sc hd (t0 T) p q) := rfl
  have h2 : GenX.momF (pPsi (numbering H S d T) (attnSpec x η dl))
      (pG (numbering H S d T) (attnSpec x η dl) (flipW (wQh H S d T hd) Ws))
        ((numbering H S d T).idx (Tag.sc hd (t0 T) p q))
      = mtA x η dl (flipW (wQh H S d T hd) Ws) (Tag.sc hd (t0 T) p q) := rfl
  rw [h1, h2]
  exact score_odd x η dl Ws hd p q

/-- At initialisation the executed scores of every head tend to 0. -/
theorem heads_init_scores (hl : ∀ p, Lip (dl p)) (hd : Fin H) (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n)
      (fun n Ws => nSc hd (exSt x η dl Ws 0) x p q) 0 := by
  have := heads_exec_score_limit hl hd (t0 T) p q (x := x) (η := η)
  rwa [hdMomStar_sc_zero hl hd p q] at this

/-- **At initialisation the limit attention of every head is uniform over the causal window**: the executed attention
    weights tend to 1/(p+1) on the keys q ≤ p and are 0 on the masked ones. -/
theorem heads_init_uniform (hl : ∀ p, Lip (dl p)) (hd : Fin H) (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering H S d T) (4 * H)) n)
      (fun n Ws => nP hd (exSt x η dl Ws 0) x p q)
      (if q ≤ p then 1 / (((p : ℕ) : ℝ) + 1) else 0) := by
  have h := heads_exec_weights_limit hl hd (t0 T) p q (x := x) (η := η)
  have hz : (fun j => hdMomStar H T x η dl ((numbering H S d T).idx (Tag.sc hd (t0 T) p j))) = fun _ => (0 : ℝ) :=
    funext fun j => hdMomStar_sc_zero hl hd p j
  rw [hz, causalSoftmaxRow_const] at h
  exact h

end TensorEngine.Programs.Heads
