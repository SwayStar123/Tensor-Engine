/- The limits: the attention program converges (`attn_limit`), the executed network's outputs, scores, attention
   weights and backward signals along T SGD steps converge to the limit moments, and at initialisation the limit
   scores are 0 so the limit attention is uniform over the causal window (`attn_init_uniform`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AttentionLimit.Exec5
import TensorEngine.Proofs.AttentionLimit.FormsPl
import TensorEngine.Proofs.AttentionLimit.Init

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.AttnNet

open GenX
open TensorEngine.Limits (PseudoLipschitz)

variable {S d T : ℕ} (x : Fin S → Fin d → ℝ) (upd : Training) (dl : Fin S → ℝ → ℝ)

/-- The limit of a degree-1 average of the program's G-vars (the Gaussian expectation under the limit row map). -/
def attnLimAvgWith (f : (Fin (nIns (numbering S d T)) → ℝ) → ℝ) : ℝ :=
  ∫ ξ, f (GenX.zG (pMat (numbering S d T) (attnSpecWith x upd dl)) (pTr (numbering S d T) (attnSpecWith x upd dl)) (fun _ => 1)
      (pPhi (numbering S d T) (attnSpecWith x upd dl)) (nIns (numbering S d T))
      (GenX.thetaStarG (pMat (numbering S d T) (attnSpecWith x upd dl)) (pTr (numbering S d T) (attnSpecWith x upd dl))
        (fun _ => 1) (pPhi (numbering S d T) (attnSpecWith x upd dl)) (pPsi (numbering S d T) (attnSpecWith x upd dl))
        (nIns (numbering S d T)) (nIns (numbering S d T))) ξ) ∂(stdPi (nIns (numbering S d T)))

/-- The limit moment hosted at instruction b. -/
def attnMomStarWith {S d : ℕ} (T : ℕ) (x : Fin S → Fin d → ℝ) (upd : Training) (dl : Fin S → ℝ → ℝ) (b : ℕ) : ℝ :=
  GenX.momStar (pMat (numbering S d T) (attnSpecWith x upd dl)) (pTr (numbering S d T) (attnSpecWith x upd dl)) (fun _ => 1)
    (pPhi (numbering S d T) (attnSpecWith x upd dl)) (pPsi (numbering S d T) (attnSpecWith x upd dl))
    (nIns (numbering S d T)) b

variable {x upd dl}

/-- **The attention program converges.** -/
theorem attn_limitWith (hl : ∀ p, Lip (dl p)) :
    (∀ (f : (Fin (nIns (numbering S d T)) → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (nMat (numbering S d T) 4) n {Ws | ε ≤ |(∑ i, f (pG (numbering S d T)
          (attnSpecWith x upd dl) Ws i)) / n - attnLimAvgWith x upd dl f|}) atTop (𝓝 0)) ∧
    (∀ b ≤ nIns (numbering S d T), ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (nMat (numbering S d T) 4) n {Ws | ε ≤ |momF (pPsi (numbering S d T)
          (attnSpecWith x upd dl)) (pG (numbering S d T) (attnSpecWith x upd dl) Ws) b - attnMomStarWith T x upd dl b|})
        atTop (𝓝 0)) :=
  linprog_limit (N := numbering S d T) (attnSpecWith x upd dl) (attn_regularWith hl x)

lemma attn_mom_cvpWith (hl : ∀ p, Lip (dl p)) {b : ℕ} (hb : b ≤ nIns (numbering S d T)) :
    CvP (fun n => matsLaw (nMat (numbering S d T) 4) n)
      (fun n Ws => momF (pPsi (numbering S d T) (attnSpecWith x upd dl)) (pG (numbering S d T) (attnSpecWith x upd dl) Ws) b)
      (attnMomStarWith T x upd dl b) :=
  fun ε hε => (attn_limitWith hl).2 b hb ε hε

lemma idx_le (a : Tag S d T) : (numbering S d T).idx a ≤ nIns (numbering S d T) := (numbering S d T).lt_card a |>.le

/-! ### The executed network converges -/

theorem attn_exec_out_limitWith (hl : ∀ p, Lip (dl p)) (t : Fin (T + 1)) (p : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering S d T) 4) n)
      (fun n Ws => nF (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p)
      (attnMomStarWith T x upd dl ((numbering S d T).idx (Tag.fm t p))) := by
  refine (attn_mom_cvpWith hl (idx_le _)).congr fun n Ws => ?_
  exact (exec_outWith t p).symm

theorem attn_exec_score_limitWith (hl : ∀ p, Lip (dl p)) (t : Fin (T + 1)) (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering S d T) 4) n)
      (fun n Ws => nSc (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p q)
      (attnMomStarWith T x upd dl ((numbering S d T).idx (Tag.sc t p q))) := by
  refine (attn_mom_cvpWith hl (idx_le _)).congr fun n Ws => ?_
  exact (exec_scoreWith t p q).symm

theorem attn_exec_dP_limitWith (hl : ∀ p, Lip (dl p)) (t : Fin (T + 1)) (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering S d T) 4) n)
      (fun n Ws => bPm dl (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p q)
      (attnMomStarWith T x upd dl ((numbering S d T).idx (Tag.dp t p q))) := by
  refine (attn_mom_cvpWith hl (idx_le _)).congr fun n Ws => ?_
  exact (bwd_Pm (inv_allWith t) p q).symm

lemma softmaxRow_continuous (p q : Fin S) : Continuous fun s : Fin S → ℝ => Ops.causalSoftmaxRow p s q := by
  refine (LipschitzWith.of_dist_le_mul (K := 2) fun u u' => ?_).continuous
  rw [Real.dist_eq, dist_eq_norm]
  exact softmaxRow_lip p q u' u

theorem attn_exec_weights_limitWith (hl : ∀ p, Lip (dl p)) (t : Fin (T + 1)) (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering S d T) 4) n)
      (fun n Ws => nP (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p q)
      (Ops.causalSoftmaxRow p (fun j => attnMomStarWith T x upd dl ((numbering S d T).idx (Tag.sc t p j))) q) := by
  have h := GenX.cvp_comp_vec (M := nMat (numbering S d T) 4) (a := S)
    (m := fun n Ws j => momF (pPsi (numbering S d T) (attnSpecWith x upd dl))
      (pG (numbering S d T) (attnSpecWith x upd dl) Ws) ((numbering S d T).idx (Tag.sc t p j)))
    (m0 := fun j => attnMomStarWith T x upd dl ((numbering S d T).idx (Tag.sc t p j)))
    (fun j => attn_mom_cvpWith hl (idx_le _)) (c := fun s => Ops.causalSoftmaxRow p s q)
    (softmaxRow_continuous p q).continuousAt
  refine h.congr fun n Ws => ?_
  exact (exec_attnWith t p q).symm

abbrev attnLimAvg (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) := attnLimAvgWith (T := T) x (Training.uniform (.sgd η)) dl
abbrev attnMomStar (T : ℕ) (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) :=
  attnMomStarWith T x (Training.uniform (.sgd η)) dl

variable {η : ℝ}

/-- **The attention program converges.** -/
theorem attn_limit (hl : ∀ p, Lip (dl p)) :
    (∀ (f : (Fin (nIns (numbering S d T)) → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (nMat (numbering S d T) 4) n {Ws | ε ≤ |(∑ i, f (pG (numbering S d T)
          (attnSpec x η dl) Ws i)) / n - attnLimAvg x η dl f|}) atTop (𝓝 0)) ∧
    (∀ b ≤ nIns (numbering S d T), ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (nMat (numbering S d T) 4) n {Ws | ε ≤ |momF (pPsi (numbering S d T)
          (attnSpec x η dl)) (pG (numbering S d T) (attnSpec x η dl) Ws) b - attnMomStar T x η dl b|})
        atTop (𝓝 0)) :=
  attn_limitWith hl

lemma attn_mom_cvp (hl : ∀ p, Lip (dl p)) {b : ℕ} (hb : b ≤ nIns (numbering S d T)) :
    CvP (fun n => matsLaw (nMat (numbering S d T) 4) n)
      (fun n Ws => momF (pPsi (numbering S d T) (attnSpec x η dl)) (pG (numbering S d T) (attnSpec x η dl) Ws) b)
      (attnMomStar T x η dl b) :=
  fun ε hε => (attn_limit hl).2 b hb ε hε


/-! ### The executed network converges -/

theorem attn_exec_out_limit (hl : ∀ p, Lip (dl p)) (t : Fin (T + 1)) (p : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering S d T) 4) n)
      (fun n Ws => nF (exSt x η dl Ws t.val) (Htok x η dl Ws) p)
      (attnMomStar T x η dl ((numbering S d T).idx (Tag.fm t p))) :=
  attn_exec_out_limitWith hl t p

theorem attn_exec_score_limit (hl : ∀ p, Lip (dl p)) (t : Fin (T + 1)) (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering S d T) 4) n)
      (fun n Ws => nSc (exSt x η dl Ws t.val) (Htok x η dl Ws) p q)
      (attnMomStar T x η dl ((numbering S d T).idx (Tag.sc t p q))) :=
  attn_exec_score_limitWith hl t p q

theorem attn_exec_dP_limit (hl : ∀ p, Lip (dl p)) (t : Fin (T + 1)) (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering S d T) 4) n)
      (fun n Ws => bPm dl (exSt x η dl Ws t.val) (Htok x η dl Ws) p q)
      (attnMomStar T x η dl ((numbering S d T).idx (Tag.dp t p q))) :=
  attn_exec_dP_limitWith hl t p q

theorem attn_exec_weights_limit (hl : ∀ p, Lip (dl p)) (t : Fin (T + 1)) (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering S d T) 4) n)
      (fun n Ws => nP (exSt x η dl Ws t.val) (Htok x η dl Ws) p q)
      (Ops.causalSoftmaxRow p (fun j => attnMomStar T x η dl ((numbering S d T).idx (Tag.sc t p j))) q) :=
  attn_exec_weights_limitWith hl t p q

/-! ### Initialisation -/

/-- The limit score of block 0 is 0 (W_Q and W_K independent: the score moment is odd under W_Q ↦ −W_Q). -/
theorem attnMomStar_sc_zero (hl : ∀ p, Lip (dl p)) (p q : Fin S) :
    attnMomStar T x η dl ((numbering S d T).idx (Tag.sc (t0 T) p q)) = 0 := by
  refine cvp_zero_of_odd (attn_mom_cvp hl (idx_le _)) (fun n => flipE (nMat (numbering S d T) 4) n (wQ S d T))
    (fun n => flipE_measurePreserving _ _ _) fun n Ws => ?_
  simp only [flipE_apply]
  exact score_odd x η dl Ws p q

/-- At initialisation the executed scores tend to 0. -/
theorem attn_init_scores (hl : ∀ p, Lip (dl p)) (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering S d T) 4) n)
      (fun n Ws => nSc (exSt x η dl Ws 0) (Htok x η dl Ws) p q) 0 := by
  have := attn_exec_score_limit hl (t0 T) p q (x := x) (η := η)
  rwa [attnMomStar_sc_zero hl p q] at this

/-- **At initialisation the limit attention is uniform over the causal window**: the executed attention weights
    tend to 1/(p+1) on the keys q ≤ p and are 0 on the masked ones. -/
theorem attn_init_uniform (hl : ∀ p, Lip (dl p)) (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering S d T) 4) n)
      (fun n Ws => nP (exSt x η dl Ws 0) (Htok x η dl Ws) p q)
      (if q ≤ p then 1 / (((p : ℕ) : ℝ) + 1) else 0) := by
  have h := attn_exec_weights_limit hl (t0 T) p q (x := x) (η := η)
  have hz : (fun j => attnMomStar T x η dl ((numbering S d T).idx (Tag.sc (t0 T) p j))) = fun _ => (0 : ℝ) :=
    funext fun j => attnMomStar_sc_zero hl p j
  rw [hz, causalSoftmaxRow_const] at h
  exact h

end TensorEngine.Programs.AttnNet
