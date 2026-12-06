/- One-hot inputs: the embedding layer is a linear map whose input is a one-hot vector (a column lookup), the engine's
   `param_geometry` "ℓ1" input layer. For one-hot inputs x_p = e_(tok p) the executed embedding output is the column of
   the token, the embedding column of a token moves by the sum over the positions holding it of the scaled backward
   vectors at those positions, and the columns of tokens that do not occur do not move. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionHeads.Exec2

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads

open Programs.AttnNet (Gx)

open GenX
open Programs.AttnNet (nMat)

variable {H S d T : ℕ} {n : ℕ}

/-- One-hot inputs: x_p = e_(tok p). -/
def oneHotX (tok : Fin S → Fin d) : Fin S → Fin d → ℝ := fun p c => if tok p = c then 1 else 0

/-- The executed embedding of a one-hot input is the column lookup. -/
lemma nH_oneHot (W : NW H d n) (tok : Fin S → Fin d) (p : Fin S) (i : Fin n) :
    nH W (oneHotX tok) p i = W.E i (tok p) := by
  rw [nH_apply]
  simp [oneHotX]

/-- The Gram matrix of one-hot inputs: 1 iff the two positions hold the same token. -/
lemma gx_oneHot (tok : Fin S → Fin d) (p p' : Fin S) :
    Gx (oneHotX tok) p p' = if tok p = tok p' then 1 else 0 := by
  unfold Gx oneHotX
  by_cases h : tok p = tok p'
  · simp [h]
  · rw [if_neg h]
    refine Finset.sum_eq_zero fun c _ => ?_
    by_cases hc : tok p = c
    · have : ¬ tok p' = c := fun h' => h (hc.trans h'.symm)
      simp [hc, this]
    · simp [hc]

/-- The trained embedding column of a token: its initial value minus η times the sum, over the positions holding the
    token and over the steps, of the scaled backward vectors at the embedding output. -/
lemma inv_E_oneHot {x : Fin S → Fin d → ℝ} {η : ℝ} {dl : Fin S → ℝ → ℝ} {Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ}
    {t : Fin (T + 1)} (tok : Fin S → Fin d) (hx : x = oneHotX tok) (hI : Inv x η dl Ws t) (i : Fin n) (c : Fin d) :
    (exSt x η dl Ws t.val).E i c = rwA x η dl Ws i ((numbering H S d T).idx (Tag.emb c))
      - η * ∑ r : Fin t.val, ∑ p' ∈ univ.filter (fun p' => tok p' = c),
          evAWith x (Training.uniform (.sgd η)) dl Ws ((sdAWith x (Training.uniform (.sgd η)) dl Ws (stp t r)).gH p') i := by
  rw [hI.1 i c]
  simp only [Training.uniform, LinearFilter.base_sgd, LinearFilter.weight_sgd, one_mul]
  rw [← Finset.mul_sum, neg_mul, ← sub_eq_add_neg]
  congr 2
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [Finset.sum_filter]
  refine Finset.sum_congr rfl fun p' _ => ?_
  subst hx
  by_cases h : tok p' = c <;> simp [oneHotX, h]

/-- The embedding column of a token that does not occur never moves. -/
lemma E_unseen {x : Fin S → Fin d → ℝ} {η : ℝ} {dl : Fin S → ℝ → ℝ} {Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ}
    {t : Fin (T + 1)} (tok : Fin S → Fin d) (hx : x = oneHotX tok) (hI : Inv x η dl Ws t) (i : Fin n) (c : Fin d)
    (hc : ∀ p, tok p ≠ c) :
    (exSt x η dl Ws t.val).E i c = rwA x η dl Ws i ((numbering H S d T).idx (Tag.emb c)) := by
  rw [inv_E_oneHot tok hx hI i c]
  have : univ.filter (fun p' : Fin S => tok p' = c) = ∅ := by
    ext p'
    simp [hc p']
  simp [this]

end TensorEngine.Programs.Heads
