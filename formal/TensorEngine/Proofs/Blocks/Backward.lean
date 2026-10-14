/- The backward pass of one attention head with the executed backward ops (`Ops.attendBackP`, `Ops.causalSoftmaxBack`,
   `Ops.contractBackA/B`, `Ops.attendBackV`) is pseudo-Lipschitz in the block coordinates of (queries, keys, values,
   incoming gradient): the per-head backward is a block nonlinearity, so the transposed uses of the projection
   matrices (the Ż terms) are covered by the block master theorem. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.Heads
import TensorEngine.OpsReal.Attention

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

variable (S dh : ℕ) (τ : ℝ)

/-- Gradient at the scores of one head: softmax backward of the weights' gradient `attendBackP`. -/
def headDS (q kk vv go : Fin S → Fin dh → ℝ) : Fin S → Fin S → ℝ :=
  Ops.causalSoftmaxBack (Ops.contract τ q kk) (Ops.attendBackP go vv)

/-- Gradient at the queries of one head. -/
def headDQ (q kk vv go : Fin S → Fin dh → ℝ) : Fin S → Fin dh → ℝ :=
  Ops.contractBackA τ (headDS S dh τ q kk vv go) kk

/-- Gradient at the keys of one head. -/
def headDK (q kk vv go : Fin S → Fin dh → ℝ) : Fin S → Fin dh → ℝ :=
  Ops.contractBackB τ (headDS S dh τ q kk vv go) q

/-- Gradient at the values of one head. -/
def headDV (q kk vv go : Fin S → Fin dh → ℝ) : Fin S → Fin dh → ℝ :=
  Ops.attendBackV (Ops.causalSoftmax (Ops.contract τ q kk)) go

variable {S dh τ}

lemma headDS_eq (q kk vv go : Fin S → Fin dh → ℝ) (p j : Fin S) :
    headDS S dh τ q kk vv go p j
      = Ops.causalSoftmaxRow p (fun k' => (∑ c', q p c' * kk k' c') * τ) j
        * ((∑ c, go p c * vv j c) - ∑ i, (∑ c, go p c * vv i c)
            * Ops.causalSoftmaxRow p (fun k' => (∑ c', q p c' * kk k' c') * τ) i) := by
  unfold headDS
  simp only [Ops.causalSoftmaxBack]
  rw [Ops.causalSoftmaxBackRow_apply]
  have h : Ops.contract τ q kk p = fun k' => (∑ c', q p c' * kk k' c') * τ :=
    funext fun k' => Ops.contract_apply _ _ _ _ _
  rw [h]
  simp only [Ops.attendBackP_apply]

variable {N : ℕ}

lemma plx_softmaxScores (Q K : (Fin N → ℝ) → Fin S → Fin dh → ℝ) (hQ : ∀ p c, PLx (fun v => Q v p c))
    (hK : ∀ p c, PLx (fun v => K v p c)) (p k : Fin S) :
    PLx (fun v => Ops.causalSoftmaxRow p (fun k' => (∑ c', Q v p c' * K v k' c') * τ) k) := by
  have hs : ∀ k' : Fin S, PLx (fun v => (∑ c', Q v p c' * K v k' c') * τ) := fun k' =>
    PLx.mul_const (PLx.sum _ fun c' _ => (hQ p c').mul (hK k' c')) τ
  refine PLx.comp_lip (g := fun s : Fin S → ℝ => Ops.causalSoftmaxRow p s k)
    (s := fun k' v => (∑ c', Q v p c' * K v k' c') * τ) 2 ?_ hs
  intro u u'
  exact AttnNet.softmaxRow_lip p k u' u

lemma plx_headDS (Q K V GO : (Fin N → ℝ) → Fin S → Fin dh → ℝ) (hQ : ∀ p c, PLx (fun v => Q v p c))
    (hK : ∀ p c, PLx (fun v => K v p c)) (hV : ∀ p c, PLx (fun v => V v p c))
    (hG : ∀ p c, PLx (fun v => GO v p c)) (p j : Fin S) :
    PLx (fun v => headDS S dh τ (Q v) (K v) (V v) (GO v) p j) := by
  simp_rw [headDS_eq]
  have hdP : ∀ i, PLx (fun v => ∑ c, GO v p c * V v i c) := fun i =>
    PLx.sum _ fun c _ => (hG p c).mul (hV i c)
  refine (plx_softmaxScores (τ := τ) Q K hQ hK p j).mul ?_
  have hsum := PLx.const_mul (-1) (PLx.sum (Finset.univ : Finset (Fin S)) fun i _ =>
    (hdP i).mul (plx_softmaxScores (τ := τ) Q K hQ hK p i))
  have e : (fun v : Fin N → ℝ => (∑ c, GO v p c * V v j c) - ∑ i, (∑ c, GO v p c * V v i c)
      * Ops.causalSoftmaxRow p (fun k' => (∑ c', Q v p c' * K v k' c') * τ) i)
      = fun v => (∑ c, GO v p c * V v j c) + (-1) * ∑ i, (∑ c, GO v p c * V v i c)
      * Ops.causalSoftmaxRow p (fun k' => (∑ c', Q v p c' * K v k' c') * τ) i := by
    funext v
    ring
  rw [e]
  exact (hdP j).add hsum

lemma plx_headDQ (Q K V GO : (Fin N → ℝ) → Fin S → Fin dh → ℝ) (hQ : ∀ p c, PLx (fun v => Q v p c))
    (hK : ∀ p c, PLx (fun v => K v p c)) (hV : ∀ p c, PLx (fun v => V v p c))
    (hG : ∀ p c, PLx (fun v => GO v p c)) (p : Fin S) (c : Fin dh) :
    PLx (fun v => headDQ S dh τ (Q v) (K v) (V v) (GO v) p c) := by
  unfold headDQ
  simp only [Ops.contractBackA_apply]
  exact PLx.sum _ fun j _ => (((plx_headDS Q K V GO hQ hK hV hG p j).mul_const τ)).mul (hK j c)

lemma plx_headDK (Q K V GO : (Fin N → ℝ) → Fin S → Fin dh → ℝ) (hQ : ∀ p c, PLx (fun v => Q v p c))
    (hK : ∀ p c, PLx (fun v => K v p c)) (hV : ∀ p c, PLx (fun v => V v p c))
    (hG : ∀ p c, PLx (fun v => GO v p c)) (j : Fin S) (c : Fin dh) :
    PLx (fun v => headDK S dh τ (Q v) (K v) (V v) (GO v) j c) := by
  unfold headDK
  simp only [Ops.contractBackB_apply]
  exact PLx.sum _ fun p _ => (((plx_headDS Q K V GO hQ hK hV hG p j).mul_const τ)).mul (hQ p c)

lemma plx_headDV (Q K V GO : (Fin N → ℝ) → Fin S → Fin dh → ℝ) (hQ : ∀ p c, PLx (fun v => Q v p c))
    (hK : ∀ p c, PLx (fun v => K v p c)) (hG : ∀ p c, PLx (fun v => GO v p c)) (j : Fin S) (c : Fin dh) :
    PLx (fun v => headDV S dh τ (Q v) (K v) (V v) (GO v) j c) := by
  unfold headDV
  simp only [Ops.attendBackV_apply]
  refine PLx.sum _ fun p _ => (hG p c).mul ?_
  have := plx_softmaxScores (τ := τ) Q K hQ hK p j
  convert this using 2
  rename_i v
  have h : Ops.contract τ (Q v) (K v) p = fun k' => (∑ c', Q v p c' * K v k' c') * τ :=
    funext fun k' => Ops.contract_apply _ _ _ _ _
  simp only [Ops.causalSoftmax, h]

/-! ### The forward + backward block program of multi-head / grouped-query attention -/

/-- Inputs of the backward instructions (positions p < S, channel b of the group's g dh channels; head h = b / dh):
    the gradients at the queries (head b / dh), the keys (the sum over the g query heads sharing them) and the
    values, computed per block from the executed forward arrays and the incoming gradient `rdc u (5 S + ·)`. -/
def dqIn {D k : ℕ} (S g dh : ℕ) (τ : ℝ) (u : Fin k → Fin D → ℝ) (p b : ℕ) : ℝ :=
  if hp : p < S then
    if hc : b % dh < dh then
      headDQ S dh τ (fun p' c' => rdc u (S + p') ((c' : ℕ) + dh * (b / dh))) (fun p' c' => rdc u (2 * S + p') c')
        (fun p' c' => rdc u (3 * S + p') c') (fun p' c' => rdc u (5 * S + p') ((c' : ℕ) + dh * (b / dh)))
        ⟨p, hp⟩ ⟨b % dh, hc⟩
    else 0
  else 0

def dkIn {D k : ℕ} (S g dh : ℕ) (τ : ℝ) (u : Fin k → Fin D → ℝ) (p b : ℕ) : ℝ :=
  if hp : p < S then
    if hc : b < dh then
      ∑ h : Fin g, headDK S dh τ (fun p' c' => rdc u (S + p') ((c' : ℕ) + dh * h)) (fun p' c' => rdc u (2 * S + p') c')
        (fun p' c' => rdc u (3 * S + p') c') (fun p' c' => rdc u (5 * S + p') ((c' : ℕ) + dh * h)) ⟨p, hp⟩ ⟨b, hc⟩
    else 0
  else 0

def dvIn {D k : ℕ} (S g dh : ℕ) (τ : ℝ) (u : Fin k → Fin D → ℝ) (p b : ℕ) : ℝ :=
  if hp : p < S then
    if hc : b < dh then
      ∑ h : Fin g, headDV S dh τ (fun p' c' => rdc u (S + p') ((c' : ℕ) + dh * h)) (fun p' c' => rdc u (2 * S + p') c')
        (fun p' c' => rdc u (3 * S + p') c') (fun p' c' => rdc u (5 * S + p') ((c' : ℕ) + dh * h)) ⟨p, hp⟩ ⟨b, hc⟩
    else 0
  else 0

lemma plx_dqIn (D k S g dh : ℕ) (τ : ℝ) (p b : ℕ) :
    PLx (fun v : Fin (k + k * D) → ℝ => dqIn S g dh τ (viewB v) p b) := by
  unfold dqIn
  by_cases hp : p < S
  · by_cases hc : b % dh < dh
    · simp only [dif_pos hp, dif_pos hc]
      exact plx_headDQ (Q := fun v p' c' => rdc (viewB v) (S + p') ((c' : ℕ) + dh * (b / dh)))
        (K := fun v p' c' => rdc (viewB v) (2 * S + p') c') (V := fun v p' c' => rdc (viewB v) (3 * S + p') c')
        (GO := fun v p' c' => rdc (viewB v) (5 * S + p') ((c' : ℕ) + dh * (b / dh)))
        (fun _ _ => plx_rdc D k _ _) (fun _ _ => plx_rdc D k _ _) (fun _ _ => plx_rdc D k _ _)
        (fun _ _ => plx_rdc D k _ _) _ _
    · simp only [dif_pos hp, dif_neg hc]
      exact PLx.const 0
  · simp only [dif_neg hp]
    exact PLx.const 0

lemma plx_dkIn (D k S g dh : ℕ) (τ : ℝ) (p b : ℕ) :
    PLx (fun v : Fin (k + k * D) → ℝ => dkIn S g dh τ (viewB v) p b) := by
  unfold dkIn
  by_cases hp : p < S
  · by_cases hc : b < dh
    · simp only [dif_pos hp, dif_pos hc]
      refine PLx.sum _ fun h _ => ?_
      exact plx_headDK (Q := fun v p' c' => rdc (viewB v) (S + p') ((c' : ℕ) + dh * h))
        (K := fun v p' c' => rdc (viewB v) (2 * S + p') c') (V := fun v p' c' => rdc (viewB v) (3 * S + p') c')
        (GO := fun v p' c' => rdc (viewB v) (5 * S + p') ((c' : ℕ) + dh * h))
        (fun _ _ => plx_rdc D k _ _) (fun _ _ => plx_rdc D k _ _) (fun _ _ => plx_rdc D k _ _)
        (fun _ _ => plx_rdc D k _ _) _ _
    · simp only [dif_pos hp, dif_neg hc]
      exact PLx.const 0
  · simp only [dif_neg hp]
    exact PLx.const 0

lemma plx_dvIn (D k S g dh : ℕ) (τ : ℝ) (p b : ℕ) :
    PLx (fun v : Fin (k + k * D) → ℝ => dvIn S g dh τ (viewB v) p b) := by
  unfold dvIn
  by_cases hp : p < S
  · by_cases hc : b < dh
    · simp only [dif_pos hp, dif_pos hc]
      refine PLx.sum _ fun h _ => ?_
      exact plx_headDV (Q := fun v p' c' => rdc (viewB v) (S + p') ((c' : ℕ) + dh * h))
        (K := fun v p' c' => rdc (viewB v) (2 * S + p') c') (V := fun v p' c' => rdc (viewB v) (3 * S + p') c')
        (GO := fun v p' c' => rdc (viewB v) (5 * S + p') ((c' : ℕ) + dh * h))
        (fun _ _ => plx_rdc D k _ _) (fun _ _ => plx_rdc D k _ _) (fun _ _ => plx_rdc D k _ _) _ _
    · simp only [dif_pos hp, dif_neg hc]
      exact PLx.const 0
  · simp only [dif_neg hp]
    exact PLx.const 0

/-- The matrix of instruction k of the forward + backward program: the forward ones of `headsSpec` up to 5 S - 1,
    then (transposed) W_O at 5 S..6 S - 1, W_Q at 6 S.., W_K at 7 S.., W_V at 8 S... -/
def bMat (S : ℕ) (k : ℕ) : Fin (S + 4) :=
  if k < 4 * S then hMat S k
  else if k < 6 * S then ⟨S + 3, by omega⟩
  else if k < 7 * S then ⟨S, by omega⟩
  else if k < 8 * S then ⟨S + 1, by omega⟩
  else if k < 9 * S then ⟨S + 2, by omega⟩
  else ⟨S + 3, by omega⟩

/-- Forward AND backward pass of multi-head (g = 1) / grouped-query (g > 1) causal attention at init, with the loss
    L = ½ Σ_p ‖y_p‖² (so the gradient at the layer output y_p = W_O o_p is y_p itself): instructions 0 .. 5 S - 1
    as in `headsSpec` (y_p is vector 4 S + p); 5 S + p: W_Oᵀ y_p (the gradient at the head outputs, the SAME
    matrix as the forward one, now transposed: the Ż term); 6 S + p: W_Qᵀ (gradient at the queries), 7 S + p: W_Kᵀ
    (at the keys, summed over the group), 8 S + p: W_Vᵀ (at the values): each the executed backward ops of the head
    on the block (`headDQ`, `headDK`, `headDV`). Vectors 6 S + p, 7 S + p, 8 S + p are the three contributions to
    the gradient at the stream x_p. -/
def backSpec (S g dh : ℕ) (τ : ℝ) (hS : 0 < S) (hg : 0 < g) (hdh : 0 < dh) : Spec (g * dh) :=
  Spec.mk' (S + 4) (hDO S g dh) (hDI S g dh) (bMat S) (fun k => decide (5 * S ≤ k)) (fun _ => 1)
    (fun k _ u b =>
      if k < S then 1
      else if k < 4 * S then rdc u (k % S) b
      else if k < 5 * S then attnIn S dh τ u (k - 4 * S) b
      else if k < 6 * S then rdc u (k - S) b
      else if k < 7 * S then dqIn S g dh τ u (k - 6 * S) b
      else if k < 8 * S then dkIn S g dh τ u (k - 7 * S) b
      else if k < 9 * S then dvIn S g dh τ u (k - 8 * S) b
      else 0)
    (fun _ _ _ => 0) (Nat.mul_pos hg hdh)
    (fun w => by
      unfold hDO
      split_ifs
      · exact Nat.le_mul_of_pos_left dh hg
      · exact le_rfl)
    (fun w => by
      unfold hDI
      split_ifs
      · exact Nat.mul_pos hg hdh
      · exact le_rfl)

lemma backSpec_blockPL (S g dh : ℕ) (τ : ℝ) (hS : 0 < S) (hg : 0 < g) (hdh : 0 < dh) :
    BlockPL (backSpec S g dh τ hS hg hdh) := by
  intro k
  refine ⟨fun b => ?_, ⟨0, 0, pl_const 0⟩⟩
  show PLx (fun v : Fin (k + k * (g * dh)) → ℝ =>
    if k < S then (1 : ℝ) else if k < 4 * S then rdc (viewB v) (k % S) b
      else if k < 5 * S then attnIn S dh τ (viewB v) (k - 4 * S) b
      else if k < 6 * S then rdc (viewB v) (k - S) b
      else if k < 7 * S then dqIn S g dh τ (viewB v) (k - 6 * S) b
      else if k < 8 * S then dkIn S g dh τ (viewB v) (k - 7 * S) b
      else if k < 9 * S then dvIn S g dh τ (viewB v) (k - 8 * S) b else 0)
  by_cases h1 : k < S
  · simp only [if_pos h1]
    exact PLx.const 1
  simp only [if_neg h1]
  by_cases h2 : k < 4 * S
  · simp only [if_pos h2]
    exact plx_rdc _ _ _ _
  simp only [if_neg h2]
  by_cases h3 : k < 5 * S
  · simp only [if_pos h3]
    exact plx_attnIn _ _ _ _ _ _ _
  simp only [if_neg h3]
  by_cases h4 : k < 6 * S
  · simp only [if_pos h4]
    exact plx_rdc _ _ _ _
  simp only [if_neg h4]
  by_cases h5 : k < 7 * S
  · simp only [if_pos h5]
    exact plx_dqIn _ _ _ _ _ _ _ _
  simp only [if_neg h5]
  by_cases h6 : k < 8 * S
  · simp only [if_pos h6]
    exact plx_dkIn _ _ _ _ _ _ _ _
  simp only [if_neg h6]
  by_cases h7 : k < 9 * S
  · simp only [if_pos h7]
    exact plx_dvIn _ _ _ _ _ _ _ _
  simp only [if_neg h7]
  exact PLx.const 0

lemma backSpec_momentFree (S g dh : ℕ) (τ : ℝ) (hS : 0 < S) (hg : 0 < g) (hdh : 0 < dh) :
    BlockMomentFree (backSpec S g dh τ hS hg hdh) := by
  intro k m m' u b
  rfl

end TensorEngine.Blocks
