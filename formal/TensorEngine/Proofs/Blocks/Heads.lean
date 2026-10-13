/- Multi-head causal attention with FIXED head_dim and H = m heads (and grouped-query attention with a fixed
   group size) at init, as a block program: one block = one head (one group of g heads sharing a key / value
   head). The embedding, query, key, value and output matrices are dense matrices of the model width
   n = m g dh (the key and value matrices are rectangular, dh / (g dh) = 1/g), the per-head softmax acts per
   block. The theorem is `block_master_free` for this spec: every per-head statistic converges as m → ∞ at fixed
   head_dim. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Blocks.Attention

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

/-- Entry (t, c) of an array of block rows, 0 outside. -/
def rdc {D k : ℕ} (u : Fin k → Fin D → ℝ) (t c : ℕ) : ℝ :=
  if h : t < k then (if h' : c < D then u ⟨t, h⟩ ⟨c, h'⟩ else 0) else 0

lemma plx_rdc (D k t c : ℕ) : PLx (fun v : Fin (k + k * D) → ℝ => rdc (viewB v) t c) := by
  unfold rdc
  by_cases h : t < k
  · by_cases h' : c < D
    · simp only [dif_pos h, dif_pos h']
      exact PLx.coord (Fin.natAdd k (finProdFinEquiv (⟨t, h⟩, ⟨c, h'⟩)))
    · simp only [dif_pos h, dif_neg h']
      exact PLx.const 0
  · simp only [dif_neg h]
    exact PLx.const 0

/-- The attention input of the output matrix at position p, channel b = c + dh h (head h of the group): head
    h's query block (channels c' + dh h of the query vector of position p) against the key blocks (channels c'
    of the key head), values likewise, with the executed per-head ops. -/
def attnIn {D k : ℕ} (S dh : ℕ) (τ : ℝ) (u : Fin k → Fin D → ℝ) (p b : ℕ) : ℝ :=
  if hp : p < S then
    if hc : b % dh < dh then
      headOut S dh τ (fun p' c' => rdc u (S + p') ((c' : ℕ) + dh * (b / dh)))
        (fun p' c' => rdc u (2 * S + p') c') (fun p' c' => rdc u (3 * S + p') c') ⟨p, hp⟩ ⟨b % dh, hc⟩
    else 0
  else 0

lemma plx_attnIn (D k S dh : ℕ) (τ : ℝ) (p b : ℕ) :
    PLx (fun v : Fin (k + k * D) → ℝ => attnIn S dh τ (viewB v) p b) := by
  unfold attnIn
  by_cases hp : p < S
  · by_cases hc : b % dh < dh
    · simp only [dif_pos hp, dif_pos hc]
      exact plx_headOut τ _ _ _ (fun p' c' => plx_rdc D k _ _) (fun p' c' => plx_rdc D k _ _)
        (fun p' c' => plx_rdc D k _ _) _ _
    · simp only [dif_pos hp, dif_neg hc]
      exact PLx.const 0
  · simp only [dif_neg hp]
    exact PLx.const 0

/-- The matrix of a position's embedding (w = p), the query, key, value and output matrices. -/
def hMat (S : ℕ) (k : ℕ) : Fin (S + 4) :=
  if h : k < S then ⟨k, by omega⟩
  else if k < 2 * S then ⟨S, by omega⟩
  else if k < 3 * S then ⟨S + 1, by omega⟩
  else if k < 4 * S then ⟨S + 2, by omega⟩
  else ⟨S + 3, by omega⟩

/-- Row / column block sizes: the embedding matrices (d_s x 1, d_s = g dh), W_Q: d_s x d_s, W_K and W_V: dh x d_s
    (the key / value heads: ONE per group of g query heads), W_O: d_s x d_s. -/
def hDO (S g dh : ℕ) (w : Fin (S + 4)) : ℕ :=
  if w.val = S + 1 ∨ w.val = S + 2 then dh else g * dh

def hDI (S g dh : ℕ) (w : Fin (S + 4)) : ℕ :=
  if w.val < S then 1 else g * dh

/-- The block program of multi-head (g = 1) / grouped-query (g > 1) causal attention at init: instructions
    0..S-1 the position embeddings (iid N(0, 1) vectors of the stream, one matrix each applied to the constant 1),
    S..2S-1 queries, 2S..3S-1 keys, 3S..4S-1 values (each matrix reused at the S positions), 4S..5S-1 the output
    projection of the per-head attention outputs (instruction 4S + p: position p). -/
def headsSpec (S g dh : ℕ) (τ : ℝ) (hS : 0 < S) (hg : 0 < g) (hdh : 0 < dh) : Spec (g * dh) :=
  Spec.mk' (S + 4) (hDO S g dh) (hDI S g dh) (hMat S) (fun _ => false) (fun _ => 1)
    (fun k _ u b =>
      if k < S then 1
      else if k < 4 * S then rdc u (k % S) b
      else if k < 5 * S then attnIn S dh τ u (k - 4 * S) b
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

lemma headsSpec_blockPL (S g dh : ℕ) (τ : ℝ) (hS : 0 < S) (hg : 0 < g) (hdh : 0 < dh) :
    BlockPL (headsSpec S g dh τ hS hg hdh) := by
  intro k
  refine ⟨fun b => ?_, ⟨0, 0, pl_const 0⟩⟩
  show PLx (fun v : Fin (k + k * (g * dh)) → ℝ =>
    if k < S then (1 : ℝ) else if k < 4 * S then rdc (viewB v) (k % S) b
      else if k < 5 * S then attnIn S dh τ (viewB v) (k - 4 * S) b else 0)
  by_cases h1 : k < S
  · simp only [if_pos h1]
    exact PLx.const 1
  · simp only [if_neg h1]
    by_cases h2 : k < 4 * S
    · simp only [if_pos h2]
      exact plx_rdc _ _ _ _
    · simp only [if_neg h2]
      by_cases h3 : k < 5 * S
      · simp only [if_pos h3]
        exact plx_attnIn _ _ _ _ _ _ _
      · simp only [if_neg h3]
        exact PLx.const 0

lemma headsSpec_momentFree (S g dh : ℕ) (τ : ℝ) (hS : 0 < S) (hg : 0 < g) (hdh : 0 < dh) :
    BlockMomentFree (headsSpec S g dh τ hS hg hdh) := by
  intro k m m' u b
  rfl

end TensorEngine.Blocks
