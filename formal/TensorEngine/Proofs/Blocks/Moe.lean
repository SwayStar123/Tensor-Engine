/- Mixture of experts as a block program: one block = one expert. A layer with m experts of hidden size df each
   (total hidden m df, a rectangular ratio df / ds against the model width m ds), a scalar router logit per
   expert and a smooth per-expert gate: ĥ_e = gate(r_e) act(u_e) (a nonlinearity on the block (e) of the router
   and hidden vectors), y = W_down ĥ. Dense up / router / down matrices. The theorem is `block_master_free` for
   this spec: the per-expert statistics converge as the number of experts m grows at fixed expert size.
   Not covered: top-k routing and softmax-normalised gates (a global order statistic / a division by a moment). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Blocks.Heads

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

/-- Block sizes: matrices 0 (embedding: ds x 1), 1 (router: 1 x ds), 2 (up: df x ds), 3 (down: ds x df). -/
def moeDO (ds df : ℕ) (w : Fin 4) : ℕ := if w.val = 0 then ds else if w.val = 1 then 1 else if w.val = 2 then df else ds

def moeDI (ds df : ℕ) (w : Fin 4) : ℕ := if w.val = 0 then 1 else if w.val = 3 then df else ds

/-- The matrix of instruction k (0: embedding, 1: router, 2: up, 3: down; later instructions are unused). -/
def moeMat (k : ℕ) : Fin 4 := if h : k < 3 then ⟨k, by omega⟩ else ⟨3, by omega⟩

/-- The expert layer: instruction 0 the token's stream vector x (iid N(0, 1)), 1 the router logits r = R x (one
    channel per expert block), 2 the experts' hidden pre-activations u = W_up x (df channels per expert block),
    3 the output y = W_down (gate(r) act(u)) (the input of instruction 3 is the gated expert hidden). -/
def moeSpec (ds df : ℕ) (act gate : ℝ → ℝ) (hds : 0 < ds) (hdf : 0 < df) : Spec (max ds df) :=
  Spec.mk' 4 (moeDO ds df) (moeDI ds df) moeMat (fun _ => false) (fun _ => 1)
    (fun k _ u b =>
      if k = 0 then 1
      else if k = 1 then rdc u 0 b
      else if k = 2 then rdc u 0 b
      else if k = 3 then gate (rdc u 1 0) * act (rdc u 2 b)
      else 0)
    (fun _ _ _ => 0) (lt_max_of_lt_left hds)
    (fun w => by
      unfold moeDO
      split_ifs
      · exact le_max_left _ _
      · exact le_trans (by norm_num) (le_max_of_le_left hds)
      · exact le_max_right _ _
      · exact le_max_left _ _)
    (fun w => by
      unfold moeDI
      split_ifs
      · exact le_trans (by norm_num) (le_max_of_le_left hds)
      · exact le_max_right _ _
      · exact le_max_left _ _)

lemma plx_lip_coord {N : ℕ} (f : ℝ → ℝ) (C : ℝ) (hC : 0 ≤ C) (hf : ∀ x y, |f x - f y| ≤ C * |x - y|)
    (i : Fin N) : PLx (fun v : Fin N → ℝ => f (v i)) := by
  refine PLx.comp_lip (r := 1) (g := fun u : Fin 1 → ℝ => f (u 0)) (s := fun _ v => v i) C ?_
    (fun _ => PLx.coord i)
  intro u u'
  refine (hf _ _).trans ?_
  have := norm_le_pi_norm (u - u') 0
  simp only [Pi.sub_apply, Real.norm_eq_abs] at this
  exact mul_le_mul_of_nonneg_left this hC

lemma plx_lip_rdc (D k t c : ℕ) (f : ℝ → ℝ) (C : ℝ) (hC : 0 ≤ C) (hf : ∀ x y, |f x - f y| ≤ C * |x - y|) :
    PLx (fun v : Fin (k + k * D) → ℝ => f (rdc (viewB v) t c)) := by
  unfold rdc
  by_cases h : t < k
  · by_cases h' : c < D
    · simp only [dif_pos h, dif_pos h']
      exact plx_lip_coord f C hC hf _
    · simp only [dif_pos h, dif_neg h']
      exact PLx.const _
  · simp only [dif_neg h]
    exact PLx.const _

lemma moeSpec_blockPL (ds df : ℕ) (act gate : ℝ → ℝ) (hds : 0 < ds) (hdf : 0 < df) (Ca Cg : ℝ)
    (hCa : 0 ≤ Ca) (hCg : 0 ≤ Cg) (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|)
    (hg : ∀ x y, |gate x - gate y| ≤ Cg * |x - y|) : BlockPL (moeSpec ds df act gate hds hdf) := by
  intro k
  refine ⟨fun b => ?_, ⟨0, 0, pl_const 0⟩⟩
  show PLx (fun v : Fin (k + k * max ds df) → ℝ =>
    if k = 0 then (1 : ℝ) else if k = 1 then rdc (viewB v) 0 b else if k = 2 then rdc (viewB v) 0 b
      else if k = 3 then gate (rdc (viewB v) 1 0) * act (rdc (viewB v) 2 b) else 0)
  by_cases h0 : k = 0
  · simp only [if_pos h0]
    exact PLx.const 1
  · simp only [if_neg h0]
    by_cases h1 : k = 1
    · simp only [if_pos h1]
      exact plx_rdc _ _ _ _
    · simp only [if_neg h1]
      by_cases h2 : k = 2
      · simp only [if_pos h2]
        exact plx_rdc _ _ _ _
      · simp only [if_neg h2]
        by_cases h3 : k = 3
        · simp only [if_pos h3]
          exact (plx_lip_rdc _ _ _ _ gate Cg hCg hg).mul (plx_lip_rdc _ _ _ _ act Ca hCa ha)
        · simp only [if_neg h3]
          exact PLx.const 0

lemma moeSpec_momentFree (ds df : ℕ) (act gate : ℝ → ℝ) (hds : 0 < ds) (hdf : 0 < df) :
    BlockMomentFree (moeSpec ds df act gate hds hdf) := by
  intro k m m' u b
  rfl

end TensorEngine.Blocks
