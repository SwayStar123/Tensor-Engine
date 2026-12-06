/- Multi-head attention at initialisation: the limit scores of every head are 0, so the limit attention is uniform over
   the causal window.

   The score moment of block 0 of head h, ⟨Q^h_0p, K^h_0q⟩_n = (1/n) Σ_i g^(fz 0 h 0 p)_i g^(fz 1 h 0 q)_i, is ODD under
   W_Q^h ↦ −W_Q^h (the G-var of `fz 0 h 0 p` flips sign; that of `fz 1 h 0 q` (W_K^h) and the embedding G-vars, hence the
   input H_0q = h0_q, do not), and the Gaussian law of the matrices is invariant under that flip. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AttentionHeads.Exec2
import TensorEngine.Proofs.AttentionLimit.Init

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Heads

open GenX
open Programs.AttnNet (nMat freshMat gvar_ph flipW flipArr flipE flipE_apply flipE_measurePreserving evG_zero)

variable {H S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) {n : ℕ}

/-- Step 0. -/
abbrev t0 (T : ℕ) : Fin (T + 1) := ⟨0, Nat.succ_pos T⟩

/-- The matrix W_Q^h as an index of the matrix family. -/
def wQh (H S d T : ℕ) (hd : Fin H) : Fin (nMat (numbering H S d T) (4 * H)) :=
  ⟨(wi (0 : Fin 3).castSucc hd).val, by have := (wi (0 : Fin 3).castSucc hd).isLt; unfold nMat; omega⟩

lemma flip_blk_other (Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ) (hd : Fin H)
    (m : Fin (nMat (numbering H S d T) (4 * H))) (hm : m ≠ wQh H S d T hd) :
    blk (flipW (wQh H S d T hd) Ws) m = blk Ws m := by
  funext i j
  simp [blk, flipW, flipArr, hm]

lemma flip_blk_self (Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ) (hd : Fin H) (i j : Fin n) :
    blk (flipW (wQh H S d T hd) Ws) (wQh H S d T hd) i j = - blk Ws (wQh H S d T hd) i j := by
  simp [blk, flipW, flipArr]

/-- The G-var of an embedding column does not use a shared matrix. -/
lemma g_emb (Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ) (c : Fin d) (i : Fin n) :
    rwA x η dl Ws i ((numbering H S d T).idx (Tag.emb c))
      = (∑ j, blk Ws (freshMat (numbering H S d T) (4 * H) ((numbering H S d T).idx (Tag.emb c))) i j)
        * (1 / Real.sqrt n) := by
  have h := gvar_ph (attn_wellOrdered (η := η) (dl := dl) x) (Ws := Ws) (Tag.emb c) rfl i
  simp only [Ops.linear_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  have e1 : (attnSpec x η dl).cst (Tag.emb c) (mtA x η dl Ws) = 1 := by simp [attnSpec, attnSpecWith, attnCst, attnUse]
  have e2 : (attnSpec x η dl).inp (Tag.emb c) (mtA x η dl Ws) = 0 := rfl
  rw [e1, e2]
  simp [evG_zero]

lemma fresh_ne (hd : Fin H) (a : Tag H S d T) :
    freshMat (numbering H S d T) (4 * H) ((numbering H S d T).idx a) ≠ wQh H S d T hd := by
  intro h
  have h1 := congrArg Fin.val h
  have h2 := (wi (0 : Fin 3).castSucc hd).isLt
  simp [freshMat, wQh] at h1
  omega

lemma rw_emb_flip (Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ) (hd : Fin H) (c : Fin d) (i : Fin n) :
    rwA x η dl (flipW (wQh H S d T hd) Ws) i ((numbering H S d T).idx (Tag.emb c))
      = rwA x η dl Ws i ((numbering H S d T).idx (Tag.emb c)) := by
  rw [g_emb x η dl, g_emb x η dl, flip_blk_other _ _ _ (fresh_ne hd _)]

lemma evA_Hf_zero (Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ) (t : Fin (T + 1)) (ht : t.val = 0)
    (p : Fin S) (i : Fin n) :
    evAWith x (Training.uniform (.sgd η)) dl Ws ((sdAWith x (Training.uniform (.sgd η)) dl Ws t).Hf p) i
      = ∑ c, x p c * rwA x η dl Ws i ((numbering H S d T).idx (Tag.emb c)) := by
  haveI : IsEmpty (Fin t.val) := ⟨fun r => by have := r.isLt; omega⟩
  rw [evA_Hf]
  simp [Training.uniform, rwA]

lemma Htk_flip (Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ) (hd : Fin H) (p : Fin S) :
    HtkWith x (Training.uniform (.sgd η)) dl (flipW (wQh H S d T hd) Ws) (t0 T) p = HtkWith x (Training.uniform (.sgd η)) dl Ws (t0 T) p := by
  funext j
  unfold HtkWith
  rw [evA_Hf_zero x η dl _ (t0 T) rfl, evA_Hf_zero x η dl _ (t0 T) rfl]
  simp only [rw_emb_flip x η dl]

lemma rw_fz_flip_Q (Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ) (hd : Fin H) (p : Fin S) (i : Fin n) :
    rwA x η dl (flipW (wQh H S d T hd) Ws) i ((numbering H S d T).idx (Tag.fz 0 hd (t0 T) p))
      = - rwA x η dl Ws i ((numbering H S d T).idx (Tag.fz 0 hd (t0 T) p)) := by
  unfold rwA
  rw [g_fzWith, g_fzWith, Htk_flip]
  have : ∀ j, wsZ (flipW (wQh H S d T hd) Ws) 0 hd i j = - wsZ Ws 0 hd i j := fun j => flip_blk_self Ws hd i j
  simp only [this]
  rw [← neg_mul, ← Finset.sum_neg_distrib]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

lemma rw_fz_flip_K (Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ) (hd : Fin H) (p : Fin S) (i : Fin n) :
    rwA x η dl (flipW (wQh H S d T hd) Ws) i ((numbering H S d T).idx (Tag.fz 1 hd (t0 T) p))
      = rwA x η dl Ws i ((numbering H S d T).idx (Tag.fz 1 hd (t0 T) p)) := by
  unfold rwA
  rw [g_fzWith, g_fzWith, Htk_flip]
  have : wsZ (flipW (wQh H S d T hd) Ws) 1 hd = wsZ Ws 1 hd := by
    unfold wsZ wsMat
    exact flip_blk_other Ws hd _ (by
      intro h
      have h1 := congrArg Fin.val h
      simp [wQh, wi] at h1
      have := hd.pos
      omega)
  rw [this]

lemma evA_Z_zero (Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ) (t : Fin (T + 1)) (ht : t.val = 0)
    (k : Fin 3) (hd : Fin H) (p : Fin S) (i : Fin n) :
    evAWith x (Training.uniform (.sgd η)) dl Ws ((sdAWith x (Training.uniform (.sgd η)) dl Ws t).Z k hd p) i
      = rwA x η dl Ws i ((numbering H S d T).idx (Tag.fz k hd t p)) := by
  haveI : IsEmpty (Fin t.val) := ⟨fun r => by have := r.isLt; omega⟩
  rw [evA_Z]
  simp [Training.uniform, rwA]

/-- The score moment of block 0 of head hd is odd under W_Q^hd ↦ −W_Q^hd. -/
lemma score_odd (Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ) (hd : Fin H) (p q : Fin S) :
    mtA x η dl (flipW (wQh H S d T hd) Ws) (Tag.sc hd (t0 T) p q) = - mtA x η dl Ws (Tag.sc hd (t0 T) p q) := by
  unfold mtA
  rw [m_scWith, m_scWith, ← neg_div, ← Finset.sum_neg_distrib]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [evA_Z_zero x η dl _ (t0 T) rfl, evA_Z_zero x η dl _ (t0 T) rfl, evA_Z_zero x η dl _ (t0 T) rfl,
    evA_Z_zero x η dl _ (t0 T) rfl, rw_fz_flip_Q, rw_fz_flip_K]
  ring

end TensorEngine.Programs.Heads
