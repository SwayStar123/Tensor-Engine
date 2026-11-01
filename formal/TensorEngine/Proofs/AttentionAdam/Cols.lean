/- The executed attention Adam program's columns and events: every G-var is the executed op (`Ops.linear` /
   `Ops.linearT` with multiplier 1/√n) of its matrix on its input read from the full rows and events, and every event
   is its exact average over the rows. -/
import TensorEngine.Proofs.AttentionAdam.Congr
import TensorEngine.Proofs.Programs.General.X.MlpNet

open Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX

variable {S d : ℕ} (c : Cfg S d) (T : ℕ) {n : ℕ} (Ws : Idx (K S d T + 4) n → ℝ)

local notation "Aa" => aA c T Ws
local notation "Zz" => aZ c T Ws

/-- The input of instruction k ≤ K, computed from the stage-k array, is phiRow read from the full rows and events. -/
lemma xin_Xexec {k : ℕ} (hk : k ≤ K S d T) (j : Fin n) :
    GenX.xin (Xexec c) (gvarsT (aMat S d T) (aTr S d) (Xexec c) n k Ws) k j = phiRow c k (Aa j) (Zz j) := by
  have hres := gvarsT_restrict (aMat S d T) (aTr S d) (Xexec c) Ws hk
  have hrow : AgreeAll k (fun i => eg (gvarsT (aMat S d T) (aTr S d) (Xexec c) n k Ws i)) Aa := by
    intro i b hb
    rw [← hres]
    simp only [eg, hb, lt_of_lt_of_le hb hk, ↓reduceDIte]
    rfl
  unfold GenX.xin
  simp only [le_refl, ↓reduceDIte]
  refine phiRow_congr c k (hrow j) fun e he => ?_
  exact congrFun (execZ_congr c e fun l b hb => hrow l b (by omega)) j

/-- G-var k is the executed op of its matrix on its input. -/
lemma aA_col {k : ℕ} (hk : k < K S d T) (i : Fin n) :
    Aa i k = (if aTr S d k then
        Ops.linearT (1 / Real.sqrt n) (blk Ws (aMat S d T k)) (fun j => phiRow c k (Aa j) (Zz j))
      else Ops.linear (1 / Real.sqrt n) (blk Ws (aMat S d T k)) (fun j => phiRow c k (Aa j) (Zz j))) i := by
  show eg (gvarsT (aMat S d T) (aTr S d) (Xexec c) n (K S d T) Ws i) k = _
  simp only [eg, hk, ↓reduceDIte]
  rw [gvarsT_col (aMat S d T) (aTr S d) (Xexec c) Ws hk i,
    funext (xin_Xexec c T Ws hk.le)]

lemma phiRow_idx (s : Slot S d) (u z : ℕ → ℝ) : phiRow c (idx s) u z = phiSlot c s u z := by
  simp only [phiRow, dec_idx]

lemma idx_lt_K {s : Slot S d} (h : s.major < 11 + 10 * T) : idx s < K S d T := idx_lt_base_of h

/-- The uses of W_Q, W_K, W_V on the tokens. -/
lemma aA_fw (μ : Fin 3) (p : Fin S) (i : Fin n) :
    Aa i (idx (.fw μ p : Slot S d)) = (∑ j, blk Ws ⟨μ, by omega⟩ i j * hR c (Aa j) p) * (1 / Real.sqrt n) := by
  rw [aA_col c T Ws (idx_lt_K T (by simp only [Slot.major]; omega)) i, aTr_fw, aMat_fw]
  simp only [Bool.false_eq_true, ↓reduceIte, Ops.linear_apply, phiRow_idx, phiSlot]

/-- The forward use of W_O at step t ≤ T. -/
lemma aA_fo {t : ℕ} (ht : t ≤ T) (p : Fin S) (i : Fin n) :
    Aa i (idx (.fo t p : Slot S d)) =
      (∑ j, blk Ws ⟨3, by omega⟩ i j * aR c (Aa j) (Zz j) t p) * (1 / Real.sqrt n) := by
  rw [aA_col c T Ws (idx_lt_K T (by simp only [Slot.major]; omega)) i, aTr_fo, aMat_fo]
  simp only [Bool.false_eq_true, ↓reduceIte, Ops.linear_apply, phiRow_idx, phiSlot]

/-- The transposed use of W_O at step t < T, on the readout v_t. -/
lemma aA_bo {t : ℕ} (ht : t < T) (j : Fin n) :
    Aa j (idx (.bo t : Slot S d)) =
      (∑ l, vR c (Aa l) (Zz l) t * blk Ws ⟨3, by omega⟩ l j) * (1 / Real.sqrt n) := by
  rw [aA_col c T Ws (idx_lt_K T (by simp only [Slot.major]; omega)) j, aTr_bo, aMat_bo]
  simp only [↓reduceIte, Ops.linearT_apply, phiRow_idx, phiSlot]

/-- Every event is its exact average over the rows. -/
lemma aZ_idx (s : Slot S d) (i : Fin n) : Zz i (idx s) = evSlot c Aa Zz s i := by
  show execZ c Aa (idx s) i = _
  rw [execZ_eq]
  simp only [evExec, dec_idx]

end TensorEngine.Programs.AttentionAdam.Prog
