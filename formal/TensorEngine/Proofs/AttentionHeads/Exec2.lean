/- The T-step multi-head program is T executed SGD steps (part 1): the evaluated forms, the executed state and its invariant.

   Executed training: weights start at the program's arrays (E_c = the G-var `emb c`, W_Q^h, W_K^h, W_V^h, W_O^h = the
   4H shared matrices, v = the G-var `rd`); `exSt t` is the state after t SGD steps (`nStep`, learning rate η n on every
   weight, the embedding included). Invariant at step t (`Inv t`): v_t is the form `rdF`; the embedding is its initial
   value minus η Σ_(r<t,p') x_p'c gH_rp' (scaled backward signal at the embedding output); every weight matrix is its
   initial value minus η Σ_(r<t,p') g ⊗ in / √n with the scaled backward signal g and the input of event (r, p')
   (`gZ^k_h` with the inputs H_rp' for W_k^h; `gy` with the inputs A^h_rp' for W_O^h). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionHeads.Exec1
import TensorEngine.Proofs.AttentionHeads.Net

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads

open GenX
open Programs.AttnNet (nMat evG evG_add evG_sub evG_smul evG_zero evG_sum evG_single)

variable {H S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) {n : ℕ}
  (Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ)

/-! ### The evaluated forms -/

section Forms

variable (t : Fin (T + 1)) (i : Fin n)

lemma evA_Hf (p : Fin S) :
    evA x η dl Ws ((sdA x η dl Ws t).Hf p) i
      = (∑ c, x p c * rwA x η dl Ws i ((numbering H S d T).idx (Tag.emb c)))
        - η * ∑ r : Fin t.val, ∑ p' : Fin S, Gx x p p' * evA x η dl Ws ((sdA x η dl Ws (stp t r)).gH p') i := by
  unfold sdA
  rw [sdF_Hf]
  unfold hfF h0
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

lemma evA_Z (k : Fin 3) (hd : Fin H) (p : Fin S) :
    evA x η dl Ws ((sdA x η dl Ws t).Z k hd p) i
      = rwA x η dl Ws i ((numbering H S d T).idx (Tag.fz k hd t p))
        - η * ∑ r : Fin t.val, ∑ p' : Fin S, mtA x η dl Ws (Tag.gh t (stp t r) p' p)
            * evA x η dl Ws ((sdA x η dl Ws (stp t r)).gZ k hd p') i := by
  unfold sdA
  rw [sdF_Z]
  unfold zF
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

lemma evA_A (hd : Fin H) (p : Fin S) :
    evA x η dl Ws ((sdA x η dl Ws t).A hd p) i
      = ∑ q, pw (mtA x η dl Ws) t hd p q * evA x η dl Ws ((sdA x η dl Ws t).Z 2 hd q) i := by
  unfold sdA
  rw [sdF_A]
  unfold aF
  simp only [evG_sum, evG_smul]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [sdF_Z]

lemma evA_Y (hd : Fin H) (p : Fin S) :
    evA x η dl Ws ((sdA x η dl Ws t).Y hd p) i
      = rwA x η dl Ws i ((numbering H S d T).idx (Tag.fo hd t p))
        - η * ∑ r : Fin t.val, ∑ p' : Fin S, mtA x η dl Ws (Tag.aa hd t (stp t r) p' p)
            * evA x η dl Ws ((sdA x η dl Ws (stp t r)).gy p') i := by
  unfold sdA
  rw [sdF_Y]
  unfold yF
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

lemma evA_ytot (p : Fin S) :
    evA x η dl Ws (ytot (sdA x η dl Ws t) p) i = ∑ hd, evA x η dl Ws ((sdA x η dl Ws t).Y hd p) i := by
  unfold ytot
  simp only [evG_sum]

lemma evA_v :
    evA x η dl Ws ((sdA x η dl Ws t).v) i
      = rwA x η dl Ws i ((numbering H S d T).idx Tag.rd)
        - η * ∑ r : Fin t.val, ∑ p' : Fin S, dl p' (mtA x η dl Ws (Tag.fm (stp t r) p'))
            * evA x η dl Ws (ytot (sdA x η dl Ws (stp t r)) p') i := by
  unfold sdA
  rw [sdF_v]
  unfold rdF
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

lemma evA_gy (p : Fin S) :
    evA x η dl Ws ((sdA x η dl Ws t).gy p) i
      = dl p (mtA x η dl Ws (Tag.fm t p)) * evA x η dl Ws ((sdA x η dl Ws t).v) i := by
  unfold sdA
  rw [sdF_gy, sdF_v]
  unfold gyF
  simp only [evG_smul]

lemma evA_gA (hd : Fin H) (p : Fin S) :
    evA x η dl Ws ((sdA x η dl Ws t).gA hd p) i
      = rwA x η dl Ws i ((numbering H S d T).idx (Tag.bo hd t p))
        - η * ∑ r : Fin t.val, ∑ p' : Fin S, mtA x η dl Ws (Tag.yy t (stp t r) p' p)
            * evA x η dl Ws ((sdA x η dl Ws (stp t r)).A hd p') i := by
  unfold sdA
  rw [sdF_gA]
  unfold gAF
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

/-- The backward signal at Q (k = 0). -/
lemma evA_gQ (hd : Fin H) (p : Fin S) :
    evA x η dl Ws ((sdA x η dl Ws t).gZ 0 hd p) i
      = ∑ q, dSF (mtA x η dl Ws) t hd p q * evA x η dl Ws ((sdA x η dl Ws t).Z 1 hd q) i := by
  unfold sdA
  rw [sdF_gZ]
  show evA x η dl Ws (gQF η _ t _ hd p) i = _
  unfold gQF
  simp only [evG_sum, evG_smul]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [sdF_Z]

/-- The backward signal at K (k = 1). -/
lemma evA_gK (hd : Fin H) (q : Fin S) :
    evA x η dl Ws ((sdA x η dl Ws t).gZ 1 hd q) i
      = ∑ p, dSF (mtA x η dl Ws) t hd p q * evA x η dl Ws ((sdA x η dl Ws t).Z 0 hd p) i := by
  unfold sdA
  rw [sdF_gZ]
  show evA x η dl Ws (gKF η _ t _ hd q) i = _
  unfold gKF
  simp only [evG_sum, evG_smul]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [sdF_Z]

/-- The backward signal at V (k = 2). -/
lemma evA_gV (hd : Fin H) (q : Fin S) :
    evA x η dl Ws ((sdA x η dl Ws t).gZ 2 hd q) i
      = ∑ p, pw (mtA x η dl Ws) t hd p q * evA x η dl Ws ((sdA x η dl Ws t).gA hd p) i := by
  unfold sdA
  rw [sdF_gZ]
  show evA x η dl Ws (gVF η _ t _ hd q) i = _
  unfold gVF
  simp only [evG_sum, evG_smul]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [sdF_gA]

lemma evA_gH (p : Fin S) :
    evA x η dl Ws ((sdA x η dl Ws t).gH p) i
      = ∑ hd, ∑ k : Fin 3, (rwA x η dl Ws i ((numbering H S d T).idx (Tag.bz k hd t p))
        - η * ∑ r : Fin t.val, ∑ p' : Fin S, mtA x η dl Ws (Tag.zz k hd t (stp t r) p' p)
            * evA x η dl Ws ((sdA x η dl Ws (stp t r)).Hf p') i) := by
  unfold sdA
  rw [sdF_gH]
  unfold gHF
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

end Forms

/-! ### The executed state and its invariant -/

/-- The executed weights after t SGD steps, starting from the program's arrays. -/
def exSt : ℕ → NW H d n
  | 0 => ⟨fun i c => rwA x η dl Ws i ((numbering H S d T).idx (Tag.emb c)), fun k hd => wsZ Ws k hd,
      fun hd => wsO Ws hd, fun i => rwA x η dl Ws i ((numbering H S d T).idx Tag.rd)⟩
  | t + 1 => nStep dl η (exSt t) x

/-- Outer-product form of the weights after t steps. -/
def Inv (t : Fin (T + 1)) : Prop :=
  (∀ i c, (exSt x η dl Ws t.val).E i c = rwA x η dl Ws i ((numbering H S d T).idx (Tag.emb c))
    - η * ∑ r : Fin t.val, ∑ p' : Fin S, evA x η dl Ws ((sdA x η dl Ws (stp t r)).gH p') i * x p' c) ∧
  (∀ i, (exSt x η dl Ws t.val).v i = evA x η dl Ws ((sdA x η dl Ws t).v) i) ∧
  (∀ k hd i j, (exSt x η dl Ws t.val).WZ k hd i j = wsZ Ws k hd i j
    - η * ∑ r : Fin t.val, ∑ p' : Fin S, evA x η dl Ws ((sdA x η dl Ws (stp t r)).gZ k hd p') i
        * Htk x η dl Ws (stp t r) p' j * (1 / Real.sqrt n)) ∧
  (∀ hd i j, (exSt x η dl Ws t.val).WO hd i j = wsO Ws hd i j
    - η * ∑ r : Fin t.val, ∑ p' : Fin S, evA x η dl Ws ((sdA x η dl Ws (stp t r)).gy p') i
        * evA x η dl Ws ((sdA x η dl Ws (stp t r)).A hd p') j * (1 / Real.sqrt n))

lemma inv_zero (t : Fin (T + 1)) (ht : t.val = 0) : Inv x η dl Ws t := by
  haveI : IsEmpty (Fin t.val) := ⟨fun r => by have := r.isLt; omega⟩
  refine ⟨fun i c => ?_, fun i => ?_, fun k hd i j => ?_, fun hd i j => ?_⟩
  · simp [exSt, ht]
  · rw [evA_v]
    simp [exSt, ht]
  all_goals
    simp [exSt, ht]

end TensorEngine.Programs.Heads
