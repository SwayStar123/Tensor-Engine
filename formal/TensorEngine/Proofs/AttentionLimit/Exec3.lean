import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.AttentionLimit.Exec1
import TensorEngine.Proofs.AttentionLimit.Outer
import TensorEngine.Proofs.AttentionLimit.Net

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

open GenX

variable {S d T : ℕ} (x : Fin S → Fin d → ℝ) (upd : Training) (dl : Fin S → ℝ → ℝ) {n : ℕ}
  (Ws : Idx (nMat (numbering S d T) 4) n → ℝ)

abbrev sdAWith (t : Fin (T + 1)) : Loc S d T := sdFWith upd dl (mtAWith x upd dl Ws) t

/-! ### The evaluated forms -/

section Forms

variable (t : Fin (T + 1)) (i : Fin n)

lemma evA_Q (p : Fin S) :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).Q p) i
      = upd.matrix.base t.val * rwAWith x upd dl Ws i ((numbering S d T).idx (Tag.fq p))
        - ∑ r : Fin t.val, upd.matrix.weight t.val r * ∑ p' : Fin S, mtAWith x upd dl Ws (Tag.gh p' p)
            * evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gQ p') i := by
  unfold sdAWith
  rw [sdF_QWith]
  unfold qFWith filterForm
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

lemma evA_K (p : Fin S) :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).K p) i
      = upd.matrix.base t.val * rwAWith x upd dl Ws i ((numbering S d T).idx (Tag.fk p))
        - ∑ r : Fin t.val, upd.matrix.weight t.val r * ∑ p' : Fin S, mtAWith x upd dl Ws (Tag.gh p' p)
            * evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gK p') i := by
  unfold sdAWith
  rw [sdF_KWith]
  unfold kFWith filterForm
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

lemma evA_V (p : Fin S) :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).V p) i
      = upd.matrix.base t.val * rwAWith x upd dl Ws i ((numbering S d T).idx (Tag.fv p))
        - ∑ r : Fin t.val, upd.matrix.weight t.val r * ∑ p' : Fin S, mtAWith x upd dl Ws (Tag.gh p' p)
            * evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gV p') i := by
  unfold sdAWith
  rw [sdF_VWith]
  unfold vvFWith filterForm
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

lemma evA_A (p : Fin S) :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).A p) i
      = ∑ q, pw (mtAWith x upd dl Ws) t p q * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).V q) i := by
  unfold sdAWith
  rw [sdF_AWith]
  unfold aFWith
  simp only [evG_sum, evG_smul]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [sdF_VWith]

lemma evA_Y (p : Fin S) :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).Y p) i
      = upd.matrix.base t.val * rwAWith x upd dl Ws i ((numbering S d T).idx (Tag.fo t p))
        - ∑ r : Fin t.val, upd.matrix.weight t.val r * ∑ p' : Fin S, mtAWith x upd dl Ws (Tag.aa t (stp t r) p' p)
            * evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gy p') i := by
  unfold sdAWith
  rw [sdF_YWith]
  unfold yFWith filterForm
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

lemma evA_v :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).v) i
      = upd.readout.base t.val * rwAWith x upd dl Ws i ((numbering S d T).idx Tag.rd)
        - ∑ r : Fin t.val, upd.readout.weight t.val r * ∑ p' : Fin S, dl p' (mtAWith x upd dl Ws (Tag.fm (stp t r) p'))
            * evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).Y p') i := by
  unfold sdAWith
  rw [sdF_vWith]
  unfold rdFWith filterForm
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

lemma evA_gy (p : Fin S) :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gy p) i
      = dl p (mtAWith x upd dl Ws (Tag.fm t p)) * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).v) i := by
  unfold sdAWith
  rw [sdF_gyWith, sdF_vWith]
  unfold gyFWith
  simp only [evG_smul]

lemma evA_gA (p : Fin S) :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gA p) i
      = upd.matrix.base t.val * rwAWith x upd dl Ws i ((numbering S d T).idx (Tag.bo t p))
        - ∑ r : Fin t.val, upd.matrix.weight t.val r * ∑ p' : Fin S, mtAWith x upd dl Ws (Tag.yy t (stp t r) p' p)
            * evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).A p') i := by
  unfold sdAWith
  rw [sdF_gAWith]
  unfold gAFWith filterForm
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

lemma evA_gV (q : Fin S) :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gV q) i
      = ∑ p, pw (mtAWith x upd dl Ws) t p q * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gA p) i := by
  unfold sdAWith
  rw [sdF_gVWith]
  unfold gVFWith
  simp only [evG_sum, evG_smul]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [sdF_gAWith]

lemma evA_gQ (p : Fin S) :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gQ p) i
      = ∑ q, dSF (mtAWith x upd dl Ws) t p q * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).K q) i := by
  unfold sdAWith
  rw [sdF_gQWith]
  unfold gQFWith
  simp only [evG_sum, evG_smul]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [sdF_KWith]

lemma evA_gK (q : Fin S) :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gK q) i
      = ∑ p, dSF (mtAWith x upd dl Ws) t p q * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).Q p) i := by
  unfold sdAWith
  rw [sdF_gKWith]
  unfold gKFWith
  simp only [evG_sum, evG_smul]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [sdF_QWith]

end Forms

/-! ### The executed state and its invariant -/

/-- Execute one update on the coherent histories of the head's weights. -/
def trainStep (t : ℕ) (W : Fin (t + 1) → NW n) : NW n where
  WQ := upd.matrix.mat n t (W (Fin.last t)).WQ
    (fun r i j => n * Real.sqrt n * gWQ dl (W r) (HtokWith x upd dl Ws) i j)
  WK := upd.matrix.mat n t (W (Fin.last t)).WK
    (fun r i j => n * Real.sqrt n * gWK dl (W r) (HtokWith x upd dl Ws) i j)
  WV := upd.matrix.mat n t (W (Fin.last t)).WV
    (fun r i j => n * Real.sqrt n * gWV dl (W r) (HtokWith x upd dl Ws) i j)
  WO := upd.matrix.mat n t (W (Fin.last t)).WO
    (fun r i j => n * Real.sqrt n * gWO dl (W r) (HtokWith x upd dl Ws) i j)
  v i := upd.readout.ent t ((W (Fin.last t)).v i) (fun r => n * gv dl (W r) (HtokWith x upd dl Ws) i)

/-- The weights obtained by causal updates from the program initialization. -/
def exStWith : ℕ → NW n
  | 0 => ⟨wsMat Ws 0, wsMat Ws 1, wsMat Ws 2, wsMat Ws 3,
      fun i => rwAWith x upd dl Ws i ((numbering S d T).idx Tag.rd)⟩
  | t + 1 => trainStep x upd dl Ws t (fun r => exStWith r.val)
termination_by t => t
decreasing_by exact r.isLt

/-- Outer-product form of the weights after t steps. -/
def InvWith (t : Fin (T + 1)) : Prop :=
  (∀ i, (exStWith x upd dl Ws t.val).v i = evAWith x upd dl Ws ((sdAWith x upd dl Ws t).v) i) ∧
  (∀ i j, (exStWith x upd dl Ws t.val).WQ i j = upd.matrix.base t.val * wsMat Ws 0 i j
    - ∑ r : Fin t.val, upd.matrix.weight t.val r * ∑ p' : Fin S, evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gQ p') i
        * HtokWith x upd dl Ws p' j * (1 / Real.sqrt n)) ∧
  (∀ i j, (exStWith x upd dl Ws t.val).WK i j = upd.matrix.base t.val * wsMat Ws 1 i j
    - ∑ r : Fin t.val, upd.matrix.weight t.val r * ∑ p' : Fin S, evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gK p') i
        * HtokWith x upd dl Ws p' j * (1 / Real.sqrt n)) ∧
  (∀ i j, (exStWith x upd dl Ws t.val).WV i j = upd.matrix.base t.val * wsMat Ws 2 i j
    - ∑ r : Fin t.val, upd.matrix.weight t.val r * ∑ p' : Fin S, evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gV p') i
        * HtokWith x upd dl Ws p' j * (1 / Real.sqrt n)) ∧
  (∀ i j, (exStWith x upd dl Ws t.val).WO i j = upd.matrix.base t.val * wsMat Ws 3 i j
    - ∑ r : Fin t.val, upd.matrix.weight t.val r * ∑ p' : Fin S, evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gy p') i
        * evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).A p') j * (1 / Real.sqrt n))

lemma inv_zeroWith (t : Fin (T + 1)) (ht : t.val = 0) : InvWith x upd dl Ws t := by
  haveI : IsEmpty (Fin t.val) := ⟨fun r => by have := r.isLt; omega⟩
  refine ⟨fun i => ?_, fun i j => ?_, fun i j => ?_, fun i j => ?_, fun i j => ?_⟩
  · rw [evA_v]
    simp [exStWith, LinearFilter.base, ht]
  all_goals
    simp [exStWith, LinearFilter.base, ht]

abbrev exSt (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) (Ws : Idx (nMat (numbering S d T) 4) n → ℝ) (t : ℕ) := exStWith x (Training.uniform (.sgd η)) dl Ws t
abbrev Inv (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) (Ws : Idx (nMat (numbering S d T) 4) n → ℝ) (t : Fin (T + 1)) := InvWith x (Training.uniform (.sgd η)) dl Ws t

variable (η : ℝ)

/-- The SGD specialization executes the original μP step. -/
theorem trainStep_sgd (t : ℕ) (W : Fin (t + 1) → NW n) :
    trainStep x (Training.uniform (.sgd η)) dl Ws t W =
      nStep dl η (W (Fin.last t)) (Htok x η dl Ws) := by
  simp only [trainStep, nStep, Training.uniform, LinearFilter.ent_sgd_scaled, LinearFilter.mat_sgd_scaled] <;> rfl

theorem exSt_succ (t : ℕ) :
    exSt x η dl Ws (t + 1) = nStep dl η (exSt x η dl Ws t) (Htok x η dl Ws) := by
  unfold exSt
  rw [exStWith, trainStep_sgd] <;> rfl

end TensorEngine.Programs.AttnNet
