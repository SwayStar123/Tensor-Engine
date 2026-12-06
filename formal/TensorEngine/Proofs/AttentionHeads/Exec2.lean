import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.AttentionHeads.Exec1
import TensorEngine.Proofs.AttentionHeads.Net

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads

open Programs.AttnNet (Gx)

open GenX
open Programs.AttnNet (filterForm bs nMat evG evG_add evG_sub evG_smul evG_zero evG_sum evG_single)

variable {H S d T : ℕ} (x : Fin S → Fin d → ℝ) (upd : Training) (dl : Fin S → ℝ → ℝ) {n : ℕ}
  (Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ)

/-! ### The evaluated forms -/

section Forms

variable (t : Fin (T + 1)) (i : Fin n)

lemma evA_Hf (p : Fin S) :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).Hf p) i
      = upd.embedding.base t.val * (∑ c, x p c * rwAWith x upd dl Ws i ((numbering H S d T).idx (Tag.emb c)))
        - ∑ r : Fin t.val, upd.embedding.weight t.val r * ∑ p' : Fin S, Gx x p p' * evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gH p') i := by
  unfold sdAWith
  rw [sdF_HfWith]
  unfold hfFWith h0 filterForm
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

lemma evA_Z (k : Fin 3) (hd : Fin H) (p : Fin S) :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).Z k hd p) i
      = upd.matrix.base t.val * rwAWith x upd dl Ws i ((numbering H S d T).idx (Tag.fz k hd t p))
        - ∑ r : Fin t.val, upd.matrix.weight t.val r * ∑ p' : Fin S, mtAWith x upd dl Ws (Tag.gh t (stp t r) p' p)
            * evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gZ k hd p') i := by
  unfold sdAWith
  rw [sdF_ZWith]
  unfold zFWith filterForm
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

lemma evA_A (hd : Fin H) (p : Fin S) :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).A hd p) i
      = ∑ q, pw (mtAWith x upd dl Ws) t hd p q * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).Z 2 hd q) i := by
  unfold sdAWith
  rw [sdF_AWith]
  unfold aFWith
  simp only [evG_sum, evG_smul]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [sdF_ZWith]

lemma evA_Y (hd : Fin H) (p : Fin S) :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).Y hd p) i
      = upd.matrix.base t.val * rwAWith x upd dl Ws i ((numbering H S d T).idx (Tag.fo hd t p))
        - ∑ r : Fin t.val, upd.matrix.weight t.val r * ∑ p' : Fin S, mtAWith x upd dl Ws (Tag.aa hd t (stp t r) p' p)
            * evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gy p') i := by
  unfold sdAWith
  rw [sdF_YWith]
  unfold yFWith filterForm
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

lemma evA_ytot (p : Fin S) :
    evAWith x upd dl Ws (ytot (sdAWith x upd dl Ws t) p) i = ∑ hd, evAWith x upd dl Ws ((sdAWith x upd dl Ws t).Y hd p) i := by
  unfold ytot
  simp only [evG_sum]

lemma evA_v :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).v) i
      = upd.readout.base t.val * rwAWith x upd dl Ws i ((numbering H S d T).idx Tag.rd)
        - ∑ r : Fin t.val, upd.readout.weight t.val r * ∑ p' : Fin S, dl p' (mtAWith x upd dl Ws (Tag.fm (stp t r) p'))
            * evAWith x upd dl Ws (ytot (sdAWith x upd dl Ws (stp t r)) p') i := by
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

lemma evA_gA (hd : Fin H) (p : Fin S) :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gA hd p) i
      = upd.matrix.base t.val * rwAWith x upd dl Ws i ((numbering H S d T).idx (Tag.bo hd t p))
        - ∑ r : Fin t.val, upd.matrix.weight t.val r * ∑ p' : Fin S, mtAWith x upd dl Ws (Tag.yy t (stp t r) p' p)
            * evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).A hd p') i := by
  unfold sdAWith
  rw [sdF_gAWith]
  unfold gAFWith filterForm
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

/-- The backward signal at Q (k = 0). -/
lemma evA_gQ (hd : Fin H) (p : Fin S) :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gZ 0 hd p) i
      = ∑ q, dSF (mtAWith x upd dl Ws) t hd p q * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).Z 1 hd q) i := by
  unfold sdAWith
  rw [sdF_gZWith]
  show evAWith x upd dl Ws (gQFWith upd _ t _ hd p) i = _
  unfold gQFWith
  simp only [evG_sum, evG_smul]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [sdF_ZWith]

/-- The backward signal at K (k = 1). -/
lemma evA_gK (hd : Fin H) (q : Fin S) :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gZ 1 hd q) i
      = ∑ p, dSF (mtAWith x upd dl Ws) t hd p q * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).Z 0 hd p) i := by
  unfold sdAWith
  rw [sdF_gZWith]
  show evAWith x upd dl Ws (gKFWith upd _ t _ hd q) i = _
  unfold gKFWith
  simp only [evG_sum, evG_smul]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [sdF_ZWith]

/-- The backward signal at V (k = 2). -/
lemma evA_gV (hd : Fin H) (q : Fin S) :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gZ 2 hd q) i
      = ∑ p, pw (mtAWith x upd dl Ws) t hd p q * evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gA hd p) i := by
  unfold sdAWith
  rw [sdF_gZWith]
  show evAWith x upd dl Ws (gVFWith upd _ t _ hd q) i = _
  unfold gVFWith
  simp only [evG_sum, evG_smul]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [sdF_gAWith]

lemma evA_gH (p : Fin S) :
    evAWith x upd dl Ws ((sdAWith x upd dl Ws t).gH p) i
      = ∑ hd, ∑ k : Fin 3, (upd.matrix.base t.val * rwAWith x upd dl Ws i ((numbering H S d T).idx (Tag.bz k hd t p))
        - ∑ r : Fin t.val, upd.matrix.weight t.val r * ∑ p' : Fin S, mtAWith x upd dl Ws (Tag.zz k hd t (stp t r) p' p)
            * evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).Hf p') i) := by
  unfold sdAWith
  rw [sdF_gHWith]
  unfold gHFWith filterForm
  simp only [bs, evG_sub, evG_smul, evG_sum, evG_single]

end Forms

/-! ### The executed state and its invariant -/

/-- Execute one update on the coherent histories of the four parameter groups. -/
def trainStep (t : ℕ) (W : Fin (t + 1) → NW H d n) : NW H d n where
  E i c := upd.embedding.ent t ((W (Fin.last t)).E i c) (fun r => n * gE dl (W r) x i c)
  v i := upd.readout.ent t ((W (Fin.last t)).v i) (fun r => n * gv dl (W r) x i)
  WZ k hd := upd.matrix.mat n t ((W (Fin.last t)).WZ k hd) (fun r i j => n * Real.sqrt n * gWZ dl k hd (W r) x i j)
  WO hd := upd.matrix.mat n t ((W (Fin.last t)).WO hd) (fun r i j => n * Real.sqrt n * gWO dl hd (W r) x i j)

/-- Start from the program arrays and execute the causal update maps. -/
def exStWith : ℕ → NW H d n
  | 0 => ⟨fun i c => rwAWith x upd dl Ws i ((numbering H S d T).idx (Tag.emb c)), fun k hd => wsZ Ws k hd,
      fun hd => wsO Ws hd, fun i => rwAWith x upd dl Ws i ((numbering H S d T).idx Tag.rd)⟩
  | t + 1 => trainStep x upd dl t (fun r => exStWith r.val)
termination_by t => t
decreasing_by exact r.isLt

/-- Outer-product form of the weights after t steps. -/
def InvWith (t : Fin (T + 1)) : Prop :=
  (∀ i c, (exStWith x upd dl Ws t.val).E i c = upd.embedding.base t.val * rwAWith x upd dl Ws i ((numbering H S d T).idx (Tag.emb c))
    - ∑ r : Fin t.val, upd.embedding.weight t.val r * ∑ p' : Fin S, evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gH p') i * x p' c) ∧
  (∀ i, (exStWith x upd dl Ws t.val).v i = evAWith x upd dl Ws ((sdAWith x upd dl Ws t).v) i) ∧
  (∀ k hd i j, (exStWith x upd dl Ws t.val).WZ k hd i j = upd.matrix.base t.val * wsZ Ws k hd i j
    - ∑ r : Fin t.val, upd.matrix.weight t.val r * ∑ p' : Fin S, evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gZ k hd p') i
        * HtkWith x upd dl Ws (stp t r) p' j * (1 / Real.sqrt n)) ∧
  (∀ hd i j, (exStWith x upd dl Ws t.val).WO hd i j = upd.matrix.base t.val * wsO Ws hd i j
    - ∑ r : Fin t.val, upd.matrix.weight t.val r * ∑ p' : Fin S, evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).gy p') i
        * evAWith x upd dl Ws ((sdAWith x upd dl Ws (stp t r)).A hd p') j * (1 / Real.sqrt n))

lemma inv_zeroWith (t : Fin (T + 1)) (ht : t.val = 0) : InvWith x upd dl Ws t := by
  haveI : IsEmpty (Fin t.val) := ⟨fun r => by have := r.isLt; omega⟩
  refine ⟨fun i c => ?_, fun i => ?_, fun k hd i j => ?_, fun hd i j => ?_⟩
  · simp [exStWith, LinearFilter.base, ht]
  · rw [evA_v]
    simp [exStWith, LinearFilter.base, ht]
  all_goals
    simp [exStWith, LinearFilter.base, ht]

abbrev exSt (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) (Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ) (t : ℕ) := exStWith x (Training.uniform (.sgd η)) dl Ws t
abbrev Inv (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) (Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ) (t : Fin (T + 1)) := InvWith x (Training.uniform (.sgd η)) dl Ws t

variable (η : ℝ)

/-- The SGD specialization executes the original μP step. -/
theorem trainStep_sgd (t : ℕ) (W : Fin (t + 1) → NW H d n) :
    trainStep x (Training.uniform (.sgd η)) dl t W =
      nStep dl η (W (Fin.last t)) x := by
  simp only [trainStep, nStep, Training.uniform, LinearFilter.ent_sgd_scaled, LinearFilter.mat_sgd_scaled]

theorem exSt_succ (t : ℕ) :
    exSt x η dl Ws (t + 1) = nStep dl η (exSt x η dl Ws t) x := by
  unfold exSt
  rw [exStWith, trainStep_sgd] <;> rfl

end TensorEngine.Programs.Heads
