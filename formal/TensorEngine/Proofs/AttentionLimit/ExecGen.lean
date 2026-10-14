/- Linear-coefficient programs: the executed G-vars and moments are the spec's forms evaluated on the full rows.

   `WellOrdered`: the coefficients of tag a read only the moments and the G-vars of tags of smaller rank, so the
   truncated rows and moment vectors the program's nonlinearities see (stage idx a) can be replaced by the full
   array (`gvar_use`, `mom_eq`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.LinProg
import TensorEngine.Proofs.Programs.General.X.MlpNet

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.AttnNet

open GenX

variable {Tag : Type} [Fintype Tag] (N : Numbering Tag) {W : ℕ} (sp : Spec Tag W)

/-- The coefficients of tag a depend on the moments of tags of smaller rank and vanish on G-vars of rank ≥ rk a. -/
structure WellOrdered : Prop where
  cst : ∀ a (mt mt' : Tag → ℝ), (∀ b, N.rk b < N.rk a → mt b = mt' b) → sp.cst a mt = sp.cst a mt'
  inp_dep : ∀ a (mt mt' : Tag → ℝ), (∀ b, N.rk b < N.rk a → mt b = mt' b) → ∀ c, sp.inp a mt c = sp.inp a mt' c
  inp_supp : ∀ a (mt : Tag → ℝ) c, N.rk a ≤ N.rk c → sp.inp a mt c = 0
  pa_dep : ∀ a (mt mt' : Tag → ℝ), (∀ b, N.rk b < N.rk a → mt b = mt' b) → ∀ c, sp.pa a mt c = sp.pa a mt' c
  pa_supp : ∀ a (mt : Tag → ℝ) c, N.rk a ≤ N.rk c → sp.pa a mt c = 0
  pb_dep : ∀ a (mt mt' : Tag → ℝ), (∀ b, N.rk b < N.rk a → mt b = mt' b) → ∀ c, sp.pb a mt c = sp.pb a mt' c
  pb_supp : ∀ a (mt : Tag → ℝ) c, N.rk a ≤ N.rk c → sp.pb a mt c = 0

lemma pPhi_at (a : Tag) (m u : Fin (N.idx a) → ℝ) :
    pPhi N sp (N.idx a) m u = sp.cst a (mt N m) + lev N (sp.inp a (mt N m)) u := by
  unfold pPhi
  rw [N.lab_idx]

lemma pPsi_at (a : Tag) (m u : Fin (N.idx a) → ℝ) :
    pPsi N sp (N.idx a) m u = lev N (sp.pa a (mt N m)) u * lev N (sp.pb a (mt N m)) u := by
  unfold pPsi
  rw [N.lab_idx]

section Exec

variable {n : ℕ} (Ws : Idx (nMat N W) n → ℝ)

/-- The row of G-vars of coordinate i, by instruction index. -/
abbrev gRow (i : Fin n) : ℕ → ℝ := eg (pG N sp Ws i)

/-- The moments of the program, by instruction index. -/
abbrev gMom : ℕ → ℝ := fun b => momF (pPsi N sp) (pG N sp Ws) b

/-- The moments by tag. -/
abbrev mtM : Tag → ℝ := fun a => gMom N sp Ws (N.idx a)

/-- The linear form c evaluated at coordinate i of the executed program. -/
def evG (c : Tag → ℝ) (i : Fin n) : ℝ := ∑ a, c a * gRow N sp Ws i (N.idx a)

variable {N sp Ws}

lemma evG_add (c d : Tag → ℝ) (i : Fin n) : evG N sp Ws (c + d) i = evG N sp Ws c i + evG N sp Ws d i := by
  simp only [evG, Pi.add_apply, add_mul, Finset.sum_add_distrib]

lemma evG_sub (c d : Tag → ℝ) (i : Fin n) : evG N sp Ws (c - d) i = evG N sp Ws c i - evG N sp Ws d i := by
  simp only [evG, Pi.sub_apply, sub_mul, Finset.sum_sub_distrib]

lemma evG_smul (r : ℝ) (c : Tag → ℝ) (i : Fin n) : evG N sp Ws (r • c) i = r * evG N sp Ws c i := by
  simp only [evG, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun a _ => by ring

lemma evG_zero (i : Fin n) : evG N sp Ws (0 : Tag → ℝ) i = 0 := by simp [evG]

lemma evG_sum {ι : Type*} (s : Finset ι) (c : ι → Tag → ℝ) (i : Fin n) :
    evG N sp Ws (∑ x ∈ s, c x) i = ∑ x ∈ s, evG N sp Ws (c x) i := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [evG_zero]
  | insert x s hx ih => rw [Finset.sum_insert hx, Finset.sum_insert hx, evG_add, ih]

lemma evG_single [DecidableEq Tag] (a : Tag) (i : Fin n) :
    evG N sp Ws (Pi.single a (1 : ℝ)) i = gRow N sp Ws i (N.idx a) := by
  simp only [evG, Pi.single_apply]
  simp

/-- The moment array seen by the program at stage k, restricted to the tags of smaller rank than a, is the full one. -/
lemma mt_trunc_eq (a b : Tag) (hb : N.rk b < N.rk a) :
    mt N (fun c : Fin (N.idx a) => momF (pPsi N sp) (pG N sp Ws) c) b = mtM N sp Ws b := by
  have := N.mono b a hb
  simp only [mt, eg, dif_pos this]

/-- The G-var part: the truncated row of the stage-(idx a) array is the full row below idx a. -/
lemma eg_trunc_row (a b : Tag) (hb : N.rk b < N.rk a) (j : Fin n) :
    eg (fun c : Fin (N.idx a) => pG N sp Ws j (Fin.castLE (N.lt_card a).le c)) (N.idx b)
      = gRow N sp Ws j (N.idx b) := by
  have h1 := N.mono b a hb
  have h2 := N.lt_card b
  simp only [eg, dif_pos h1, dif_pos h2]
  rfl

variable (hW : WellOrdered N sp)
include hW

/-- The program's input nonlinearity at its own stage, on the full arrays. -/
lemma pPhi_eq (a : Tag) (j : Fin n) :
    pPhi N sp (N.idx a) (fun b : Fin (N.idx a) => momF (pPsi N sp) (pG N sp Ws) b)
        (fun c => pG N sp Ws j (Fin.castLE (N.lt_card a).le c))
      = sp.cst a (mtM N sp Ws) + evG N sp Ws (sp.inp a (mtM N sp Ws)) j := by
  rw [pPhi_at]
  have hm : ∀ b, N.rk b < N.rk a →
      mt N (fun c : Fin (N.idx a) => momF (pPsi N sp) (pG N sp Ws) c) b = mtM N sp Ws b :=
    fun b hb => mt_trunc_eq a b hb
  rw [hW.cst a _ _ hm]
  congr 1
  unfold lev evG
  refine Finset.sum_congr rfl fun c _ => ?_
  by_cases hc : N.rk c < N.rk a
  · rw [hW.inp_dep a _ _ hm c, eg_trunc_row a c hc j]
  · rw [hW.inp_supp a _ c (not_lt.1 hc), hW.inp_supp a _ c (not_lt.1 hc), zero_mul, zero_mul]

/-- The moment hosted at tag a is the average of the product of its two forms. -/
lemma mom_eq (a : Tag) :
    gMom N sp Ws (N.idx a)
      = (∑ i, evG N sp Ws (sp.pa a (mtM N sp Ws)) i * evG N sp Ws (sp.pb a (mtM N sp Ws)) i) / n := by
  show momF (pPsi N sp) (pG N sp Ws) (N.idx a) = _
  rw [momF_eq, dif_pos (N.lt_card a).le]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [pPsi_at]
  have hm : ∀ b, N.rk b < N.rk a →
      mt N (fun c : Fin (N.idx a) => momF (pPsi N sp) (pG N sp Ws) c) b = mtM N sp Ws b :=
    fun b hb => mt_trunc_eq a b hb
  have h1 : lev N (sp.pa a (mt N fun c : Fin (N.idx a) => momF (pPsi N sp) (pG N sp Ws) c))
      (fun c => pG N sp Ws i (Fin.castLE (N.lt_card a).le c)) = evG N sp Ws (sp.pa a (mtM N sp Ws)) i := by
    unfold lev evG
    refine Finset.sum_congr rfl fun c _ => ?_
    by_cases hc : N.rk c < N.rk a
    · rw [hW.pa_dep a _ _ hm c, eg_trunc_row a c hc i]
    · rw [hW.pa_supp a _ c (not_lt.1 hc), hW.pa_supp a _ c (not_lt.1 hc), zero_mul, zero_mul]
  have h2 : lev N (sp.pb a (mt N fun c : Fin (N.idx a) => momF (pPsi N sp) (pG N sp Ws) c))
      (fun c => pG N sp Ws i (Fin.castLE (N.lt_card a).le c)) = evG N sp Ws (sp.pb a (mtM N sp Ws)) i := by
    unfold lev evG
    refine Finset.sum_congr rfl fun c _ => ?_
    by_cases hc : N.rk c < N.rk a
    · rw [hW.pb_dep a _ _ hm c, eg_trunc_row a c hc i]
    · rw [hW.pb_supp a _ c (not_lt.1 hc), hW.pb_supp a _ c (not_lt.1 hc), zero_mul, zero_mul]
  rw [h1, h2]

/-- A use of shared matrix w: the G-var is the executed op on the evaluated input. -/
lemma gvar_use (a : Tag) (w : Fin W) (b : Bool) (hu : sp.use a = some (w, b)) (i : Fin n) :
    gRow N sp Ws i (N.idx a)
      = (if b then Ops.linearT (1 / Real.sqrt n) (blk Ws (⟨w.val, by have := w.isLt; unfold nMat; omega⟩ : Fin (nMat N W)))
            (fun j => sp.cst a (mtM N sp Ws) + evG N sp Ws (sp.inp a (mtM N sp Ws)) j)
          else Ops.linear (1 / Real.sqrt n) (blk Ws (⟨w.val, by have := w.isLt; unfold nMat; omega⟩ : Fin (nMat N W)))
            (fun j => sp.cst a (mtM N sp Ws) + evG N sp Ws (sp.inp a (mtM N sp Ws)) j)) i := by
  have hk := N.lt_card a
  simp only [eg, dif_pos hk]
  have h := gvarsT_col (pMat N sp) (pTr N sp) (xM (fun _ => 1) (pPhi N sp) (pPsi N sp)) Ws hk i
  have hm : pMat N sp (N.idx a) = ⟨w.val, by have := w.isLt; unfold nMat; omega⟩ := by
    unfold pMat
    rw [N.lab_idx]
    simp only [hu]
  have ht : pTr N sp (N.idx a) = b := by
    unfold pTr
    rw [N.lab_idx]
    simp only [hu]
  rw [hm, ht] at h
  refine h.trans ?_
  have hx : GenX.xin (GenX.xM (fun _ => 1) (pPhi N sp) (pPsi N sp)) (GenX.gvarsT (pMat N sp) (pTr N sp)
        (GenX.xM (fun _ => 1) (pPhi N sp) (pPsi N sp)) n (N.idx a) Ws) (N.idx a)
      = fun j => sp.cst a (mtM N sp Ws) + evG N sp Ws (sp.inp a (mtM N sp Ws)) j := by
    funext j
    rw [xin_xM_gvarsT (pMat N sp) (pTr N sp) Ws _ _ _ hk.le j, one_mul]
    exact pPhi_eq hW a j
  rw [hx]

/-- A placeholder instruction: the G-var of its own fresh matrix on the constant-part input. -/
lemma gvar_ph (a : Tag) (hu : sp.use a = none) (i : Fin n) :
    gRow N sp Ws i (N.idx a)
      = Ops.linear (1 / Real.sqrt n) (blk Ws (freshMat N W (N.idx a)))
            (fun j => sp.cst a (mtM N sp Ws) + evG N sp Ws (sp.inp a (mtM N sp Ws)) j) i := by
  have hk := N.lt_card a
  simp only [eg, dif_pos hk]
  have h := gvarsT_col (pMat N sp) (pTr N sp) (xM (fun _ => 1) (pPhi N sp) (pPsi N sp)) Ws hk i
  have hm : pMat N sp (N.idx a) = freshMat N W (N.idx a) := by
    unfold pMat
    rw [N.lab_idx]
    simp only [hu]
  have ht : pTr N sp (N.idx a) = false := by
    unfold pTr
    rw [N.lab_idx]
    simp only [hu]
  rw [hm, ht] at h
  refine h.trans ?_
  have hx : GenX.xin (GenX.xM (fun _ => 1) (pPhi N sp) (pPsi N sp)) (GenX.gvarsT (pMat N sp) (pTr N sp)
        (GenX.xM (fun _ => 1) (pPhi N sp) (pPsi N sp)) n (N.idx a) Ws) (N.idx a)
      = fun j => sp.cst a (mtM N sp Ws) + evG N sp Ws (sp.inp a (mtM N sp Ws)) j := by
    funext j
    rw [xin_xM_gvarsT (pMat N sp) (pTr N sp) Ws _ _ _ hk.le j, one_mul]
    exact pPhi_eq hW a j
  simp only [Bool.false_eq_true, if_false]
  rw [hx]

end Exec

end TensorEngine.Programs.AttnNet
