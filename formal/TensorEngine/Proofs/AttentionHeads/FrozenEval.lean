/- The FROZEN program of a linear-coefficient program, evaluated: `Programs.GenX.phiFrozen` replaces every moment in the inputs
   by its limit value m*, so the frozen program F is a plain NETSOR⊤ program whose inputs are linear forms with CONSTANT
   coefficients (the spec's coefficients at the limit moments array `mstar`). F has the same limit as the program
   (`thetaStar_frozen`), and the average over the rows of F's G-vars of the moment nonlinearity at m* converges in probability
   to the limit moment (`momStar_cvp_frozen`, from `GenX.good_frozen`).

   This is the tool for exact symmetry arguments in the limit: F's G-vars at finite width are executed ops on constant
   linear forms (`gvarF_use`, `gvarF_ph`), so a sign flip of a Gaussian matrix block acts on them exactly, even where the
   program's own coefficients (softmax weights, loss derivatives of output moments) are nonlinear in the moments and the
   flip is not an exact symmetry of the program. `momStar_eq_lim_frozen`: the limit moment of tag a is the limit of
   (1/n) Σ_i ev_F(pa a m*)_i ev_F(pb a m*)_i. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.ExecGen

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Heads.Fz

open Programs.AttnNet (Spec WellOrdered Regular lev mt nMat nIns pMat pTr pPhi pPsi freshMat pPhi_at pPsi_at
  jointPL_psi msStab_phi avgStab_psi)

variable {Tag : Type} [Fintype Tag] (N : Programs.AttnNet.Numbering Tag) {W : ℕ} (sp : Spec Tag W)

/-- The frozen input nonlinearity (horizon `nIns N`). -/
abbrev phiF : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  GenX.phiFrozen (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N)

/-- The limit moments by tag. -/
def mstar : Tag → ℝ := fun a =>
  GenX.momStar (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) (N.idx a)

/-- The input map of the frozen program. -/
abbrev xF : GenX.InMap := GenX.xM (fun _ => 1) (phiF N sp) (pPsi N sp)

/-- The G-vars of the frozen program. -/
abbrev gF {n : ℕ} (Ws : Idx (nMat N W) n → ℝ) : Fin n → Fin (nIns N) → ℝ :=
  GenX.gvarsT (pMat N sp) (pTr N sp) (xF N sp) n (nIns N) Ws

/-- The row of G-vars of coordinate i of the frozen program, by instruction index. -/
abbrev rwF {n : ℕ} (Ws : Idx (nMat N W) n → ℝ) (i : Fin n) : ℕ → ℝ := eg (gF N sp Ws i)

/-- The linear form c evaluated at coordinate i of the frozen program. -/
def evF {n : ℕ} (Ws : Idx (nMat N W) n → ℝ) (c : Tag → ℝ) (i : Fin n) : ℝ :=
  ∑ a, c a * rwF N sp Ws i (N.idx a)

lemma mt_star_eq (a b : Tag) (hb : N.rk b < N.rk a) :
    mt N (fun c : Fin (N.idx a) =>
      GenX.momStar (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) c) b = mstar N sp b := by
  have := N.mono b a hb
  simp only [Programs.AttnNet.mt, eg, dif_pos this, mstar]

section Eval

variable {N sp} (hW : WellOrdered N sp)
include hW

/-- The frozen input of tag a: its constant part plus its linear form at the limit moments. -/
lemma phiF_at (a : Tag) (m u : Fin (N.idx a) → ℝ) :
    phiF N sp (N.idx a) m u = sp.cst a (mstar N sp) + lev N (sp.inp a (mstar N sp)) u := by
  unfold phiF GenX.phiFrozen
  rw [if_pos (N.lt_card a), pPhi_at]
  have hm : ∀ b, N.rk b < N.rk a →
      mt N (fun c : Fin (N.idx a) =>
        GenX.momStar (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) c) b = mstar N sp b :=
    fun b hb => mt_star_eq N sp a b hb
  rw [hW.cst a _ _ hm]
  congr 1
  unfold lev
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [hW.inp_dep a _ _ hm c]

variable {n : ℕ} (Ws : Idx (nMat N W) n → ℝ)

/-- The truncated row of the frozen array is the full row below the index of a. -/
lemma eg_trunc_rowF (a b : Tag) (hb : N.rk b < N.rk a) (j : Fin n) :
    eg (fun c : Fin (N.idx a) => gF N sp Ws j (Fin.castLE (N.lt_card a).le c)) (N.idx b)
      = rwF N sp Ws j (N.idx b) := by
  have h1 := N.mono b a hb
  have h2 := N.lt_card b
  simp only [eg, dif_pos h1, dif_pos h2]
  rfl

/-- The frozen input of tag a at coordinate j, on the full row. -/
lemma xinF (a : Tag) (j : Fin n) :
    GenX.xin (xF N sp) (GenX.gvarsT (pMat N sp) (pTr N sp) (xF N sp) n (N.idx a) Ws) (N.idx a) j
      = sp.cst a (mstar N sp) + evF N sp Ws (sp.inp a (mstar N sp)) j := by
  have hk := N.lt_card a
  rw [GenX.xin_xM_gvarsT (pMat N sp) (pTr N sp) Ws _ _ _ hk.le j, one_mul, phiF_at hW a]
  congr 1
  unfold lev evF
  refine Finset.sum_congr rfl fun c _ => ?_
  by_cases hc : N.rk c < N.rk a
  · rw [eg_trunc_rowF hW Ws a c hc j]
  · rw [hW.inp_supp a _ c (not_lt.1 hc), zero_mul, zero_mul]

/-- A use of shared matrix w: the frozen G-var is the executed op on the evaluated constant form. -/
lemma gvarF_use (a : Tag) (w : Fin W) (b : Bool) (hu : sp.use a = some (w, b)) (i : Fin n) :
    rwF N sp Ws i (N.idx a)
      = (if b then Ops.linearT (1 / Real.sqrt n)
            (blk Ws (⟨w.val, by have := w.isLt; unfold nMat; omega⟩ : Fin (nMat N W)))
            (fun j => sp.cst a (mstar N sp) + evF N sp Ws (sp.inp a (mstar N sp)) j)
          else Ops.linear (1 / Real.sqrt n)
            (blk Ws (⟨w.val, by have := w.isLt; unfold nMat; omega⟩ : Fin (nMat N W)))
            (fun j => sp.cst a (mstar N sp) + evF N sp Ws (sp.inp a (mstar N sp)) j)) i := by
  have hk := N.lt_card a
  simp only [eg, dif_pos hk]
  have h := GenX.gvarsT_col (pMat N sp) (pTr N sp) (xF N sp) Ws hk i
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
  have hx : GenX.xin (xF N sp) (GenX.gvarsT (pMat N sp) (pTr N sp) (xF N sp) n (N.idx a) Ws) (N.idx a)
      = fun j => sp.cst a (mstar N sp) + evF N sp Ws (sp.inp a (mstar N sp)) j := funext (xinF hW Ws a)
  rw [hx]

/-- A placeholder: the frozen G-var of its own fresh matrix on the constant-part input. -/
lemma gvarF_ph (a : Tag) (hu : sp.use a = none) (i : Fin n) :
    rwF N sp Ws i (N.idx a)
      = Ops.linear (1 / Real.sqrt n) (blk Ws (freshMat N W (N.idx a)))
          (fun j => sp.cst a (mstar N sp) + evF N sp Ws (sp.inp a (mstar N sp)) j) i := by
  have hk := N.lt_card a
  simp only [eg, dif_pos hk]
  have h := GenX.gvarsT_col (pMat N sp) (pTr N sp) (xF N sp) Ws hk i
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
  have hx : GenX.xin (xF N sp) (GenX.gvarsT (pMat N sp) (pTr N sp) (xF N sp) n (N.idx a) Ws) (N.idx a)
      = fun j => sp.cst a (mstar N sp) + evF N sp Ws (sp.inp a (mstar N sp)) j := funext (xinF hW Ws a)
  simp only [Bool.false_eq_true, if_false]
  rw [hx]

end Eval

/-! ### The limit moment as a limit of frozen averages -/

section Limit

variable {N sp} (hR : Regular (N := N) sp) (hW : WellOrdered N sp)
include hR hW

/-- **The limit moment of tag a is the limit of the frozen program's average of the product of the two frozen forms.** -/
theorem momStar_cvp_frozen (a : Tag) :
    CvP (fun n => matsLaw (nMat N W) n)
      (fun n Ws => (∑ i, evF N sp Ws (sp.pa a (mstar N sp)) i * evF N sp Ws (sp.pb a (mstar N sp)) i) / n)
      (mstar N sp a) := by
  have hψ := jointPL_psi (N := N) sp hR.pa hR.pb
  have hφS : ∀ k < nIns N, GenX.MsStab (pPhi N sp k) (fun c : Fin k =>
      GenX.momStar (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) c) :=
    fun k _ => msStab_phi sp hR.cst hR.inp _
  have hb : N.idx a ≤ nIns N := (N.lt_card a).le
  have hG := GenX.good_frozen (pMat N sp) (pTr N sp) (fun _ => 1) hψ hφS hb
  have hψS := avgStab_psi (N := N) sp hR.pa hR.pb (k := N.idx a)
    (fun c : Fin (N.idx a) =>
      GenX.momStar (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) c)
  have hL := hG.cvp (LocPL.of_pl hψS.1.choose_spec.choose_spec)
  have hlim : ∫ ξ, pPsi N sp (N.idx a) (fun c : Fin (N.idx a) =>
        GenX.momStar (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) c)
      (GenX.zG (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (N.idx a)
        (GenX.thetaStarG (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) (N.idx a)) ξ)
        ∂(stdPi (N.idx a)) = mstar N sp a := by
    show _ = ∫ ξ, pPsi N sp (N.idx a) (fun c : Fin (N.idx a) => GenX.pg (GenX.thetaStarG (pMat N sp) (pTr N sp) (fun _ => 1)
      (pPhi N sp) (pPsi N sp) (nIns N) (N.idx a)) 4 c c) (GenX.zG (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp)
        (N.idx a) (GenX.thetaStarG (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) (N.idx a)) ξ)
        ∂(stdPi (N.idx a))
    congr 1
    funext ξ
    congr 2
    funext c
    exact (GenX.pg_star4_eq (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) c.isLt).symm
  refine CvP.congr_lim hlim (CvP.congr (fun n Ws => ?_) hL)
  -- the stage-(idx a) array is the first idx a columns of the full frozen array
  have hrow : (fun i (c : Fin (N.idx a)) => gF N sp Ws i (Fin.castLE hb c))
      = GenX.gvarsT (pMat N sp) (pTr N sp) (xF N sp) n (N.idx a) Ws := GenX.gvarsT_restrictD (pMat N sp) (pTr N sp) (xF N sp) hb Ws
  have hrow' : ∀ i, GenX.gvarsT (pMat N sp) (pTr N sp) (xF N sp) n (N.idx a) Ws i
      = fun c : Fin (N.idx a) => gF N sp Ws i (Fin.castLE hb c) := fun i => (congrFun hrow i).symm
  simp only [hrow']
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [pPsi_at]
  have hm : ∀ b, N.rk b < N.rk a →
      mt N (fun c : Fin (N.idx a) =>
        GenX.momStar (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) c) b = mstar N sp b :=
    fun b hb' => mt_star_eq N sp a b hb'
  have h1 : lev N (sp.pa a (mt N fun c : Fin (N.idx a) =>
        GenX.momStar (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) c))
      (fun c => gF N sp Ws i (Fin.castLE hb c)) = evF N sp Ws (sp.pa a (mstar N sp)) i := by
    unfold lev evF
    refine Finset.sum_congr rfl fun c _ => ?_
    by_cases hc : N.rk c < N.rk a
    · rw [hW.pa_dep a _ _ hm c, eg_trunc_rowF hW Ws a c hc i]
    · rw [hW.pa_supp a _ c (not_lt.1 hc), hW.pa_supp a _ c (not_lt.1 hc), zero_mul, zero_mul]
  have h2 : lev N (sp.pb a (mt N fun c : Fin (N.idx a) =>
        GenX.momStar (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) c))
      (fun c => gF N sp Ws i (Fin.castLE hb c)) = evF N sp Ws (sp.pb a (mstar N sp)) i := by
    unfold lev evF
    refine Finset.sum_congr rfl fun c _ => ?_
    by_cases hc : N.rk c < N.rk a
    · rw [hW.pb_dep a _ _ hm c, eg_trunc_rowF hW Ws a c hc i]
    · rw [hW.pb_supp a _ c (not_lt.1 hc), hW.pb_supp a _ c (not_lt.1 hc), zero_mul, zero_mul]
  rw [h1, h2]

end Limit

/-! ### Linearity of the evaluation -/

section Lin

variable {n : ℕ} (Ws : Idx (nMat N W) n → ℝ)

lemma evF_add (c d : Tag → ℝ) (i : Fin n) : evF N sp Ws (c + d) i = evF N sp Ws c i + evF N sp Ws d i := by
  simp only [evF, Pi.add_apply, add_mul, Finset.sum_add_distrib]

lemma evF_sub (c d : Tag → ℝ) (i : Fin n) : evF N sp Ws (c - d) i = evF N sp Ws c i - evF N sp Ws d i := by
  simp only [evF, Pi.sub_apply, sub_mul, Finset.sum_sub_distrib]

lemma evF_smul (r : ℝ) (c : Tag → ℝ) (i : Fin n) : evF N sp Ws (r • c) i = r * evF N sp Ws c i := by
  simp only [evF, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun a _ => by ring

lemma evF_zero (i : Fin n) : evF N sp Ws (0 : Tag → ℝ) i = 0 := by simp [evF]

lemma evF_sum {ι : Type*} (s : Finset ι) (c : ι → Tag → ℝ) (i : Fin n) :
    evF N sp Ws (∑ x ∈ s, c x) i = ∑ x ∈ s, evF N sp Ws (c x) i := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [evF_zero]
  | insert x s hx ih => rw [Finset.sum_insert hx, Finset.sum_insert hx, evF_add, ih]

lemma evF_single [DecidableEq Tag] (a : Tag) (i : Fin n) :
    evF N sp Ws (Pi.single a (1 : ℝ)) i = rwF N sp Ws i (N.idx a) := by
  simp only [evF, Pi.single_apply]
  simp

end Lin

end TensorEngine.Programs.Heads.Fz
