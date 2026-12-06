/- Rows, stages and first uses of the batch Muon program, and the rows that show that the forward pivots are nonzero
   (`fwd_exists`): the inputs of the forward uses of one step are act(h1) with h1 an affine invertible image of the
   G-vars of the transposed uses of the previous step (resp. of the first-layer columns at step 0) when the Gram matrix
   of the training inputs is nonsingular and act' ≠ 0, so one can move the h1 of one column without moving the h1 of
   the earlier columns. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.Programs.General.X.PivotShift
import TensorEngine.Proofs.MuonBatch.Rows
import TensorEngine.Proofs.MuonBatch.RowsProg

set_option linter.deprecated false

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open SpanBatch

/-! ### Rows, inputs and first uses at a stage -/

section Stage

variable (C : Cfg) (μ : ℝ) (ks : ℕ) (nz : ℝ → ℝ) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam : ℝ)

/-- The limit parameters at stage u. -/
abbrev muTh (u : ℕ) : ParG u :=
  thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam)
    (muPsi C μ ks nz act dact dl η lam) C.lay.tK u

/-- The pivot of instruction u is nonzero. -/
abbrev muPiv (u : ℕ) : Prop :=
  cholRec (cls C.lay.tMat C.lay.tTr) (gramG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) u
    (muTh C μ ks nz act dact dl η lam u)) u u ≠ 0

/-- The G-var row at stage u, by index. -/
abbrev muRow (u : ℕ) (ξ : Fin u → ℝ) : ℕ → ℝ :=
  eg fun c : Fin u => zG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) u
    (muTh C μ ks nz act dact dl η lam u) ξ c

/-- The stored limit moments at stage u, by index. -/
abbrev muMom (u : ℕ) : ℕ → ℝ := eg fun b : Fin u => pg (muTh C μ ks nz act dact dl η lam u) 4 b b

lemma mu_inp (u : ℕ) (ξ : Fin u → ℝ) :
    inpM (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) (muTh C μ ks nz act dact dl η lam u) u u
        (zG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) u
          (muTh C μ ks nz act dact dl η lam u) ξ)
      = muPhi C μ ks nz act dact dl η lam u (fun b : Fin u => pg (muTh C μ ks nz act dact dl η lam u) 4 b b)
          (fun c => zG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) u
            (muTh C μ ks nz act dact dl η lam u) ξ c) := by
  unfold inpM
  rw [dif_pos le_rfl, one_mul]
  rfl

lemma muRow_update_lt {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) {i : ℕ} (hi : i < j) :
    muRow C μ ks nz act dact dl η lam u (Function.update ξ j x) i = muRow C μ ks nz act dact dl η lam u ξ i := by
  have hiu : i < u := hi.trans j.isLt
  simp only [eg, dif_pos hiu]
  exact stG_update_lt _ _ _ _ _ ξ j x ⟨i, hiu⟩ hi 0

lemma muRow_update_self {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) :
    muRow C μ ks nz act dact dl η lam u (Function.update ξ j x) j
      = muRow C μ ks nz act dact dl η lam u ξ j + pg (muTh C μ ks nz act dact dl η lam u) 0 j j * (x - ξ j) := by
  simp only [eg, dif_pos j.isLt]
  exact zG_update_self _ _ _ _ _ ξ j x

lemma muRow_congr_lt {u : ℕ} (ξ ξ' : Fin u → ℝ) (j : ℕ) (h : ∀ i : Fin u, (i : ℕ) < j → ξ' i = ξ i)
    {i : ℕ} (hi : i < j) :
    muRow C μ ks nz act dact dl η lam u ξ' i = muRow C μ ks nz act dact dl η lam u ξ i := by
  by_cases hiu : i < u
  · simp only [eg, dif_pos hiu]
    exact zG_congr_lt C.lay.tMat C.lay.tTr (fun _ => 1) _ ξ ξ' j h ⟨i, hiu⟩ hi
  · simp only [eg, dif_neg hiu]

lemma muPhi_lt_e {k : ℕ} (hk : k < C.lay.e) (m u : Fin k → ℝ) :
    muPhi C μ ks nz act dact dl η lam k m u = 1 := by
  unfold muPhi
  rw [if_neg (fun h => by have := h.1; omega), if_neg (fun h => by have := h.1; omega)]

lemma gramG_mu_one {k : ℕ} (hk : k < C.lay.e) :
    gramG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) k
      (muTh C μ ks nz act dact dl η lam k) k k = 1 := by
  unfold gramG inpM
  simp only [dif_pos le_rfl, muPhi_lt_e C μ ks nz act dact dl η lam hk, mul_one]
  simp

lemma tTr_lt_e {k : ℕ} (hk : k < C.lay.e) : C.lay.tTr k = false := by
  unfold Lay.tTr
  simp only [decide_eq_false_iff_not, not_and]
  intro h
  omega

lemma first_mat {k : ℕ} (hk : k < C.lay.e) : ∀ s < k, C.lay.tMat s ≠ C.lay.tMat k := fun s hs hm =>
  C.lay.cls_first hk s hs ((cls_eq_iff _ _).2 ⟨hm, by
    rw [tTr_lt_e C hk, tTr_lt_e C (hs.trans hk)]⟩)

/-- The G-vars of the initial instructions (the columns of U and v) are the Gaussian coordinates at every later
    stage. -/
lemma muRow_first {u k : ℕ} (hk : k < C.lay.e) (hu : k < u) (ξ : Fin u → ℝ) :
    muRow C μ ks nz act dact dl η lam u ξ k = ξ ⟨k, hu⟩ := by
  simp only [eg, dif_pos hu]
  rw [show (⟨k, hu⟩ : Fin u) = ⟨k, Nat.succ_le_of_lt hu⟩ from rfl,
    zG_first_use C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) (first_mat C hk) u
      (Nat.succ_le_of_lt hu),
    pivotStar_first _ _ _ _ _ hu (C.lay.cls_first hk), gramG_mu_one C μ ks nz act dact dl η lam hk, Real.sqrt_one,
    one_mul]

lemma muL_first {u k : ℕ} (hk : k < C.lay.e) (hu : k < u) :
    pg (muTh C μ ks nz act dact dl η lam u) 0 k k = 1 := by
  rw [pivotStar_first _ _ _ _ _ hu (C.lay.cls_first hk), gramG_mu_one C μ ks nz act dact dl η lam hk, Real.sqrt_one]

end Stage

section Piv

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ}

lemma mu_piv_stage (hφ : JointPL (muPhi C μ ks nz act dact dl η lam)) {s u : ℕ} (hsu : s < u) :
    cholRec (cls C.lay.tMat C.lay.tTr) (gramG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) u
        (muTh C μ ks nz act dact dl η lam u)) s s
      = cholRec (cls C.lay.tMat C.lay.tTr) (gramG C.lay.tMat C.lay.tTr (fun _ => 1)
        (muPhi C μ ks nz act dact dl η lam) s (muTh C μ ks nz act dact dl η lam s)) s s :=
  cholRec_congr (cls C.lay.tMat C.lay.tTr) s
    (fun c d hc hd => gramGM_stage C.lay.tMat C.lay.tTr (fun _ => 1) hφ hsu.le hc hd) s

lemma mu_slope_ne (hφ : JointPL (muPhi C μ ks nz act dact dl η lam)) {j u : ℕ} (hju : j < u)
    (hp : muPiv C μ ks nz act dact dl η lam j) : pg (muTh C μ ks nz act dact dl η lam u) 0 j j ≠ 0 := by
  rw [pg_star_chol C.lay.tMat C.lay.tTr (fun _ => 1) (muPsi C μ ks nz act dact dl η lam) hφ hju le_rfl,
    mu_piv_stage hφ hju]
  exact hp

/-- The input of the forward use at column p, read at any stage u ≥ fIdx p, is act(h1_p) of the stage-u row. -/
lemma inpM_fIdx {u p : ℕ} (hp : p < C.lay.nb) (hu : C.lay.fIdx p ≤ u) (ξ : Fin u → ℝ) :
    inpM (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) (muTh C μ ks nz act dact dl η lam u) u (C.lay.fIdx p)
        (zG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) u
          (muTh C μ ks nz act dact dl η lam u) ξ)
      = act (h1B C μ ks nz act dact η lam (muRow C μ ks nz act dact dl η lam u ξ)
          (muMom C μ ks nz act dact dl η lam u) p) := by
  unfold inpM
  rw [dif_pos hu, one_mul, muPhi_fIdx]
  congr 1
  refine h1B_congr2 _ _ _ _ p hp (fun i hi => ?_) (fun b hb => ?_)
  · have hi' : i < C.lay.fIdx p := lt_of_lt_of_le hi (C.lay.bS_le_fIdx p)
    exact eg_castLE hu _ hi'
  · have hb' : b < C.lay.fIdx p := lt_of_lt_of_le hb (C.lay.bS_le_fIdx p)
    have hbu : b < u := lt_of_lt_of_le hb' hu
    simp only [eg, dif_pos hb', dif_pos hbu]

end Piv

end TensorEngine.Programs.GenX.MuonBatch
