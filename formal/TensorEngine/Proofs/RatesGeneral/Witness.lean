/- Non-vacuity of `netsor_master_rate`: the program g0 = W 1, g1 = Wᵀ 1, g2 = W g1 (σ ≡ 1, φ_2(m; u) = u_1, every other
   input 1, no moments) has every limit pivot equal to 1, its inputs are `JointPLc` with L = 1, p = 0, and the limit
   G-var Z2 = ξ2 + 1 has E Z2 = 1 (the Ż term c*_21 = 1 on dir_1 = 1; Gaussian independence would give 0). -/
import TensorEngine.Proofs.RatesGeneral.Defs
import TensorEngine.Proofs.Programs.General.X.MCalc

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.RatesGen

open Programs.GenX
open Programs (cls oppClass cholRec eg sg stdPi)

/-! ### The program -/

def wMat : ℕ → Fin 1 := fun _ => 0

def wTr : ℕ → Bool := fun k => decide (k = 1)

def wSig : ℕ → ℝ := fun _ => 1

def wPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k _ u => if k = 2 then eg u 1 else 1

def wPsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun _ _ _ => 0

/-- The limit parameters of the witness (horizon 3). -/
abbrev wTs (m : ℕ) : ParG m := thetaStarG wMat wTr wSig wPhi wPsi 3 m

lemma cls_02 : @Eq (Fin 2) (cls wMat wTr 0) (cls wMat wTr 2) := by
  simp [Programs.cls, wMat, wTr]

lemma cls_01 : @Ne (Fin 2) (cls wMat wTr 0) (cls wMat wTr 1) := by
  simp [Programs.cls, wMat, wTr]

lemma cls_12 : @Ne (Fin 2) (cls wMat wTr 1) (cls wMat wTr 2) := by
  simp [Programs.cls, wMat, wTr]

lemma opp_1 : @Eq (Fin 2) (oppClass wMat wTr 1) (cls wMat wTr 0) := by
  simp [Programs.oppClass, Programs.fClass, Programs.cls, wMat, wTr]

lemma opp_2 : @Eq (Fin 2) (oppClass wMat wTr 2) (cls wMat wTr 1) := by
  simp [Programs.oppClass, Programs.bClass, Programs.cls, wMat, wTr]

/-! ### The row map -/

lemma inpM_0 {m : ℕ} (θ : ParG m) (k : ℕ) (u : Fin k → ℝ) : inpM wSig wPhi θ k 0 u = 1 := by
  simp [inpM, wSig, wPhi]

lemma inpM_1 {m : ℕ} (θ : ParG m) {k : ℕ} (hk : 1 ≤ k) (u : Fin k → ℝ) : inpM wSig wPhi θ k 1 u = 1 := by
  simp [inpM, hk, wSig, wPhi]

lemma inpM_2 {m : ℕ} (θ : ParG m) {k : ℕ} (hk : 2 ≤ k) (u : Fin k → ℝ) :
    inpM wSig wPhi θ k 2 u = u ⟨1, by omega⟩ := by
  simp [inpM, hk, eg, wSig, wPhi]
  rfl

lemma zG_1 {u : ℕ} (hu : 1 < u) (θ : ParG u) (h1 : pg θ 0 1 1 = 1) (h2 : pg θ 1 1 0 = 0) (h3 : pg θ 2 1 0 = 0)
    (ξ : Fin u → ℝ) : zG wMat wTr wSig wPhi u θ ξ ⟨1, hu⟩ = ξ ⟨1, hu⟩ := by
  rw [zG_rec wMat wTr wSig wPhi hu θ ξ]
  simp [aRow, h1, h2, h3, opp_1, eg, hu, cls_01]

lemma dir_1 {u : ℕ} (hu : 1 < u) (θ : ParG u) (h : pg θ 3 1 1 = 1) (ξ : Fin u → ℝ) :
    sg (stG wMat wTr wSig wPhi u θ ξ) 1 1 = 1 := by
  rw [sg_dir_rec wMat wTr wSig wPhi hu θ ξ]
  simp [h, inpM_1 θ hu.le, cls_01]

lemma zG_2 {u : ℕ} (hu : 2 < u) (θ : ParG u) (h0 : pg θ 0 2 0 = 0) (h2 : pg θ 1 2 1 = 0)
    (h3 : pg θ 3 1 1 = 1) (h4 : pg θ 0 2 2 = 1) (h5 : pg θ 2 2 1 = 1) (ξ : Fin u → ℝ) :
    zG wMat wTr wSig wPhi u θ ξ ⟨2, hu⟩ = ξ ⟨2, hu⟩ + 1 := by
  rw [zG_rec wMat wTr wSig wPhi hu θ ξ]
  simp [aRow, h0, h2, h4, h5, eg, hu, opp_2, cls_01, cls_12, Fin.sum_univ_succ, dir_1 (hu.trans' one_lt_two) θ h3 ξ]

/-! ### The limit parameters -/

lemma pg_ts {m s t : ℕ} (hs : s < m) (ht : t < s + 1) (q : Fin 5) :
    pg (wTs m) q s t = newRowStar wMat wTr wSig wPhi wPsi 3 s (wTs s) ⟨t, ht⟩ q := by
  rw [pg_thetaStarGM_stage wMat wTr wSig wPhi wPsi (Nat.succ_le_of_lt hs) q (Nat.lt_succ_self s) ht]
  show pg (growP (thetaStarG wMat wTr wSig wPhi wPsi 3 s) _) q s t = _
  rw [pg_growP_new _ _ q ht]

lemma gram_00 (k : ℕ) (θ : ParG k) : gramG wMat wTr wSig wPhi k θ 0 0 = 1 := by
  simp [gramG, inpM_0]

lemma gram_11 {k : ℕ} (hk : 1 ≤ k) (θ : ParG k) : gramG wMat wTr wSig wPhi k θ 1 1 = 1 := by
  simp [gramG, inpM_1 θ hk]

lemma chol_00 (Γ : ℕ → ℕ → ℝ) (h : Γ 0 0 = 1) : cholRec (cls wMat wTr) Γ 0 0 = 1 := by
  rw [Programs.cholRec_diag]
  simp [h]

lemma chol_11 (Γ : ℕ → ℕ → ℝ) (h : Γ 1 1 = 1) : cholRec (cls wMat wTr) Γ 1 1 = 1 := by
  rw [Programs.cholRec_diag]
  simp [h, cls_01]

lemma used_later {k : ℕ} (hk : k < 2) : Programs.usedLater wMat 3 k :=
  ⟨k + 1, Finset.mem_Ioo.2 ⟨Nat.lt_succ_self k, by omega⟩, rfl⟩

lemma newRow_lam (k : ℕ) (θ : ParG k) (hk : k < 2) :
    newRowStar wMat wTr wSig wPhi wPsi 3 k θ ⟨k, Nat.lt_succ_self k⟩ 3
      = (cholRec (cls wMat wTr) (gramG wMat wTr wSig wPhi k θ) k k)⁻¹ := by
  simp [newRowStar, used_later hk]

lemma newRow_L (k : ℕ) (θ : ParG k) :
    newRowStar wMat wTr wSig wPhi wPsi 3 k θ ⟨k, Nat.lt_succ_self k⟩ 0
      = cholRec (cls wMat wTr) (gramG wMat wTr wSig wPhi k θ) k k := by
  simp [newRowStar]

lemma newRow_h (k : ℕ) (θ : ParG k) (t : Fin (k + 1)) :
    newRowStar wMat wTr wSig wPhi wPsi 3 k θ t 1 = 0 := by
  simp [newRowStar]

/-- The pivots of the first two uses. -/
lemma pivot_0 : cholRec (cls wMat wTr) (gramG wMat wTr wSig wPhi 0 (wTs 0)) 0 0 = 1 :=
  chol_00 _ (gram_00 0 _)

lemma pivot_1 : cholRec (cls wMat wTr) (gramG wMat wTr wSig wPhi 1 (wTs 1)) 1 1 = 1 :=
  chol_11 _ (gram_11 le_rfl _)

lemma row1_c : newRowStar wMat wTr wSig wPhi wPsi 3 1 (wTs 1) ⟨0, by omega⟩ 2 = 0 := by
  simp [newRowStar, opp_1, aRow, inpM_1, cls_01, eg, Programs.integral_coord]

end TensorEngine.RatesGen
