/- Non-vacuity of `netsor_master_rate`: the program g0 = W 1, g1 = Wᵀ 1, g2 = W g1 (σ ≡ 1, φ_2(m; u) = u_1, every other
   input 1, no moments) has every limit pivot equal to 1, its inputs and moments are `PhiReg` (with `qCoord`), and the limit
   G-var Z2 = ξ2 + 1 has E Z2 = 1 (the Ż term c*_21 = 1 on dir_1 = 1; Gaussian independence would give 0). -/
import TensorEngine.Proofs.Programs.General.X.MCalc
import TensorEngine.Proofs.RatesGeneral.Defs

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

lemma used_later_w {k : ℕ} (hk : k < 2) : Programs.usedLater wMat 3 k :=
  ⟨k + 1, Finset.mem_Ioo.2 ⟨Nat.lt_succ_self k, by omega⟩, rfl⟩

lemma newRow_lam (k : ℕ) (θ : ParG k) (hk : k < 2) :
    newRowStar wMat wTr wSig wPhi wPsi 3 k θ ⟨k, Nat.lt_succ_self k⟩ 3
      = (cholRec (cls wMat wTr) (gramG wMat wTr wSig wPhi k θ) k k)⁻¹ := by
  simp [newRowStar, used_later_w hk]

lemma newRow_L (k : ℕ) (θ : ParG k) (t : Fin (k + 1)) :
    newRowStar wMat wTr wSig wPhi wPsi 3 k θ t 0
      = cholRec (cls wMat wTr) (gramG wMat wTr wSig wPhi k θ) k t := by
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

/-- Row 1 of the limit parameters (read at any stage m ≥ 2): L_11 = λ_1 = 1, h = 0, no Ż coefficient. -/
lemma pg_row1 {m : ℕ} (hm : 2 ≤ m) :
    pg (wTs m) 0 1 1 = 1 ∧ pg (wTs m) 3 1 1 = 1 ∧ pg (wTs m) 1 1 0 = 0 ∧ pg (wTs m) 2 1 0 = 0 := by
  have h1 : 1 < m := by omega
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [pg_ts h1 (Nat.lt_succ_self 1), newRow_L 1 _, pivot_1]
  · rw [pg_ts h1 (Nat.lt_succ_self 1), newRow_lam 1 _ (by omega), pivot_1, inv_one]
  · rw [pg_ts h1 (by omega), newRow_h]
  · rw [pg_ts h1 (by omega), row1_c]

lemma zG_1_ts (ξ : Fin 2 → ℝ) : zG wMat wTr wSig wPhi 2 (wTs 2) ξ ⟨1, by omega⟩ = ξ ⟨1, by omega⟩ :=
  zG_1 (by omega) _ (pg_row1 le_rfl).1 (pg_row1 le_rfl).2.2.1 (pg_row1 le_rfl).2.2.2 ξ

lemma gram_22 : gramG wMat wTr wSig wPhi 2 (wTs 2) 2 2 = 1 := by
  simp only [gramG, inpM_2 _ le_rfl, zG_1_ts]
  rw [Programs.integral_coord_mul]
  simp

lemma gram_20 : gramG wMat wTr wSig wPhi 2 (wTs 2) 2 0 = 0 := by
  simp only [gramG, inpM_2 _ le_rfl, inpM_0, zG_1_ts, mul_one]
  exact Programs.integral_coord 2 _

lemma chol_20 : cholRec (cls wMat wTr) (gramG wMat wTr wSig wPhi 2 (wTs 2)) 2 0 = 0 := by
  rw [Programs.cholRec_lt_same _ _ (by omega) cls_02]
  simp [gram_20]

/-- The third pivot. -/
lemma pivot_2 : cholRec (cls wMat wTr) (gramG wMat wTr wSig wPhi 2 (wTs 2)) 2 2 = 1 := by
  rw [Programs.cholRec_diag]
  simp [Fin.sum_univ_succ, chol_20, cls_12, gram_22]

lemma row2_c : newRowStar wMat wTr wSig wPhi wPsi 3 2 (wTs 2) ⟨1, by omega⟩ 2 = 1 := by
  have hA : ∀ ξ : Fin 2 → ℝ, aRow wMat wTr (wTs 2) (stG wMat wTr wSig wPhi 2 (wTs 2) ξ) (eg ξ) 1 = ξ ⟨1, by omega⟩ := by
    intro ξ
    simp [aRow, (pg_row1 (le_refl 2)).2.2.1, opp_1, eg]
  have hz : ∀ ξ : Fin 2 → ℝ, zG wMat wTr wSig wPhi 2 (wTs 2) ξ 1 = ξ 1 := zG_1_ts
  simp [newRowStar, hA, hz, opp_2, inpM_2 _ (le_refl 2), chol_20, cls_12, cls_02, Programs.integral_coord_mul]

/-- Row 2 of the limit parameters at the horizon. -/
lemma pg_row2 : pg (wTs 3) 0 2 0 = 0 ∧ pg (wTs 3) 0 2 2 = 1 ∧ pg (wTs 3) 1 2 1 = 0 ∧ pg (wTs 3) 2 2 1 = 1 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [pg_ts (by omega) (by omega)]
    exact (newRow_L 2 _ _).trans chol_20
  · rw [pg_ts (by omega) (by omega)]
    exact (newRow_L 2 _ _).trans pivot_2
  · rw [pg_ts (by omega) (by omega)]
    exact newRow_h 2 _ _
  · rw [pg_ts (by omega) (by omega)]
    exact row2_c

/-- The limit G-var of the transposed reuse: Z2 = ξ2 + 1 (the Ż term c*_21 dir_1). -/
lemma zG_ts_2 (ξ : Fin 3 → ℝ) : zG wMat wTr wSig wPhi 3 (wTs 3) ξ ⟨2, by omega⟩ = ξ ⟨2, by omega⟩ + 1 :=
  zG_2 (by omega) _ pg_row2.1 pg_row2.2.2.1 (pg_row1 (by omega)).2.1 pg_row2.2.1 pg_row2.2.2.2 ξ

lemma integral_Z2 : ∫ ξ, zG wMat wTr wSig wPhi 3 (wTs 3) ξ ⟨2, by omega⟩ ∂(stdPi 3) = 1 := by
  simp only [zG_ts_2]
  have hi : Integrable (fun ξ : Fin 3 → ℝ => ξ ⟨2, by omega⟩) (stdPi 3) :=
    (Programs.memLp_coord (A := Fin 3) ⟨2, by omega⟩).integrable one_le_two
  rw [integral_add hi (integrable_const 1), Programs.integral_coord]
  simp

lemma pivots_ge (u : ℕ) (hu : u < 3) :
    1 ≤ cholRec (cls wMat wTr) (gramG wMat wTr wSig wPhi u (wTs u)) u u := by
  interval_cases u
  · exact pivot_0.ge
  · exact pivot_1.ge
  · exact pivot_2.ge

lemma abs_eg_le {a : ℕ} (e : Fin a → ℝ) : |eg e 1| ≤ ‖e‖ := by
  unfold eg
  split_ifs with h
  · exact (Real.norm_eq_abs _).symm.le.trans (norm_le_pi_norm e _)
  · simp

lemma eg_sub {a : ℕ} (e e' : Fin a → ℝ) : eg e 1 - eg e' 1 = eg (e - e') 1 := by
  unfold eg
  split_ifs <;> simp

/-- The inputs are regular in the moments (they do not read them) and the row, with any L ≥ 1 and g ≥ 1. -/
lemma qpl_wPhi (a : ℕ) (m₀ : Fin a → ℝ) (c : QC) (hL : 1 ≤ c.L) (hg : 1 ≤ c.g) :
    QPL (fun m u => wPhi a m u) m₀ c := by
  have h1 : ∀ x : ℝ, 0 ≤ x → 1 ≤ (1 + x) ^ c.g := fun x hx => one_le_pow₀ (by linarith)
  refine ⟨fun m e _ => ?_, fun m m' e e' _ _ => ?_⟩
  · simp only [wPhi]
    split_ifs
    · refine (abs_eg_le e).trans ?_
      calc ‖e‖ ≤ 1 + ‖e‖ := by linarith [norm_nonneg e]
        _ ≤ (1 + ‖e‖) ^ c.g := le_self_pow₀ (by linarith [norm_nonneg e]) (by omega)
        _ ≤ c.L * (1 + ‖e‖) ^ c.g := le_mul_of_one_le_left (by positivity) hL
    · rw [abs_one]
      exact one_le_mul_of_one_le_of_one_le hL (h1 _ (norm_nonneg e))
  · simp only [wPhi]
    split_ifs
    · have hK : 1 ≤ c.L * (1 + ‖e‖ + ‖e'‖) ^ c.p :=
        one_le_mul_of_one_le_of_one_le hL (one_le_pow₀ (by linarith [norm_nonneg e, norm_nonneg e']))
      rw [eg_sub]
      refine (abs_eg_le _).trans ?_
      calc ‖e - e'‖ ≤ ‖m - m'‖ + ‖e - e'‖ := by linarith [norm_nonneg (m - m')]
        _ ≤ _ := le_mul_of_one_le_left (by positivity) hK
    · rw [sub_self, abs_zero]
      have : 0 ≤ c.L := by linarith
      positivity

/-- The moments are 0. -/
lemma qpl_wPsi (a : ℕ) (m₀ : Fin a → ℝ) (c : QC) (hL : 0 ≤ c.L) : QPL (fun m u => wPsi a m u) m₀ c := by
  refine ⟨fun m e _ => ?_, fun m m' e e' _ _ => ?_⟩
  · simp only [wPsi, abs_zero]
    positivity
  · simp only [wPsi, sub_self, abs_zero]
    positivity

/-- The hypotheses of `netsor_master_rate` hold for the witness with lam = 1, and E Z2 = 1. -/
theorem netsor_master_rate_witness_hyps (Θ : ℝ) (K : ℕ) :
    (∀ u < 3, 1 ≤ cholRec (cls wMat wTr) (gramG wMat wTr wSig wPhi u (thetaStarG wMat wTr wSig wPhi wPsi 3 u)) u u) ∧
      PhiReg wPhi (fun _ => qCoord) Θ K ∧ PhiReg wPsi (fun _ => qCoord) Θ K ∧
      ∫ ξ, zG wMat wTr wSig wPhi 3 (thetaStarG wMat wTr wSig wPhi wPsi 3 3) ξ ⟨2, by omega⟩ ∂(stdPi 3) = 1 :=
  ⟨pivots_ge, fun a _ m₀ _ => qpl_wPhi a m₀ _ le_rfl le_rfl, fun a _ m₀ _ => qpl_wPsi a m₀ _ zero_le_one,
    integral_Z2⟩

end TensorEngine.RatesGen
