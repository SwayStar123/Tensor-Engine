/- Rectangular-class Ż: the transposed witness. `rtSpec` (W forward on the constant 1, then transposed on that output)
   is the mirror of `rzSpec`: the Ż term of the transposed use carries the factor inD / dI w = dO / dI ≠ 1 of
   `rect_zdot_gain`, which the forward-first witnesses (inD / dI w = 1) do not exercise. Every per-channel quantity is
   computed from the first-use rows of `RectZdot/FirstUse.lean`: the pair coefficient is 1/√dI, the block coefficient
   and the Ż term dO / dI, the class pivot 1 and the class coefficient dO / dI, the whole residual is built
   (Σ_b built = Σ_b E res² = dO), the gain holds with equality, and the observable (the transposed output summed over
   its dI channels) has limit dO, where gradient independence predicts 0. -/
import TensorEngine.Proofs.Blocks.RectZdot.Profile
import TensorEngine.Proofs.Blocks.RectZdot.Witness

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

/-! ### The program -/

/-- `rzP` with the orientations swapped: W ((m dO) × (m dI)) forward on the constant 1 (vector 0, dO channels), then
    transposed on vector 0 (vector 1 = Wᵀ W 1 / (m dI), dI channels). -/
def rtP : CSpec := { rzP with tr := fun k => decide (k = 1) }

/-- The witness as a block program (block size bound dO + dI). -/
abbrev rtSpec (dO dI : ℕ) (hO : 0 < dO) : Spec (dO + dI) :=
  toBlock rtP (rzD dO dI) (by omega) (rzD_le dO dI)

/-- Use 0 is the matrix forward on the constant 1; use 1 is the matrix transposed on the channels of vector 0. -/
structure FwdTr {D : ℕ} (S : Spec D) : Prop where
  mat : ∀ k, S.mat k = S.mat 0
  tr0 : S.tr 0 = false
  tr1 : S.tr 1 = true
  σ0 : S.σ 0 = 1
  σ1 : S.σ 1 = 1
  Φ0 : ∀ m u (b : Fin D), S.Φ 0 m u b = 1
  Φ1 : ∀ m (u : Fin 1 → Fin D → ℝ) (b : Fin D), S.Φ 1 m u b = u 0 b

section Rt

variable (dO dI : ℕ) (hO : 0 < dO)

lemma rt_blockPL : BlockPL (rtSpec dO dI hO) := by
  intro k
  refine ⟨fun b => ?_, PLx.const 0⟩
  show PLx (fun v : Fin (k + k * (dO + dI)) → ℝ => rtP.φ k (fun t : Fin k =>
    if rtP.outC t = rtP.inC k then viewB v t b else 0))
  by_cases hk : k = 0
  · subst hk
    exact PLx.const _
  · have hk' : 0 < k := Nat.pos_of_ne_zero hk
    have : ∀ v : Fin (k + k * (dO + dI)) → ℝ, rtP.φ k (fun t : Fin k =>
        if rtP.outC t = rtP.inC k then viewB v t b else 0)
        = if rtP.outC 0 = rtP.inC k then v (Fin.natAdd k (finProdFinEquiv (⟨0, hk'⟩, b))) else 0 := by
      intro v
      simp [rtP, rzP, hk, hk']
      rfl
    simp_rw [this]
    by_cases hc : rtP.outC 0 = rtP.inC k
    · simp only [hc, ite_true]
      exact PLx.coord _
    · simp only [hc, ite_false]
      exact PLx.const _

lemma rt_labInj : LabInj (rtSpec dO dI hO) := by
  intro w w' a a' b b' h
  have h1 := finProdFinEquiv.injective h
  have h2 := finProdFinEquiv.injective (Prod.mk.inj h1).1
  exact ⟨(Prod.mk.inj h2).1, (Prod.mk.inj h2).2, (Prod.mk.inj h1).2⟩

lemma rt_momentFree : BlockMomentFree (rtSpec dO dI hO) := fun _ _ _ _ _ => rfl

/-- The witness is the forward-then-transposed program on the constant 1. -/
lemma rt_fwdTr : FwdTr (rtSpec dO dI hO) where
  mat k := rfl
  tr0 := rfl
  tr1 := rfl
  σ0 := rfl
  σ1 := rfl
  Φ0 m u b := by simp [rtP, rzP]
  Φ1 m u b := by simp [rtP, rzP, CSpec.outC, CSpec.inC]

end Rt

/-! ### Forward on the constant 1, then transposed on its output -/

namespace FwdTr

variable {D : ℕ} {S : Spec D} (hu : FwdTr S)
include hu

lemma outD0 : S.outD 0 = S.dO (S.mat 0) := by simp [Spec.outD, hu.tr0]

lemma inD0 : S.inD 0 = S.dI (S.mat 0) := by simp [Spec.inD, hu.tr0]

lemma outD1 : S.outD 1 = S.dI (S.mat 0) := by simp [Spec.outD, hu.tr1, hu.mat 1]

lemma inD1 : S.inD 1 = S.dO (S.mat 0) := by simp [Spec.inD, hu.tr1, hu.mat 1]

lemma opp : OppUse S 0 1 := by
  show cls S.mat S.tr 0 = oppClass S.mat S.tr 1
  rw [cls_eq_opp_iff]
  exact ⟨(hu.mat 1).symm, by simp [hu.tr0, hu.tr1]⟩

lemma first1 : ∀ s < 1, cls S.mat S.tr s ≠ cls S.mat S.tr 1 := by
  intro s hs h
  obtain rfl : s = 0 := by omega
  have := ((cls_eq_iff S.mat S.tr).1 h).2
  simp [hu.tr0, hu.tr1] at this

lemma bInp0 (b : Fin D) (ξ : Fin (2 * (D * D)) → ℝ) : bInp S 2 0 b ξ = 1 := by
  unfold bInp
  rw [hu.σ0, hu.Φ0, one_mul]

lemma bInp1 (b : Fin D) (ξ : Fin (2 * (D * D)) → ℝ) :
    bInp S 2 1 b ξ = asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (2 * (D * D)) (rθ S 2) ξ) 0 b := by
  unfold bInp
  rw [hu.σ1, hu.Φ1, one_mul]
  rfl

lemma bChol0 (b : Fin D) : bChol S 2 b 0 0 = 1 := by
  unfold bChol
  rw [cholRec_diag]
  simp [bGram, hu.bInp0]

lemma bDir0 (b : Fin D) (ξ : Fin (2 * (D * D)) → ℝ) : bDir S 2 b ξ 0 = 1 := by
  rw [bDir]
  simp [hu.bChol0, hu.bInp0]

/-- The pivot of a pair of use 0. -/
lemma pg0 (hPL : BlockPL S) (hlab : LabInj S) (a b : Fin D) :
    GenX.pg (rθ S 2) 0 (eIdx 0 a b) (eIdx 0 a b)
      = if (a : ℕ) < S.outD 0 ∧ (b : ℕ) < S.inD 0 then (Real.sqrt (S.dI (S.mat 0)))⁻¹ else 0 := by
  rw [pg_first_pair S hPL hlab (by norm_num) (first_zero S) a b, hu.bChol0]
  split_ifs <;> ring

/-- The rows of use 0 are Gaussian. -/
lemma zG0 (hPL : BlockPL S) (hlab : LabInj S) (a b : Fin D) (ξ : Fin (2 * (D * D)) → ℝ) :
    rd (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (2 * (D * D)) (rθ S 2) ξ) (eIdx 0 a b)
      = (if (a : ℕ) < S.outD 0 ∧ (b : ℕ) < S.inD 0 then (Real.sqrt (S.dI (S.mat 0)))⁻¹ else 0)
        * rd ξ (eIdx 0 a b) := by
  rw [zG_eq_eGauss S hPL hlab (by norm_num) (nopp_zero S) a b ξ, eGauss_first S hlab (by norm_num) a b (first_zero S) ξ,
    hu.pg0 hPL hlab]

/-- For an output channel of use 0, the input of use 1 is the Gaussian part of use 0 over its input channels. -/
lemma bInp1_gauss (hPL : BlockPL S) (hlab : LabInj S) (b : Fin D) (hb : (b : ℕ) < S.outD 0)
    (ξ : Fin (2 * (D * D)) → ℝ) :
    bInp S 2 1 b ξ = ∑ c : Fin (S.inD 0), (Real.sqrt (S.dI (S.mat 0)))⁻¹ * rd ξ (eIdx 0 b (S.chI 0 c)) := by
  rw [hu.bInp1]
  have h1 : ∀ c : Fin D, rd (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (2 * (D * D)) (rθ S 2) ξ) (eIdx 0 b c)
      = if (c : ℕ) < S.inD 0 then (Real.sqrt (S.dI (S.mat 0)))⁻¹ * rd ξ (eIdx 0 b c) else 0 := by
    intro c
    rw [hu.zG0 hPL hlab]
    by_cases hc : (c : ℕ) < S.inD 0
    · simp [hb, hc]
    · simp [hc]
  show ∑ c : Fin D, rd (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (2 * (D * D)) (rθ S 2) ξ) (eIdx 0 b c) = _
  rw [Finset.sum_congr rfl fun c _ => h1 c,
    sum_fin_pad (S.inD 0) (S.inD_le 0) fun c => (Real.sqrt (S.dI (S.mat 0)))⁻¹ * rd ξ (eIdx 0 b c)]

lemma bGauss0 (hPL : BlockPL S) (hlab : LabInj S) (b : Fin D) (hb : (b : ℕ) < S.outD 0)
    (ξ : Fin (2 * (D * D)) → ℝ) :
    bGauss S 2 0 b ξ = ∑ c : Fin (S.inD 0), (Real.sqrt (S.dI (S.mat 0)))⁻¹ * rd ξ (eIdx 0 b (S.chI 0 c)) := by
  unfold bGauss
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [eGauss_first S hlab (by norm_num) b (S.chI 0 c) (first_zero S), hu.pg0 hPL hlab, ite_eq_left ⟨hb, c.isLt⟩]

lemma bRes_gauss (hPL : BlockPL S) (hlab : LabInj S) (b : Fin D) (hb : (b : ℕ) < S.outD 0)
    (ξ : Fin (2 * (D * D)) → ℝ) : bRes S 2 1 b ξ = bGauss S 2 0 b ξ := by
  rw [bRes_first S hu.first1, hu.bInp1_gauss hPL hlab b hb, hu.bGauss0 hPL hlab b hb]

/-- The projection of the channel residual of use 1 on the Gaussian of the pair of use 0 at the same channels. -/
lemma bProj1 (hPL : BlockPL S) (hlab : LabInj S) (a : Fin (S.outD 1)) (b : Fin (S.inD 1)) :
    bProj S 2 1 0 (S.chO 1 a) (S.chI 1 b) = (Real.sqrt (S.dI (S.mat 0)))⁻¹ := by
  have hb : ((S.chI 1 b : Fin D) : ℕ) < S.outD 0 := by
    rw [hu.outD0, ← hu.inD1]
    exact b.isLt
  have ha : (a : ℕ) < S.inD 0 := by
    rw [hu.inD0, ← hu.outD1]
    exact a.isLt
  have hc : S.chO 1 a = S.chI 0 ⟨a, ha⟩ := Fin.ext rfl
  unfold bProj
  have h1 : ∀ ξ : Fin (2 * (D * D)) → ℝ, rd ξ (eIdx 0 (S.chI 1 b) (S.chO 1 a)) * bRes S 2 1 (S.chI 1 b) ξ
      = rd ξ (eIdx 0 (S.chI 1 b) (S.chI 0 ⟨a, ha⟩)) * ∑ c : Fin (S.inD 0),
        (Real.sqrt (S.dI (S.mat 0)))⁻¹ * rd ξ (eIdx 0 (S.chI 1 b) (S.chI 0 c)) := fun ξ => by
    rw [bRes_first S hu.first1, hu.bInp1_gauss hPL hlab _ hb, hc]
  simp_rw [h1]
  exact integral_rd_mul_lin (N := 2 * (D * D)) Finset.univ (fun _ : Fin (S.inD 0) => (Real.sqrt (S.dI (S.mat 0)))⁻¹)
    (fun c => eIdx 0 (S.chI 1 b) (S.chI 0 c)) ⟨a, ha⟩ (Finset.mem_univ _)
    (fun c _ c' _ h => Fin.ext (Fin.ext_iff.1 (Fin.castLE_injective _ (eIdx_injective h).2.2)))
    (fun c _ => eIdx_lt (by norm_num) _ _)

/-- The block coefficient is inD / dI w = dO / dI: the factor of `rect_zdot_gain`. -/
lemma bZdotC1 (hPL : BlockPL S) (hlab : LabInj S) (hd : 0 < S.dI (S.mat 0)) (a : Fin (S.outD 1)) :
    bZdotC S 2 1 0 (S.chO 1 a) = (S.dO (S.mat 0) : ℝ) / S.dI (S.mat 0) := by
  rw [(rect_zdot_coef S hPL hlab (by norm_num : 1 < 2) a).2 0 (by norm_num) hu.opp]
  simp only [hu.bProj1 hPL hlab a, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hd' : (0 : ℝ) < S.dI (S.mat 0) := by exact_mod_cast hd
  have hs := Real.sq_sqrt hd'.le
  have hp : 0 < Real.sqrt (S.dI (S.mat 0)) := Real.sqrt_pos.2 hd'
  rw [hu.inD1, hu.mat 1]
  field_simp
  rw [hs]

/-- The Ż term of channel a of use 1 is dO / dI. -/
lemma bZdot1 (hPL : BlockPL S) (hlab : LabInj S) (hd : 0 < S.dI (S.mat 0)) (a : Fin (S.outD 1))
    (ξ : Fin (2 * (D * D)) → ℝ) : bZdot S 2 1 (S.chO 1 a) ξ = (S.dO (S.mat 0) : ℝ) / S.dI (S.mat 0) := by
  rw [(rect_zdot_coef S hPL hlab (by norm_num : 1 < 2) a).1 ξ, Fin.sum_univ_one]
  show (if OppUse S 0 1 then bZdotC S 2 1 0 (S.chO 1 a) * bDir S 2 (S.chO 1 a) ξ 0 else 0) = _
  rw [ite_eq_left hu.opp, hu.bZdotC1 hPL hlab hd, hu.bDir0, mul_one]

/-! ### The class-normalised quantities -/

lemma cChol0 (hO : 0 < S.outD 1) : cChol S 2 1 0 0 = 1 := by
  unfold cChol
  rw [cholRec_diag]
  have hO' : (S.outD 1 : ℝ) ≠ 0 := by exact_mod_cast hO.ne'
  simp [cGram, hu.bInp0, hO']

lemma integral_bGauss_sq (hPL : BlockPL S) (hlab : LabInj S) (hd : 0 < S.dI (S.mat 0)) (b : Fin D)
    (hb : (b : ℕ) < S.outD 0) :
    ∫ ξ, bGauss S 2 0 b ξ * bGauss S 2 0 b ξ ∂(stdPi (2 * (D * D))) = 1 := by
  simp_rw [hu.bGauss0 hPL hlab b hb]
  rw [integral_lin_mul_lin (N := 2 * (D * D)) Finset.univ (fun _ : Fin (S.inD 0) => (Real.sqrt (S.dI (S.mat 0)))⁻¹)
    (fun _ : Fin (S.inD 0) => (Real.sqrt (S.dI (S.mat 0)))⁻¹) (fun c => eIdx 0 b (S.chI 0 c))
    (fun c _ c' _ h => Fin.ext (Fin.ext_iff.1 (Fin.castLE_injective _ (eIdx_injective h).2.2)))
    (fun c _ => eIdx_lt (by norm_num) _ _)]
  have hd' : (0 : ℝ) < S.dI (S.mat 0) := by exact_mod_cast hd
  have hs := Real.mul_self_sqrt hd'.le
  have hp : 0 < Real.sqrt (S.dI (S.mat 0)) := Real.sqrt_pos.2 hd'
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hu.inD0]
  field_simp
  exact (Real.sq_sqrt hd'.le).symm

/-- The class coefficient is dO / dI, not the class pivot 1. -/
lemma cZdotC0 (hPL : BlockPL S) (hlab : LabInj S) (hd : 0 < S.dI (S.mat 0)) :
    cZdotC S 2 1 0 = (S.dO (S.mat 0) : ℝ) / S.dI (S.mat 0) := by
  have hb : ∀ b : Fin (S.inD 1), ((S.chI 1 b : Fin D) : ℕ) < S.outD 0 := fun b => by
    rw [hu.outD0, ← hu.inD1]
    exact b.isLt
  have hO : 0 < S.outD 1 := by rw [hu.outD1]; exact hd
  have hC := hu.cChol0 hO
  have hterm : ∀ b : Fin (S.inD 1),
      ∫ ξ, cXi S 2 1 (S.chI 1 b) ξ 0 * bRes S 2 1 (S.chI 1 b) ξ ∂(stdPi (2 * (D * D))) = 1 := by
    intro b
    have h1 : ∀ ξ : Fin (2 * (D * D)) → ℝ, cXi S 2 1 (S.chI 1 b) ξ 0 * bRes S 2 1 (S.chI 1 b) ξ
        = bGauss S 2 0 (S.chI 1 b) ξ * bGauss S 2 0 (S.chI 1 b) ξ := fun ξ => by
      rw [TwoUse.cXi0, hu.bRes_gauss hPL hlab _ (hb b), hC, hu.mat 1, hu.outD1]
      have hd' : (0 : ℝ) < S.dI (S.mat 0) := by exact_mod_cast hd
      have hp : 0 < Real.sqrt (S.dI (S.mat 0)) := Real.sqrt_pos.2 hd'
      field_simp
    simp_rw [h1]
    exact hu.integral_bGauss_sq hPL hlab hd _ (hb b)
  unfold cZdotC
  rw [Finset.sum_congr rfl fun b _ => hterm b, hu.mat 1, hu.outD1]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hu.inD1, mul_one]
  have hd' : (0 : ℝ) < S.dI (S.mat 0) := by exact_mod_cast hd
  have hs := Real.mul_self_sqrt hd'.le
  rw [hs]

end FwdTr

/-! ### The witness -/

section Rt

variable (dO dI : ℕ) (hO : 0 < dO)

lemma rt_outD1 : (rtSpec dO dI hO).outD 1 = dI := rfl

lemma rt_inD1 : (rtSpec dO dI hO).inD 1 = dO := rfl

lemma rt_dO0 : (rtSpec dO dI hO).dO ((rtSpec dO dI hO).mat 0) = dO := rfl

lemma rt_dI0 : (rtSpec dO dI hO).dI ((rtSpec dO dI hO).mat 0) = dI := rfl

lemma rt_card_in1 : (Finset.univ : Finset (Fin ((rtSpec dO dI hO).inD 1))).card = dO := by
  rw [Finset.card_fin]
  rfl

lemma rt_card_out1 : (Finset.univ : Finset (Fin ((rtSpec dO dI hO).outD 1))).card = dI := by
  rw [Finset.card_fin]
  rfl

lemma rt_bBuilt (hPL : BlockPL (rtSpec dO dI hO)) (hlab : LabInj (rtSpec dO dI hO)) (hI : 0 < dI)
    (b : Fin ((rtSpec dO dI hO).inD 1)) :
    bBuilt (rtSpec dO dI hO) 2 1 ((rtSpec dO dI hO).chI 1 b) = 1 := by
  unfold bBuilt
  rw [Fin.sum_univ_succ, Fin.sum_univ_zero, add_zero]
  simp only [Fin.val_zero]
  rw [ite_eq_left (rt_fwdTr dO dI hO).opp,
    Finset.sum_congr rfl fun a _ => by rw [(rt_fwdTr dO dI hO).bProj1 hPL hlab a b, rt_dI0],
    Finset.sum_const, rt_card_out1, nsmul_eq_mul, inv_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
  have : (dI : ℝ) ≠ 0 := by positivity
  field_simp

lemma rt_sum_bBuilt (hPL : BlockPL (rtSpec dO dI hO)) (hlab : LabInj (rtSpec dO dI hO)) (hI : 0 < dI) :
    ∑ b : Fin ((rtSpec dO dI hO).inD 1), bBuilt (rtSpec dO dI hO) 2 1 ((rtSpec dO dI hO).chI 1 b) = dO := by
  rw [Finset.sum_congr rfl fun b _ => rt_bBuilt dO dI hO hPL hlab hI b, Finset.sum_const, rt_card_in1,
    nsmul_eq_mul, mul_one]

lemma rt_sum_int_bRes_sq (hPL : BlockPL (rtSpec dO dI hO)) (hlab : LabInj (rtSpec dO dI hO)) (hI : 0 < dI) :
    ∑ b : Fin ((rtSpec dO dI hO).inD 1), ∫ ξ : Fin (2 * ((dO + dI) * (dO + dI))) → ℝ,
      bRes (rtSpec dO dI hO) 2 1 ((rtSpec dO dI hO).chI 1 b) ξ ^ 2 ∂(stdPi (2 * ((dO + dI) * (dO + dI)))) = dO := by
  have hu := rt_fwdTr dO dI hO
  have : ∀ b : Fin ((rtSpec dO dI hO).inD 1), ∫ ξ : Fin (2 * ((dO + dI) * (dO + dI))) → ℝ,
      bRes (rtSpec dO dI hO) 2 1 ((rtSpec dO dI hO).chI 1 b) ξ ^ 2 ∂(stdPi (2 * ((dO + dI) * (dO + dI)))) = 1 :=
    fun b => by
    have hb : (((rtSpec dO dI hO).chI 1 b : Fin (dO + dI)) : ℕ) < (rtSpec dO dI hO).outD 0 := by
      rw [hu.outD0, ← hu.inD1]
      exact b.isLt
    have h1 : ∀ ξ : Fin (2 * ((dO + dI) * (dO + dI))) → ℝ,
        bRes (rtSpec dO dI hO) 2 1 ((rtSpec dO dI hO).chI 1 b) ξ ^ 2
        = bGauss (rtSpec dO dI hO) 2 0 ((rtSpec dO dI hO).chI 1 b) ξ
          * bGauss (rtSpec dO dI hO) 2 0 ((rtSpec dO dI hO).chI 1 b) ξ := fun ξ => by
      rw [hu.bRes_gauss hPL hlab _ hb, sq]
    rw [integral_congr_ae (Filter.Eventually.of_forall h1)]
    exact hu.integral_bGauss_sq hPL hlab hI _ hb
  rw [Finset.sum_congr rfl fun b _ => this b, Finset.sum_const, rt_card_in1, nsmul_eq_mul, mul_one]

/-- The limit of the transposed output summed over its dI channels: dI times the Ż term dO / dI. -/
lemma rt_blockLimit (hPL : BlockPL (rtSpec dO dI hO)) (hlab : LabInj (rtSpec dO dI hO)) (hI : 0 < dI) :
    blockLimit (rtSpec dO dI hO) 2
      (fun r => ∑ a : Fin ((rtSpec dO dI hO).outD 1), r 1 ((rtSpec dO dI hO).chO 1 a)) = dO := by
  have hu := rt_fwdTr dO dI hO
  have hz : ∀ (a : Fin ((rtSpec dO dI hO).outD 1)) (ξ : Fin (2 * ((dO + dI) * (dO + dI))) → ℝ),
      bZdot (rtSpec dO dI hO) 2 1 ((rtSpec dO dI hO).chO 1 a) ξ = (dO : ℝ) / dI :=
    fun a ξ => hu.bZdot1 hPL hlab (show 0 < (rtSpec dO dI hO).dI ((rtSpec dO dI hO).mat 0) from hI) a ξ
  have h : ∀ a : Fin ((rtSpec dO dI hO).outD 1), ∫ ξ : Fin (2 * ((dO + dI) * (dO + dI))) → ℝ,
      blockZ (rtSpec dO dI hO) 2 ξ 1 ((rtSpec dO dI hO).chO 1 a) ∂(stdPi (2 * ((dO + dI) * (dO + dI))))
      = (dO : ℝ) / dI := fun a => by
    refine (blockLimit_gen (rtSpec dO dI hO) hPL hlab (by norm_num : 1 < 2) hu.first1 a ?_).trans ?_
    · simp only [hz]
      exact integrable_const _
    · simp [hz]
  unfold blockLimit
  have hne : (dO : ℝ) / dI ≠ 0 := by positivity
  rw [integral_finsetSum _ fun a _ => Integrable.of_integral_ne_zero (by rw [h a]; exact hne),
    Finset.sum_congr rfl fun a _ => h a, Finset.sum_const, rt_card_out1, nsmul_eq_mul]
  have : (dI : ℝ) ≠ 0 := by positivity
  field_simp

/-- **The transposed witness** (`rtSpec`: W used forward on 1, then transposed on its output; any block sizes
    dO, dI ≥ 1). The class pivot is 1, the Ż term of every output channel and the class coefficient are dO / dI, the
    residual is wholly built, `rect_zdot_gain` holds with equality at inD / dI w = dO / dI ≠ 1 (for dO ≠ dI), and the
    transposed output summed over its dI channels has limit dO (gradient independence predicts 0). -/
theorem rect_zdot_witness_tr (hI : 0 < dI) :
    BlockPL (rtSpec dO dI hO) ∧ BlockMomentFree (rtSpec dO dI hO) ∧ LabInj (rtSpec dO dI hO) ∧
    cChol (rtSpec dO dI hO) 2 1 0 0 = 1 ∧ (rtSpec dO dI hO).outD 1 = dI ∧ (rtSpec dO dI hO).inD 1 = dO ∧
    cZdotC (rtSpec dO dI hO) 2 1 0 = (dO : ℝ) / dI ∧
    (∀ (a : Fin ((rtSpec dO dI hO).outD 1)) (ξ : Fin (2 * ((dO + dI) * (dO + dI))) → ℝ),
      bZdot (rtSpec dO dI hO) 2 1 ((rtSpec dO dI hO).chO 1 a) ξ = (dO : ℝ) / dI) ∧
    ∑ b : Fin ((rtSpec dO dI hO).inD 1), bBuilt (rtSpec dO dI hO) 2 1 ((rtSpec dO dI hO).chI 1 b) = dO ∧
    ∑ b : Fin ((rtSpec dO dI hO).inD 1),
      ∫ ξ, bRes (rtSpec dO dI hO) 2 1 ((rtSpec dO dI hO).chI 1 b) ξ ^ 2 ∂(stdPi (2 * ((dO + dI) * (dO + dI)))) = dO ∧
    (∑ a : Fin ((rtSpec dO dI hO).outD 1), ∫ ξ, bZdot (rtSpec dO dI hO) 2 1 ((rtSpec dO dI hO).chO 1 a) ξ ^ 2
        ∂(stdPi (2 * ((dO + dI) * (dO + dI))))) / dI
      = (dO : ℝ) / dI * ((dO : ℝ) / dI)
        * ((∑ b : Fin ((rtSpec dO dI hO).inD 1), bBuilt (rtSpec dO dI hO) 2 1 ((rtSpec dO dI hO).chI 1 b)) / dO) ∧
    blockLimit (rtSpec dO dI hO) 2
      (fun r => ∑ a : Fin ((rtSpec dO dI hO).outD 1), r 1 ((rtSpec dO dI hO).chO 1 a)) = dO := by
  have hu := rt_fwdTr dO dI hO
  have hPL := rt_blockPL dO dI hO
  have hlab := rt_labInj dO dI hO
  have hd : 0 < (rtSpec dO dI hO).dI ((rtSpec dO dI hO).mat 0) := hI
  have hbz : ∀ (a : Fin ((rtSpec dO dI hO).outD 1)) (ξ : Fin (2 * ((dO + dI) * (dO + dI))) → ℝ),
      bZdot (rtSpec dO dI hO) 2 1 ((rtSpec dO dI hO).chO 1 a) ξ = (dO : ℝ) / dI :=
    fun a ξ => hu.bZdot1 hPL hlab hd a ξ
  have hsum := rt_sum_bBuilt dO dI hO hPL hlab hI
  refine ⟨hPL, rt_momentFree dO dI hO, hlab, hu.cChol0 hI, rfl, rfl, hu.cZdotC0 hPL hlab hd, hbz, hsum,
    rt_sum_int_bRes_sq dO dI hO hPL hlab hI, ?_, rt_blockLimit dO dI hO hPL hlab hI⟩
  simp only [hbz, integral_const, probReal_univ, smul_eq_mul, one_mul]
  rw [Finset.sum_const, rt_card_out1, nsmul_eq_mul, hsum]
  have h1 : (dI : ℝ) ≠ 0 := by positivity
  have h2 : (dO : ℝ) ≠ 0 := by positivity
  field_simp

end Rt

end TensorEngine.Blocks
