/- Rectangular-class Ż: the constant-profile witnesses. A `TwoUse` program on the constant channel profile 1 has the
   per-channel pivots 1, the pair coefficient 1/√dI and the block coefficient, Ż term and class coefficient κ = inD / dI
   (`TwoUse.const_witness`); the whole residual is built (Σ_b built = Σ_b E res² = inD · outD / dI), `rect_zdot_gain`
   holds with equality, and the second output summed over its channels has limit outD · κ, where gradient independence
   predicts 0. `rzSpec` (W transposed on the constant 1, then forward: κ = 1) is the instance `rect_zdot_witness`; its
   mirror with κ = dO / dI ≠ 1 is `WitnessT`. -/
import TensorEngine.Proofs.Blocks.RectZdot.Profile
import TensorEngine.Proofs.Blocks.RectZdot.Ray
import TensorEngine.Proofs.Blocks.RectZdot.RayExact

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

/-! ### The program -/

/-- Two classes (0: the dO side, 1: the dI side), one matrix W (class 1 → class 0): W used transposed on the constant 1
    (vector 0 = Wᵀ 1/√n_1, class 1), then forward on vector 0 (vector 1 = W Wᵀ 1/n_1, class 0): the Ż term of the
    forward use is the whole transposed input. -/
def rzP : CSpec where
  C := 2
  M := 1
  rowC := fun _ => 0
  colC := fun _ => 1
  mat := fun _ => 0
  tr := fun k => decide (k = 0)
  σ := fun _ => 1
  φ := fun k u => if k = 0 then 1 else if h : 0 < k then u ⟨0, h⟩ else 0

/-- The block sizes (dO, dI) of the witness. -/
def rzD (dO dI : ℕ) : Fin 2 → ℕ := ![dO, dI]

lemma rzD_le (dO dI : ℕ) : ∀ c, rzD dO dI c ≤ dO + dI := by
  intro c
  fin_cases c <;> simp [rzD]

/-- The witness as a block program (block size bound dO + dI). -/
abbrev rzSpec (dO dI : ℕ) (hO : 0 < dO) : Spec (dO + dI) := toBlock rzP (rzD dO dI) (by omega) (rzD_le dO dI)

section Rz

variable (dO dI : ℕ) (hO : 0 < dO)

lemma rzP_lip (k : ℕ) : ∃ L : NNReal, LipschitzWith L (rzP.φ k) := by
  refine ⟨1, ?_⟩
  by_cases hk : k = 0
  · subst hk
    exact (LipschitzWith.const 1).weaken bot_le
  · have hk' : 0 < k := Nat.pos_of_ne_zero hk
    have : rzP.φ k = fun u : Fin k → ℝ => u ⟨0, hk'⟩ := by
      funext u
      simp [rzP, hk, hk']
    rw [this]
    exact LipschitzWith.eval _

lemma rz_blockPL : BlockPL (rzSpec dO dI hO) := toBlock_blockPL rzP _ _ _ rzP_lip

/-- The witness is the two-use program on the constant channel profile 1. -/
lemma rz_twoUse : TwoUse (rzSpec dO dI hO) (fun _ => 1) where
  mat k := rfl
  tr1 := rfl
  σ0 := rfl
  σ1 := rfl
  Φ0 m u b := by simp [rzP]
  Φ1 m u b := by simp [rzP, CSpec.outC, CSpec.inC]
  nonneg b := zero_le_one

end Rz

/-! ### The constant profile -/

namespace TwoUse

variable {D : ℕ} {S : Spec D} (hu : TwoUse S (fun _ => 1)) (hPL : BlockPL S) (hlab : LabInj S)
include hu hPL hlab

/-- Every channel of the residual has the built part outD / dI. -/
lemma bBuilt_const (b : Fin (S.inD 1)) : bBuilt S 2 1 (S.chI 1 b) = (S.outD 1 : ℝ) / S.dI (S.mat 0) := by
  unfold bBuilt
  rw [Fin.sum_univ_succ, Fin.sum_univ_zero, add_zero]
  simp only [Fin.val_zero]
  rw [ite_eq_left hu.opp, Finset.sum_congr rfl fun a _ => by rw [hu.bProj1 hPL hlab a b]]
  simp only [div_pow, one_pow, Real.sq_sqrt (Nat.cast_nonneg _), Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul]
  ring

lemma integral_bRes_sq (b : Fin (S.inD 1)) :
    ∫ ξ : Fin (2 * (D * D)) → ℝ, bRes S 2 1 (S.chI 1 b) ξ ^ 2 ∂(stdPi (2 * (D * D)))
      = (S.outD 1 : ℝ) / S.dI (S.mat 0) := by
  have hb : ((S.chI 1 b : Fin D) : ℕ) < S.outD 0 := by
    rw [hu.outD0]
    exact b.isLt
  have h1 : ∀ ξ : Fin (2 * (D * D)) → ℝ, bRes S 2 1 (S.chI 1 b) ξ ^ 2
      = bGauss S 2 0 (S.chI 1 b) ξ * bGauss S 2 0 (S.chI 1 b) ξ := fun ξ => by
    rw [hu.bRes_gauss hPL hlab _ hb, sq]
  rw [integral_congr_ae (Filter.Eventually.of_forall h1), hu.integral_bGauss_sq hPL hlab _ hb]
  simp

/-- **The constant-profile witness.** The class pivot is 1, the class coefficient and the Ż term of every channel are
    κ = inD / dI w, the residual is wholly built, `rect_zdot_gain` holds with equality, and the second output summed
    over its channels has limit outD κ. -/
theorem const_witness (hd : 0 < S.dI (S.mat 0)) (hO : 0 < S.outD 1) (hm : 0 < S.inD 1) :
    cChol S 2 1 0 0 = 1 ∧ cZdotC S 2 1 0 = (S.inD 1 : ℝ) / S.dI (S.mat 0) ∧
    (∀ (a : Fin (S.outD 1)) (ξ : Fin (2 * (D * D)) → ℝ),
      bZdot S 2 1 (S.chO 1 a) ξ = (S.inD 1 : ℝ) / S.dI (S.mat 0)) ∧
    ∑ b : Fin (S.inD 1), bBuilt S 2 1 (S.chI 1 b) = (S.inD 1 : ℝ) * ((S.outD 1 : ℝ) / S.dI (S.mat 0)) ∧
    ∑ b : Fin (S.inD 1), ∫ ξ, bRes S 2 1 (S.chI 1 b) ξ ^ 2 ∂(stdPi (2 * (D * D)))
      = (S.inD 1 : ℝ) * ((S.outD 1 : ℝ) / S.dI (S.mat 0)) ∧
    (∑ a : Fin (S.outD 1), ∫ ξ, bZdot S 2 1 (S.chO 1 a) ξ ^ 2 ∂(stdPi (2 * (D * D)))) / S.outD 1
      = (S.inD 1 : ℝ) / S.dI (S.mat 1) * ((S.inD 1 : ℝ) / S.outD 1)
        * ((∑ b : Fin (S.inD 1), bBuilt S 2 1 (S.chI 1 b)) / S.inD 1) ∧
    blockLimit S 2 (fun r => ∑ a : Fin (S.outD 1), r 1 (S.chO 1 a))
      = (S.outD 1 : ℝ) * ((S.inD 1 : ℝ) / S.dI (S.mat 0)) := by
  have hO' : (S.outD 1 : ℝ) ≠ 0 := by exact_mod_cast hO.ne'
  have hm' : (S.inD 1 : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  have hd' : (S.dI (S.mat 0) : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
  have hc : cChol S 2 1 0 0 = 1 := by
    rw [hu.cChol0]
    simp [hO']
  have hbz : ∀ (a : Fin (S.outD 1)) (ξ : Fin (2 * (D * D)) → ℝ),
      bZdot S 2 1 (S.chO 1 a) ξ = (S.inD 1 : ℝ) / S.dI (S.mat 0) := fun a ξ => by
    rw [hu.bZdot1 hPL hlab hd a ξ, mul_one]
  have hsum : ∑ b : Fin (S.inD 1), bBuilt S 2 1 (S.chI 1 b) = (S.inD 1 : ℝ) * ((S.outD 1 : ℝ) / S.dI (S.mat 0)) := by
    rw [Finset.sum_congr rfl fun b _ => hu.bBuilt_const hPL hlab b]
    simp
  refine ⟨hc, ?_, hbz, hsum, ?_, ?_, ?_⟩
  · rw [hu.cZdotC0 hPL hlab hd hO (by rw [hc]; exact one_ne_zero), hc, mul_one]
  · rw [Finset.sum_congr rfl fun b _ => hu.integral_bRes_sq hPL hlab b]
    simp
  · simp only [hbz, integral_const, probReal_univ, smul_eq_mul, one_mul]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hsum, hu.mat 1]
    field_simp
  · have hκ : (S.inD 1 : ℝ) / S.dI (S.mat 0) ≠ 0 := div_ne_zero hm' hd'
    have h : ∀ a : Fin (S.outD 1), ∫ ξ : Fin (2 * (D * D)) → ℝ, blockZ S 2 ξ 1 (S.chO 1 a) ∂(stdPi (2 * (D * D)))
        = (S.inD 1 : ℝ) / S.dI (S.mat 0) := fun a => (hu.blockLimit1 hPL hlab hd a).trans (mul_one _)
    unfold blockLimit
    rw [integral_finsetSum _ fun a _ => Integrable.of_integral_ne_zero (by rw [h a]; exact hκ),
      Finset.sum_congr rfl fun a _ => h a, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

end TwoUse

section Rz

variable (dO dI : ℕ) (hO : 0 < dO)

/-- **The rectangular witness** (`rzSpec`: W used transposed on 1, then forward on its output; any block sizes
    dO, dI ≥ 1). The class coefficient is 1, the Ż term of every output channel is the transposed input 1, the residual
    is wholly built so `rect_zdot_gain` holds with equality, and the forward output summed over its dO channels has
    limit dO (gradient independence predicts 0). -/
theorem rect_zdot_witness (hI : 0 < dI) :
    BlockPL (rzSpec dO dI hO) ∧ BlockMomentFree (rzSpec dO dI hO) ∧ LabInj (rzSpec dO dI hO) ∧
    cChol (rzSpec dO dI hO) 2 1 0 0 = 1 ∧ (rzSpec dO dI hO).outD 1 = dO ∧ (rzSpec dO dI hO).inD 1 = dI ∧
    cZdotC (rzSpec dO dI hO) 2 1 0 = 1 ∧
    (∀ (a : Fin ((rzSpec dO dI hO).outD 1)) (ξ : Fin (2 * ((dO + dI) * (dO + dI))) → ℝ),
      bZdot (rzSpec dO dI hO) 2 1 ((rzSpec dO dI hO).chO 1 a) ξ = 1) ∧
    ∑ b : Fin ((rzSpec dO dI hO).inD 1), bBuilt (rzSpec dO dI hO) 2 1 ((rzSpec dO dI hO).chI 1 b) = dO ∧
    ∑ b : Fin ((rzSpec dO dI hO).inD 1),
      ∫ ξ, bRes (rzSpec dO dI hO) 2 1 ((rzSpec dO dI hO).chI 1 b) ξ ^ 2 ∂(stdPi (2 * ((dO + dI) * (dO + dI)))) = dO ∧
    (∑ a : Fin ((rzSpec dO dI hO).outD 1), ∫ ξ, bZdot (rzSpec dO dI hO) 2 1 ((rzSpec dO dI hO).chO 1 a) ξ ^ 2
        ∂(stdPi (2 * ((dO + dI) * (dO + dI))))) / dO
      = (dI : ℝ) / dI * ((dI : ℝ) / dO)
        * ((∑ b : Fin ((rzSpec dO dI hO).inD 1), bBuilt (rzSpec dO dI hO) 2 1 ((rzSpec dO dI hO).chI 1 b)) / dI) ∧
    blockLimit (rzSpec dO dI hO) 2
      (fun r => ∑ a : Fin ((rzSpec dO dI hO).outD 1), r 1 ((rzSpec dO dI hO).chO 1 a)) = dO := by
  have hu := rz_twoUse dO dI hO
  have hd : 0 < (rzSpec dO dI hO).dI ((rzSpec dO dI hO).mat 0) := hI
  obtain ⟨c1, c2, c3, c4, c5, c6, c7⟩ := hu.const_witness (rz_blockPL dO dI hO) (labInj_mk') hd hO hI
  have hκ := hu.kappa_one rfl hd
  have h1 : (dI : ℝ) ≠ 0 := by positivity
  have h2 : (dO : ℝ) * dI / dI = dO := by field_simp
  refine ⟨rz_blockPL dO dI hO, toBlock_momentFree _ _ _ _, labInj_mk', c1, rfl, rfl, c2.trans hκ,
    fun a ξ => (c3 a ξ).trans hκ, c4.trans ?_, c5.trans ?_, c6, c7.trans ?_⟩
  · show (dI : ℝ) * (dO / dI) = dO
    field_simp
  · show (dI : ℝ) * (dO / dI) = dO
    field_simp
  · rw [hκ, mul_one]
    rfl

end Rz

end TensorEngine.Blocks
