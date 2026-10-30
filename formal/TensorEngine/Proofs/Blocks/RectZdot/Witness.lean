/- Rectangular-class Ż: the rectangular witness. `rzSpec` (W transposed on the constant 1, then forward on that output)
   is the instance of `TwoUse` (`RectZdot/Profile.lean`) with the constant profile 1, so the per-channel pivots, the
   pair coefficient 1/√dI, the block coefficient, the Ż term, the class pivot and class coefficient are the
   `TwoUse` lemmas at cp = 1. What remains is the Bessel bookkeeping (the whole residual is built, Σ_b built = Σ_b
   E res² = dO, the gain with equality) and the observable: the limit of the forward output summed over its dO
   channels is dO, the sum of the per-channel limits `TwoUse.blockLimit1`. -/
import TensorEngine.Proofs.Blocks.RectZdot.Profile
import TensorEngine.Proofs.Blocks.RectZdot.Ray

set_option linter.deprecated false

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

lemma rz_Φ0 (μ : Fin 0 → ℝ) (u : Fin 0 → Fin (dO + dI) → ℝ) (b : Fin (dO + dI)) :
    (rzSpec dO dI hO).Φ 0 μ u b = 1 := by
  simp [rzSpec, toBlock, rzP]

lemma rz_Φ1 (μ : Fin 1 → ℝ) (u : Fin 1 → Fin (dO + dI) → ℝ) (b : Fin (dO + dI)) :
    (rzSpec dO dI hO).Φ 1 μ u b = u 0 b := by
  simp [rzSpec, toBlock, rzP, CSpec.outC, CSpec.inC]

lemma rz_labInj : LabInj (rzSpec dO dI hO) := by
  intro w w' a a' b b' h
  have h1 := finProdFinEquiv.injective h
  have h2 := finProdFinEquiv.injective (Prod.mk.inj h1).1
  exact ⟨(Prod.mk.inj h2).1, (Prod.mk.inj h2).2, (Prod.mk.inj h1).2⟩

lemma rz_momentFree : BlockMomentFree (rzSpec dO dI hO) := fun _ _ _ _ _ => rfl

lemma rz_blockPL : BlockPL (rzSpec dO dI hO) := by
  intro k
  refine ⟨fun b => ?_, PLx.const 0⟩
  show PLx (fun v : Fin (k + k * (dO + dI)) → ℝ => rzP.φ k (fun t : Fin k =>
    if rzP.outC t = rzP.inC k then viewB v t b else 0))
  by_cases hk : k = 0
  · subst hk
    exact PLx.const _
  · have hk' : 0 < k := Nat.pos_of_ne_zero hk
    have : ∀ v : Fin (k + k * (dO + dI)) → ℝ, rzP.φ k (fun t : Fin k =>
        if rzP.outC t = rzP.inC k then viewB v t b else 0)
        = if rzP.outC 0 = rzP.inC k then v (Fin.natAdd k (finProdFinEquiv (⟨0, hk'⟩, b))) else 0 := by
      intro v
      simp [rzP, hk, hk']
      rfl
    simp_rw [this]
    by_cases hc : rzP.outC 0 = rzP.inC k
    · simp only [hc, if_true]
      exact PLx.coord _
    · simp only [hc, if_false]
      exact PLx.const _

/-- The witness is the two-use program on the constant channel profile 1. -/
lemma rz_twoUse : TwoUse (rzSpec dO dI hO) (fun _ => 1) where
  mat k := rfl
  tr0 := rfl
  tr1 := rfl
  σ0 := rfl
  σ1 := rfl
  Φ0 m u b := rz_Φ0 dO dI hO m u b
  Φ1 m u b := rz_Φ1 dO dI hO m u b
  nonneg b := zero_le_one

lemma rz_outD1 : (rzSpec dO dI hO).outD 1 = dO := rfl

lemma rz_dI0 : (rzSpec dO dI hO).dI ((rzSpec dO dI hO).mat 0) = dI := rfl

lemma rz_card_in1 : (Finset.univ : Finset (Fin ((rzSpec dO dI hO).inD 1))).card = dI := by
  rw [Finset.card_fin]
  rfl

lemma rz_card_out1 : (Finset.univ : Finset (Fin ((rzSpec dO dI hO).outD 1))).card = dO := by
  rw [Finset.card_fin]
  rfl

lemma rz_sqrt_sq : (Real.sqrt dI) ^ 2 = dI := Real.sq_sqrt (Nat.cast_nonneg _)

/-- The class pivot is 1. -/
lemma rz_cChol0 : cChol (rzSpec dO dI hO) 2 1 0 0 = 1 := by
  rw [(rz_twoUse dO dI hO).cChol0]
  have : (dO : ℝ) ≠ 0 := by positivity
  simp [rz_outD1, this]

lemma rz_bBuilt (hPL : BlockPL (rzSpec dO dI hO)) (hlab : LabInj (rzSpec dO dI hO))
    (b : Fin ((rzSpec dO dI hO).inD 1)) :
    bBuilt (rzSpec dO dI hO) 2 1 ((rzSpec dO dI hO).chI 1 b) = (dO : ℝ) / dI := by
  unfold bBuilt
  rw [Fin.sum_univ_succ, Fin.sum_univ_zero, add_zero]
  simp only [Fin.val_zero]
  rw [if_pos (rz_twoUse dO dI hO).opp,
    Finset.sum_congr rfl fun a _ => by rw [(rz_twoUse dO dI hO).bProj1 hPL hlab a b, rz_dI0],
    Finset.sum_const, rz_card_out1, nsmul_eq_mul]
  simp only [div_pow, rz_sqrt_sq]
  ring

lemma rz_sum_bBuilt (hPL : BlockPL (rzSpec dO dI hO)) (hlab : LabInj (rzSpec dO dI hO)) (hI : 0 < dI) :
    ∑ b : Fin ((rzSpec dO dI hO).inD 1), bBuilt (rzSpec dO dI hO) 2 1 ((rzSpec dO dI hO).chI 1 b) = dO := by
  rw [Finset.sum_congr rfl fun b _ => rz_bBuilt dO dI hO hPL hlab b, Finset.sum_const, rz_card_in1, nsmul_eq_mul]
  have : (dI : ℝ) ≠ 0 := by positivity
  field_simp

lemma rz_sum_int_bRes_sq (hPL : BlockPL (rzSpec dO dI hO)) (hlab : LabInj (rzSpec dO dI hO)) (hI : 0 < dI) :
    ∑ b : Fin ((rzSpec dO dI hO).inD 1), ∫ ξ : Fin (2 * ((dO + dI) * (dO + dI))) → ℝ,
      bRes (rzSpec dO dI hO) 2 1 ((rzSpec dO dI hO).chI 1 b) ξ ^ 2 ∂(stdPi (2 * ((dO + dI) * (dO + dI)))) = dO := by
  have hu := rz_twoUse dO dI hO
  have : ∀ b : Fin ((rzSpec dO dI hO).inD 1), ∫ ξ : Fin (2 * ((dO + dI) * (dO + dI))) → ℝ,
      bRes (rzSpec dO dI hO) 2 1 ((rzSpec dO dI hO).chI 1 b) ξ ^ 2 ∂(stdPi (2 * ((dO + dI) * (dO + dI))))
      = (dO : ℝ) / dI := fun b => by
    have hb : (((rzSpec dO dI hO).chI 1 b : Fin (dO + dI)) : ℕ) < (rzSpec dO dI hO).outD 0 := by
      rw [hu.outD0, ← hu.inD1]
      exact b.isLt
    have h1 : ∀ ξ : Fin (2 * ((dO + dI) * (dO + dI))) → ℝ,
        bRes (rzSpec dO dI hO) 2 1 ((rzSpec dO dI hO).chI 1 b) ξ ^ 2
        = bGauss (rzSpec dO dI hO) 2 0 ((rzSpec dO dI hO).chI 1 b) ξ
          * bGauss (rzSpec dO dI hO) 2 0 ((rzSpec dO dI hO).chI 1 b) ξ := fun ξ => by
      rw [hu.bRes_gauss hPL hlab _ hb, sq]
    rw [integral_congr_ae (Filter.Eventually.of_forall h1), hu.integral_bGauss_sq hPL hlab _ hb, rz_dI0]
    simp [rz_outD1]
  rw [Finset.sum_congr rfl fun b _ => this b, Finset.sum_const, rz_card_in1, nsmul_eq_mul]
  have : (dI : ℝ) ≠ 0 := by positivity
  field_simp

/-- The limit of the forward output summed over its dO channels: the sum of the per-channel limits. -/
lemma rz_blockLimit (hPL : BlockPL (rzSpec dO dI hO)) (hlab : LabInj (rzSpec dO dI hO)) (hI : 0 < dI) :
    blockLimit (rzSpec dO dI hO) 2
      (fun r => ∑ a : Fin ((rzSpec dO dI hO).outD 1), r 1 ((rzSpec dO dI hO).chO 1 a)) = dO := by
  have h : ∀ a : Fin ((rzSpec dO dI hO).outD 1), ∫ ξ : Fin (2 * ((dO + dI) * (dO + dI))) → ℝ,
      blockZ (rzSpec dO dI hO) 2 ξ 1 ((rzSpec dO dI hO).chO 1 a) ∂(stdPi (2 * ((dO + dI) * (dO + dI)))) = 1 :=
    fun a => (rz_twoUse dO dI hO).blockLimit1 hPL hlab hI a
  unfold blockLimit
  rw [integral_finset_sum _ fun a _ => Integrable.of_integral_ne_zero (by rw [h a]; exact one_ne_zero),
    Finset.sum_congr rfl fun a _ => h a, Finset.sum_const, rz_card_out1, nsmul_eq_mul, mul_one]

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
  have hPL := rz_blockPL dO dI hO
  have hlab := rz_labInj dO dI hO
  have hd : 0 < (rzSpec dO dI hO).dI ((rzSpec dO dI hO).mat 0) := hI
  have hc := rz_cChol0 dO dI hO
  have hbz : ∀ (a : Fin ((rzSpec dO dI hO).outD 1)) (ξ : Fin (2 * ((dO + dI) * (dO + dI))) → ℝ),
      bZdot (rzSpec dO dI hO) 2 1 ((rzSpec dO dI hO).chO 1 a) ξ = 1 := fun a ξ => hu.bZdot1 hPL hlab hd a ξ
  have hsum := rz_sum_bBuilt dO dI hO hPL hlab hI
  refine ⟨hPL, rz_momentFree dO dI hO, hlab, hc, rfl, rfl, ?_, hbz, hsum,
    rz_sum_int_bRes_sq dO dI hO hPL hlab hI, ?_, rz_blockLimit dO dI hO hPL hlab hI⟩
  · rw [hu.cZdotC0 hPL hlab hd (by rw [rz_outD1]; exact hO) (by rw [hc]; exact one_ne_zero), hc]
  · simp only [hbz, one_pow, integral_const, probReal_univ, smul_eq_mul, mul_one]
    rw [Finset.sum_const, rz_card_out1, nsmul_eq_mul, hsum]
    have h1 : (dI : ℝ) ≠ 0 := by positivity
    have h2 : (dO : ℝ) ≠ 0 := by positivity
    field_simp

end Rz

end TensorEngine.Blocks
