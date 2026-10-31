/- Rectangular-class Ż: non-exchangeable channels. The program of `TwoUse` (the matrix used in one orientation on a
   deterministic channel profile cp, then in the other orientation on its output) has, at every channel, the per-channel
   pivot cp, the pair coefficient cp / √dI, the block coefficient bZdotC = κ cp with κ = inD / dI (1 when the first use
   is transposed), the direction 1 and so the Ż term κ cp; the class-normalised pivot is the root of the mean square
   profile and the class coefficient is κ times it; the limit of the second output at channel a is κ cp(a) (the
   Gaussian parts are centred). The channel profile c = (1, 2) of `prSpec` (first use transposed) is the instance
   `rect_zdot_profile`; the constant profile in both orientations is `Witness`, `WitnessT`. -/
import TensorEngine.Proofs.Blocks.Heads
import TensorEngine.Proofs.Blocks.RectZdot.Coef
import TensorEngine.Proofs.Blocks.RectZdot.FirstUse

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

variable {D : ℕ} (S : Spec D)

/-! ### One transposed use on a channel profile, then the forward use on its output -/

/-- Use 0 applies the matrix on the deterministic channel profile cp; use 1 applies it in the other orientation to the
    channels of vector 0. -/
structure TwoUse (cp : ℕ → ℝ) : Prop where
  mat : ∀ k, S.mat k = S.mat 0
  tr1 : S.tr 1 = !S.tr 0
  σ0 : S.σ 0 = 1
  σ1 : S.σ 1 = 1
  Φ0 : ∀ m u (b : Fin D), S.Φ 0 m u b = cp b
  Φ1 : ∀ m (u : Fin 1 → Fin D → ℝ) (b : Fin D), S.Φ 1 m u b = u 0 b
  nonneg : ∀ b, 0 ≤ cp b

namespace TwoUse

variable {S} {cp : ℕ → ℝ} (hu : TwoUse S cp)
include hu

lemma outD0 : S.outD 0 = S.inD 1 := by
  simp only [Spec.outD, Spec.inD, hu.tr1, hu.mat 1]
  cases S.tr 0 <;> rfl

lemma inD0 : S.inD 0 = S.outD 1 := by
  simp only [Spec.outD, Spec.inD, hu.tr1, hu.mat 1]
  cases S.tr 0 <;> rfl

lemma opp : OppUse S 0 1 := by
  show cls S.mat S.tr 0 = oppClass S.mat S.tr 1
  rw [cls_eq_opp_iff]
  exact ⟨(hu.mat 1).symm, by simp [hu.tr1]⟩

lemma first1 : ∀ s < 1, cls S.mat S.tr s ≠ cls S.mat S.tr 1 := by
  intro s hs h
  obtain rfl : s = 0 := by omega
  have := ((cls_eq_iff S.mat S.tr).1 h).2
  simp [hu.tr1] at this

/-- The factor inD / dI w of `rect_zdot_gain` at use 1: 1 when use 0 is the transposed one. -/
lemma kappa_one (htr : S.tr 0 = true) (hd : 0 < S.dI (S.mat 0)) : (S.inD 1 : ℝ) / S.dI (S.mat 0) = 1 := by
  have : S.inD 1 = S.dI (S.mat 0) := by simp [Spec.inD, hu.tr1, htr, hu.mat 1]
  rw [this]
  exact div_self (by exact_mod_cast hd.ne')

lemma bInp0 (b : Fin D) (ξ : Fin (2 * (D * D)) → ℝ) : bInp S 2 0 b ξ = cp b := by
  unfold bInp
  rw [hu.σ0, hu.Φ0, one_mul]

lemma bInp1 (b : Fin D) (ξ : Fin (2 * (D * D)) → ℝ) :
    bInp S 2 1 b ξ = asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (2 * (D * D)) (rθ S 2) ξ) 0 b := by
  unfold bInp
  rw [hu.σ1, hu.Φ1, one_mul]
  rfl

lemma bGram0 (b : Fin D) : bGram S 2 b 0 0 = cp b * cp b := by
  simp [bGram, hu.bInp0]

lemma bChol0 (b : Fin D) : bChol S 2 b 0 0 = cp b := by
  unfold bChol
  rw [cholRec_diag]
  simp [hu.bGram0, Real.sqrt_mul_self (hu.nonneg b)]

lemma bDir0 (b : Fin D) (ξ : Fin (2 * (D * D)) → ℝ) : bDir S 2 b ξ 0 = (cp b)⁻¹ * cp b := by
  rw [bDir]
  simp [hu.bChol0, hu.bInp0]

/-- The pivot of a pair of use 0. -/
lemma pg0 (hPL : BlockPL S) (hlab : LabInj S) (a b : Fin D) :
    GenX.pg (rθ S 2) 0 (eIdx 0 a b) (eIdx 0 a b)
      = if (a : ℕ) < S.outD 0 ∧ (b : ℕ) < S.inD 0 then cp b / Real.sqrt (S.dI (S.mat 0)) else 0 := by
  rw [pg_first_pair S hPL hlab (by norm_num) (first_zero S) a b, hu.bChol0]
  split_ifs <;> ring

/-- The rows of use 0 are Gaussian. -/
lemma zG0 (hPL : BlockPL S) (hlab : LabInj S) (a b : Fin D) (ξ : Fin (2 * (D * D)) → ℝ) :
    rd (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (2 * (D * D)) (rθ S 2) ξ) (eIdx 0 a b)
      = (if (a : ℕ) < S.outD 0 ∧ (b : ℕ) < S.inD 0 then cp b / Real.sqrt (S.dI (S.mat 0)) else 0)
        * rd ξ (eIdx 0 a b) := by
  rw [zG_eq_eGauss S hPL hlab (by norm_num) (nopp_zero S) a b ξ, eGauss_first S hlab (by norm_num) a b (first_zero S) ξ,
    hu.pg0 hPL hlab]

/-- The input of use 1 at channel b: the Gaussian rows of use 0, weighted by the profile. -/
lemma bInp1_eq (hPL : BlockPL S) (hlab : LabInj S) (b : Fin D) (ξ : Fin (2 * (D * D)) → ℝ) :
    bInp S 2 1 b ξ = ∑ c : Fin D, (if (b : ℕ) < S.outD 0 ∧ (c : ℕ) < S.inD 0 then cp c / Real.sqrt (S.dI (S.mat 0))
      else 0) * rd ξ (eIdx 0 b c) := by
  rw [hu.bInp1]
  exact Finset.sum_congr rfl fun c _ => hu.zG0 hPL hlab b c ξ

/-- For an output channel of use 0, the input of use 1 is the Gaussian part of use 0 over its input channels. -/
lemma bInp1_gauss (hPL : BlockPL S) (hlab : LabInj S) (b : Fin D) (hb : (b : ℕ) < S.outD 0)
    (ξ : Fin (2 * (D * D)) → ℝ) :
    bInp S 2 1 b ξ = ∑ c : Fin (S.inD 0), cp c / Real.sqrt (S.dI (S.mat 0)) * rd ξ (eIdx 0 b (S.chI 0 c)) := by
  rw [hu.bInp1_eq hPL hlab]
  have : ∀ c : Fin D, (if (b : ℕ) < S.outD 0 ∧ (c : ℕ) < S.inD 0 then cp c / Real.sqrt (S.dI (S.mat 0)) else 0)
      * rd ξ (eIdx 0 b c)
      = if (c : ℕ) < S.inD 0 then cp c / Real.sqrt (S.dI (S.mat 0)) * rd ξ (eIdx 0 b c) else 0 := by
    intro c
    by_cases hc : (c : ℕ) < S.inD 0
    · simp [hb, hc]
    · simp [hc]
  rw [Finset.sum_congr rfl fun c _ => this c,
    sum_fin_pad (S.inD 0) (S.inD_le 0) fun c => cp c / Real.sqrt (S.dI (S.mat 0)) * rd ξ (eIdx 0 b c)]
  rfl

lemma bGauss0 (hPL : BlockPL S) (hlab : LabInj S) (b : Fin D) (hb : (b : ℕ) < S.outD 0)
    (ξ : Fin (2 * (D * D)) → ℝ) :
    bGauss S 2 0 b ξ = ∑ c : Fin (S.inD 0), cp c / Real.sqrt (S.dI (S.mat 0)) * rd ξ (eIdx 0 b (S.chI 0 c)) := by
  unfold bGauss
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [eGauss_first S hlab (by norm_num) b (S.chI 0 c) (first_zero S), hu.pg0 hPL hlab, ite_eq_left ⟨hb, c.isLt⟩]
  rfl


/-- The projection of the channel residual of use 1 on the Gaussian of the pair of use 0 at the same channels. -/
lemma bProj1 (hPL : BlockPL S) (hlab : LabInj S) (a : Fin (S.outD 1)) (b : Fin (S.inD 1)) :
    bProj S 2 1 0 (S.chO 1 a) (S.chI 1 b) = cp a / Real.sqrt (S.dI (S.mat 0)) := by
  have hb : ((S.chI 1 b : Fin D) : ℕ) < S.outD 0 := by
    rw [hu.outD0]
    exact b.isLt
  have ha : (a : ℕ) < S.inD 0 := by
    rw [hu.inD0]
    exact a.isLt
  have hc : S.chO 1 a = S.chI 0 ⟨a, ha⟩ := Fin.ext rfl
  unfold bProj
  have h1 : ∀ ξ : Fin (2 * (D * D)) → ℝ, rd ξ (eIdx 0 (S.chI 1 b) (S.chO 1 a)) * bRes S 2 1 (S.chI 1 b) ξ
      = rd ξ (eIdx 0 (S.chI 1 b) (S.chI 0 ⟨a, ha⟩)) * ∑ c : Fin (S.inD 0),
        cp c / Real.sqrt (S.dI (S.mat 0)) * rd ξ (eIdx 0 (S.chI 1 b) (S.chI 0 c)) := fun ξ => by
    rw [bRes_first S hu.first1, hu.bInp1_gauss hPL hlab _ hb, hc]
  simp_rw [h1]
  exact integral_rd_mul_lin (N := 2 * (D * D)) Finset.univ (fun c : Fin (S.inD 0) => cp c / Real.sqrt (S.dI (S.mat 0)))
    (fun c => eIdx 0 (S.chI 1 b) (S.chI 0 c)) ⟨a, ha⟩ (Finset.mem_univ _)
    (fun c _ c' _ h => Fin.ext (Fin.ext_iff.1 (Fin.castLE_injective _ (eIdx_injective h).2.2)))
    (fun c _ => eIdx_lt (by norm_num) _ _)

/-- The block coefficient is κ cp a with κ = inD / dI w. -/
lemma bZdotC1 (hPL : BlockPL S) (hlab : LabInj S) (hd : 0 < S.dI (S.mat 0)) (a : Fin (S.outD 1)) :
    bZdotC S 2 1 0 (S.chO 1 a) = (S.inD 1 : ℝ) / S.dI (S.mat 0) * cp a := by
  rw [(rect_zdot_coef S hPL hlab (by norm_num : 1 < 2) a).2 0 (by norm_num) hu.opp]
  simp only [hu.bProj1 hPL hlab a, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hd' : (0 : ℝ) < S.dI (S.mat 0) := by exact_mod_cast hd
  have hs := Real.sq_sqrt hd'.le
  have hp : 0 < Real.sqrt (S.dI (S.mat 0)) := Real.sqrt_pos.2 hd'
  rw [hu.mat 1]
  field_simp
  rw [hs]

/-- The Ż term of channel a of use 1 is κ cp a. -/
lemma bZdot1 (hPL : BlockPL S) (hlab : LabInj S) (hd : 0 < S.dI (S.mat 0)) (a : Fin (S.outD 1))
    (ξ : Fin (2 * (D * D)) → ℝ) : bZdot S 2 1 (S.chO 1 a) ξ = (S.inD 1 : ℝ) / S.dI (S.mat 0) * cp a := by
  rw [(rect_zdot_coef S hPL hlab (by norm_num : 1 < 2) a).1 ξ, Fin.sum_univ_one]
  show (if OppUse S 0 1 then bZdotC S 2 1 0 (S.chO 1 a) * bDir S 2 (S.chO 1 a) ξ 0 else 0) = _
  have e : ((S.chO 1 a : Fin D) : ℕ) = (a : ℕ) := rfl
  rw [ite_eq_left hu.opp, hu.bZdotC1 hPL hlab hd, hu.bDir0, e]
  by_cases h : cp a = 0
  · simp [h]
  · field_simp


/-! ### The class-normalised quantities -/

lemma cGram0 : cGram S 2 1 0 0 = (∑ a ∈ Finset.range (S.outD 1), cp a * cp a) / S.outD 1 := by
  rw [← Fin.sum_univ_eq_sum_range (fun a => cp a * cp a) (S.outD 1)]
  simp [cGram, hu.bInp0]

lemma cChol0 : cChol S 2 1 0 0 = Real.sqrt ((∑ a ∈ Finset.range (S.outD 1), cp a * cp a) / S.outD 1) := by
  unfold cChol
  rw [cholRec_diag]
  simp [hu.cGram0]

omit hu in
lemma cXi0 (b : Fin D) (ξ : Fin (2 * (D * D)) → ℝ) :
    cXi S 2 1 b ξ 0 = (cChol S 2 1 0 0)⁻¹
      * (Real.sqrt (S.dI (S.mat 1)) / Real.sqrt (S.outD 1) * bGauss S 2 0 b ξ) := by
  rw [cXi]
  simp

lemma bRes_gauss (hPL : BlockPL S) (hlab : LabInj S) (b : Fin D) (hb : (b : ℕ) < S.outD 0)
    (ξ : Fin (2 * (D * D)) → ℝ) : bRes S 2 1 b ξ = bGauss S 2 0 b ξ := by
  rw [bRes_first S hu.first1, hu.bInp1_gauss hPL hlab b hb, hu.bGauss0 hPL hlab b hb]

lemma integral_bGauss_sq (hPL : BlockPL S) (hlab : LabInj S) (b : Fin D) (hb : (b : ℕ) < S.outD 0) :
    ∫ ξ, bGauss S 2 0 b ξ * bGauss S 2 0 b ξ ∂(stdPi (2 * (D * D)))
      = (∑ a ∈ Finset.range (S.outD 1), cp a * cp a) / S.dI (S.mat 0) := by
  simp_rw [hu.bGauss0 hPL hlab b hb]
  rw [integral_lin_mul_lin (N := 2 * (D * D)) Finset.univ (fun c : Fin (S.inD 0) => cp c / Real.sqrt (S.dI (S.mat 0)))
    (fun c : Fin (S.inD 0) => cp c / Real.sqrt (S.dI (S.mat 0))) (fun c => eIdx 0 b (S.chI 0 c))
    (fun c _ c' _ h => Fin.ext (Fin.ext_iff.1 (Fin.castLE_injective _ (eIdx_injective h).2.2)))
    (fun c _ => eIdx_lt (by norm_num) _ _)]
  have hd : 0 ≤ (S.dI (S.mat 0) : ℝ) := Nat.cast_nonneg _
  have h1 : ∀ c : Fin (S.inD 0), cp c / Real.sqrt (S.dI (S.mat 0)) * (cp c / Real.sqrt (S.dI (S.mat 0)))
      = cp c * cp c / S.dI (S.mat 0) := fun c => by
    rw [div_mul_div_comm, Real.mul_self_sqrt hd]
  simp_rw [h1, ← Finset.sum_div]
  rw [Fin.sum_univ_eq_sum_range (fun a => cp a * cp a) (S.inD 0), hu.inD0]


/-- The class coefficient is κ times the class pivot. -/
lemma cZdotC0 (hPL : BlockPL S) (hlab : LabInj S) (hd : 0 < S.dI (S.mat 0)) (hO : 0 < S.outD 1)
    (hC : cChol S 2 1 0 0 ≠ 0) : cZdotC S 2 1 0 = (S.inD 1 : ℝ) / S.dI (S.mat 0) * cChol S 2 1 0 0 := by
  have hb : ∀ b : Fin (S.inD 1), ((S.chI 1 b : Fin D) : ℕ) < S.outD 0 := fun b => by
    rw [hu.outD0]
    exact b.isLt
  set Q := ∑ a ∈ Finset.range (S.outD 1), cp a * cp a with hQ
  set C := cChol S 2 1 0 0 with hCdef
  have hterm : ∀ b : Fin (S.inD 1),
      ∫ ξ, cXi S 2 1 (S.chI 1 b) ξ 0 * bRes S 2 1 (S.chI 1 b) ξ ∂(stdPi (2 * (D * D)))
        = C⁻¹ * (Real.sqrt (S.dI (S.mat 0)) / Real.sqrt (S.outD 1) * (Q / S.dI (S.mat 0))) := by
    intro b
    have h1 : ∀ ξ : Fin (2 * (D * D)) → ℝ, cXi S 2 1 (S.chI 1 b) ξ 0 * bRes S 2 1 (S.chI 1 b) ξ
        = (C⁻¹ * (Real.sqrt (S.dI (S.mat 0)) / Real.sqrt (S.outD 1)))
          * (bGauss S 2 0 (S.chI 1 b) ξ * bGauss S 2 0 (S.chI 1 b) ξ) := fun ξ => by
      rw [cXi0, hu.bRes_gauss hPL hlab _ (hb b), hu.mat 1]
      ring
    simp_rw [h1]
    rw [integral_const_mul, hu.integral_bGauss_sq hPL hlab _ (hb b)]
    ring
  unfold cZdotC
  rw [Finset.sum_congr rfl fun b _ => hterm b, hu.mat 1]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hd' : (0 : ℝ) < S.dI (S.mat 0) := by exact_mod_cast hd
  have hO' : (0 : ℝ) < S.outD 1 := by exact_mod_cast hO
  have hQ0 : 0 ≤ Q / S.outD 1 :=
    div_nonneg (Finset.sum_nonneg fun a _ => mul_self_nonneg _) hO'.le
  have hCC : C ^ 2 = Q / S.outD 1 := by
    rw [hCdef, hu.cChol0]
    exact Real.sq_sqrt hQ0
  have hQC : Q = C ^ 2 * S.outD 1 := by
    rw [hCC]
    field_simp
  have hsI := Real.mul_self_sqrt hd'.le
  have hsO := Real.mul_self_sqrt hO'.le
  have hpI : 0 < Real.sqrt (S.dI (S.mat 0)) := Real.sqrt_pos.2 hd'
  have hpO : 0 < Real.sqrt (S.outD 1) := Real.sqrt_pos.2 hO'
  rw [hQC]
  field_simp
  rw [Real.sq_sqrt hO'.le]


/-! ### The observable -/

/-- **The observable.** The limit of channel a of the second output is the Ż term (the Gaussian parts are centred). -/
lemma blockLimit1 (hPL : BlockPL S) (hlab : LabInj S) (hd : 0 < S.dI (S.mat 0)) (a : Fin (S.outD 1)) :
    blockLimit S 2 (fun r => r 1 (S.chO 1 a)) = (S.inD 1 : ℝ) / S.dI (S.mat 0) * cp a := by
  have hz := hu.bZdot1 hPL hlab hd a
  refine (blockLimit_gen S hPL hlab (by norm_num : 1 < 2) hu.first1 a ?_).trans ?_
  · simp only [hz]
    exact integrable_const _
  · simp [hz]

end TwoUse

/-! ### The channel-profile witness -/

/-- The default labelling of `Spec.mk'` is injective on all blocks. -/
lemma labInj_mk' {D M : ℕ} {dO dI : Fin M → ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {Φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → Fin D → ℝ) → Fin D → ℝ}
    {Ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → Fin D → ℝ) → ℝ} {hD : 0 < D} {hO : ∀ w, dO w ≤ D} {hI : ∀ w, dI w ≤ D} :
    LabInj (Spec.mk' M dO dI mat tr σ Φ Ψ hD hO hI) := by
  intro w w' a a' b b' h
  have h1 := finProdFinEquiv.injective h
  have h2 := finProdFinEquiv.injective (Prod.mk.inj h1).1
  exact ⟨(Prod.mk.inj h2).1, (Prod.mk.inj h2).2, (Prod.mk.inj h1).2⟩

/-- The channel profile c = (1, 2) on the dO = 2 output-side channels (0 beyond). -/
def prc (b : ℕ) : ℝ := if b = 0 then 1 else if b = 1 then 2 else 0

/-- W ((2 m) × (m dI)) used transposed on the constant profile c (vector 0, dI channels), then forward on vector 0. -/
abbrev prSpec (dI : ℕ) : Spec (2 + dI) :=
  Spec.mk' 1 (fun _ => 2) (fun _ => dI) (fun _ => 0) (fun k => decide (k = 0)) (fun _ => 1)
    (fun k _ u b => if k = 0 then prc b else rdc u 0 b) (fun _ _ _ => 0) (by omega) (fun _ => by omega)
    (fun _ => by omega)

lemma prc_nonneg (b : ℕ) : 0 ≤ prc b := by
  unfold prc
  split_ifs <;> norm_num

lemma prSpec_blockPL (dI : ℕ) : BlockPL (prSpec dI) := by
  intro k
  refine ⟨fun b => ?_, PLx.const 0⟩
  show PLx (fun v : Fin (k + k * (2 + dI)) → ℝ => if k = 0 then prc b else rdc (viewB v) 0 b)
  by_cases h : k = 0
  · simp only [h, ite_true]
    exact PLx.const _
  · simp only [h, ite_false]
    exact plx_rdc _ _ _ _

lemma prSpec_twoUse (dI : ℕ) : TwoUse (prSpec dI) prc where
  mat k := Subsingleton.elim _ _
  tr1 := rfl
  σ0 := rfl
  σ1 := rfl
  Φ0 m u b := rfl
  Φ1 m u b := by simp [rdc]
  nonneg := prc_nonneg

/-- **Non-exchangeable channels** (`prSpec`: dO = 2, any dI ≥ 1, channel profile c = (1, 2)). The per-channel pivots
    are 1 and 2, the class pivot √(5/2) and the class coefficient √(5/2); the Ż term of channel a is c_a and the limit of
    channel a of the forward output is c_a. -/
theorem rect_zdot_profile (dI : ℕ) (hI : 0 < dI) :
    BlockPL (prSpec dI) ∧ BlockMomentFree (prSpec dI) ∧ LabInj (prSpec dI) ∧ (prSpec dI).outD 1 = 2 ∧
    (∀ (a : Fin ((prSpec dI).outD 1)) (ξ : Fin (2 * ((2 + dI) * (2 + dI))) → ℝ),
      bInp (prSpec dI) 2 0 ((prSpec dI).chO 1 a) ξ = prc a) ∧
    bChol (prSpec dI) 2 ⟨0, by omega⟩ 0 0 = 1 ∧ bChol (prSpec dI) 2 ⟨1, by omega⟩ 0 0 = 2 ∧
    cChol (prSpec dI) 2 1 0 0 = Real.sqrt (5 / 2) ∧ cZdotC (prSpec dI) 2 1 0 = Real.sqrt (5 / 2) ∧
    (∀ (a : Fin ((prSpec dI).outD 1)) (ξ : Fin (2 * ((2 + dI) * (2 + dI))) → ℝ),
      bZdot (prSpec dI) 2 1 ((prSpec dI).chO 1 a) ξ = prc a) ∧
    ∀ a : Fin ((prSpec dI).outD 1), blockLimit (prSpec dI) 2 (fun r => r 1 ((prSpec dI).chO 1 a)) = prc a := by
  have hu := prSpec_twoUse dI
  have hPL := prSpec_blockPL dI
  have hlab : LabInj (prSpec dI) := labInj_mk'
  have hκ := hu.kappa_one rfl (show 0 < (prSpec dI).dI ((prSpec dI).mat 0) from hI)
  have ho : (prSpec dI).outD 1 = 2 := rfl
  have hc : cChol (prSpec dI) 2 1 0 0 = Real.sqrt (5 / 2) := by
    rw [hu.cChol0, ho]
    norm_num [Finset.sum_range_succ, prc]
  refine ⟨hPL, fun k m m' u b => rfl, hlab, ho, fun a ξ => hu.bInp0 _ ξ, ?_, ?_, hc, ?_,
    fun a ξ => by rw [hu.bZdot1 hPL hlab hI a ξ, hκ, one_mul],
    fun a => by rw [hu.blockLimit1 hPL hlab hI a, hκ, one_mul]⟩
  · rw [hu.bChol0]
    simp [prc]
  · rw [hu.bChol0]
    simp [prc]
  · rw [hu.cZdotC0 hPL hlab hI (by rw [ho]; norm_num) (by rw [hc]; positivity), hκ, one_mul, hc]

end TensorEngine.Blocks
