/- Linear forms in the Gaussian coordinates of the limit row map of a linear-coefficient program (any `Numbering`,
   any `Regular`, `WellOrdered` spec): `lin` / `ev`, the Gram and covariance of G-vars that are such forms (`Gt_ev`,
   `Ct_ev`), a placeholder's G-var (`Z_ph`) and a G-var as a form once the directions it reads are (`Z_ev`). -/
import TensorEngine.Proofs.AttentionLimit.Gram


set_option linter.unusedSectionVars false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet.Gm

open Heads.Fz RE

variable {Tag : Type} [Fintype Tag] [DecidableEq Tag] {N : Numbering Tag} {W : ℕ} {sp : Spec Tag W} {S : ℕ}

local notation "XX" => RE.Xc (N := N)
local notation "Row" => Fin (nIns N) → ℝ

/-! ### Linear forms in the coordinates -/

/-- The linear functional F applied to a coefficient vector. -/
def lin (F α : Tag → ℝ) : ℝ := ∑ c, α c * F c

lemma lin_bs (F : Tag → ℝ) (b : Tag) : lin F (bs b) = F b := by
  simp [lin, bs, Pi.single_apply]

lemma lin_add (F α β : Tag → ℝ) : lin F (α + β) = lin F α + lin F β := by
  simp [lin, add_mul, Finset.sum_add_distrib]

lemma lin_sub (F α β : Tag → ℝ) : lin F (α - β) = lin F α - lin F β := by
  simp [lin, sub_mul, Finset.sum_sub_distrib]

lemma lin_smul (F : Tag → ℝ) (r : ℝ) (α : Tag → ℝ) : lin F (r • α) = r * lin F α := by
  simp [lin, Finset.mul_sum, mul_assoc]

lemma lin_sum {ι : Type*} (F : Tag → ℝ) (s : Finset ι) (α : ι → Tag → ℝ) :
    lin F (∑ i ∈ s, α i) = ∑ i ∈ s, lin F (α i) := by
  simp only [lin, Finset.sum_apply, Finset.sum_mul]
  exact Finset.sum_comm

lemma lin_sub_left (F G α : Tag → ℝ) : lin (F - G) α = lin F α - lin G α := by
  simp [lin, mul_sub, Finset.sum_sub_distrib]

lemma lin_smul_left (r : ℝ) (F α : Tag → ℝ) : lin (r • F) α = r * lin F α := by
  simp only [lin, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun c _ => by ring

lemma lin_sum_left {ι : Type*} (s : Finset ι) (F : ι → Tag → ℝ) (α : Tag → ℝ) :
    lin (∑ i ∈ s, F i) α = ∑ i ∈ s, lin (F i) α := by
  simp only [lin, Finset.sum_apply, Finset.mul_sum]
  exact Finset.sum_comm

lemma lin_comm (α β : Tag → ℝ) : lin β α = lin α β := by
  simp only [lin]
  exact Finset.sum_congr rfl fun c _ => mul_comm _ _

/-- The linear form with coefficient vector α in the Gaussian coordinates. -/
def ev (N : Numbering Tag) (α : Tag → ℝ) (ζ : Fin (nIns N) → ℝ) : ℝ := lin (fun c => RE.Xc (N := N) c ζ) α

lemma bs_apply (a c : Tag) : bs a c = if c = a then 1 else 0 := Pi.single_apply a 1 c

/-- The coefficient of an injective family's member in a combination of that family. -/
lemma sum_fam_apply {ι : Type*} [Fintype ι] (g : ι → Tag) (hg : Function.Injective g) (f : ι → ℝ) (j : ι) :
    (∑ q, f q • bs (g q)) (g j) = f j := by
  simp only [Finset.sum_apply, Pi.smul_apply, bs_apply, smul_eq_mul, mul_ite, mul_one, mul_zero]
  rw [Finset.sum_eq_single j (fun b _ hb => if_neg fun e => hb (hg e).symm) (by simp), if_pos rfl]

lemma sum_fam_apply_ne {ι : Type*} [Fintype ι] (g : ι → Tag) (f : ι → ℝ) (c : Tag)
    (hc : ∀ q, c ≠ g q) : (∑ q, f q • bs (g q)) c = 0 := by
  simp [Finset.sum_apply, bs_apply, hc]

/-- The coefficient of c in a sum of basis forms. -/
lemma sum_bs_apply (s : Finset (Tag)) (f : Tag → ℝ) (c : Tag) :
    (∑ b ∈ s, f b • bs b) c = if c ∈ s then f c else 0 := by
  simp [Finset.sum_apply, bs, Pi.single_apply]

variable (hR : Regular (N := N) sp) (hW : WellOrdered N sp)
include hR hW

/-- The Gram of two G-vars that are linear forms. -/
lemma Gt_ev {a b : Tag} {α β : Tag → ℝ} (ha : ∀ ζ, ZF N sp a ζ = ev N α ζ)
    (hb : ∀ ζ, ZF N sp b ζ = ev N β ζ) : Gt N sp a b = ∑ c, α c * β c :=
  Gt_lin hR hW ha hb

/-- The covariance of a coordinate with a G-var that is a linear form. -/
lemma Ct_ev {c : Tag} {α : Tag → ℝ} (hc : ∀ ζ, ZF N sp c ζ = ev N α ζ) (b : Tag) :
    ∫ ζ, XX b ζ * ZF N sp c ζ ∂(stdPi (nIns N)) = α b :=
  Ct_lin hR hW hc
/-! ### G-vars as linear forms -/

/-- A placeholder's G-var (constant input 1) is its own coordinate. -/
lemma Z_ph (a : Tag) (h : sp.use a = none) (hc : sp.cst a (mstar N sp) = 1) (hi : ∀ c, sp.inp a (mstar N sp) c = 0)
    (ζ : Row) : ZF N sp a ζ = XX a ζ := by
  have hs : sameBefore N sp a = ∅ := by
    ext b
    simp only [sameBefore, Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false]
    rintro ⟨hlt, hc⟩
    rcases (cls_idx_eq_iff N sp a b).1 hc with rfl | ⟨hne, _⟩
    · exact lt_irrefl _ hlt
    · exact hne h
  have ho : oppBefore N sp a = ∅ := by
    ext b
    simp only [oppBefore, Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false]
    rintro ⟨-, hc⟩
    obtain ⟨w, dir, ha, _⟩ := (cls_idx_opp_iff N sp a b).1 hc
    rw [h] at ha
    cases ha
  have hd := LA_diag hR a
  rw [hs, GamA_ph hW a hc hi] at hd
  simp only [Finset.sum_empty, sub_zero, Real.sqrt_one] at hd
  rw [ZA_decomp hR a ζ, hs, ho, hd]
  simp

/-- **A G-var is a linear form** once the directions of its opposite class that it reads are. -/
lemma Z_ev (a : Tag) (δ : Tag → Tag → ℝ)
    (hδ : ∀ b ∈ oppBefore N sp a, cxA N sp a b ≠ 0 → ∀ ζ, DA N sp b ζ = ev N (δ b) ζ) (ζ : Row) :
    ZF N sp a ζ = ev N (∑ b ∈ sameBefore N sp a, LA N sp a b • bs b + LA N sp a a • bs a
      + ∑ b ∈ oppBefore N sp a, cxA N sp a b • δ b) ζ := by
  rw [ZA_decomp hR a ζ, ev, lin_add, lin_add, lin_sum, lin_sum, lin_smul, lin_bs]
  congr 1
  · congr 1
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [lin_smul, lin_bs]
  · refine Finset.sum_congr rfl fun b hb => ?_
    rw [lin_smul]
    by_cases h : cxA N sp a b = 0
    · rw [h, zero_mul, zero_mul]
    · rw [hδ b hb h ζ, ev]

end TensorEngine.Programs.AttnNet.Gm

end
