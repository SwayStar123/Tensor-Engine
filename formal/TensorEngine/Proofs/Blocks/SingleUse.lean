/- Single-use block programs (round 4, T10): forward passes in which no block matrix is used twice before the horizon
   (a layer with distinct weights at init). The embedded square program then uses every square matrix at most once,
   so (1) it is rank stable with no hypothesis, moments allowed (`singleUse_rankStable`), and (2) without moments
   its limit row map is diagonal (Yang's gradient-independence form, `NonSmooth.zG_star_diag`): Z_c = ℓ_c ξ_c with ℓ_c² the limit mean
   square of the input of square instruction c (`bell`, defined by recursion on c), for ANY measurable nonlinearities,
   piecewise ones included (`zG_singleUse`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.PwBlock
import TensorEngine.Proofs.Programs.NonSmooth.Diag

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX Programs.GenX.NonSmooth
open Limits (PseudoLipschitz)

variable {D : ℕ} (S : Spec D)

/-- Labels injective on all channel pairs (as `Spec.mk'`), and the block instructions before the horizon K use pairwise
    distinct matrices (each in one orientation, forward or transposed). -/
structure SingleUse (K : ℕ) : Prop where
  lab : ∀ w w' a a' b b', S.lab w a b = S.lab w' a' b' → w = w' ∧ a = a' ∧ b = b'
  mat : ∀ k k', k < k' → k' < K → S.mat k ≠ S.mat k'

variable {S}

/-- In a single-use program no square matrix is used twice before the horizon K D². -/
lemma SingleUse.eMat_ne {K : ℕ} (h : SingleUse S K) {a b : ℕ} (hab : a < b) (hb : b < K * (D * D)) :
    eMat S a ≠ eMat S b := by
  intro heq
  have hDD := Nat.mul_pos S.hD S.hD
  unfold eMat at heq
  obtain ⟨hw, h1, h2⟩ := h.lab _ _ _ _ _ _ heq
  have hkb : b / (D * D) < K := by rw [Nat.div_lt_iff_lt_mul hDD]; exact hb
  have hk : a / (D * D) = b / (D * D) := by
    by_contra hne
    rcases lt_or_gt_of_ne hne with hlt | hlt
    · exact h.mat _ _ hlt hkb hw
    · exact h.mat _ _ hlt (lt_of_le_of_lt (Nat.div_le_div_right hab.le) hkb) hw.symm
  have hsub : S.sub a = S.sub b := by
    rw [hk] at h1 h2
    by_cases ht : S.tr (b / (D * D))
    · simp only [ht, if_true] at h1 h2
      exact Prod.ext h2 h1
    · simp only [ht, Bool.false_eq_true, if_false] at h1 h2
      exact Prod.ext h1 h2
  have hmod : a % (D * D) = b % (D * D) := by
    have := congrArg (fun p => finProdFinEquiv p) hsub
    simp only [Spec.sub, Equiv.apply_symm_apply, Fin.mk.injEq] at this
    exact this
  have : a = b := by
    rw [← Nat.div_add_mod a (D * D), ← Nat.div_add_mod b (D * D), hk, hmod]
  omega

/-- **Single-use programs are rank stable** (vacuously: no class has a later use). -/
theorem singleUse_rankStable {K : ℕ} (h : SingleUse S K) :
    RankStableG (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)) :=
  fun _ _ huj hjK hm _ => absurd hm (h.eMat_ne huj hjK)

variable (S)

/-- The standard deviation of the limit G-var of square instruction c in a single-use program without moments:
    ℓ_c² = E (σ_c φ_c(0; ℓ_0 ξ_0, ..., ℓ_(c-1) ξ_(c-1)))². -/
def bell (c : ℕ) : ℝ :=
  Real.sqrt (∫ ξ : Fin c → ℝ, (eσ S c * eφ S c 0 (fun i : Fin c => bell i * ξ i)) ^ 2 ∂(stdPi c))
termination_by c
decreasing_by exact i.isLt

lemma bell_eq (c : ℕ) :
    bell S c = Real.sqrt (∫ ξ : Fin c → ℝ, (eσ S c * eφ S c 0 (diagRow (bell S) ξ)) ^ 2 ∂(stdPi c)) := by
  rw [bell]
  rfl

variable {S}

lemma eψ_eq_psi0 (hΨ : ∀ k m u, S.Ψ k m u = 0) : eψ S = psi0 := by
  funext b m u
  unfold eψ
  split_ifs
  · exact hΨ _ _ _
  · rfl

/-- **The limit row map of a single-use program without moments is diagonal**, Z_c = ℓ_c ξ_c with ℓ = `bell`. -/
theorem zG_singleUse {K : ℕ} (h : SingleUse S K) (hΨ : ∀ k m u, S.Ψ k m u = 0) :
    ∀ k ≤ K * (D * D), ∀ ξ, zG (eMat S) (eTr S) (eσ S) (eφ S) k
      (thetaStarG (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)) k) ξ = diagRow (bell S) ξ := by
  rw [eψ_eq_psi0 hΨ]
  refine zG_star_diag _ _ _ _ (bell S) (fun a b ha hb hc => ?_) (fun c _ => ?_) (fun k _ t ht => ?_)
  · by_contra hne
    have hm := ((GenX.cls_eq_iff (eMat S) (eTr S)).1 hc).1
    rcases lt_or_gt_of_ne hne with hlt | hlt
    · exact h.eMat_ne hlt hb hm
    · exact h.eMat_ne hlt ha hm.symm
  · refine ⟨by rw [bell_eq]; exact Real.sqrt_nonneg _, ?_⟩
    rw [bell_eq, Real.sq_sqrt (integral_nonneg fun ξ => sq_nonneg _)]
  · exfalso
    have hm : eMat S t = eMat S k := by
      have := congrArg Fin.val ht
      apply Fin.ext
      cases h1 : eTr S t <;> cases h2 : eTr S k <;> simp [cls, oppClass, fClass, bClass, h1, h2] at this <;> omega
    exact h.eMat_ne t.isLt (by omega) hm

/-- The limit block rows of a single-use program without moments: channel a of row t is
    Σ_b ℓ_(t D² + b + D a) ξ_(t D² + b + D a). -/
lemma blockZ_singleUse {K : ℕ} (h : SingleUse S K) (hΨ : ∀ k m u, S.Ψ k m u = 0) (ξ : Fin (K * (D * D)) → ℝ)
    (t : Fin K) : blockZ S K ξ t = asmRow D (diagRow (bell S) ξ) t := by
  unfold blockZ
  rw [zG_singleUse h hΨ _ le_rfl]

/-! ### Limit rows: no ties, embedding rows -/

lemma rd_diag_update {n : ℕ} (ℓ : ℕ → ℝ) (ξ : Fin n → ℝ) (j : Fin n) (x : ℝ) (i : ℕ) :
    rd (diagRow ℓ (Function.update ξ j x)) i = if i = j.val then ℓ j * x else rd (diagRow ℓ ξ) i := by
  unfold rd diagRow
  by_cases h : i < n
  · rw [dif_pos h, dif_pos h]
    by_cases hij : i = j.val
    · rw [if_pos hij]
      have hj : j = ⟨i, h⟩ := Fin.ext hij.symm
      subst hj
      simp
    · rw [if_neg hij, Function.update_of_ne (fun h' => hij (congrArg Fin.val h'))]
  · have : i ≠ j.val := fun hij => h (by rw [hij]; exact j.isLt)
    rw [dif_neg h, dif_neg h, if_neg this]

lemma measurable_diagRow {n : ℕ} (ℓ : ℕ → ℝ) : Measurable (diagRow ℓ (k := n)) :=
  measurable_pi_iff.2 fun i => (measurable_pi_apply i).const_mul _

/-- **No ties in a diagonal limit row.** Channels e' ≠ e of block row t: their difference is affine with nonzero
    slope ℓ_j in the coordinate j = t D² + D e' (which only channel e' reads), so it vanishes with probability 0. -/
theorem diag_noTie (ℓ : ℕ → ℝ) {n : ℕ} (t : ℕ) (e e' : Fin D) (hne : e' ≠ e) (hj : t * (D * D) + D * e' < n)
    (hℓ : ℓ (t * (D * D) + D * e') ≠ 0) :
    stdPi n {ξ | asmRow D (diagRow ℓ ξ) t e' + (-1) * asmRow D (diagRow ℓ ξ) t e = 0} = 0 := by
  have hD : 0 < D := lt_of_le_of_lt (Nat.zero_le _) e.isLt
  set j : Fin n := ⟨t * (D * D) + D * e', hj⟩ with hjdef
  have hmeas : Measurable fun ξ : Fin n → ℝ =>
      asmRow D (diagRow ℓ ξ) t e' + (-1) * asmRow D (diagRow ℓ ξ) t e :=
    (((measurable_pi_apply e').comp (measurable_asmRow (D := D) t)).comp (measurable_diagRow ℓ)).add
      ((((measurable_pi_apply e).comp (measurable_asmRow (D := D) t)).comp (measurable_diagRow ℓ)).const_mul _)
  refine NonSmooth.stdPi_zero_null_of_affine j hmeas fun ξ => ⟨ℓ j, (∑ b : Fin D,
      if (b : ℕ) = 0 then 0 else rd (diagRow ℓ ξ) (t * (D * D) + ((b : ℕ) + D * (e' : ℕ))))
      + (-1) * asmRow D (diagRow ℓ ξ) t e, hℓ, fun x => ?_⟩
  have h1 : asmRow D (diagRow ℓ (Function.update ξ j x)) t e' = ℓ j * x + ∑ b : Fin D,
      (if (b : ℕ) = 0 then 0 else rd (diagRow ℓ ξ) (t * (D * D) + ((b : ℕ) + D * (e' : ℕ)))) := by
    unfold asmRow
    simp_rw [rd_diag_update]
    have hterm : ∀ b : Fin D, (if t * (D * D) + ((b : ℕ) + D * (e' : ℕ)) = j.val then ℓ j * x
        else rd (diagRow ℓ ξ) (t * (D * D) + ((b : ℕ) + D * (e' : ℕ))))
        = (if b = ⟨0, hD⟩ then ℓ j * x else 0)
          + (if (b : ℕ) = 0 then 0 else rd (diagRow ℓ ξ) (t * (D * D) + ((b : ℕ) + D * (e' : ℕ)))) := by
      intro b
      by_cases hb : (b : ℕ) = 0
      · have hb' : b = ⟨0, hD⟩ := Fin.ext hb
        rw [if_pos (by rw [hjdef]; simp [hb]), if_pos hb', if_pos hb, add_zero]
      · have hb' : b ≠ ⟨0, hD⟩ := fun h => hb (congrArg Fin.val h)
        rw [if_neg (by rw [hjdef]; simp only; omega), if_neg hb', if_neg hb, zero_add]
    simp_rw [hterm]
    rw [Finset.sum_add_distrib, Finset.sum_ite_eq']
    simp
  have h2 : asmRow D (diagRow ℓ (Function.update ξ j x)) t e = asmRow D (diagRow ℓ ξ) t e := by
    unfold asmRow
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [rd_diag_update, if_neg]
    rw [hjdef]
    simp only
    intro hc
    have hb := b.isLt
    have hc' : (b : ℕ) + D * (e : ℕ) = D * (e' : ℕ) := by omega
    rcases lt_or_gt_of_ne (fun h => hne (Fin.ext h)) with hlt | hlt
    · have : D * ((e' : ℕ) + 1) ≤ D * (e : ℕ) := Nat.mul_le_mul_left D hlt
      nlinarith
    · have : D * ((e : ℕ) + 1) ≤ D * (e' : ℕ) := Nat.mul_le_mul_left D hlt
      nlinarith
  rw [h1, h2]
  ring

/-- The limit standard deviations of an embedding instruction 0 (a (dO × 1) matrix applied to the constant 1):
    ℓ = 1 on the valid pairs, 0 elsewhere. -/
lemma bell_embed (h0 : ∀ m u b, S.Φ 0 m u b = 1) (hσ : S.σ 0 = 1) (hdI : S.dI (S.mat 0) = 1) (a b : Fin D) :
    bell S (0 * (D * D) + ((b : ℕ) + D * (a : ℕ))) = if (a : ℕ) < S.outD 0 ∧ (b : ℕ) < S.inD 0 then 1 else 0 := by
  have hσ' : eσ S (0 * (D * D) + ((b : ℕ) + D * (a : ℕ))) = 1 := by
    unfold eσ
    rw [block_div S.hD 0 a b, hσ, hdI]
    simp
  rw [bell_eq, hσ']
  simp_rw [eφ_block S 0 a b, h0]
  split_ifs <;> simp

/-- The block variables of the limit block point are the limit block rows. -/
lemma viewB_blockPt {K k : ℕ} (ξ : Fin (K * (D * D)) → ℝ) (t : Fin k) (c : Fin D) :
    viewB (blockPt S K k ξ) t c
      = asmRow D (zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (thetaB S K) ξ) t c := by
  simp only [viewB, blockPt, Fin.append_right, Equiv.symm_apply_apply]

lemma viewB_blockPt_singleUse {K k : ℕ} (h : SingleUse S K) (hΨ : ∀ k m u, S.Ψ k m u = 0)
    (ξ : Fin (K * (D * D)) → ℝ) (t : Fin k) (c : Fin D) :
    viewB (blockPt S K k ξ) t c = asmRow D (diagRow (bell S) ξ) t c := by
  rw [viewB_blockPt, zG_singleUse h hΨ _ le_rfl]

end TensorEngine.Blocks
