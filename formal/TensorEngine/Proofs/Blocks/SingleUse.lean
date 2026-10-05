/- Single-use block programs (round 4, T10): forward passes in which no block matrix is used twice before the horizon
   (a layer with distinct weights at init) and no moments. The embedded square program then uses every square matrix
   at most once, so (1) it is rank stable with no hypothesis (`singleUse_rankStable`), and (2) its limit row map is
   diagonal (Yang's gradient-independence form, `NonSmooth.zG_star_diag`): Z_c = ℓ_c ξ_c with ℓ_c² the limit mean
   square of the input of square instruction c (`bell`, defined by recursion on c), for ANY measurable nonlinearities,
   piecewise ones included (`zG_singleUse`). -/
import TensorEngine.Proofs.Blocks.PwBlock
import TensorEngine.Proofs.Programs.NonSmooth.Diag

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX Programs.GenX.NonSmooth
open Limits (PseudoLipschitz)

variable {D : ℕ} (S : Spec D)

/-- Labels injective on all channel pairs (as `Spec.mk'`), forward uses only, and the block instructions before the
    horizon K use pairwise distinct matrices. -/
structure SingleUse (K : ℕ) : Prop where
  lab : ∀ w w' a a' b b', S.lab w a b = S.lab w' a' b' → w = w' ∧ a = a' ∧ b = b'
  fwd : ∀ k, S.tr k = false
  mat : ∀ k k', k < k' → k' < K → S.mat k ≠ S.mat k'

variable {S}

/-- In a single-use program no square matrix is used twice before the horizon K D². -/
lemma SingleUse.eMat_ne {K : ℕ} (h : SingleUse S K) {a b : ℕ} (hab : a < b) (hb : b < K * (D * D)) :
    eMat S a ≠ eMat S b := by
  intro heq
  have hDD := Nat.mul_pos S.hD S.hD
  unfold eMat at heq
  simp only [h.fwd, Bool.false_eq_true, if_false] at heq
  obtain ⟨hw, h1, h2⟩ := h.lab _ _ _ _ _ _ heq
  have hkb : b / (D * D) < K := by rw [Nat.div_lt_iff_lt_mul hDD]; exact hb
  have hk : a / (D * D) = b / (D * D) := by
    by_contra hne
    rcases lt_or_gt_of_ne hne with hlt | hlt
    · exact h.mat _ _ hlt hkb hw
    · exact h.mat _ _ hlt (lt_of_le_of_lt (Nat.div_le_div_right hab.le) hkb) hw.symm
  have hsub : S.sub a = S.sub b := Prod.ext h1 h2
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
    have hf := h.fwd
    unfold cls oppClass at ht
    simp only [eTr, hf, Bool.false_eq_true, if_false] at ht
    have := congrArg Fin.val ht
    simp [bClass] at this
    omega

/-- The limit block rows of a single-use program without moments: channel a of row t is
    Σ_b ℓ_(t D² + b + D a) ξ_(t D² + b + D a). -/
lemma blockZ_singleUse {K : ℕ} (h : SingleUse S K) (hΨ : ∀ k m u, S.Ψ k m u = 0) (ξ : Fin (K * (D * D)) → ℝ)
    (t : Fin K) : blockZ S K ξ t = asmRow D (diagRow (bell S) ξ) t := by
  unfold blockZ
  rw [zG_singleUse h hΨ _ le_rfl]

end TensorEngine.Blocks
