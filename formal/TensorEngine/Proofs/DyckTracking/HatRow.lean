/- P479 Lemma 2* (B): the hat recursion as a kernel step on the hat law, the Yang shift of the new row slot, and
   polynomial growth of the triangular map Ψ. -/
import TensorEngine.Proofs.DyckTracking.Hat
import TensorEngine.Proofs.DyckTracking.HatStep

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical Matrix

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward
open TensorEngine.Programs.GenX (eg_fin)

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K j k m : ℕ} {U : Usage C M} {n : PosProfile C}

variable (U n) in
/-- The shift Ż_k z = Σ_t γ_k κ_{k,t} x_t(z) of the new row slot over the earlier opposite uses. -/
def yangShift (k : ℕ) (z : Row k) : ℝ := ∑ t : Fin k, yangLink U n k t * inpAt U n k t z

omit [Fintype C] [Nonempty C] in
lemma rowOf_succ (z : Row (k + 1)) : rowOf U n (k + 1) z =
    append (rowOf U n k (Fin.init z)) (z (Fin.last k) + yangShift U n k (rowOf U n k (Fin.init z))) := rfl

variable (U n) in
/-- The coefficients of the earlier hats in the conditional mean of the hat k. -/
def hatCoef (k : ℕ) : Fin k → ℝ := fun a =>
  if a.val ∈ U.skeleton.keep (moving U n) k (cls U.skeleton.mat U.skeleton.tr k) then
    U.skeleton.coef (moving U n) k a else 0

omit [Fintype C] [Nonempty C] in
lemma hatStep_eq (p : (Fin k → ℝ) × ℝ) :
    hatStep U n k p = append p.1 (hatCoef U n k ⬝ᵥ p.1 + √(pivot U n k) * p.2) := by
  unfold hatStep append
  congr 1
  have hsub : U.skeleton.keep (moving U n) k (cls U.skeleton.mat U.skeleton.tr k) ⊆ range k :=
    fun t ht => mem_range.2 (mem_retained_iff.1 ht).1
  have e : ∑ t ∈ U.skeleton.keep (moving U n) k (cls U.skeleton.mat U.skeleton.tr k),
      U.skeleton.coef (moving U n) k t * eg p.1 t = hatCoef U n k ⬝ᵥ p.1 := by
    rw [← inter_eq_right.2 hsub, ← sum_ite_mem, dotProduct]
    simp_rw [hatCoef, ite_mul, zero_mul]
    rw [← Fin.sum_univ_eq_sum_range (fun t => if t ∈ U.skeleton.keep (moving U n) k
      (cls U.skeleton.mat U.skeleton.tr k) then U.skeleton.coef (moving U n) k t * eg p.1 t else 0) k]
    refine sum_congr rfl fun a _ => ?_
    simp only [eg_fin _ a.isLt]
  rw [e]

section Poly

lemma PolyBounded.of_abs_le {f g : Row k → ℝ} (hg : PolyBounded g) (h : ∀ u, |f u| ≤ |g u|) : PolyBounded f := by
  obtain ⟨A, p, hp⟩ := hg
  exact ⟨A, p, fun u => (h u).trans (hp u)⟩

lemma PolyBounded.comp_norm {f : Row m → ℝ} {r : Row k → Row m} (hf : PolyBounded f)
    (hr : PolyBounded fun u => ‖r u‖) : PolyBounded fun u => f (r u) := by
  obtain ⟨A, hA, p, hp⟩ := hf.exists_nonneg
  obtain ⟨B, hB, e, he⟩ := hr.exists_nonneg
  refine ⟨A * (1 + B) ^ p, e * p, fun u => ?_⟩
  have hx : 1 ≤ (1 + ‖u‖) ^ e := one_le_pow₀ (one_le_one_add_norm u)
  have hn : ‖r u‖ ≤ B * (1 + ‖u‖) ^ e := by simpa only [abs_norm] using he u
  have h1 : 1 + ‖r u‖ ≤ (1 + B) * (1 + ‖u‖) ^ e := by nlinarith
  calc |f (r u)| ≤ A * (1 + ‖r u‖) ^ p := hp _
    _ ≤ A * ((1 + B) * (1 + ‖u‖) ^ e) ^ p := by gcongr
    _ = _ := by rw [mul_pow, ← pow_mul]; ring

variable {f : Row (k + 1) → ℝ} (h : Reusable U K)
include h

lemma polyBounded_yangShift (hk : k ≤ K) : PolyBounded (yangShift U n k) := by
  refine PolyBounded.sum _ fun t _ => PolyBounded.mul (PolyBounded.const _) ?_
  have e : inpAt U n k t = inp (moving U n).σ (clippedFrozen U.skeleton (moving U n) K) k t :=
    (inp_clippedFrozen_eq (t.isLt.trans_le hk)).symm
  rw [e]
  exact polyBounded_inp (polynomial_clippedFrozen (h.growth n)) t

lemma polyBounded_norm_rowOf (hk : k ≤ K) : PolyBounded fun z : Row k => ‖rowOf U n k z‖ := by
  induction k with
  | zero => exact ⟨0, 0, fun z => by simp [Subsingleton.elim (rowOf U n 0 z) 0]⟩
  | succ k ih =>
    have hk' : k ≤ K := Nat.le_of_succ_le hk
    have hinit : PolyBounded fun z : Row (k + 1) => ‖rowOf U n k (Fin.init z)‖ :=
      (ih hk').comp Fin.init fun z => norm_init_le z
    have hlast : PolyBounded fun z : Row (k + 1) => z (Fin.last k) + yangShift U n k (rowOf U n k (Fin.init z)) := by
      refine PolyBounded.add ⟨1, 1, fun z => ?_⟩ (PolyBounded.comp_norm (polyBounded_yangShift h hk') hinit)
      simpa using (norm_le_pi_norm z (Fin.last k)).trans (le_add_of_nonneg_left zero_le_one)
    refine PolyBounded.of_abs_le (PolyBounded.add hinit (PolyBounded.of_abs_le hlast fun z => (abs_abs _).le)) fun z => ?_
    rw [rowOf_succ, abs_norm]
    exact (Limits.norm_snoc_le _ _).trans (le_abs_self _)

omit h in
lemma integrable_hatStep (hf : Measurable f) (hb : PolyBounded f) :
    Integrable (fun p => f (hatStep U n k p)) ((hatLaw U n k).prod (gaussianReal 0 1)) := by
  obtain ⟨A, hA, p, hp⟩ := hb.exists_nonneg
  set Cc := ∑ a, |hatCoef U n k a| with hCc
  set s := √(pivot U n k) with hs
  have hs0 : 0 ≤ s := sqrt_nonneg _
  have hCc0 : 0 ≤ Cc := sum_nonneg fun a _ => abs_nonneg _
  refine Integrable.mono' (((CameronMartin.integrable_pow_gaussLaw (hatMat U n k) (2 * p)).mul_prod
    (Limits.integrable_one_add_abs_pow p 1)).const_mul (A * (1 + Cc + s) ^ p))
    ((hf.comp (measurable_hatStep k)).aestronglyMeasurable) (Filter.Eventually.of_forall fun q => ?_)
  obtain ⟨x, ξ⟩ := q
  simp only [hatStep_eq, Real.norm_eq_abs]
  have hy : |hatCoef U n k ⬝ᵥ x + s * ξ| ≤ Cc * ‖x‖ + s * |ξ| :=
    (abs_add_le _ _).trans (add_le_add (abs_dot_le le_rfl x) (by rw [abs_mul, abs_of_nonneg hs0]))
  have h1 := Limits.one_add_norm_snoc_le x (hatCoef U n k ⬝ᵥ x + s * ξ)
  have h2 : 1 + |hatCoef U n k ⬝ᵥ x + s * ξ| ≤ (1 + Cc + s) * (1 + ‖x‖) * (1 + |ξ|) := by
    nlinarith [norm_nonneg x, abs_nonneg ξ, mul_nonneg hCc0 (norm_nonneg x), mul_nonneg hs0 (abs_nonneg ξ),
      mul_nonneg (norm_nonneg x) (abs_nonneg ξ), mul_nonneg hCc0 (mul_nonneg (norm_nonneg x) (abs_nonneg ξ)),
      mul_nonneg hs0 (mul_nonneg (norm_nonneg x) (abs_nonneg ξ)), mul_nonneg hs0 (norm_nonneg x),
      mul_nonneg hCc0 (abs_nonneg ξ)]
  have h3 : 1 + ‖append x (hatCoef U n k ⬝ᵥ x + s * ξ)‖ ≤ (1 + Cc + s) * ((1 + ‖x‖) ^ 2 * (1 + |ξ|)) := by
    refine h1.trans ?_
    calc (1 + ‖x‖) * (1 + |hatCoef U n k ⬝ᵥ x + s * ξ|) ≤ (1 + ‖x‖) * ((1 + Cc + s) * (1 + ‖x‖) * (1 + |ξ|)) :=
          mul_le_mul_of_nonneg_left h2 (by positivity)
      _ = _ := by ring
  calc |f (append x (hatCoef U n k ⬝ᵥ x + s * ξ))| ≤ A * (1 + ‖append x (hatCoef U n k ⬝ᵥ x + s * ξ)‖) ^ p := hp _
    _ ≤ A * ((1 + Cc + s) * ((1 + ‖x‖) ^ 2 * (1 + |ξ|))) ^ p := by gcongr
    _ = _ := by rw [mul_pow, mul_pow, ← pow_mul, mul_comm 2 p]; ring

/-- Integrating over the hats of the next level is the kernel step of the hat recursion. -/
lemma integral_hatLaw_succ (hk : k < K) (hf : Measurable f) (hb : PolyBounded f) :
    ∫ x, f x ∂hatLaw U n (k + 1) =
      ∫ x, kernel (fun x' => hatCoef U n k ⬝ᵥ x') (√(pivot U n k)) f x ∂hatLaw U n k := by
  rw [hat_kernel h hk, integral_map (measurable_hatStep k).aemeasurable hf.aestronglyMeasurable,
    integral_prod _ (integrable_hatStep hf hb)]
  refine integral_congr_ae (ae_of_all _ fun x => ?_)
  simp only [kernel, hatStep_eq]

end Poly

end TensorEngine.DyckTracking
