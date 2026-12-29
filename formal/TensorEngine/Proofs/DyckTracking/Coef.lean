/- P479 Corollary 2*: the regression coefficients and pivots of the hat recursion are polynomial in the Gram moments and
   the inverse pivots, by Cholesky and back substitution. -/
import TensorEngine.Proofs.DyckTracking.DualHat

open MeasureTheory ProbabilityTheory Finset Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

section Triangular

variable {L : ℕ → ℕ → ℝ} {l c : ℕ → ℝ} {Λ D : ℝ}

/-- Back substitution on a triangular system: the solution has an `ℓ¹` norm exponential in the number of unknowns. -/
lemma one_add_sum_abs_le (hΛ : 0 ≤ Λ) (hD : 0 ≤ D) (hL0 : ∀ t s, t < s → L t s = 0) (S : Finset ℕ)
    (hdiag : ∀ t ∈ S, 1 ≤ D * L t t) (hL : ∀ t ∈ S, ∀ s, |L t s| ≤ Λ) (hl : ∀ s ∈ S, |l s| ≤ Λ)
    (heq : ∀ s ∈ S, l s = ∑ t ∈ S, c t * L t s) : 1 + ∑ t ∈ S, |c t| ≤ (1 + D * Λ) ^ S.card := by
  induction S using Finset.induction_on_min with
  | empty => simp
  | insert a S ha ih =>
    have haS : a ∉ S := fun h => lt_irrefl a (ha a h)
    have e : ∀ s ∈ S, l s = ∑ t ∈ S, c t * L t s := fun s hs => by
      rw [heq s (mem_insert_of_mem hs), sum_insert haS, hL0 a s (ha s hs), mul_zero, zero_add]
    have ih' := ih (fun t ht => hdiag t (mem_insert_of_mem ht)) (fun t ht => hL t (mem_insert_of_mem ht))
      (fun s hs => hl s (mem_insert_of_mem hs)) e
    have hd := hdiag a (mem_insert_self _ _)
    have ha1 := heq a (mem_insert_self _ _)
    rw [sum_insert haS] at ha1
    have hs : |∑ t ∈ S, c t * L t a| ≤ Λ * ∑ t ∈ S, |c t| := by
      refine (abs_sum_le_sum_abs _ _).trans ?_
      rw [mul_sum]
      exact sum_le_sum fun t ht => by
        rw [abs_mul, mul_comm]
        exact mul_le_mul_of_nonneg_right (hL t (mem_insert_of_mem ht) a) (abs_nonneg _)
    have hLa : 0 ≤ L a a := by
      by_contra hneg
      nlinarith [mul_nonneg hD (neg_nonneg.2 (not_le.1 hneg).le)]
    have hc : |c a| * L a a ≤ Λ * (1 + ∑ t ∈ S, |c t|) := by
      have : c a * L a a = l a - ∑ t ∈ S, c t * L t a := by linarith
      calc |c a| * L a a = |c a * L a a| := by rw [abs_mul, abs_of_nonneg hLa]
        _ ≤ |l a| + |∑ t ∈ S, c t * L t a| := (congrArg abs this).trans_le (abs_sub _ _)
        _ ≤ Λ * (1 + ∑ t ∈ S, |c t|) := by linarith [hl a (mem_insert_self _ _)]
    have hca : |c a| ≤ D * Λ * (1 + ∑ t ∈ S, |c t|) := by
      have h1 : |c a| ≤ D * (|c a| * L a a) := by nlinarith [abs_nonneg (c a)]
      calc |c a| ≤ D * (|c a| * L a a) := h1
        _ ≤ D * (Λ * (1 + ∑ t ∈ S, |c t|)) := mul_le_mul_of_nonneg_left hc hD
        _ = _ := by ring
    rw [sum_insert haS, card_insert_of_notMem haS, pow_succ]
    have h0 : 0 ≤ 1 + D * Λ := by positivity
    calc 1 + (|c a| + ∑ t ∈ S, |c t|) ≤ (1 + ∑ t ∈ S, |c t|) * (1 + D * Λ) := by
          nlinarith [sum_nonneg fun t (_ : t ∈ S) => abs_nonneg (c t)]
      _ ≤ _ := mul_le_mul_of_nonneg_right ih' h0

end Triangular

lemma abs_le_one_add_of_sq_le {x Λ : ℝ} (h : x ^ 2 ≤ Λ) : |x| ≤ 1 + Λ := by
  rcases le_total |x| 1 with h1 | h1
  · nlinarith [sq_nonneg x]
  · nlinarith [sq_abs x, abs_nonneg x]

section Program

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ} {U : Usage C M 0} {n : PosProfile C}

/-- The entries of a row of the stage-`k` Cholesky factor are bounded by the root of its diagonal Gram entry. -/
lemma cholRec_sq_le_popGram (h : FreeReusable U K) (hk : k < K) {t s : ℕ} (ht : t ≤ k) :
    cholRec (cls U.skeleton.mat U.skeleton.tr) (popGram (moving U n).σ (frz U n) (lawAt U n k)) t s ^ 2 ≤
      popGram (moving U n).σ (frz U n) (lawAt U n k) t t := by
  have hL2 := population_inp_memLp h.borel (h.growth n) hk
  by_cases hs : s ≤ k
  · have hsum := sum_cholRec_popGram (mat := U.skeleton.mat) (tr := U.skeleton.tr) hL2 (a := t) (b := t)
      (K := k + 1) (Nat.lt_succ_of_le ht) rfl
    refine le_of_eq_of_le (sq _) (hsum ▸ ?_)
    exact single_le_sum (f := fun s : Fin (k + 1) => cholRec (cls U.skeleton.mat U.skeleton.tr)
      (popGram (moving U n).σ (frz U n) (lawAt U n k)) t s * cholRec (cls U.skeleton.mat U.skeleton.tr)
      (popGram (moving U n).σ (frz U n) (lawAt U n k)) t s) (fun _ _ => mul_self_nonneg _)
      (mem_univ (⟨s, Nat.lt_succ_of_le hs⟩ : Fin (k + 1)))
  · rw [cholRec_gt _ _ (lt_of_le_of_lt ht (not_le.1 hs)), zero_pow two_ne_zero]
    exact integral_nonneg fun u => mul_self_nonneg _

/-- The pivot is at most the diagonal Gram entry of its input. -/
lemma pivot_le_popGram (h : FreeReusable U K) (hk : k < K) :
    pivot U n k ≤ popGram (moving U n).σ (frz U n) (lawAt U n k) k k := by
  have hL2 := population_inp_memLp h.borel (h.growth n) hk
  change qStar U.skeleton.mat U.skeleton.tr (moving U n).σ (frz U n) (lawAt U n k) ≤ _
  rw [qStar_eq_cholRec_sq hL2]
  exact cholRec_sq_le_popGram h hk le_rfl

/-- The diagonal Gram entries of the first `k` inputs are bounded by the moments of the hats and the row. -/
lemma popGram_le_hatMoment (h : FreeReusable U K) (hk : k < K) (hp : ∀ j < k, 0 < pivot U n j) {A : ℝ} {d : ℕ}
    (hg : ∀ r < K, Osc A d (touched U r) (gate₀ U r)) {t : ℕ} (ht : t ≤ k) :
    popGram (moving U n).σ (frz U n) (lawAt U n k) t t ≤ A ^ 2 * hatMoment U n k (2 * d) := by
  have htK : t < K := ht.trans_lt hk
  have hm : Measurable fun z : Row k => inp (moving U n).σ (frz U n) k t z := by
    have e : (fun z : Row k => inp (moving U n).σ (frz U n) k t z) = fun z => gate₀ U t (GenX.restrRow ht z) :=
      funext (inpAt_eq ht)
    rw [e]
    exact (hg t htK).meas.comp (GenX.measurable_restrRow _)
  have hpt : ∀ z : Row k, inp (moving U n).σ (frz U n) k t z * inp (moving U n).σ (frz U n) k t z ≤
      A ^ 2 * (1 + ‖z‖) ^ (2 * d) := fun z => by
    have h1 : |inp (moving U n).σ (frz U n) k t z| ≤ A * (1 + ‖z‖) ^ d := by
      rw [show inp (moving U n).σ (frz U n) k t z = gate₀ U t (GenX.restrRow ht z) from inpAt_eq ht z]
      exact ((hg t htK).growth _).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
        (add_le_add le_rfl (norm_restrRow_le ht z)) d) (hg t htK).nonneg)
    calc _ = |inp (moving U n).σ (frz U n) k t z| * |inp (moving U n).σ (frz U n) k t z| := (abs_mul_abs_self _).symm
      _ ≤ (A * (1 + ‖z‖) ^ d) * (A * (1 + ‖z‖) ^ d) := mul_self_le_mul_self (abs_nonneg _) h1
      _ = _ := by
        rw [two_mul, pow_add]
        ring
  have hm2 : Measurable fun z : Row k => inp (moving U n).σ (frz U n) k t z * inp (moving U n).σ (frz U n) k t z :=
    hm.mul hm
  unfold popGram
  rw [lawAt_eq_hat h hk.le hp, integral_map (measurable_rowOf h hk.le).aemeasurable hm2.aestronglyMeasurable,
    hatMoment, ← integral_const_mul]
  refine integral_mono_of_nonneg (ae_of_all _ fun x => mul_self_nonneg _)
    ((integrable_moment h hk.le (2 * d)).const_mul _) (ae_of_all _ fun x => (hpt _).trans ?_)
  exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith [norm_nonneg x]) _) (sq_nonneg A)

omit [Fintype C] [Nonempty C] in
lemma sum_abs_hatCoef (k : ℕ) : ∑ a, |hatCoef U n k a| =
    ∑ t ∈ U.skeleton.keep (moving U n) k (cls U.skeleton.mat U.skeleton.tr k), |U.skeleton.coef (moving U n) k t| := by
  have hsub : U.skeleton.keep (moving U n) k (cls U.skeleton.mat U.skeleton.tr k) ⊆ range k :=
    fun t ht => mem_range.2 (mem_retained_iff.1 ht).1
  rw [← inter_eq_right.2 hsub, ← sum_ite_mem,
    ← Fin.sum_univ_eq_sum_range (fun t => if t ∈ U.skeleton.keep (moving U n) k (cls U.skeleton.mat U.skeleton.tr k)
      then |U.skeleton.coef (moving U n) k t| else 0) k]
  refine sum_congr rfl fun a _ => ?_
  simp only [hatCoef]
  split_ifs <;> simp

/-- The regression coefficients are polynomial in the diagonal Gram entries and the inverse root pivots. -/
lemma sum_abs_hatCoef_le_live (h : FreeReusable U K) (hk : k < K) {Λ D : ℝ} (hΛ : 0 ≤ Λ) (hD : 0 ≤ D)
    (hΓ : ∀ t ≤ k, popGram (moving U n).σ (frz U n) (lawAt U n k) t t ≤ Λ)
    (hDp : ∀ j < k, 0 < pivot U n j → 1 ≤ D * √(pivot U n j)) : ∑ a, |hatCoef U n k a| ≤ (1 + D * (1 + Λ)) ^ k := by
  have hL2 := population_inp_memLp h.borel (h.growth n) hk
  have eL : cholRec (cls U.skeleton.mat U.skeleton.tr) (popGram (moving U n).σ (frz U n) (lawAt U n k)) = cholAt U n k := by
    simp only [cholAt, cholStar]
    rw [lawAt_eq_limLaw]
  set S := U.skeleton.keep (moving U n) k (cls U.skeleton.mat U.skeleton.tr k) with hS
  have hSk : ∀ t ∈ S, t < k := fun t ht => (mem_retained_iff.1 ht).1
  have hLb : ∀ t ≤ k, ∀ s, |cholAt U n k t s| ≤ 1 + Λ := fun t ht s => by
    rw [← eL]
    exact abs_le_one_add_of_sq_le ((cholRec_sq_le_popGram h hk ht).trans (hΓ t ht))
  have hdiag : ∀ t ∈ S, 1 ≤ D * cholAt U n k t t := fun t ht => by
    have hnn : 0 ≤ cholAt U n k t t := by
      simp only [cholAt, cholStar]
      rw [cholRec_diag]
      exact sqrt_nonneg _
    rw [← Real.sqrt_sq hnn, cholAt_diag_sq h hk.le (hSk t ht)]
    exact hDp t (hSk t ht) ((mem_keep_iff_positive h.borel (h.growth n) hk).mp ht).2.2
  have key := one_add_sum_abs_le (L := cholAt U n k) (l := cholAt U n k k) (c := U.skeleton.coef (moving U n) k)
    (Λ := 1 + Λ) (D := D) (by positivity) hD (fun t s hts => cholRec_gt _ _ hts) S hdiag
    (fun t ht s => hLb t (hSk t ht).le s) (fun s _ => hLb k le_rfl s) fun s hs => by
      have := cholRec_eq_sum_cStar (mat := U.skeleton.mat) (tr := U.skeleton.tr) hL2 (hSk s hs)
      rwa [eL] at this
  have hcard : S.card ≤ k := (card_le_card (fun t ht => mem_range.2 (hSk t ht))).trans (by simp)
  have hB : 1 ≤ 1 + D * (1 + Λ) := by nlinarith
  rw [sum_abs_hatCoef]
  linarith [pow_le_pow_right₀ hB hcard]

lemma sum_abs_hatCoef_le (h : FreeReusable U K) (hk : k < K) {Λ D : ℝ} (hΛ : 0 ≤ Λ) (hD : 0 ≤ D)
    (hΓ : ∀ t ≤ k, popGram (moving U n).σ (frz U n) (lawAt U n k) t t ≤ Λ)
    (hDp : ∀ j < k, 1 ≤ D * √(pivot U n j)) : ∑ a, |hatCoef U n k a| ≤ (1 + D * (1 + Λ)) ^ k :=
  sum_abs_hatCoef_le_live h hk hΛ hD hΓ fun j hj _ => hDp j hj

end Program

end TensorEngine.DyckTracking
