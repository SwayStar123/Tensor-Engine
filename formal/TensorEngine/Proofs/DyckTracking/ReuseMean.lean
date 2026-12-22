/- P486 Corollary 2*(2), the row kernel: the population row law of a reusable prefix without zero pivots is the Gaussian
   step with the mean "Yang shift plus regression on the hats recovered from the row", and that mean grows polynomially
   with constants given by the hat controls of Corollary 2*(1). -/
import TensorEngine.Proofs.DyckTracking.HatChain
import TensorEngine.Proofs.DyckTracking.HatRow

open MeasureTheory ProbabilityTheory Finset Real
open scoped Matrix

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward
open TensorEngine.Programs.GenX (restrRow measurable_restrRow)

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ} {U : Usage C M 0} {n : PosProfile C}

variable (U n) in
/-- The hats of a row: the inverse of the triangular map `rowOf`. -/
def hatOf : (k : ℕ) → Row k → Row k
  | 0 => fun _ => Fin.elim0
  | k + 1 => fun u => append (hatOf k (Fin.init u)) (u (Fin.last k) - yangShift U n k (Fin.init u))

variable (U n) in
/-- The conditional mean of the new row coordinate: the Yang shift plus the regression on the hats of the row. -/
def rowMean (k : ℕ) (u : Row k) : ℝ := yangShift U n k u + hatCoef U n k ⬝ᵥ hatOf U n k u

omit [Fintype C] [Nonempty C] in
lemma hatOf_rowOf (k : ℕ) (x : Row k) : hatOf U n k (rowOf U n k x) = x := by
  induction k with
  | zero => exact Subsingleton.elim _ _
  | succ k ih =>
    have e : Fin.init (rowOf U n (k + 1) x) = rowOf U n k (Fin.init x) := by
      rw [rowOf_succ]
      exact Fin.init_snoc _ _
    simp only [hatOf]
    rw [e, ih, rowOf_succ]
    simp only [append, Fin.snoc_last, add_sub_cancel_right]
    exact Fin.snoc_init_self x

section Mean

variable (h : FreeReusable U K)
include h

lemma measurable_yangShift (hk : k ≤ K) : Measurable (yangShift U n k) := by
  refine Finset.measurable_sum _ fun t _ => measurable_const.mul ?_
  have e : inpAt U n k t = fun z => gate₀ U t (restrRow t.isLt.le z) := funext (inpAt_eq t.isLt.le)
  rw [e]
  exact (h.gate_meas (t.isLt.trans_le hk) 0).comp (measurable_restrRow t.isLt.le)

lemma measurable_hatOf : ∀ {k : ℕ}, k ≤ K → Measurable (hatOf U n k)
  | 0, _ => measurable_const
  | k + 1, hk => by
    have hA : Measurable fun u : Row (k + 1) => hatOf U n k (Fin.init u) :=
      (measurable_hatOf (Nat.le_of_succ_le hk)).comp (measurable_init k)
    have hB : Measurable fun u : Row (k + 1) => yangShift U n k (Fin.init u) :=
      (measurable_yangShift h (Nat.le_of_succ_le hk)).comp (measurable_init k)
    exact (measurable_snoc k).comp (hA.prodMk ((measurable_pi_apply _).sub hB))

lemma measurable_rowMean (hk : k ≤ K) : Measurable (rowMean U n k) := by
  refine (measurable_yangShift h hk).add ?_
  unfold dotProduct
  exact Finset.measurable_sum _ fun a _ => measurable_const.mul ((measurable_pi_apply a).comp (measurable_hatOf h hk))

/-- **The row kernel**: the next population row is the Gaussian step with the mean `rowMean`. -/
theorem lawAt_succ_eq (hk : k < K) (hp : ∀ j < k + 1, 0 < pivot U n j) :
    lawAt U n (k + 1) = ((lawAt U n k).prod (gaussianReal 0 1)).map (extend (rowMean U n k) (√(pivot U n k))) := by
  rw [lawAt_eq_hat h hk hp, lawAt_eq_hat h hk.le fun j hj => hp j (hj.trans (Nat.lt_succ_self k)), hat_kernel h hk,
    Measure.map_map (measurable_rowOf h hk) (measurable_hatStep k),
    TensorEngine.Programs.prod_map_left _ _ (measurable_rowOf h hk.le),
    Measure.map_map (measurable_extend (measurable_rowMean h hk.le) _)
      ((measurable_rowOf h hk.le).prodMap measurable_id)]
  congr 1
  funext p
  simp only [Function.comp_apply, Prod.map_fst, Prod.map_snd, id, extend, rowOf_succ, hatStep, rowMean,
    hatOf_rowOf, append, Fin.init_snoc, Fin.snoc_last]
  congr 1
  ring

end Mean

section Growth

variable {A Λ : ℝ} {d : ℕ}

private lemma norm_init_le (u : Row (k + 1)) : ‖Fin.init u‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun i => norm_le_pi_norm u i.castSucc

private lemma abs_sub_yangShift_le (hA : 0 ≤ A) (hd : 1 ≤ d) (hg : ∀ r < K, Osc A d (touched U r) (gate₀ U r))
    (hΛ : ∑ t : Fin k, |yangLink U n k t| ≤ Λ) (hk : k < K) (u : Row (k + 1)) :
    |u (Fin.last k) - yangShift U n k (Fin.init u)| ≤ (1 + A * (1 + Λ)) * (1 + ‖u‖) ^ d := by
  have hΛ0 : 0 ≤ Λ := (sum_nonneg fun _ _ => abs_nonneg _).trans hΛ
  have h1 : |yangShift U n k (Fin.init u)| ≤ A * (1 + Λ) * (1 + ‖u‖) ^ d :=
    ((osc_yangShift hA hg hk.le).growth _).trans (mul_le_mul (mul_le_mul_of_nonneg_left (by linarith) hA)
      (pow_le_pow_left₀ (by positivity) (by linarith [norm_init_le u]) d) (by positivity) (by positivity))
  have h2 : |u (Fin.last k)| ≤ (1 + ‖u‖) ^ d :=
    (norm_le_pi_norm u (Fin.last k)).trans ((le_add_of_nonneg_left zero_le_one).trans
      (le_self_pow₀ (one_le_one_add_norm u) (by omega)))
  calc _ ≤ |u (Fin.last k)| + |yangShift U n k (Fin.init u)| := abs_sub _ _
    _ ≤ _ := by nlinarith

/-- The hats of a row are polynomially bounded by the row, with the Yang links of the prefix bounded. -/
lemma norm_hatOf_le {m : ℕ} (hA : 0 ≤ A) (hd : 1 ≤ d) (hg : ∀ r < K, Osc A d (touched U r) (gate₀ U r))
    (hm : m ≤ K) (hΛ : ∀ j < m, ∑ t : Fin j, |yangLink U n j t| ≤ Λ) :
    ∀ {k : ℕ}, k ≤ m → ∀ u : Row k, ‖hatOf U n k u‖ ≤ k * (1 + A * (1 + Λ)) * (1 + ‖u‖) ^ d
  | 0, _, u => by
    rw [Subsingleton.elim (hatOf U n 0 u) 0, norm_zero]
    simp
  | k + 1, hk, u => by
    have hk' : k < m := hk
    have ih := norm_hatOf_le hA hd hg hm hΛ hk'.le (Fin.init u)
    have hy := abs_sub_yangShift_le hA hd hg (hΛ k hk') (hk'.trans_le hm) u
    have hc : 0 ≤ 1 + A * (1 + Λ) := by
      have : 0 ≤ Λ := (sum_nonneg fun _ _ => abs_nonneg _).trans (hΛ k hk')
      positivity
    have hp : (1 + ‖Fin.init u‖) ^ d ≤ (1 + ‖u‖) ^ d :=
      pow_le_pow_left₀ (by positivity) (by linarith [norm_init_le u]) d
    calc ‖hatOf U n (k + 1) u‖ ≤ ‖hatOf U n k (Fin.init u)‖ + |u (Fin.last k) - yangShift U n k (Fin.init u)| :=
          Limits.norm_snoc_le _ _
      _ ≤ k * (1 + A * (1 + Λ)) * (1 + ‖u‖) ^ d + (1 + A * (1 + Λ)) * (1 + ‖u‖) ^ d :=
          add_le_add (ih.trans (mul_le_mul_of_nonneg_left hp (by positivity))) hy
      _ = _ := by
        push_cast
        ring

/-- The conditional mean of the next row coordinate is polynomially bounded by the row. -/
lemma abs_rowMean_le {m : ℕ} (hA : 0 ≤ A) (hd : 1 ≤ d) (hg : ∀ r < K, Osc A d (touched U r) (gate₀ U r))
    (hm : m ≤ K) (hΛ : ∀ j < m, ∑ t : Fin j, |yangLink U n j t| ≤ Λ) {Cc : ℝ} (hk : k < m)
    (hC : ∑ a, |hatCoef U n k a| ≤ Cc) (u : Row k) :
    |rowMean U n k u| ≤ (A * (1 + Λ) + Cc * (m * (1 + A * (1 + Λ)))) * (1 + ‖u‖) ^ d := by
  have hΛ0 : 0 ≤ Λ := (sum_nonneg fun _ _ => abs_nonneg _).trans (hΛ k hk)
  have hC0 : 0 ≤ Cc := (sum_nonneg fun _ _ => abs_nonneg _).trans hC
  have h1 : |yangShift U n k u| ≤ A * (1 + Λ) * (1 + ‖u‖) ^ d :=
    ((osc_yangShift hA hg (hk.le.trans hm)).growth u).trans (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (by linarith [hΛ k hk]) hA) (by positivity))
  have h2 : |hatCoef U n k ⬝ᵥ hatOf U n k u| ≤ Cc * (m * (1 + A * (1 + Λ)) * (1 + ‖u‖) ^ d) :=
    (CameronMartin.abs_dot_le hC _).trans (mul_le_mul_of_nonneg_left
      ((norm_hatOf_le hA hd hg hm hΛ hk.le u).trans (by
        gcongr)) hC0)
  calc |rowMean U n k u| ≤ |yangShift U n k u| + |hatCoef U n k ⬝ᵥ hatOf U n k u| := abs_add_le _ _
    _ ≤ _ := by nlinarith

end Growth

end TensorEngine.DyckTracking
