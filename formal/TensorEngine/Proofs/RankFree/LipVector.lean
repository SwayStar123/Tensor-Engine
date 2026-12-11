import TensorEngine.Proofs.RankFree.Program
import TensorEngine.Proofs.Programs.ClipMom.Seed
import TensorEngine.Proofs.StableDegree.Moments.Det
import TensorEngine.Proofs.Programs.Stability.Basic

open Finset
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- Euclidean norm of a finite array, as distinct from the row sup norm. -/
def euclid {ι : Type*} [Fintype ι] (v : ι → ℝ) : ℝ := √(∑ i, (v i) ^ 2)

lemma euclid_eq_vn {n : ℕ} (v : Row n) : euclid v = ClipMom.vn v := by
  rw [euclid, ← ClipMom.vn_sq, Real.sqrt_sq (ClipMom.vn_nonneg v)]

lemma euclid_eq_sqrt_ms {n : ℕ} (v : Row n) : euclid v ^ 2 = n * Stab.ms v := by
  rw [euclid, Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _), ← ip_self, ← StableDeg.sum_mul_self_eq]
  simp only [sq]

variable {M n : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)

lemma act_vn_sub_le {W : Draw M n} {k : ℕ} {D : ℝ} (hD : 0 ≤ D) (hn : 0 < n)
    (hw : Stab.OpNormLe (fun i j => blk W (mat k) i j / √(n : ℝ)) D) (x y : Row n) :
    ClipMom.vn (ClipMom.act mat tr W k x - ClipMom.act mat tr W k y) ≤ D * ClipMom.vn (x - y) := by
  have h := Stab.ms_op_sub_le (tr k) (blk W (mat k)) x y hw
  change Stab.ms (ClipMom.act mat tr W k x - ClipMom.act mat tr W k y) ≤ D ^ 2 * Stab.ms (x - y) at h
  apply le_of_pow_le_pow_left₀ (by decide : (2 : ℕ) ≠ 0) (mul_nonneg hD (ClipMom.vn_nonneg _))
  rw [mul_pow, ← euclid_eq_vn, ← euclid_eq_vn, euclid_eq_sqrt_ms, euclid_eq_sqrt_ms]
  nlinarith only [mul_le_mul_of_nonneg_left h (Nat.cast_nonneg n : (0 : ℝ) ≤ n)]

lemma act_vn_le {W : Draw M n} {k : ℕ} {D : ℝ} (hD : 0 ≤ D) (hn : 0 < n)
    (hw : Stab.OpNormLe (fun i j => blk W (mat k) i j / √(n : ℝ)) D) (x : Row n) :
    ClipMom.vn (ClipMom.act mat tr W k x) ≤ D * ClipMom.vn x := by
  have hz : ClipMom.act mat tr W k (0 : Row n) = 0 := by
    funext i
    cases e : tr k <;> simp [ClipMom.act, e, Ops.linear_apply, Ops.linearT_apply]
  simpa only [hz, sub_zero] using act_vn_sub_le mat tr hD hn hw x 0

private lemma act_sub_weights (W V : Draw M n) (k : ℕ) (x : Row n) :
    ClipMom.act mat tr W k x - ClipMom.act mat tr V k x = ClipMom.act mat tr (W - V) k x := by
  funext i
  cases e : tr k <;>
    simp [ClipMom.act, e, Ops.linear_apply, Ops.linearT_apply, blk, Pi.sub_apply, sub_mul,
      sum_sub_distrib, mul_sub]

lemma act_seed_gap (W V : Draw M n) {k : ℕ} (hn : 0 < n) (x : Row n) :
    ClipMom.vn (ClipMom.act mat tr W k x - ClipMom.act mat tr V k x) ≤
      (euclid (W - V) / √(n : ℝ)) * ClipMom.vn x := by
  have h0 : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  have hs : 0 < √(n : ℝ) := Real.sqrt_pos.mpr h0
  have hb :
      ∑ i, ∑ j, (blk (W - V) (mat k) i j / √(n : ℝ)) ^ 2 ≤
        (euclid (W - V) / √(n : ℝ)) ^ 2 := by
    simp only [div_pow, ← sum_div, euclid, Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)]
    apply div_le_div_of_nonneg_right _ (sq_nonneg _)
    unfold blk
    rw [Fintype.sum_prod_type]
    simp_rw [Fintype.sum_prod_type (α₁ := Fin n) (α₂ := Fin n)]
    exact single_le_sum (f := fun m : Fin M => ∑ i : Fin n, ∑ j : Fin n, (W - V) (m, i, j) ^ 2)
      (fun _ _ => sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) (mem_univ (mat k))
  rw [act_sub_weights]
  exact act_vn_le mat tr (by unfold euclid; positivity) hn (Stab.opNormLe_of_sum_sq_le hb) x

lemma vn_le_mul_row_sum {k : ℕ} {x : Row n} (G H : Fin n → Row k) {A B : ℝ}
    (hA : 0 ≤ A) (hB : 0 ≤ B) (h : ∀ i, |x i| ≤ A * (‖G i - H i‖ + B)) :
    ClipMom.vn x ≤ A * ((∑ j : Fin k, ClipMom.vn (fun i => G i j - H i j)) + B * √(n : ℝ)) := by
  let v (j : Fin k) (i : Fin n) := |G i j - H i j|
  have hrow (i : Fin n) : ‖G i - H i‖ ≤ ∑ j : Fin k, v j i := by
    apply (pi_norm_le_iff_of_nonneg (sum_nonneg fun _ _ => abs_nonneg _)).2
    intro j
    simp only [Real.norm_eq_abs, Pi.sub_apply]
    exact single_le_sum (fun l _ => abs_nonneg (G i l - H i l)) (mem_univ j)
  calc
    _ ≤ ClipMom.vn (A • ((∑ j, v j) + fun _ => B)) := by
      apply ClipMom.vn_le_of_abs_le_vn
      intro i
      refine (h i).trans ?_
      simp only [Pi.smul_apply, Pi.add_apply, smul_eq_mul, Finset.sum_apply]
      exact mul_le_mul_of_nonneg_left (add_le_add (hrow i) le_rfl) hA
    _ ≤ _ := by
      rw [ClipMom.vn_smul, abs_of_nonneg hA]
      apply mul_le_mul_of_nonneg_left _ hA
      have hs := ClipMom.vn_sum_le Finset.univ v
      simp only [v, ClipMom.vn_abs] at hs
      have hc : ClipMom.vn (fun _ : Fin n => B) = B * √(n : ℝ) := by
        rw [ClipMom.vn_const, abs_of_nonneg hB]
      exact (ClipMom.vn_add_le _ _).trans (add_le_add hs hc.le)

end TensorEngine.Programs.RankFree
