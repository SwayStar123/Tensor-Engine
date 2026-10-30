/- Empirical moments `mom q v = (1/n) Σ_i |v_i|^q`: algebra (power means), the bound by a pointwise bound, and the
   bounded-in-probability moment of a column with empirically uniformly integrable q-th powers. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.Programs.GS
import TensorEngine.Proofs.Programs.Stability.Basic
import TensorEngine.Proofs.StableDegree.Defs

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.StableDeg

/-- The empirical q-th absolute moment (1/n) Σ_i |v_i|^q. -/
def mom {n : ℕ} (q : ℕ) (v : Fin n → ℝ) : ℝ := (∑ i, |v i| ^ q) / n

section Mom

variable {n : ℕ}

lemma mom_nonneg (q : ℕ) (v : Fin n → ℝ) : 0 ≤ mom q v :=
  div_nonneg (sum_nonneg fun _ _ => by positivity) (Nat.cast_nonneg n)

lemma mom_zero_of_ne {q : ℕ} (hq : q ≠ 0) : mom q (0 : Fin n → ℝ) = 0 := by simp [mom, hq]

lemma mom_zero_exp_le (v : Fin n → ℝ) : mom 0 v ≤ 1 := by
  simp only [mom, pow_zero, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  exact div_self_le_one _

lemma mom_smul (q : ℕ) (c : ℝ) (v : Fin n → ℝ) : mom q (c • v) = |c| ^ q * mom q v := by
  simp only [mom, Pi.smul_apply, smul_eq_mul, abs_mul, mul_pow]
  rw [← mul_sum, mul_div_assoc]

lemma mom_neg (q : ℕ) (v : Fin n → ℝ) : mom q (-v) = mom q v := by simp [mom]

/-- Power mean: the 2r-th moment of a sum of m vectors is at most m^(2r) times the sum of their moments. -/
lemma mom_sum_le {ι : Type*} (S : Finset ι) (v : ι → Fin n → ℝ) {r : ℕ} (hr : 1 ≤ r) :
    mom (2 * r) (∑ j ∈ S, v j) ≤ (S.card : ℝ) ^ (2 * r) * ∑ j ∈ S, mom (2 * r) (v j) := by
  have key : ∀ i, |(∑ j ∈ S, v j) i| ^ (2 * r) ≤ (S.card : ℝ) ^ (2 * r) * ∑ j ∈ S, |v j i| ^ (2 * r) := by
    intro i
    rw [Finset.sum_apply]
    rcases S.eq_empty_or_nonempty with rfl | hS
    · simp [show 2 * r ≠ 0 by omega]
    have h1 : |∑ j ∈ S, v j i| ≤ ∑ j ∈ S, |v j i| := Finset.abs_sum_le_sum_abs _ _
    have h2 := pow_le_pow_left₀ (abs_nonneg _) h1 (2 * r)
    have h3 := pow_sum_le_card_mul_sum_pow (s := S) (f := fun j => |v j i|) (fun j _ => abs_nonneg _) (2 * r - 1)
    rw [show 2 * r - 1 + 1 = 2 * r by omega] at h3
    have hc : (1 : ℝ) ≤ S.card := by exact_mod_cast hS.card_pos
    have h4 : (S.card : ℝ) ^ (2 * r - 1) ≤ (S.card : ℝ) ^ (2 * r) := pow_le_pow_right₀ hc (by omega)
    calc |∑ j ∈ S, v j i| ^ (2 * r) ≤ (∑ j ∈ S, |v j i|) ^ (2 * r) := h2
      _ ≤ (S.card : ℝ) ^ (2 * r - 1) * ∑ j ∈ S, |v j i| ^ (2 * r) := h3
      _ ≤ (S.card : ℝ) ^ (2 * r) * ∑ j ∈ S, |v j i| ^ (2 * r) :=
          mul_le_mul_of_nonneg_right h4 (sum_nonneg fun _ _ => by positivity)
  unfold mom
  calc (∑ i, |(∑ j ∈ S, v j) i| ^ (2 * r)) / n
      ≤ (∑ i, (S.card : ℝ) ^ (2 * r) * ∑ j ∈ S, |v j i| ^ (2 * r)) / n := by
        gcongr with i
        exact key i
    _ = (S.card : ℝ) ^ (2 * r) * ∑ j ∈ S, (∑ i, |v j i| ^ (2 * r)) / n := by
        rw [← mul_sum, mul_div_assoc, Finset.sum_comm, sum_div]

/-- Power mean for a vector plus a sum of vectors. -/
lemma mom_add_sum_le {ι : Type*} (a : Fin n → ℝ) (S : Finset ι) (v : ι → Fin n → ℝ) {r : ℕ} (hr : 1 ≤ r) :
    mom (2 * r) (a + ∑ j ∈ S, v j)
      ≤ ((S.card : ℝ) + 1) ^ (2 * r) * (mom (2 * r) a + ∑ j ∈ S, mom (2 * r) (v j)) := by
  classical
  have h := mom_sum_le S.insertNone (fun o : Option ι => o.elim a v) hr
  rw [Finset.sum_insertNone, Finset.sum_insertNone, Finset.card_insertNone] at h
  simpa using h

/-- Power mean for a vector minus a sum of vectors. -/
lemma mom_sub_sum_le {ι : Type*} (a : Fin n → ℝ) (S : Finset ι) (v : ι → Fin n → ℝ) {r : ℕ} (hr : 1 ≤ r) :
    mom (2 * r) (a - ∑ j ∈ S, v j)
      ≤ ((S.card : ℝ) + 1) ^ (2 * r) * (mom (2 * r) a + ∑ j ∈ S, mom (2 * r) (v j)) := by
  have h := mom_add_sum_le a S (fun j => -v j) hr
  simpa [sub_eq_add_neg, Finset.sum_neg_distrib, mom_neg] using h

end Mom

lemma mom_le_add_tailPow {n k : ℕ} (q : ℕ) (R : ℝ) (G : Fin n → Fin k → ℝ) (j : Fin k) :
    mom q (fun i => G i j) ≤ max R 0 + tailPow q R G := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [mom, tailPow]
  unfold mom tailPow
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hterm : ∀ i, |G i j| ^ q ≤ max R 0 + (if R < ‖G i‖ ^ q then ‖G i‖ ^ q else 0) := by
    intro i
    have h1 : |G i j| ^ q ≤ ‖G i‖ ^ q := by
      have := norm_le_pi_norm (G i) j
      rw [Real.norm_eq_abs] at this
      exact pow_le_pow_left₀ (abs_nonneg _) this q
    split_ifs with h
    · linarith [le_max_right R 0]
    · linarith [le_max_left R 0, not_lt.1 h]
  rw [div_le_iff₀ hn']
  calc ∑ i, |G i j| ^ q ≤ ∑ i, (max R 0 + (if R < ‖G i‖ ^ q then ‖G i‖ ^ q else 0)) := sum_le_sum fun i _ => hterm i
    _ = (max R 0 + (∑ i, if R < ‖G i‖ ^ q then ‖G i‖ ^ q else 0) / n) * n := by
        rw [sum_add_distrib]
        simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp

/-- A column of an array with empirically uniformly integrable q-th powers has a bounded q-th moment. -/
lemma bddInProb_mom_of_tailUI {M k : ℕ} {G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ} {q : ℕ}
    (h : TailUI q G) (j : Fin k) : Stab.BddInProb fun n Ws => mom q fun i => G n Ws i j := by
  obtain ⟨R, hR⟩ := h 1 one_pos
  intro δ hδ
  refine ⟨max R 0 + 1, ?_⟩
  filter_upwards [ENNReal.tendsto_nhds_zero.1 hR δ hδ] with n hn
  refine (measure_mono fun Ws (hw : max R 0 + 1 < mom q fun i => G n Ws i j) => ?_).trans hn
  show 1 ≤ tailPow q R (G n Ws)
  linarith [mom_le_add_tailPow q R (G n Ws) j]

/-! ### Generic bounds -/

section Generic

variable {n : ℕ}

lemma mom_le_pow (q : ℕ) {v : Fin n → ℝ} {B : ℝ} (hB : 0 ≤ B) (h : ∀ i, |v i| ≤ B) : mom q v ≤ B ^ q := by
  unfold mom
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp only [Nat.cast_zero, div_zero]
    positivity
  rw [div_le_iff₀ (Nat.cast_pos.2 hn)]
  calc ∑ i, |v i| ^ q ≤ ∑ _i : Fin n, B ^ q := sum_le_sum fun i _ => pow_le_pow_left₀ (abs_nonneg _) (h i) q
    _ = B ^ q * n := by simp [mul_comm]

lemma ip_self_eq_mom (v : Fin n → ℝ) : ip v v = mom 2 v := by
  simp only [ip, mom, sq, abs_mul_abs_self]

/-- Power mean for a difference: |a − b|^(2r) ≤ 2^(2r) (|a|^(2r) + |b|^(2r)). -/
lemma mom_sub_le (a b : Fin n → ℝ) {r : ℕ} (hr : 1 ≤ r) :
    mom (2 * r) (a - b) ≤ 2 ^ (2 * r) * (mom (2 * r) a + mom (2 * r) b) := by
  have key : ∀ x y : ℝ, |x - y| ^ (2 * r) ≤ 2 ^ (2 * r) * (|x| ^ (2 * r) + |y| ^ (2 * r)) := fun x y => by
    have h1 : |x - y| ≤ |x| + |y| := abs_sub _ _
    have h2 := pow_le_pow_left₀ (abs_nonneg _) h1 (2 * r)
    have h3 := pow_sum_le_card_mul_sum_pow (s := (Finset.univ : Finset (Fin 2))) (f := ![|x|, |y|])
      (fun i _ => by fin_cases i <;> simp) (2 * r - 1)
    rw [show 2 * r - 1 + 1 = 2 * r by omega] at h3
    simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, card_univ, Fintype.card_fin] at h3
    have h4 : ((2 : ℕ) : ℝ) ^ (2 * r - 1) ≤ 2 ^ (2 * r) := by
      norm_num
      exact pow_le_pow_right₀ (by norm_num) (by omega)
    calc |x - y| ^ (2 * r) ≤ (|x| + |y|) ^ (2 * r) := h2
      _ ≤ ((2 : ℕ) : ℝ) ^ (2 * r - 1) * (|x| ^ (2 * r) + |y| ^ (2 * r)) := h3
      _ ≤ 2 ^ (2 * r) * (|x| ^ (2 * r) + |y| ^ (2 * r)) :=
          mul_le_mul_of_nonneg_right h4 (by positivity)
  unfold mom
  calc (∑ i, |(a - b) i| ^ (2 * r)) / n ≤ (∑ i, 2 ^ (2 * r) * (|a i| ^ (2 * r) + |b i| ^ (2 * r))) / n := by
        gcongr with i
        exact key (a i) (b i)
    _ = 2 ^ (2 * r) * ((∑ i, |a i| ^ (2 * r)) / n + (∑ i, |b i| ^ (2 * r)) / n) := by
        rw [← mul_sum, sum_add_distrib]
        ring

/-- The 2r-th power of the sup norm of a vector is at most the sum of the 2r-th powers of its coordinates. -/
lemma norm_pow_le_sum {D : ℕ} (v : Fin D → ℝ) {m : ℕ} (hm : m ≠ 0) : ‖v‖ ^ m ≤ ∑ d, |v d| ^ m := by
  rcases isEmpty_or_nonempty (Fin D) with h | h
  · have : v = 0 := Subsingleton.elim _ _
    subst this
    simp [hm]
  obtain ⟨d0, -, hd0⟩ := exists_max_image univ (fun d => |v d|) univ_nonempty
  have h1 : ‖v‖ ≤ |v d0| := (pi_norm_le_iff_of_nonneg (abs_nonneg _)).2 fun d => by
    rw [Real.norm_eq_abs]
    exact hd0 d (mem_univ d)
  exact (pow_le_pow_left₀ (norm_nonneg _) h1 m).trans
    (single_le_sum (f := fun d => |v d| ^ m) (fun d _ => by positivity) (mem_univ d0))

end Generic

end TensorEngine.Programs.StableDeg
