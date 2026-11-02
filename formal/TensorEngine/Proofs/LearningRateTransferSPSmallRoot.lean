/- A small interpolation root of the fully trained SP network. -/
import TensorEngine.Proofs.LearningRateTransferSPCubic

open Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer.SP

variable {n : ℕ}

/-- The norm conditions also provide a zero-loss rate at most 1/n when the initial output square is o(n). -/
theorem exists_small_argmin (hn : 1000000 ≤ n) (A : Fin n → Fin n → ℝ) (u v : Fin n → ℝ)
    (hA : Programs.Stab.OpNormLe A 8)
    (hu : normSq u ∈ Set.Icc ((99 / 100 : ℝ) * n) ((101 / 100 : ℝ) * n))
    (hv : normSq v ∈ Set.Icc (99 / 100 : ℝ) (101 / 100 : ℝ))
    (ha : normSq (forward A u) ∈ Set.Icc ((99 / 100 : ℝ) * n) ((101 / 100 : ℝ) * n))
    (hf : output A u v ^ 2 ≤ (n : ℝ) / 100) :
    ∃ η ∈ Set.Icc (0 : ℝ) (1 / n), loss (-1) η A u v = 0 ∧
      ∀ η', loss (-1) η A u v ≤ loss (-1) η' A u v := by
  have hnpos : 0 < n := by omega
  have hnR : (1000000 : ℝ) ≤ n := by exact_mod_cast hn
  have hnRpos : (0 : ℝ) < n := by positivity
  have hnv : 0 ≤ normSq v := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hnu : 0 ≤ normSq u := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hnb : 0 ≤ normSq (backward A v) := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hb : normSq (backward A v) ≤ 64 * normSq v := by
    have h := Programs.Stab.opNormLe_transpose hA v
    simpa only [normSq, backward, mul_comm, show (8 : ℝ) ^ 2 = 64 by norm_num] using h
  have hb65 : normSq (backward A v) ≤ 65 := by linarith [hv.2]
  have hab : normSq (forward A (backward A v)) ≤ 4160 := by
    have h := hA (backward A v)
    change normSq (forward A (backward A v)) ≤ 8 ^ 2 * normSq (backward A v) at h
    nlinarith
  set cross := ∑ i, forward A u i * forward A (backward A v) i
  have hcrosssq : cross ^ 2 ≤ normSq (forward A u) * normSq (forward A (backward A v)) :=
    Finset.sum_mul_sq_le_sq_mul_sq _ _ _
  have hcrosssq' : cross ^ 2 ≤ (4202 : ℝ) * n := by
    have hm := mul_le_mul ha.2 hab
      (show 0 ≤ normSq (forward A (backward A v)) from Finset.sum_nonneg fun i _ => sq_nonneg _)
      (by positivity : (0 : ℝ) ≤ (101 / 100 : ℝ) * n)
    nlinarith
  have hcross : |cross| ≤ n := by
    rw [abs_le]
    constructor <;> nlinarith
  have hmullo : (9801 / 10000 : ℝ) * n ≤ normSq u * normSq v := by
    have h := mul_le_mul hu.1 hv.1 (by norm_num : (0 : ℝ) ≤ 99 / 100) hnu
    nlinarith
  have hfirst : (19 / 10 : ℝ) * n ≤ firstCoefficient A u v := by
    unfold firstCoefficient
    nlinarith [ha.1]
  have hsum : normSq u + normSq v ≤ 3 * n := by linarith [hu.2, hv.2]
  set f := output A u v
  have hfabs : |f| ≤ f ^ 2 + 1 := by nlinarith [sq_abs f, sq_nonneg (|f| - 1)]
  have hχabs : |f + 1| ≤ f ^ 2 + 2 := by
    have h := abs_add_le f 1
    norm_num at h
    linarith
  have hprod : (f + 1) * secondCoefficient A u v ≤ (7 * f ^ 2 + 5) * n := by
    have h1 : (f ^ 2 + f) * (normSq u + normSq v) ≤ (2 * f ^ 2 + 1) * (3 * n) := by
      apply mul_le_mul
      · nlinarith [le_abs_self f]
      · exact hsum
      · exact add_nonneg hnu hnv
      · positivity
    have h2 : (f + 1) * cross ≤ (f ^ 2 + 2) * n := by
      calc
        (f + 1) * cross ≤ |(f + 1) * cross| := le_abs_self _
        _ = |f + 1| * |cross| := abs_mul _ _
        _ ≤ (f ^ 2 + 2) * n := mul_le_mul hχabs hcross (abs_nonneg _) (by positivity)
    change (f + 1) * (f * (normSq u + normSq v) + cross) ≤ _
    nlinarith
  have hsecond : (f + 1) * secondCoefficient A u v ≤ (1 / 2 : ℝ) * n ^ 2 := by
    have h := mul_le_mul_of_nonneg_right hf hnRpos.le
    nlinarith
  let R (η : ℝ) := 1 - η * firstCoefficient A u v
    + η ^ 2 * (f + 1) * secondCoefficient A u v - η ^ 3 * (f + 1) ^ 2 * f ^ 2
  have hR0 : R 0 = 1 := by simp [R]
  have hR1 : R (1 / n) < 0 := by
    have h1 : (19 / 10 : ℝ) ≤ firstCoefficient A u v / n := (le_div_iff₀ hnRpos).2 hfirst
    have h2 : (f + 1) * secondCoefficient A u v / n ^ 2 ≤ (1 / 2 : ℝ) :=
      (div_le_iff₀ (sq_pos_of_pos hnRpos)).2 hsecond
    have h3 : 0 ≤ (f + 1) ^ 2 * f ^ 2 / (n : ℝ) ^ 3 := by positivity
    have he : R (1 / n) = 1 - firstCoefficient A u v / n
        + (f + 1) * secondCoefficient A u v / n ^ 2 - (f + 1) ^ 2 * f ^ 2 / (n : ℝ) ^ 3 := by
      dsimp [R]
      ring
    rw [he]
    linarith
  have hc : Continuous R := by
    dsimp [R]
    fun_prop
  have hz := intermediate_value_Icc' (show (0 : ℝ) ≤ 1 / n by positivity) hc.continuousOn
    (show (0 : ℝ) ∈ Set.Icc (R (1 / n)) (R 0) from ⟨hR1.le, zero_le_one.trans hR0.ge⟩)
  obtain ⟨η, hη, he⟩ := hz
  have ho : stepOutput (-1) η A u v + 1 = (f + 1) * R η := by
    rw [stepOutput_cubic hnpos]
    dsimp [R, f]
    ring
  have hl : loss (-1) η A u v = 0 := by
    unfold loss
    rw [sub_neg_eq_add, ho, he, mul_zero]
    norm_num
  refine ⟨η, hη, hl, fun η' => ?_⟩
  rw [hl]
  exact div_nonneg (sq_nonneg _) (by norm_num)

end TensorEngine.LearningRateTransfer.SP

#print axioms TensorEngine.LearningRateTransfer.SP.exists_small_argmin
